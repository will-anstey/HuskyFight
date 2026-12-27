"""Small polygon mesh container with the numpy operations that the character tools need. Blender axes, metres.

v  [N,3]    positions
f  [M,4]    corner vertices, -1 in the last column for a triangle
uv [M,4,2]  pattern coordinates in metres (garment panels laid flat), later atlas coordinates
at {name: [N,...]}  vertex attributes, "W" holds the weights of the 44 joints
fa {name: [M]}      face attributes: "panel" separates UV islands, "mat" is the painter's material number
"""
import numpy as np


class Geo:
    def __init__(self, v, f, uv=None, at=None, fa=None):
        self.v = np.asarray(v, float).reshape(-1, 3)
        f = np.asarray(f, np.int64)
        if f.ndim == 2 and f.shape[1] == 3:
            f = np.concatenate([f, np.full((len(f), 1), -1)], 1)
        self.f = f.reshape(-1, 4)
        self.uv = None if uv is None else np.asarray(uv, float).reshape(-1, 4, 2)
        self.at = {k: np.asarray(a, float) for k, a in (at or {}).items()}
        self.fa = {k: np.asarray(a) for k, a in (fa or {}).items()}

    # ---- basics ----
    def copy(self):
        return Geo(self.v.copy(), self.f.copy(), None if self.uv is None else self.uv.copy(), {k: a.copy() for k, a in self.at.items()}, {k: a.copy() for k, a in self.fa.items()})

    @property
    def tri_mask(self):
        return self.f[:, 3] < 0

    @property
    def tris(self):
        return int(len(self.f) * 2 - self.tri_mask.sum())

    def triangles(self):
        """(corner index triples into the flattened f, face index)."""
        m = self.tri_mask
        i = np.arange(len(self.f))
        a = np.stack([i * 4, i * 4 + 1, i * 4 + 2], 1)
        b = np.stack([i * 4, i * 4 + 2, i * 4 + 3], 1)[~m]
        return np.concatenate([a, b]), np.concatenate([i, i[~m]])

    def face_normals(self):
        g = np.where(self.f < 0, self.f[:, [2]], self.f)
        a, b = self.v[g[:, 2]] - self.v[g[:, 0]], self.v[g[:, 3]] - self.v[g[:, 1]]
        n = np.cross(a, b)
        l = np.linalg.norm(n, axis=1)
        return n / np.maximum(l, 1e-12)[:, None], l / 2

    def normals(self):
        n, a = self.face_normals()
        out = np.zeros_like(self.v)
        for k in range(4):
            ok = self.f[:, k] >= 0
            np.add.at(out, self.f[ok, k], n[ok] * a[ok, None])
        return out / np.maximum(np.linalg.norm(out, axis=1), 1e-12)[:, None]

    def centers(self):
        g = np.where(self.f < 0, self.f[:, [2]], self.f)
        return self.v[g].mean(1)

    def edges(self):
        """Unique edges [E,2], the two faces beside each [E,2] (-1 when open), and the edge of every corner [M,4]."""
        m = self.tri_mask
        n = np.where(m, 3, 4)
        fi = np.repeat(np.arange(len(self.f)), n)
        k = np.concatenate([np.arange(c) for c in n]) if len(n) else np.zeros(0, int)
        a = self.f[fi, k]
        b = self.f[fi, np.where(k + 1 == n[fi], 0, k + 1)]
        e = np.sort(np.stack([a, b], 1), 1)
        u, inv = np.unique(e, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        faces = np.full((len(u), 2), -1)
        order = np.argsort(inv, kind="stable")
        first = np.r_[True, inv[order][1:] != inv[order][:-1]]
        faces[inv[order][first], 0] = fi[order][first]
        second = ~first & np.r_[False, first[:-1]]
        faces[inv[order][second], 1] = fi[order][second]
        ce = np.full((len(self.f), 4), -1)
        ce[fi, k] = inv
        return u, faces, ce

    def ring(self):
        e, _, _ = self.edges()
        return np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]])

    def used(self):
        m = np.zeros(len(self.v), bool)
        m[self.f[self.f >= 0]] = True
        return m

    # ---- cutting and joining ----
    def take(self, faces):
        faces = np.asarray(faces)
        f = self.f[faces]
        ids = np.unique(f[f >= 0])
        remap = np.full(len(self.v) + 1, -1)
        remap[ids] = np.arange(len(ids))
        g = Geo(self.v[ids], np.where(f < 0, -1, remap[f]), None if self.uv is None else self.uv[faces], {k: a[ids] for k, a in self.at.items()}, {k: a[faces] for k, a in self.fa.items()})
        g.source = ids
        return g

    def clipped(self, k):
        """Cuts the mesh along k = 0 (one value per vertex) and keeps the positive side, with a clean open border."""
        k = np.asarray(k, float)
        k = np.where(np.abs(k) < 1e-7, 1e-7, k)
        s = k > 0
        q = self.f[:, 3] >= 0
        n = s[np.maximum(self.f, 0)] & (self.f >= 0)
        full = n.sum(1) == np.where(q, 4, 3)
        cut = ~full & n.any(1)
        t = np.concatenate([self.f[cut][:, [0, 1, 2]], self.f[cut & q][:, [0, 2, 3]]])
        c = s[t].sum(1)
        t, c = t[c > 0], c[c > 0]
        new, edges = [self.f[full], np.concatenate([t[c == 3], np.full(((c == 3).sum(), 1), -1)], 1)], []
        one, two = t[c == 1], t[c == 2]
        one = one[np.arange(len(one))[:, None], (s[one].argmax(1)[:, None] + np.arange(3)) % 3]             # the kept corner first
        two = two[np.arange(len(two))[:, None], ((~s[two]).argmax(1)[:, None] + np.arange(3)) % 3]          # the lost corner first
        e = np.sort(np.concatenate([one[:, [0, 1]], one[:, [0, 2]], two[:, [0, 1]], two[:, [0, 2]]]), 1)
        u, i = np.unique(e, axis=0, return_inverse=True) if len(e) else (np.zeros((0, 2), int), np.zeros(0, int))
        i = i.reshape(-1) + len(self.v)
        a, b = np.split(i[:2 * len(one)], 2), np.split(i[2 * len(one):], 2)
        new.append(np.stack([one[:, 0], a[0], a[1], np.full(len(one), -1)], 1))
        new.append(np.stack([b[0], two[:, 1], two[:, 2], b[1]], 1))
        w = np.clip(k[u[:, 0]] / (k[u[:, 0]] - k[u[:, 1]]), 0.02, 0.98)
        mix = lambda x: np.concatenate([x, x[u[:, 0]] + (x[u[:, 1]] - x[u[:, 0]]) * w.reshape((-1,) + (1,) * (x.ndim - 1))])
        g = Geo(mix(self.v), np.concatenate(new), None, {n_: mix(np.asarray(x, float)) for n_, x in self.at.items()})
        return g.take(np.ones(len(g.f), bool))

    def flipped(self):
        """Reverses the winding."""
        f, uv = self.f.copy(), None if self.uv is None else self.uv.copy()
        m = self.tri_mask
        f[m] = self.f[m][:, [0, 2, 1, 3]]
        f[~m] = self.f[~m][:, [0, 3, 2, 1]]
        if uv is not None:
            uv[m] = self.uv[m][:, [0, 2, 1, 3]]
            uv[~m] = self.uv[~m][:, [0, 3, 2, 1]]
        return Geo(self.v.copy(), f, uv, self.at, self.fa)

    def mirrored(self, swap_weights=True):
        """Reflection at x = 0 with the same texture coordinates."""
        g = self.flipped()
        g.v = g.v * [-1, 1, 1]
        g.at, g.fa = dict(g.at), dict(g.fa)
        if swap_weights and "W" in g.at:
            g.at["W"] = g.at["W"][:, mirror_joints()]
        if "nrm" in g.at:
            g.at["nrm"] = g.at["nrm"] * [-1, 1, 1]
        return g

    def moved(self, matrix=None, offset=None):
        g = self.copy()
        if matrix is not None:
            g.v = g.v @ np.asarray(matrix, float).T
            if np.linalg.det(np.asarray(matrix, float)) < 0:
                g = g.flipped()
        if offset is not None:
            g.v = g.v + np.asarray(offset, float)
        return g

    def set(self, **k):
        """Constant face attributes, for example mat=3."""
        for n, a in k.items():
            self.fa[n] = np.full(len(self.f), a) if np.ndim(a) == 0 else np.asarray(a)
        return self

    def weld(self, dist=1e-5, faces=True):
        """Merges vertices at the same position. Attributes come from the first."""
        key = np.round(self.v / dist).astype(np.int64)
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
        f = np.where(self.f < 0, -1, inv[self.f])
        g = Geo(self.v[first], f, self.uv, {k: a[first] for k, a in self.at.items()}, self.fa)
        return g.clean() if faces else g

    def clean(self):
        """Drops collapsed faces and turns quads with a repeated corner into triangles."""
        f = self.f.copy()
        uv = None if self.uv is None else self.uv.copy()
        q = f[:, 3] >= 0
        for k in range(4):
            j = (k + 1) % 4
            m = q & (f[:, k] == f[:, j]) & (f[:, 3] >= 0)
            if m.any():
                keep = [c for c in range(4) if c != j]
                f[m] = np.concatenate([f[m][:, keep], np.full((m.sum(), 1), -1)], 1)
                if uv is not None:
                    uv[m] = np.concatenate([uv[m][:, keep], uv[m][:, [keep[2]]]], 1)
        bad = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 2] == f[:, 0]) | ((f[:, 3] >= 0) & ((f[:, 3] == f[:, 1]) | (f[:, 0] == f[:, 2])))
        _, inv, cnt = np.unique(np.sort(f, 1), axis=0, return_inverse=True, return_counts=True)
        once = cnt[inv.reshape(-1)] == 1                                    # two faces back to back enclose nothing
        return Geo(self.v, f, uv, self.at, self.fa).take(~bad & once)

    # ---- subdivision ----
    def subdivided(self, levels=1, smooth=True):
        g = self
        for _ in range(levels):
            g = g._subdivide(smooth)
        return g

    def _subdivide(self, smooth):
        v, f = self.v, self.f
        m = self.tri_mask
        n = np.where(m, 3, 4)
        e, ef, ce = self.edges()
        nv, ne, nf = len(v), len(e), len(f)
        g = np.where(f < 0, 0, f)
        wc = (f >= 0) / n[:, None]
        open_e = ef[:, 1] < 0
        valence = np.bincount(e.ravel(), minlength=nv).astype(float)
        bv = np.zeros(nv, bool)
        bv[e[open_e].ravel()] = True

        def apply(x, smooth):
            x = np.asarray(x, float)
            shape = x.shape
            x = x.reshape(nv, -1)
            fp = np.einsum("ij,ijk->ik", wc, x[g])
            mid = (x[e[:, 0]] + x[e[:, 1]]) / 2
            if not smooth:
                return np.concatenate([x, mid, fp]).reshape((nv + ne + nf,) + shape[1:])
            ep = np.where(open_e[:, None], mid, (mid * 2 + fp[ef[:, 0]] + fp[ef[:, 1]]) / 4)
            F, R = np.zeros_like(x), np.zeros_like(x)
            cnt = np.zeros(nv)
            for k in range(4):
                ok = f[:, k] >= 0
                np.add.at(F, f[ok, k], fp[ok])
                np.add.at(cnt, f[ok, k], 1)
            np.add.at(R, e[:, 0], mid)
            np.add.at(R, e[:, 1], mid)
            k = np.maximum(valence, 3)[:, None]
            vp = (F / np.maximum(cnt, 1)[:, None] + 2 * R / np.maximum(valence, 1)[:, None] + (k - 3) * x) / k
            if open_e.any():
                B = np.zeros_like(x)
                bc = np.zeros(nv)
                np.add.at(B, e[open_e, 0], x[e[open_e, 1]])
                np.add.at(B, e[open_e, 1], x[e[open_e, 0]])
                np.add.at(bc, e[open_e].ravel(), 1)
                two = bv & (bc == 2)
                vp[two] = 0.75 * x[two] + 0.125 * B[two]
                vp[bv & (bc != 2)] = x[bv & (bc != 2)]
            return np.concatenate([vp, ep, fp]).reshape((nv + ne + nf,) + shape[1:])

        fi = np.repeat(np.arange(nf), n)
        k = np.concatenate([np.arange(c) for c in n])
        prev = np.where(k == 0, n[fi] - 1, k - 1)
        nxt = np.where(k + 1 == n[fi], 0, k + 1)
        faces = np.stack([f[fi, k], nv + ce[fi, k], nv + ne + fi, nv + ce[fi, prev]], 1)
        uv = None
        if self.uv is not None:
            c = np.einsum("ij,ijk->ik", wc, self.uv)
            a = self.uv[fi, k]
            uv = np.stack([a, (a + self.uv[fi, nxt]) / 2, c[fi], (self.uv[fi, prev] + a) / 2], 1)
        return Geo(apply(v, smooth), faces, uv, {q: apply(a, smooth and q == "W") for q, a in self.at.items()}, {q: a[fi] for q, a in self.fa.items()})

    # ---- smoothing and boundaries ----
    def smooth(self, rounds, amount=0.5, mask=None, keep_volume=False, values=None):
        """Laplacian smoothing of the positions, or of values. mask: per vertex 0..1."""
        src, dst = self.ring()
        deg = np.maximum(np.bincount(src, minlength=len(self.v)), 1).astype(float)[:, None]
        x = (self.v if values is None else np.asarray(values, float)).copy()
        flat = x.ndim == 1
        if flat:
            x = x[:, None]
        m = 1.0 if mask is None else np.asarray(mask, float)[:, None]
        for _ in range(rounds):
            for a in ((amount, -amount * 1.04) if keep_volume else (amount,)):
                s = np.zeros_like(x)
                np.add.at(s, src, x[dst])
                x = x + (s / deg - x) * a * m
        if values is None:
            self.v = x
            return self
        return x[:, 0] if flat else x

    def loops(self):
        """Closed boundary loops as vertex index arrays, in face winding order."""
        n = np.where(self.tri_mask, 3, 4)
        fi = np.repeat(np.arange(len(self.f)), n)
        k = np.concatenate([np.arange(c) for c in n])
        a, b = self.f[fi, k], self.f[fi, np.where(k + 1 == n[fi], 0, k + 1)]
        have = set(zip(a.tolist(), b.tolist()))
        nxt = {}
        for x, y in zip(a.tolist(), b.tolist()):
            if (y, x) not in have:
                nxt.setdefault(x, []).append(y)
        out = []
        while nxt:
            s = next(iter(nxt))
            loop, c = [s], nxt[s].pop()
            if not nxt[s]:
                del nxt[s]
            while c != s and c in nxt:
                loop.append(c)
                d = nxt[c].pop()
                if not nxt[c]:
                    del nxt[c]
                c = d
            out.append(np.array(loop))
        return out

    def components(self, labels=None):
        """Island number of every face. Faces are connected when they share an edge and have the same label."""
        _, ef, _ = self.edges()
        ok = ef[:, 1] >= 0
        if labels is not None:
            ok &= labels[ef[:, 0]] == labels[np.maximum(ef[:, 1], 0)]
        p = np.arange(len(self.f))
        a, b = ef[ok, 0], ef[ok, 1]
        while True:
            m = np.minimum(p[a], p[b])
            q = p.copy()
            np.minimum.at(q, a, m)
            np.minimum.at(q, b, m)
            q = q[q]
            if (q == p).all():
                break
            p = q
        return np.unique(p, return_inverse=True)[1].reshape(-1)

    def area(self):
        return self.face_normals()[1]


def mirror_joints():
    from rig import J, JOINTS
    return np.array([J[n[:-2] + ("_r" if n.endswith("_l") else "_l")] if n[-2:] in ("_l", "_r") and n != "weapon_r" else i for i, n in enumerate(JOINTS)])


def join(parts):
    """One mesh from several. Missing attributes are filled with zeros."""
    parts = [p for p in parts if p is not None and len(p.f)]
    off, vs, fs, uvs = 0, [], [], []
    names = {k: next(p.at[k] for p in parts if k in p.at) for k in {k for p in parts for k in p.at}}
    fnames = {k: next(p.fa[k] for p in parts if k in p.fa) for k in {k for p in parts for k in p.fa}}
    at, fa = {k: [] for k in names}, {k: [] for k in fnames}
    for p in parts:
        vs.append(p.v)
        fs.append(np.where(p.f < 0, -1, p.f + off))
        uvs.append(p.uv if p.uv is not None else np.zeros((len(p.f), 4, 2)))
        for k, ex in names.items():
            at[k].append(p.at[k] if k in p.at else np.zeros((len(p.v),) + ex.shape[1:]))
        for k, ex in fnames.items():
            fa[k].append(p.fa[k] if k in p.fa else np.zeros(len(p.f), ex.dtype))
        off += len(p.v)
    return Geo(np.concatenate(vs), np.concatenate(fs), np.concatenate(uvs), {k: np.concatenate(a) for k, a in at.items()}, {k: np.concatenate(a) for k, a in fa.items()})


def grid(rows, cols, closed=False, cap=None):
    """Quads of a rows x cols vertex grid. closed joins the last column to the first. Counter-clockwise when the columns
    run counter-clockwise around the axis along which the rows advance."""
    c = cols if closed else cols - 1
    i, j = np.meshgrid(np.arange(rows - 1), np.arange(c), indexing="ij")
    i, j = i.ravel(), j.ravel()
    k = (j + 1) % cols
    return np.stack([i * cols + j, i * cols + k, (i + 1) * cols + k, (i + 1) * cols + j], 1)


def loft(rings, closed=True, cap_start=False, cap_end=False, metric=True, at=None):
    """Surface through a list of rings [R][C,3]. UV: along the ring in metres, along the loft in metres."""
    r = np.asarray(rings, float)
    n, c = r.shape[:2]
    v = r.reshape(-1, 3)
    f = grid(n, c, closed)
    rr = np.concatenate([r, r[:, :1]], 1) if closed else r
    around = np.concatenate([np.zeros((n, 1)), np.cumsum(np.linalg.norm(np.diff(rr, axis=1), axis=2), 1)], 1)
    around = around - around[:, -1:] / 2
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(r, axis=0), axis=2).mean(1))])
    cc = c if closed else c - 1
    i, j = np.meshgrid(np.arange(n - 1), np.arange(cc), indexing="ij")
    i, j = i.ravel(), j.ravel()
    U = lambda a, b: np.stack([around[a, b], along[a]], 1)
    uv = np.stack([U(i, j), U(i, j + 1), U(i + 1, j + 1), U(i + 1, j)], 1)
    g = Geo(v, f, uv)
    g.fa["panel"] = np.zeros(len(f), int)
    parts = [g]
    for flag, k, rev in ((cap_start, 0, True), (cap_end, n - 1, False)):
        if flag and closed:
            ring = np.arange(c) + k * c
            parts.append(_cap(r[k], rev))
    if len(parts) == 1:
        return g
    out = join(parts)
    out = Geo(out.v, out.f, out.uv, out.at, out.fa)
    return out.weld(1e-6)


def _cap(ring, reverse):
    """Closes a ring with a fan of quads around its centre line."""
    c = len(ring)
    n = np.cross(ring[c // 3] - ring[0], ring[2 * c // 3] - ring[0])
    n /= np.linalg.norm(n)
    mid = ring.mean(0)
    x = ring[0] - mid
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    f = []
    a, b = 0, c - 1
    # Zigzag strip across the ring, good enough for flat ends.
    while b - a >= 3:
        f.append([a, a + 1, b - 1, b])
        a, b = a + 1, b - 1
    if b - a == 2:
        f.append([a, a + 1, b, -1])
    f = np.array(f)
    uv2 = np.stack([(ring - mid) @ x, (ring - mid) @ y], 1)
    uv = uv2[np.where(f < 0, f[:, [2]], f)]
    g = Geo(ring, f, uv)
    g.fa["panel"] = np.full(len(f), 1 if reverse else 2)
    return g.flipped() if reverse else g


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def catmull(points, samples, closed=False):
    """Smooth curve through points, evenly spaced by arc length."""
    p = np.asarray(points, float)
    n = len(p)
    if n == 2 and not closed:
        t = np.linspace(0, 1, samples)[:, None]
        return p[0] * (1 - t) + p[1] * t
    if closed:
        q = np.concatenate([p[-1:], p, p[:2]])
        seg = n
    else:
        q = np.concatenate([2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]])
        seg = n - 1
    fine = 24
    t = np.linspace(0, 1, fine, endpoint=False)[:, None]
    out = []
    for i in range(seg):
        a, b, c, d = q[i], q[i + 1], q[i + 2], q[i + 3]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - 3 * c + d - a) * t ** 3))
    out = np.concatenate(out + [q[seg + 1][None]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(out, axis=0), axis=1))])
    at = np.linspace(0, s[-1], samples + 1)[:-1] if closed else np.linspace(0, s[-1], samples)
    return np.stack([np.interp(at, s, out[:, k]) for k in range(out.shape[1])], 1)


def frames(path, up=(0, 0, 1), closed=False):
    """Moving frame along a curve without twist: tangent, side, normal (side x normal = tangent)."""
    p = np.asarray(path, float)
    t = np.gradient(p, axis=0) if not closed else (np.roll(p, -1, 0) - np.roll(p, 1, 0))
    t /= np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
    n = np.zeros_like(p)
    u = np.asarray(up, float)
    if abs(u @ t[0]) > 0.95:
        u = np.array([1.0, 0, 0])
    n[0] = u - t[0] * (u @ t[0])
    n[0] /= np.linalg.norm(n[0])
    for i in range(1, len(p)):
        a = n[i - 1] - t[i] * (n[i - 1] @ t[i])
        n[i] = a / max(np.linalg.norm(a), 1e-9)
    return t, np.cross(n, t), n        # side x normal = tangent, so angles run counter-clockwise around the curve


def tube(path, radius, sides=8, up=(0, 0, 1), flat=1.0, closed=False, caps=True, twist=0.0):
    """Sweep of an ellipse along a curve. radius: number or one per point; flat scales it along the normal."""
    p = np.asarray(path, float)
    r = np.broadcast_to(np.asarray(radius, float), (len(p),))
    fl = np.broadcast_to(np.asarray(flat, float), (len(p),))
    t, s, n = frames(p, up, closed)
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    tw = np.broadcast_to(np.asarray(twist, float), (len(p),))
    rings = [p[i] + np.outer(np.cos(a + tw[i]), s[i]) * r[i] + np.outer(np.sin(a + tw[i]), n[i]) * r[i] * fl[i] for i in range(len(p))]
    if closed:
        rings.append(rings[0])
        g = loft(rings, True)
        return g.weld(1e-7)
    return loft(rings, True, caps, caps)
