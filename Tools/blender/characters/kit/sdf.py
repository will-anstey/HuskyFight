"""Solid modelling with distance functions. A shape is a function of points [N,3] that returns metres, negative inside.
Sums, cuts and soft blends of simple shapes and of the body itself give the sculpted versions of bulky clothes and gear."""
import numpy as np

from .geo import Geo, smoothstep

V = lambda *a: np.array(a, np.float32)


def smin(a, b, k=0.01):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def smax(a, b, k=0.01):
    return -smin(-a, -b, k)


def ell(p, c, r, axes=None):
    """Ellipsoid. axes: rows are its three directions."""
    q = p - V(*c)
    if axes is not None:
        q = q @ np.asarray(axes, np.float32).T
    r = np.asarray(r, np.float32)
    a, b = np.linalg.norm(q / r, axis=1), np.linalg.norm(q / r ** 2, axis=1)
    return np.where(a < 1e-5, -r.min(), a * (a - 1) / np.maximum(b, 1e-9))


def cone(p, a, b, ra, rb=None):
    """Capsule whose radius changes from ra to rb."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    d = b - a
    t = np.clip((p - a) @ d / (d @ d), 0, 1)
    return np.linalg.norm(p - a - t[:, None] * d, axis=1) - (ra + ((ra if rb is None else rb) - ra) * t)


def path(p, pts, radii, k=0.0, bumps=0.0, pitch=0.02):
    """Chain of cones. bumps: rolls along the way, for padding."""
    out, s = None, 0.0
    pts = [np.asarray(x, np.float32) for x in pts]
    for i in range(len(pts) - 1):
        a, d = pts[i], pts[i + 1] - pts[i]
        l = float(np.linalg.norm(d))
        t = np.clip((p - a) @ d / (l * l), 0, 1)
        r = radii[i] + (radii[i + 1] - radii[i]) * t
        if bumps:
            r = r + bumps * (np.abs(np.cos(np.pi * (s + t * l) / pitch)) ** 0.6 - 0.6)
        e = np.linalg.norm(p - a - t[:, None] * d, axis=1) - r
        out = e if out is None else smin(out, e, k) if k else np.minimum(out, e)
        s += l
    return out


def box(p, c, h, r=0.0, axes=None):
    q = p - V(*c)
    if axes is not None:
        q = q @ np.asarray(axes, np.float32).T
    q = np.abs(q) - (np.asarray(h, np.float32) - r)
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - r


def folded(p):
    """Right and left side at once."""
    q = np.array(p, np.float32)
    q[:, 0] = np.abs(q[:, 0])
    return q


def solid(fn, lo, hi, step, rounds=2, symmetric=False):
    """Surface of a shape as an even quad mesh. Only the blocks near the surface are evaluated at full resolution."""
    B = 4
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = np.ceil((hi - lo) / step / B).astype(int)
    bi = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3)
    run = lambda x: np.concatenate([np.asarray(fn(c), np.float32) for c in np.array_split(x.astype(np.float32), max(1, len(x) // 400000 + 1))])
    d = run(lo + (bi + 0.5) * B * step - step / 2)
    F = d.reshape(tuple(n))
    for a in range(3):
        F = np.repeat(F, B, a)
    act = bi[np.abs(d) < step * B * 1.35]
    off = np.stack(np.meshgrid(*[np.arange(B)] * 3, indexing="ij"), -1).reshape(-1, 3)
    i = (act[:, None] * B + off[None]).reshape(-1, 3)
    F[i[:, 0], i[:, 1], i[:, 2]] = run(lo + i * step)
    for a in range(3):                                       # nothing may touch the border of the volume
        s = [slice(None)] * 3
        for e in (0, -1):
            s[a] = e
            F[tuple(s)] = np.maximum(F[tuple(s)], step)
    g = nets(F, lo, step)
    n = np.sort(np.stack([g.f, np.roll(g.f, -1, 1)], 2).reshape(-1, 2), 1)
    if np.unique(n, axis=0, return_counts=True)[1].max() > 2:            # sheets that touch: the reduction needs them apart
        from .ops import voxel
        return voxel(g, step * 1.05, rounds)
    return g.smooth(rounds, 0.5, keep_volume=True) if rounds else g


def nets(F, lo, step):
    s = F < 0
    O = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    c = sum(s[o[0]:s.shape[0] - 1 + o[0], o[1]:s.shape[1] - 1 + o[1], o[2]:s.shape[2] - 1 + o[2]].astype(np.uint8) for o in O)
    ijk = np.argwhere((c > 0) & (c < 8))
    idx = np.full(c.shape, -1, np.int64)
    idx[tuple(ijk.T)] = np.arange(len(ijk))
    val = np.stack([F[tuple((ijk + o).T)] for o in O], 1)
    P, cnt = np.zeros((len(ijk), 3)), np.zeros(len(ijk))
    for a in range(8):
        for b in range(a + 1, 8):
            if np.abs(O[a] - O[b]).sum() != 1:
                continue
            x = (val[:, a] < 0) != (val[:, b] < 0)
            t = val[x, a] / (val[x, a] - val[x, b])
            P[x] += O[a] + (O[b] - O[a]) * t[:, None]
            cnt[x] += 1
    v = lo + (ijk + P / cnt[:, None]) * step
    faces = []
    for ax in range(3):
        u, w = (ax + 1) % 3, (ax + 2) % 3
        lo_, hi_ = [slice(None)] * 3, [slice(None)] * 3
        lo_[ax], hi_[ax] = slice(None, -1), slice(1, None)
        a = s[tuple(lo_)]
        e = np.argwhere(a != s[tuple(hi_)])
        ok = (e[:, u] > 0) & (e[:, w] > 0) & (e[:, u] < s.shape[u] - 1) & (e[:, w] < s.shape[w] - 1)
        e = e[ok]
        du, dw = np.eye(3, dtype=int)[u], np.eye(3, dtype=int)[w]
        q = np.stack([idx[tuple(x.T)] for x in (e, e - du, e - du - dw, e - dw)], 1)
        out = ~a[tuple(e.T)]
        q[out] = q[out][:, ::-1]
        faces.append(q)
    return Geo(v, np.concatenate(faces)).clean()


def billow(x, seed=0, octaves=2):
    """Cloth folds from noise: round tops with narrow valleys, about -0.5 to 0.5."""
    from .native import noise
    n = noise(np.asarray(x, np.float32), 1.0, octaves, 0.4, seed)
    n = n - np.median(n)
    return np.clip(np.abs(n) / max(np.percentile(np.abs(n), 90), 1e-6), 0, 1) ** 0.75 - 0.5


def limb_folds(p, a, b, angle0, freq=26.0, around=1.5, slant=0.25, seed=0):
    """Fold pattern around the axis a to b. freq: folds per metre along it."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    x = np.asarray(angle0, float)
    x = x - d * (x @ d)
    x /= np.linalg.norm(x)
    y = np.cross(d, x)
    q = p - a
    th = np.arctan2(q @ y, q @ x)
    s = q @ d + slant * 0.1 * np.cos(th)
    return billow(np.stack([np.cos(th) * around, np.sin(th) * around, s * freq], 1), seed), th


def push(g, h):
    """Moves the surface along its normals by h."""
    g.v = g.v + g.normals() * np.asarray(h)[:, None]
    return g


def tidy(g, label, least=0.02, rounds=3):
    """Cleans up UV charts: smooth borders and no islands below a share of the surface."""
    e, ef, _ = g.edges()
    ok = ef[:, 1] >= 0
    a, b = ef[ok, 0], ef[ok, 1]
    l = np.linalg.norm(g.v[e[ok, 0]] - g.v[e[ok, 1]], axis=1)
    label = np.unique(label, return_inverse=True)[1].reshape(-1)
    k = label.max() + 1
    for _ in range(rounds):
        vote = np.zeros((len(g.f), k))
        vote[np.arange(len(g.f)), label] = l.mean() * 0.9
        np.add.at(vote, (a, label[b]), l)
        np.add.at(vote, (b, label[a]), l)
        label = vote.argmax(1)
    area = g.area()
    for _ in range(40):
        comp = g.components(label)
        size = np.bincount(comp, area)
        small = np.argsort(size)
        small = small[size[small] < least * area.sum()]
        done = True
        for i in small:
            m = comp == i
            x = m[a] != m[b]
            if not x.any():
                continue
            other = np.where(m[a[x]], b[x], a[x])
            w = np.bincount(label[other], l[x])
            label[m] = w.argmax()
            done = False
            break
        if done:
            break
    g.fa["panel"] = g.components(label)
    return g


def charts(g, axes=6, frame=None, least=0.02):
    """UV charts from the direction of the surface, for hard objects."""
    n = g.normals()
    for _ in range(2):
        n = g.smooth(1, 0.5, values=n)
    n = n[np.where(g.f < 0, g.f[:, [2]], g.f)].mean(1)
    if frame is not None:
        n = n @ np.asarray(frame, float).T
    d = np.concatenate([n, -n], 1)
    if axes == 4:
        d = np.stack([n[:, 0], n[:, 1], -n[:, 0], -n[:, 1]], 1)
    if axes == 2:
        d = np.stack([n[:, 0], -n[:, 0]], 1)
    return tidy(g, d.argmax(1), least)
