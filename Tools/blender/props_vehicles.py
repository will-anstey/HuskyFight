"""Cars, van, bus, food truck and the three kinds of rail car. All generic: no makes, badges or operator logos.

A road vehicle has one skin: a surface addressed by position around the plan outline (u) and height (y). Arches, lights, shut
lines and trim are all cut from or laid on that surface, so they follow its curves. +X is the right-hand (kerb) side.
"""
import math

import numpy as np

from props_lib import Prop, arc, bezier, circle, corner_normals, prop, rrect, spline, unit, variant, vec


def curve(pts):
    """Smooth monotone interpolation through (t, value) points; flat beyond the ends."""
    t = np.array([q[0] for q in pts], float)
    v = np.array([q[1] for q in pts], float)
    d = np.diff(v) / np.diff(t)
    m = np.empty(len(t))
    m[0], m[-1] = d[0], d[-1]
    for i in range(1, len(t) - 1):
        m[i] = 0 if d[i - 1] * d[i] <= 0 else 2 * d[i - 1] * d[i] / (d[i - 1] + d[i])

    def f(x):
        if x <= t[0]:
            return float(v[0])
        if x >= t[-1]:
            return float(v[-1])
        i = int(np.searchsorted(t, x) - 1)
        h = t[i + 1] - t[i]
        s = (x - t[i]) / h
        return float((1 + 2 * s) * (1 - s) ** 2 * v[i] + s * (1 - s) ** 2 * h * m[i] + s * s * (3 - 2 * s) * v[i + 1] + s * s * (s - 1) * h * m[i + 1])
    return f


class Skin:
    """Faces of several materials whose normals are smoothed together."""

    def __init__(self, angle=38):
        self.v, self.index, self.faces, self.mats, self.angle = [], {}, [], [], angle

    def _id(self, q):
        k = tuple(int(round(float(c) * 10000)) for c in q)
        if k not in self.index:
            self.index[k] = len(self.v)
            self.v.append(tuple(float(c) for c in q))
        return self.index[k]

    def face(self, pts, mat, both=True):
        """Counter-clockwise from outside. both adds the mirror image at -x."""
        for s in ((1, -1) if both else (1,)):
            f = [self._id((q[0] * s, q[1], q[2])) for q in pts]
            f = [a for i, a in enumerate(f) if a != f[i - 1]]
            if len(set(f)) < 3:
                continue
            self.faces.append(tuple(f if s > 0 else f[::-1]))
            self.mats.append(mat)

    def grid(self, P, mat, flip=False, both=True):
        """P[i][j] points; mat is a name or a function of the cell, which may return None for a hole."""
        for i in range(len(P) - 1):
            for j in range(len(P[0]) - 1):
                m = mat(i, j) if callable(mat) else mat
                if m is None:
                    continue
                q = [P[i][j], P[i + 1][j], P[i + 1][j + 1], P[i][j + 1]]
                self.face(q[::-1] if flip else q, m, both)

    def emit(self, p, var=None):
        if p.skip or not self.faces:
            return
        v = np.array(self.v)
        n, _, cv, start, sizes, _, _ = corner_normals(v, self.faces, self.angle)
        for m in dict.fromkeys(self.mats):
            pts, nrm, fs = [], [], []
            for i, f in enumerate(self.faces):
                if self.mats[i] == m:
                    s, k = start[i], sizes[i]
                    fs.append(tuple(range(len(pts), len(pts) + k)))
                    pts += list(v[cv[s:s + k]])
                    nrm += list(n[s:s + k])
            p.add(np.array(pts), fs, mat=m, normals=np.array(nrm), var=var)


def coons(a, b, c, d):
    """Surface between edges a (start side), b (end side), both of n points, and c (first ends), d (last ends), both of m points."""
    a, b, c, d = (np.asarray(e, float) for e in (a, b, c, d))
    m, n = len(c), len(a)
    out = np.empty((m, n, 3))
    for i in range(m):
        s = i / (m - 1)
        for j in range(n):
            t = j / (n - 1)
            out[i, j] = (1 - s) * a[j] + s * b[j] + (1 - t) * c[i] + t * d[i] - ((1 - s) * (1 - t) * a[0] + (1 - s) * t * a[-1] + s * (1 - t) * b[0] + s * t * b[-1])
    return out


def seam(skin, outer, inner, mat):
    """Closes the gap between two lines that both run round the car from the middle of the front to the middle of the rear."""
    outer, inner = [np.asarray(q, float) for q in outer], [np.asarray(q, float) for q in inner]
    zm = (inner[0][2] + inner[-1][2]) / 2
    turn = lambda q: math.atan2(q[0], zm - q[2])  # noqa: E731
    i = j = 0
    while i < len(outer) - 1 or j < len(inner) - 1:
        if j == len(inner) - 1 or (i < len(outer) - 1 and turn(outer[i + 1]) <= turn(inner[j + 1])):
            f = [inner[j], outer[i + 1], outer[i]]
            i += 1
        else:
            f = [inner[j], inner[j + 1], outer[i]]
            j += 1
        skin.face(f, mat)       # looks up, or at the cabin where the foot of the cabin lies under the edge


class Body:
    """The lower skin of a road vehicle."""

    def __init__(self, outline, side, front, rear, top, sill, arches=(), flare=0.012):
        P = np.array([tuple(q) for q in spline([(x, z) for x, z in outline], 12)])
        P[0, 0] = P[-1, 0] = 0.0
        self.P = P
        self.L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        self.side, self.front, self.rear, self.top, self.sill = curve(side), curve(front), curve(rear), curve(top), curve(sill)
        self.arches, self.flare = arches, flare          # (z, y, radius)
        k = int(np.argmax(P[:, 0]))
        self.kmax = k

    def uz(self, z):
        """Position on the side at length z."""
        return float(np.interp(z, self.P[:, 1], self.L))

    def ux(self, x, rear=False):
        k = self.kmax
        if rear:
            return float(np.interp(-x, -self.P[k:, 0], self.L[k:]))
        return float(np.interp(x, self.P[:k + 1, 0], self.L[:k + 1]))

    def at(self, u):
        x = np.interp(u, self.L, self.P[:, 0])
        z = np.interp(u, self.L, self.P[:, 1])
        e = 0.03
        a, b = max(0, u - e), min(self.L[-1], u + e)
        d = np.array([np.interp(b, self.L, self.P[:, 0]) - np.interp(a, self.L, self.P[:, 0]), np.interp(b, self.L, self.P[:, 1]) - np.interp(a, self.L, self.P[:, 1])])
        d /= np.linalg.norm(d)
        n = np.array([d[1], -d[0]])
        if u < 1e-6:
            n = np.array([0.0, -1.0])
        elif u > self.L[-1] - 1e-6:
            n = np.array([0.0, 1.0])
        return x, z, n

    def arch(self, z):
        """Lower edge of the skin at length z."""
        y = self.sill(z)
        for zc, yc, r in self.arches:
            d = abs(z - zc)
            if d <= r + 1e-6:
                y = max(y, yc + math.sqrt(max(0, r * r - d * d)))
        return y

    def S(self, u, y, off=0.0):
        x, z, n = self.at(u)
        w = n * n
        i = w[0] * self.side(y) + (w[1] * self.front(y) if n[1] < 0 else w[1] * self.rear(y))
        for zc, yc, r in self.arches:
            e = math.hypot(z - zc, y - yc) - r
            if n[0] > 0.5:
                i -= self.flare * math.exp(-(e / 0.055) ** 2)
        q = np.array([x, z]) + n * (off - i)
        return np.array([max(0.0, q[0]) if u > 0 and u < self.L[-1] else 0.0, y, q[1]])

    def ytop(self, u):
        return self.top(self.at(u)[1])

    def rows(self, u, fr, gap):
        z = self.at(u)[1]
        y0 = self.arch(z) if self.at(u)[2][0] > 0.5 else self.sill(z)
        y1 = self.ytop(u)
        b = self.sill(z)
        ys = [max(b + (y1 - b) * f, y0 + gap * k) for k, f in enumerate(fr)]
        ys[-1] = y1
        for k in range(len(ys) - 2, -1, -1):
            ys[k] = min(ys[k], ys[k + 1] - gap * 0.4)
        ys[0] = min(ys[0], y0) if y0 <= b + 1e-6 else y0
        return ys

    def patch(self, p, us, lo, hi, nv, off, mat, both=True, smooth=60):
        """Trim laid on the skin. lo and hi are heights, or functions of the fraction along us."""
        n = len(us)
        f = lambda e, t: e(t) if callable(e) else e  # noqa: E731
        G = [[self.S(u, f(lo, i / max(1, n - 1)) + (f(hi, i / max(1, n - 1)) - f(lo, i / max(1, n - 1))) * j / nv, off) for j in range(nv + 1)] for i, u in enumerate(us)]
        s = Skin(smooth)
        s.grid(G, mat, flip=True, both=both)
        s.emit(p)

    def line(self, p, pts, w=0.006, off=0.0016, mat="plastic_black", both=True):
        """Shut line through (u, y) points."""
        s = Skin(60)
        Q = [np.array(q, float) for q in pts]
        # Short steps, or the strip would cut through the bulge of the panel.
        fine = []
        for a, c in zip(Q, Q[1:]):
            k = max(1, int(math.ceil(max(abs(c[1] - a[1]) / 0.055, abs(c[0] - a[0]) / 0.30))))
            fine += [a + (c - a) * i / k for i in range(k)]
        Q = fine + [Q[-1]]
        rows = []
        for i, q in enumerate(Q):
            t = unit((Q[min(i + 1, len(Q) - 1)] - Q[max(i - 1, 0)]))
            n = np.array([-t[1], t[0]]) * w / 2
            rows.append([self.S(q[0] + n[0], q[1] + n[1], off), self.S(q[0] - n[0], q[1] - n[1], off)])
        a, b, c = rows[0][0], rows[0][1], rows[1][0]
        nrm = np.cross(b - a, c - a)
        x, z, n2 = self.at(Q[0][0])
        flip = nrm[0] * n2[0] + nrm[2] * n2[1] > 0
        s.grid(rows, mat, flip=flip, both=both)
        s.emit(p)


def wheel(p, c, r, w, side, rim="metal_brushed", spokes=5, k=0.64):
    """Road wheel; side is +1 when its outer face looks to +X."""
    h, q = w / 2, r * k
    with p.at(c, rz=-90 * side):
        seg = (18, 9, 6)[min(p.lod, 2)]
        if p.lod == 0:
            p.lathe([(q, -h * 0.8), (r - 0.03, -h), (r, -h + 0.028), (r, h - 0.028), (r - 0.012, h - 0.008), (r - 0.05, h), (q + 0.008, h * 0.90), (q, h * 0.74)], seg=seg, rm=r, mat="prop_tire", smooth=50)
            with p.use(rim):
                p.lathe([(q * 0.955, h * 0.70), (q * 1.004, h * 0.86)][::-1], seg=seg, rm=r, smooth=40)
                p.lathe([(q * 0.90, h * 0.10), (q * 0.955, h * 0.70)][::-1], seg=seg, rm=r, smooth=60)
                for i in range(spokes):
                    with p.at((0, 0, 0), ry=360 * i / spokes):
                        for s in (-1, 1):
                            a, b = 0.030, q * 0.965
                            v = [(a, h * 0.62, s * 0.010), (a, h * 0.62, s * 0.048), (b, h * 0.74, s * 0.075), (b, h * 0.74, s * 0.034)]
                            lo = [(x, y - 0.03, z) for x, y, z in v]
                            f = [(0, 1, 2, 3), (0, 3, 7, 4), (1, 5, 6, 2)]
                            p.add(v + lo, f if s > 0 else [e[::-1] for e in f], smooth=20)
                p.cyl((0, h * 0.2, 0), (0, h * 0.70, 0), 0.058, 0.050, seg=10, caps=(False, True))
            p.add([(q * 0.95 * math.cos(2 * math.pi * i / 12), h * 0.12, -q * 0.95 * math.sin(2 * math.pi * i / 12)) for i in range(12)], [tuple(range(12))], mat="plastic_black")
        else:
            ring = lambda rr, y: [(rr * math.cos(2 * math.pi * i / seg), y, -rr * math.sin(2 * math.pi * i / seg)) for i in range(seg)]  # noqa: E731
            v = ring(r, -h) + ring(r, h) + ring(q, h)
            f = [(i, (i + 1) % seg, seg + (i + 1) % seg, seg + i) for i in range(seg)] + [(seg + i, seg + (i + 1) % seg, 2 * seg + (i + 1) % seg, 2 * seg + i) for i in range(seg)]
            p.add(v, f, mat="prop_tire", smooth=45)
            p.add(ring(q, h * 0.9), [tuple(range(seg))], mat=rim)


def well(p, b, zc, yc, r, inner=0.48, n=8):
    """Black lining of a wheel arch."""
    s = Skin(60)
    a = [math.pi * i / n for i in range(n + 1)]
    pts = [(zc - r * math.cos(t), yc + r * math.sin(t)) for t in a]
    pts = [(pts[0][0] - 0.02, b.sill(zc))] + pts + [(pts[-1][0] + 0.02, b.sill(zc))]
    G = [[b.S(b.uz(z), max(y, 0.05)) - vec(0.006, 0, 0), vec(inner, y, z)] for z, y in pts]
    s.grid(G, "plastic_black")
    s.face([(inner, y, z) for z, y in pts], "plastic_black")
    s.emit(p)


def plate(p, c, ry, text="HSKY 26"):
    """Licence plate, 0.305 x 0.152 m."""
    with p.at(c, ry=ry):
        p.box((0, 0, 0), (0.31, 0.158, 0.012), b=0.002, mat="prop_sign_white", skip="+z")
        with p.fine():
            p.text(text, 0.058, (0, -0.010, -0.0068), mat="prop_sign_red", res=1, width=0.265)
            p.card((0, 0.056, -0.0066), 0.14, 0.012, mat="prop_paint_blue")


# ---------------------------------------------------------------- cars

def car(p, m, sp):
    """A passenger car from its measurements. m is the paint."""
    n = p.lod
    zf, zr, wy, wr, ww, track = sp["front_axle"], sp["rear_axle"], sp["wheel_r"], sp["wheel_r"], sp["wheel_w"], sp["track"]
    R = sp["arch_r"]
    b = Body(sp["outline"], sp["side"], sp["front"], sp["rear"], sp["top"], sp["sill"], [(zf, wy, R), (zr, wy, R)], sp.get("flare", 0.012))
    clad = sp.get("cladding")
    fr = ([0, 0.10, 0.27, 0.47, 0.66, 0.84, 0.95, 1.0], [0, 0.2, 0.52, 0.86, 1.0], [0, 0.55, 1.0])[n]
    gap = (0.024, 0.035, 0.05)[n]
    # Stations around the plan: front, front arch, doors, rear arch, rear.
    xs = ([0, 0.18, 0.36, 0.52, 0.66], [0, 0.42, 0.68], [0, 0.62])[n]
    na = (8, 4, 2)[n]
    ar = lambda zc: [zc - R - 0.016] + [zc - R * math.cos(math.pi * i / na) for i in range(na + 1)] + [zc + R + 0.016]  # noqa: E731
    zcorner = sp["corner"]
    front_side = ([zcorner, (zcorner + zf - R) / 2], [zcorner], [zcorner])[n]
    rear_side = ([(sp["corner_r"] + zr + R) / 2, sp["corner_r"]], [sp["corner_r"]], [sp["corner_r"]])[n]
    mid = ([sp["cowl"], -0.1, 0.32, 0.7], [sp["cowl"], 0.3], [sp["cowl"]])[n]
    us = [b.ux(x) for x in xs] + [b.uz(z) for z in front_side + ar(zf) + mid + ar(zr) + rear_side] + [b.ux(x, True) for x in xs[::-1]]
    us = sorted(set(round(u, 5) for u in us))
    us[0], us[-1] = 0.0, float(b.L[-1])
    skin = Skin(40)
    G = [[b.S(u, y) for y in b.rows(u, fr, gap)] for u in us]
    low = lambda i, j: "plastic_black" if clad and j < clad else m  # noqa: E731
    skin.grid(G, low, flip=True)
    # Bonnet and boot: patches between the top edges of the skin and a crowned centre line.
    top = [g[-1] for g in G]
    zs = [q[2] for q in top]
    ic = min(range(len(us)), key=lambda i: abs(us[i] - b.uz(front_side[0])))
    iw = min(range(len(us)), key=lambda i: abs(us[i] - b.uz(sp["cowl"])))

    def lid(side_edge, end_edge, y_end, crown, tuck):
        """side_edge runs from the end corner to the cabin, end_edge from the centre to that corner."""
        k = len(side_edge)
        far = side_edge[-1]
        c0 = end_edge[0]
        centre = []
        for i in range(k):
            s = i / (k - 1)
            z = c0[2] + (far[2] - c0[2]) * s
            y = c0[1] + (y_end - c0[1]) * (1 - (1 - s) ** 1.7) + crown * math.sin(math.pi * min(1, s * 1.15)) * 0.4
            centre.append((0, y, z))
        across = [(far[0] * t, y_end + (far[1] - y_end) * t ** 2.6, far[2] + tuck * (1 - t * t)) for t in [j / (len(end_edge) - 1) for j in range(len(end_edge))]]
        centre[-1] = across[0]
        return coons(end_edge, across, centre, side_edge)
    hood = lid(top[ic:iw + 1], top[:ic + 1], sp["cowl_y"], sp["crown"], -0.06)
    skin.grid(hood, m)
    # Where every edge has the same number of points, the grid runs (length, width).
    if sp.get("deck"):
        id_ = min(range(len(us)), key=lambda i: abs(us[i] - b.uz(sp["deck"])))
        ir = min(range(len(us)), key=lambda i: abs(us[i] - b.uz(rear_side[-1])))
        id_ = min(id_, ir - 1)
        deck = lid(top[id_:ir + 1][::-1], top[ir:][::-1], sp["deck_y"], sp["crown"], 0.05)
        skin.grid(deck, m, flip=True)
    # Cabin: a second ring from the belt to the roof edge.
    cab = sp["cab"]
    side_cols = cab["side"] if n == 0 else [c for c in cab["side"] if c[3] != "mid"]
    screen, back = (cab["screen"], cab["back"]) if n < 2 else ([cab["screen"][0], cab["screen"][-1]], [cab["back"][0], cab["back"][-1]])
    cols = [("w", *c[:3]) for c in screen] + [("s", *c[:3]) for c in side_cols] + [("r", *c[:3]) for c in back]
    kind = ["mid"] * (len(screen) - 1) + ["g1"] + [c[3] for c in side_cols] + ([c[3] for c in back] if len(back[0]) > 3 else ["g0"] + ["mid"] * (len(back) - 1))
    ts = ([0, 0.085, 0.36, 0.66, 0.915, 1.0], [0, 0.085, 0.915, 1.0], [0, 0.10, 1.0])[n]

    def cabin(col, t):
        k, B, T, bulge = col
        B, T = vec(B), vec(T)
        q = B + (T - B) * t
        a = 4 * t * (1 - t) * bulge
        if k == "s":
            q = q + vec(a + (0.034 if t == 0 else 0), 0, 0)
        elif k == "w":
            q = q + vec(0, a * 0.7, -a * 0.7)
        else:
            q = q + vec(0, a * 0.7, a * 0.7)
        return q
    C = [[cabin(c, t) for t in ts] for c in cols]
    nw, ns = len(screen), len(side_cols)
    last = len(ts) - 2
    glass_rows = range(1, last) if n < 2 else [1]

    def is_glass(i, j):
        return j in glass_rows and kind[i] in ("g0", "mid") and kind[i + 1] in ("mid", "g1")

    def cab_mat(i, j):
        if is_glass(i, j):
            return None if n == 0 else "prop_glass_dark"
        if j == 0 and (i < nw - 1):
            return "plastic_black"
        if kind[i] == "g1" and kind[i + 1] == "g0" and cols[i][0] == "s" == cols[i + 1][0]:
            return "plastic_black"
        return m
    skin.grid(C, cab_mat, flip=True)
    if sp.get("deck"):          # the ledge between the lower body and the foot of the cabin, all the way round
        seam(skin, [*hood[-1], *top[iw + 1:id_], *deck[-1][::-1]], [c[0] for c in C], m)
    ed = [c[-1] for c in C]
    i0, i1 = nw, nw + ns - 1
    # Roof between the front, side and rear edges, crowned.
    k = i1 - i0 + 1
    fr_e, sd_e, rr_e = ed[:i0 + 1], ed[i0:i1 + 1], ed[i1:][::-1]
    cl = []
    rf = curve(cab["roof"])
    for i in range(k):
        z = fr_e[0][2] + (rr_e[0][2] - fr_e[0][2]) * i / (k - 1)
        cl.append((0, rf(z) if 0 < i < k - 1 else (fr_e[0] if i == 0 else rr_e[0])[1], z))
    if len(fr_e) == len(rr_e):
        skin.grid(coons(fr_e, rr_e, cl, sd_e), cab.get("roof_mat", m))
    skin.emit(p)

    if n == 0:
        # Recessed panes with black seals, and a dark lining so that the far side can be seen from inside.
        i = 0
        while i < len(C) - 1:
            if not is_glass(i, 1):
                i += 1
                continue
            e = i
            while e < len(C) - 1 and is_glass(e, 1):
                e += 1
                if kind[e] == "g1":
                    break
            rows = list(range(1, last + 1))
            loop = [(a, rows[0]) for a in range(i, e + 1)] + [(e, r) for r in rows[1:]] + [(a, rows[-1]) for a in range(e - 1, i - 1, -1)] + [(i, r) for r in rows[-2:0:-1]]
            side = cols[i][0]
            d = {"w": vec(0, -0.5, 0.86), "s": vec(-1, -0.3, 0), "r": vec(0, -0.5, -0.86)}[side] * 0.011
            for mir in (1, -1):
                M = vec(mir, 1, 1)
                centre_line = i == 0 or (e == len(C) - 1 and kind[e] == "mid")
                out = [C[a][r] * M for a, r in loop]
                inn = [C[a][r] * M + d * M for a, r in loop]
                fs = []
                L_ = len(loop)
                for q in range(L_):
                    a, c = loop[q], loop[(q + 1) % L_]
                    if centre_line and a[0] == c[0] and a[0] in (0, len(C) - 1):
                        continue
                    f = (q, (q + 1) % L_, L_ + (q + 1) % L_, L_ + q)
                    w = [(out + inn)[e_] for e_ in f]
                    # Seals look into the opening.
                    fs.append(f if np.cross(w[1] - w[0], w[3] - w[0]) @ (np.mean(out, 0) - w[0]) > 0 else f[::-1])
                p.add(out + inn, fs, mat="rubber_black", smooth=30)
            gs = Skin(60)
            gs.grid([[C[a][r] + d for r in rows] for a in range(i, e + 1)], "car_glass", flip=True)
            gs.emit(p)
            i = e
        lin = Skin(50)
        inn = vec(-0.022, -0.012, 0)
        lin.grid([[C[a][r] + inn * (1 if cols[a][0] == "s" else 0.4) for r in range(len(ts))] for a in range(len(C))], lambda i, j: None if is_glass(i, j) else "plastic_black", flip=False)
        rows = coons(fr_e, rr_e, cl, sd_e)
        lin.grid((np.asarray(rows) - vec(0, 0.03, 0))[::3] if len(rows) > 6 else np.asarray(rows) - vec(0, 0.03, 0), "fabric_grey", flip=True)
        lin.emit(p)
        interior(p, sp)

    # Wheels, wells and floor.
    for zc in (zf, zr):
        if n < 2:
            well(p, b, zc, wy, R + 0.006, inner=track - ww / 2 - 0.08, n=(8, 4)[n])
        for s in (-1, 1):
            wheel(p, (s * track, wy, zc), wr, ww, s, sp.get("rim", "metal_brushed"), sp.get("spokes", 5))
    y = b.sill(0) + 0.012
    x = b.S(b.uz(0.3), y)[0] - 0.02
    p.quad((-x, y, zr - R), (-x, y, zf + R), (x, y, zf + R), (x, y, zr - R), mat="plastic_black")
    p.quad((-0.45, y, zf + R), (-0.45, y, -sp["L"] / 2 + 0.12), (0.45, y, -sp["L"] / 2 + 0.12), (0.45, y, zf + R), mat="plastic_black")
    p.quad((-0.45, y, sp["L"] / 2 - 0.12), (-0.45, y, zr - R), (0.45, y, zr - R), (0.45, y, sp["L"] / 2 - 0.12), mat="plastic_black")
    sp["trim"](p, b, m, sp, C)
    for c, s in sp["boxes"]:
        p.col(c, s, "metal")


def interior(p, sp):
    """Seats, dash and wheel, only at LOD0."""
    y0, zs = sp["seat_y"], sp["seat_z"]
    with p.use("fabric_grey"):
        for x in (-0.37, 0.37):
            p.box((x, y0 + 0.02, zs), (0.50, 0.16, 0.50), b=0, skip="-y")
            p.box((x, y0 + 0.34, zs + 0.27), (0.48, 0.60, 0.13), b=0, rx=14, skip="-y", top=(0.86, 0.8))
            p.box((x, y0 + 0.70, zs + 0.36), (0.25, 0.16, 0.09), b=0, rx=10)
        for z in sp["rear_seats"]:
            p.box((0, y0 + 0.02, z), (1.24, 0.17, 0.48), b=0, skip="-y")
            p.box((0, y0 + 0.31, z + 0.28), (1.24, 0.54, 0.12), b=0, rx=18, skip="-y")
    with p.use("plastic_black"):
        z = sp["dash_z"]
        p.box((0, y0 + 0.36, z), (1.40, 0.22, 0.46), b=0, top=(1, 0.75), lean=(0, -0.04))
        p.box((0, y0 + 0.10, zs - 0.05), (0.20, 0.26, 0.95), b=0, skip="-y")
        with p.at((-0.37, y0 + 0.44, z + 0.34), rx=-66):
            p.tube(circle3(0.185, 10), 0.013, seg=4, closed=True)
            p.box((0, 0, 0), (0.33, 0.018, 0.06), b=0)
        x = sp["door_x"]
        for s in (-1, 1):       # door cards
            q = [(s * x, sp["belt"] + 0.0, zs - 0.75), (s * x, 0.30, zs - 0.75), (s * x, 0.30, sp["cabin_end"]), (s * x, sp["belt"] + 0.02, sp["cabin_end"])]
            p.add(q, [(0, 1, 2, 3) if s < 0 else (3, 2, 1, 0)], mat="plastic_black")
        p.quad((-x, 0.32, sp["cabin_end"]), (-x, 0.32, z), (x, 0.32, z), (x, 0.32, sp["cabin_end"]), mat="fabric_grey")
        if sp["rear_seats"]:
            a, c, y = sp["cabin_end"] - 0.02, sp["rear_seats"][-1] + 0.36, sp["belt"] + 0.02
            p.quad((-x, y + 0.01, a), (-x, y, c), (x, y, c), (x, y + 0.01, a), mat="plastic_black")


def circle3(r, n):
    return [(r * math.cos(2 * math.pi * i / n), 0, r * math.sin(2 * math.pi * i / n)) for i in range(n)]


def mirrors(p, c, m, s=(0.16, 0.12, 0.10)):
    for k in (-1, 1):
        x, y, z = c
        if p.lod == 0:
            p.rbox((k * (x + 0.10), y + 0.03, z), s, 0.035, mat=m)
            p.box((k * (x + 0.10), y + 0.03, z + s[2] / 2 + 0.001), (s[0] - 0.03, s[1] - 0.03, 0.004), b=0, mat="mirror")
            p.box((k * (x + 0.01), y - 0.015, z + 0.01), (0.10, 0.03, 0.05), b=0.004, mat="plastic_black")
        elif p.lod == 1:
            p.box((k * (x + 0.09), y + 0.02, z), (s[0] + 0.03, s[1], s[2]), mat=m)


def fin(p, c, m):
    p.box((c[0], c[1] + 0.02, c[2]), (0.030, 0.045, 0.12), b=0, mat=m, top=(0.4, 0.35), lean=(0, 0.035), skip="-y")


def handles(p, b, zs, y, m, right_only=False):
    with p.fine():
        for z in zs:
            for k in (-1, 1):
                q = b.S(b.uz(z), y, 0.012)
                p.box((k * q[0], y, z), (0.022, 0.026, 0.17), b=0.005, mat=m)


def sedan_trim(p, b, m, sp, C):
    n = p.lod
    q = lambda *z: [b.uz(v) for v in z]  # noqa: E731
    fx = lambda *x: [b.ux(v) for v in x]  # noqa: E731
    rx = lambda *x: [b.ux(v, True) for v in x]  # noqa: E731
    span = lambda a, c, k: list(np.linspace(a, c, k + 1))  # noqa: E731
    # Headlamps wrap round the corner: dark lens with a bright element.
    a, c = b.ux(0.44), b.uz(-1.93)
    b.patch(p, span(a, c, (7, 3, 2)[n]), curve([(0, 0.605), (0.55, 0.625), (1, 0.70)]), curve([(0, 0.665), (0.4, 0.70), (1, 0.755)]), (2, 1, 1)[n], 0.004, "prop_glass_dark")
    with p.fine(2):
        b.patch(p, span(a + 0.02, a + (c - a) * 0.72, (5, 2, 1)[n]), curve([(0, 0.628), (1, 0.672)]), curve([(0, 0.650), (1, 0.700)]), 1, 0.0065, "prop_headlight")
    # Grille, lower intake and fog lamps.
    b.patch(p, fx(0, 0.22, 0.40), curve([(0, 0.470), (1, 0.500)]), curve([(0, 0.630), (1, 0.640)]), (4, 1, 1)[n], 0.006, "plastic_black")
    b.patch(p, fx(0, 0.25, 0.50, 0.66), curve([(0, 0.245), (1, 0.275)]), curve([(0, 0.350), (1, 0.315)]), (3, 1, 1)[n], 0.006, "plastic_black")
    with p.fine():
        for k in range(4):
            y = 0.500 + 0.036 * k
            b.patch(p, fx(0, 0.22, 0.385), y, y + 0.009, 1, 0.012, "chrome")
        b.patch(p, fx(0.60, 0.70), 0.355, 0.385, 1, 0.006, "prop_headlight")
        # Shut lines: bonnet, doors, boot, fuel flap.
        b.line(p, [(u, b.ytop(u) - 0.012) for u in q(-2.02, -1.7, -1.4, -1.1, -0.80)])
        b.line(p, [(b.uz(-0.80), b.ytop(b.uz(-0.80)) - 0.012), (b.uz(-0.74), 0.74), (b.uz(-0.72), 0.50), (b.uz(-0.74), 0.27)])
        b.line(p, [(b.uz(0.30), 0.93), (b.uz(0.30), 0.60), (b.uz(0.29), 0.27)])
        b.line(p, [(b.uz(1.22), 0.95), (b.uz(1.10), 0.83), (b.uz(0.985), 0.68), (b.uz(0.94), 0.50), (b.uz(0.925), 0.27)])
        b.line(p, [(u, 0.27) for u in q(-0.74, -0.2, 0.3, 0.925)])
        b.line(p, [(u, 0.735) for u in rx(0.42, 0.21, 0.0)], both=True)
        z0, y0 = 1.62, 0.80
        ring = [(b.uz(z0 + 0.075 * math.cos(t)), y0 + 0.075 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 9)]
        b.line(p, ring, w=0.004)
    handles(p, b, (0.14, 1.02), 0.775, m)
    # Chrome strip under the side windows.
    # Tail lamps.
    a, c = b.uz(1.98), b.ux(0.40, True)
    b.patch(p, span(a, c, (7, 3, 2)[n]), curve([(0, 0.80), (0.5, 0.775), (1, 0.785)]), curve([(0, 0.875), (0.5, 0.905), (1, 0.900)]), (2, 1, 1)[n], 0.004, "prop_taillight")
    with p.fine():
        b.patch(p, span(a + 0.14, c - 0.03, 5), 0.818, 0.832, 1, 0.0065, "prop_lens_red")
        b.patch(p, rx(0.38, 0.20, 0.0), 0.845, 0.857, 1, 0.006, "chrome")
    b.patch(p, rx(0.70, 0.45, 0.2, 0.0), 0.262, curve([(0, 0.335), (1, 0.375)]), 1, 0.004, "plastic_black")
    with p.fine():
        for k in (-1, 1):
            e = b.S(b.ux(0.52, True), 0.285, 0)
            p.cyl((k * 0.52, 0.275, e[2] - 0.12), (k * 0.52, 0.275, e[2] + 0.012), 0.036, seg=10, mat="chrome", caps=(False, False))
            p.cyl((k * 0.52, 0.275, e[2] - 0.02), (k * 0.52, 0.275, e[2] - 0.01), 0.034, seg=10, mat="plastic_black")
    with p.fine(2):
        e = b.S(0.0, 0.42, 0.012)
        plate(p, (0, 0.415, e[2]), 0)
        e = b.S(float(b.L[-1]), 0.66, 0.010)
        plate(p, (0, 0.655, e[2]), 180, "NOR 1898")
    mirrors(p, (0.80, 0.985, -0.44), m)
    with p.fine():
        for x0, x1 in ((-0.62, -0.08), (0.02, 0.56)):
            p.box(((x0 + x1) / 2, 0.985, -0.80 + 0.04), (x1 - x0, 0.012, 0.016), b=0, mat="plastic_black", ry=-3)
        fin(p, (0, 1.425, 1.0), m)


SEDAN = dict(
    L=4.78, front_axle=-1.43, rear_axle=1.38, wheel_r=0.335, wheel_w=0.225, track=0.79, arch_r=0.378, corner=-2.06, corner_r=2.06, cowl=-0.80, cowl_y=0.985, crown=0.02,
    deck=1.80, deck_y=1.060,
    outline=[(0, -2.39), (0.33, -2.375), (0.60, -2.31), (0.765, -2.19), (0.845, -2.02), (0.885, -1.78), (0.905, -1.43), (0.912, -0.9), (0.918, 0.0), (0.918, 0.8), (0.912, 1.38), (0.895, 1.75),
             (0.86, 2.05), (0.785, 2.235), (0.62, 2.335), (0.34, 2.38), (0, 2.39)],
    side=[(0.19, 0.075), (0.25, 0.030), (0.36, 0.016), (0.52, 0.010), (0.70, 0.0), (0.78, 0.004), (0.86, 0.018), (0.92, 0.046), (0.96, 0.080), (1.02, 0.12)],
    front=[(0.19, 0.13), (0.25, 0.055), (0.34, 0.012), (0.42, 0.0), (0.52, 0.010), (0.62, 0.038), (0.69, 0.082), (0.74, 0.15), (0.78, 0.24)],
    rear=[(0.22, 0.15), (0.30, 0.045), (0.42, 0.004), (0.54, 0.0), (0.62, 0.028), (0.72, 0.055), (0.86, 0.050), (0.95, 0.045), (1.00, 0.075), (1.06, 0.14)],
    top=[(-2.4, 0.725), (-2.2, 0.745), (-1.9, 0.805), (-1.43, 0.880), (-0.80, 0.935), (0.3, 0.950), (1.38, 0.985), (1.9, 1.010), (2.2, 1.018), (2.4, 1.020)],
    sill=[(-2.4, 0.215), (-1.9, 0.205), (-1.0, 0.200), (1.0, 0.200), (1.9, 0.235), (2.4, 0.265)],
    cab=dict(
        screen=[((0, 0.955, -0.94), (0, 1.405, -0.05), 0.030), ((0.32, 0.950, -0.92), (0.27, 1.402, -0.04), 0.030), ((0.60, 0.940, -0.84), (0.49, 1.390, 0.0), 0.026)],
        side=[((0.735, 0.925, -0.745), (0.575, 1.365, 0.045), 0.012, "a"), ((0.795, 0.925, -0.60), (0.600, 1.366, 0.12), 0.018, "g0"), ((0.812, 0.930, -0.16), (0.612, 1.378, 0.21), 0.022, "mid"),
              ((0.815, 0.935, 0.27), (0.615, 1.380, 0.30), 0.024, "g1"), ((0.815, 0.935, 0.345), (0.615, 1.380, 0.365), 0.024, "g0"), ((0.808, 0.945, 0.82), (0.608, 1.370, 0.66), 0.022, "mid"),
              ((0.775, 0.960, 1.36), (0.585, 1.345, 0.96), 0.014, "g1"), ((0.700, 0.975, 1.72), (0.545, 1.325, 1.12), 0.008, "c")],
        back=[((0.56, 0.985, 1.80), (0.46, 1.335, 1.15), 0.014), ((0.30, 0.990, 1.86), (0.25, 1.342, 1.17), 0.018), ((0, 0.992, 1.88), (0, 1.345, 1.18), 0.018)],
        roof=[(-0.05, 1.405), (0.15, 1.435), (0.40, 1.450), (0.70, 1.440), (1.18, 1.345)]),
    seat_y=0.46, seat_z=0.10, rear_seats=[0.98], dash_z=-0.62, door_x=0.80, belt=0.94, cabin_end=1.70, trim=sedan_trim,
    boxes=[((0, 0.56, 0), (1.74, 0.74, 4.60)), ((0, 1.17, 0.45), (1.28, 0.48, 1.90))])


def suv_trim(p, b, m, sp, C):
    n = p.lod
    q = lambda *z: [b.uz(v) for v in z]  # noqa: E731
    fx = lambda *x: [b.ux(v) for v in x]  # noqa: E731
    rx = lambda *x: [b.ux(v, True) for v in x]  # noqa: E731
    span = lambda a, c, k: list(np.linspace(a, c, k + 1))  # noqa: E731
    a, c = b.ux(0.46), b.uz(-1.88)
    b.patch(p, span(a, c, (6, 3, 2)[n]), curve([(0, 0.745), (0.6, 0.765), (1, 0.835)]), curve([(0, 0.860), (0.5, 0.885), (1, 0.915)]), (2, 1, 1)[n], 0.004, "prop_glass_dark")
    with p.fine(2):
        b.patch(p, span(a + 0.015, a + (c - a) * 0.80, (5, 2, 1)[n]), curve([(0, 0.838), (1, 0.880)]), curve([(0, 0.850), (1, 0.895)]), 1, 0.0065, "prop_headlight")
        b.patch(p, span(a + 0.04, a + (c - a) * 0.42, (2, 1, 1)[n]), 0.768, 0.822, 1, 0.0065, "prop_headlight")
    b.patch(p, fx(0, 0.24, 0.43), curve([(0, 0.560), (1, 0.600)]), curve([(0, 0.850), (1, 0.862)]), 2 if n == 0 else 1, 0.005, "plastic_black")
    b.patch(p, fx(0, 0.25, 0.50, 0.68), 0.33, curve([(0, 0.46), (1, 0.42)]), 1, 0.005, "plastic_black")
    with p.fine():
        for k in range(3):
            y = 0.640 + 0.070 * k
            b.patch(p, fx(0, 0.22, 0.415), y, y + 0.022, 1, 0.014, "metal_galvanized")
        b.patch(p, fx(0, 0.25, 0.46), 0.300, 0.330, 1, 0.012, "metal_galvanized")
        b.patch(p, fx(0.62, 0.71), 0.455, 0.495, 1, 0.006, "prop_headlight")
        b.line(p, [(u, b.ytop(u) - 0.014) for u in q(-1.95, -1.6, -1.38, -1.1, -0.84)])
        b.line(p, [(b.uz(-0.80), b.ytop(b.uz(-0.80)) - 0.014), (b.uz(-0.72), 0.86), (b.uz(-0.69), 0.62), (b.uz(-0.70), 0.33)])
        b.line(p, [(b.uz(0.26), 1.05), (b.uz(0.26), 0.70), (b.uz(0.25), 0.33)])
        b.line(p, [(b.uz(1.20), 1.07), (b.uz(1.08), 0.95), (b.uz(0.92), 0.78), (b.uz(0.86), 0.58), (b.uz(0.85), 0.33)])
        b.line(p, [(u, 0.33) for u in q(-0.70, -0.2, 0.25, 0.85)])
        b.line(p, [(u, 0.66) for u in rx(0.70, 0.36, 0.0)])
        b.line(p, [(b.ux(0.76, True), 1.09), (b.ux(0.765, True), 0.86), (b.ux(0.70, True), 0.66)])
        ring = [(b.uz(1.66 + 0.08 * math.cos(t)), 0.90 + 0.08 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 9)]
        b.line(p, ring, w=0.004)
    handles(p, b, (0.09, 1.00), 0.92, m)
    a, c = b.uz(2.00), b.ux(0.52, True)
    b.patch(p, span(a, c, (6, 3, 2)[n]), curve([(0, 0.90), (1, 0.88)]), curve([(0, 1.03), (0.5, 1.055), (1, 1.05)]), (2, 1, 1)[n], 0.004, "prop_taillight")
    with p.fine():
        b.patch(p, span(a + 0.1, c - 0.03, 4), 0.955, 0.968, 1, 0.0065, "prop_lens_red")
        b.patch(p, rx(0.50, 0.25, 0.0), 0.990, 1.010, 1, 0.006, "metal_galvanized")
        b.patch(p, rx(0.74, 0.66), 0.50, 0.53, 1, 0.005, "prop_lens_red")
    with p.fine(2):
        e = b.S(0.0, 0.50, 0.012)
        plate(p, (0, 0.505, e[2]), 0, "DOG 617")
        e = b.S(float(b.L[-1]), 0.84, 0.010)
        plate(p, (0, 0.835, e[2]), 180, "ICY 02115")
        # Tailgate spoiler.
        p.box((0, 1.572, 1.935), (1.00, 0.024, 0.15), b=0.008, mat=m, rx=9)
        for s in (-1, 1):
            p.tube([(s * 0.565, 1.600, -0.10), (s * 0.60, 1.668, 0.06), (s * 0.60, 1.668, 1.30), (s * 0.56, 1.600, 1.50)], 0.012, seg=6, mat="plastic_black", bend=0.05, n=2)
    mirrors(p, (0.82, 1.115, -0.50), m, (0.17, 0.15, 0.11))
    with p.fine():
        for x0, x1 in ((-0.62, -0.08), (0.02, 0.56)):
            p.box(((x0 + x1) / 2, 1.112, -0.86), (x1 - x0, 0.012, 0.016), b=0, mat="plastic_black", ry=-3)
        fin(p, (0, 1.625, 1.62), m)


SUV = dict(
    L=4.70, front_axle=-1.38, rear_axle=1.31, wheel_r=0.365, wheel_w=0.235, track=0.80, arch_r=0.418, corner=-1.99, corner_r=2.02, cowl=-0.86, cowl_y=1.115, crown=0.025,
    deck=1.78, deck_y=1.12, cladding=2, spokes=6, rim="metal_galvanized",
    outline=[(0, -2.35), (0.36, -2.335), (0.64, -2.27), (0.80, -2.14), (0.87, -1.97), (0.905, -1.75), (0.925, -1.38), (0.932, -0.9), (0.935, 0), (0.935, 0.8), (0.93, 1.31), (0.92, 1.70),
             (0.90, 2.00), (0.84, 2.20), (0.67, 2.305), (0.36, 2.345), (0, 2.35)],
    side=[(0.22, 0.070), (0.30, 0.030), (0.42, 0.015), (0.60, 0.008), (0.80, 0.0), (0.92, 0.006), (1.00, 0.022), (1.06, 0.050), (1.10, 0.080), (1.16, 0.12)],
    front=[(0.22, 0.14), (0.30, 0.06), (0.42, 0.012), (0.54, 0.0), (0.70, 0.008), (0.82, 0.030), (0.90, 0.070), (0.96, 0.13), (1.02, 0.22)],
    rear=[(0.24, 0.14), (0.34, 0.04), (0.46, 0.0), (0.60, 0.004), (0.72, 0.030), (0.90, 0.045), (1.02, 0.050), (1.10, 0.075), (1.16, 0.12)],
    top=[(-2.36, 0.925), (-2.15, 0.945), (-1.9, 0.985), (-1.38, 1.030), (-0.86, 1.060), (0.3, 1.070), (1.31, 1.095), (2.0, 1.110), (2.36, 1.110)],
    sill=[(-2.36, 0.255), (-1.9, 0.240), (-1.0, 0.235), (1.0, 0.235), (1.9, 0.265), (2.36, 0.305)],
    cab=dict(
        screen=[((0, 1.085, -1.00), (0, 1.625, -0.28), 0.030), ((0.33, 1.080, -0.98), (0.29, 1.622, -0.27), 0.030), ((0.63, 1.070, -0.90), (0.53, 1.608, -0.22), 0.026)],
        side=[((0.765, 1.050, -0.80), (0.615, 1.580, -0.17), 0.012, "a"), ((0.815, 1.050, -0.64), (0.640, 1.590, -0.08), 0.018, "g0"), ((0.832, 1.055, -0.20), (0.655, 1.602, 0.04), 0.022, "mid"),
              ((0.835, 1.060, 0.22), (0.660, 1.606, 0.24), 0.024, "g1"), ((0.835, 1.060, 0.30), (0.660, 1.606, 0.31), 0.024, "g0"), ((0.832, 1.070, 0.75), (0.658, 1.602, 0.72), 0.022, "mid"),
              ((0.825, 1.080, 1.22), (0.650, 1.592, 1.13), 0.020, "g1"), ((0.820, 1.085, 1.33), (0.645, 1.588, 1.23), 0.018, "g0"), ((0.795, 1.095, 1.88), (0.630, 1.560, 1.64), 0.012, "g1"),
              ((0.740, 1.100, 2.05), (0.600, 1.545, 1.80), 0.008, "c")],
        back=[((0.62, 1.105, 2.13), (0.51, 1.560, 1.87), 0.014), ((0.33, 1.105, 2.18), (0.27, 1.572, 1.90), 0.018), ((0, 1.105, 2.19), (0, 1.575, 1.91), 0.018)],
        roof=[(-0.28, 1.625), (0, 1.665), (0.40, 1.688), (0.90, 1.684), (1.50, 1.650), (1.91, 1.575)]),
    seat_y=0.62, seat_z=0.06, rear_seats=[0.92], dash_z=-0.66, door_x=0.82, belt=1.06, cabin_end=2.0, trim=suv_trim,
    boxes=[((0, 0.65, 0), (1.78, 0.86, 4.54)), ((0, 1.36, 0.58), (1.36, 0.60, 2.60))])


def van_trim(p, b, m, sp, C):
    n = p.lod
    q = lambda *z: [b.uz(v) for v in z]  # noqa: E731
    fx = lambda *x: [b.ux(v) for v in x]  # noqa: E731
    rx = lambda *x: [b.ux(v, True) for v in x]  # noqa: E731
    span = lambda a, c, k: list(np.linspace(a, c, k + 1))  # noqa: E731
    a, c = b.ux(0.56), b.uz(-2.36)
    b.patch(p, span(a, c, (5, 2, 1)[n]), curve([(0, 0.76), (1, 0.86)]), curve([(0, 0.93), (1, 1.03)]), (2, 1, 1)[n], 0.004, "prop_glass_dark")
    with p.fine(2):
        b.patch(p, span(a + 0.03, a + (c - a) * 0.55, (3, 1, 1)[n]), curve([(0, 0.80), (1, 0.85)]), curve([(0, 0.895), (1, 0.95)]), 1, 0.0065, "prop_headlight")
    b.patch(p, fx(0, 0.28, 0.52), 0.66, 0.90, 2 if n == 0 else 1, 0.005, "plastic_black")
    b.patch(p, fx(0, 0.2, 0.4, 0.55, 0.68, 0.76) if n == 0 else fx(0, 0.42, 0.68, 0.76), 0.24, 0.52, (5, 3, 1)[n], 0.007, "plastic_black")
    with p.fine():
        for k in range(3):
            b.patch(p, fx(0, 0.26, 0.50), 0.70 + 0.065 * k, 0.72 + 0.065 * k, 1, 0.014, "metal_grey")
        b.line(p, [(b.uz(-1.60), 1.26), (b.uz(-1.52), 1.0), (b.uz(-1.42), 0.72), (b.uz(-1.40), 0.33)])
        b.line(p, [(b.uz(-0.66), 1.31), (b.uz(-0.66), 0.33)])
        b.line(p, [(u, 0.33) for u in q(-1.40, -1.0, -0.66)])
        b.line(p, [(b.uz(0.56), 1.31), (b.uz(0.56), 0.33)])
        b.line(p, [(u, 1.02) for u in q(0.56, 1.0, 1.5, 2.0, 2.55)], w=0.022, mat="plastic_black")
        b.line(p, [(0 + float(b.L[-1]), 0.40), (float(b.L[-1]), 1.32)], both=False)
        p.box((0, 0.40, 2.80), (1.78, 0.12, 0.10), b=0.012, mat="plastic_black")
        for s in (-1, 1):       # hinges
            for y in (0.62, 1.18, 1.95):
                p.box((s * (0.925 if y < 1.3 else 0.85), y, 2.735 if y < 1.3 else 2.70), (0.05, 0.06, 0.05), b=0.006, mat=m)
        p.box((0.10, 1.00, 2.775), (0.05, 0.18, 0.03), b=0.006, mat="plastic_black")
    handles(p, b, (-0.78, -0.55), 1.02, "plastic_black")
    a, c = b.uz(2.66), b.ux(0.905, True)
    b.patch(p, span(a, c, (3, 2, 1)[n]), 0.78, 1.20, (2, 1, 1)[n], 0.005, "prop_taillight")
    with p.fine(2):
        e = b.S(0.0, 0.58, 0.012)
        plate(p, (0, 0.585, e[2]), 0, "SNO 1026")
        plate(p, (-0.34, 0.70, 2.775), 180, "SNO 1026")
    mirrors(p, (0.955, 1.40, -1.46), "plastic_black", (0.17, 0.30, 0.10))
    with p.fine():
        for x0, x1 in ((-0.72, -0.05), (0.05, 0.72)):
            p.box(((x0 + x1) / 2, 1.335, -2.03), (x1 - x0, 0.014, 0.018), b=0, mat="plastic_black")


VAN = dict(
    L=5.53, front_axle=-1.87, rear_axle=1.43, wheel_r=0.345, wheel_w=0.225, track=0.86, arch_r=0.398, corner=-2.38, corner_r=2.60, cowl=-1.62, cowl_y=1.335, crown=0.02,
    deck=2.30, deck_y=1.33, rim="metal_grey", spokes=8,
    outline=[(0, -2.765), (0.40, -2.745), (0.70, -2.67), (0.87, -2.53), (0.935, -2.36), (0.965, -2.10), (0.985, -1.87), (1.0, -1.3), (1.0, 0), (1.0, 1.43), (1.0, 2.30), (0.995, 2.60),
             (0.975, 2.70), (0.90, 2.752), (0.50, 2.765), (0, 2.765)],
    side=[(0.22, 0.060), (0.32, 0.020), (0.50, 0.008), (0.80, 0.0), (1.10, 0.004), (1.25, 0.012), (1.33, 0.018), (1.40, 0.026)],
    front=[(0.22, 0.12), (0.32, 0.04), (0.50, 0.0), (0.70, 0.012), (0.90, 0.050), (1.02, 0.11), (1.10, 0.19), (1.20, 0.32)],
    rear=[(0.25, 0.050), (0.35, 0.010), (0.50, 0.0), (1.30, 0.004), (1.40, 0.010)],
    top=[(-2.77, 1.030), (-2.55, 1.060), (-2.20, 1.170), (-1.87, 1.240), (-1.45, 1.300), (-1.0, 1.330), (2.77, 1.330)],
    sill=[(-2.77, 0.245), (-2.0, 0.235), (2.0, 0.245), (2.77, 0.30)],
    cab=dict(
        screen=[((0, 1.300, -2.10), (0, 2.125, -1.38), 0.035), ((0.42, 1.295, -2.06), (0.38, 2.120, -1.36), 0.035), ((0.76, 1.275, -1.92), (0.69, 2.105, -1.29), 0.030)],
        side=[((0.900, 1.255, -1.74), (0.810, 2.085, -1.18), 0.012, "a"), ((0.950, 1.260, -1.56), (0.860, 2.080, -1.04), 0.014, "g0"), ((0.968, 1.280, -1.16), (0.876, 2.090, -0.90), 0.014, "mid"),
              ((0.972, 1.300, -0.74), (0.884, 2.100, -0.74), 0.014, "g1"), ((0.974, 1.310, -0.58), (0.890, 2.115, -0.58), 0.014, "c"), ((0.976, 1.310, 1.00), (0.895, 2.150, 1.00), 0.014, "c"),
              ((0.974, 1.310, 2.46), (0.890, 2.120, 2.43), 0.012, "c"), ((0.950, 1.310, 2.68), (0.850, 2.100, 2.64), 0.006, "c")],
        back=[((0.86, 1.310, 2.735), (0.76, 2.100, 2.695), 0.0, "g0"), ((0.09, 1.310, 2.750), (0.09, 2.110, 2.71), 0.0, "g1"), ((0, 1.310, 2.750), (0, 2.110, 2.71), 0.0, "c")],
        roof=[(-1.38, 2.125), (-0.9, 2.220), (0, 2.290), (1.2, 2.300), (2.2, 2.240), (2.71, 2.110)]),
    seat_y=0.86, seat_z=-0.95, rear_seats=[], dash_z=-1.62, door_x=0.94, belt=1.28, cabin_end=-0.62, trim=van_trim,
    boxes=[((0, 0.72, 0.0), (1.92, 0.98, 5.34)), ((0, 1.72, 0.52), (1.80, 1.02, 4.30))])


def register(name, paints, base_paint, spec, lods, note):
    prop(name, lods=lods, ao=0.6, dirt=0.35, rays=40, note=note)(lambda p: car(p, base_paint, spec))
    for k, m in paints.items():
        variant(f"{name}_{k}", name, {base_paint: m})


register("car_sedan", dict(black="car_black", white="car_white", red="car_red", blue="car_blue"), "car_silver", SEDAN, (17, 70, 350), "four-door sedan")
register("car_suv", dict(white="car_white", red="car_red", blue="car_blue", silver="car_silver"), "car_black", SUV, (18, 75, 350), "compact SUV")
register("van", dict(black="car_black", blue="car_blue"), "car_white", VAN, (20, 80, 380), "delivery van")


# ---------------------------------------------------------------- long vehicles

def section(side, roof):
    """Half cross-section. side runs up from the sill as (x, y), roof on to the centre line."""
    ys, xs = [q[1] for q in side], [q[0] for q in side]
    return dict(side=side, roof=roof, X=lambda y: float(np.interp(y, ys, xs)))


def wall(p, sec, z0, z1, holes, mat, zs=(), ys=(), inset=0.0, inner=False, lo=None, hi=None, var=None, bends=True):
    """One side wall, facing +X (or -X when inner), with rectangular holes (z0, z1, y0, y1). Small panels can skip the bends."""
    X = sec["X"]
    lo = sec["side"][0][1] if lo is None else lo
    hi = sec["side"][-1][1] if hi is None else hi
    cols = sorted({round(z, 4) for z in [z0, z1, *zs] + [z for h in holes for z in h[:2]] if z0 <= z <= z1})
    rows = sorted({round(y, 4) for y in [lo, hi, *ys] + [q[1] for q in sec["side"] if bends] + [y for h in holes for y in h[2:4]] if lo <= y <= hi})
    s = Skin(35)
    P = [[(X(y) - inset, y, z) for y in rows] for z in cols]

    def m(i, j):
        z, y = (cols[i] + cols[i + 1]) / 2, (rows[j] + rows[j + 1]) / 2
        if any(h[0] < z < h[1] and h[2] < y < h[3] for h in holes):
            return None
        return mat(z, y) if callable(mat) else mat
    s.grid(P, m, flip=not inner, both=False)
    s.emit(p, var)


def edge(p, sec, z, y0, y1, inset, depth, facing, mat="rubber_black"):
    """An upright strip across the wall at z that follows its bends. facing is +1 or -1 along Z."""
    X = sec["X"]
    rows = [y0] + [q[1] for q in sec["side"] if y0 + 0.001 < q[1] < y1 - 0.001] + [y1]
    n = len(rows)
    v = [(X(y) - inset - d, y, z) for d in (0, depth) for y in rows]
    f = [(n + i + 1, n + i, i, i + 1) for i in range(n - 1)]
    p.add(v, f if facing > 0 else [q[::-1] for q in f], mat=mat, smooth=10)


def reveal(p, sec, h, depth, mat="rubber_black", inset=0.0):
    """The four inner faces of a hole. Upright ones follow the bends of the wall, otherwise one looks through the car beside its doors."""
    z0, z1, y0, y1 = h
    X = sec["X"]
    a, b = X(y0) - inset, X(y1) - inset
    p.add([(a, y0, z0), (a, y0, z1), (a - depth, y0, z1), (a - depth, y0, z0)], [(3, 2, 1, 0)], mat=mat, smooth=10)
    p.add([(b, y1, z0), (b, y1, z1), (b - depth, y1, z1), (b - depth, y1, z0)], [(2, 3, 0, 1)], mat=mat, smooth=10)
    edge(p, sec, z0, y0, y1, inset, depth, 1, mat), edge(p, sec, z1, y0, y1, inset, depth, -1, mat)


def glazing(p, sec, h, inset, mat="car_glass", both=False, flat=False, inner=False):
    """Card (z0, z1, y0, y1) parallel to the wall, which follows its bends unless flat. With inner it faces the inside."""
    z0, z1, y0, y1 = h
    X = sec["X"]
    rows = [y0] + [q[1] for q in sec["side"] if y0 + 0.02 < q[1] < y1 - 0.02 and not flat] + [y1]
    v = [q for y in rows for q in ((X(y) - inset, y, z1), (X(y) - inset, y, z0))]
    f = [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(rows) - 1)]
    p.add(v, [q[::-1] for q in f] if inner else f, mat=mat, smooth=30)
    if both:
        p.add([(x - 0.004, y, z) for x, y, z in v], [q[::-1] for q in f], mat=mat, smooth=30)


def frame(p, sec, h, e, off, mat="plastic_black"):
    """Flat surround of a window: four strips on the wall outside h."""
    z0, z1, y0, y1 = h
    for q in ((z0 - e, z1 + e, y0 - e, y0), (z0 - e, z1 + e, y1, y1 + e), (z0 - e, z0, y0, y1), (z1, z1 + e, y0, y1)):
        glazing(p, sec, q, -off, mat)


def roof(p, sec, z0, z1, mat, zs=(), inner=False, drop=0.0):
    s = Skin(40)
    cols = [z0, *zs, z1]
    s.grid([[(x, y - drop, z) for x, y in sec["roof"]] for z in cols], mat, flip=not inner)
    s.emit(p)


def sides(p):
    """Runs the body once per side: +X as drawn, then mirrored."""
    for k in (1, -1):
        with p.at((0, 0, 0), mirror=None if k > 0 else "x"):
            yield k


def ring(sec, inset=0.0, lift=0.0):
    """Closed outline of the whole section, counter-clockwise seen from +Z... i.e. from the front it runs clockwise."""
    half = sec["side"] + sec["roof"][1:]
    cy = (half[0][1] + half[-1][1]) / 2
    w, h = max(q[0] for q in half), (half[-1][1] - half[0][1]) / 2
    f = lambda x, y: (x * (1 - inset / w), cy + (y - cy) * (1 - inset / h) + lift)  # noqa: E731
    right = [f(*q) for q in half]
    return right + [(-x, y) for x, y in right[-2::-1]]


def nose(p, sec, z, profile, mats, face_mat, bulge=0.03, sgn=-1):
    """Closes an end with rounded edges. profile lists (distance beyond z, inset); mats has one material per step."""
    s = Skin(32)
    R = [[(x, y, z + sgn * d) for x, y in ring(sec, i)] for d, i in profile]
    for k in range(len(R) - 1):
        n = len(R[k])
        for j in range(n):
            a, b = R[k][j], R[k][(j + 1) % n]
            c, d = R[k + 1][(j + 1) % n], R[k + 1][j]
            y = (a[1] + b[1]) / 2
            m = mats[k](y) if callable(mats[k]) else mats[k]
            s.face([a, b, c, d] if sgn > 0 else [d, c, b, a], m, both=False)
    last = R[-1]
    c = (0.0, float(np.mean([q[1] for q in last])), last[0][2] + sgn * bulge)
    if bulge:
        for j in range(len(last)):
            a, b = last[j], last[(j + 1) % len(last)]
            s.face([a, b, c] if sgn > 0 else [c, b, a], face_mat, both=False)
    else:
        s.face(last if sgn > 0 else last[::-1], face_mat, both=False)
    s.emit(p)
    return c


def bogie(p, z, r=0.36, wb=2.0, half=0.98, top=0.86, hidden=False):
    """Railway truck: frames, wheels, axle boxes, springs and motors. Rail heads are at y = 0, gauge 1.435 m.

    hidden is for trucks behind skirts, where only the feet of the wheels show.
    """
    n = p.lod
    if n >= 2:
        p.box((0, 0.46, z), (1.9, 0.62, wb + 0.9), mat="metal_black", skip="+y")
        return
    for s in (-1, 1):
        x = s * half
        if n == 0 and not hidden:
            f = [(-wb / 2 - 0.42, 0.50), (-wb / 2 - 0.18, 0.40), (-wb / 2 + 0.22, 0.40), (-0.42, 0.30), (0.42, 0.30), (wb / 2 - 0.22, 0.40), (wb / 2 + 0.18, 0.40), (wb / 2 + 0.42, 0.50),
                 (wb / 2 + 0.42, 0.62), (0.55, 0.62), (0.40, 0.55), (-0.40, 0.55), (-0.55, 0.62), (-wb / 2 - 0.42, 0.62)]
            p.extrude([(z + a, y) for a, y in f], x - 0.07, x + 0.07, "x", mat="metal_black")
        else:
            p.box((x, 0.47, z), (0.14, 0.24, wb + 0.8), b=0, mat="metal_black")
        for k in (-1, 1):
            zc = z + k * wb / 2
            wx = s * 0.745
            p.cyl((wx - s * 0.06, r, zc), (wx + s * 0.055, r, zc), r, seg=(16, 8)[n], mat="prop_steel_rust")
            if hidden:
                continue
            with p.fine():
                p.cyl((wx + s * 0.055, r, zc), (wx + s * 0.075, r, zc), r * 0.62, seg=12, mat="metal_black", caps=(False, True))
                p.box((s * (half + 0.09), r, zc), (0.12, 0.24, 0.26), b=0, mat="metal_black", skip="-x" if s > 0 else "+x")
                p.cyl((s * (half + 0.15), r, zc), (s * (half + 0.17), r, zc), 0.085, seg=8, mat="metal_galvanized", caps=(False, True))
                for d in (-0.20, 0.20):
                    p.cyl((x, 0.40, zc + d), (x, 0.60, zc + d), 0.055, seg=6, mat="prop_steel_rust", caps=(False, False))
        if hidden:
            continue
        with p.fine():
            p.cyl((x, 0.56, z), (x, top, z), 0.17, seg=10, mat="rubber_black", caps=(False, False))
            p.tube([(s * (half + 0.10), 0.74, z - 0.35), (s * (half + 0.10), 0.48, z + 0.10)], 0.03, seg=4, mat="prop_paint_yellow", caps=False)
    if hidden:
        return
    with p.fine():
        for k in (-1, 1):
            p.cyl((-0.70, r, z + k * wb / 2), (0.70, r, z + k * wb / 2), 0.075, seg=6, mat="prop_steel_rust", caps=(False, False))
            p.box((k * 0.22, 0.42, z + k * 0.52), (0.72, 0.40, 0.46), b=0, mat="metal_black")
        p.box((0, 0.44, z), (1.86, 0.18, 0.40), b=0, mat="metal_black")


def lamps(p, pts, r, mat, z, seg=10, face="-z", bezel="metal_black"):
    for x, y in pts:
        for s in (-1, 1):
            zz = z if face == "-z" else -z
            d = -1 if face == "-z" else 1
            with p.fine():
                p.cyl((s * x, y, zz - d * 0.03), (s * x, y, zz + d * 0.004), r * 1.22, seg=seg, mat=bezel)
            k = p.sides(r, seg)
            q = [(s * x + r * math.cos(2 * math.pi * i / k), y + r * math.sin(2 * math.pi * i / k), zz + d * 0.006) for i in range(k)]
            p.add(q, [tuple(range(k))[::-1] if d < 0 else tuple(range(k))], mat=mat)


def led_text(p, s, h, c, w, back=(1.0, 0.2), face=180):
    p.box(c, (back[0], back[1], 0.02), b=0, mat="plastic_black", ry=0)
    with p.fine():
        p.text(s, h, (c[0], c[1], c[2] - 0.0115 if face == 180 else c[2] + 0.0115), ry=face, mat="prop_led_amber", res=1, width=w)
    with p.only(1):
        p.card((c[0], c[1], c[2] - 0.0115 if face == 180 else c[2] + 0.0115), min(w, h * 0.62 * len(s)), h * 0.7, mat="prop_led_amber", face="-z" if face == 180 else "+z")


def sheet(p, a, b, c, us, vs, mat):
    """A flat grid between corner a, b (along u) and c (along v). It faces (b - a) x (c - a). us and vs are counts, or places from 0 to 1."""
    a, b, c = (np.asarray(q, float) for q in (a, b, c))
    us, vs = (np.linspace(0, 1, t + 1) if isinstance(t, int) else np.asarray(t, float) for t in (us, vs))
    s = Skin()
    s.grid([[a + (b - a) * u + (c - a) * v for v in vs] for u in us], mat, both=False)
    s.emit(p)


def ceiling(p, half, y, z0, z1, strips):
    """Flat ceiling of a car, half wide to each side, with strips of light [(x0, x1, z0, z1)] that shine on what is inside."""
    xs = sorted({round(q, 3) for a, b, _, _ in strips for q in (a, b, a - 0.2, b + 0.2, (a + b) / 2) if -half < q < half} | {-half, 0.0, half})
    sheet(p, (-half, y, z0), (half, y, z0), (-half, y, z1), (np.array(xs) + half) / (2 * half), 4 if p.lod == 0 else 2, "train_in_wall")
    for a, b, c, d in strips:
        p.quad((b, y - 0.004, c), (b, y - 0.004, d), (a, y - 0.004, d), (a, y - 0.004, c), mat="light_panel")
        p.lamp(a, b, y - 0.004, c, d, 8.0)


def coupler(p, y, z, s):
    """Automatic coupler on a drawbar that comes out from under the car. z is the end of the body, s its direction."""
    p.box((0, y, z + s * 0.22), (0.38, 0.32, 0.34), b=0.04, mat="metal_black")
    p.box((0, y, z - s * 0.35), (0.16, 0.18, 0.90), b=0.02, mat="metal_black")
    with p.fine():
        p.cyl((-0.08, y + 0.02, z + s * 0.38), (-0.08, y + 0.02, z + s * 0.47), 0.09, 0.05, seg=10, mat="metal_galvanized")
        p.tube([(0.25, y + 0.05, z - s * 0.5), (0.26, y - 0.12, z), (0.21, y + 0.02, z + s * 0.2)], 0.022, seg=5, mat="rubber_black", caps=False)


# -- rapid transit car

ORANGE = section([(1.345, 0.92), (1.392, 1.10), (1.408, 1.52), (1.408, 2.00), (1.395, 2.60), (1.365, 2.95), (1.300, 3.16)],
                 [(1.300, 3.16), (1.17, 3.34), (0.93, 3.47), (0.58, 3.565), (0.25, 3.61), (0, 3.62)])


def orange_car(p, is_open=False):
    n, S, X = p.lod, ORANGE, ORANGE["X"]
    L0, L1, FLOOR = -9.38, 9.86, 1.13
    doors = (-6.05, 0.15, 6.35)
    windows = [(-9.0, -8.42), (-4.85, -3.05), (-2.85, -1.05), (1.35, 3.15), (3.35, 5.15), (7.50, 9.20)]
    WY = (1.98, 2.82)
    wh = [(a, b, *WY) for a, b in windows]
    dh = [(c - 0.80, c + 0.80, FLOOR, 3.06) for c in doors]

    def paint(z, y):
        # The orange band sweeps up to the cab front.
        return "train_orange" if y < 1.52 or z < -9.2 else "metal_brushed"
    for k in sides(p):
        if n < 2:
            wall(p, S, L0, L1, wh + dh, paint, zs=(-9.2, -7.2, 9.5))
            for h in wh:
                reveal(p, S, h, 0.085)
                glazing(p, S, h, 0.022, "glass_train" if h[0] > -8.2 else "prop_glass_dark", both=True, flat=True)      # the cab is dark
                with p.fine():
                    frame(p, S, h, 0.05, 0.004)
            for h, c in zip(dh, doors):
                reveal(p, S, h, 0.10, "metal_grey")
                for s in (-1, 1):
                    _door_leaf(p, S, c, s, 0.80, FLOOR, 3.06, 0.045, 0.74 if is_open else 0.0)
                with p.fine():
                    p.box((X(1.08) - 0.02, FLOOR - 0.03, c), (0.13, 0.03, 1.56), b=0.003, mat="prop_paint_yellow")
                    p.box((X(3.0) - 0.02, 3.105, c), (0.06, 0.05, 0.30), b=0.004, mat="plastic_black")
                    p.card((X(3.0) + 0.0125, 3.105, c), 0.24, 0.02, mat="led_red" if is_open else "prop_lens_red", face="+x")
        else:
            wall(p, S, L0, L1, [], paint)
            for h in [(windows[1][0], windows[2][1], *WY), (windows[3][0], windows[4][1], *WY), (windows[5][0], windows[5][1], *WY)]:
                glazing(p, S, h, -0.008, "train_window_far")
            for c in doors:
                glazing(p, S, (c - 0.68, c + 0.68, 1.95, 2.82), -0.008, "train_window_far")
        # Rain strip over the seam between wall and roof.
        with p.fine(2):
            p.box((1.305, 3.17, 0.24), (0.03, 0.03, L1 - L0), b=0, mat="metal_brushed", skip="-z+z")
    roof(p, S, L0, L1, "metal_grey")
    with p.fine(2):
        for z in (-4.6, 4.9):
            p.box((0, 3.62, z), (1.70, 0.13, 3.0), b=0.03, mat="metal_grey", top=(0.86, 0.96))
            with p.fine():
                for d in (-0.75, 0.75):
                    p.cyl((0, 3.68, z + d), (0, 3.70, z + d), 0.42, seg=16, mat="plastic_black", bevel=0.01)
    # Cab end.
    c = nose(p, S, L0, [(0, 0), (0.30, 0.02), (0.47, 0.075), (0.54, 0.15)], ["train_orange"] * 3, "prop_glass_dark", 0.035)
    zf = L0 - 0.545
    with p.fine(2):
        p.box((0, 1.12, zf + 0.02), (2.20, 0.34, 0.10), b=0.03, mat="plastic_black", skip="+z")
        led_text(p, "FOREST HILLS", 0.15, (0, 3.02, zf - 0.028), 1.05, (1.20, 0.24))
        for s in (-1, 1):
            for x, y in ((0.78, 3.02), (0.92, 1.66)):
                for k in range(3):
                    p.card((s * (x + 0.055 * k), y, zf - 0.030), 0.035, 0.15, mat="led_red")
            # Folding gate that closes the gap between cars.
            for y in (1.25, 1.62):
                p.box((s * 1.28, y, zf - 0.10), (0.05, 0.05, 0.40), b=0.004, mat="metal_brushed")
            for z in (zf - 0.28, zf - 0.13):
                p.box((s * 1.28, 1.44, z), (0.05, 0.62, 0.035), b=0.004, mat="metal_brushed")
        lamps(p, [(0.86, 1.36)], 0.085, "prop_headlight", zf - 0.03)
    with p.fine():
        line = lambda pts: p.ribbon([(x, y, zf - 0.034 + 0.0 * x) for x, y in pts], 0.018, mat="metal_grey")  # noqa: E731
        line([(-0.42, 1.30), (-0.42, 2.84), (0.42, 2.84), (0.42, 1.30)])
        for s in (-1, 1):
            p.tube([(s * 0.10, 1.95, zf - 0.04), (s * 0.95, 2.02, zf - 0.045)], 0.008, seg=4, mat="plastic_black", caps=False)
        p.tube([(0.36, 1.55, zf - 0.03), (0.36, 1.55, zf - 0.09), (0.36, 2.0, zf - 0.09), (0.36, 2.0, zf - 0.03)], 0.012, seg=5, mat="metal_brushed")
        p.text("1898", 0.13, (0, 1.42, zf - 0.031), mat="prop_sign_white", res=1)
        p.box((0, 0.98, zf - 0.02), (0.60, 0.10, 0.22), b=0.02, mat="metal_black")
    # Far end: flat, with a door and a window.
    nose(p, S, L1, [(0, 0), (0.04, 0.03)], ["metal_brushed"], "metal_brushed", 0.0, 1)
    ze = L1 + 0.044
    p.card((0, 2.10, ze), 0.86, 1.94, mat="metal_grey", face="+z")
    p.card((0, 2.42, ze + 0.004), 0.56, 0.80, mat="prop_glass_dark", face="+z")
    for s in (-1, 1):
        with p.fine(2):
            p.card((s * 0.92, 2.42, ze + 0.004), 0.50, 0.70, mat="prop_glass_dark", face="+z")
            p.box((s * 0.52, 2.05, ze + 0.06), (0.10, 2.0, 0.12), b=0.01, mat="rubber_black", skip="-z")
    # Underneath.
    p.box((0, 0.96, 0.24), (2.66, 0.12, L1 - L0), b=0, mat="metal_black", skip="+y")
    for z, w, l, h in ((-1.6, 2.2, 1.9, 0.52), (0.9, 2.3, 1.5, 0.60), (2.8, 2.1, 1.3, 0.45)):
        p.box((0, 0.92 - h / 2, z), (w, h, l), b=0.02, mat="metal_black", skip="+y")
    for z in (-6.5, 6.9):
        bogie(p, z)
    for z, s in ((L0 - 0.55, -1), (L1, 1)):
        with p.fine(2):
            coupler(p, 0.62, z, s)
    if n < 2:
        _orange_inside(p, S, L0, L1, FLOOR, doors, wh, dh)
    p.socket("light", (0, 3.2, 0.2), down=True)
    if is_open:
        # A shell to walk into: floor, ceiling, ends, and walls between the doors.
        p.col((0, 0.72, 0.24), (2.72, 0.80, 19.2), "metal")
        p.col((0, 3.42, 0.24), (2.40, 0.36, 19.2), "metal")
        p.col((0, 2.2, -9.0), (2.70, 2.3, 1.75), "metal")
        p.col((0, 2.2, 9.80), (2.70, 2.3, 0.10), "metal")
        edges = [-8.2] + [z for c in doors for z in (c - 0.76, c + 0.76)] + [9.8]
        for a, b in zip(edges[::2], edges[1::2]):
            for s in (-1, 1):
                p.col((s * 1.36, 2.2, (a + b) / 2), (0.10, 2.2, b - a), "metal")
        for z0, z1 in ((-5.10, -0.80), (1.10, 5.40), (7.30, 9.55)):
            for s in (-1, 1):
                p.col((s * 1.08, 1.35, (z0 + z1) / 2), (0.46, 0.44, z1 - z0 - 0.04), "plastic")
    else:
        p.col((0, 1.98, 0.0), (2.76, 3.26, 19.6), "metal")


def _door_leaf(p, S, c, s, w, y0, y1, inset, slide=0.0):
    """One sliding leaf. s is its side of the doorway along Z."""
    a, b = sorted((c + s * 0.008, c + s * w))
    a, b = a + s * slide, b + s * slide
    if slide:
        a, b = (max(a, c - w - 0.02), min(b, c + w + 0.02))
        if s > 0:
            b = c + w + 0.02
        else:
            a = c - w - 0.02
    glass = (a + 0.13, b - 0.13, 1.93, 2.84)
    holes = [glass] if b - a > 0.4 else []
    wall(p, S, a, b, holes, "metal_brushed", inset=inset, lo=y0 + 0.01, hi=y1)
    wall(p, S, a, b, holes, "train_in_wall", inset=inset + 0.035, lo=y0 + 0.01, hi=y1, inner=True)
    for h in holes:
        glazing(p, S, h, inset + 0.012, "glass_train", both=True, flat=True)
        with p.fine():
            frame(p, S, h, 0.03, 0.004 - inset, "rubber_black")
        reveal(p, S, h, 0.035, inset=inset)
    # Rubber nose of the leaf, a little thicker than the leaf itself.
    z = c + s * (0.008 + slide)
    q = (z - 0.008, z + 0.008, y0 + 0.01, y1)
    glazing(p, S, q, inset - 0.004, "rubber_black"), glazing(p, S, q, inset + 0.039, "rubber_black", inner=True)
    edge(p, S, z - s * 0.008, q[2], y1, inset - 0.004, 0.043, -s)


def _orange_inside(p, S, L0, L1, F, doors, wh, dh):
    zc, ze, near = -8.2, L1 - 0.04, p.lod == 0
    for k in sides(p):
        wall(p, S, zc, ze, [h for h in wh if h[0] > zc] + dh, "train_in_wall", inset=0.085, inner=True, lo=F, hi=3.12, ys=(F + 0.4,))
        # Seats run along the walls between the doors.
        for z0, z1 in ((-5.10, -0.80), (1.10, 5.40), (7.30, 9.55)):
            m = max(1, int(round((z1 - z0) / (0.48 if near else 1.5))))
            w = (z1 - z0) / m
            for i in range(m):
                z = z0 + w * (i + 0.5)
                c = "train_in_seat_grey" if i % 3 or not near else "train_in_seat_rust"
                p.box((1.09, F + 0.42, z), (0.44, 0.05, w - 0.02), b=0, mat=c, rz=4, skip="+x")
                p.box((1.285, F + 0.66, z), (0.04, 0.46, w - 0.02), b=0, mat=c, rz=-7, skip="+x")
            p.box((1.12, F + 0.19, (z0 + z1) / 2), (0.30, 0.38, z1 - z0 - 0.06), b=0, mat="train_in_seat_grey", skip="-y+x")
            with p.fine():
                for z in (z0 - 0.04, z1 + 0.04):
                    p.box((1.08, F + 0.75, z), (0.46, 0.80, 0.02), b=0, mat="glass_frosted", skip="+x")
                    p.tube([(0.86, F, z), (0.86, 3.18, z)], 0.017, seg=6, mat="metal_brushed", caps=False)
        p.quad((1.25, 3.081, zc), (1.25, 3.081, ze), (1.00, 3.24, ze), (1.00, 3.24, zc), mat="train_in_wall")     # from just behind the wall
        with p.fine():
            p.tube([(0.74, 3.02, -5.3), (0.74, 3.02, 9.4)], 0.016, seg=6, mat="metal_brushed", caps=False)
    sheet(p, (-1.33, F, zc), (-1.33, F, ze), (1.33, F, zc), 30 if near else 12, 7 if near else 4, "train_in_floor")
    ceiling(p, 1.0, 3.24, zc, ze, [(x - 0.1, x + 0.1, zc + 0.3, L1 - 0.4) for x in (-0.52, 0.52)])
    for c in doors:
        p.tube([(0, F, c), (0, 3.24, c)], 0.018, seg=6 if near else 4, mat="train_in_yellow", caps=False)
    for z, d in ((zc, 1), (ze, -1)):
        q = [(-1.33, F, z), (1.33, F, z), (1.32, 3.05, z), (1.0, 3.25, z), (-1.0, 3.25, z), (-1.32, 3.05, z)]
        p.add(q, [tuple(range(6)) if d > 0 else tuple(range(6))[::-1]], mat="train_in_wall")
        with p.fine(), p.at((0, 0, z + d * 0.004), ry=180 if d > 0 else 0):
            p.card((0, 2.08, 0), 0.78, 1.88, mat="train_in_seat_grey")
            p.card((0, 2.40, -0.003), 0.50, 0.70, mat="prop_glass_dark")
            p.card((0.86, 2.30, -0.003), 0.55, 0.42, uv=(0, 0.25, 0.25, 0.25 + 0.25 * 0.509), mat="prop_posters")       # the upper half of a cell


@prop("train_orange_car", lods=(28, 110, 500), ao=0.5, rays=32, dirt=0.5, note="rapid transit car, cab at -Z, floor at 1.13 m above the rail head, doors closed")
def train_orange_car(p):
    orange_car(p)


@prop("train_orange_car_open", lods=(28, 110, 500), ao=0.5, rays=32, dirt=0.5, note="the same car standing at a platform with all doors open; players can walk in at 1.13 m")
def train_orange_car_open(p):
    orange_car(p, True)
