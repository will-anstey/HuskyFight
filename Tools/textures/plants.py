"""Bark, leaf cards and ivy.

Leaves are drawn, not scanned. A template holds the outline of one leaf as a signed distance, its veins and its relief. A
card stamps many of them from the back to the front, each turned, foreshortened, folded and coloured on its own, and each
shading the ones below it.

Cards show their whole image: the twig enters at the bottom centre and grows to the top, and the left, right and top edges
stay empty. leaves_hedge is different: a seamless tile of yew, 0.55 m wide, for the shells of hedge and shrub.
"""
import numpy as np

import sources
import texlib as T
from registry import maps, mat

SS = 2                      # supersampling while drawing
BOX, TS = 1.5, 448          # a template covers a square of 1.5 leaf lengths around (0, 0.5), in this many pixels
rgb = T.rgb


# ---------------------------------------------------------------- bark

def bark(n, key, target, chroma, relief, rough, x0, overlap=0.16, contrast=1.0):
    """One metre of bark. Trunks close after a whole number of half metres, so the content repeats every 0.5 m along u and
    every metre along v. The two ends of the half are joined where one ridge stands higher than the other."""
    L = {k: T.resize_wrap(sources.load(key, k), n) for k in ("color", "normal", "rough", "height", "ao")}
    L["tilt"] = T.tilt_of_map(L.pop("normal"))
    L["color"] = T.even(L["color"], n * 0.12, 0.85)
    l = T.luma(L["color"])
    L["color"] = L["color"] * np.minimum(1, 1.75 * np.median(l) / l)[..., None]        # pale flecks would show the repeat
    h, o = n // 2, int(n * overlap)
    hi = L.pop("height")
    hi = (hi - hi.mean()) / hi.std()
    a, b = (np.roll(hi, -s, 1)[:, :o] for s in (x0, x0 + h))
    ramp = (np.arange(o) + 0.5) / o
    w = T.smooth(np.clip((ramp[None, :] * 2 - 1) * 2.2 + (a - b) * 0.45, -1, 1), -0.35, 0.35).astype(np.float32)
    w = np.where(ramp < 0.04, 0, np.where(ramp > 0.96, 1, w))
    out = {}
    for k, v in L.items():
        q = np.roll(v, -x0, 1)[:, :h].copy()
        p = np.roll(v, -x0 - h, 1)[:, :o]
        q[:, :o] = T.mix(p, q[:, :o], w[..., None] if v.ndim == 3 else w)
        out[k] = np.concatenate([q, q], 1)
    return dict(albedo=T.retone(out["color"], target, contrast, chroma), tilt=out["tilt"] * relief, rough=T.around(out["rough"], rough, 0.8), ao=T.around(out["ao"], 0.82, 1.0))


@maps("bark_grey", 1024)
def bark_grey(n):
    """Grey ridged bark of honey locust, maple and elm."""
    return bark(n, "acg:Bark002", (0.175, 0.158, 0.132), 0.30, 0.62, 0.90, 180, contrast=1.1)


@maps("bark_brown", 1024)
def bark_brown(n):
    """Plated brown bark of oak and pine."""
    return bark(n, "ph:pine_bark", (0.128, 0.094, 0.069), 0.45, 2.1, 0.88, 560, contrast=1.15)


mat("bark_grey", "wood", "bark_grey", 1.0, guess="#7D7568")
mat("bark_brown", "wood", "bark_brown", 1.0, guess="#5C4938")


# ---------------------------------------------------------------- templates

def _local():
    g = (np.arange(TS, dtype=np.float32) + 0.5) / TS * BOX - BOX / 2
    X, Y = np.meshgrid(g, 0.5 - g)
    return X, Y


def _sdf(poly, X, Y):
    """Distance to a closed outline, positive inside."""
    d2, inside = np.full(X.shape, 9, np.float32), np.zeros(X.shape, bool)
    for (x0, y0), (x1, y1) in zip(poly, np.roll(poly, -1, 0)):
        ex, ey = x1 - x0, y1 - y0
        t = np.clip(((X - x0) * ex + (Y - y0) * ey) / (ex * ex + ey * ey + 1e-12), 0, 1)
        d2 = np.minimum(d2, (X - x0 - t * ex) ** 2 + (Y - y0 - t * ey) ** 2)
        if y0 != y1:
            inside ^= ((y0 > Y) != (y1 > Y)) & (X < ex * (Y - y0) / ey + x0)
    d = np.sqrt(d2)
    return np.where(inside, d, -d).astype(np.float32)


def _line(pts, X, Y):
    """Distance to a polyline, and the position along it from 0 to 1."""
    pts = np.asarray(pts, float)
    seg = np.hypot(*(pts[1:] - pts[:-1]).T)
    at, total = np.concatenate(([0], np.cumsum(seg))), seg.sum()
    d2, s = np.full(np.broadcast(X, Y).shape, 1e9, np.float32), np.zeros(np.broadcast(X, Y).shape, np.float32)
    for i, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
        e = b - a
        t = np.clip(((X - a[0]) * e[0] + (Y - a[1]) * e[1]) / (e @ e + 1e-12), 0, 1)
        q = (X - a[0] - t * e[0]) ** 2 + (Y - a[1] - t * e[1]) ** 2
        k = q < d2
        d2 = np.where(k, q, d2)
        s = np.where(k, (at[i] + t * seg[i]) / total, s)
    return np.sqrt(d2).astype(np.float32), s.astype(np.float32)


def _polar(half, r, jag=0.05):
    """A palmate outline from (angle from the tip in degrees, radius) of one half, both halves a little different."""
    out = []
    for side in (1, -1):
        p = [(side * np.radians(a + r.normal(0, 1.2)), q * (1 + r.normal(0, jag))) for a, q in half]
        out.append([(np.sin(a) * q, np.cos(a) * q) for a, q in p])
    return np.array(out[0] + out[1][::-1][:-1])


def _mirror(half, r, jag=0.05):
    """An outline from points (x, y) of the right half, base to tip."""
    out = [[(s * x * (1 + r.normal(0, jag)), y + r.normal(0, 0.006) * (0 < y < 1)) for x, y in half] for s in (1, -1)]
    return np.array(out[0] + out[1][::-1][1:-1])


def _concave(poly, sag):
    """Bows the edges between corners inwards, which makes points sharp and bays round."""
    c, out = poly.mean(0), []
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        e = b - a
        n = np.array((-e[1], e[0]))
        n = n if n @ (c - (a + b) / 2) > 0 else -n
        for t in (0, 0.25, 0.5, 0.75):
            out.append(a + e * t + n * sag * 4 * t * (1 - t))
    return np.array(out)


def _maple(r):
    half = [(0, 0.98), (5, 0.84), (9, 0.785), (14.5, 0.80), (15.5, 0.67), (18.5, 0.58), (22, 0.49), (26, 0.425), (30, 0.47), (34, 0.555), (37.5, 0.67), (40.5, 0.665), (44, 0.72), (49, 0.86),
            (53, 0.745), (56.5, 0.69), (62, 0.70), (63, 0.585), (68, 0.50), (74, 0.415), (81, 0.40), (88, 0.45), (95, 0.505), (102, 0.575), (107, 0.46), (114, 0.405), (124, 0.375), (131, 0.29), (145, 0.205), (166, 0.115), (178, 0.03)]
    poly = _concave(_polar(half, r, 0.035), 0.035)
    veins = []
    for a, q in ((0, 0.95), (49, 0.83), (-49, 0.83), (101, 0.55), (-101, 0.55)):
        a = np.radians(a)
        d = np.array((np.sin(a), np.cos(a)))
        c = np.array((-d[1], d[0])) * (0.05 * np.sign(a) if a else 0)
        pts = [d * q * t + c * np.sin(np.pi * t) for t in np.linspace(0, 1, 7)]
        veins.append((pts, 0.0085 * (q + 0.1), 0.0020))
        for i, t in enumerate(np.linspace(0.24, 0.84, 6)):
            for s in (-1, 1):
                b = a + s * np.radians(43 - 8 * t)
                o = d * q * (t + 0.03 * s * (i % 2)) + c * np.sin(np.pi * t)
                l = 0.29 * q * (1.02 - t) + 0.05
                veins.append(([o, o + np.array((np.sin(b), np.cos(b))) * l * 0.55, o + np.array((np.sin(b - s * 0.18), np.cos(b - s * 0.18))) * l], 0.0040, 0.0010))
    return poly, veins, 0.0050


def _oak(r):
    half = [(0, 0), (0.030, 0.030), (0.075, 0.090), (0.120, 0.135), (0.185, 0.172), (0.172, 0.205), (0.138, 0.245), (0.140, 0.285), (0.205, 0.312), (0.282, 0.340), (0.268, 0.368), (0.345, 0.420), (0.275, 0.440),
            (0.205, 0.455), (0.150, 0.482), (0.155, 0.520), (0.225, 0.542), (0.312, 0.572), (0.296, 0.600), (0.378, 0.664), (0.300, 0.672), (0.282, 0.698), (0.205, 0.690), (0.150, 0.708), (0.150, 0.738),
            (0.205, 0.762), (0.290, 0.808), (0.215, 0.818), (0.145, 0.830), (0.102, 0.848), (0.108, 0.878), (0.150, 0.912), (0.088, 0.924), (0.046, 0.950), (0.0, 1.0)]
    poly = _concave(_mirror(half, r, 0.06), 0.022)
    veins = [([(0, 0), (0.006, 0.3), (-0.005, 0.65), (0, 0.98)], 0.0085, 0.0020)]
    for y, x, q in ((0.09, 0.155, 0.182), (0.20, 0.300, 0.425), (0.40, 0.335, 0.660), (0.615, 0.245, 0.808), (0.79, 0.115, 0.908)):
        for s in (-1, 1):
            o, e = np.array((0, y + 0.012 * s)), np.array((s * x, q))
            m = o + (e - o) * 0.5 + np.array((0, 0.012))
            veins.append(([o, m, e], 0.0050, 0.0012))
            for t in (0.45, 0.70):
                p = o + (e - o) * t
                veins.append(([p, p + np.array((s * 0.010, 0.050 + 0.02 * t))], 0.0026, 0.0010))
                veins.append(([p, p + np.array((s * 0.060, -0.004))], 0.0026, 0.0010))
    return poly, veins, 0.0045


def _elm(r):
    teeth, lean = 15, r.uniform(0.9, 1.1)
    right, left = [], []
    for s, out in ((1, right), (-1, left)):
        for y in np.linspace(0, 1, teeth * 8 + 1):
            w = 0.262 * np.sin(np.pi * min(1, (y + 0.015 * (s > 0)) * 0.97 + 0.01) ** 0.78) ** 0.82 * (1 - 0.55 * T.smooth(y, 0.80, 1.0)) * (lean if s > 0 else 2 - lean)
            a, b = (y * teeth) % 1.0, (y * teeth * 2 + 0.4) % 1.0
            w *= 1 + (0.105 * (a ** 1.6) + 0.045 * b ** 1.5) * T.smooth(y, 0.06, 0.2)
            out.append((s * max(w, 0) * (0 < y < 1), y))
    poly = np.array(right + left[::-1][1:-1])
    veins = [([(0, 0), (0.004, 0.5), (0, 0.99)], 0.0085, 0.0018)]
    for i in range(teeth - 1):
        for s in (-1, 1):
            y = 0.045 + 0.90 * (i + 0.25 * (s > 0)) / teeth
            w = 0.275 * np.sin(np.pi * min(1, y + 0.10) ** 0.78) ** 0.8
            veins.append(([(0, y), (s * w * 0.5, y + 0.055), (s * w, y + 0.130)], 0.0042, 0.0014))
    return poly, veins, 0.0075


def _leaflet(r):
    y = np.linspace(0, 1, 48)
    w = 0.175 * np.clip(1 - np.abs(2 * y - 0.98) ** 2.6, 0, 1) ** 0.62 * (1 - 0.18 * y)
    poly = np.array([(a * (1 + 0.02 * np.sin(b * 60)), b) for a, b in zip(w, y)] + [(-a * 0.94, b) for a, b in zip(w, y)][::-1][1:-1])
    return poly, [([(0, 0), (0, 0.97)], 0.020, 0.008)], 0.004


def _boston(r):
    half = [(0, 0.97), (6, 0.83), (10, 0.80), (12, 0.735), (17, 0.70), (19, 0.62), (25, 0.565), (29, 0.60), (35, 0.67), (40, 0.70), (46, 0.80), (51, 0.70), (56, 0.685), (59, 0.61), (66, 0.60), (70, 0.53), (80, 0.52), (86, 0.455),
            (98, 0.45), (106, 0.395), (120, 0.385), (134, 0.335), (150, 0.27), (165, 0.17), (176, 0.05)]
    poly = _concave(_polar(half, r, 0.03), -0.02)
    veins = []
    for a, q in ((0, 0.94), (45, 0.76), (-45, 0.76), (100, 0.40), (-100, 0.40)):
        a = np.radians(a)
        d = np.array((np.sin(a), np.cos(a)))
        c = np.array((-d[1], d[0])) * (0.05 * np.sign(a) if a else 0)
        veins.append(([d * q * t + c * np.sin(np.pi * t) for t in np.linspace(0, 1, 7)], 0.0100 * (q + 0.1), 0.0025))
        for i, t in enumerate(np.linspace(0.25, 0.8, 5)):
            for s in (-1, 1):
                b = a + s * np.radians(46 - 8 * t)
                o = d * q * (t + 0.03 * s * (i % 2)) + c * np.sin(np.pi * t)
                veins.append(([o, o + np.array((np.sin(b), np.cos(b))) * (0.30 * q * (1.02 - t) + 0.06)], 0.0042, 0.0012))
    return poly, veins, 0.0065


def _clover(r):
    t = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    k = (t + np.pi / 3) % (2 * np.pi / 3) - np.pi / 3
    q = 0.50 * np.clip(np.cos(1.5 * k), 0, 1) ** 0.55 * (1 - 0.10 * np.exp(-(k / 0.10) ** 2)) + 0.015
    poly = np.stack([np.sin(t) * q, 0.5 + np.cos(t) * q], 1)
    veins = []
    for a in (0, 2 * np.pi / 3, -2 * np.pi / 3):
        at = (lambda b, l: (np.sin(a + b) * l, 0.5 + np.cos(a + b) * l))
        veins += [([at(-0.62, 0.20), at(-0.3, 0.31), at(0, 0.25), at(0.3, 0.31), at(0.62, 0.20)], 0.030, 0.030), ([at(0, 0.02), at(0, 0.44)], 0.010, 0.004)]
    return poly, veins, 0.006


SHAPES = dict(maple=_maple, oak=_oak, elm=_elm, leaflet=_leaflet, boston=_boston, clover=_clover)
_cache = {}


def template(kind, i):
    """Channels: distance to the edge, vein, relief slope x and y, distance from the veins as 0...1, two noises."""
    if (kind, i) not in _cache:
        r = T.rng(f"{kind}{i}")
        X, Y = _local()
        amp = 0.045 if kind in ("maple", "oak", "boston") else 0.02
        P, Q = X + T.noise(TS, f"{kind}{i}x", 1, 4, 1.0) * amp * 0.35, Y + T.noise(TS, f"{kind}{i}y", 1, 4, 1.0) * amp * 0.35
        poly, veins, relief = SHAPES[kind](r)
        d = _sdf(poly, P, Q)
        vein, near = np.zeros_like(d), np.full_like(d, 9)
        for pts, w0, w1 in veins:
            l, t = _line(pts, P, Q)
            w = w0 + (w1 - w0) * t
            vein = np.maximum(vein, np.clip(1.4 - l / (w * 1.5), 0, 1) * np.clip(w / 0.0045, 0.35, 1))
            near = np.minimum(near, l - w * 0.6)
        panel = 1 - np.exp(-np.maximum(near, 0) / 0.022)
        px = BOX / TS
        h = T.blur(panel * relief, 1.2) + T.noise(TS, f"{kind}{i}h", 4, 30, 1.0) * 0.0016
        gy, gx = np.gradient(h, px)
        _cache[kind, i] = np.dstack([d, vein, -gx, gy, panel, T.noise(TS, f"{kind}{i}a", 2, 14, 1.0), T.noise(TS, f"{kind}{i}b", 12, 120, 0.7)]).astype(np.float32)
    return _cache[kind, i]


# ---------------------------------------------------------------- drawing

class Sheet:
    """A square image under construction. Positions are in image widths with y up; angles in radians, 0 is up, positive to the right."""

    def __init__(self, n, wrap=False, ss=SS):
        self.n, self.N, self.wrap, self.ss = n, n * ss, wrap, ss
        z = (lambda *c: np.zeros((self.N, self.N) + c, np.float32))
        self.col, self.tilt, self.rough, self.a, self.wide = z(3), z(2), z(), z(), z()
        self.ao = np.ones((self.N, self.N), np.float32)

    def area(self, x0, x1, y0, y1, pad):
        N = self.N
        c0, c1 = int(np.floor(x0 * N)) - pad, int(np.ceil(x1 * N)) + pad
        r0, r1 = int(np.floor((1 - y1) * N)) - pad, int(np.ceil((1 - y0) * N)) + pad
        if not self.wrap:
            c0, c1, r0, r1 = max(c0, 0), min(c1, N), max(r0, 0), min(r1, N)
            if c0 >= c1 or r0 >= r1:
                return None, None, None
        cs, rs = np.arange(c0, c1), np.arange(r0, r1)
        return (np.ix_(rs % N, cs % N) if self.wrap else np.s_[r0:r1, c0:c1]), ((cs + 0.5) / N)[None, :].astype(np.float32), (1 - (rs + 0.5) / N)[:, None].astype(np.float32)

    def put(self, ix, d, col, tilt, rough, shade=0.3, reach=14.0, open_=1.0):
        """d: distance to the outline in pixels of the drawing. Darkens what lies below within reach, then covers it.
        open_: how much of the sky the new piece sees."""
        a = np.clip(d + 0.5, 0, 1)
        if shade:
            self.ao[ix] *= 1 - shade * T.smooth(d, -reach, reach * 0.35)
        self.ao[ix] = self.ao[ix] * (1 - a) + a * open_
        self.rough[ix] = self.rough[ix] * (1 - a) + rough * a
        self.a[ix] = self.a[ix] * (1 - a) + a
        self.wide[ix] = np.maximum(self.wide[ix], np.clip(0.5 + d / (self.ss * 3.0), 0, 1))
        a = a[..., None]
        self.col[ix] = self.col[ix] * (1 - a) + col * a
        self.tilt[ix] = self.tilt[ix] * (1 - a) + tilt * a

    def leaf(self, tpl, x, y, ang, size, look, pitch=0.0, roll=0.0, bend=0.0, fold=0.2, curl=0.2, shade=0.3, open_=1.0):
        """look(fields, x, y) gives colour and roughness for the sampled fields."""
        c, s, kx, ky = np.cos(ang), np.sin(ang), size * np.cos(roll), size * np.cos(pitch)
        # local (lx, ly) to image: x + (c * lx * kx + s * ly * ky), y + (-s * lx * kx + c * ly * ky)
        q = np.array([(a * 0.72 * kx, b * ky) for a in (-1, 1) for b in (-0.2, 1.05)])
        ex, ey = x + c * q[:, 0] + s * q[:, 1], y - s * q[:, 0] + c * q[:, 1]
        ix, X, Y = self.area(ex.min(), ex.max(), ey.min(), ey.max(), 12)
        if ix is None:
            return
        dx, dy = X - x, Y - y
        lx, ly = (c * dx - s * dy) / kx, (s * dx + c * dy) / ky
        lx = lx - bend * ly ** 2
        u, v = (lx + BOX / 2) / BOX * TS - 0.5, (0.5 + BOX / 2 - ly) / BOX * TS - 0.5
        off = (u < 0) | (v < 0) | (u > TS - 2) | (v > TS - 2)
        f = T.sample(tpl, np.clip(u, 0, TS - 2), np.clip(v, 0, TS - 2))
        d = np.where(off, -1.0, f[..., 0]) * self.N * min(kx, ky)
        col, rough = look(f, lx, ly)
        sx = f[..., 2] - fold * lx / np.sqrt(lx * lx + 0.0016) + np.tan(roll)
        sy = f[..., 3] + curl * (ly - 0.35) * 1.6 + np.tan(pitch)
        self.put(ix, d, col, np.dstack([c * sx + s * sy, -s * sx + c * sy]), rough, shade, 0.13 * size * self.N, open_)

    def stroke(self, pts, w0, w1, col, rough=0.8, shade=0.25, light=None, open_=1.0):
        """A round twig or needle along points, width w0 to w1 in image widths. light: colour of its lit ridge."""
        pts = np.asarray(pts, float)
        w = max(w0, w1)
        ix, X, Y = self.area(pts[:, 0].min() - w, pts[:, 0].max() + w, pts[:, 1].min() - w, pts[:, 1].max() + w, 8)
        if ix is None:
            return
        l, t = _line(pts, X, Y)
        e = pts[-1] - pts[0]
        e = e / (np.hypot(*e) + 1e-9)
        side = (X - pts[0][0]) * e[1] - (Y - pts[0][1]) * e[0]
        hw = (w0 + (w1 - w0) * t) / 2
        k = np.clip(l / hw, 0, 1) * np.sign(side)
        k = k * 0.9
        c = np.broadcast_to(np.asarray(col, np.float32), l.shape + (3,))
        if light is not None:
            c = T.mix(c, np.asarray(light, np.float32), np.clip(1 - np.abs(k) * 2.2, 0, 1))
        self.put(ix, (hw - l) * self.N, c, np.dstack([k * e[1], -k * e[0]]), rough, shade, max(5.0, w * self.N), open_)

    def result(self, bake=0.55, floor=0.30):
        """Down to final size. bake: how much of the shading between leaves also darkens the colour."""
        n, ss = self.n, self.ss
        down = (lambda v: v.reshape((n, ss, n, ss) + v.shape[2:]).mean((1, 3)))
        a = down(self.a)
        ao = np.maximum(self.ao, floor)
        k = np.maximum(a, 1e-3)
        col = down(self.col * (self.a * ao ** bake)[..., None]) / k[..., None]
        tilt = down(self.tilt * self.a[..., None]) / k[..., None]
        rough, ao = down(self.rough * self.a) / k, down(ao * self.a) / k
        return dict(albedo=np.maximum(col, 0), alpha=down(self.wide), tilt=T.bleed(np.clip(tilt, -2.5, 2.5), a), rough=np.clip(T.bleed(rough, a), 0.1, 1), ao=np.clip(T.bleed(ao, a), 0, 1))


# ---------------------------------------------------------------- arranging leaves on a twig

def curve(x, y, ang, length, bend, k=9):
    """A line that starts at (x, y) in direction ang and turns by bend on its way."""
    t = np.linspace(0, 1, k)
    a = ang + bend * (t[:-1] + t[1:]) / 2
    d = length / (k - 1)
    return np.stack([x + np.concatenate(([0], np.cumsum(np.sin(a) * d))), y + np.concatenate(([0], np.cumsum(np.cos(a) * d)))], 1)


def along(pts, t):
    i = min(int(t * (len(pts) - 1)), len(pts) - 2)
    f = t * (len(pts) - 1) - i
    e = pts[i + 1] - pts[i]
    return pts[i] + e * f, np.arctan2(e[0], e[1])


def inside(x, y, grow=0.0):
    """The outline of a spray: a rounded fan that is narrower at the bottom."""
    w = (0.455 + grow) * (0.42 + 0.58 * T.smooth(y, -0.05, 0.36)) * np.sqrt(np.clip(1 - np.clip((y - 0.46) / (0.50 + grow), 0, 1) ** 2.4, 0, 1))
    return np.abs(x - 0.5) < w


def skeleton(r, sides, spread, reach, top=0.80):
    """The main twig and its side twigs, each with its length."""
    main = curve(0.5, -0.02, r.normal(0, 0.05), top, r.normal(0, 0.16))
    out = [main]
    first = r.integers(2)
    for i in range(sides):
        t = 0.10 + 0.82 * (i + r.uniform(0.1, 0.6)) / sides
        p, a = along(main, t)
        s = 1 if (i + first) % 2 else -1
        d = a + s * (spread * (1.08 - 0.45 * t) + r.normal(0, 0.08))
        l = reach * (0.75 + 0.45 * np.sin(np.pi * min(1, t * 0.95 + 0.15))) * r.uniform(0.85, 1.1)
        q = curve(p[0], p[1], d, l, -s * r.uniform(0.1, 0.5))
        k = [j for j in range(len(q)) if inside(q[j, 0], q[j, 1], -0.05)]
        q = q[:max(3, max(k, default=2) + 1)]
        out.append(q)
    return out


def arrange(r, lines, size, gap, target, splay=(0.6, 1.1), wide=0.62, stalk=0.12, spread=0.17, rim=0.022):
    """Places leaves: at the tips and in turn along every twig, then wherever the spray still has holes, until the share
    `target` of the image is covered. wide: width of a leaf over its length. Returns [(x, y, angle, size, foot)] with foot
    the point where the leaf stalk leaves its twig."""
    g = 160
    mask = np.zeros((g, g), bool)
    c = (np.arange(g) + 0.5) / g
    X, Y = c[None, :], c[:, None]
    room = inside(X, Y)
    out = []

    def add(foot, ang, z, stalk_=stalk):
        x, y = foot[0] + np.sin(ang) * z * stalk_, foot[1] + np.cos(ang) * z * stalk_
        for tx, ty in ((0, 1.0), (wide * 0.5, 0.6), (-wide * 0.5, 0.6)):
            px, py = x + (np.cos(ang) * tx + np.sin(ang) * ty) * z, y + (-np.sin(ang) * tx + np.cos(ang) * ty) * z
            if not (rim < px < 1 - rim and rim < py < 1 - rim):
                return False
        lx, ly = (np.cos(ang) * (X - x) - np.sin(ang) * (Y - y)) / z, (np.sin(ang) * (X - x) + np.cos(ang) * (Y - y)) / z
        mask[(lx / (wide * 0.42)) ** 2 + ((ly - 0.48) / 0.46) ** 2 < 1] = True
        out.append((x, y, ang, z, foot))
        return True

    for q in lines:
        l = np.hypot(*(q[1:] - q[:-1]).T).sum()
        p, a = along(q, 1.0)
        for _ in range(8):
            if add(p, a + r.normal(0, 0.25), size * r.uniform(0.85, 1.05), 0.03):
                break
        s = 1
        for t in np.arange(0.18, 0.97, gap / l):
            p, a = along(q, t + r.uniform(-0.2, 0.2) * gap / l)
            s = -s
            for _ in range(6):
                if add(p, a + s * r.uniform(*splay), size * r.uniform(0.78, 1.08)):
                    break
    feet = np.concatenate([np.array([along(q, t)[0] for t in np.linspace(0.15, 1, 24)]) for q in lines])
    for _ in range(6000):
        if mask.mean() >= target:
            break
        ys, xs = np.nonzero(room & ~mask)
        if not len(ys):
            break
        i = r.integers(len(ys))
        h = np.array((c[xs[i]], c[ys[i]]))
        d = np.hypot(*(feet - h).T) + r.uniform(0, 0.05, len(feet)) + 0.5 * np.maximum(feet[:, 1] - h[1], 0)
        f = feet[int(np.argmin(d))]
        z = size * r.uniform(0.75, 1.05)
        a = np.arctan2(h[0] - f[0], h[1] - f[1]) + r.normal(0, 0.35)
        base = h - np.array((np.sin(a), np.cos(a))) * z * r.uniform(0.35, 0.6)
        if np.hypot(*(base - f)) > spread + size:
            continue
        x = len(out)
        if add(base, a, z, 0.0):
            out[x] = out[x][:4] + (f,)
            feet = np.concatenate([feet, f + (base - f) * np.array([[0.45], [0.75]])])     # later leaves may branch from this stalk
    return out, float(mask.mean())


def pick(r, palette):
    w = np.array([p[0] for p in palette], float)
    return palette[r.choice(len(palette), p=w / w.sum())][1:]


def look(r, base, near=None, edge=None, vein=None, near_k=0.6, edge_k=0.6, vein_k=0.6, blotch=0.14, fine=0.05, spots=0.0, rough=0.6, under=False, spread=0.10, width=0.10):
    """The colouring of one leaf. near: colour close to the veins, edge: colour towards the rim, vein: the veins themselves."""
    tone = np.exp(r.normal(0, spread)) * np.exp(r.normal(0, spread * 0.35, 3))
    base, near, edge, vein = (None if v is None else np.asarray(v, np.float32) * tone.astype(np.float32) for v in (base, near, edge, vein))
    phase, amount = r.normal(0, 0.5), r.uniform(0.6, 1.2)

    def shade(f, lx, ly):
        d, v, panel, n1, n2 = f[..., 0], f[..., 1], f[..., 4], f[..., 5], f[..., 6]
        c = np.broadcast_to(base, d.shape + (3,))
        if near is not None:
            c = T.mix(c, near, np.clip((1 - T.smooth(panel, 0.1, 0.95)) * near_k * amount + 0.16 * n1 + phase * 0.12, 0, 1))
        if edge is not None:
            c = T.mix(c, edge, np.clip((1 - T.smooth(d + n1 * 0.02, 0.0, width)) * edge_k * amount, 0, 1))
        c = c * np.exp(n1 * blotch + n2 * fine)[..., None]
        if spots:
            c = T.mix(c, base * np.array((0.45, 0.35, 0.4), np.float32), T.smooth(n2 + n1 * 0.5, 2.6 - spots, 3.2 - spots) * 0.8)
        if vein is not None:
            c = T.mix(c, vein, v * vein_k)
        q = rough + n1 * 0.02 - 0.06 * v
        if under:
            l = T.luma(c)[..., None]
            c = (c * 0.80 + l * 0.20) * 1.10 + (0.014, 0.012, 0.006)
            q = q + 0.18
        return c.astype(np.float32), np.clip(q, 0.15, 1).astype(np.float32)
    return shade


def dress(sheet, r, kind, leaves, palette, variants=8, tilt=0.55, fold=(0.05, 0.40), curl=(-0.25, 0.5), under=0.08, stalk=None, stalk_width=0.0022, shade=0.42, deep=0.62, order=None, **k):
    """Draws the stalks and then the leaves, from the back to the front."""
    mixed = order is None
    order = r.permutation(len(leaves)) if mixed else order
    for i in order:
        x, y, a, z, foot = leaves[i]
        if np.hypot(x - foot[0], y - foot[1]) > 0.004:
            l, d = np.hypot(x - foot[0], y - foot[1]), np.arctan2(x - foot[0], y - foot[1])
            q = curve(foot[0], foot[1], d, l, r.normal(0, 0.5), 6)
            q = q + (np.array((x, y)) - q[-1]) * np.linspace(0, 1, 6)[:, None]
            sheet.stroke(q, stalk_width * 1.25, stalk_width, stalk if stalk is not None else (0.10, 0.07, 0.04), 0.7, 0.15, open_=0.8)
    for j, i in enumerate(order):
        x, y, a, z, _ = leaves[i]
        p = dict(zip(("base", "near", "edge", "vein"), pick(r, palette)))
        sheet.leaf(template(kind, int(r.integers(variants))), x, y, a, z * r.uniform(1.0, 1.06), look(r, **p, **k, under=r.random() < under), pitch=float(np.clip(r.normal(0, tilt * 0.8), -0.95, 0.95)),
                   roll=float(np.clip(r.normal(0, tilt), -1.0, 1.0)), bend=r.normal(0, 0.10), fold=r.uniform(*fold), curl=r.uniform(*curl), shade=shade, open_=deep + (1 - deep) * min(1, 1.25 * j / len(order) if mixed else 1.6 * r.random()))


def twigs(sheet, lines, w0, col, light):
    for i, q in enumerate(lines[1:] + lines[:1]):
        w = w0 if i == len(lines) - 1 else w0 * 0.62
        sheet.stroke(q, w, w * 0.42, col, 0.85, 0.2, light)


# ---------------------------------------------------------------- the cards

@maps("leaves_maple", 1024)
def leaves_maple(n):
    """Red maple in October: orange to red, with yellow left along the veins. Leaves of about 8 cm on a card of 0.8 m."""
    r, s = T.rng("maplecard3"), Sheet(n)
    lines = skeleton(r, 9, 0.88, 0.42)
    leaves, _ = arrange(r, lines, 0.070, 0.029, 0.0, (0.7, 1.25), 0.95, 0.34)
    twigs(s, lines, 0.0052, (0.085, 0.060, 0.048), (0.17, 0.13, 0.11))
    palette = [(0.30, (0.420, 0.105, 0.022), (0.600, 0.290, 0.035), (0.330, 0.050, 0.020), (0.560, 0.250, 0.055)),
               (0.28, (0.360, 0.050, 0.020), (0.480, 0.150, 0.028), (0.240, 0.026, 0.018), (0.440, 0.140, 0.050)),
               (0.18, (0.250, 0.026, 0.020), (0.350, 0.060, 0.026), (0.160, 0.018, 0.018), (0.340, 0.090, 0.050)),
               (0.12, (0.570, 0.260, 0.030), (0.610, 0.390, 0.050), (0.440, 0.120, 0.020), (0.600, 0.420, 0.100)),
               (0.03, (0.400, 0.310, 0.045), (0.240, 0.260, 0.050), (0.500, 0.190, 0.025), (0.420, 0.380, 0.100))]
    dress(s, r, "maple", leaves, palette, tilt=0.55, stalk=(0.26, 0.055, 0.035), stalk_width=0.0016, rough=0.78, blotch=0.045, fine=0.03, spots=0.12, vein_k=0.85)
    return s.result()


@maps("leaves_oak", 1024)
def leaves_oak(n):
    """Red oak late in autumn: russet to leather brown, some still olive. Leaves of about 13 cm."""
    r, s = T.rng("oakcard2"), Sheet(n)
    lines = skeleton(r, 6, 0.84, 0.38)
    leaves, _ = arrange(r, lines, 0.135, 0.040, 0.0, (0.5, 1.15), 0.68, 0.10)
    twigs(s, lines, 0.0070, (0.080, 0.060, 0.045), (0.16, 0.13, 0.10))
    palette = [(0.40, (0.250, 0.100, 0.038), (0.330, 0.155, 0.055), (0.165, 0.062, 0.028), (0.400, 0.230, 0.105)),
               (0.24, (0.185, 0.060, 0.028), (0.260, 0.095, 0.036), (0.120, 0.038, 0.022), (0.330, 0.170, 0.085)),
               (0.22, (0.320, 0.165, 0.062), (0.370, 0.220, 0.085), (0.220, 0.095, 0.038), (0.440, 0.290, 0.140)),
               (0.14, (0.190, 0.140, 0.040), (0.175, 0.165, 0.045), (0.230, 0.095, 0.035), (0.330, 0.270, 0.110))]
    dress(s, r, "oak", leaves, palette, tilt=0.50, fold=(0.05, 0.45), curl=(-0.4, 0.7), rough=0.78, blotch=0.14, spots=0.45)
    return s.result()


@maps("leaves_elm", 1024)
def leaves_elm(n):
    """Elm and zelkova turning: yellow-green to gold, narrow toothed leaves of about 8 cm with parallel veins."""
    r, s = T.rng("elmcard2"), Sheet(n)
    lines = skeleton(r, 7, 0.84, 0.41)
    leaves, _ = arrange(r, lines, 0.088, 0.023, 0.0, (0.6, 1.15), 0.52, 0.05)
    twigs(s, lines, 0.0055, (0.070, 0.052, 0.040), (0.15, 0.115, 0.09))
    palette = [(0.32, (0.360, 0.325, 0.045), (0.270, 0.290, 0.050), (0.430, 0.290, 0.040), (0.430, 0.400, 0.110)),
               (0.30, (0.510, 0.350, 0.040), (0.430, 0.360, 0.055), (0.440, 0.220, 0.035), (0.560, 0.430, 0.120)),
               (0.22, (0.190, 0.230, 0.045), (0.150, 0.215, 0.050), (0.320, 0.280, 0.050), (0.300, 0.330, 0.110)),
               (0.16, (0.440, 0.240, 0.040), (0.480, 0.320, 0.050), (0.300, 0.130, 0.035), (0.500, 0.340, 0.110))]
    dress(s, r, "elm", leaves, palette, tilt=0.50, fold=(0.10, 0.45), rough=0.78, blotch=0.10, spots=0.4, width=0.07)
    return s.result()


@maps("leaves_locust", 1024)
def leaves_locust(n):
    """Honey locust in clear yellow: feathered leaves of 18 to 24 leaflets, each about 3 cm."""
    r, s = T.rng("locustcard2"), Sheet(n)
    lines = skeleton(r, 7, 0.80, 0.37)
    leaves, _ = arrange(r, lines, 0.175, 0.050, 0.0, (0.45, 1.05), 0.36, 0.02, 0.10, 0.05)
    twigs(s, lines, 0.0060, (0.085, 0.060, 0.045), (0.17, 0.13, 0.10))
    palette = [(0.50, (0.580, 0.395, 0.034), (0.520, 0.400, 0.045), None, (0.560, 0.430, 0.110)),
               (0.26, (0.470, 0.370, 0.042), (0.350, 0.330, 0.050), None, (0.480, 0.420, 0.110)),
               (0.14, (0.310, 0.310, 0.048), (0.210, 0.260, 0.050), None, (0.360, 0.370, 0.110)),
               (0.10, (0.600, 0.330, 0.030), (0.560, 0.350, 0.040), None, (0.560, 0.390, 0.100))]
    for j, i in enumerate(r.permutation(len(leaves))):
        x, y, a, z, foot = leaves[i]
        q = curve(x, y, a, z * 0.96, r.normal(0, 0.45))
        if np.hypot(x - foot[0], y - foot[1]) > 0.004:
            s.stroke([foot, (x, y)], 0.0022, 0.0020, (0.20, 0.15, 0.04), 0.7, 0.1)
        s.stroke(q, 0.0021, 0.0014, (0.34, 0.27, 0.05), 0.7, 0.12)
        pairs, leafcol = int(r.integers(10, 14)), pick(r, palette)
        lean, open_ = r.uniform(1.0, 1.35), r.normal(0, 0.35)
        for k in range(pairs):
            t = 0.10 + 0.88 * (k + 0.5) / pairs
            p, d = along(q, t)
            m = 0.0405 * (0.80 + 0.35 * np.sin(np.pi * min(1, t + 0.12))) * r.uniform(0.9, 1.08) * z / 0.25
            for e in (-1, 1):
                c = leafcol if r.random() < 0.75 else pick(r, palette)
                s.leaf(template("leaflet", int(r.integers(5))), p[0], p[1], d + e * (lean - 0.35 * t) + r.normal(0, 0.10), m, look(r, c[0], c[1], None, c[3], near_k=0.5, vein_k=0.45, blotch=0.06, rough=0.78, spread=0.07),
                       pitch=0.0, roll=float(np.clip(open_ * e + r.normal(0, 0.35), -1.0, 1.0)), bend=r.normal(0, 0.05), fold=r.uniform(0.0, 0.35), curl=r.uniform(-0.2, 0.3), shade=0.26, open_=0.66 + 0.34 * min(1, 1.25 * j / len(leaves)))
    return s.result(bake=0.5)


NEEDLE = [(0.45, (0.040, 0.080, 0.034)), (0.30, (0.030, 0.062, 0.030)), (0.18, (0.060, 0.105, 0.038)), (0.07, (0.110, 0.115, 0.040))]


@maps("needles_pine", 1024)
def needles_pine(n):
    """A bough of pine: bundles of long needles around the twigs. The card shows 0.65 m, the needles are 9 to 12 cm long."""
    r, s = T.rng("pinecard3"), Sheet(n)
    lines = skeleton(r, 7, 0.98, 0.42, 0.80)
    more = []
    for q in lines[1:]:
        for t in (0.5,):
            p, a = along(q, t)
            more.append(curve(p[0], p[1], a + r.choice((-1, 1)) * r.uniform(0.5, 0.8), r.uniform(0.08, 0.15), r.normal(0, 0.2)))
    lines += [q for q in more if inside(q[-1, 0], q[-1, 1], -0.05)]
    twigs(s, lines, 0.0100, (0.110, 0.070, 0.040), (0.20, 0.14, 0.09))
    tufts = []
    for q in lines:
        l = np.hypot(*(q[1:] - q[:-1]).T).sum()
        for t in np.arange(0.15, 1.0, 0.0085 / l):
            tufts.append((q, t))
        tufts += [(q, 1.0)] * 9
    order = r.permutation(len(tufts))
    for j, i in enumerate(order):
        q, t = tufts[i]
        p, a = along(q, min(1, t))
        side = r.choice((-1, 1)) * r.uniform(0.15, 1.25 if t < 1 else 0.7)
        tone = np.asarray(pick(r, NEEDLE)[0]) * np.exp(r.normal(0, 0.15))
        for _ in range(5):
            l = 0.135 * r.uniform(0.78, 1.10) * np.cos(r.normal(0, 0.45))
            c = curve(p[0], p[1], a + side + r.normal(0, 0.12), l, -side * r.uniform(0.0, 0.45), 5)
            if not (0.022 < c[-1, 0] < 0.978 and 0.022 < c[-1, 1] < 0.978):
                continue
            k = tone * np.exp(r.normal(0, 0.12))
            s.stroke(c, 0.0040, 0.0022, k, 0.75, 0.16, k * 1.55, open_=0.55 + 0.45 * min(1, 1.3 * j / len(order)))
    return s.result(bake=0.7, floor=0.22)


@maps("leaves_hedge", 1024)
def leaves_hedge(n):
    """Clipped yew, seamless, 0.55 m wide: short sprigs with two ranks of flat dark needles, new growth a little lighter."""
    r, s = T.rng("yew2"), Sheet(n, wrap=True)
    m = 0.55
    layers = ((210, 0.42), (190, 0.62), (170, 0.85), (150, 1.0))
    for depth, (count, light) in enumerate(layers):
        for i in range(count):
            x, y = r.random(2)
            a, l = r.uniform(-np.pi, np.pi), r.uniform(0.045, 0.085) / m
            q = curve(x, y, a, l, r.normal(0, 0.4), 6)
            young = r.random() < 0.16 * depth / 3
            tone = np.array((0.070, 0.130, 0.036) if young else (0.034, 0.070, 0.026)) * light * np.exp(r.normal(0, 0.16)) * np.exp(r.normal(0, 0.05, 3))
            s.stroke(q, 0.0036, 0.0026, (0.075, 0.075, 0.030), 0.8, 0.2)
            k, flat = int(l * m / 0.0030), r.uniform(0.55, 1.0)
            for j in range(k):
                t = (j + 0.5) / k
                p, d = along(q, t)
                for e in (-1, 1):
                    z = r.uniform(0.017, 0.024) / m * (0.55 + 0.55 * np.sin(np.pi * min(1, 0.22 + 0.72 * t))) * (flat if e > 0 else 1.0)
                    c = tone * np.exp(r.normal(0, 0.10))
                    s.stroke(curve(p[0], p[1], d + e * (1.05 - 0.45 * t) + r.normal(0, 0.12), z, -e * 0.25, 4), 0.0044, 0.0030, c, 0.42, 0.10, c * 1.5)
    return s.result(bake=0.6, floor=0.18)


@maps("ivy", 1024)
def ivy(n):
    """Boston ivy flat on a wall, the kind that grows by Ruggles: glossy three-pointed leaves of 7 to 12 cm that hang down like
    shingles. Mostly deep green, about a third already bronze to crimson. The card shows one metre and thins out to all sides."""
    r, s = T.rng("ivycard2"), Sheet(n)
    stems = [curve(0.5 + r.normal(0, 0.05), -0.02, r.normal(0, 0.12) + 0.42 * (i - 3) / 3, r.uniform(0.62, 0.86), r.normal(0, 0.5) - 0.25 * (i - 3) / 3) for i in range(7)]
    side = []
    for q in stems:
        for t in np.linspace(0.2, 0.95, 6):
            p, a = along(q, t)
            side.append(curve(p[0], p[1], a + r.choice((-1, 1)) * r.uniform(0.6, 1.3), r.uniform(0.08, 0.20), r.normal(0, 0.6)))
    lines = []
    for q in stems + side:
        k = int(np.argmin((q[:, 0] > 0.06) & (q[:, 0] < 0.94) & (q[:, 1] < 0.94))) or len(q)
        if k > 2:
            lines.append(q[:k])
            s.stroke(q[:k], 0.0046, 0.0022, (0.085, 0.060, 0.045), 0.85, 0.2, (0.16, 0.12, 0.09))
    feet = np.concatenate([np.array([along(q, t)[0] for t in np.linspace(0, 1, 30)]) for q in lines])
    leaves, edge = [], 0.10 * np.sin(np.linspace(0, 2 * np.pi, 64) * 3 + 1) + 0.06 * np.sin(np.linspace(0, 2 * np.pi, 64) * 7)
    while len(leaves) < 520:
        if r.random() < 0.45:
            x, y = feet[r.integers(len(feet))] + r.normal(0, 0.035, 2)
        else:
            x, y = 0.5 + r.uniform(-0.46, 0.46), r.uniform(0.05, 0.97)
        z, d = r.uniform(0.060, 0.112), np.hypot((x - 0.5) / 0.47, (y - 0.50) / 0.48)
        out = d + edge[int((np.arctan2(y - 0.5, x - 0.5) + np.pi) / (2 * np.pi) * 63)]
        if r.random() < T.smooth(out, 0.66, 1.04) or not (z * 0.62 + 0.02 < x < 0.98 - z * 0.62 and z + 0.03 < y < 0.97 - z * 0.2):
            continue
        p = feet[int(np.argmin(np.hypot(feet[:, 0] - x, feet[:, 1] - y)))]
        leaves.append((x, y, np.pi + r.normal(0, 0.45), z, p if np.hypot(x - p[0], y - p[1]) < 0.08 else np.array((x, y))))
    order = np.argsort([q[1] + r.normal(0, 0.05) for q in leaves])        # upper leaves hang over the lower ones
    green = [(0.42, (0.046, 0.088, 0.024), (0.070, 0.120, 0.034), (0.040, 0.070, 0.022), (0.130, 0.180, 0.070)),
             (0.24, (0.070, 0.115, 0.028), (0.095, 0.145, 0.040), (0.090, 0.085, 0.024), (0.160, 0.200, 0.080))]
    red = [(0.12, (0.105, 0.060, 0.024), (0.075, 0.090, 0.030), (0.130, 0.036, 0.020), (0.190, 0.140, 0.060)), (0.14, (0.215, 0.030, 0.020), (0.240, 0.060, 0.026), (0.140, 0.018, 0.016), (0.300, 0.110, 0.060)),
           (0.08, (0.310, 0.080, 0.024), (0.300, 0.140, 0.036), (0.220, 0.032, 0.018), (0.380, 0.190, 0.070))]
    dress(s, r, "boston", leaves, green + red, tilt=0.30, fold=(0.0, 0.30), curl=(0.0, 0.6), under=0.0, stalk=(0.19, 0.055, 0.035), stalk_width=0.0024, rough=0.40, blotch=0.10, shade=0.40, width=0.09, order=order)
    return s.result(bake=0.6)


for name, guess in (("leaves_locust", "#8A9A3E"), ("leaves_oak", "#6E7A35"), ("leaves_maple", "#7C8A38"), ("leaves_elm", "#6D8038"), ("leaves_hedge", "#3F5F2C"), ("needles_pine", "#31502F"), ("ivy", "#3E612E")):
    mat(name, "foliage", name, None, rough=None, flags=["alphaTest", "foliage"], guess=guess)
