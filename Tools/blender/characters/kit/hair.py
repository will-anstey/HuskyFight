"""Hair for human heads: sculpted caps with combed locks, buns, braids, tails, dreadlocks, curls and beards. Each maker returns a list of Parts.
flow(points) gives the direction in which the hair lies. Colours: color, light (tips), streak=(function of px that gives a mask, colour)."""
import numpy as np

from .geo import Geo, catmull, join, smoothstep, tube
from .sdf import V, cone, ell, folded, path, smax, smin, solid, tidy
from .native import cells, noise


def line(H, p, forehead=0.050, temple=0.0, ear=0.0, nape=0.0):
    """Metres above the hairline (negative on bare skin). forehead: height above the brows; the rest moves the line up at temple, ear and nape."""
    y1, ze = H.marks["ear_r"][1], H.marks["ear_r"][2]
    f = H.face if hasattr(H, "face") else {k: H.p(k) for k in ("glabella", "forehead")}
    g, y0, eye = f["glabella"][2], f["forehead"][1], H.marks["eye_r"][2]
    k = H.scale
    z = np.interp(p[:, 1], [y1 - 0.09 * k, y1 - 0.030 * k, y1 - 0.010 * k, y1 + 0.004 * k, y1 + 0.014 * k, y1 + 0.032 * k, y1 + 0.052 * k, y0],
                  [ze - 0.050 * k + nape, ze - 0.040 * k + nape, ze - 0.012 * k + ear, ze + 0.014 * k + ear, ze + 0.004 * k + ear, eye + 0.020 * k + temple, g + forehead * 0.70, g + forehead])
    return p[:, 2] - z - 0.10 * np.maximum(np.abs(p[:, 0]) - 0.045, 0) * (p[:, 1] > y1 + 0.04)


def center(H):
    return H.j["head"] * [0, 1, 0] + V(0, 0.004, (H.p("crown")[2] + H.p("menton")[2]) / 2 + 0.028)


def back(H, up=0.25, part=0.0):
    """Combed backwards from the forehead. part: x of a parting, from which the hair also falls to the sides."""
    def f(p):
        d = np.stack([(p[:, 0] - part) * 5.0, np.full(len(p), -1.0), np.full(len(p), -up) + 1.2 * smoothstep(0.02, 0.10, p[:, 1])], 1)
        return d
    return f


def down(H, part=0.0, away=0.6):
    """Falls from the crown or a parting to all sides."""
    c = H.p("crown")
    return lambda p: np.stack([(p[:, 0] - part) * 9 * away, (p[:, 1] - c[1] + 0.02) * 7 * away, -np.clip((c[2] - p[:, 2]) * 16, 0.05, 1.6)], 1)


def towards(point):
    """Pulled together at a point: bun, tail, braid."""
    a = np.asarray(point, float)
    return lambda p: (a - p) / np.maximum(np.linalg.norm(a - p, axis=1), 1e-6)[:, None]


def nape(H, up=0.014, out=0.006, x=0.0):
    """Point at the back of the head just above the hairline, where a braid or tail starts. up: metres above the hairline."""
    z = H.marks["ear_r"][2] - 0.050 * H.scale + up
    p = np.stack([np.full(400, x), np.linspace(center(H)[1] - 0.20, center(H)[1], 400), np.full(400, z)], 1)
    return p[int(np.argmax(H.dist(p, 2) < 0))] - V(0, out, 0)


def cap(H, thick=0.012, flow=None, tris=900, clumps=0.0016, freq=55.0, length=0.07, line_=None, shape=None, soft=0.007, smooth=2, name="hair", step=0.0034, ears=True, lo=None, hi=None, seed=1, joints=None, density=1.0, edge=0, edge_len=0.022, blunt=False, **opts):
    """Hair that covers the skull above the hairline. thick: metres, or function of folded points. shape(q, d): adds volume (fringe, quiff, bob).
    blunt: full thickness right at the hairline, otherwise the hair grows out of the skin. clumps, freq: depth and fineness of the locks. ears: keep the ears free. edge: number of loose tufts along the border."""
    from . import fur, ops
    from .part import Part
    flow = flow or back(H)
    ln = dict(line_ or {})
    e = H.marks["ear_r"]

    def f(p):
        q = folded(p)
        k = line(H, q, **ln)
        t = thick(q) if callable(thick) else thick
        d = H.dist(q, smooth) - t * (1 if blunt else 0.10 + 0.90 * np.clip(k / 0.030, 0, 1) ** 0.6)
        d = smax(d, -k * 0.8, soft if blunt else 0.002)
        if shape is not None:
            d = shape(p, d)
        if ears:
            d = smax(d, -ell(q, e + V(0.014, 0.004, 0.0), (0.030, 0.021, 0.034)), 0.004)
        return d
    c = H.p("crown")
    lo = (-0.13, c[1] - 0.17, H.p("menton")[2] - 0.08) if lo is None else lo
    hi = (0.13, c[1] + 0.17, c[2] + 0.09) if hi is None else hi
    g = solid(f, lo, hi, step, 1)
    fur.lay(g, flow, clumps, freq, length, seed)
    g = g.take(H.dist(folded(g.centers()), smooth) > 0.0012)
    low = ops.decimate(g, tris)
    n = low.smooth(1, 0.5, values=low.normals())[np.where(low.f < 0, low.f[:, [2]], low.f)].mean(1)
    tidy(low, np.where(n[:, 2] > 0.6, 2, np.where(n[:, 1] < -0.1, 0, np.where(n[:, 0] > 0, 1, 3))), 0.05)
    _weigh(low, joints)
    out = [Part(name, low, g, group="hair", front=0.010, back=0.012, density=density, **{"paint": "locks", **opts})]
    if edge:
        e_, ef, _ = low.edges()
        b = low.v[np.unique(e_[ef[:, 1] < 0])]
        k = np.array([np.min(((b - v) ** 2).sum(1)) for v in low.v]) ** 0.5
        t = fur.tufts(low, flow, smoothstep(0.016, 0.004, k), edge * 3, edge_len, edge_len * 0.8, lambda p: np.random.default_rng(3).integers(1, 4, len(p)), 0.25, 5)
        r = t.v.reshape(-1, 6, 3)                                             # only tufts that really stick out: roots hidden, tips free
        ok = np.flatnonzero((f(r[:, :2].mean(1)) < 0.0005) & (f(r[:, 2:4].mean(1)) > -0.0015) & (f(r[:, 4:].mean(1)) > 0.0015) & (f(r[:, 4]) > 0) & (f(r[:, 5]) > 0))[:edge]
        t = t.take(np.isin(np.arange(len(t.f)) // 2, ok))
        _weigh(t, joints)
        out.append(Part(name + "_tufts", t, None, group="hair", paint="tufts", strands=True, density=2.4, drop=2, tones=shades(opts.get("color", "#2A2A2E"), opts.get("light"))))
    return out


def _weigh(g, joints=None):
    from .human import one
    from .wear import blend
    if joints:
        return blend(g, joints)
    g.at["W"] = one("head", len(g.v))
    return g


def shades(color, light=None):
    """Four tones for loose tufts."""
    from .paint import lin
    a = lin(color)
    b = lin(light) if light is not None else a * 1.9 + 0.012
    return [a * 0.75, a, a * 0.5 + b * 0.5, b]


def lump(H, center_, radii, flow=None, joint="head", tris=260, clumps=0.0022, freq=70.0, name="bun", twist=2.2, shape=None, joints=None, **opts):
    """A bun or puff. Without flow the hair winds around the axis from the skull through the bun."""
    from . import fur, ops
    from .part import Part
    c, r = np.asarray(center_, float), np.asarray(radii, float)
    ax = c - center(H)
    ax /= np.linalg.norm(ax)
    f = shape or (lambda p: ell(p, c, r))
    g = solid(f, c - r.max() * 1.5, c + r.max() * 1.5, 0.0032, 1)
    wind = flow or (lambda p: np.cross(ax, p - c) * twist / r.max() + (p - c) * 0.4 / r.max())
    fur.lay(g, wind, clumps, freq, 0.06, 7)
    low = ops.decimate(g, tris)
    n = low.normals()[np.where(low.f < 0, low.f[:, [2]], low.f)].mean(1)
    tidy(low, (n @ ax > 0).astype(int), 0.1)
    _weigh(low, joints or None)
    if not joints and joint != "head":
        from .human import one
        low.at["W"] = one(joint, len(low.v))
    return [Part(name, low, g, group="hair", front=0.008, back=0.008, **{"paint": "locks", **opts})]


def tail(H, points, radii, tris=420, clumps=0.0024, freq=45.0, name="tail", joints=None, flat=1.0, **opts):
    """A bundle along a curve: ponytail, thick lock, ends of a scarf-like fringe."""
    from . import fur, ops
    from .part import Part
    pts = catmull(np.asarray(points, float), 14)
    rad = np.interp(np.linspace(0, 1, 14), np.linspace(0, 1, len(radii)), radii)
    g = solid(lambda p: path(p, pts, rad, 0.006), pts.min(0) - max(rad) * 1.5, pts.max(0) + max(rad) * 1.5, 0.0034, 1)
    t = np.gradient(pts, axis=0)
    flow = lambda p: t[np.linalg.norm(p[:, None] - pts[None], axis=2).argmin(1)]
    fur.lay(g, flow, clumps, freq, 0.09, 9)
    low = ops.decimate(g, tris)
    tidy(low, (low.normals()[np.where(low.f < 0, low.f[:, [2]], low.f)].mean(1)[:, 1] > 0).astype(int), 0.08)
    _weigh(low, joints)
    return [Part(name, low, g, group="hair", front=0.008, back=0.008, **{"paint": "locks", **opts})]


def braid(H, points, radius=0.020, tip=0.45, pitch=1.15, tris=900, name="braid", joints=None, side=(1, 0, 0), **opts):
    """Three strands plaited along a curve, for example from the nape down the back. radius: half the width, tip: share of it at the end."""
    from . import fur, ops
    from .part import Part
    pts = catmull(np.asarray(points, float), 60)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    n = max(int(s[-1] / (radius * pitch * 0.5)), 4)
    at = lambda x: np.array([np.interp(x, s, pts[:, k]) for k in range(3)])
    knots = []
    for i in range(n):
        x = (i + 0.5) / n * s[-1]
        t = at(min(x + 0.004, s[-1])) - at(max(x - 0.004, 0))
        t /= np.linalg.norm(t)
        b = np.asarray(side, float) - t * (np.asarray(side, float) @ t)
        b /= np.linalg.norm(b)
        w, m = radius * (1 + (tip - 1) * (i / n) ** 1.5), 1 if i % 2 else -1
        d = t * np.cos(0.62) - b * m * np.sin(0.62)
        o = np.cross(d, np.cross(t, b))
        knots.append((at(x) + b * m * w * 0.42, (w * 0.98, w * 0.52, w * 0.62), np.stack([d, o / np.linalg.norm(o), np.cross(t, b)])))

    def f(p):
        out = None
        for c, r, a in knots:
            e = ell(p, c, r, a)
            out = e if out is None else smin(out, e, 0.0018)
        return out
    g = solid(f, pts.min(0) - radius * 2.2, pts.max(0) + radius * 2.2, 0.0030, 1)
    kc, kd = np.array([k[0] for k in knots]), np.array([k[2][0] for k in knots])
    fur.lay(g, lambda p: kd[np.linalg.norm(p[:, None] - kc[None], axis=2).argmin(1)], 0.0006, 120, 0.03, 4)
    low = ops.decimate(g, tris)
    v = np.cross(pts[-1] - pts[0], side)
    tidy(low, (low.normals()[np.where(low.f < 0, low.f[:, [2]], low.f)].mean(1) @ v > 0).astype(int), 0.05)
    _weigh(low, joints)
    return [Part(name, low, g, group="hair", front=0.006, back=0.008, **{"paint": "locks", **opts})]


def locs(H, count=46, length=0.26, radius=0.0062, joints=None, line_=None, fall=None, seed=2, name="locs", sides=5, **opts):
    """Dreadlocks from the whole scalp, hanging around the head and over the shoulders. length: metres, or function of the root."""
    from .part import Part
    rng = np.random.default_rng(seed)
    c, crown = center(H), H.p("crown")
    out, k = [], 0
    gold = np.pi * (3 - 5 ** 0.5)

    def roots(n):                                                             # evenly over the scalp, from the crown to the hairline
        z = 1 - (np.arange(n) + 0.5) / n * 1.75
        a = np.arange(n) * gold
        d = np.stack([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z], 1)
        p = c + d[:, None] * np.linspace(0.02, 0.17, 151)[:, None]
        h = H.dist(folded(p.reshape(-1, 3)), 1).reshape(n, -1)
        p = p[np.arange(n), np.argmax(h > 0, axis=1)]
        ok = line(H, folded(p), **(line_ or {})) > 0.004
        return p[ok], d[ok]
    n = count
    while len(roots(n)[0]) < count:
        n = int(n * 1.12) + 1
    for p, d in zip(*roots(n)):
        k += 1
        l = (length(p) if callable(length) else length) * (0.85 + 0.3 * rng.random())
        out_ = np.array([d[0], d[1] - 0.25, 0]) / max(np.hypot(d[0], d[1] - 0.25), 0.2)
        side = (np.sign(d[0]) if abs(d[0]) > 0.02 else (1 if k % 2 else -1)) * V(1, 0, 0)
        front = float(smoothstep(-0.1, 0.35, d[1]))                            # locks over the face are swept to the side
        out_ = out_ * (1 - front) + (side * 1.0 - V(0, 0.55, 0)) * front
        q, v, pts = p - d * 0.003, d * 0.8 + out_ * (0.5 + 1.3 * front), [p - d * 0.003]
        for s in range(7):
            v = v * 0.55 + np.array([out_[0] * 0.10, out_[1] * 0.10, -1.0]) * 0.75
            q = q + v / np.linalg.norm(v) * l / 7
            for _ in range(3):                                                # stay outside head and shoulders
                e = float(H.dist(folded(q[None]), 6)[0])
                if e < radius + 0.004:
                    g = np.array([float(H.dist(folded((q + o)[None]), 6)[0]) - e for o in np.eye(3) * 0.004]) / 0.004
                    q = q + g / max(np.linalg.norm(g), 1e-3) * (radius + 0.005 - e)
            if q[1] > c[1] + 0.035 and abs(q[0]) < 0.082 and q[2] < H.p("glabella")[2] + 0.03:
                q = q * [0, 1, 1] + side * 0.082
            pts.append(q)
        r = radius * (0.9 + 0.3 * rng.random())
        t = tube(catmull(pts, 9), np.interp(np.linspace(0, 1, 9), [0, 0.1, 0.85, 1], [0.7, 1, 0.95, 0.55]) * r, sides, up=(0, 1, 0.01))
        t.fa["panel"][:] = k
        out.append(t)
    g = _weigh(join(out), joints)
    return [Part(name, g, None, group="hair", density=0.8, **{"paint": "locks", "twist": True, **opts})]


def beard(H, thick=0.007, tris=420, high=0.0, mustache=True, full=True, chin=0.0, clumps=0.0010, freq=95.0, name="beard", **opts):
    """Beard along the jaw. full: up to the ears, otherwise only around the mouth (goatee). high: moves the upper edge, chin: extra length."""
    from . import fur, ops
    from .part import Part
    s, f, eye, ear = H.scale, {k: H.p(k) for k in ("nose_base", "lip_top", "lip_up", "lip_low", "chin", "menton", "throat")}, H.marks["eye_r"], H.marks["ear_r"]
    corner = H.p("mouth_corner_r")

    def region(q):
        x, y, z = q.T
        up = np.interp(x, np.array([0, 0.018, 0.030, 0.045, 0.060, 0.078]) * s, [f["nose_base"][2] - 0.003, f["nose_base"][2] - 0.005, f["lip_top"][2] - 0.010, f["lip_top"][2] - 0.018, eye[2] - 0.052 * s, eye[2] - 0.028 * s]) + high
        d = np.maximum(z - up, f["menton"][2] - 0.022 * s - z + 0.25 * (f["menton"][1] - y))
        d = np.maximum(d, ear[1] + 0.012 * s - y)
        m = np.hypot(x / (corner[0] * 0.98), (z - (f["lip_up"][2] + f["lip_low"][2]) / 2) / (0.0092 * s)) - 1
        d = np.maximum(d, np.where(y > corner[1] - 0.012, -m * 0.008, -1.0))
        if not mustache:
            d = np.maximum(d, z - corner[2] + 0.002)
        if not full:
            d = np.maximum(d, x - corner[0] - 0.007 * s)
        return d

    def shape(p):
        q = folded(p)
        t = thick * smoothstep(0.004, -0.010, region(q)) + chin * np.exp(-((q[:, 0] / 0.022) ** 2 + ((q[:, 2] - f["menton"][2]) / 0.016) ** 2))
        return np.maximum(H.dist(q, 1) - np.maximum(t, 0.0003), region(q))
    m = f["menton"]
    g = solid(shape, (-0.10, ear[1] - 0.02, m[2] - 0.07), (0.10, m[1] + 0.07, eye[2]), 0.0026, 1)
    flow = lambda p: np.stack([p[:, 0] * 6 * (p[:, 2] > corner[2]), 0.25 - 4 * np.abs(p[:, 0]), np.full(len(p), -1.0)], 1)
    fur.lay(g, flow, clumps, freq, 0.03, 3)
    g = g.take(H.dist(folded(g.centers()), 1) > 0.0003)
    low = ops.decimate(g, tris)
    tidy(low, np.where(np.abs(low.centers()[:, 0]) < 0.03, 0, np.where(low.centers()[:, 0] > 0, 1, 2)), 0.05)
    H.weigh(low, 0, 1)
    return [Part(name, low, g, group="hair", front=0.006, back=0.008, density=1.3, **{"paint": "locks", "rough": 0.62, **opts})]


def coils(H, thick=0.014, size=0.0062, depth=0.0030, tris=900, name="hair", taper=0.6, **opts):
    """Short tight curls. taper: share of the thickness that is lost at the sides and the nape."""
    e = H.marks["ear_r"][2]
    t = (lambda q: thick * (1 - taper * smoothstep(e + 0.055, e - 0.01, q[:, 2]))) if not callable(thick) else thick
    out = cap(H, t, down(H), tris, clumps=0.0, name=name, **{"paint": "locks", "curl": 1 / size, "rough": 0.72, **opts})
    g = out[0].high
    d, _, r = cells(g.v.astype(np.float32), 1 / size, 3)
    g.v = g.v + g.normals() * (depth * (0.55 - np.clip(d, 0, 1.1)) * (0.7 + 0.6 * r))[:, None]
    return out


def bob(H, low=None, wide=0.0, fringe=True, part=0.02, tris=1100, joints=None, face=0.050, wave=0.0, **opts):
    """Hair that hangs around the face down to the height low (chin by default; shoulders for long hair, then with joints=[(1.38, "chest"), (1.50, "neck"), (1.56, "head")]).
    face: how far the hair reaches forward beside the face, fringe: over the forehead."""
    c, m = center(H), H.p("menton")
    low = m[2] - 0.004 if low is None else low
    top = H.p("crown")[2]
    rx, ry, y0 = 0.101 + wide, 0.108 + wide, c[1] - 0.012

    def curtain(p, d):
        q = folded(p)
        x, y, z = q.T
        t = np.clip((top - z) / (top - low), 0, 1)
        k = np.sqrt(np.maximum(1 - (1 - np.clip(t / 0.42, 0, 1)) ** 2, 1e-4)) * (1 - 0.10 * smoothstep(0.75, 1.0, t))
        a = np.arctan2(y - y0, x)
        w = wave * np.sin(z * 2 * np.pi / 0.055 + 2 * np.sin(a * 2)) * smoothstep(0.3, 0.7, t)
        o = (np.hypot(x / (rx * k), (y - y0) / (ry * k)) - 1) * rx * k - w
        i = o + 0.017 + 0.006 * smoothstep(0.35, 0.0, t)
        s = np.maximum(np.maximum(o, -i), low + 0.010 * np.cos(a * 3) - z)
        s = np.maximum(s, z - top - 0.004)
        s = smax(s, y - y0 - face - 0.12 * np.maximum(z - m[2] - 0.115, 0), 0.010)
        d = smin(d, s, 0.012)
        if fringe:
            f = H.p("glabella")
            e = np.maximum(np.abs(H.dist(q, 3) - 0.008) - 0.0055, np.maximum(f[2] + 0.004 + 1.2 * (p[:, 0] - part) ** 2 - z, f[1] - 0.075 - y))
            d = smin(d, np.maximum(e, x - 0.074), 0.008)
        return d
    lo = (-0.17, c[1] - 0.19, low - 0.02)
    return cap(H, 0.013, down(H, part), tris, shape=curtain, ears=False, joints=joints, lo=lo, **{"clumps": 0.0022, "freq": 42.0, **opts})
