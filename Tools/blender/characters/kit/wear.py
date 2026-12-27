"""Clothes that follow the body: tops, coats, trousers, shoes, collars, straps, glasses. Blender axes, metres, figure faces +y, its right is +x.
A garment is a distance function of folded points (q[:, 0] >= 0: both sides at once). It becomes a dense mesh (folds, baked) and a light one (the game)."""
import numpy as np

from .geo import Geo, catmull, join, smoothstep, tube
from .sdf import V, billow, box, charts, cone, ell, folded, limb_folds, path, push, smax, smin, solid, tidy


# ---------------------------------------------------------------- building blocks

def poly(x, y, pts):
    """Signed distance to a polygon in a plane."""
    pts = np.asarray(pts, float)
    d, s = np.full(len(x), 1e9), np.ones(len(x))
    for i in range(len(pts)):
        a, b = pts[i], pts[i - 1]
        e, w = b - a, np.stack([x - a[0], y - a[1]], 1)
        q = w - e * np.clip(w @ e / (e @ e), 0, 1)[:, None]
        d = np.minimum(d, (q ** 2).sum(1))
        c = np.stack([y >= a[1], y < b[1], e[0] * w[:, 1] > e[1] * w[:, 0]])
        s[c.all(0) | (~c).all(0)] *= -1
    return (s * np.sqrt(d)).astype(np.float32)


def drape(q, table, flutes=(), y0=0.008):
    """Cloth hanging around the trunk. table: rows (z, half width, half depth) from the hem up. flutes: (count, depth, phase, twist), strongest at the hem."""
    t = np.asarray(table, float)
    z = q[:, 2]
    rx, ry = np.interp(z, t[:, 0], t[:, 1]), np.interp(z, t[:, 0], t[:, 2])
    a = np.arctan2(q[:, 1] - y0, q[:, 0])
    f = sum((d * np.cos(n * a + p + w * z) for n, d, p, w in flutes), 0.0 * a) * smoothstep(t[0, 0] + 0.75 * (t[-1, 0] - t[0, 0]), t[0, 0], z)
    return (np.hypot(q[:, 0] / rx, (q[:, 1] - y0) / ry) - 1) * np.minimum(rx, ry) - f


def torso(q, rows, square=2.5):
    """A tailored trunk. rows from the hem up: (z, half width, y in front, y behind), joined smoothly. square: 2 is an ellipse, more gives a flatter back."""
    t = np.asarray(rows, float)
    g, k = np.arange(t[0, 0] - 0.12, t[-1, 0] + 0.12, 0.004), np.hanning(27)
    w, a, b = (np.interp(q[:, 2], g, np.convolve(np.pad(np.interp(g, t[:, 0], t[:, c]), 13, mode="edge"), k / k.sum(), "valid")) for c in (1, 2, 3))
    y0, r = (a + b) / 2, (a - b) / 2
    return ((np.abs(q[:, 0] / w) ** square + np.abs((q[:, 1] - y0) / r) ** square) ** (1 / square) - 1) * np.minimum(w, r)


def flex(q, at, axis, inner, depth=0.004, spread=0.045, pitch=0.021):
    """Creases on the inside of a joint, a few arcs across the limb. For push()."""
    ax, side = np.asarray(axis, float) / np.linalg.norm(axis), np.asarray(inner, float) / np.linalg.norm(inner)
    d = q - np.asarray(at, float)
    s = d @ ax
    r = d - s[:, None] * ax
    f = r @ side / np.maximum(np.linalg.norm(r, axis=1), 1e-6)
    wild = billow(np.stack([f * 1.5, s * 9, q[:, 0] * 14], 1), 17) - 0.4
    u = (s + 0.020 * (1 - f) + 0.016 * wild) / pitch
    return depth * (np.abs(np.sin(np.pi * u)) - 0.62) * np.exp(-(s / spread) ** 2) * smoothstep(-0.15, 0.55, f) * np.clip(0.75 + 1.2 * wild, 0.15, 1.2)


def girth(H, z, room=0.0, y0=0.008):
    """Half width and half depth of trunk, seat and thighs at a height, with room added. Trousers count too."""
    v = H.limit[(np.abs(H.limit[:, 2] - z) < 0.02) & (np.abs(H.limit[:, 0]) < 0.27)]
    x, y = np.abs(v[:, 0]).max(), max(v[:, 1].max() - y0, y0 - v[:, 1].min())
    hip = H.j["thigh_r"]
    return max(x, hip[0] + 0.092 if z < hip[2] + 0.04 else 0) + room, y + room


def arm_end(H, q, t):
    """Metres beyond the place t on the arm (0 shoulder, 1 elbow, 2 wrist). Far below zero on the trunk."""
    a, b, c = (H.j[k] for k in ("upperarm_r", "forearm_r", "hand_r"))
    p, d = (a + (b - a) * t, b - a) if t < 1 else (b + (c - b) * (t - 1), c - b)
    d = (d / np.linalg.norm(d)).astype(np.float32)
    r = q - p.astype(np.float32)
    s = r @ d
    return s - 10 * np.maximum(a[0] + 0.045 - q[:, 0], 0) - 10 * np.maximum(np.linalg.norm(r - s[:, None] * d, axis=1) - 0.125, 0)    # nor on a wide skirt


def fall(y, slope):
    """How far an edge around the neck drops towards the front: slope * y, or (behind, front, y0) for collars that stay high at the sides and dip in front of y0."""
    if np.ndim(slope) == 0:
        return slope * y
    return slope[0] * np.minimum(y - slope[2], 0) + slope[1] * np.maximum(y - slope[2], 0)


def neck_ring(q, rx=0.074, ry=0.070, y0=0.004, base=1.44, slope=0.35, flare=0.9, lean=0.0):
    """The hole for the neck: a tube that widens above the plane z + slope * y = base. Negative inside. It ends 9 cm below, where a hollow back would reach into it.
    lean: metres forward per metre up, like the neck itself (0.3)."""
    y0 = y0 + lean * (q[:, 2] - base)
    up = q[:, 2] + slope * (q[:, 1] - y0) - base
    return np.maximum((np.hypot(q[:, 0] / rx, (q[:, 1] - y0) / ry) - 1) * min(rx, ry) - np.maximum(up, 0) * flare, -0.09 - up)


def shell(outer, lo, hi, step=0.0046, cuts=(), rounds=2, fold=True, margin=0.013):
    """The outer surface of a garment as one open sheet (the game draws both sides). cuts: functions whose negative side is cut off, with clean borders."""
    f_ = folded if fold else (lambda p: p)

    def f(p):
        q = f_(p)
        d = outer(q)
        for c in cuts:
            d = np.maximum(d, -c(q) - margin)
        return d
    g = solid(f, lo, hi, step, rounds)
    for c in cuts:
        g = g.clipped(c(f_(g.v)))
    return g


def crumple(g, H, body=0.006, arm=0.010, seed=3, low=0.0, high=9.0, wide=1.7, tall=2.6, rings=20):
    """Folds in the dense mesh: drapes and diagonal pulls on the trunk, rings around the elbow."""
    q = folded(g.v)
    x0 = H.j["upperarm_r"][0]
    on_arm = smoothstep(x0 + 0.02, x0 + 0.09, q[:, 0])
    h = np.zeros(len(q))
    if arm:
        t = H.arm(q)
        f, _ = limb_folds(q, H.j["upperarm_r"], H.j["hand_r"], (0, 0, 1), rings, 1.3, 0.5, seed)
        h += f * arm * on_arm * smoothstep(0.15, 0.40, t) * (0.40 + 0.60 * np.exp(-((t - 0.95) / 0.42) ** 2))
    if body:
        a, z = np.arctan2(g.v[:, 1], g.v[:, 0]), g.v[:, 2]
        f2 = billow(np.stack([np.cos(a) * wide, np.sin(a) * wide, z * tall + np.abs(np.sin(a))], 1), seed + 5)
        f3 = billow(np.stack([g.v[:, 0] * 9 + z * 7, g.v[:, 1] * 6, z * 13 - np.abs(g.v[:, 0]) * 9], 1), seed + 8)
        h += (f2 * 1.1 + f3 * 0.9) * body * (1 - on_arm) * smoothstep(low, low + 0.05, z) * smoothstep(high, high - 0.08, z)
    return push(g, h).smooth(1, 0.5)


def pattern(low, arm_x=0.275, least=0.006, split=False):
    """Charts of a top: front, back, sleeves front and back. split: the front is open, two halves."""
    c = low.centers()
    n = low.smooth(1, 0.5, values=low.normals())[np.where(low.f < 0, low.f[:, [2]], low.f)].mean(1)
    front = n[:, 1] > 0
    lab = np.where(np.abs(c[:, 0]) > arm_x, 2 + front + 2 * (c[:, 0] > 0), front.astype(int))
    if split:
        lab = np.where((lab == 1) & (c[:, 0] > 0), 6, lab)
    return tidy(low, lab, least)


def blend(g, joints, axis=2):
    """Weights that pass from joint to joint with the height. joints: (position, name) from low to high."""
    from rig import J
    p = g.v[:, axis]
    w = np.zeros((len(g.v), 44))
    z = [a for a, _ in joints]
    x = np.interp(p, z, np.arange(len(z)))
    i = np.clip(x.astype(int), 0, len(z) - 2) if len(z) > 1 else np.zeros(len(p), int)
    for k in range(len(p)):
        f = x[k] - i[k]
        w[k, J[joints[i[k]][1]]] += 1 - f
        if len(z) > 1:
            w[k, J[joints[i[k] + 1][1]]] += f
    g.at["W"] = w
    return g


def rigid(g, joint):
    from .human import one
    g.at["W"] = one(joint, len(g.v))
    return g


def onto(fn, x, z, front=True, lift=0.0):
    """The point of a garment at x, z, seen from the front or from behind."""
    ys = np.linspace(0.32, 0.0, 321) * (1 if front else -1)
    d = fn(folded(np.stack([np.full(321, x), ys, np.full(321, z)], 1)))
    i = int(np.argmax(d < 0))
    if d[i] >= 0:
        raise ValueError(f"no surface at {x}, {z}")
    y = ys[i] if i == 0 else ys[i - 1] + (ys[i] - ys[i - 1]) * d[i - 1] / (d[i - 1] - d[i])
    return np.array([x, y + lift * (1 if front else -1), z])


# ---------------------------------------------------------------- tops: shirts, hoodies, coats, vests

def top(H, name="top", ease=0.014, table=((0.88, 0.186, 0.150), (1.02, 0.182, 0.146), (1.24, 0.186, 0.142)), flutes=((7, 0.004, 0.7, 4), (4, 0.004, 0.0, -5)), hem=0.90, arm=1.93, r=(0.066, 0.060, 0.045),
        neck=dict(), opening=None, hole=None, shape=None, pads=0.0, folds=(0.006, 0.010), smooth=14, tris=2400, step=0.0046, density=1.0, front=0.014, back=0.016, seed=3, rings=20, weigh=(12, 3), fit=True, slits=(), bend=0.0, **opts):
    """Any garment for the trunk, with or without sleeves. Returns (Part, outer); outer(q) is the finished surface, for things that lie on it.
    fit: widens the table where body or trousers need it. ease: room around the body. table, flutes: how the lower part hangs (see drape), None: close to the body all the way. hem: height, or function of q.
    arm: where the sleeve ends (1.93 wrist, 0.45 short), None: sleeveless, then hole(q) is negative beyond the armhole. r: radii at shoulder, elbow, wrist.
    neck: options of neck_ring. opening: half width of the front opening as a function of q[:, 2], None: closed. shape(q, d): changes the outer surface.
    pads: height of shoulder pads. folds: depth on trunk and sleeves. slits: vents behind, (x, upper end, half width at the hem). bend: depth of the creases in the crook of the arm.
    Extra options go to the painter."""
    from . import ops
    from .part import Part
    j = H.j
    sh = j["upperarm_r"]
    hz = hem if callable(hem) else (lambda q: hem)
    if table and fit:                                                        # never narrower than body and trousers
        table = [(z, max(a, girth(H, z, ease * 0.5 + 0.017)[0]) if z < 1.12 else a, max(b, girth(H, z, ease * 0.5 + 0.013)[1])) for z, a, b in table]
    z1 = table[-1][0] + 0.02 if table else 0
    nk = dict(neck)

    def outer(q):
        d = H.dist(q, smooth) - ease
        if arm is not None:
            d = smin(d, path(q, [sh + V(0.004, 0, -0.008), j["forearm_r"], j["hand_r"]], r, 0.03), 0.03)
        if pads:
            d = smin(d, ell(q, (sh[0] - 0.034, sh[1], sh[2] + 0.012 + pads), (0.080, 0.058, 0.034)), 0.03)
        if table:
            d = smin(d, np.maximum(drape(q, table, flutes), q[:, 2] - z1), 0.04)
        return shape(q, d) if shape else d

    cuts = [lambda q: q[:, 2] - hz(q), lambda q: neck_ring(q, **nk)]
    if arm is not None:
        cuts.append(lambda q: -arm_end(H, q, arm))
    if hole is not None:
        cuts.append(hole)
    if opening is not None:
        cuts.append(lambda q: np.maximum(q[:, 0] - opening(q[:, 2]), -q[:, 1]))
    for x, up, half in slits:
        cuts.append(lambda q, x=x, up=up, half=half: np.maximum(np.maximum(np.abs(q[:, 0] - x) - half * np.clip((up - q[:, 2]) / (up - hz(q)), 0, 1) ** 0.7, q[:, 2] - up), q[:, 1]))
    x1 = 0.36 if arm is None else sh[0] + (j["forearm_r"][0] - sh[0]) * min(arm, 1) + max(arm - 1, 0) * (j["hand_r"][0] - j["forearm_r"][0]) + 0.10
    zl = float(np.min(hz(np.array([[0, 0.12, 1.0], [0, -0.12, 1.0], [0.18, 0, 1.0]])))) - 0.03
    y1 = 0.30 if not table else max(0.27, max(t[2] for t in table) + 0.06)
    g = shell(outer, (-x1, -y1, zl), (x1, y1, sh[2] + 0.20), step, cuts)
    crumple(g, H, folds[0], folds[1] if arm is not None else 0, seed, zl + 0.03, 1.47, rings=rings)
    if bend:
        push(g, flex(folded(g.v), j["forearm_r"], j["hand_r"] - j["forearm_r"], (0, 1, 0.35), bend)).smooth(1, 0.4)
    q = folded(g.v)
    edge = np.min([np.abs(k(q)) for k in cuts], 0)                          # rims keep more triangles than the surface
    low = ops.decimate(g, tris, np.maximum(np.where(q[:, 0] > sh[0] + 0.06, 0.5, 0.4), 0.95 * smoothstep(0.022, 0.006, edge)), factor=0.3)
    pattern(low, sh[0] + 0.085, split=opening is not None)
    H.weigh(low, *weigh)
    return Part(name, low, g, front=front, back=back, density=density, **{"paint": "top", "cut": dict(hem=None if callable(hem) else hem, arm=arm, neck=nk), **opts}), outer


def suit(H, rows, hem, gap, name="jacket", ease=0.014, arm=1.86, r=(0.063, 0.056, 0.046), wide=0.228, thigh=0.082, knee=0.072, vents=(0.112, 0.20), stand=1.470, slope=0.30, neck=None, tris=2900, folds=(0.0014, 0.0060), **opts):
    """Tailored jacket: square shoulders, a waist, a straight skirt with two vents behind and a low stand that leaves the shirt collar free. rows: see torso.
    gap: half width of the front opening at a height. wide: half width over the shoulders. thigh, knee: radii of the trousers below. vents: (x, length) or None.
    stand, slope: upper edge of the neck, see fall. Returns (Part, outer)."""
    from rig import J
    sh, hip, kn = (H.j[k] for k in ("upperarm_r", "thigh_r", "shin_r"))
    ring = {**dict(rx=0.078, ry=0.077, y0=0.002, base=1.45, slope=0.30, flare=0.0, lean=0.30), **(neck or {})}
    room, t = [], np.asarray(rows, float)
    for z in np.arange(t[0, 0], t[-1, 0] + 0.01, 0.02):                      # never into the body or the trousers
        w, a, b = (np.interp(z, t[:, 0], t[:, c]) for c in (1, 2, 3))
        v, u = H.limit[(np.abs(H.limit[:, 2] - z) < 0.02) & (np.abs(H.limit[:, 0]) < 0.19)], np.clip((hip[2] - z) / (hip[2] - kn[2]), 0, 1)
        leg = hip[0] + 0.010 + (kn[0] - 0.004 - hip[0]) * u + thigh + (knee - thigh) * u + 0.008 if z < hip[2] + 0.02 else 0
        e = 0.022 if z < 1.05 else ease * 0.6
        room.append((z, max(w, leg, np.abs(v[:, 0]).max() + e if z > hip[2] - 0.06 else 0), max(a, v[:, 1].max() + e), min(b, v[:, 1].min() - e)))

    def shape(q, d):
        d = smin(d, smax(torso(q, room), q[:, 2] - sh[2] + 0.015, 0.05), 0.022)
        p = q * V(1, 0.5, 1) + V(0, 0.5 * sh[1], 0)
        d = smin(d, cone(p, (0.085, sh[1], sh[2] + 0.028), (wide - 0.030, sh[1], sh[2] + 0.013), 0.033, 0.030), 0.018)
        d = smin(d, np.maximum(neck_ring(q, **ring) - 0.011, sh[2] - 0.02 - q[:, 2]), 0.022)
        return smax(d, q[:, 2] + fall(q[:, 1], slope) - stand, 0.003)
    cut = [(vents[0], hem + vents[1], 0.0085)] if vents else []
    part, outer = top(H, name, ease, None, (), hem, arm, r, ring, gap, shape=shape, folds=folds, tris=tris, slits=cut, bend=0.0040, **{"paint": "suit", "vents": vents, **opts})
    q, w = folded(part.low.v), part.low.at["W"]                              # the pads stay on the shoulders when the arms hang down
    k = 0.5 * smoothstep(sh[2] - 0.005, sh[2] + 0.035, q[:, 2]) * smoothstep(wide + 0.030, wide - 0.010, q[:, 0])
    for s in "rl":
        m = w[:, J["upperarm_" + s]] * k
        w[:, J["clavicle_" + s]] += m
        w[:, J["upperarm_" + s]] -= m
    return part, outer


def plate(outer, region, lo, hi, name="plate", tris=300, height=0.0048, step=0.0026, rounds=2, fold=True, edge=0.0045, H=None, joint=None, smooth=12, density=1.0, **opts):
    """A layer lying on a garment: lapels, collars, pockets, flaps, straps, patches. region: function of points, negative inside (say there which side of the body is meant).
    height: how far it stands off the cloth, with rounded edges. joint: hangs on one joint, otherwise it follows the body like the cloth below."""
    from . import ops
    from .part import Part
    f_ = folded if fold else (lambda p: p)
    rise = lambda r: 0.0010 + (height - 0.0010) * np.sqrt(np.clip(-r / edge, 0, 1))

    def f(p):
        q = f_(p)
        r = region(q)
        return np.maximum(outer(q) - rise(r), r - 0.007)
    g = solid(f, lo, hi, step, rounds)
    lo, hi, c = np.asarray(lo, float), np.asarray(hi, float), g.centers()                               # where the box ends inside the body, solid() has closed it with a wall
    g = g.take(((c - lo > 1.7 * step) & (lo + np.ceil((hi - lo) / step / 4) * 4 * step - step - c > 1.7 * step)).all(1))
    g = g.clipped(-region(f_(g.v)))
    low = ops.decimate(g, tris, np.maximum(0.4, 0.9 * smoothstep(-0.008, -0.002, region(f_(g.v)))), factor=0.3)
    c, n = low.centers(), low.normals()[np.where(low.f < 0, low.f[:, [2]], low.f)].mean(1)
    tidy(low, (n[:, 1] > 0) + 2 * (c[:, 0] > 0) if fold else (n[:, 1] > 0).astype(int), 0.03)
    rigid(low, joint) if joint else H.weigh(low, smooth, 2)
    return Part(name, low, g, front=height + 0.006, back=0.006, density=density, **opts)                  # the painting rays start above the layer, not inside it


def ride(part, *on, free=None):
    """A layer moves exactly like the garments it lies on (or under), so neither comes through the other when the arms swing.
    free: (near, far) distances between which it goes over to its own weights, for shirts that also belong to the neck."""
    from . import ops
    src = join([Geo(p.low.v, p.low.f, None, {"W": p.low.at["W"]}) for p in on])
    near = ops.Near(src)
    _, _, tri, b, d = near.find(part.low.v)
    w = near.attribute(src.at["W"], tri, b)
    if free:
        k = smoothstep(free[1], free[0], d)[:, None]
        w = w * k + part.low.at["W"] * (1 - k)
    part.low.at["W"] = w / w.sum(1, keepdims=True)
    return part


def trunk(part, H, rounds=12, blur=4):
    """For garments without sleeves: weights of the nearest point of the trunk only. With those of the whole body the sides belong to the upper arms,
    which hang right beside them, and fly up like wings when both arms go over the head (glide, victory)."""
    from rig import J, JOINTS
    from .native import BVH
    _, v, _, w = H.soft(rounds)
    arm = {s: [i for i, n in enumerate(JOINTS) if n.endswith("_" + s) and not n.startswith(("clavicle", "ear", "thigh", "shin", "foot", "toes"))] for s in "lr"}
    near = w[:, :, arm["l"] + arm["r"]].sum(2).max(1) < 0.5
    _, tri, b = BVH(v[near].reshape(-1, 3), np.arange(3 * near.sum()).reshape(-1, 3)).nearest(part.low.v)
    W = np.einsum("ijk,ij->ik", w[near][tri], b)
    top = smoothstep(H.j["upperarm_r"][2] - 0.10, H.j["upperarm_r"][2], part.low.v[:, 2])
    for s in "lr":                                                           # what is left of the arms goes to the shoulder above and to the chest below
        m = W[:, arm[s]].sum(1)
        W[:, arm[s]] = 0
        W[:, J["clavicle_" + s]] += m * top
        W[:, J["chest"]] += m * (1 - top)
    W = part.low.smooth(blur, 0.5, values=W)
    part.low.at["W"] = W / W.sum(1, keepdims=True)
    return part


def hollow(part, *covers, reach=0.014, margin=0.007, only=None):
    """Takes away the faces that lie completely under a layer. Nobody sees them, but they would come through when the figure bends.
    only: function of points, positive where faces may go. A long reach needs it: sleeves hang close to the sides of a vest without being under it."""
    from . import ops
    g = part.low
    near = ops.Near(join([Geo(c.low.v, c.low.f) for c in covers]))
    n, _ = g.face_normals()
    c = g.centers()
    a = g.v[np.where(g.f < 0, g.f[:, [2]], g.f)] - c[:, None]
    out = np.concatenate([a, (a + np.roll(a, 1, 1)) / 2], 1)                 # corners and middles of the edges
    far = 1 + margin / np.maximum(np.linalg.norm(out, axis=2, keepdims=True), 1e-6)
    hidden = np.ones(len(c), bool)
    for q in (c, *(c[:, None] + out * far).transpose(1, 0, 2), *(c[:, None] + out * 0.7).transpose(1, 0, 2), *(c[:, None] + out * 0.35).transpose(1, 0, 2)):
        hidden &= np.asarray(near.ray(q - n * 0.002, n, reach)[0], bool)
    if only is not None:
        hidden &= only(c) > 0
    part.low = g.take(~hidden)
    return part


def strap(outer, H, a, normal, width=0.040, lo=(-0.32, -0.25, 0.85), hi=(0.32, 0.27, 1.60), limit=None, **opts):
    """A band around the trunk where the plane through a with this normal cuts it: bag straps, sashes, belts. limit: further region function."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    a = np.asarray(a, np.float32)
    r = lambda p: np.maximum(np.abs((p - a) @ n.astype(np.float32)) - width / 2, limit(p) if limit else -1.0)
    return plate(outer, r, lo, hi, H=H, fold=False, **{"name": "strap", "tris": 420, "height": 0.005, "step": 0.0032, **opts})


# ---------------------------------------------------------------- collars and formal wear

def shirt_front(H, ease=0.006, half=0.098, low=1.02, high=1.482, slope=0.30, tris=420, lean=(-0.004, 0.012), band=(0.066, 0.061), **opts):
    """Shirt under a jacket: only the front, and the band around the neck. lean, band: how far in front of the neck joint the band stands, and its radius, 5 cm below and above the joint.
    Returns (Part, outer)."""
    from . import ops
    from .part import Part
    nk = H.j["neck"]
    outer = lambda q: smin(H.dist(q, 10) - ease, cone(q, nk + V(0, lean[0], -0.05), nk + V(0, lean[1], 0.05), *band), 0.02)
    top_ = lambda q: q[:, 2] + fall(q[:, 1], slope) - high
    region = lambda q: np.maximum(np.minimum(np.maximum(q[:, 0] - half, 0.03 - q[:, 1]), np.hypot(q[:, 0], q[:, 1] - 0.005) - 0.085), low - q[:, 2])
    g = solid(lambda p: smax(np.maximum(outer(folded(p)), region(folded(p))), top_(folded(p)), 0.003), (-half - 0.02, -0.13, low - 0.02), (half + 0.02, 0.24, 1.58), 0.0036, 2)
    g = g.take((outer(folded(g.centers())) > -0.0035) | (np.abs(top_(folded(g.centers()))) < 0.003))
    f = billow(np.stack([g.v[:, 0] * 14 + g.v[:, 2] * 8, g.v[:, 1] * 6, g.v[:, 2] * 16 - np.abs(g.v[:, 0]) * 12], 1), 6)
    push(g, f * 0.0035 * smoothstep(1.42, 1.36, g.v[:, 2])).smooth(1, 0.5)
    light = ops.decimate(g, tris)
    tidy(light, (light.normals()[np.where(light.f < 0, light.f[:, [2]], light.f)].mean(1)[:, 1] > 0).astype(int), 0.03)
    return Part("shirt", H.weigh(light, 10, 2), g, front=0.008, back=0.010, density=0.9, **{"paint": "top", **opts}), outer


def collar(H, outer, high=1.482, slope=0.30, depth=0.036, point=0.060, gap=0.010, spread=0.55, tris=360, height=0.0066, **opts):
    """Folded shirt collar with two points. gap: half the space for the tie knot, spread: how fast the points part."""
    def region(q):
        d = high - (q[:, 2] + fall(q[:, 1], slope))                          # metres below the upper edge
        front = smoothstep(0.035, 0.075, q[:, 1])
        return np.maximum(np.maximum(d - depth - (point - depth) * front * smoothstep(0.075, 0.045, q[:, 0]), -d - 0.0015), np.where(q[:, 1] > 0.03, gap + spread * np.maximum(d, 0) - q[:, 0], -1))
    return plate(outer, region, (-0.12, -0.13, high - 0.14), (0.12, 0.17, high + 0.10), height=height, H=H, tris=tris, **{"name": "collar", "paint": "plain", "color": "#F2F3F5", "rough": 0.7, "smooth": 8, **opts})


def tie(H, outer, low=1.06, high=1.455, wide=0.037, tris=240, **opts):
    """Blade and knot, down to the height low."""
    from . import ops
    from .part import Part
    y = onto(outer, 0.0, high)[1]
    w = lambda z: np.interp(z, [low - 0.05, low, high - 0.10, high - 0.012], [wide, wide, wide * 0.62, 0.0135])
    blade = lambda q: smax(np.abs(outer(q) - 0.0042) - 0.0030, np.maximum(q[:, 0] - w(q[:, 2]), np.maximum(low - q[:, 2], q[:, 2] - high)), 0.0015)

    def f(p):
        q = folded(p)
        d = np.maximum(blade(q), -q[:, 1])
        k = box(q, (0, y + 0.0045, high + 0.003), (np.float32(0.0165), 0.0105, 0.0165), 0.006)
        k = np.maximum(k, q[:, 0] - 0.0105 - 0.30 * (q[:, 2] - high + 0.013))
        return smin(d, k, 0.0015)
    g = solid(f, (-0.055, y - 0.08, low - 0.01), (0.055, 0.24, high + 0.04), 0.0024, 1)
    g = g.take(outer(folded(g.centers())) > 0.0018)
    light = ops.decimate(g, tris)
    tidy(light, (np.abs(light.normals()[np.where(light.f < 0, light.f[:, [2]], light.f)].mean(1)[:, 0]) > 0.85).astype(int), 0.04)
    return Part("tie", H.weigh(light, 10, 3), g, front=0.005, back=0.005, density=1.4, **{"paint": "tie", **opts})


def lapels(H, outer, button=1.12, notch=1.392, wide=0.125, neck=0.076, high=1.462, tris=560, back=0.040, hole=None, peak=0.0, height=0.0064, edge=None, **opts):
    """Notched lapels and the collar that runs around the neck, for blazers and coats. button: where the front closes, wide: x of the tip. peak: metres by which the
    tips point up, for double-breasted jackets (0.035). edge: (height, slope) of the jacket's stand; the collar then is a band of the width back below it."""
    s = high - notch
    lap = [(neck, high - 0.004), (neck * 0.50, notch - 0.100), (0.004, button), (0.030, button + 0.045), (wide * 0.72, notch - 0.095), (wide, notch - 0.010 + peak), (wide * 0.76, notch + 0.004)]
    col = [(neck, high - 0.004), (wide * 0.76, notch + 0.006), (wide * (0.90 if peak == 0 else 0.86), notch + 0.030), (wide * 0.86, high - 0.006), (wide * 0.80, high + 0.022), (neck, high + 0.030)]
    ring = hole or (lambda q: neck_ring(q))

    def region(q):
        a = np.minimum(poly(q[:, 0], q[:, 2], lap), poly(q[:, 0], q[:, 2], col))
        if edge:
            b = np.maximum(np.hypot(np.maximum(ring(q), 0), np.maximum(edge[0] - fall(q[:, 1], edge[1]) - q[:, 2], 0)) - back, -ring(q) - 0.002)
        else:
            b = np.maximum(smax(ring(q) - back, high - 0.075 - q[:, 2], 0.03), -ring(q) - 0.002)
        return np.where(q[:, 1] > 0.035, a, b)
    p = plate(outer, region, (-wide - 0.03, -0.16, button - 0.02), (wide + 0.03, 0.26, 1.56), height=height, H=H, tris=tris, **{"name": "lapels", "paint": "top", **opts})
    return p


def cuffs(H, t0=1.80, t1=1.965, r=0.040, **opts):
    """Edge of a shirt sleeve that shows below a jacket."""
    from .part import Part
    a, b = H.j["forearm_r"], H.j["hand_r"]
    p = [a + (b - a) * (t - 1) for t in (t0, (t0 + t1) / 2, t1, t1 - 0.004)]
    g = tube(p, [r * 1.04, r * 1.02, r, r * 0.86], 12, up=(0, 0, 1), caps=False)
    g.fa["panel"] = np.zeros(len(g.f), int)
    return Part("cuffs", H.weigh(g, 6, 0), None, mirror=True, density=0.7, **{"paint": "plain", "color": "#F2F3F5", "rough": 0.75, **opts})


def hood(H, outer, size=1.0, tris=900, **opts):
    """A hood lying on the back, open at the top, with its two ends at the throat."""
    from . import ops
    from .part import Part
    z = H.j["neck"][2]
    ring = [np.array([np.cos(a) * 0.098 * size, 0.004 + np.sin(a) * (0.088 if np.sin(a) > 0 else 0.106) * size, z - 0.012 - (0.050 if np.sin(a) > 0 else 0.048) * np.sin(a)]) for a in np.linspace(0, 2 * np.pi, 25)]
    rad = [0.020 + 0.014 * max(-np.sin(a), 0) - 0.009 * max(np.sin(a), 0) for a in np.linspace(0, 2 * np.pi, 25)]

    def f(p):
        q = folded(p)
        d = path(p, ring, rad, 0.006)
        bag = ell(q, (0, -0.108, z - 0.052), (0.112 * size, 0.054, 0.098 * size))
        d = smin(d, bag, 0.03)
        d = smax(d, -ell(q, (0, -0.100, z + 0.028), (0.074 * size, 0.036, 0.062)), 0.012)
        d = smax(d, -neck_ring(q, 0.074, 0.070, base=z - 0.01), 0.010)
        d = smax(d, 0.010 * (q[:, 1] > 0.05) - q[:, 0], 0.006)
        return smax(d, -(outer(q) + 0.004), 0.006)
    g = solid(f, (-0.17, -0.20, z - 0.19), (0.17, 0.15, z + 0.08), 0.0040, 2)
    fo = billow(np.stack([g.v[:, 0] * 16, g.v[:, 1] * 12, g.v[:, 2] * 18 + 1.5 * np.cos(g.v[:, 0] * 30)], 1), 9)
    push(g, fo * 0.006).smooth(1, 0.5)
    g = g.take(outer(folded(g.centers())) > -0.001)
    low = ops.decimate(g, tris)
    n = low.normals()[np.where(low.f < 0, low.f[:, [2]], low.f)].mean(1)
    tidy(low, np.where(n[:, 2] > 0.55, 2, (n[:, 1] > 0).astype(int)), 0.04)
    return Part("hood", H.weigh(low, 14, 3), g, front=0.012, back=0.012, density=0.85, **{"paint": "top", **opts})


def cords(H, outer, x=0.020, z=(1.425, 1.30), radius=0.0024, tip="#C8CCD4", **opts):
    """Two drawstrings that hang from the front of a hood."""
    from .part import Part
    p = [onto(outer, x + 0.004 * np.sin(k * 2.1), a, lift=0.004) for k, a in enumerate(np.linspace(z[0], z[1], 6))]
    g = tube(p, radius, 5, up=(0, 1, 0))
    e = tube([p[-1], p[-1] - V(0, 0, 0.018)], radius * 1.35, 5, up=(0, 1, 0))
    for a in (g, e):
        a.fa["panel"] = np.zeros(len(a.f), int)
    k = dict(mirror=True, density=0.7, drop=1)
    return [Part("cords", H.weigh(g, 10, 0), None, **k, **{"paint": "cloth", "color": "#E8E8E4", "rough": 0.85, "weave": None, **opts}), Part("tips", H.weigh(e, 10, 0), None, group="hard", paint="plain", color=tip, rough=0.35, **k)]


# ---------------------------------------------------------------- trousers

def trousers(H, ease=0.013, thigh=0.092, knee=0.076, hem=0.070, floor=0.034, top=1.02, tris=1500, folds=1.0, crease=0.0, stack=1.0, forward=0.006, brk=0.42, name="trousers", density=0.8, seed=4, crotch=None, bend=0.0, **opts):
    """Seat and both legs. thigh, knee, hem: radii (slim hem .058, straight .070, wide .10). floor: height of the hem. top: the waist, hidden below a top.
    brk: how much the hem rises towards the instep, 0 for bare ankles. stack: folds above the shoe. crease: pressed edge in front and behind (0.004 for a suit). bend: depth of the creases behind the knees."""
    from rig import J
    from . import ops
    from .part import Part
    hip, kn, an = (H.j[k] for k in ("thigh_r", "shin_r", "foot_r"))
    zc = hip[2] - 0.088 if crotch is None else crotch
    foot = np.array([an[0] + 0.004, an[1] + 0.012 + forward, min(floor, an[2]) - 0.02])
    line = [hip + V(0.010, 0.002, 0), kn + V(0.006, 0.006, 0), an + V(0.002, 0.004 + forward * 0.6, 0.02), foot]
    radii = [thigh, knee, hem, hem * 1.02]
    ax = lambda z: np.stack([np.interp(z, [a[2] for a in line[::-1]], [a[k] for a in line[::-1]]) for k in (0, 1)], 1)
    lower = lambda q: floor + (brk * np.clip(q[:, 1] - an[1] + hem * 0.55, 0, 0.13) if floor < 0.12 else 0)

    def outer(q):
        d = smin(H.dist(q, 10) - ease, path(q, line, radii, 0.03), 0.03)
        if crease:
            a = q[:, :2] - ax(q[:, 2])
            th = np.arctan2(a[:, 0], np.abs(a[:, 1]))
            d = d - crease * np.exp(-(th / 0.13) ** 2) * smoothstep(zc + 0.10, zc - 0.10, q[:, 2])
        return smax(d, np.where(q[:, 2] < zc, 0.004 - q[:, 0], -1.0), 0.014)

    def f(p):
        q = folded(p)
        return np.maximum(np.maximum(outer(q), lower(q) - 0.013 - q[:, 2]), q[:, 2] - top - 0.013)
    g = solid(f, (-0.34, -0.24, floor - 0.03), (0.34, 0.24, top + 0.02), 0.0045, 2)
    g = g.clipped(folded(g.v)[:, 2] - lower(folded(g.v)))
    g = g.clipped(top - g.v[:, 2])
    q = folded(g.v)
    z = q[:, 2]
    f1, _ = limb_folds(q, line[0], line[1], (0, 1, 0), 11, 1.0, 1.2, seed)
    f2, _ = limb_folds(q, line[1], line[2], (0, -1, 0), 21, 1.0, 0.9, seed + 1)
    a = np.arctan2(q[:, 1], q[:, 0] - 0.03)
    f3 = billow(np.stack([np.cos(a) * 2.6, np.sin(a) * 2.6, z * 5 - q[:, 0] * 16], 1), seed + 2)          # pulls from the crotch
    h = f1 * 0.0045 * smoothstep(kn[2] - 0.12, kn[2] + 0.02, z) * smoothstep(zc + 0.02, zc - 0.10, z)
    h += f2 * smoothstep(kn[2] + 0.05, kn[2] - 0.08, z) * (0.0035 + stack * 0.0050 * smoothstep(an[2] + 0.20, an[2] + 0.02, z))
    h += f3 * 0.0055 * smoothstep(zc - 0.12, zc - 0.02, z) * smoothstep(top, top - 0.06, z)
    h += flex(q, kn, an - hip, (0, -1, 0), bend, 0.055, 0.024)
    push(g, h * folds * smoothstep(0.002, 0.02, z - lower(q))).smooth(1, 0.5)
    low = ops.decimate(g, tris)
    c, n = low.centers(), low.face_normals()[0]
    tidy(low, (n[:, 1] > 0) + 2 * (c[:, 0] > 0), 0.01)
    H.weigh(low, 10, 3)
    w = low.at["W"]
    for s in "rl":                                                           # below the ankle the cloth follows the shin
        w[:, J["shin_" + s]] += w[:, J["foot_" + s]] * 0.8 + w[:, J["toes_" + s]]
        w[:, J["foot_" + s]] *= 0.2
        w[:, J["toes_" + s]] = 0
    return Part(name, low, g, front=0.014, back=0.014, density=density, **{"paint": "trousers", "floor": floor, "brk": brk if floor < 0.12 else 0.0, "hem": hem, "top": top, "line": [a.tolist() for a in line], **opts})


# ---------------------------------------------------------------- shoes

def feet(H):
    """The bare foot in its own frame: places forward, inner and outer edge, height there."""
    o, A = H.foot_frame()
    v = (H.limit[H.limit[:, 0] > 0.02] - o) @ A.T
    v = v[v[:, 2] < 0.13]
    x, r = np.linspace(v[:, 1].min(), v[:, 1].max(), 15), []
    for k in x:
        m = np.abs(v[:, 1] - k) < 0.013
        l = m & (v[:, 2] < 0.060 + v[:, 2].min())
        r.append((v[l, 0].min(), v[l, 0].max(), v[m, 2].max() if k > 0.03 else 0.12))
    return x, np.array(r)


def shoes(H, kind="sneaker", tris=560, density=1.0, name="shoes", shape=None, **opts):
    """Both shoes. kind: sneaker, high (basketball height), runner (thick sole), dress, loafer, boot (ankle), tall (below the calf), clog. The body needs lift=0.016 or
    more (roster.py) for the sole. Options: thick (sole), heel, wide, toe, high, lip, wall, shaft (see KINDS) and those of the painter shoe. shape(d, q): changes in the foot frame."""
    from . import ops
    from .part import Part
    from rig import J
    k = dict(thick=0.014, heel=0.0, wide=0.007, toe=0.013, high=0.018, lip=0.0035, wall=0.013, shaft=0.0)
    k.update(KINDS[kind])
    k.update({a: opts.pop(a) for a in list(opts) if a in k})
    sole, heel, wide, toe, high, lip, wall, shaft = (k[a] for a in ("thick", "heel", "wide", "toe", "high", "lip", "wall", "shaft"))
    o, A = H.foot_frame()
    x, r = feet(H)
    x0, x1 = float(x[0] - wide), float(x[-1] + toe)
    s = np.concatenate([[x0], x[1:-1], [x1 - 0.022, x1]])
    e = np.concatenate([r[1:2], r[1:-1], r[-2:-1] * [0.80, 0.80, 0.90], r[-2:-1] * [0.55, 0.55, 0.75]])
    tops = np.minimum(e[:, 2] + 0.008, 0.125)
    az = float(H.j["foot_r"][2])
    ledge, shaft = sole + wall, shaft or 0.044 + wide * 0.5

    def last(q, extra=0.0):
        a, f, u = q.T
        l, w = np.interp(f, s, e[:, 0]) - wide - extra, np.interp(f, s, e[:, 1]) + wide + extra
        end = np.clip(np.minimum((f - x0 + extra) / 0.040, (x1 + extra - f) / 0.052), 0, 1)
        half = (w - l) / 2 * np.sqrt(np.maximum(1 - (1 - end) ** 2, 1e-3))
        t = 0.02 + (np.interp(f, s, tops) - 0.02) * np.maximum(1 - (1 - np.clip((x1 + extra - f) / 0.040, 0, 1)) ** 2.4, 0.04) ** 0.6
        n = (np.abs((a - (l + w) / 2) / half) ** 2.6 + (np.maximum(u - 0.02, 0) / np.maximum(t - 0.02, 0.008)) ** 2.4) ** (1 / 2.5)
        return np.maximum((n - 1) * np.minimum(half, t), np.maximum(x0 - extra - f, f - x1 - extra)).astype(np.float32)

    def body(q):
        a, f, u = q.T
        rim = az + high + 0.18 * np.maximum(f - 0.02, 0) * (high < 0.06)
        up = V(0, -0.006, az + high + 0.05)
        d = smin(last(q), cone(q, V(0, -0.002, 0.05), up, 0.044 + wide * 0.5, shaft), 0.022)
        if shape is not None:
            d = shape(d, q)
        d = smax(d, u - rim, 0.006)
        d = smax(d, -np.maximum(cone(q, V(0, -0.004, 0.06), up + V(0, 0, 0.02), 0.037 + wide * 0.3, shaft - 0.0065), rim - 0.024 - u), 0.003)
        d = np.minimum(smax(d, ledge - 0.001 - u, 0.001), np.maximum(last(q, lip), u - ledge - heel * smoothstep(0.05, 0.0, f)))
        d = smax(d, 0.0012 + 5.0 * np.maximum(f - x1 + 0.045, 0) ** 2 - u, 0.003)                       # the toe rises
        if heel:
            d = np.maximum(d, -np.maximum(u - heel, np.maximum(0.016 - f, f - 0.060)))                  # gap in front of the heel
        return d
    g = solid(body, (-0.085, x0 - 0.02, -0.01), (0.085, x1 + 0.02, az + high + 0.05), 0.0030, 2)
    low = ops.decimate(g, tris)
    charts(low, 6, least=0.03)
    for m in (g, low):
        m.v = m.v @ A + o
    f = (low.v - o) @ A.T
    bend = float((H.j["toes_r"] - o) @ A[1])
    t = smoothstep(bend - 0.012, bend + 0.022, f[:, 1])
    leg = smoothstep(az - 0.01, az + 0.07, f[:, 2]) * (0.55 if high < 0.05 else 1.0)
    w = np.zeros((len(f), 44))
    w[:, J["toes_r"]], w[:, J["foot_r"]], w[:, J["shin_r"]] = t * (1 - leg), (1 - t) * (1 - leg), leg
    low.at["W"] = w
    return Part(name, low, g, front=0.006, back=0.008, mirror=True, density=density, **{"paint": "shoe", "kind": kind, "form": dict(ledge=ledge, x0=x0, x1=x1, rim=az + high, bend=bend, heel=heel), **opts})


KINDS = {
    "sneaker": dict(), "high": dict(high=0.060), "runner": dict(thick=0.024, wall=0.014, lip=0.006, wide=0.008), "dress": dict(thick=0.007, heel=0.012, wall=0.005, lip=0.002, toe=0.020, wide=0.005, high=0.012),
    "loafer": dict(thick=0.007, heel=0.010, wall=0.005, lip=0.002, toe=0.016, wide=0.005, high=0.002), "boot": dict(thick=0.018, heel=0.010, wall=0.007, lip=0.004, wide=0.009, high=0.085, shaft=0.056),
    "tall": dict(thick=0.018, heel=0.010, wall=0.007, lip=0.004, wide=0.009, high=0.200, shaft=0.066), "clog": dict(thick=0.026, wall=0.010, lip=0.004, wide=0.009, high=0.0),
}


# ---------------------------------------------------------------- small things

def disc(center, normal, radius, thick=0.003, sides=8):
    """A button. Returns a Geo without weights."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    a = np.cross(n, [0, 0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0, 0])
    a /= np.linalg.norm(a)
    b, t = np.cross(n, a), np.linspace(0, 2 * np.pi, sides, endpoint=False)
    c = np.asarray(center, float)
    flat = np.stack([np.cos(t), np.sin(t)], 1)
    ring = lambda r, h: c + n * h + flat @ np.stack([a, b]) * r
    v = np.concatenate([ring(radius, -0.001), ring(radius * 0.92, thick), [c + n * thick * 0.8]])
    k = np.arange(sides)
    f = np.concatenate([np.stack([k, (k + 1) % sides, sides + (k + 1) % sides, sides + k], 1), np.stack([sides + k, sides + (k + 1) % sides, np.full(sides, 2 * sides), np.full(sides, -1)], 1)])
    uv = np.concatenate([flat * radius * 1.25, flat * radius, [[0, 0]]])
    g = Geo(v, f, uv[np.where(f < 0, 0, f)])
    if (g.face_normals()[0][sides:] @ n).sum() < 0:
        g = g.flipped()
    g.fa["panel"] = np.zeros(len(g.f), int)
    return g


def buttons(outer, H, places, radius=0.0075, lift=0.002, thick=0.0028, **opts):
    """Buttons on the front of a garment. places: list of (x, z)."""
    from .part import Part
    gs = []
    for x, z in places:
        p = onto(outer, x, z, lift=lift)
        n = np.array([onto(outer, x - 0.01, z)[1] - onto(outer, x + 0.01, z)[1], 0.02, onto(outer, x, z - 0.01)[1] - onto(outer, x, z + 0.01)[1]])
        gs.append(disc(p, n, radius, thick))
        gs[-1].fa["panel"][:] = len(gs)
    return Part("buttons", H.weigh(join(gs), 10, 0), None, group="hard", drop=1, density=0.8, **{"paint": "plain", "color": "#15161A", "rough": 0.3, **opts})


def glasses(H, radius=0.0225, wire=0.0024, down=0.004, front=0.0125, color="#6B6A3F", temple="#2C3F66", square=0.0, rough=0.22):
    """Frames in front of the eyes, with temples to the ears. square: 0 round, 1 rectangular. No lenses: skins have no transparent material."""
    from .part import Part
    e, r, ear, gl = H.marks["eye_r"], H.marks["eye_radius"], H.marks["ear_r"], H.p("glabella")
    c = np.array([max(e[0], radius + 0.0085), max(e[1] + r + front, gl[1] + 0.004), e[2] - down])
    a = np.linspace(0, 2 * np.pi, 22, endpoint=False)
    u, w = np.cos(a), np.sin(a)
    if square:
        k = (np.abs(u) ** (2 + 4 * square) + np.abs(w) ** (2 + 4 * square)) ** (-1 / (2 + 4 * square))
        u, w = u * k, w * k * (1 - 0.18 * square)
    ring = c + np.stack([u * radius, -0.0075 * (u * 0.5 + 0.5) ** 2 + 0.10 * w * radius, w * radius], 1)
    rims = tube(ring, wire, 6, up=(0, 1, 0), closed=True, caps=False)
    x, y = c[0] - radius, c[1]
    b = tube(catmull([(x + 0.001, y, c[2] + 0.004), (x * 0.45, y + 0.0032, c[2] + 0.0078), (-x * 0.45, y + 0.0032, c[2] + 0.0078), (-x - 0.001, y, c[2] + 0.004)], 7), wire * 0.92, 5, up=(0, 0, 1))
    o = np.array([c[0] + radius + 0.001, c[1] - 0.0065, c[2] + 0.006])
    arm = [o + [-0.001, 0.002, 0], o + [0.006, -0.004, 0], [ear[0] - 0.001, ear[1] + 0.045, o[2] + 0.002], [ear[0] + 0.002, ear[1] + 0.008, o[2] + 0.001], [ear[0] + 0.001, ear[1] - 0.012, o[2] - 0.010], [ear[0] - 0.003, ear[1] - 0.020, o[2] - 0.030]]
    t = tube(catmull(arm, 12), 0.0017, 5, up=(0, 0, 1), flat=2.0)
    for g in (rims, b, t):
        g.fa["panel"] = np.zeros(len(g.f), int)
    k = dict(group="hard", paint="plain", rough=rough, density=0.9, drop=2)
    return [Part("rims", rigid(rims, "head"), None, mirror=True, color=color, **k), Part("bridge", rigid(b, "head"), None, color=color, **k), Part("temples", rigid(t, "head"), None, mirror=True, color=temple, **k)]
