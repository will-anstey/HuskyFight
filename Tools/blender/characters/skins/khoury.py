"""Merge Conflict: oversized indigo zip hoodie, a square hard-shell backpack with laptop and pixel display, and big headphones on a bob with silver in it.
The helpers at the top are used by camd.py and cssh.py as well."""
import numpy as np

from kit import hair as K
from kit import paint as P
from kit import wear as W
from kit.geo import Geo, catmull, join, smoothstep, tube
from kit.paint import lin
from kit.sdf import V, billow, box, charts, cone, ell, folded, limb_folds, path, push, smax, smin, solid, tidy

INDIGO, NIGHT, MINT, WHITE, SILVER = "#4A55E8", "#1C1F2B", "#3DF2C4", "#F2F3F6", "#C9CCD1"
SKIN = "#F0C9AE"
HEM, BAND, ARM, CUFF, ZIP = 0.858, 0.050, 1.965, 0.046, 1.170
NECK = dict(rx=0.088, ry=0.080, y0=0.004, base=1.425, slope=0.42, flare=0.9)


# ---------------------------------------------------------------- helpers for all three skins

def arm_at(H, q):
    """Place on the right arm (0 shoulder, 1 elbow, 2 wrist) and distance from its axis."""
    a, b, c = (np.asarray(H.j[k], np.float32) for k in ("upperarm_r", "forearm_r", "hand_r"))
    r, t = np.full(len(q), 9.0, np.float32), np.zeros(len(q), np.float32)
    for i, (u, v, lo, hi) in enumerate(((a, b, -0.4, 1.0), (b, c, 0.0, 1.6))):
        d = v - u
        s = np.clip((q - u) @ d / (d @ d), lo, hi)
        e = np.linalg.norm(q - u - s[:, None] * d, axis=1)
        m = e < r
        r[m], t[m] = e[m], i + s[m]
    return t, r


def sleeve_end(H, arm):
    """Cut for the end of a sleeve that leaves wide hems alone (metres left on the sleeve, 1 on the trunk)."""
    a, b, c = (np.asarray(H.j[k], np.float32) for k in ("upperarm_r", "forearm_r", "hand_r"))
    l = float(np.linalg.norm(b - a) if arm < 1 else np.linalg.norm(c - b))

    def f(q):
        t, r = arm_at(H, q)
        return np.where((r < 0.15) & (q[:, 0] > a[0] + 0.02), (arm - t) * l, 1.0).astype(np.float32)
    return f


def hang(q, table, flutes=(), y0=0.008):
    """Cloth around the trunk with separate depths in front and behind. table: rows (z, half width, front, back) from the hem up. flutes: see wear.drape."""
    t = np.asarray(table, float)
    x, y, z = q[:, 0], q[:, 1] - y0, q[:, 2]
    rx, rf, rb = (np.interp(z, t[:, 0], t[:, k]) for k in (1, 2, 3))
    ry = np.where(y > 0, rf, rb)
    a = np.arctan2(y, x)
    f = sum((d * np.cos(n * a + p + w * z) for n, d, p, w in flutes), 0.0 * a) * smoothstep(t[0, 0] + 0.75 * (t[-1, 0] - t[0, 0]), t[0, 0], z)
    return ((np.hypot(x / rx, y / ry) - 1) * np.minimum(rx, ry) - f).astype(np.float32)


def face_dirs(g, rounds=1):
    """Smoothed direction of every face."""
    n = g.normals()
    if rounds:
        n = g.smooth(rounds, 0.5, values=n)
    return n[np.where(g.f < 0, g.f[:, [2]], g.f)].mean(1)


def wrinkle(g, H, trunk=0.006, arm=0.010, seed=3, low=0.9, high=1.47, rings=20, wide=1.7, tall=2.6, at=0.95, spread=0.42, start=0.15, calm=None):
    """Folds: drapes and diagonal pulls on the trunk, rings around the elbow (at, spread: where on the arm). calm(points): 1 where the cloth stays flat."""
    q = folded(g.v)
    t, r = arm_at(H, q)
    x0 = H.j["upperarm_r"][0]
    on = smoothstep(x0 + 0.005, x0 + 0.085, q[:, 0]) * smoothstep(0.17, 0.12, r)
    h = np.zeros(len(q))
    if arm:
        f, _ = limb_folds(q, H.j["upperarm_r"], H.j["hand_r"], (0, 0, 1), rings, 1.3, 0.5, seed)
        h += f * arm * on * smoothstep(start, start + 0.25, t) * (0.35 + 0.65 * np.exp(-((t - at) / spread) ** 2))
    if trunk:
        a, z = np.arctan2(g.v[:, 1], g.v[:, 0]), g.v[:, 2]
        f2 = billow(np.stack([np.cos(a) * wide, np.sin(a) * wide, z * tall + np.abs(np.sin(a))], 1), seed + 5)
        f3 = billow(np.stack([g.v[:, 0] * 9 + z * 7, g.v[:, 1] * 6, z * 13 - np.abs(g.v[:, 0]) * 9], 1), seed + 8)
        h += (f2 * 1.1 + f3 * 0.9) * trunk * (1 - on) * smoothstep(low, low + 0.05, z) * smoothstep(high, high - 0.08, z)
    if calm is not None:
        h *= 1 - np.clip(calm(g.v), 0, 1)
    return push(g, h).smooth(1, 0.5)


def garment(H, name, outer, cuts, lo, hi, tris=2600, step=0.0046, folds=(0.006, 0.010), split=False, weigh=(12, 3), front=0.014, back=0.016, density=1.0, arm_x=None, least=0.006, wr=None, deform=None, **opts):
    """Like wear.top, for shapes of our own: outer(folded points) and cuts (negative where cloth is cut away)."""
    from kit import ops
    from kit.part import Part
    g = W.shell(outer, lo, hi, step, cuts)
    if folds is not None:
        wrinkle(g, H, folds[0], folds[1], **{"low": lo[2] + 0.06, **(wr or {})})
    if deform is not None:
        deform(g)
    q = folded(g.v)
    edge = np.min([np.abs(k(q)) for k in cuts], 0)
    t, r = arm_at(H, q)
    x0 = H.j["upperarm_r"][0]
    on = (q[:, 0] > x0 + 0.04) & (r < 0.15)
    low = ops.decimate(g, tris, np.maximum(np.where(on, 0.5, 0.4), 0.95 * smoothstep(0.022, 0.006, edge)), factor=0.3)
    c, n = low.centers(), face_dirs(low)
    q = folded(c)
    t, r = arm_at(H, q)
    ahead = n[:, 1] > 0
    lab = np.where((q[:, 0] > (arm_x or x0 + 0.085)) & (r < 0.15), 2 + ahead + 2 * (c[:, 0] > 0), ahead.astype(int))
    if split:
        lab = np.where((lab == 1) & (c[:, 0] > 0), 6, lab)
    tidy(low, lab, least)
    H.weigh(low, *weigh)
    return Part(name, low, g, front=front, back=back, density=density, **opts)


def ride(part, on):
    """A layer moves exactly like the cloth it lies on."""
    from kit import ops
    ops.transfer(on.low, part.low, ["W"])
    part.low.at["W"] /= part.low.at["W"].sum(1, keepdims=True)
    return part


def rods(items, joint, name, sides=6, group="hard", paint="plain", H=None, **opts):
    """Straight or bent round things. items: list of (points, radii). Every one becomes its own chart."""
    from kit.part import Part
    gs = []
    for i, (pts, rad) in enumerate(items):
        t = tube(np.asarray(pts, float), rad, sides, up=(0.13, 0.71, 0.69))
        n, _ = t.face_normals()
        m = np.asarray(pts, float)
        k = np.linalg.norm(t.centers()[:, None] - m[None], axis=2).argmin(1)
        if ((t.centers() - m[k]) * n).sum() < 0:
            t = t.flipped()
        t.fa["panel"] = t.fa["panel"] + 3 * i
        gs.append(t)
    g = join(gs)
    W.rigid(g, joint) if H is None else H.weigh(g, 10, 0)
    return Part(name, g, None, group=group, paint=paint, **opts)


def swing(low, H, top, full, share=0.96, wide=0.075, smooth=(12, 3)):
    """Weights of skirts and aprons: like the body above, below the height top they pass from the hips to the two thighs (complete at the height full).
    Nowhere do they follow the legs less than the body below them, so that no trousers come through."""
    from rig import J
    H.weigh(low, *smooth)
    w = low.at["W"]
    legs = [J[a + b] for a in ("thigh_", "shin_", "foot_", "toes_") for b in "rl"]
    x, z = low.v[:, 0], low.v[:, 2]
    t = np.maximum(smoothstep(top, full, z) * share, w[:, legs].sum(1))
    t = np.clip(low.smooth(2, 0.5, values=np.repeat(t[:, None], 3, 1))[:, 0], 0, 1)
    s = smoothstep(-wide, wide, x)
    rest = w.copy()
    rest[:, legs] = 0
    rest[:, J["hips"]] += 1e-4
    rest *= ((1 - t) / rest.sum(1))[:, None]
    rest[:, J["thigh_r"]], rest[:, J["thigh_l"]] = t * s, t * (1 - s)
    low.at["W"] = rest
    return low


def stocking(H, lo, hi, ease=0.0035, tris=170, name="socks", rounds=4, box_=((0.03, -0.20), (0.33, 0.20)), **opts):
    """Socks and tights between two heights, the left one from the same texels."""
    from kit import ops
    from kit.part import Part
    (x0, y0), (x1, y1) = box_
    g = W.shell(lambda q: H.dist(q, rounds) - ease, (x0, y0, lo - 0.02), (x1, y1, hi + 0.02), 0.0044, [lambda q: q[:, 2] - lo, lambda q: hi - q[:, 2]], 1, fold=False)
    low = ops.decimate(g, tris)
    tidy(low, (face_dirs(low)[:, 1] > 0).astype(int), 0.05)
    H.weigh(low, 6, 1)
    return Part(name, low, g, front=0.006, back=0.006, mirror=True, **{"paint": "cloth", **opts})


def plank(center, half, axes=None):
    """A thin board or sheet of paper: 12 triangles."""
    from kit.geo import loft
    a = np.eye(3) if axes is None else np.asarray(axes, float)
    c, h = np.asarray(center, float), np.asarray(half, float)
    ring = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * h[[0, 1]]
    g = loft([c + ring @ a[:2] - a[2] * h[2], c + ring @ a[:2] + a[2] * h[2]], True, True, True)
    m, _ = g.face_normals()
    if (m * (g.centers() - c)).sum() < 0:
        g = g.flipped()
        m = -m
    k = np.abs(m @ a.T).argmax(1)
    g.uv, g.fa["panel"] = None, 2 * k + ((m @ a.T)[np.arange(len(m)), k] > 0)
    return g


def planks(items):
    """Several boards as one mesh: items are the arguments of plank."""
    gs = [plank(*a) for a in items]
    for i, g in enumerate(gs):
        g.fa["panel"] = g.fa["panel"] + 6 * i
    g = join(gs)
    g.uv = None                                                              # join fills in zeros, the charts are cut later
    return g


def on_forearm(g):
    """A wide sleeve ends before the wrist: only the forearm moves it, or a bent hand pulls a corner out of the cuff."""
    from rig import J, PARENT
    w = g.at["W"]
    for s in "lr":
        for j in range(len(PARENT)):
            k = j
            while k >= 0 and k != J["hand_" + s]:
                k = PARENT[k]
            if k >= 0:
                w[:, J["forearm_" + s]] += w[:, j]
                w[:, j] = 0
    return g


def slab(mid, axes, half, corner=0.010, bevel=0.0016):
    """A flat case with round corners and a bevelled rim, 92 triangles. axes: across, up, out of the face (right-handed)."""
    h, e = np.asarray(half, float), np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]).repeat(3, 0)
    t = np.radians([0, 45, 90, 90, 135, 180, 180, 225, 270, 270, 315, 360])
    rim = lambda i: e * (h[:2] - corner) + np.stack([np.cos(t), np.sin(t)], 1) * (corner - i)
    v = np.concatenate([np.concatenate([rim(i), np.full((12, 1), z)], 1) for i, z in ((bevel, -h[2]), (0, bevel - h[2]), (0, h[2] - bevel), (bevel, h[2]))])
    i = np.arange(12)
    f = np.concatenate([np.stack([i, (i + 1) % 12, (i + 1) % 12 + 12, i + 12], 1) + 12 * k for k in range(3)])
    cap = np.array([[2, 3, 4, 1], [1, 4, 5, 0], [0, 5, 6, 11], [11, 6, 7, 10], [10, 7, 8, 9]])
    g = Geo(np.asarray(mid, float) + v @ np.asarray(axes, float), np.concatenate([f, cap + 36, cap[:, ::-1]]))
    g.fa["panel"] = np.concatenate([np.tile((i - 1) % 12 // 3, 3), np.full(5, 4), np.full(5, 5)])
    return g


def held_laptop(H):
    """The open laptop of the menu pose. It lies where the kit's own prop lies, so the kit's painter does keys and code."""
    from kit import props
    b = props.Bench(H)
    a = np.radians(24)
    y, up, n = np.array([0, 1.0, 0]), np.array([-np.cos(a), 0, -np.sin(a)]), np.array([np.sin(a), 0, -np.cos(a)])
    hinge = np.array([0.0045, 0, -0.1035])
    s = hinge + up * 0.1115
    gs = [slab((0.0140, 0, 0.004), (y, [0, 0, 1.0], [1.0, 0, 0]), (0.158, 0.110, 0.0065)), slab(s, (y, up, -n), (0.158, 0.108, 0.0034), 0.010, 0.0012), plank(hinge, (0.112, 0.0046, 0.0046), (y, up, -n))]
    for k, g in enumerate(gs):
        g.fa["panel"] = g.fa["panel"] + 6 * k
    g = join(gs)
    g.uv, g.v = None, b.o + g.v @ b.r.T
    return b.part("laptop", g, None, "held", 1.1, screen=[s.tolist(), up.tolist(), n.tolist()])


# ---------------------------------------------------------------- places on this skin

LEAN = np.radians(3.5)
OUT, UP = np.array([0, -np.cos(LEAN), np.sin(LEAN)]), np.array([0, np.sin(LEAN), np.cos(LEAN)])
PACK = np.array([0, -0.2030, 1.168])
HALF = np.array([0.152, 0.066, 0.200])                                     # half the size of the shell: across, deep, high
SCREEN = (0.117, 0.062, 0.0765)                                              # half width, middle above the centre, half height
DUCK = np.array([0.066, 0.112, -0.160])


def local(p):
    """Across, away from the back, up: in the axes of the backpack."""
    d = np.asarray(p) - PACK
    return np.stack([d[:, 0], d @ OUT, d @ UP], 1).astype(np.float32)


def world(q):
    q = np.asarray(q, float)
    return PACK + np.outer(q[:, 0], [1, 0, 0]) + np.outer(q[:, 1], OUT) + np.outer(q[:, 2], UP)


def tuck(part, cover, depth=0.0065, reach=0.022):
    """Lets the skin dive under the edge of a garment. Without it the rim of the garment is cut into teeth when the neck bends."""
    from kit import ops
    g = part.low
    n = g.normals()
    under = ops.Near(Geo(cover.low.v, cover.low.f)).ray(g.v - n * 0.003, n, reach)[0]
    part.low.v = g.v - n * (depth * under)[:, None]
    return part


opening = lambda z: np.where(z > ZIP, 0.004 + (z - ZIP) * 0.24, -0.02)


def build(H):
    from kit import ops
    from kit.part import Part
    j = H.j
    sh, el, wr, nk = (j[k].astype(np.float32) for k in ("upperarm_r", "forearm_r", "hand_r", "neck"))
    parts = [H.head(2300, chest=0.035, scalp=0.12, density=2.0, tone=SKIN, brows="#2E2A2C", brow=1.25, hair="#232327", hairline=0.050, age=0.45, blush=1.1),
             H.eyes(iris=lin("#5A6E48")), H.lashes(0.0022, color=(0.028, 0.020, 0.018)), H.teeth(), H.hand(640, wrist=1.76, tone=SKIN)]                 # the skin reaches into the cuff

    # ---- hoodie
    fore = wr - el
    line = [sh + V(-0.035, 0, 0.004), sh + V(0.020, -0.002, -0.024), el + V(0, -0.002, 0), el + fore * 0.52, el + fore * 0.80, el + fore * 0.865, el + fore * 1.02]
    radii = [0.066, 0.083, 0.075, 0.069, 0.066, 0.0445, 0.0415]
    table = ((0.850, 0.200, 0.128, 0.142), (HEM + BAND, 0.203, 0.130, 0.144), (HEM + BAND + 0.026, 0.226, 0.168, 0.158), (1.00, 0.228, 0.180, 0.150), (1.12, 0.222, 0.184, 0.128), (1.32, 0.205, 0.178, 0.118))

    def outer(q):
        d = H.dist(q, 14) - 0.020
        d = smin(d, path(q, line, radii, 0.02), 0.035)
        return smin(d, np.maximum(hang(q, table, ((6, 0.004, 0.7, 4), (4, 0.004, 0.2, -5))), q[:, 2] - 1.34), 0.045)
    pocket = [(0.018, 0.925), (0.146, 0.925), (0.156, 0.955), (0.118, 1.078), (0.018, 1.078)]
    pouch = lambda q: np.maximum(W.poly(q[:, 0], q[:, 2], pocket), 0.075 - q[:, 1])                # only what lies on the cloth, no wall inside the body
    edge = lambda q: np.maximum(np.maximum(np.maximum(q[:, 0] - np.maximum(opening(q[:, 2]), 0) - 0.0125, np.maximum(opening(q[:, 2]), 0) - q[:, 0] - 0.001), HEM + 0.004 - q[:, 2]), np.maximum(q[:, 2] - 1.385, 0.075 - q[:, 1]))

    def straps(q):
        x, y, z = q.T
        mid = np.where(y > 0, np.interp(z, [1.15, 1.24, 1.34, 1.45], [0.150, 0.136, 0.128, 0.130]), 0.128)
        a = np.maximum(np.abs(x - mid) - 0.0235, np.where(y > 0, 1.160, 1.31) - z)
        b = np.maximum(np.abs((z - 1.160) * 0.86 - (y - 0.125) * 0.50) - 0.0105, np.maximum(np.maximum(0.13 - x, y - 0.14), -0.150 - y))
        return np.maximum(np.minimum(a, b), x - 0.24)

    cuts = [lambda q: q[:, 2] - HEM, lambda q: W.neck_ring(q, **NECK), sleeve_end(H, ARM), lambda q: np.maximum(q[:, 0] - opening(q[:, 2]), -q[:, 1])]
    calm = lambda p: (lambda q: smoothstep(0.024, 0.004, np.minimum(np.minimum(pouch(q), edge(q)), straps(q))))(folded(p))
    hoodie = garment(H, "hoodie", outer, cuts, (-0.62, -0.26, HEM - 0.03), (0.62, 0.27, 1.62), 2700, folds=(0.0075, 0.0135), wr=dict(at=1.35, spread=0.55, rings=22, calm=calm), paint="hoodie", cut=dict(hem=HEM, arm=ARM, neck=NECK))
    parts.append(hoodie)
    parts.append(ride(W.plate(outer, pouch, (-0.18, 0.05, 0.90), (0.18, 0.24, 1.10), name="pocket", tris=230, height=0.0095, edge=0.008, H=H, paint="pocket"), hoodie))
    parts.append(ride(W.plate(outer, edge, (-0.09, 0.05, 0.84), (0.09, 0.25, 1.41), name="zip", tris=250, height=0.0070, edge=0.003, step=0.0024, H=H, paint="zip"), hoodie))
    parts.append(hood(H, outer))
    parts += [ride(p, hoodie) for p in W.cords(H, outer, x=0.064, z=(1.345, 1.195), radius=0.0027, color=MINT, tip=SILVER)]
    tee, _ = W.shirt_front(H, ease=0.008, half=0.105, low=1.08, high=1.462, tris=320, paint="tee")
    parts.append(tee)
    tuck(W.hollow(parts[0], tee, reach=0.022), tee)
    parts.append(ride(W.plate(outer, straps, (-0.25, -0.18, 0.96), (0.25, 0.24, 1.53), name="straps", tris=660, height=0.0125, edge=0.009, step=0.0034, H=H, paint="strap"), hoodie))

    parts += backpack(H)
    parts.append(held_laptop(H))
    hair = bob(H)
    parts += headphones(H, hair[0].high) + hair

    # ---- joggers and shoes
    parts.append(W.trousers(H, ease=0.009, thigh=0.084, knee=0.062, hem=0.0535, floor=0.122, brk=0.0, forward=-0.010, stack=1.35, folds=1.15, tris=1500, paint="joggers", color=NIGHT, weave="knit", scale=0.0022, shade=0.07, pockets=False, back_pockets=False))
    parts.append(W.shoes(H, "runner", tris=600, thick=0.029, wall=0.017, lip=0.0075, wide=0.010, toe=0.015, high=0.014, paint="kicks", density=1.15))
    return parts, {"anim": {"back": {"stiffness": 260, "damping": 13, "length": 0.30, "limit": 0.07}}}


def hood(H, outer):
    """A thick roll around the neck that ends at the zip, and the bag behind it, resting on the backpack."""
    from kit import ops
    from kit.part import Part
    z = H.j["neck"][2]
    way = [(0.047, 0.146, 1.332), (0.064, 0.126, 1.378), (0.090, 0.072, 1.436), (0.099, 0.010, 1.468), (0.086, -0.052, 1.484), (0.050, -0.094, 1.488), (0.0, -0.108, 1.488)]
    pts = catmull(way, 15)
    rad = np.interp(np.linspace(0, 1, 15), [0, 0.18, 0.45, 0.75, 1], [0.010, 0.017, 0.024, 0.036, 0.040])

    def f(p):
        q = folded(p)
        d = path(q, pts, rad, 0.006)
        d = smin(d, ell(q, (0, -0.112, z - 0.062), (0.128, 0.056, 0.092)), 0.03)
        d = smax(d, -ell(q, (0, -0.092, z + 0.034), (0.082, 0.040, 0.066)), 0.014)              # the opening, seen from above
        d = smax(d, -W.neck_ring(q, 0.072, 0.066, base=z - 0.03, flare=0.6), 0.010)
        return smax(d, -(outer(q) + 0.004), 0.006)
    g = solid(f, (-0.18, -0.20, z - 0.19), (0.18, 0.18, z + 0.08), 0.0040, 2)
    a = np.arctan2(g.v[:, 1] + 0.01, g.v[:, 0])
    fo = billow(np.stack([g.v[:, 0] * 13, g.v[:, 1] * 11, g.v[:, 2] * 19 + 1.5 * np.cos(g.v[:, 0] * 30)], 1), 9)
    f2 = np.abs(np.sin(a * 5.5 + g.v[:, 2] * 24))                                     # creases across the roll
    push(g, fo * 0.0085 - 0.0050 * np.exp(-(f2 / 0.22) ** 2) * smoothstep(0.02, -0.03, g.v[:, 1])).smooth(1, 0.5)
    g = g.take(outer(folded(g.centers())) > -0.001)
    low = ops.decimate(g, 960)
    n = face_dirs(low, 0)
    tidy(low, np.where(n[:, 2] > 0.55, 2, (n[:, 1] > 0).astype(int)), 0.04)
    return Part("hood", H.weigh(low, 14, 3), g, front=0.012, back=0.012, density=0.95, paint="hood")


def backpack(H):
    from kit import ops
    from kit.part import Part
    W_, D_, H_ = HALF
    sw, sz, sh = SCREEN

    def shell(p):
        q = local(p)
        x, y, z = np.abs(q[:, 0]), q[:, 1], q[:, 2]
        q = np.stack([x, y, z], 1)
        d = box(q, (0, 0, 0), HALF, 0.030)
        d = d + 0.0030 * np.exp(-((y - 0.022) / 0.0028) ** 2)                                             # the two halves meet here
        s = np.maximum(x - W_ + 0.024, np.abs(z) - H_ + 0.024)                                              # raised plate on the outside
        d = smin(d, smax(s, y - D_ - 0.0075, 0.006), 0.003)
        d = np.maximum(d, -np.maximum(np.maximum(x - sw, np.abs(z - sz) - sh), D_ + 0.0035 - y))                # display lies deeper
        d = smin(d, box(q, (0, D_ + 0.004, -0.105), (0.114, 0.022, 0.064), 0.013), 0.004)                     # pocket below
        d = d + 0.0022 * np.exp(-((z + 0.060) / 0.0024) ** 2) * (y > D_ + 0.010)                               # its zip
        k = np.maximum(np.abs(x) - 0.128, np.abs(y + 0.006) - 0.0125)
        d = np.maximum(d, -np.maximum(k, H_ - 0.018 - z))                                                       # slot for the laptop
        d = smin(d, path(q, [V(0, 0.034, H_ + 0.014), V(0.022, 0.034, H_ + 0.014), V(0.034, 0.034, H_ - 0.004)], [0.0065, 0.0065, 0.0065]), 0.003)       # handle
        for h in (-0.150, 0.150):
            d = smin(d, box(q, (W_ - 0.004, 0.020, h), (0.011, 0.016, 0.014), 0.005), 0.003)                     # corner latches
        return d
    lo, hi = world([(-0.18, -0.09, -0.23)])[0], world([(0.18, 0.12, 0.26)])[0]
    lo, hi = np.minimum(lo, hi) - 0.02, np.maximum(lo, hi) + 0.02
    g = solid(shell, lo, hi, 0.0031, 1)
    low = ops.decimate(g, 1020)
    charts(low, 6, frame=np.stack([[1.0, 0, 0], OUT, UP]), least=0.012)
    parts = [Part("pack", W.rigid(low, "back"), g, group="hard", paint="pack", front=0.007, back=0.009, density=1.15)]

    slab = lambda p: (lambda q: box(q, (0, -0.006, H_ + 0.028), (0.124, 0.0085, 0.066), 0.0072))(np.concatenate([np.abs(local(p)[:, :1]), local(p)[:, 1:]], 1))
    g = solid(slab, lo + [0, 0, 0.30], hi + [0, 0, 0.03], 0.0026, 1)
    g = g.take(local(g.centers())[:, 2] > H_ - 0.018)
    low = ops.decimate(g, 130)
    charts(low, 2, frame=np.stack([OUT, UP, [1.0, 0, 0]]), least=0.05)
    parts.append(Part("laptop", W.rigid(low, "back"), g, group="hard", paint="laptop", front=0.004, back=0.005, density=1.35))

    # A rubber duck for debugging, on a cord from the zip. It shows its side.
    def duck(p):
        q = local(p) - DUCK.astype(np.float32)
        x, y, z = q.T
        d = ell(q, (0, 0, 0), (0.0310, 0.0235, 0.0215))
        d = smin(d, ell(q, (-0.0250, 0, 0.0110), (0.0125, 0.0100, 0.0085)), 0.010)                            # tail
        d = smin(d, ell(q, (0.0165, 0, 0.0300), (0.0180, 0.0175, 0.0175)), 0.006)                             # head
        d = smin(d, ell(q, (-0.0040, 0.0210, 0.0020), (0.0170, 0.0060, 0.0110)), 0.003)                       # wing
        d = smin(d, ell(q, (0.0370, 0, 0.0265), (0.0090, 0.0095, 0.0038)), 0.002)                             # bill
        return d
    c = world([DUCK])[0]
    g = solid(duck, c - 0.055, c + 0.060, 0.0021, 2)
    low = ops.decimate(g, 340)
    charts(low, 2, frame=np.stack([OUT, UP, [1.0, 0, 0]]), least=0.05)
    parts.append(Part("duck", W.rigid(low, "back"), g, group="hard", paint="duck", front=0.005, back=0.006, density=1.25, drop=2))
    a = [(0.060, D_ + 0.028, -0.060), (0.071, D_ + 0.040, -0.075), (0.082, 0.112, -0.112)]
    parts.append(rods([(world(catmull(a, 5)), 0.0021)], "back", "cord", 5, paint="plain", color=MINT, rough=0.6, density=0.6, drop=1))
    return parts


def headphones(H, hair):
    """Two cups from the same texels and a band that lies on the hair."""
    from kit import ops
    from kit.geo import loft
    from kit.part import Part
    e, top = H.marks["ear_r"], H.p("crown")[2]
    y0, z0 = e[1] - 0.004, e[2] + 0.004

    def cup(p):
        x, y, z = p.T
        u, v = y - y0, z - z0
        tilt = x + 0.10 * v                                                                                    # leans in at the bottom
        r = np.hypot(u / 0.0415, v / 0.0490)
        d = smax((r - 1) * 0.045, np.abs(tilt - 0.1225) - 0.0155, 0.009)
        d = np.maximum(d, -np.maximum(np.abs(r - 0.70) * 0.045 - 0.0034, 0.1352 - tilt))                         # channel of the light ring
        d = np.minimum(d, smax((np.hypot(u / 0.0370, v / 0.0440) - 1) * 0.040, np.abs(tilt - 0.0985) - 0.0100, 0.009))
        k = path(np.stack([x, 0 * y, z], 1), [V(0.1215, 0, z0 + 0.020), V(0.1215, 0, z0 + 0.052), V(0.1150, 0, z0 + 0.084)], [0.0052] * 3, 0.004)
        return smin(d, smax(k, np.abs(u) - np.interp(z, [z0 + 0.045, z0 + 0.075], [0.0090, 0.0105]), 0.004), 0.005)
    g = solid(cup, (0.075, y0 - 0.06, z0 - 0.06), (0.155, y0 + 0.06, z0 + 0.105), 0.0023, 1)
    low = ops.decimate(g, 430)
    n = face_dirs(low, 0)
    tidy(low, np.where(n[:, 0] > 0.75, 1, np.where(n[:, 0] < -0.6, 2, np.where(n[:, 1] > 0, 3, 4))), 0.01)
    k = dict(group="hard", paint="phones", density=1.25, center=[float(y0), float(z0), float(top)])
    parts = [Part("cups", W.rigid(low, "head"), g, front=0.006, back=0.007, mirror=True, **k)]
    # The band: from slider to slider over the hair, as far out as the hair is there.
    m0, n = V(0, 0, z0 + 0.045), 31
    lean = lambda z: y0 - 0.10 * np.maximum(z - z0 - 0.06, 0)
    v = hair.v[(np.abs(hair.v[:, 1] - lean(hair.v[:, 2])) < 0.020) & (hair.v[:, 2] > m0[2])] - m0
    a, r = np.arctan2(v[:, 2], np.abs(v[:, 0])), np.hypot(v[:, 0], v[:, 2])
    at = np.linspace(np.arctan2(0.034, 0.1155), np.pi / 2, n // 2 + 1)
    far = np.array([np.percentile(r[np.abs(a - t) < 0.07], 97) if (np.abs(a - t) < 0.07).any() else 0.11 for t in at]) + 0.0035
    far[:3] = np.maximum(far[:3], [0.1204, 0.1195, 0.1185])
    for _ in range(4):
        far[1:-1] = np.maximum(0.25 * far[:-2] + 0.5 * far[1:-1] + 0.25 * far[2:], far[1:-1] - 0.0015)
        far[-1] = 0.5 * far[-1] + 0.5 * far[-2]
    half = np.stack([np.cos(at) * far, 0 * at, np.sin(at) * far], 1)
    way = np.concatenate([half, half[-2::-1] * [-1, 1, 1]]) + m0
    t = np.gradient(way, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    o = np.stack([t[:, 2], 0 * t[:, 0], -t[:, 0]], 1)
    o *= np.sign((o * (way - m0)).sum(1))[:, None]
    s = np.abs(np.linspace(-1, 1, n))
    rings = []
    for i in range(n):
        w, d = np.interp(s[i], [0, 0.6, 1], [0.0195, 0.0165, 0.0100]), np.interp(s[i], [0, 0.62, 0.70, 1], [0.0075, 0.0075, 0.0015, 0.0010])
        rings.append([way[i] + [0, lean(way[i, 2]) + b * w, 0] + o[i] * h for b, h in ((-1, 0.0015), (-0.86, 0.0055), (0, 0.0072), (0.86, 0.0055), (1, 0.0015), (0.78, -d - 0.001), (0, -d - 0.0025), (-0.78, -d - 0.001))])
    band = loft(rings, True, True, True)
    m, _ = band.face_normals()
    c = band.centers()
    i = np.linalg.norm(c[:, None, [0, 2]] - way[None][:, :, [0, 2]], axis=2).argmin(1)
    up = (m * o[i]).sum(1)
    if (up * ((c - way[i]) * o[i]).sum(1)).sum() < 0:
        band, up = band.flipped(), -up
    band.uv = None
    band.fa["panel"] = np.where(up > 0.05, 0, 1)
    parts.append(Part("band", W.rigid(band, "head"), None, **k))
    return parts


def bob(H):
    """A blunt bob, narrower at the ears where the headphones press it. At the temples a lock leads from the fringe into the sides."""
    c, m, f, top = K.center(H), H.p("menton"), H.p("glabella"), H.p("crown")[2]
    low, part, face = m[2] - 0.012, 0.028, 0.046
    rx, ry, y0 = 0.097, 0.104, c[1] - 0.012
    lock = [V(0.058, f[1] - 0.030, f[2] + 0.040), V(0.0745, f[1] - 0.052, f[2] + 0.022), V(0.0835, y0 + face + 0.006, f[2] - 0.002), V(0.0880, y0 + face - 0.012, f[2] - 0.040)]

    def curtain(p, d):
        q = folded(p)
        x, y, z = q.T
        t = np.clip((top - z) / (top - low), 0, 1)
        k = np.sqrt(np.maximum(1 - (1 - np.clip(t / 0.42, 0, 1)) ** 2, 1e-4)) * (1 - 0.10 * smoothstep(0.75, 1.0, t))
        o = (np.hypot(x / (rx * k), (y - y0) / (ry * k)) - 1) * rx * k
        i = o + 0.017 + 0.006 * smoothstep(0.35, 0.0, t)
        s = np.maximum(np.maximum(o, -i), low + 0.010 * np.cos(np.arctan2(y - y0, x) * 3) - z)
        s = np.maximum(s, z - top - 0.004)
        s = smax(s, y - y0 - face - 0.12 * np.maximum(z - m[2] - 0.115, 0), 0.010)
        d = smin(d, s, 0.012)
        e = np.maximum(np.abs(H.dist(q, 3) - 0.008) - 0.0055, np.maximum(f[2] + 0.004 + 1.2 * (p[:, 0] - part) ** 2 - z, f[1] - 0.075 - y))
        d = smin(d, np.maximum(e, x - 0.074), 0.008)
        return smin(d, path(q, lock, [0.0095, 0.0110, 0.0105, 0.0080], 0.01), 0.012)
    return K.cap(H, 0.013, K.down(H, part), 1240, shape=curtain, ears=False, lo=(-0.17, c[1] - 0.19, low - 0.02), clumps=0.0026, freq=42.0, paint="silver", color="#2A2A2E", light="#6A6A74", rough=0.40)


# ---------------------------------------------------------------- painting

def paint_hoodie(px, c, cut=None):
    P.top(px, c, INDIGO, 0.84, "knit", 0.0021, 0.00022, 0.10, 0.06, 0.02, band=BAND, cuff=CUFF, cut=cut)
    fuzz(px)
    x, y, z = px.p.T
    # Yoke seam behind, seams of the sleeves, and a line of ones and zeros down the left sleeve.
    behind, front = px.n[:, 1] < -0.1, px.n[:, 1] > 0.1
    trunk = px.q[:, 0] < 0.20
    px.groove(np.where(behind & trunk, z - 1.335 - 0.06 * np.abs(x), 1), 0.0024, 0.0008, 0.35)
    px.stitches(np.where(behind & trunk, z - 1.330 - 0.06 * np.abs(x), 1), x, color=lin(INDIGO) * 1.5)
    el, wr = c.j["forearm_r"], c.j["hand_r"]
    sh = c.j["upperarm_r"]
    d = (el - sh) / np.linalg.norm(el - sh)
    side = np.cross(d, [0, 1.0, 0])                                             # away from the body, across the arm
    side = side if side[2] > 0 else -side
    s, v = (px.q - sh) @ d, px.q[:, 1] - sh[1]
    lit = (px.n * [-1, 1, 1] @ side > 0.2) & (x < -0.20) & (arm_at(c, px.q)[1] < 0.098)
    b = P.text(s - 0.150, v + 0.004, "01001110", 0.040, 0.0170, 0.42, 0.24)
    px.lay(px.on(b) * lit, MINT, 0.5, lift=0.0004)
    # Small brackets on the chest, our own mark.
    u, w = -(x + 0.098), z - 1.262
    g = np.minimum(P.strokes(u + 0.010, w, [[(0.005, 0.014), (-0.004, 0.0), (0.005, -0.014)]], 0.0019, False), P.strokes(u - 0.010, w, [[(-0.005, 0.014), (0.004, 0.0), (-0.005, -0.014)]], 0.0019, False))
    px.lay(px.on(np.minimum(g, np.hypot(u, w) - 0.0027)) * front, MINT, 0.6, lift=0.0005)


def fuzz(px, amount=0.12, freq=60.0):
    """Brushed cotton: a cloudy nap instead of clean cloth."""
    n = P.noise(px.p, freq, 4, 0.6, 31)
    px.col *= (1 + amount * 2 * (n - n.mean()))[:, None]
    px.edges(None, 0.22, 0.0012)
    px.grit(0.04)


def paint_hood(px, c):
    P.cloth(px, c, INDIGO, 0.84, "knit", 0.0021, 0.00022, 0.10, 0.06, 0)
    fuzz(px)
    n = px.n
    # The lining is a shade darker and shows inside the roll.
    inside = smoothstep(0.25, 0.55, n[:, 2]) * smoothstep(-0.045, -0.075, px.p[:, 1]) * smoothstep(0.085, 0.065, px.q[:, 0])
    px.lay(inside * 0.85, lin(INDIGO) * 0.45, 0.88)
    px.groove(np.where(px.p[:, 1] < -0.06, px.p[:, 0], 1), 0.0024, 0.0009, 0.35)
    px.stitches(np.where(px.p[:, 1] < -0.06, np.abs(px.p[:, 0]) - 0.0055, 1), px.p[:, 2] + px.p[:, 1], color=lin(INDIGO) * 1.5)


def paint_pocket(px, c):
    P.cloth(px, c, INDIGO, 0.84, "knit", 0.0021, 0.00022, 0.10, 0.06, 0)
    fuzz(px)
    pts = [(0.018, 0.925), (0.146, 0.925), (0.156, 0.955), (0.118, 1.078), (0.018, 1.078)]
    s = W.poly(px.q[:, 0], px.q[:, 2], pts)
    px.stitches(s + 0.0065, px.q[:, 0] + px.q[:, 2], color=lin(INDIGO) * 1.6)
    # The slanted side is where the hand goes in: a ribbed edge.
    a, b = np.array(pts[2]), np.array(pts[3])
    d = (b - a) / np.linalg.norm(b - a)
    r = np.stack([px.q[:, 0] - a[0], px.q[:, 2] - a[1]], 1) @ np.array([d[1], -d[0]])
    m = px.on(-r - 0.017)
    P.ribs(px, m, r * 0 + np.stack([px.q[:, 0] - a[0], px.q[:, 2] - a[1]], 1) @ d, 0.0052)
    px.groove(r + 0.017, 0.0024, 0.0009, 0.4)


def paint_zip(px, c):
    x, z = px.q[:, 0], px.q[:, 2]
    P.cloth(px, c, lin(INDIGO) * 0.62, 0.80, "rib", 0.0028, 0.0002, 0.10, 0.03, 0.02)
    o = np.maximum(opening(z), 0)
    k = x - o - np.where(z > ZIP, 0.0026, 0.0)
    m = px.on(np.abs(k) - 0.0030)
    px.lay(m, SILVER, 0.30, 0.9, 0.0006)
    px.h += 0.0005 * m * np.sign(np.sin(z * 2 * np.pi / 0.0044))
    px.col *= (1 - 0.35 * m * (np.sin(z * 2 * np.pi / 0.0044) < 0))[:, None]
    px.stitches(x - o - 0.0095, z, color=lin(INDIGO) * 1.6)
    s = px.on(np.maximum(np.abs(px.p[:, 0]) - 0.0058, np.abs(z - ZIP + 0.012) - 0.013))
    px.lay(s, MINT, 0.35, 0.0, 0.0012)


def paint_tee(px, c):
    P.cloth(px, c, "#2B2D36", 0.86, "knit", 0.0018, 0.00014, 0.08, 0.06, 0.03)
    x, y, z = px.p.T
    t = 1.462 - 0.30 * y - z
    P.ribs(px, px.on(t - 0.017), np.arctan2(y, x) * 0.07, 0.0042)
    px.groove(t - 0.018, 0.0022, 0.0008, 0.4)
    f = px.n[:, 1] > 0.1
    a = P.strokes(-x + 0.018, z - 1.318, [[(-0.010, 0.016), (0.006, 0.0), (-0.010, -0.016)]], 0.0036, False)
    b = np.maximum(np.abs(-x - 0.012) - 0.0085, np.abs(z - 1.318) - 0.0175)
    px.lay(px.on(np.minimum(a, b)) * f, MINT, 0.6)


def paint_strap(px, c):
    P.cloth(px, c, "#262A3A", 0.72, "mesh", 0.0034, 0.0003, 0.16, 0.04, 0.03)
    x, y, z = px.q.T
    mid = np.where(y > 0, np.interp(z, [1.15, 1.24, 1.34, 1.45], [0.150, 0.136, 0.128, 0.130]), 0.128)
    wide = (z > np.where(y > 0, 1.160, 1.31)) & (np.abs(x - mid) < 0.03)
    s = np.abs(x - mid)
    px.lay(px.on(np.abs(s - 0.0205) - 0.0016) * wide, MINT, 0.6, lift=0.0003)
    px.stitches(np.where(wide, s - 0.0165, 1), z + y, color="#5A6078")
    k = wide & (y > 0)
    px.lay(px.on(np.maximum(s - 0.0175, np.abs(z - 1.180) - 0.0105)) * k, "#10121A", 0.30, 0.0, 0.0022)          # buckle
    px.lay(px.on(np.maximum(s - 0.0115, np.abs(z - 1.180) - 0.0030)) * k, "#05060A", 0.4, 0.0, -0.0018)
    px.lay(px.on(np.abs(z - 1.300) - 0.0060) * k, "#10121A", 0.5, 0.0, 0.0009)


ICON = {"<": ("..##", ".##.", "##..", ".##.", "..##"), "=": ("....", "####", "....", "####", "...."), ">": ("##..", ".##.", "..##", ".##.", "##..")}


def pixels(u, v):
    """The display: three lines of marks that everybody has met who ever merged two versions. Returns brightness and colour of the lamps."""
    cols, rows = 26, 17
    a = 2 * SCREEN[0] / cols
    i, k = np.floor((u + SCREEN[0]) / a).astype(int), np.floor((SCREEN[2] - v) / a + (rows - 2 * SCREEN[2] / a) / 2).astype(int)
    grid, tone = np.zeros((rows, cols)), np.zeros((rows, cols, 3))
    for r, (ch, colour) in enumerate((("<", MINT), ("=", "#F6F7FA"), (">", "#FF6A7A"))):
        for n in range(5):
            for y, row in enumerate(ICON[ch]):
                for x, m in enumerate(row):
                    yy, xx = 6 * r + y, 1 + n * 5 + x
                    if m == "#" and yy < rows:
                        grid[yy, xx] = 1
                        tone[yy, xx] = lin(colour)
    ok = (i >= 0) & (i < cols) & (k >= 0) & (k < rows)
    i, k = np.clip(i, 0, cols - 1), np.clip(k, 0, rows - 1)
    fu, fv = (u + SCREEN[0]) / a % 1 - 0.5, ((SCREEN[2] - v) / a + (rows - 2 * SCREEN[2] / a) / 2) % 1 - 0.5
    return grid[k, i] * ok, tone[k, i], (np.maximum(np.abs(fu), np.abs(fv)) - 0.44) * a


def paint_pack(px, c):
    q = local(px.p)
    n = np.stack([px.n[:, 0], px.n @ OUT, px.n @ UP], 1)
    x, y, z = q.T
    W_, D_, H_ = HALF
    sw, sz, sh = SCREEN
    out = n[:, 1] > 0.35
    px.base("#2A2E42", 0.42).vary(0.04, 10)
    k = P.cells(px.p, 700, 3)[0]
    px.h += 0.00010 * (0.5 - np.clip(k, 0, 1))
    # Indigo edge plate, mint line around it.
    s = np.maximum(np.abs(x) - W_ + 0.024, np.abs(z) - H_ + 0.024)
    px.lay(px.on(np.abs(s) - 0.0024) * (y > D_ - 0.004), MINT, 0.35)
    px.lay((y < 0.021) * 1.0, "#1D2030", 0.55)
    px.lay(px.on(np.abs(y - 0.022) - 0.0024), "#0B0C12", 0.6)
    # Display.
    r = np.maximum(np.abs(x) - sw, np.abs(z - sz) - sh)
    scr = out & (y < D_ + 0.0068) & (r < 0.002)
    px.h[scr] = px.h[scr].mean() if scr.any() else 0
    px.lay(scr * 1.0, "#07080C", 0.24)
    on, tone, e = pixels(x, z - sz)
    px.lay(px.on(e) * scr * 0.30, "#1B1E2A", 0.24)
    px.lay(px.on(e) * scr * on, tone, 0.34)
    px.lay(px.on(np.abs(r) - 0.0022) * out, "#11131C", 0.3)
    # Pocket with its zip, stickers.
    p = np.maximum(np.abs(x) - 0.114, np.abs(z + 0.105) - 0.064)
    zp = np.abs(z + 0.060)
    m = px.on(np.maximum(zp - 0.0030, np.abs(x) - 0.100)) * (y > D_ + 0.008)
    px.lay(m, "#9AA0B4", 0.35, 0.8)
    px.col *= (1 - 0.4 * m * (np.sin(x * 2 * np.pi / 0.0044) < 0))[:, None]
    f = out & (y > D_ + 0.014)
    sticker(px, x + 0.066, z + 0.112, f, "flake")
    sticker(px, x + 0.008, z + 0.118, f, "null")
    px.lay(px.on(np.abs(np.abs(z) - 0.150) - 0.011) * px.on(np.abs(y - 0.020) - 0.013) * (np.abs(x) > W_ - 0.002), "#8F95A8", 0.32, 0.85)
    px.lay((z > H_ + 0.008) * (np.abs(x) < 0.06) * (y > 0.02) * 1.0, "#14161F", 0.6)
    px.lay(smoothstep(0.4, 0.15, px.ao) * 0.6, "#08090D", 0.7)
    px.edges("#5A607A", 0.40, 0.0008).grit(0.03)


def sticker(px, u, v, where, kind):
    """Our own stickers: a snow crystal, NULL, a beetle, a heart of pixels, 404."""
    if kind == "flake":
        d = np.hypot(u, v) - 0.0250
        px.lay(px.on(d) * where, WHITE, 0.35, lift=0.0003).lay(px.on(d + 0.0022) * where, INDIGO, 0.35)
        px.lay(px.on(P.snowflake(u, v, 0.0190, 0.15)) * where, WHITE, 0.35)
    elif kind == "null":
        d = np.maximum(np.maximum(np.abs(u) - 0.0265, np.abs(v) - 0.0110), (np.abs(u) + np.abs(v) - 0.0340) * 0.7)
        px.lay(px.on(d) * where, WHITE, 0.35, lift=0.0003).lay(px.on(d + 0.0016) * where, "#FFD23F", 0.35)
        px.lay(px.on(P.text(u, v, "NULL", 0.0135, 0.0085, 0.42, 0.24)) * where, NIGHT, 0.4)
    elif kind == "404":
        d = np.maximum(np.maximum(np.abs(u) - 0.0290, np.abs(v) - 0.0150), (np.abs(u) + np.abs(v) - 0.0400) * 0.7)
        px.lay(px.on(d) * where, WHITE, 0.35, lift=0.0003).lay(px.on(d + 0.0018) * where, "#FF6A7A", 0.35)
        px.lay(px.on(P.text(u, v, "404", 0.0185, 0.0125, 0.42, 0.24)) * where, WHITE, 0.4)
    elif kind == "bug":
        legs = np.minimum.reduce([P.strokes(np.abs(u), v, [[(0.006, a), (0.0165, a + b)]], 0.0010, False) for a, b in ((0.006, 0.006), (0.0, 0.0), (-0.006, -0.006))])
        body = np.minimum(np.hypot(u / 0.0095, v / 0.0135) - 1, np.hypot(u / 0.0062, (v - 0.0145) / 0.0052) - 1) * 0.009
        px.lay(px.on(np.minimum(legs, body) - 0.0024) * where, WHITE, 0.35, lift=0.0003)
        px.lay(px.on(np.minimum(legs, body)) * where, "#D6337C", 0.35)
        px.lay(px.on(np.maximum(np.abs(u) - 0.0007, v - 0.009)) * px.on(body) * where, NIGHT, 0.4)
        px.lay(px.on(np.hypot(np.abs(u) - 0.0045, np.abs(v + 0.001) - 0.0045) - 0.0016) * where, NIGHT, 0.4)
    elif kind == "heart":
        a = 0.0042
        rows = (".##.##.", "#######", "#######", ".#####.", "..###..", "...#...")
        i, k = np.floor(u / a + 3.5).astype(int), np.floor(3.0 - v / a).astype(int)
        g = np.array([[ch == "#" for ch in r] for r in rows])
        ok = (i >= 0) & (i < 7) & (k >= 0) & (k < 6)
        m = g[np.clip(k, 0, 5), np.clip(i, 0, 6)] & ok
        px.lay(px.on(np.maximum(np.abs(u) - 0.0195, np.abs(v) - 0.0175)) * where, "#14161F", 0.35, lift=0.0003)
        px.lay(m * where * 1.0, "#FF6A7A", 0.35)


def paint_laptop(px, c):
    q = local(px.p)
    x, y, z = q.T
    px.base("#C9CDD6", 0.32, 0.55).vary(0.02, 9)
    out = (px.n @ OUT) > 0.5
    px.groove(y + 0.006, 0.0016, 0.0006, 0.5)
    v = z - HALF[2] - 0.050
    sticker(px, x - 0.092, v - 0.004, out, "404")
    sticker(px, x - 0.030, v + 0.004, out, "bug")
    sticker(px, x + 0.032, v - 0.008, out, "heart")
    sticker(px, x + 0.094, v + 0.002, out, "null")
    px.grit(0.015)


def paint_held(px, c, at, screen=None, **_):
    from kit import props
    props.paint_prop_laptop(px, c, at, screen)
    q, n = props.local(px, at)
    s, up, nn = (np.asarray(v) for v in screen)
    u, v = -q[:, 1], (q - s) @ up                                                                  # u to the right for whoever looks at the lid
    back = (np.abs((q - s) @ nn) < 0.006) & (v > -0.1095) & (n @ nn > 0.6)
    px.lay(((q[:, 2] < -0.0985) & (np.abs(q[:, 1]) < 0.1125) & (v < -0.1078) & (q[:, 0] < 0.0085)) * 1.0, "#16181F", 0.45, 0.3)              # hinge
    d = np.maximum(np.maximum(np.abs(u - 0.098) - 0.0360, np.abs(v - 0.062) - 0.0150), (np.abs(u - 0.098) + np.abs(v - 0.062) - 0.0470) * 0.7)
    px.lay(px.on(d) * back, WHITE, 0.35, 0.0, lift=0.0003).lay(px.on(d + 0.0018) * back, "#FF6A7A", 0.35, 0.0)
    px.lay(px.on(P.text(u - 0.098, v - 0.062, "0 BUGS", 0.0145, 0.0078, 0.42, 0.24)) * back, WHITE, 0.4, 0.0)
    sticker(px, u + 0.108, v - 0.056, back, "bug")
    px.lay(px.on(P.strokes(u + 0.095, v + 0.060, [[(-0.0085, 0.0075), (-0.0005, 0.0), (-0.0085, -0.0075)], [(0.0020, -0.0078), (0.0110, -0.0078)]], 0.0017, False)) * back, NIGHT, 0.4, 0.0)


def paint_duck(px, c):
    q = local(px.p) - DUCK
    x, y, z = q.T
    px.base("#FFC61A", 0.30).vary(0.03, 30)
    px.lay(px.on((0.0292 - x) * 1.0) * (z > 0.018), "#F2701C", 0.32)
    eye = np.hypot(x - 0.0235, z - 0.0350) - 0.0034
    f = np.abs(y) > 0.006
    px.lay(px.on(eye - 0.0012) * f, "#FFFFFF", 0.25).lay(px.on(eye) * f, "#0A0A0C", 0.15)
    px.lay(px.on(np.hypot(x - 0.0246, z - 0.0362) - 0.0010) * f, "#FFFFFF", 0.2)


def paint_phones(px, c, center=(0, 0, 0)):
    y0, z0, top = center
    x, y, z = px.q.T
    u, v = y - y0, z - z0
    tilt, r = x + 0.10 * v, np.hypot(u / 0.0415, v / 0.0490)
    cup = z < z0 + 0.056
    px.base("#ECEEF2", 0.30).vary(0.02, 14)
    px.lay(cup * px.on(tilt - 0.1085), "#1A1C26", 0.62)                                            # ear cushion
    px.groove(np.where(cup, tilt - 0.1125, 1), 0.0022, 0.0010, 0.5)
    face = cup & (tilt > 0.1335)
    px.lay(face * px.on((r - 0.60) * 0.045), INDIGO, 0.30)
    ring = np.abs(r - 0.70) * 0.045 - 0.0042
    px.lay(cup * (tilt > 0.1315) * px.on(ring), MINT, 0.25)
    px.lay(face * px.on(np.minimum(P.strokes(-np.sign(px.p[:, 0]) * -u, v, [[(-0.010, 0.011), (0.003, 0.0), (-0.010, -0.011)]], 0.0021, False), np.maximum(np.abs(-np.sign(px.p[:, 0]) * -u - 0.010) - 0.0042, np.abs(v + 0.0105) - 0.0018))), WHITE, 0.3)
    under = (px.n @ np.array([0, 0, 1.0]) < -0.05) & (z > z0 + 0.085)
    px.lay(under * 1.0, "#1A1C26", 0.7)
    px.groove(np.where(z > z0 + 0.05, z - z0 - 0.088, 1), 0.0022, 0.0009, 0.5)
    px.lay(px.on(np.abs(z - z0 - 0.073) - 0.0055) * (z > z0 + 0.05), "#9AA0AE", 0.28, 0.85)
    px.lay(smoothstep(0.35, 0.12, px.ao) * 0.5, "#0C0D12", 0.7)
    px.edges("#FFFFFF", 0.25, 0.0007)


def paint_silver(px, c, **o):
    """Dark hair with whole strands of silver from root to tip, most of them at the parting and the temples."""
    P.locks(px, c, **o)
    x, y, z = px.p.T
    y0, top = c.marks["ear_r"][1] - 0.010, c.face["crown"][2]
    a = np.arctan2(x - 0.028 * smoothstep(top - 0.05, top, z), y - y0)                                            # hair falls down along lines of equal angle
    r = lambda k, up: np.stack([np.cos(a) * k, np.sin(a) * k, z * up], 1)
    fine, broad = P.noise(r(0.10, 0.10), 230, 2, 0.6, 23), P.noise(r(0.10, 0.12), 60, 2, 0.6, 29)
    spot = lambda at, w: np.exp(-(((a - at + np.pi) % (2 * np.pi) - np.pi) / w) ** 2)
    where = 0.95 * spot(0.42, 0.16) + 0.75 * spot(-1.15, 0.20) + 0.60 * spot(1.45, 0.18) + 0.45 * spot(2.75, 0.14) + 0.35 * spot(-2.45, 0.20)
    m = smoothstep(0.62, 0.95, where + 0.55 * fine + 0.45 * broad) * smoothstep(-0.05, 0.10, c.face["menton"][2] + 0.30 - z + 0.03 * fine)
    px.lay(np.clip(m, 0, 1) * 0.85, lin(SILVER) * (0.62 + 0.42 * np.clip(fine, -1, 1))[:, None], 0.36)


def paint_joggers(px, c, **o):
    P.trousers(px, c, **o)
    q = px.q
    L = np.asarray(o["line"])[::-1]
    m = q[:, :2] - np.stack([np.interp(q[:, 2], L[:, 2], L[:, k]) for k in (0, 1)], 1)
    th, r = np.arctan2(m[:, 0], m[:, 1]), np.hypot(m[:, 0], m[:, 1])
    s = np.abs(th - np.pi / 2) * r
    up = px.on(o["floor"] + 0.048 - q[:, 2])
    px.lay(px.on(s - 0.0085) * up, MINT, 0.62, lift=0.0005)
    px.groove(np.where(q[:, 2] > o["floor"] + 0.048, np.abs(s - 0.0095), 1), 0.0018, 0.0006, 0.3)
    k = 1 - up
    P.ribs(px, k, th * 0.052, 0.0052)
    px.groove(q[:, 2] - o["floor"] - 0.048, 0.0028, 0.0010, 0.45)
    px.edges(lin(NIGHT) * 2.4 + 0.01, 0.35, 0.0012)


def paint_kicks(px, c, form=None, **o):
    P.shoe(px, c, form=form, **{**o, "upper": "#F4F5F7", "sole": "#F6F6F4", "lace": MINT, "material": "canvas", "rough": 0.7, "tread": INDIGO})
    fo, A = c.foot_frame()
    a, f, u = ((px.p - fo) @ A.T).T
    n = px.n @ A.T
    k = form
    side = np.abs(n[:, 0]) > 0.35
    up = u > k["ledge"] + 0.001
    x0, x1, b = k["x0"], k["x1"], k["bend"]
    # Panels: heel, a swept band on the side, toe guard.
    heel = f - x0 - 0.050 - 0.55 * (u - k["ledge"])
    px.lay(px.on(heel) * up, INDIGO, 0.6, lift=0.0010)
    band = np.abs((f - b + 0.055) * 0.62 + (u - k["ledge"] - 0.030) * 0.80) - 0.0105
    px.lay(px.on(band) * up * side, INDIGO, 0.55, lift=0.0010)
    px.stitches(np.where(up & side, band + 0.003, 1), f + u, color="#AAB2FF")
    toe = b + 0.036 - f - 5 * a ** 2
    px.lay(px.on(np.maximum(toe, u - k["ledge"] - 0.022)) * up, "#DADDE6", 0.6, lift=0.0009)
    px.lay(px.on(np.maximum(np.abs(a) - 0.0085, np.abs(f - x0 - 0.004) - 0.016)) * (u > k["ledge"] + 0.030), MINT, 0.5, lift=0.0012)
    m = u <= k["ledge"]
    # Sole in two layers with a wedge of colour and cut grooves.
    w = np.interp(f, [x0, b, x1], [0.026, 0.014, 0.008])
    px.lay(px.on(np.abs(u - w) - 0.0016) * m, MINT, 0.5)
    px.groove(np.where(m & side & (u < w), np.abs(((f + 0.004) / 0.014) % 1 - 0.5) * 0.014, 1), 0.0022, 0.0010, 0.4)
    px.lay(px.on(np.maximum(f - x0 - 0.075, w - u)) * m * 0.9, INDIGO, 0.5)
    px.lay(smoothstep(0.35, 0.1, px.ao) * 0.35, "#4A4C58", 0.8)
