"""Primary Source: a long cable-knit cardigan over blouse and corduroy skirt, a very long striped scarf with one end trailing behind, round reading glasses,
locs with a knot on top, and a satchel that no longer closes because of all the books. The megaphone hangs on it for when reading is not enough."""
import numpy as np

from kit import hair as K
from kit import paint as P
from kit import wear as W
from kit.geo import catmull, join, loft, smoothstep, tube
from kit.paint import cells, lin, noise
from kit.sdf import V, billow, box, charts, ell, folded, path, push, smax, smin, solid, tidy

from .khoury import arm_at, face_dirs, garment, hang, on_forearm, planks, ride, rods, sleeve_end, stocking, swing

GREEN, CREAM, RUST, WOOD, LEATHER, BRASS = "#2B6340", "#F0E6D2", "#C05A2B", "#B27B45", "#87522C", "#C9A04A"
SKIN, LOCS, SUNNY = "#603E2B", "#271C16", "#7A5540"
HEM, ARM, SKIRT, WAIST = 0.672, 1.90, 0.458, 1.098
NECK = dict(rx=0.092, ry=0.082, y0=0.004, base=1.468, slope=0.42, flare=0.9)
POCKET = [(0.132, 0.748), (0.222, 0.748), (0.230, 0.760), (0.232, 0.900), (0.132, 0.900)]
KNOBS = (1.295, 1.150, 1.005, 0.860)                                         # heights of the wooden buttons
FALL = np.linspace(1.10, 0.66, 5)                                            # heights of the four loose joints in the long end of the scarf
unit = lambda a: np.asarray(a, float) / np.linalg.norm(a)
gap = lambda z: np.interp(z, [0.672, 0.70, 0.76, 0.90, 1.10, 1.26, 1.36, 1.50], [0.128, 0.112, 0.094, 0.082, 0.078, 0.078, 0.082, 0.100])       # half the opening in front

# The satchel: across (towards her right), away from the body, up.
_n = unit((-0.36, -0.93, 0.0))
FRAME = np.array([[-_n[1], _n[0], 0], _n, [0, 0, 1.0]])
_c, _s = np.cos(np.radians(-4)), np.sin(np.radians(-4))
FRAME = np.array([[_c, 0, _s], [0, 1, 0], [-_s, 0, _c]]) @ FRAME
BAG = np.array([-0.146, -0.262, 0.900])
into = lambda p: ((np.asarray(p) - BAG) @ FRAME.T).astype(np.float32)
world = lambda q: BAG + np.asarray(q, float) @ FRAME


def lifted(fn, p, room, rounds=5):
    """Moves points out of a shape until they keep the distance room."""
    p = np.asarray(p, np.float32).copy()
    for _ in range(rounds):
        e = fn(p)
        g = np.stack([fn(p + o) - e for o in (np.eye(3) * 0.003).astype(np.float32)], 1) / 0.003
        p = p + g / np.maximum(np.linalg.norm(g, axis=1), 1e-3)[:, None] * np.maximum(room - e, 0)[:, None]
    return p


def fixed(g, joints):
    """The same weights everywhere: a thing that hangs on several joints without bending."""
    from rig import J
    w = np.zeros((len(g.v), 44))
    for k, a in joints.items():
        w[:, J[k]] = a
    g.at["W"] = w
    return g


def build(H):
    from kit import ops
    from kit.part import Part
    j = H.j
    sh, el, wr = (j[k].astype(np.float32) for k in ("upperarm_r", "forearm_r", "hand_r"))
    fore = wr - el
    head = H.head(2300, chest=0.030, scalp=0.10, density=2.0, tone=SKIN, brows="#120C09", brow=1.95, hair="#1E1510", hairline=0.044, age=0.10, blush=0.8, lips="#74302A")
    hands = H.hand(660, wrist=1.50, tone=SKIN)                                                     # one can look into the wide sleeves
    head.paint, hands.paint = "face", "hands"
    parts = [head, H.eyes(iris=lin("#3A2114")), H.lashes(0.0036), H.teeth(), hands]
    parts += spectacles(H)

    # ---- blouse with a collar
    blouse, inner = W.shirt_front(H, ease=0.006, half=0.106, low=1.050, high=1.522, tris=300, paint="blouse")
    parts += [blouse, W.collar(H, inner, high=1.522, depth=0.036, point=0.064, gap=0.005, spread=0.60, tris=290, color="#F7F1E4", rough=0.72)]

    W.hollow(head, *parts[-2:], reach=0.022)

    # ---- cardigan
    line = [sh + V(-0.035, 0, 0.004), sh + V(0.018, -0.002, -0.026), el + V(0, -0.002, 0), el + fore * 0.42, el + fore * 0.665, el + fore * 0.700, el + fore * 0.93]
    radii = [0.068, 0.085, 0.079, 0.075, 0.0715, 0.0805, 0.0780]
    cocoon = ((0.672, 0.238, 0.186, 0.202), (0.74, 0.253, 0.197, 0.212), (0.88, 0.270, 0.208, 0.222), (1.02, 0.264, 0.216, 0.210), (1.16, 0.240, 0.219, 0.172), (1.32, 0.210, 0.209, 0.138), (1.42, 0.190, 0.150, 0.118))

    def outer(q):
        d = H.dist(q, 14) - 0.019
        d = smin(d, path(q, line, radii, 0.012), 0.035)
        return smin(d, np.maximum(hang(q, cocoon, ((5, 0.005, 0.7, 4), (3, 0.004, 0.2, -5))), q[:, 2] - 1.36), 0.045)
    edge = lambda q: np.maximum(np.maximum(q[:, 0] - gap(q[:, 2]) - 0.043, gap(q[:, 2]) - q[:, 0] - 0.001), np.maximum(np.maximum(HEM + 0.002 - q[:, 2], q[:, 2] - 1.440), 0.01 - q[:, 1]))
    pouch = lambda q: np.maximum(W.poly(q[:, 0], q[:, 2], POCKET), 0.030 - q[:, 1])                # only what lies on the cloth, no wall inside the body

    def sling(p):
        """The strap of the satchel: over the right shoulder, in front down to the left hip, behind down to the near end of the bag."""
        x, y, z = p.T
        front = np.maximum(np.abs(x - np.interp(z, [0.985, 1.53], [-0.264, 0.108])) * 0.83 - 0.0165, np.maximum(-0.001 - y, 0.968 - z))
        side = np.maximum(np.abs(z - 0.985) - 0.0165, np.maximum(np.maximum(y - 0.001, x + 0.16), -0.180 - y))
        back = np.maximum(np.abs(x - np.interp(z, [0.985, 1.53], [-0.006, 0.108])) * 0.98 - 0.0165, np.maximum(y, 0.985 - z))
        return np.maximum(np.minimum(np.minimum(front, side), back), z - 1.545)              # further up the scarf lies on it
    calm = lambda p: smoothstep(0.022, 0.004, np.minimum(np.minimum(edge(folded(p)), pouch(folded(p))), sling(p)))
    cuts = [lambda q: q[:, 2] - HEM, lambda q: W.neck_ring(q, **NECK), sleeve_end(H, ARM), lambda q: np.maximum(q[:, 0] - gap(q[:, 2]), -q[:, 1])]
    coat = garment(H, "cardigan", outer, cuts, (-0.60, -0.28, HEM - 0.03), (0.60, 0.28, 1.65), 2400, folds=(0.0075, 0.0120), split=True, wr=dict(at=0.95, spread=0.45, rings=17, calm=calm, wide=1.4, tall=2.2), paint="cardigan", density=1.05)
    swing(on_forearm(coat.low), H, 0.97, 0.58)
    parts.append(coat)
    parts.append(ride(W.plate(outer, edge, (-0.20, 0.0, HEM - 0.02), (0.20, 0.28, 1.47), name="band", tris=420, height=0.0105, edge=0.006, step=0.0030, H=H, paint="band"), coat))
    parts.append(ride(W.plate(outer, pouch, (-0.26, 0.0, 0.72), (0.26, 0.28, 0.93), name="pockets", tris=190, height=0.0105, edge=0.007, H=H, paint="pocket"), coat))
    parts.append(ride(W.buttons(outer, H, [(-float(gap(z)) - 0.0215, z) for z in KNOBS], radius=0.0165, lift=0.0110, thick=0.0050, paint="knob"), coat))
    parts[-1].density = 1.4
    parts.append(ride(W.plate(outer, sling, (-0.32, -0.27, 0.94), (0.18, 0.28, 1.565), name="sling", tris=390, height=0.0095, edge=0.005, step=0.0034, fold=False, H=H, paint="sling"), coat))

    # ---- skirt, tights, boots
    bell = ((SKIRT, 0.228, 0.174, 0.186), (0.62, 0.223, 0.168, 0.181), (0.80, 0.217, 0.160, 0.174), (0.95, 0.2145, 0.158, 0.170), (1.04, 0.200, 0.187, 0.132), (WAIST, 0.188, 0.200, 0.100))
    cloth = lambda q: smin(H.dist(q, 16) - 0.010, hang(q, bell, ((7, 0.0135, 0.3, 0), (4, 0.0080, 1.1, 0))), 0.03)
    g = W.shell(cloth, (-0.30, -0.24, SKIRT - 0.03), (0.30, 0.27, WAIST + 0.02), 0.0048, [lambda q: q[:, 2] - SKIRT, lambda q: WAIST - q[:, 2], lambda q: np.maximum(1.045 - q[:, 2], q[:, 1] - 0.02)])      # closed far up behind, because in the fall one looks into the skirt
    x, y, z = g.v.T
    a = np.arctan2(x, y - 0.008)
    h = billow(np.stack([np.sin(a) * 3.2, np.cos(a) * 3.2, z * 1.6], 1), 12) * 0.0100 + billow(np.stack([x * 9 + z * 5, y * 6, z * 11 - np.abs(x) * 8], 1), 17) * 0.0035
    push(g, h * smoothstep(WAIST - 0.03, WAIST - 0.10, z)).smooth(1, 0.5)
    low = ops.decimate(g, 1010, np.maximum(0.42, 0.9 * smoothstep(0.022, 0.006, np.minimum(np.abs(g.v[:, 2] - SKIRT), np.abs(g.v[:, 2] - WAIST)))), factor=0.3)
    n = face_dirs(low)
    tidy(low, (n[:, 1] > 0).astype(int), 0.02)
    swing(low, H, 0.97, 0.58)
    from rig import J
    lx, ly, lz = low.v.T
    k = smoothstep(0.58, SKIRT, lz) * (0.42 - 0.12 * smoothstep(0.06, -0.06, ly))                    # the hem falls over knee and calf when the knee bends
    m = 0.25 * np.exp(-(lx / 0.05) ** 2) * smoothstep(0.0, 0.1, ly) * smoothstep(0.80, 0.50, lz)     # in front the middle stays lower, or it comes out above the back in the fall
    w = low.at["W"]
    for s in "rl":
        t = w[:, J["thigh_" + s]].copy()
        w[:, J["thigh_" + s]] -= t * (k + m)
        w[:, J["shin_" + s]] += t * k
        w[:, J["hips"]] += t * m
    parts.append(Part("skirt", low, g, front=0.014, back=0.016, paint="skirt"))
    parts.append(stocking(H, 0.170, 0.640, ease=0.003, tris=190, name="tights", box_=((0.012, -0.20), (0.32, 0.20)), paint="tights", density=0.8))
    parts.append(W.shoes(H, "boot", tris=580, paint="boots", density=1.1, wide=0.010))
    o, A = H.foot_frame()
    top = parts[-1].opts["form"]["rim"]                                       # thick socks, folded over the edge of the boots
    ring = [(top - 0.036, 0.0605), (top - 0.031, 0.0650), (top - 0.004, 0.0660), (top + 0.012, 0.0625), (top + 0.018, 0.0560), (top + 0.010, 0.0470)]
    w = np.linspace(0, 2 * np.pi, 11, endpoint=False)
    g = loft([o + np.stack([np.cos(w) * k * 0.97, np.sin(w) * k - 0.0055, 0 * w + z], 1) @ A for z, k in ring], True)
    parts.append(Part("cuffs", W.rigid(outward(g, np.array([o + np.array([0, -0.0055, z]) @ A for z, _ in ring[:5]])), "shin_r"), None, paint="cuffs", density=0.9, mirror=True, at=[o.tolist(), A.tolist(), top]))

    loop, wall = scarf(H, outer, inner)
    parts += loop + satchel(H) + hair(H, wall)
    g2 = lambda p: np.stack([p[:, 0], p[:, 2], -p[:, 1]], 1)                 # blender to game axes
    fall = np.array([[0.085, y, z] for y, z in zip(np.interp(FALL, wall.way[::-1, 2], wall.way[::-1, 1]), FALL)])
    # No gravity: whoever leans forward would have the scarf hanging through the body (a third of it while running, half while falling).
    return parts, {"bind": {"tail": g2(fall)}, "anim": {"tail": {"stiffness": 80, "damping": 7, "length": 0.26, "limit": 0.5, "gravity": 0}}}


# ---------------------------------------------------------------- scarf

def outward(g, way):
    """Faces of a sweep look away from its middle line."""
    n, _ = g.face_normals()
    c = g.centers()
    k = np.linalg.norm(c[:, None] - way[None], axis=2).argmin(1)
    return g.flipped() if ((c - way[k]) * n).sum() < 0 else g


def ribbon(way, wide, thick, across=(1, 0, 0), fringe=0.055, seed=1, waves=0.0035):
    """A flat knitted band along a line, with tassels at its lower end. Its v coordinate runs along the band."""
    rng = np.random.default_rng(seed)
    t = np.gradient(way, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    a = np.broadcast_to(np.asarray(across, float), way.shape)
    a = a - t * (t * a).sum(1)[:, None]
    a /= np.linalg.norm(a, axis=1)[:, None]
    n = np.cross(a, t)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))])
    rings = []
    for i in range(len(way)):
        w = wide * (0.80 + 0.20 * min(1.0, s[i] / 0.12)) * (1 + 0.08 * np.sin(s[i] * 19 + seed))
        r = [(-1, 0), (-0.90, 0.9), (-0.32, 1), (0.32, 1), (0.90, 0.9), (1, 0), (0.90, -0.9), (0, -1), (-0.90, -0.9)]
        rings.append([way[i] + a[i] * b * w / 2 + n[i] * (h * thick / 2 + waves * np.cos(b * 3.6 + s[i] * 17 + seed)) for b, h in r])
    out = [outward(loft(rings, True, True, True), way)]
    e, d = way[-1], t[-1]
    for i, b in enumerate(np.linspace(-0.88, 0.88, 7)):
        p = e + a[-1] * b * wide / 2 - d * 0.004
        m = d + a[-1] * rng.normal(0, 0.10) + n[-1] * rng.normal(0, 0.12)
        l = fringe * (0.85 + 0.3 * rng.random())
        q = np.array([p, p + m * l * 0.22, p + m * l])
        out.append(outward(tube(q, [0.0034, 0.0066, 0.0040], 3, up=n[-1]), q))
        out[-1].fa["panel"][:] = i + 5
    return join(out)


class Wall:
    """What the locs lie on, and the middle line of the long end."""


def scarf(H, outer, inner):
    from kit import ops
    from kit.part import Part
    from rig import J
    base = lambda p: np.minimum(np.minimum(outer(folded(p)) + 0.02 * smoothstep(0.10, 0.06, np.abs(p[:, 0])) * (p[:, 1] > 0), inner(folded(p)) - 0.004), H.dist(folded(p), 3))
    ring = np.array([(0.0, -0.092, 1.552), (0.074, -0.066, 1.556), (0.118, 0.006, 1.545), (0.112, 0.090, 1.480), (0.066, 0.155, 1.410), (0.004, 0.178, 1.378), (-0.062, 0.158, 1.404), (-0.110, 0.092, 1.474), (-0.118, 0.006, 1.545), (-0.074, -0.066, 1.556)])
    ring = lifted(base, ring, 0.030)
    line = np.asarray(catmull(ring, 44, closed=True), float)
    rad = 0.0350 + 0.0045 * np.sin(np.arange(len(line)) / len(line) * 6 * np.pi + 1)
    pts, r = np.concatenate([line, line[:1]]), np.concatenate([rad, rad[:1]])

    def torus(p):
        return path(np.asarray(p, np.float32), pts, r, 0.004)
    g = solid(torus, line.min(0) - 0.055, line.max(0) + 0.055, 0.0042, 1)
    k = np.linalg.norm(g.v[:, None] - line[None], axis=2).argmin(1)
    t = np.gradient(np.concatenate([line[-2:], line, line[:2]]), axis=0)[2:-2]
    t /= np.linalg.norm(t, axis=1)[:, None]
    out = np.cross(t, np.cross(line - line.mean(0), t))                      # radial directions of the bundle
    out /= np.linalg.norm(out, axis=1)[:, None]
    d = g.v - line[k]
    a = np.arctan2((d * np.cross(t, out)[k]).sum(1), (d * out[k]).sum(1))
    s = k / len(line)
    push(g, 0.0052 * np.cos(a * 5 + 7 * np.sin(s * 4 * np.pi) + 2.0) + 0.0028 * np.cos(a * 9 - 40 * s) + 0.0060 * billow(g.v * 14, 6)).smooth(1, 0.5)
    g = g.take(base(g.centers().astype(np.float32)) > 0.0015)
    low = ops.decimate(g, 740)
    c = low.centers()
    n = face_dirs(low)
    back = (c[:, 1] < 0.03).astype(int)
    tidy(low, back + 2 * (n[:, 2] < 0.1), 0.03)
    W.blend(low, [(1.36, "chest"), (1.49, "chest"), (1.575, "neck")])
    parts = [Part("scarf", low, g, paint="scarf", front=0.012, back=0.014, line=line.tolist())]

    # The short end in front, tucked behind the loop.
    z = np.linspace(1.400, 1.060, 11)
    way = np.array([W.onto(lambda q: np.minimum(outer(q) + 0.05 * (q[:, 0] < gap(q[:, 2])), inner(q)), 0.032 + 0.006 * np.sin((1.4 - k) * 12), k, lift=0.0145) for k in z])
    way[:, 1] = np.maximum(way[:, 1], np.interp(z, [1.06, 1.30, 1.40], [0.205, 0.2140, 0.170]))
    f = ribbon(way, 0.078, 0.0125, seed=3)
    parts.append(Part("scarf_end", H.weigh(f, 14, 2), None, paint="ribbon", density=0.95))

    # The long one over the right shoulder and down the back.
    z = np.concatenate([[1.560, 1.545, 1.505, 1.455], np.linspace(1.40, 1.23, 4), np.linspace(1.19, 1.01, 7), np.linspace(0.955, FALL[-1], 6)])      # close together where it leaves the back
    way = np.array([[0.080 + 0.012 * smoothstep(1.5, 1.2, k) * np.sin((1.42 - k) * 8.0), -0.10, k] for k in z])
    for i, k in enumerate(z):
        if k < 1.52:
            way[i] = W.onto(outer, way[i, 0], max(k, HEM + 0.01), front=False, lift=0.0150) * [1, 1, 0] + [0, 0, k]
    way[:4, 1] = [-0.050, -0.098, -0.132, -0.146]
    way[:, 1] = np.minimum(way[:, 1], np.interp(z, [0.66, 0.90, 1.10, 1.25, 1.40, 1.46, 1.56], [-0.243, -0.247, -0.226, -0.190, -0.160, -0.146, -0.05]))
    w = 0.24 * np.sin((1.40 - z) * 9.0) * smoothstep(1.45, 1.25, z)                # it turns a little on its way down
    f = ribbon(way, 0.094, 0.0130, np.stack([np.cos(w), np.sin(w), 0 * w], 1), seed=8, fringe=0.065)
    H.weigh(f, 12, 2)
    x = (FALL[0] - f.v[:, 2]) / (FALL[0] - FALL[1])
    w = np.zeros((len(f.v), 44))
    i = np.clip(x - 0.5, 0, 3)
    for q in range(4):
        w[:, J[f"tail{q + 1}"]] = np.clip(1 - np.abs(i - q), 0, 1)
    m = smoothstep(-0.95, 0.25, x)[:, None]
    f.at["W"] = f.at["W"] * (1 - m) + w * m
    parts.append(Part("scarf_tail", f, None, paint="ribbon", density=1.0))
    wall = Wall()
    wall.way = way
    line_ = lambda p: np.linalg.norm((np.asarray(p)[:, None] - way[None, :12]) * [0.42, 1, 0.6], axis=2).min(1) - 0.012
    wall.d = lambda p: np.minimum(np.minimum(outer(folded(p)), torus(p) - 0.004), np.minimum(H.dist(folded(p), 4), line_(p))).astype(np.float32)
    return parts, wall


# ---------------------------------------------------------------- satchel

BOOKS = [((-0.044, -0.022, 0.124), (0.084, 0.046, 0.0110), 3.0, "#2B6F7A"), ((0.034, 0.002, 0.116), (0.092, 0.041, 0.0130), -2.5, "#D9A02E"), ((-0.022, 0.026, 0.124), (0.076, 0.050, 0.0090), 6.0, "#7C2433")]
NOTES = [(0, -0.055, "#FFE066"), (0, -0.030, "#7FD6C2"), (0, 0.020, "#FFE066"), (1, 0.030, "#F59AA8"), (1, 0.062, "#FFE066"), (2, -0.045, "#7FD6C2"), (2, -0.010, "#F7B267"), (2, 0.034, "#FFE066")]


def book_axes(turn):
    t = np.radians(turn)
    return np.array([[np.cos(t), 0, np.sin(t)], [-np.sin(t), 0, np.cos(t)], [0, 1, 0]])


def satchel(H):
    from kit import ops
    from kit.part import Part
    hang_ = {"hips": 0.80, "thigh_l": 0.20}

    def bag(p):
        q = into(p)
        x, y, z = np.abs(q[:, 0]), q[:, 1], q[:, 2]
        s = np.stack([x, y, z], 1)
        d = box(s, (0, 0, -0.002), (0.140, 0.041, 0.102), 0.019)
        d = smin(d, ell(s, (0, 0.004, -0.020), (0.149, 0.062, 0.088)), 0.022)
        d = smax(d, z - 0.100 + 0.35 * x ** 2 / 0.14, 0.005)                                                     # rim, lower at the ends
        d = np.maximum(d, -box(s, (0, 0.000, 0.112), (0.122, 0.030, 0.040), 0.010))                               # it stays open
        pocket = box(s, (0, 0.058, -0.040), (0.094, 0.022, 0.050), 0.013)
        d = smin(d, pocket, 0.004)
        lid = box(s, (0, 0.062, 0.004), (0.098, 0.024, 0.017), 0.008)
        d = np.minimum(d, lid)
        k = np.maximum(np.abs(x - 0.062) - 0.0105, np.abs(z - 0.010) - 0.082)
        d = d - 0.0036 * smoothstep(0.0016, -0.0016, k) * (y > 0.015)                                              # two belts
        b = np.maximum(np.maximum(np.abs(x - 0.062) - 0.0155, np.abs(z + 0.012) - 0.0115), -np.maximum(np.abs(x - 0.062) - 0.0095, np.abs(z + 0.012) - 0.0055))
        d = d - 0.0030 * smoothstep(0.0012, -0.0012, b) * (y > 0.03)                                               # buckles
        return smin(d, box(s, (0.147, 0, 0.066), (0.0085, 0.0165, 0.020), 0.005), 0.003)                          # ears for the strap
    k = world([(x, y, z) for x in (-0.17, 0.17) for y in (-0.08, 0.105) for z in (-0.125, 0.12)])
    g = solid(bag, k.min(0), k.max(0), 0.0032, 1)
    low = ops.decimate(g, 850)
    charts(low, 6, frame=FRAME, least=0.012)
    parts = [Part("satchel", fixed(low, hang_), g, group="cloth", paint="satchel", front=0.007, back=0.009, density=1.15)]
    items, rows = [], []
    for c, h, turn, colour in BOOKS:
        a = book_axes(turn)
        items.append((world([c])[0], h, a @ FRAME))
        rows.append([list(c), list(h), turn, colour])
    for i, x, colour in NOTES:
        c, h, turn, _ = BOOKS[i]
        a = book_axes(turn)
        items.append((world([np.array(c) + a[0] * x + a[1] * (h[1] + 0.006) + a[2] * (0.35 * h[2] if (int(x * 1000) % 2) else -0.3 * h[2])])[0], (0.0070, 0.0105, 0.0007), a @ FRAME))
    parts.append(Part("books", fixed(planks(items), hang_), None, group="hard", paint="books", front=0.0006, back=0.0006, density=1.0, drop=2, rows=rows))
    roll = world([(0.098, -0.012, 0.050), (0.108, -0.014, 0.110), (0.126, -0.018, 0.218), (0.127, -0.018, 0.222), (0.124, -0.0175, 0.205)])
    p = rods([(roll, [0.0130, 0.0132, 0.0138, 0.0118, 0.0060])], "hips", "map", 8, "cloth", "roll", density=0.9, drop=2)
    parts.append(p)
    # Megaphone, clipped to the rim.
    a, b = np.array([0.086, 0.106, 0.022]), np.array([-0.074, 0.122, -0.052])
    t = np.array([0, 0.015, 0.10, 0.24, 0.255, 0.50, 0.80, 0.985, 1.0, 0.985, 0.78, 0.50])
    r = np.array([0.0095, 0.0165, 0.0180, 0.0180, 0.0225, 0.0290, 0.0410, 0.0545, 0.0540, 0.0490, 0.0330, 0.0120])
    horn = (world(a + np.outer(t, b - a)), r)
    up = np.array([0.0, 0.10, 1.0])
    m = lambda s, l: a + (b - a) * s + up * l
    grip = (world(catmull([m(0.16, 0.012), m(0.17, 0.040), m(0.30, 0.050), m(0.48, 0.046), m(0.52, 0.022)], 9)), 0.0052)
    p = rods([horn, grip], "hips", "megaphone", 11, "hard", "megaphone", density=1.0, drop=2, ends=[a.tolist(), b.tolist()])
    parts.append(p)
    for p in parts[-2:]:
        fixed(p.low, hang_)
    return parts


# ---------------------------------------------------------------- hair and glasses

LANES = 38                                                                   # locs side by side around the head


def square(axis):
    """Two directions square to an axis: to the front, to her left."""
    a = unit(np.cross(axis, (1.0, 0, 0)))
    return a, np.cross(axis, a)


def lanes(p, origin, axis):
    """Locs pulled up from the hairline to the knot: place across a lock (-1 to 1), its number, metres along it."""
    d, axis = np.asarray(p, float) - origin, np.asarray(axis, float)
    a, b = square(axis)
    w = np.arctan2(d @ b, d @ a) / (2 * np.pi) * LANES + 0.5
    t = d @ axis
    return (w - np.round(w)) * 2, np.round(w) % LANES, np.arctan2(np.linalg.norm(d - t[:, None] * axis, axis=1), t) * 0.1


def wound(p, knot, axis):
    """The same for the locs that are wound up in the knot."""
    d, axis = np.asarray(p, float) - knot, np.asarray(axis, float)
    a, b = square(axis)
    x, y = d @ a, d @ b
    e, w = np.arctan2(d @ axis * 1.2, np.hypot(x, y)), np.arctan2(y, x)
    s = e / 0.30 + 5 * w / (2 * np.pi)
    return (s - np.round(s)) * 2, np.round(s) % 5, w * 0.052 * np.cos(e)


def rim(H, q):
    """Metres above the hairline: a small peak in the middle, soft bays beside it."""
    x, y = q[:, 0], q[:, 1]
    return K.line(H, q, forehead=0.047) + smoothstep(0.075, 0.105, y) * (0.0035 * np.exp(-(x / 0.012) ** 2) - 0.0070 * np.exp(-((x - 0.040) / 0.016) ** 2))


def spectacles(H):
    """Round reading glasses of thin brass."""
    from kit.part import Part
    r = 0.0262
    e, ear, g = H.marks["eye_r"], H.marks["ear_r"], H.p("glabella")
    c = np.array([max(e[0], r + 0.0085), max(e[1] + H.marks["eye_radius"] + 0.0125, g[1] + 0.004), e[2] - 0.004])
    a = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    u, w = np.cos(a), np.sin(a)
    rims = tube(c + np.stack([u * r, -0.0075 * (u * 0.5 + 0.5) ** 2 + 0.10 * w * r, w * r], 1), 0.0021, 4, up=(0, 1, 0), closed=True, caps=False)
    x, y = c[0] - r, c[1]
    bridge = tube(catmull([(x + 0.001, y, c[2] + 0.004), (x * 0.45, y + 0.0032, c[2] + 0.0078), (-x * 0.45, y + 0.0032, c[2] + 0.0078), (-x - 0.001, y, c[2] + 0.004)], 6), 0.0020, 4, up=(0, 0, 1))
    o = np.array([c[0] + r + 0.001, c[1] - 0.0065, c[2] + 0.006])
    arm = [o + [-0.001, 0.002, 0], o + [0.006, -0.004, 0], [ear[0] - 0.001, ear[1] + 0.045, o[2] + 0.002], [ear[0] + 0.002, ear[1] + 0.008, o[2] + 0.001], [ear[0] + 0.001, ear[1] - 0.012, o[2] - 0.010], [ear[0] - 0.003, ear[1] - 0.020, o[2] - 0.030]]
    temples = tube(catmull(arm, 9), 0.0016, 4, up=(0, 0, 1), flat=1.8)
    for g in (rims, bridge, temples):
        g.fa["panel"] = np.zeros(len(g.f), int)
    k = dict(group="hard", paint="plain", color="#D8A94C", rough=0.27, metal=0.88, density=0.9, drop=2)
    return [Part("rims", W.rigid(rims, "head"), None, mirror=True, **k), Part("bridge", W.rigid(bridge, "head"), None, **k), Part("temples", W.rigid(temples, "head"), None, mirror=True, **k)]


def hair(H, wall):
    """Locs: the upper half is pulled up into a knot, the lower half falls over the scarf. Two of them wear brass."""
    from kit import ops
    from kit.part import Part
    rng = np.random.default_rng(11)
    c, axis, ear = np.asarray(K.center(H), float), unit((0, -0.38, 0.92)), H.marks["ear_r"]
    a, b = square(axis)
    knot = c + axis * 0.147
    shelf = lambda y: np.interp(y, [-0.06, 0.02, 0.075, 0.085], [1.700, 1.706, 1.712, 1.680])                    # above it the hair goes up, below it hangs
    at = dict(origin=c.tolist(), axis=axis.tolist())

    def scalp(p):
        q = folded(p)
        u, n, _ = lanes(p, c, axis)
        k = rim(H, q)
        start = np.clip((k - 0.0045 * u * u) / 0.036, 0, 1) ** 0.8                                                # every lock begins flat on the skin
        high = smoothstep(-0.005, 0.006, q[:, 2] - shelf(q[:, 1]) - 0.010 * (np.sin(n * 12.9898) * 43758.5453 % 1 - 0.5))
        t = 0.0016 + start * (0.0030 + high * (0.0085 + 0.0062 * (np.sqrt(np.clip(1 - u * u, 0, 1)) - 0.60)))
        return smax(np.maximum(H.dist(q, 2) - t, -k), -ell(q, ear + V(0.014, 0.004, 0), (0.030, 0.021, 0.034)), 0.004)
    top = H.p("crown")
    g = solid(scalp, (-0.13, top[1] - 0.17, H.p("menton")[2]), (0.13, top[1] + 0.17, top[2] + 0.05), 0.0028, 1)
    g = g.take(H.dist(folded(g.centers()), 2) > 0.0009)
    low = ops.decimate(g, 600)
    n = low.smooth(1, 0.5, values=low.normals())[np.where(low.f < 0, low.f[:, [2]], low.f)].mean(1)
    tidy(low, np.where(n[:, 2] > 0.6, 2, np.where(n[:, 1] < -0.1, 0, np.where(n[:, 0] > 0, 1, 3))), 0.05)
    parts = [Part("hair", W.rigid(low, "head"), g, group="hair", paint="rows", front=0.010, back=0.012, **at)]

    def ball(p):
        return ell(p, knot, (0.056, 0.054, 0.045), np.array([a, b, axis])) - 0.0062 * (np.sqrt(np.clip(1 - wound(p, knot, axis)[0] ** 2, 0, 1)) - 0.55)
    g = solid(ball, knot - 0.08, knot + 0.08, 0.0028, 1)
    low = ops.decimate(g, 270)
    n = low.normals()[np.where(low.f < 0, low.f[:, [2]], low.f)].mean(1)
    tidy(low, (n @ axis > 0).astype(int), 0.1)
    parts.append(Part("knot", W.rigid(low, "head"), g, group="hair", paint="knot", front=0.008, back=0.008, origin=knot.tolist(), axis=axis.tolist()))
    w = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    ring = c + axis * 0.1165 + np.outer(np.cos(w), a) * 0.037 + np.outer(np.sin(w), b) * 0.037
    band = tube(ring, 0.0112 * (1 + 0.14 * np.sin(np.arange(12) * 2.4)), 4, up=axis, closed=True, caps=False)
    parts.append(Part("scrunchie", W.rigid(band, "head"), None, paint="scrunchie", density=1.0, drop=2, **at))

    joints = [(1.475, "chest"), (1.550, "neck"), (1.670, "head")]                 # what lies on the back stays there when she looks up
    tubes, brass = [], []

    def over(p):
        """The way from the head to the outside of the scarf, for the locs that lie on it."""
        q = folded(p)
        x, y, z = q.T
        rx, ry = np.interp(z, [1.555, 1.70], [0.150, 0.086]), np.interp(z, [1.555, 1.70], [0.142, 0.088])
        return np.minimum(wall.d(p), np.maximum((np.hypot(x / rx, (y - 0.010) / ry) - 1) * ry, np.maximum(np.abs(z - 1.625) - 0.075, y - 0.05)).astype(np.float32))

    def drop(p, v, l, r, seed, pull=(0, 0, 0), steps=11, on=wall.d):
        """One lock: falls from p, starts in direction v and stays outside of head, scarf and cardigan."""
        g = np.random.default_rng(seed)
        q, v, pts = np.asarray(p, float), np.asarray(v, float), [np.asarray(p, float)]
        for s in range(steps):
            v = v * 0.62 + (V(0, 0, -1.0) + np.asarray(pull) + g.normal(0, 0.10, 3)) * 0.62
            q = q + v / np.linalg.norm(v) * l / steps
            q = lifted(on, q[None], r + 0.0060 * smoothstep(1.60, 1.50, q[2]) + 0.0020, 4)[0].astype(float)
            pts.append(q)
        return np.array(pts)

    def rope(way, r, n, sides=5):
        """A tube with n rings, closer together where the lock bends."""
        way = catmull(way, 61)
        t = np.diff(way, axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None]
        turn = np.concatenate([[0], np.arccos(np.clip((t[1:] * t[:-1]).sum(1), -1, 1)), [0]])
        turn = np.convolve(turn, np.ones(5) / 5, "same") + 0.35 * turn.mean() + 0.004
        at_ = np.concatenate([[0], np.cumsum((turn[1:] + turn[:-1]) / 2)])
        share = np.interp(np.linspace(0, 1, n), at_ / at_[-1], np.linspace(0, 1, 61))
        pts = way[np.round(share * 60).astype(int)]
        g = tube(pts, np.interp(share, [0, 0.10, 0.80, 1], [0.85, 1, 0.97, 0.52]) * r, sides, up=(0.3, 1, 0.01))
        g.fa["panel"][:] = len(tubes)
        tubes.append(outward(g, pts))
    for i, w in enumerate(np.concatenate([np.linspace(-1.95, 1.95, 15), np.linspace(-1.45, 1.45, 9)])):           # around the head, 0 is straight behind
        d = np.array([np.sin(w), -np.cos(w), 0.0])
        z = float(shelf(c[1] - 0.09 * np.cos(w))) + (0.013 if i < 15 else -0.016) + rng.normal(0, 0.003)
        s = c * [1, 1, 0] + [0, 0, z] + d * np.linspace(0.03, 0.16, 131)[:, None]
        side = abs(w) > 1.25
        l = (0.335 if side else 0.405 if i < 15 else 0.20) * (0.86 + 0.28 * rng.random())
        r = 0.0074 + 0.0022 * rng.random()
        root = s[int(np.argmax(H.dist(folded(s), 2) > -0.1 * r))]
        way = drop(root, d * 0.35 + [0, 0, -1.0], l, r, 100 + i, pull=(0.10 * np.sign(w), 0.42, 0) if side else (0, 0, 0), on=over if i < 15 else wall.d)
        way[0] = root
        rope(way, r, 7 if i < 15 else 5)
        if i in (2, 10):
            m = catmull(way, 40)[25:28]
            brass.append((m + 0, r + 0.0030))
    for w, l in ((0.30, 0.012), (1.35, 0.026), (2.35, 0.050), (3.30, 0.062), (4.25, 0.038), (5.30, 0.018)):      # ends that fall over the knot, longer behind (w = pi)
        q = []
        for t in np.linspace(0.12, 1.50, 7):
            d = np.cos(w + 0.45 * t) * a + np.sin(w + 0.45 * t) * b
            e = np.cos(t) * axis + np.sin(t) * d
            q.append(knot + e * (1 / np.linalg.norm([e @ a / 0.056, e @ b / 0.054, e @ axis / 0.045]) + 0.0080 * smoothstep(0.0, 0.5, t) + 0.0060 * np.sin(t * 2.1)))
        q += [q[-1] + V(0, 0, -1) * x + d * [1, 1, 0] * 0.25 * x for x in np.linspace(0.012, 0.012 + l, 3)]
        rope(q, 0.0088, 6)
    parts.append(Part("locs", W.blend(join(tubes), joints), None, group="hair", paint="locs", density=0.85))
    cuffs = rods(brass, "head", "brass", 7, "hard", "plain", color=BRASS, rough=0.26, metal=0.9, density=0.8, drop=1)
    W.blend(cuffs.low, joints)
    return parts + [cuffs]


# ---------------------------------------------------------------- painting

def paint_face(px, c, **o):
    P.skin(px, c, **{**o, "hair": None})
    n = noise(px.p, 160, 2, 0.6, 8) - 0.5
    px.lay(smoothstep(-0.0035, 0.0060, rim(c, px.q) + 0.006 * n), lin(o["hair"]) * (1 + 0.5 * n)[:, None], 0.6)      # short hair where the locs begin
    px.rough -= 0.05                                                              # skin that answers to the light also in shade


def rope(px, across, along, shade=1.0, twist=0.40):
    """Matted hair: a thick lock with its own twist and loose fibres that catch the light."""
    s = np.cos(2 * np.pi * (along / 0.0125 + across))
    n = noise(px.p, 480, 3, 0.65, 17) - 0.5
    px.base(LOCS, 0.54)
    px.col *= (np.clip(1 + twist * s + 0.9 * n, 0.2, 2) * shade)[:, None]
    px.lay(np.clip(1.4 * twist * s + 2.2 * n - 0.20, 0, 1) * 0.55, SUNNY)
    px.h += 0.0022 * twist * s + 0.0005 * n
    px.cavity = 1.4


def paint_locs(px, c, **_):
    u, v = px.uv.T
    rope(px, u / 0.050, v, 0.85 + 0.3 * noise(px.p, 14, 2, 0.5, 6))


def paint_rows(px, c, origin=None, axis=None, **_):
    u, k, v = lanes(px.p, np.asarray(origin), axis)
    luck = np.sin(k * 12.9898) * 43758.5453 % 1
    rope(px, u * 0.32, v + 0.0125 * luck, 0.90 + 0.45 * luck, 0.24)
    px.h += 0.0018 * np.sqrt(np.clip(1 - u * u, 0, 1))
    px.tint(smoothstep(0.40, 0.90, np.abs(u)), 0.14)
    e = rim(c, px.q)
    px.lay(smoothstep(0.58, 0.90, np.abs(u)) * smoothstep(0.040, 0.012, e), lin(SKIN) * 0.62, 0.55)                   # partings: the scalp shows
    px.lay(smoothstep(0.0035, 0.0005, e - 0.0050 * u * u), lin(SKIN) * 0.80, 0.52)


def paint_knot(px, c, origin=None, axis=None, **_):
    u, k, v = wound(px.p, np.asarray(origin), axis)
    rope(px, u * 0.32, v, 0.86 + 0.12 * k, 0.26)
    px.h += 0.0018 * np.sqrt(np.clip(1 - u * u, 0, 1))
    px.tint(smoothstep(0.40, 0.90, np.abs(u)), 0.14)


def paint_scrunchie(px, c, origin=None, axis=None, **_):
    d = px.p - np.asarray(origin)
    a, b = square(axis)
    w = np.arctan2(d @ b, d @ a)
    n = noise(np.stack([np.cos(w) * 5, np.sin(w) * 5, 0 * w], 1), 1.0, 2, 0.5, 4) - 0.5
    P.cloth(px, c, RUST, 0.70, None, vary=0.05, grit=0.03)
    k = np.cos(w * 26 + 9 * n)
    px.h += 0.0011 * k
    px.col *= (1 + 0.30 * k)[:, None]


def paint_hands(px, c, **o):
    P.skin(px, c, **o)
    if "nail" in px.at:
        px.lay(smoothstep(0.50, 0.75, px.at["nail"]), RUST, 0.22)


def paint_blouse(px, c):
    P.cloth(px, c, "#F4ECDC", 0.74, "plain", 0.0022, 0.00012, 0.05, 0.03, 0.02)
    x, y, z = px.p.T
    f = px.n[:, 1] > 0.05
    px.groove(np.where(f, np.abs(x) - 0.0135, 1), 0.0020, 0.0006, 0.22)
    px.stitches(np.where(f, np.abs(x) - 0.0110, 1), z, color="#CFC3AA")
    b = np.hypot(x, ((z - 1.075) / 0.062 % 1 - 0.5) * 0.062) - 0.0058
    px.lay(px.on(b) * f, "#C9A77C", 0.30, 0.0, 0.0012)
    px.lay(px.on(np.hypot(np.abs(x) - 0.0016, ((z - 1.075) / 0.062 % 1 - 0.5) * 0.062) - 0.0008) * f, "#5A4028", 0.6)


def cable(px, u, v, m, tone):
    """Knitted cables: two strands wound around each other, purl stitches beside them, moss stitch in between."""
    pitch, turn = 0.106, 0.078
    s = (u / pitch % 1 - 0.5) * pitch
    f = 2 * np.pi * v / turn
    w, x = 0.0122, 0.0118 * np.sin(f)
    a, b = np.sqrt(np.clip(1 - ((s - x) / w) ** 2, 0, 1)), np.sqrt(np.clip(1 - ((s + x) / w) ** 2, 0, 1))
    k = np.maximum(a * (0.86 + 0.24 * np.cos(f)), b * (0.86 - 0.24 * np.cos(f)))
    rib = np.sqrt(np.clip(1 - ((np.abs(s) - 0.0365) / 0.0060) ** 2, 0, 1)) * 0.75                               # single rib on both sides
    moss = 0.30 + 0.16 * np.cos(u * 2 * np.pi / 0.0092) * np.cos(v * 2 * np.pi / 0.0092)
    h = np.maximum(np.maximum(k, rib), np.where((np.abs(s) > 0.044), moss, 0.10))
    stitch = np.cos(v * 2 * np.pi / 0.0062 + np.abs(s - np.where(a > b, x, -x)) * 420)
    px.h += (0.0030 * h + 0.00022 * stitch) * m
    px.col *= (1 + (0.62 * (h - 0.66) + 0.07 * stitch) * m)[:, None]


def paint_cardigan(px, c):
    P.cloth(px, c, GREEN, 0.93, None, vary=0.07, grit=0.04)
    q, p = px.q, px.p
    sh, el, wr = (c.j[k] for k in ("upperarm_r", "forearm_r", "hand_r"))
    t, r = arm_at(c, q)
    seam = np.minimum(np.minimum(t * np.linalg.norm(el - sh) - 0.006, 0.15 - r), np.minimum(q[:, 0] - sh[0] - 0.02, np.maximum(q[:, 2] - sh[2] + 0.05, 0.100 - r)))
    arm = seam > 0
    l1, l2 = np.linalg.norm(el - sh), np.linalg.norm(wr - el)
    ax = np.where((t < 1)[:, None], (el - sh) / l1, (wr - el) / l2)
    o = np.where((t < 1)[:, None], sh, el)
    side = np.cross(ax, [0, 1.0, 0])
    side /= np.linalg.norm(side, axis=1)[:, None]
    ang = np.arctan2(((q - o) * side).sum(1), ((q - o) * np.cross(side, ax)).sum(1))
    along = np.where(t < 1, t * l1, l1 + (t - 1) * l2)
    a = np.arctan2(p[:, 0], -(p[:, 1] - 0.008))                                     # 0 in the middle of the back
    hem, end = q[:, 2] - HEM, (ARM - t) * l2
    low, cuff = px.on(hem - 0.052) * ~arm, px.on(end - 0.057) * arm
    u, v = np.where(arm, ang * 0.0755, a * 0.238), np.where(arm, along, q[:, 2])
    cable(px, u + np.where(arm, 0.0, 0.053), v, (1 - low) * (1 - cuff), GREEN)
    P.ribs(px, low, a * 0.238, 0.0108, 0.0013, 0.26)
    P.ribs(px, cuff, ang * 0.080, 0.0108, 0.0013, 0.26)
    px.groove(np.where(q[:, 2] > 1.20, seam, 1), 0.0050, 0.0022, 0.50)
    px.groove(np.where(arm, 1, hem - 0.053), 0.0040, 0.0014, 0.35)
    px.groove(np.where(arm, end - 0.0585, 1), 0.0050, 0.0020, 0.50)
    fuzz(px, GREEN)


def fuzz(px, tone):
    """Wool: loose fibres that catch the light on every ridge."""
    n = noise(px.p, 260, 3, 0.65, 41)
    px.col *= (1 + 0.16 * n)[:, None]
    px.edges(lin(tone) * 1.7 + 0.01, 0.30, 0.0011)


def paint_band(px, c):
    P.cloth(px, c, GREEN, 0.93, None, vary=0.05, grit=0.04)
    x, y, z = px.q.T
    P.ribs(px, np.ones(len(z)), z + 0.35 * np.minimum(y - 0.1, 0), 0.0102, 0.0013, 0.26)
    s = x - gap(z)
    px.groove(s - 0.0415, 0.0040, 0.0010, 0.35)
    for k in KNOBS:
        m = np.maximum(np.abs(s - 0.0215) - 0.0105, np.abs(z - k) - 0.0014)
        px.lay(px.on(m) * (px.p[:, 0] > 0), "#0F2418", 0.9, lift=-0.0010)
    fuzz(px, GREEN)


def paint_pocket(px, c):
    P.cloth(px, c, GREEN, 0.93, None, vary=0.05, grit=0.04)
    x, y, z = px.q.T
    top = px.on(0.900 - 0.030 - z)
    u = x + 0.25 * np.clip(0.2 - y, 0, 0.1)
    cable(px, u - 0.180 + 0.053, z, 1 - top, GREEN)
    P.ribs(px, top, u, 0.0108, 0.0013, 0.26)
    px.groove(z - 0.870, 0.0040, 0.0012, 0.35)
    px.groove(W.poly(x, z, POCKET) + 0.004, 0.0026, 0.0008, 0.35)
    fuzz(px, GREEN)


def paint_knob(px, c, **_):
    u, v = px.uv.T
    r = np.hypot(u, v)
    n = noise(np.stack([u * 60, v * 420, px.p[:, 2] * 30], 1), 1.0, 3, 0.6, 5)
    px.base(WOOD, 0.36)
    px.col *= (1 + 0.55 * n)[:, None]
    px.h += 0.0010 * smoothstep(0.0115, 0.0135, r)
    px.groove(r - 0.0115, 0.0022, 0.0006, 0.35)
    px.lay(px.on(np.hypot(np.abs(u) - 0.0036, np.abs(v) - 0.0036) - 0.0015), "#2A190C", 0.7, lift=-0.0010)


def paint_sling(px, c):
    P.leather(px, c, LEATHER, 0.42, 0.00014, 0.55, 0.08)
    x, y, z = px.p.T
    s = np.where(y > 0, np.abs(x - np.interp(z, [0.985, 1.53], [-0.264, 0.108])) * 0.83, np.where(x < -0.16, np.abs(z - 0.985), np.abs(x - np.interp(z, [0.985, 1.53], [-0.006, 0.108])) * 0.98))
    px.stitches(s - 0.0128, z + y, 0.0065, color="#E3C48E")
    px.groove(s - 0.0148, 0.0018, 0.0005, 0.35)
    k = (y > 0) * 1.0
    b = z - 1.235
    px.lay(px.on(np.maximum(s - 0.0195, np.abs(b) - 0.0150)) * k, BRASS, 0.26, 0.95, 0.0020)
    px.lay(px.on(np.maximum(s - 0.0120, np.abs(b) - 0.0085)) * k, LEATHER, 0.45, 0.0, -0.0020)
    px.lay(px.on(np.maximum(s - 0.0016, np.abs(b + 0.002) - 0.0130)) * k, BRASS, 0.26, 0.95, 0.0020)
    px.lay(px.on(np.hypot(s, (z / 0.022 % 1 - 0.5) * 0.022) - 0.0020) * k * (b < -0.02) * (b > -0.16), "#2B170B", 0.7)


def paint_skirt(px, c):
    P.cloth(px, c, "#B9562A", 0.88, None, vary=0.07, grit=0.03)
    x, y, z = px.p.T
    a = np.arctan2(x, y - 0.008)
    w = px.on(WAIST - 0.034 - z)
    P.ribs(px, 1 - w, a * 0.205, 0.0066, 0.0008, 0.24)
    n = noise(np.stack([a * 9, 0 * a, z * 2.5], 1), 1.0, 3, 0.6, 9)
    px.col *= (1 + 0.16 * n)[:, None]                                               # the pile lies this way and that
    px.edges(lin("#E88A55"), 0.35, 0.0012)
    px.groove(z - WAIST + 0.034, 0.0024, 0.0009, 0.40)
    px.stitches(z - WAIST + 0.0385, x + y, color="#E8A070")
    px.stitches(z - SKIRT - 0.028, x + y, color="#E8A070")
    px.groove(np.where(y > 0, x + 0.004, 1), 0.0022, 0.0008, 0.35)
    k = np.hypot(x - 0.014, ((z - 0.99) / 0.092 % 1 - 0.5) * 0.092)
    px.lay(px.on(k - 0.0088) * (y > 0), BRASS, 0.28, 0.9, 0.0012)
    px.groove(np.where(y > 0, k - 0.0060, 1), 0.0014, 0.0004, 0.35)


def paint_tights(px, c):
    a = np.arctan2(px.q[:, 0] - np.interp(px.q[:, 2], [0.11, 0.53, 0.97], [0.124, 0.119, 0.113]), px.q[:, 1] + 0.02)
    P.cloth(px, c, "#322A3A", 0.80, None, vary=0.05, grit=0.03)
    P.ribs(px, np.ones(len(a)), a * 0.058, 0.0062, 0.0007, 0.34)


def paint_cuffs(px, c, at=None):
    a, f, u = ((px.q - np.asarray(at[0])) @ np.asarray(at[1]).T).T
    P.cloth(px, c, CREAM, 0.90, None, vary=0.04, grit=0.03)
    P.ribs(px, np.ones(len(a)), np.arctan2(a, f + 0.0055) * 0.062, 0.0080, 0.0009, 0.22)
    out = np.hypot(a, f + 0.0055) > 0.058
    px.lay(px.on(np.abs(np.abs(u - at[2] + 0.014) - 0.0065) - 0.0024) * out, RUST, 0.9)


def paint_boots(px, c, form=None, **o):
    P.shoe(px, c, form=form, **{**o, "kind": "boot", "upper": "#6E4225", "sole": "#2B1C12", "lace": "#E0B770", "rough": 0.36, "eyelets": BRASS})
    fo, A = c.foot_frame()
    a, f, u = ((px.p - fo) @ A.T).T
    k = form
    up = (u > k["ledge"] + 0.002) * 1.0
    for s in (f - k["bend"] - 0.018 + 5 * a ** 2, np.where(np.abs(a) > 0.02, u - 0.110 - 0.3 * np.abs(f), 1)):
        px.groove(np.where(up > 0, s, 1), 0.0020, 0.0007, 0.40)
        px.stitches(np.where(up > 0, s + 0.0040, 1), a + f + u, 0.0050, color="#D9A566")
    px.lay(px.on(np.abs(u - k["ledge"] + 0.002) - 0.0018), "#C98F4E", 0.6)                                    # welt
    px.edges(lin("#A8703F"), 0.40, 0.0010)


def bands(px, s, across):
    """Stripes of cream and rust, ribbed along the scarf."""
    P.cloth(px, None, CREAM, 0.93, None, vary=0.05, grit=0.04)
    w = 0.062
    k = np.abs(s / (2 * w) % 1 - 0.5) * 2 * w
    px.lay(px.on(k - w * 0.5), "#BE5527", 0.93)
    px.lay(px.on(np.abs(k - w * 0.5 - 0.0085) - 0.0032), GREEN, 0.93)
    P.ribs(px, np.ones(len(s)), across, 0.0092, 0.0011, 0.24)
    v = np.cos(s * 2 * np.pi / 0.0058 + np.abs((across / 0.0092) % 1 - 0.5) * 5)
    px.h += 0.00022 * v
    n = noise(px.p, 260, 3, 0.65, 43)
    px.col *= (1 + 0.05 * v + 0.12 * n)[:, None]


def paint_scarf(px, c, line=None):
    l = np.asarray(line)
    step = np.linalg.norm(np.roll(l, -1, 0) - l, axis=1)
    at = np.concatenate([[0], np.cumsum(step)])
    t = np.roll(l, -1, 0) - np.roll(l, 1, 0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    k = np.concatenate([np.linalg.norm(p[:, None] - l[None], axis=2).argmin(1) for p in np.array_split(px.p, max(len(px.p) // 20000, 1))])
    d = px.p - l[k]
    s = at[k] + (d * t[k]).sum(1)
    out = np.cross(t, np.cross(l - l.mean(0), t))
    out /= np.linalg.norm(out, axis=1)[:, None]
    a = np.arctan2((d * np.cross(t, out)[k]).sum(1), (d * out[k]).sum(1))
    total = at[-1]
    bands(px, s * (0.124 * round(total / 0.124)) / total + 0.004 * np.sin(a * 3), a * 0.036)
    px.lay(smoothstep(0.40, 0.15, px.ao) * 0.35, "#3A2018", 0.95)


def paint_ribbon(px, c):
    bands(px, px.uv[:, 1], px.uv[:, 0])


def paint_satchel(px, c):
    P.leather(px, c, LEATHER, 0.40, 0.00016, 0.60, 0.10)
    q, n = into(px.p), px.n @ FRAME.T
    x, y, z = np.abs(q[:, 0]), q[:, 1], q[:, 2]
    out = n[:, 1] > 0.3
    px.lay(np.clip(noise(px.p, 26, 3, 0.6, 5) * 1.4, 0, 0.5) * (n[:, 1] > 0), lin("#B9783F"), 0.36)                 # worn light by sleeves
    px.lay((box(np.stack([x, y, z], 1), (0, 0, 0.112), (0.124, 0.034, 0.042), 0.010) < 0.0025) * 1.0, "#2E1B10", 0.8)
    e = np.maximum(x - 0.140, z - 0.094)
    px.stitches(np.where(out & (y < 0.058), e + 0.0085, 1), x + z, 0.0068, color="#E3C48E")
    p = np.maximum(x - 0.094, np.abs(z + 0.040) - 0.050)
    px.stitches(np.where(out & (z < -0.018), p + 0.0065, 1), x + z, 0.0068, color="#E3C48E")
    lid = np.maximum(x - 0.098, np.abs(z - 0.004) - 0.017)
    px.stitches(np.where(out & (y > 0.066), lid + 0.0055, 1), x + z, 0.0068, color="#E3C48E")
    k = np.abs(x - 0.062) - 0.0105
    belt = px.on(np.maximum(k, np.abs(z - 0.010) - 0.082)) * (y > 0.02)
    px.lay(belt * 0.85, "#5A3319", 0.38)
    px.lay(px.on(np.hypot(x - 0.062, ((z - 0.03) / 0.014 % 1 - 0.5) * 0.014) - 0.0016) * belt * (z > 0.010), "#1E1008", 0.7)
    b = np.maximum(np.maximum(np.abs(x - 0.062) - 0.0155, np.abs(z + 0.012) - 0.0115), -np.maximum(np.abs(x - 0.062) - 0.0095, np.abs(z + 0.012) - 0.0055))
    px.lay(px.on(b) * (y > 0.03), BRASS, 0.24, 0.95, 0.0006)
    px.lay(px.on(np.maximum(np.maximum(np.abs(x - 0.147) - 0.012, np.abs(z - 0.066) - 0.012), -np.maximum(np.abs(x - 0.147) - 0.007, np.abs(z - 0.066) - 0.007))) * (np.abs(y) > 0.010), BRASS, 0.24, 0.95, 0.0008)
    # A button from last week's rally: our own open book.
    u, v = q[:, 0] - 0.0, z + 0.052
    r = np.hypot(u, v)
    px.lay(px.on(r - 0.0215) * out * (y > 0.05), CREAM, 0.26, 0.0, 0.0016).lay(px.on(np.abs(r - 0.0195) - 0.0014) * out * (y > 0.05), GREEN, 0.26)
    page = np.maximum(np.abs(np.abs(u) - 0.0066) - 0.0056, np.abs(v - 0.0016 + 0.12 * np.abs(np.abs(u) - 0.0066)) - 0.0070)
    px.lay(px.on(page) * out * (y > 0.05), GREEN, 0.3)
    px.lay(smoothstep(0.35, 0.10, px.ao) * 0.45, "#1E1008", 0.7)


def paint_books(px, c, rows=None):
    q, n = into(px.p), px.n @ FRAME.T
    best = np.full(len(q), 0.004)
    px.base("#FFE066", 0.72)
    done = np.zeros(len(q), bool)
    for i, (c_, h, turn, colour) in enumerate(rows):
        a = book_axes(turn)
        l, m = (q - np.asarray(c_)) @ a.T, n @ a.T
        d = np.abs(l) - np.asarray(h)
        k = np.max(d, axis=1)
        mine = (k < 0.0008) & (k > -0.0030) & (np.abs(k) < best)
        best = np.where(mine, np.abs(k), best)
        done |= mine
        f = mine * 1.0
        px.lay(f, colour, 0.55, 0.0)
        pages = mine & (np.abs(l[:, 2]) < h[2] - 0.0024) & ((np.abs(m[:, 1]) > 0.6) | (m[:, 0] > 0.6))
        px.lay(pages * 1.0, lin("#EADFC6")[None] * (0.86 + 0.16 * np.sin(l[:, 2] * 2 * np.pi / 0.0026))[:, None], 0.85)
        face = mine & (np.abs(m[:, 2]) > 0.6)
        px.lay(px.on(np.maximum(np.abs(l[:, 0]) - 0.040, np.abs(l[:, 1] - 0.018) - 0.0050)) * face, BRASS, 0.35, 0.6)
        px.lay(px.on(np.maximum(np.abs(l[:, 0]) - h[0] + 0.006, -10) * -1.0 - 0.0) * 0, colour)
    for i, x, colour in NOTES:
        c_, h, turn, _ = BOOKS[i]
        a = book_axes(turn)
        l = (q - np.asarray(c_)) @ a.T
        m = (np.abs(l[:, 0] - x) < 0.0085) & (l[:, 1] > h[1] - 0.006) & (np.abs(l[:, 2]) < h[2]) & ~done
        px.lay(m * 1.0, colour, 0.75)
    px.grit(0.03)


def paint_roll(px, c):
    q = into(px.p)
    px.base("#EADCBB", 0.82).vary(0.06, 20)
    px.lay(px.on(np.abs(q[:, 2] - 0.150) - 0.0050), RUST, 0.6, lift=0.0005)
    r = np.hypot(q[:, 0] - 0.126, q[:, 1] + 0.018)
    px.groove(np.where(px.n @ FRAME[2] > 0.7, np.abs(r / 0.0042 % 1 - 0.5) * 0.0042, 1), 0.0012, 0.0006, 0.5)
    px.lay((q[:, 2] > 0.196) * (r < 0.0062) * 1.0, "#3B2A1C", 0.9)


def paint_megaphone(px, c, ends=None):
    q = into(px.p)
    a, b = np.asarray(ends[0]), np.asarray(ends[1])
    t = (q - a) @ (b - a) / ((b - a) @ (b - a))
    r = np.linalg.norm(q - a - np.outer(t, b - a), axis=1)
    px.base("#F3EEE2", 0.32).vary(0.03, 30)
    inner = r < np.interp(t, [0.45, 0.5, 0.8, 0.985, 1.0], [0.0, 0.0200, 0.0360, 0.0515, 0.0525])
    px.lay((t < 0.245) * 1.0, GREEN, 0.36)
    px.lay(px.on(np.abs(t - 0.885) * 0.18 - 0.0125) * ~inner, RUST, 0.32)
    px.lay((inner & (t > 0.46) & (t < 1.01)) * 1.0, "#2A2420", 0.55)
    grip = (r > np.interp(t, [0, 0.24, 0.26, 0.55, 1], [0.0205, 0.0205, 0.0260, 0.0345, 0.09]))
    px.lay(grip * 1.0, "#26221F", 0.55)
    px.groove(np.where(grip | inner, 1, (t - 0.25) * 0.18), 0.0022, 0.0008, 0.5)
    px.lay(smoothstep(0.35, 0.10, px.ao) * 0.4, "#1C1814", 0.7)
