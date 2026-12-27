"""Final Crit: a very tall painter with a tilted magenta beret, a striped boat-neck, a stiff canvas apron full of paint, wide cropped trousers
and a big flat portfolio square across the back."""
import numpy as np

from kit import hair as K
from kit import paint as P
from kit import wear as W
from kit.geo import smoothstep
from kit.paint import cells, lin, noise
from kit.sdf import V, billow, box, charts, ell, folded, path, push, smax, smin, solid, tidy

from .khoury import arm_at, face_dirs, garment, hang, planks, ride, rods, sleeve_end, stocking, swing

MAGENTA, CANVAS, CYAN, YELLOW, INK, WHITE = "#D6337C", "#EFE3CC", "#21B8D6", "#FFD23F", "#1B1C22", "#F1EFE8"
SKIN, COPPER = "#F3D2BC", "#B5522B"
HEM, ARM = 0.955, 1.22
NECK = dict(rx=0.086, ry=0.074, y0=0.006, base=1.575, slope=0.34, flare=0.9)
TOP, LOW, WAIST = 1.412, 0.588, 1.112                                        # apron: upper edge of the bib, hem, tie
POUCH = [(-0.01, 0.868), (0.086, 0.868), (0.098, 0.882), (0.100, 1.020), (-0.01, 1.020)]
unit = lambda a: np.asarray(a, float) / np.linalg.norm(a)

# The portfolio: across, away from the back, up.
_t, _l = np.radians(8.0), np.radians(0.6)
_lean = np.array([[1, 0, 0], [0, np.cos(_l), -np.sin(_l)], [0, np.sin(_l), np.cos(_l)]])
FRAME = np.array([[np.cos(_t), 0, np.sin(_t)], [0, -1, 0], [-np.sin(_t), 0, np.cos(_t)]]) @ _lean.T
CASE, SIZE = np.array([0.0, -0.1520, 1.232]), np.array([0.218, 0.0130, 0.282])


def flat(p):
    return ((np.asarray(p) - CASE) @ FRAME.T).astype(np.float32)


def world(q):
    return CASE + np.asarray(q, float) @ FRAME


def apron_edge(q):
    """Metres to the border of the apron, positive inside. q: points folded to the right side."""
    x, y, z = q.T
    a, r = np.arctan2(x, y + 0.02), np.hypot(x, y + 0.02)
    side = (0.67 + 1.02 * smoothstep(1.285, 1.100, z) - a) * r
    return np.minimum(-smax(-side, LOW - z, 0.030), TOP - z)


def build(H):
    from kit import ops
    from kit.part import Part
    j = H.j
    sh, el, wr = (j[k].astype(np.float32) for k in ("upperarm_r", "forearm_r", "hand_r"))
    fore = wr - el
    head = H.head(2300, chest=0.050, scalp=0.12, density=2.0, tone=SKIN, brows="#8A4422", brow=1.05, hair="#A04A27", hairline=0.052, freckles=0.95, age=0.12, blush=1.1, stubble=0.16, stubble_tone="#A8623C")
    hands = H.hand(780, wrist=1.15, tone=SKIN, freckles=0.7)
    head.paint, hands.paint = "face", "hands"
    parts = [head, H.eyes(iris=lin("#3E6A72")), H.lashes(0.0026, color=(0.050, 0.022, 0.012)), H.teeth(), hands]

    # ---- striped shirt, sleeves pushed up in thick rolls
    line = [sh + V(-0.035, 0, 0.004), sh + V(0.015, -0.002, -0.018), sh + (el - sh) * 0.6, el + V(0, -0.002, 0), el + fore * 0.07, el + fore * 0.16, el + fore * 0.28]
    radii = [0.060, 0.066, 0.058, 0.0555, 0.0610, 0.0600, 0.0470]
    table = ((0.945, 0.197, 0.142, 0.130), (1.08, 0.184, 0.148, 0.114), (1.22, 0.186, 0.150, 0.110), (1.34, 0.190, 0.152, 0.120))

    def outer(q):
        d = H.dist(q, 14) - 0.013
        d = smin(d, path(q, line, radii, 0.02), 0.032)
        return smin(d, np.maximum(hang(q, table, ((5, 0.004, 0.7, 4), (8, 0.002, 0, -5))), q[:, 2] - 1.36), 0.04)
    calm = lambda p: smoothstep(-0.020, 0.010, apron_edge(folded(p)))
    cuts = [lambda q: q[:, 2] - HEM, lambda q: W.neck_ring(q, **NECK), sleeve_end(H, ARM)]
    shirt = garment(H, "shirt", outer, cuts, (-0.53, -0.24, HEM - 0.03), (0.53, 0.25, 1.67), 1750, folds=(0.0060, 0.0095), wr=dict(at=1.12, spread=0.42, rings=27, calm=calm, start=0.2), paint="stripes", cut=dict(hem=HEM, arm=ARM, neck=NECK))
    parts.append(shirt)
    W.hollow(head, shirt, reach=0.026)

    # ---- apron
    skirt = ((0.570, 0.290, 0.198, 0.160), (0.80, 0.252, 0.178, 0.150), (1.00, 0.213, 0.161, 0.138), (1.115, 0.191, 0.1580, 0.122))

    def canvas(q):
        d = np.maximum(hang(q, skirt, ((5, 0.0075, 0.5, 0), (3, 0.0060, 1.6, 0))), q[:, 2] - 1.135)
        return smin(outer(q) - 0.0075, d, 0.03)
    parts.append(apron(H, canvas))
    cloth = parts[-1]
    both = lambda q: (lambda a, b, m: a + (b - a) * m)(outer(q), canvas(q), smoothstep(-0.010, 0.004, apron_edge(q)))
    parts.append(ride(W.plate(canvas, lambda q: np.maximum(W.poly(q[:, 0], q[:, 2], POUCH), 0.075 - q[:, 1]), (-0.12, 0.05, 0.85), (0.12, 0.27, 1.04), name="pouch", tris=170, height=0.0135, edge=0.011, H=H, paint="pouch"), cloth))
    parts.append(ride(W.plate(both, lambda q: np.abs(q[:, 2] - WAIST) - 0.0105, (-0.26, -0.20, 1.08), (0.26, 0.24, 1.145), name="tie", tris=330, height=0.0048, edge=0.004, step=0.0030, H=H, paint="ribbon"), shirt))

    def braces(q):
        x, y, z = q.T
        front = np.maximum(np.abs(x - np.interp(z, [1.39, 1.47, 1.60], [0.0985, 0.0960, 0.0860])) - 0.0115, np.maximum(1.385 - z, -y))
        behind = np.maximum(np.abs(x - np.interp(z, [1.12, 1.41, 1.60], [0.148, 0.0, 0.086])) * 0.90 - 0.0115, np.maximum(1.112 - z, y))
        return np.minimum(front, behind)
    bare = lambda q: H.dist(q, 6) - 0.001
    lying = lambda q: (lambda a, b, m: a + (b - a) * m)(bare(q), both(q), smoothstep(-0.004, 0.012, W.neck_ring(q, **NECK)))
    parts.append(W.plate(lying, braces, (-0.18, -0.18, 1.09), (0.18, 0.22, 1.68), name="braces", tris=440, height=0.0062, edge=0.004, step=0.0032, H=H, paint="ribbon"))
    parts += bow(H, both, shirt) + tools(H, canvas, cloth)

    # ---- trousers, socks, high-tops
    parts.append(W.trousers(H, ease=0.011, thigh=0.100, knee=0.104, hem=0.122, floor=0.225, brk=0.0, forward=0.004, stack=0.15, folds=1.25, tris=1400, paint="wide", color=MAGENTA, weave="twill", rough=0.80, pockets=False, seed=9))
    parts.append(stocking(H, 0.105, 0.330, tris=190, paint="socks", density=0.8))
    parts.append(W.shoes(H, "high", tris=640, thick=0.017, wall=0.014, paint="tops", density=1.1))

    parts += portfolio(H, both) + beret(H) + hair(H)
    return parts, {"anim": {"back": {"stiffness": 300, "damping": 16, "length": 0.30, "limit": 0.035}}}


def apron(H, canvas):
    from kit import ops
    from kit.part import Part
    g = W.shell(canvas, (-0.34, -0.12, LOW - 0.03), (0.34, 0.28, TOP + 0.03), 0.0046, [apron_edge])
    x, y, z = g.v.T
    a = np.arctan2(x, y + 0.02)
    down = smoothstep(WAIST, WAIST - 0.10, z)
    # Gathers below the tie, long soft pipes further down, two creases from the shop, dents where the thighs push.
    h = 0.0035 * np.cos(a * 21 + 2 * np.sin(a * 5)) * smoothstep(WAIST - 0.004, WAIST - 0.020, z) * smoothstep(WAIST - 0.15, WAIST - 0.03, z)
    h += billow(np.stack([np.sin(a) * 2.6, np.cos(a) * 2.6, z * 1.5], 1), 21) * 0.011 * down
    h += billow(np.stack([x * 9 + z * 6, y * 5, z * 10 - np.abs(x) * 7], 1), 5) * (0.0035 + 0.0030 * down)
    for k in (0.745, 0.985):
        h -= 0.0022 * np.exp(-((z - k - 0.004 * np.sin(x * 20)) / 0.0045) ** 2)
    push(g, h * smoothstep(0.0, 0.012, np.abs(z - WAIST))).smooth(1, 0.5)
    e = apron_edge(folded(g.v))
    low = ops.decimate(g, 1350, np.maximum(0.42, 0.95 * smoothstep(0.022, 0.006, e)), factor=0.3)
    c = low.centers()
    tidy(low, np.where(c[:, 0] > 0.145, 1, np.where(c[:, 0] < -0.145, 2, 0)), 0.01)
    return Part("apron", swing(low, H, 1.06, 0.80), g, front=0.014, back=0.016, density=1.0, paint="apron")


def bow(H, both, shirt):
    """The long ends of the tie are wrapped around and knotted in front."""
    x, z = -0.062, WAIST
    p = lambda u, v, lift: W.onto(both, x + u, z + v, lift=lift)
    k = p(0, 0, 0.0105)
    loop = lambda s: [k, p(s * 0.022, 0.016, 0.020), p(s * 0.050, 0.013, 0.019), p(s * 0.058, -0.004, 0.0145), p(s * 0.042, -0.016, 0.0115), p(s * 0.018, -0.008, 0.0095), k]
    tail = lambda s, l: [k, p(s * 0.012, -0.030, 0.0120), p(s * 0.022, -0.075, 0.0110), p(s * 0.018, -l, 0.0120)]
    from kit.geo import catmull
    items = [(catmull(loop(1), 13), 0.0052), (catmull(loop(-1), 13), 0.0052), (catmull(tail(1, 0.150), 7), 0.0050), (catmull(tail(-1, 0.120), 7), 0.0050), ([k - [0, 0.004, 0], k + [0, 0.004, 0], k + [0, 0.0075, 0]], [0.010, 0.0115, 0.006])]
    return [ride(rods(items, "hips", "bow", 5, "cloth", "ribbon", H=H, density=0.8, drop=1), shirt)]


def tools(H, canvas, cloth):
    """Brushes in the pouch, and a roll with more of them hanging beside it."""
    rows = []
    for x0, z0, x1, z1, colour, k in ((-0.080, 0.905, -0.094, 1.163, CYAN, 1.15), (-0.056, 0.905, -0.049, 1.190, YELLOW, 1.0), (-0.030, 0.900, -0.022, 1.140, MAGENTA, 1.25), (0.040, 0.905, 0.056, 1.170, "#F6F3EA", 1.4)):
        rows.append([W.onto(canvas, x0, z0, lift=0.0065).tolist(), W.onto(canvas, x1, z1, lift=0.0155).tolist(), colour, k])
    a, b = W.onto(canvas, 0.148, 1.070, lift=0.022), W.onto(canvas, 0.160, 0.872, lift=0.024)
    d = a - b
    for (dx, dy), l, colour in (((-0.009, 0.004), 0.060, MAGENTA), ((0.007, 0.007), 0.085, CYAN), ((0.001, -0.008), 0.045, YELLOW)):
        s = b + d * 0.62 + [dx, dy, 0]
        rows.append([s.tolist(), (a + d / np.linalg.norm(d) * l + [dx * 1.7, dy * 1.5, 0]).tolist(), colour, 0.95])
    out = [brushes(H, rows, "brushes")]
    s = np.array([0, 0.012, 0.03, 0.27, 0.31, 0.35, 0.66, 0.70, 0.74, 0.97, 0.985, 1.0])
    r = np.array([0.011, 0.0195, 0.0212, 0.0214, 0.0192, 0.0214, 0.0216, 0.0194, 0.0216, 0.0212, 0.0200, 0.0120])
    out.append(rods([(b + np.outer(s, d), r)], "hips", "roll", 9, "cloth", "roll", H=H, ends=[b.tolist(), a.tolist()]))
    return [ride(p, cloth) for p in out]


def brushes(H, rows, name, joint=None):
    """rows: [end of the handle, tip of the hair, colour of the paint, thickness]."""
    t = np.array([0.0, 0.04, 0.30, 0.60, 0.625, 0.78, 0.795, 0.89, 1.0])
    r = np.array([0.0014, 0.0026, 0.0042, 0.0028, 0.0040, 0.0044, 0.0050, 0.0056, 0.0008])
    items = [(np.asarray(a) + np.outer(t, np.asarray(b) - np.asarray(a)), r * k) for a, b, _, k in rows]
    return rods(items, joint or "hips", name, 5, "hard", "brushes", H=None if joint else H, density=1.1, drop=2 if joint else 1, rows=rows)


def portfolio(H, both):
    from kit import ops
    from kit.part import Part
    a_, d_, h_ = SIZE

    def case(p):
        q = flat(p)
        x, y, z = np.abs(q[:, 0]), q[:, 1], q[:, 2]
        d = box(np.stack([x, y, z], 1), (0, 0, 0), SIZE, 0.0085)
        s = np.maximum(x - a_, np.abs(z) - h_)
        d = np.minimum(d, smax(smax(np.abs(s + 0.0080) - 0.0085, np.abs(y) - d_ - 0.0022, 0.003), box(np.stack([x, y, z], 1), (0, 0, 0), SIZE + V(0.001, 0.0025, 0.001), 0.0095), 0.002))      # bound edge
        c = x + np.abs(z) - a_ - h_ + 0.060
        d = np.minimum(d, smax(smax(-c, np.abs(y) - d_ - 0.0036, 0.002), box(np.stack([x, y, z], 1), (0, 0, 0), SIZE + V(0.0024, 0.0040, 0.0024), 0.010), 0.002))                              # metal corners
        d = d + 0.0024 * np.exp(-(y / 0.0022) ** 2) * (s > -0.008) * (c < 0)                                                                                                                 # zip around the edge
        return smin(d, path(np.stack([x, y, z], 1), [V(0, 0, h_ + 0.033), V(0.036, 0, h_ + 0.033), V(0.050, 0, h_ + 0.022), V(0.053, 0, h_ - 0.004)], [0.0074, 0.0072, 0.0062, 0.0062]), 0.004)
    k = world([(x, y, z) for x in (-0.24, 0.24) for y in (-0.03, 0.03) for z in (-0.30, 0.335)])
    g = solid(case, k.min(0), k.max(0), 0.0034, 1)
    low = ops.decimate(g, 520)
    charts(low, 6, frame=FRAME, least=0.012)
    parts = [Part("case", W.rigid(low, "back"), g, group="hard", paint="case", front=0.006, back=0.008, density=0.95)]
    sheets = []
    for x, y, z, w, turn in ((-0.052, 0.0045, 0.288, 0.128, 4.5), (0.034, -0.0005, 0.280, 0.150, -3.0), (0.118, -0.0055, 0.292, 0.076, -9.0)):
        t = np.radians(turn)
        sheets.append((world([(x, y, z)])[0], (w, 0.046, 0.0009), np.array([[np.cos(t), 0, np.sin(t)], [-np.sin(t), 0, np.cos(t)], [0, 1, 0]]) @ FRAME))
    parts.append(Part("sheets", W.rigid(planks(sheets), "back"), None, group="hard", paint="sheets", density=0.8, drop=2, front=0.0006, back=0.0006))
    # Its strap runs from the right shoulder over the bib to the left hip.
    way = unit((0.887, 0, -0.461))
    parts.append(W.strap(both, H, (-0.036, 0, 1.340), way, 0.036, (-0.25, -0.13, 1.00), (0.17, 0.24, 1.69), limit=lambda p: -0.108 - p[:, 1], name="strap", tris=430, height=0.0110, edge=0.005, paint="strap"))
    return parts


def band_plane(H):
    """The band of the beret: a point, and the axes across, forwards, up. It hangs down to his right."""
    c = H.p("crown") if hasattr(H, "p") else H.face["crown"]
    n = unit((0.30, -0.19, 1.0))
    a = unit(np.cross([0, 1.0, 0], n))
    return np.array([0, c[1], c[2] - 0.058]), np.stack([a, np.cross(n, a), n])


def beret(H):
    from kit import ops
    from kit.part import Part
    m, R = band_plane(H)
    mid = m + np.array([0.026, -0.006, 0.037]) @ R
    top = np.array([-0.012, 0.004, 0.040])

    def f(p):
        q = ((p - mid) @ R.T).astype(np.float32)
        q[:, 2] += 1.9 * np.maximum(q[:, 0] - 0.040, 0) ** 2 + 0.9 * np.maximum(-q[:, 1] - 0.060, 0) ** 2                       # soft wool sinks at the side
        r = np.hypot(q[:, 0] / 0.138, q[:, 1] / 0.144)
        d = ((r ** 2.3 + np.abs(q[:, 2] / 0.0415) ** 2.1) ** (1 / 2.2) - 1) * 0.041
        up = (p - m) @ R[2]
        band = smax(np.abs(H.dist(folded(p), 3) - 0.0085) - 0.0052, np.abs(up) - 0.0120, 0.004)
        d = smin(d, band, 0.010)
        return smin(d, path(q, [V(*top) - V(0, 0, 0.004), V(*top) + V(0.002, 0, 0.012), V(*top) + V(0.006, 0, 0.017)], [0.0042, 0.0032, 0.0026]), 0.006).astype(np.float32)
    g = solid(f, mid - [0.19, 0.18, 0.11], mid + [0.19, 0.18, 0.10], 0.0036, 2)
    q = (g.v - mid) @ R.T
    r, a = np.hypot(q[:, 0], q[:, 1]), np.arctan2(q[:, 1], q[:, 0])
    up = (g.v - m) @ R[2]
    under = smoothstep(0.006, -0.012, q[:, 2]) * (up > 0.010)
    h = 0.0042 * np.cos(a * 15 + 2.5 * np.sin(a * 4)) * np.exp(-((r - 0.108) / 0.024) ** 2) * under
    h += (billow(q * [11, 11, 16], 4) * 0.0068 + 0.0020 * np.cos(a * 7 + 1.5 * np.sin(a * 3)) * smoothstep(0.03, 0.09, r)) * smoothstep(-0.010, 0.006, q[:, 2]) * smoothstep(0.010, 0.030, np.hypot(q[:, 0] - top[0], q[:, 1] - top[1]))
    push(g, h).smooth(1, 0.5)
    g = g.take(H.dist(folded(g.centers()), 3) > 0.0050)
    low = ops.decimate(g, 640)
    n, c = face_dirs(low, 1) @ R[2], low.centers()
    band = np.abs((c - m) @ R[2]) < 0.013
    tidy(low, np.where(band & (np.abs(n) < 0.8), 2 + (c[:, 1] > m[1]), np.where(n > 0.05, 0, 1)), 0.02)
    return [Part("beret", W.rigid(low, "head"), g, paint="beret", front=0.010, back=0.012, density=1.05)]


def hair(H):
    """Copper hair pulled into a short bun below the beret, a brush through it, a moustache with turned-up ends, a pencil behind the left ear."""
    from kit import fur, ops
    from kit.part import Part
    m, R = band_plane(H)
    z = m[2] - 0.063
    y = np.linspace(-0.2, 0.05, 400)
    y = y[int(np.argmax(H.dist(np.stack([0 * y, y, 0 * y + z], 1), 2) < 0))]
    b = np.array([-0.004, y - 0.026, z])
    look = dict(color=COPPER, light="#EB9A5C", rough=0.40)
    parts = K.cap(H, 0.0115, K.towards(b + [0, 0.02, 0]), 640, line_=dict(forehead=0.052), shape=lambda p, d: np.maximum(d, (p - m) @ R[2] - 0.004), clumps=0.0024, freq=60, edge=26, edge_len=0.015, **look)
    parts += K.lump(H, b, (0.037, 0.031, 0.034), tris=300, clumps=0.0030, freq=55, twist=2.4, **look)
    rows = [[(b + [0.082, -0.004, -0.034]).tolist(), (b + [-0.096, -0.010, 0.034]).tolist(), CYAN, 1.25]]
    parts.append(brushes(H, rows, "stick", "head"))
    e = H.marks["ear_l"]
    p0, p1 = e + [-0.0075, 0.078, 0.033], e + [-0.0120, -0.072, 0.050]
    parts.append(rods([(p0 + np.outer([0, 0.085, 0.10, 0.94, 1.0], p1 - p0), [0.0004, 0.0030, 0.0034, 0.0034, 0.0032])], "head", "pencil", 6, "hard", "pencil", ends=[p0.tolist(), p1.tolist()], density=1.1, drop=1))
    # moustache
    s, l = H.p("nose_base"), H.p("lip_top")
    y, z = l[1], (s[2] + l[2]) / 2 - 0.0022
    pts = [V(0.0008, y + 0.0014, z + 0.0014), V(0.0085, y + 0.0022, z + 0.0008), V(0.0180, y - 0.0022, z - 0.0022), V(0.0275, y - 0.0098, z - 0.0026), V(0.0350, y - 0.0150, z + 0.0026), V(0.0378, y - 0.0165, z + 0.0092)]
    f = lambda p: path(folded(p), pts, [0.0030, 0.0046, 0.0045, 0.0033, 0.0023, 0.0012], 0.003)
    g = solid(f, (-0.046, y - 0.030, z - 0.014), (0.046, y + 0.014, z + 0.018), 0.0014, 1)
    fur.lay(g, lambda p: np.stack([np.sign(p[:, 0]), np.zeros(len(p)), -0.35 + 14 * np.maximum(np.abs(p[:, 0]) - 0.026, 0)], 1), 0.0007, 130, 0.03, 3)
    low = ops.decimate(g, 200)
    tidy(low, (low.centers()[:, 0] > 0).astype(int), 0.1)
    parts.append(Part("moustache", H.weigh(low, 0, 1), g, group="hair", paint="locks", density=1.2, front=0.004, back=0.005, **{**look, "color": "#A84A26", "rough": 0.55}))
    return parts


# ---------------------------------------------------------------- paint that landed in the wrong place

def splat(u, v, r, seed):
    """Distance to a splash with rays and loose drops around it."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(9, 14))
    at, far, wide = rng.random(n) * 2 * np.pi, rng.random(n) ** 1.6, 0.06 + 0.11 * rng.random(n)
    a, d = np.arctan2(v, u), np.hypot(u, v)
    e = 0.62 + 0.06 * np.sin(3 * a + seed) + 0.04 * np.sin(7 * a + 2 * seed)
    for k in range(n):
        e = e + 0.60 * far[k] * np.exp(-(((a - at[k] + np.pi) % (2 * np.pi) - np.pi) / wide[k]) ** 2)
    out = d - e * r
    for k in range(n):
        m, s = r * (1.25 + 1.1 * rng.random()), r * (0.05 + 0.11 * rng.random())
        out = np.minimum(out, np.hypot(u - m * np.cos(at[k]), v - m * np.sin(at[k])) - s)
    return out


def run(u, v, length, half=0.0036, seed=0):
    """A drop that ran down from (0, 0)."""
    t = np.clip(-v / length, 0, 1)
    x = u - 0.0016 * np.sin(v * 60 + seed)
    return np.minimum(np.maximum(np.abs(x) - half * (1.0 - 0.45 * t), np.maximum(v, -length - v)), np.hypot(x, v + length) - half * 1.15)


def splashes(px, u, rows, where=1.0):
    """rows: (u, z, radius, colour, seed, length of the run or 0)."""
    z = px.p[:, 2]
    for a, b, r, colour, seed, l in rows:
        near = (np.abs(u - a) < 3 * r) & (np.abs(z - b) < 3 * r + l)
        d = np.full(len(u), 1.0, np.float32)
        d[near] = splat(u[near] - a, z[near] - b, r, seed)
        if l:
            for k in (-0.35, 0.28):
                d[near] = np.minimum(d[near], run(u[near] - a - k * r, z[near] - b + 0.3 * r, l * (1 if k < 0 else 0.55), 0.0016 + 0.055 * r, seed))
        px.lay(px.on(d) * where, colour, 0.30, 0.0, 0.0007)


def flecks(px, colours, share=0.30, freq=26.0, size=0.26, seed=5, where=1.0):
    """Fine drops everywhere."""
    for k, colour in enumerate(colours):
        f = freq * (1 + 0.45 * k)
        d, _, r = cells(px.p + 0.010 * (noise(px.p, 25, 2, 0.5, 3 + k)[:, None] - 0.0), f, seed + k)
        t = (r - (1 - share)) / share
        px.lay(px.on(d / f - size * (0.25 + 0.75 * t) / f) * (t > 0) * where, colour, 0.32, 0.0, 0.0005)


ALL = (CYAN, MAGENTA, YELLOW, INK)


def scalp(px, c, color, **line):
    """Colour of the roots below the hair, only where hair grows."""
    n = noise(px.p, 160, 2, 0.6, 8)
    px.lay(smoothstep(0.000, 0.010, K.line(c, px.q, **line) + 0.004 * n), lin(color) * (0.85 + 0.3 * n)[:, None], 0.6)


def paint_face(px, c, **o):
    P.skin(px, c, **{**o, "hair": None})
    scalp(px, c, o["hair"], forehead=0.054)
    x, y, z = px.p.T
    e = c.marks["eye_l"]
    u, v = x - e[0] + 0.012, z - e[2] + 0.034
    n = noise(px.p * [1, 1, 3.5], 260, 2, 0.6, 7)
    s = P.strokes(u + 0.25 * v, v, [[(-0.012, 0.0025), (0.013, -0.0025)]], 0.0044, False)
    px.lay(px.on(s + 0.0016 * n) * (y > 0.08) * 0.92, CYAN, 0.35)


def paint_hands(px, c, **o):
    P.skin(px, c, **o)
    t = c.arm(px.q)
    n = noise(px.p, 70, 3, 0.6, 12)
    tips = [np.linalg.norm(px.q - (c.j[f"{k}2_r"] * 1.35 - c.j[f"{k}1_r"] * 0.35), axis=1) for k in ("index", "middle", "thumb")]
    for d, colour in zip(tips, (CYAN, MAGENTA, YELLOW)):
        px.lay(smoothstep(0.024, 0.017, d + 0.012 * n) * 0.88, colour, 0.36)
    flecks(px, (CYAN, MAGENTA, YELLOW), 0.34, 48, 0.24, 9, (t > 1.35) * 1.0)


def paint_stripes(px, c, cut=None):
    P.top(px, c, "#ECE8DE", 0.84, "knit", 0.0021, 0.00020, 0.08, 0.05, 0.02, collar=0.013, cut=cut)
    q, sh, el, wr = px.q, c.j["upperarm_r"], c.j["forearm_r"], c.j["hand_r"]
    l1, l2 = np.linalg.norm(el - sh), np.linalg.norm(wr - el)
    t, r = arm_at(c, q)
    d = (q - sh) @ ((el - sh) / l1)
    arm = (d > 0.004) & (q[:, 0] > sh[0] - 0.07) & ((q[:, 2] > sh[2] - 0.05) | ((r < 0.074) & (q[:, 0] > sh[0])))
    k = np.where(arm, np.where(t < 1, np.maximum(d, 0), l1 + (t - 1) * l2), q[:, 2] - HEM + 0.004)
    s = np.abs(k / 0.040 % 1 - 0.5) * 0.040 - 0.0085
    ring = (np.hypot(q[:, 0] / NECK["rx"], (q[:, 1] - NECK["y0"]) / NECK["ry"]) - 1) * NECK["ry"] - np.maximum(q[:, 2] + NECK["slope"] * (q[:, 1] - NECK["y0"]) - NECK["base"], 0) * NECK["flare"]
    before = px.col.copy()
    ink = lin("#1A1B21") * (before / np.maximum(lin("#ECE8DE"), 1e-3))
    px.lay(px.on(s) * px.on(0.013 - ring), ink)
    flecks(px, (CYAN, MAGENTA), 0.16, 17, 0.22, 31, smoothstep(0.6, 1.2, t) * arm)


def canvas_cloth(px, c, tone=CANVAS):
    P.cloth(px, c, tone, 0.90, "plain", 0.0030, 0.00030, 0.13, 0.07, 0.04)
    px.edges(lin(tone) * 1.15, 0.35, 0.0010)


def paint_apron(px, c):
    canvas_cloth(px, c)
    x, y, z = px.p.T
    e = apron_edge(px.q)
    u = np.arctan2(x, y + 0.05) * 0.215
    px.lay(smoothstep(0.70, 0.60, z + 0.03 * noise(px.p, 14, 3, 0.6, 5)) * 0.35, lin(CANVAS) * [0.62, 0.55, 0.46])                 # grey from the street
    for a, b, colour, seed in ((0.095, 0.800, CYAN, 4), (-0.115, 0.770, MAGENTA, 9)):                                                     # where he wipes his hands
        n = noise(np.stack([u * 1.0, z * 0.16, 0 * u], 1), 230, 3, 0.6, seed)
        for k in range(4):
            f = P.strokes(u - a - 0.0175 * k + 0.10 * (z - b), z - b, [[(0.0, 0.052 - 0.010 * (k - 1.4) ** 2), (0.004, -0.055 + 0.012 * k)]], 0.0070, False)
            px.lay(px.on(f + 0.0050 * n) * (0.72 + 0.4 * n).clip(0, 0.9), colour, 0.55)
    splashes(px, u, ((0.040, 0.735, 0.040, MAGENTA, 3, 0.085), (-0.060, 0.690, 0.030, YELLOW, 8, 0.0), (0.165, 0.905, 0.024, YELLOW, 5, 0.050), (-0.165, 0.915, 0.030, CYAN, 11, 0.075), (0.028, 1.262, 0.026, CYAN, 2, 0.060),
                     (-0.058, 1.322, 0.017, YELLOW, 6, 0.0), (0.175, 0.690, 0.026, CYAN, 13, 0.0), (-0.195, 0.700, 0.034, MAGENTA, 21, 0.050), (0.075, 1.345, 0.011, MAGENTA, 17, 0.0), (0.255, 0.790, 0.030, MAGENTA, 19, 0.06), (-0.275, 0.830, 0.026, YELLOW, 23, 0.05)))
    flecks(px, ALL, 0.30, 24, 0.24, 5)
    px.groove(e - 0.0165, 0.0020, 0.0006, 0.30)
    px.stitches(e - 0.0135, np.where(np.abs(z - TOP) < 0.02, x, z), color="#B08F5C")
    px.stitches(e - 0.0040, np.where(np.abs(z - TOP) < 0.02, x, z), color="#B08F5C")


def paint_pouch(px, c):
    canvas_cloth(px, c, "#E6D8BC")
    x, z = px.p[:, 0], px.p[:, 2]
    s = W.poly(px.q[:, 0], z, POUCH)
    splashes(px, x, ((-0.055, 0.940, 0.024, YELLOW, 14, 0.045), (0.050, 0.915, 0.030, CYAN, 27, 0.0), (0.004, 0.985, 0.013, MAGENTA, 33, 0.055)))
    flecks(px, ALL, 0.30, 24, 0.24, 15)
    for k in (-0.018, 0.022):
        px.groove(x - k, 0.0022, 0.0010, 0.40)
        px.stitches(np.abs(x - k) - 0.0040, z, color="#B08F5C")
    px.stitches(s + 0.0055, x + z, color="#B08F5C")
    px.groove(1.020 - 0.018 - z, 0.0022, 0.0008, 0.35)
    r = np.hypot(np.abs(x) - 0.092, z - 1.010)
    px.lay(px.on(r - 0.0042), "#C58A4A", 0.28, 0.9, 0.0008)                                                                              # rivets


def paint_ribbon(px, c):
    P.cloth(px, c, "#DCCBA6", 0.88, "twill", 0.0026, 0.00024, 0.14, 0.05, 0.04)
    flecks(px, (CYAN, MAGENTA), 0.25, 30, 0.22, 44)
    px.edges(None, 0.35, 0.0008)


def paint_roll(px, c, ends=None):
    a, b = np.asarray(ends[0]), np.asarray(ends[1])
    l = np.linalg.norm(b - a)
    t = (px.p - a) @ (b - a) / l
    P.cloth(px, c, "#38404F", 0.86, "twill", 0.0026, 0.00026, 0.14, 0.05, 0.04)
    for k in (0.31, 0.70):
        px.lay(px.on(np.abs(t - k * l) - 0.0058), CYAN, 0.6, lift=0.0008)
    m = (np.abs(px.n @ ((b - a) / l)) > 0.75) * 1.0
    r = np.linalg.norm(px.p - a - np.outer(t, (b - a) / l), axis=1)
    px.lay(m, "#8D8468", 0.9)
    px.groove(np.where(m > 0, np.abs(r / 0.0055 % 1 - 0.5) * 0.0055, 1), 0.0014, 0.0008, 0.6)
    flecks(px, (YELLOW, MAGENTA), 0.25, 30, 0.22, 51)


def paint_brushes(px, c, rows=None):
    best = np.full(len(px.p), 9.0)
    t, tone, k = np.zeros(len(px.p)), np.zeros((len(px.p), 3)), np.zeros(len(px.p))
    for i, (a, b, colour, _) in enumerate(rows):
        a, b = np.asarray(a), np.asarray(b)
        s = np.clip((px.p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        d = np.linalg.norm(px.p - a - np.outer(s, b - a), axis=1)
        m = d < best
        best[m], t[m], tone[m], k[m] = d[m], s[m], lin(colour), i
    wood = np.array([lin(w) for w in ("#C98B45", "#7A2F2A", "#2F5D8C", "#D9A860", "#2E2B2E")])[k.astype(int) % 5]
    g = noise(px.p * [1, 1, 0.2], 420, 2, 0.6, 3)
    px.base("#808080", 0.32)
    px.lay(np.ones(len(t)), wood * (1 + 0.3 * g)[:, None])
    px.lay(px.on((np.abs(t - 0.055) - 0.05) * 0.25), tone, 0.35)                                                                         # painted end
    m = (t > 0.61) & (t < 0.788)
    px.lay(m * 1.0, "#C9CCD2", 0.25, 0.95)
    px.h -= 0.0003 * m * (np.sin(t * 160) > 0.6)
    n = noise(px.p * [1, 1, 0.15], 900, 2, 0.6, 5)
    px.lay((t >= 0.788) * 1.0, lin("#C9A777")[None] * (1 + 0.5 * n)[:, None], 0.75)
    px.lay(smoothstep(0.83, 0.87, t + 0.03 * n) * 0.95, tone * (1 + 0.25 * n)[:, None], 0.38)


def paint_pencil(px, c, ends=None):
    a, b = np.asarray(ends[0]), np.asarray(ends[1])
    t = (px.p - a) @ (b - a) / ((b - a) @ (b - a))
    px.base(YELLOW, 0.35)
    px.lay((t < 0.095) * 1.0, "#E3C08E", 0.7).lay((t < 0.035) * 1.0, INK, 0.5)
    px.lay((t > 0.90) * 1.0, "#C9CCD2", 0.3, 0.9).lay((t > 0.945) * 1.0, "#E98AA0", 0.7)


def paint_case(px, c):
    q = flat(px.p)
    n = px.n @ FRAME.T
    x, y, z = q.T
    a_, d_, h_ = SIZE
    px.base("#23252D", 0.52).vary(0.05, 9)
    d, g, _ = cells(px.p, 520, 6)
    px.h -= 0.00016 * smoothstep(0.18, 0.0, g)
    s = np.maximum(np.abs(x) - a_, np.abs(z) - h_)
    out = (n[:, 1] > 0.6) & (s < -0.017)
    # The picture: our own, big enough to be read from the other side of the quad.
    px.lay(out * px.on(np.hypot(x - 0.034, z - 0.066) - 0.126), MAGENTA, 0.34, lift=0.0003)
    ring = np.maximum(np.abs(np.hypot(x + 0.070, z + 0.098) - 0.098) - 0.019, z + 0.098 - 0.4 * (x + 0.070))
    px.lay(out * px.on(ring), CYAN, 0.34, lift=0.0004)
    k = P.strokes(x, z, [[(-0.150, 0.215), (0.168, -0.205)]], 0.0125, False)
    px.lay(out * px.on(k), YELLOW, 0.34, lift=0.0005)
    dots = np.hypot(((x - 0.078) / 0.024 + 0.5) % 1 - 0.5, ((z + 0.196) / 0.024 + 0.5) % 1 - 0.5) * 0.024 - 0.0056
    px.lay(out * px.on(dots) * (np.abs(x - 0.114) < 0.048) * (np.abs(z + 0.172) < 0.036), WHITE, 0.4)
    px.lay(out * px.on(np.abs(np.hypot(x + 0.115, z - 0.150) - 0.034) - 0.0045), WHITE, 0.4, lift=0.0003)
    for u, l, colour, seed in ((0.012, 0.075, MAGENTA, 2), (0.068, 0.045, MAGENTA, 7), (0.094, 0.105, MAGENTA, 5)):                             # still wet
        px.lay(out * px.on(run(x - u, z - 0.066 + np.sqrt(max(0.126 ** 2 - (u - 0.034) ** 2, 0)) - 0.004, l, 0.0052, seed)), colour, 0.28, lift=0.0006)
    rim = px.on(np.abs(s + 0.0080) - 0.0088) * (np.abs(n[:, 1]) > 0.3)
    px.lay(rim, "#D9CDB2", 0.80)
    px.stitches(np.where(np.abs(n[:, 1]) > 0.5, s + 0.0125, 1), x + z, color="#4A4438")
    zp = (np.abs(y) < 0.0042) & (s > -0.006)
    px.lay(zp * 1.0, "#A9ADB8", 0.35, 0.8)
    px.col *= (1 - 0.4 * zp * (np.sin((x + z) * 2 * np.pi / 0.0044) < 0))[:, None]
    m = px.on(a_ + h_ - 0.060 - np.abs(x) - np.abs(z))
    px.lay(m, "#C2C5CC", 0.26, 0.92)
    px.lay(px.on(np.hypot(np.abs(x) - a_ + 0.013, np.abs(z) - h_ + 0.013) - 0.0032) * m, "#6C6F78", 0.35, 0.9, -0.0004)
    px.lay(smoothstep(h_ + 0.004, h_ + 0.008, z), "#17181D", 0.55)
    px.lay(smoothstep(0.35, 0.12, px.ao) * 0.5, "#0D0E12", 0.7)
    px.edges("#6A6D78", 0.30, 0.0007).grit(0.03)


def paint_sheets(px, c):
    q = flat(px.p)
    k = np.where(q[:, 1] > 0.002, 0, np.where(q[:, 1] > -0.003, 1, 2))
    px.base(WHITE, 0.75)
    px.lay((k == 0) * 1.0, YELLOW).lay((k == 2) * 1.0, CYAN)
    px.lay(px.on(np.abs((q[:, 0] * 0.8 + q[:, 2]) / 0.022 % 1 - 0.5) * 0.022 - 0.0034) * (k == 1), MAGENTA, 0.7)
    px.vary(0.03, 20).grit(0.02)


def paint_strap(px, c):
    P.cloth(px, c, "#23262F", 0.74, "rib", 0.0032, 0.00030, 0.16, 0.04, 0.03)
    s = np.abs((px.p - [-0.036, 0, 1.340]) @ unit((0.887, 0, -0.461)))
    px.lay(px.on(s - 0.0058), CYAN, 0.7, lift=0.0002)
    px.stitches(s - 0.0142, px.p[:, 2] * 1.13, color="#7A8090")
    f = px.p[:, 1] > 0
    z = px.p[:, 2] - 1.215
    k = np.maximum(s - 0.0200, np.abs(z) - 0.0150) * 1.0
    px.lay(px.on(k) * f, "#14151A", 0.32, 0.0, 0.0024)
    px.lay(px.on(np.maximum(s - 0.0120, np.abs(np.abs(z) - 0.0065) - 0.0022)) * f, "#05060A", 0.4, 0.0, -0.0020)


def paint_beret(px, c):
    m, R = band_plane(c)
    P.cloth(px, c, MAGENTA, 0.96, None, vary=0.08, grit=0.05)
    n = noise(px.p, 120, 4, 0.65, 31)
    k = noise(px.p, 420, 2, 0.6, 32)
    px.col *= (1 + 0.20 * n + 0.10 * k)[:, None]
    px.h += 0.00035 * n
    px.edges(lin("#F07FB0"), 0.30, 0.0012)
    up = (px.p - m) @ R[2]
    b = px.on(np.abs(up) - 0.0125)
    a = np.arctan2(px.p[:, 1] - m[1], px.p[:, 0])
    px.lay(b, lin(MAGENTA) * 0.42, 0.85)
    P.ribs(px, b, a * 0.092, 0.0050, 0.0005, 0.18)
    px.groove(up - 0.0130, 0.0030, 0.0012, 0.45)
    # An enamel pin with a drop of cyan on it.
    q = (px.p - m) @ R.T
    p = np.hypot(q[:, 0] + 0.075, q[:, 2] - 0.0)
    f = q[:, 1] > 0.04
    px.lay(px.on(p - 0.0105) * f, "#D9B45A", 0.22, 0.95, 0.0016).lay(px.on(p - 0.0086) * f, CYAN, 0.18, 0.0).lay(px.on(np.hypot(q[:, 0] + 0.078, q[:, 2] - 0.0028) - 0.0024) * f, WHITE, 0.2)


def paint_wide(px, c, **o):
    P.trousers(px, c, **o)
    q, p = px.q, px.p
    L = np.asarray(o["line"])[::-1]
    m = q[:, :2] - np.stack([np.interp(q[:, 2], L[:, 2], L[:, k]) for k in (0, 1)], 1)
    u = np.arctan2(m[:, 0], m[:, 1]) * 0.115
    right = p[:, 0] > 0
    px.edges(lin("#F284B4"), 0.28, 0.0014)
    splashes(px, u, ((0.030, 0.430, 0.032, CYAN, 41, 0.070), (-0.110, 0.360, 0.024, YELLOW, 43, 0.0), (0.200, 0.330, 0.028, WHITE, 47, 0.050), (0.290, 0.700, 0.024, CYAN, 49, 0.06)), right * 1.0)
    splashes(px, u, ((-0.020, 0.335, 0.030, YELLOW, 53, 0.040), (0.090, 0.470, 0.036, WHITE, 57, 0.080), (0.260, 0.420, 0.030, CYAN, 59, 0.060), (-0.240, 0.600, 0.026, YELLOW, 61, 0.05)), ~right * 1.0)
    flecks(px, (WHITE, CYAN, YELLOW), 0.26, 19, 0.22, 25, smoothstep(0.75, 0.45, q[:, 2]) * 1.0)


def paint_socks(px, c):
    a = np.arctan2(px.q[:, 0] - c.j["shin_r"][0] - 0.02, px.q[:, 1] + 0.05)
    P.cloth(px, c, CYAN, 0.88, None, vary=0.05, grit=0.03)
    P.ribs(px, np.ones(len(a)), a * 0.050, 0.0056, 0.0006, 0.25)
    z = px.q[:, 2]
    px.lay(px.on(np.abs(z - 0.205) - 0.0085), YELLOW, 0.88).lay(px.on(np.abs(z - 0.250) - 0.0085), YELLOW, 0.88)


def paint_tops(px, c, form=None, **o):
    P.shoe(px, c, form=form, **{**o, "upper": WHITE, "sole": "#F6F4EC", "lace": CYAN, "accent": MAGENTA, "toe": YELLOW, "tread": "#B98A52", "material": "canvas"})
    fo, A = c.foot_frame()
    a, f, u = ((px.p - fo) @ A.T).T
    k = form
    up = (u > k["ledge"] + 0.002) * 1.0
    side = np.abs(px.n @ A[0]) > 0.5
    px.lay(px.on(np.maximum(np.abs(a) - 0.0100, f - k["x0"] - 0.022)) * up, MAGENTA, 0.6, lift=0.0010)                                       # strip on the heel
    r = np.hypot(f - 0.012, u - k["rim"] + 0.045)
    px.lay(px.on(r - 0.0215) * side * up, "#F8F6F0", 0.5, lift=0.0010).lay(px.on(np.abs(r - 0.0195) - 0.0014) * side * up, INK, 0.5)           # patch with a drop as our own mark
    t = np.clip((u - k["rim"] + 0.045 + 0.009) / 0.024, 0, 1)
    drop = np.abs(f - 0.012) - 0.0090 * np.sqrt(np.clip(1 - (2 * np.minimum(t, 0.5) - 1) ** 2, 0, 1)) * np.where(t > 0.5, 1 - (t - 0.5) * 2, 1)
    px.lay(px.on(drop) * (np.abs(u - k["rim"] + 0.045 - 0.003) < 0.0118) * side * up, CYAN, 0.4)
    # Drawn on in dull lectures: an eye, a spiral, lightning, waves, and a face on each toe that looks at whoever stands in front.
    line = lambda d, half=0.0011: px.on(np.abs(d) - half)
    x, z = f - 0.082, u - 0.064
    lid = np.hypot(x, np.abs(z) + 0.0085) - 0.0165
    ink = np.maximum(line(lid), px.on(np.hypot(x, z) - 0.0042))
    for i in (-1, 0, 1):
        ink = np.maximum(ink, px.on(P.strokes(x, z, [[(0.0065 * i, 0.0105 - abs(i) * 0.0015), (0.0095 * i, 0.0160 - abs(i) * 0.002)]], 0.0010, False)))
    x, z = f - 0.112, u - 0.050
    t, d = np.arctan2(z, x) / (2 * np.pi), np.hypot(x, z)
    ink = np.maximum(ink, line(((d / 0.0048 - t) % 1 - 0.5) * 0.0048, 0.0010) * (d < 0.0125))
    ink = np.maximum(ink, px.on(P.strokes(f, u, [[(0.056, 0.088), (0.049, 0.076), (0.056, 0.076), (0.047, 0.062)]], 0.0012, False)))
    ink = np.maximum(ink, line(u - k["ledge"] - 0.009 - 0.0036 * np.sin(f * 2 * np.pi / 0.0125), 0.0012) * (f > 0.0) * (f < k["bend"] + 0.022))
    px.lay(ink * side * up, INK, 0.45)
    y, top = f - k["bend"] - 0.050, px.n @ A[2] > 0.25
    face = np.maximum(px.on(np.hypot(np.abs(a) - 0.0085, y * 0.7) - 0.0026), line(np.hypot(a, y - 0.001) - 0.0150, 0.0013) * (y > 0.0055))
    px.lay(face * top * up, INK, 0.45)
    flecks(px, (CYAN, MAGENTA, YELLOW), 0.34, 42, 0.26, 71)
