"""Elevator Pitch, D'Amore-McKim School of Business: double-breasted camel blazer, ivory turtleneck, cropped navy trousers, loafers, a hard-shell briefcase on the back and a big gold watch."""
import numpy as np

from kit import hair as K
from kit import paint as P
from kit import props
from kit import wear as W
from kit.geo import smoothstep
from kit.paint import lin, noise
from kit.sdf import V, billow, box, charts, cone, ell, folded, path, push, smax, smin, solid, tidy

CAMEL, IVORY, NAVY, RED, GOLD, BROWN = "#C9A271", "#F1EBDD", "#1F2D4A", "#C8102E", "#D9AE48", "#3B2418"
BUTTON, HEM = 1.165, 0.828
RING = dict(rx=0.079, ry=0.078, y0=0.002, base=1.457, slope=0.30, flare=0.0, lean=0.30)


def build(H):
    tone = "#9A6540"
    parts = [H.head(2400, density=2.1, tone=tone, brows="#120E0C", brow=1.5, blush=0.7, hair="#17161A", hairline=0.056), H.eyes(iris=lin("#2C170B")), H.lashes(0.0034), H.teeth(), H.hand(660, tone=tone)]
    e, f, crown = H.marks["ear_r"], H.p("forehead"), H.p("crown")
    def long(q):                                             # short at the sides and behind, long on top and in front
        return 0.0048 + (0.005 + 0.017 * smoothstep(e[1] - 0.075, e[1] + 0.005, q[:, 1])) * smoothstep(e[2] + 0.046, e[2] + 0.078, q[:, 2])
    lift = lambda p, d: smin(d, ell(p, (0.004, f[1] - 0.030, f[2] + 0.030), (0.054, 0.046, 0.030)), 0.022)
    parts += K.cap(H, long, K.back(H, up=0.10, part=-0.02), 1000, clumps=0.0030, freq=46, line_=dict(forehead=0.056, temple=0.020, ear=0.034, nape=0.016), shape=lift, edge=26, edge_len=0.013,
                   color="#17161A", light="#3B393E", rough=0.58, streak="#E8D9A8", streak_at=(0.012, 0.034, H.p("crown")[1] + 0.01))
    gap = lambda z: np.where(z > BUTTON, (z - BUTTON) * 0.27, -0.02)
    rows = ((HEM, 0.196, 0.136, -0.122), (0.90, 0.190, 0.138, -0.126), (0.97, 0.178, 0.142, -0.121), (1.05, 0.158, 0.146, -0.096), (1.12, 0.152, 0.148, -0.086), (1.20, 0.170, 0.158, -0.093), (1.30, 0.198, 0.164, -0.114), (1.38, 0.201, 0.144, -0.118))
    jacket, jo = W.suit(H, rows, HEM, gap, ease=0.019, neck=RING, thigh=0.084, knee=0.066, wide=0.226, stand=1.504, slope=(0.10, 0.90, 0.012), paint="jacket")
    parts.append(jacket)
    lap = W.ride(W.lapels(H, jo, BUTTON - 0.004, 1.396, 0.148, 0.076, 1.466, hole=lambda q: W.neck_ring(q, **RING), back=0.043, edge=(1.504, (0.10, 0.90, 0.012)), tris=640, height=0.0074, peak=0.036, paint="lapels", density=1.1), jacket)
    W.hollow(jacket, lap)
    parts.append(lap)
    parts.append(W.buttons(jo, H, [(x, z) for x in (-0.050, 0.044) for z in (1.112, 1.018, 0.924)], 0.0108, color="#5A3A22", rough=0.3))
    parts += [W.ride(turtleneck(H), jacket, free=(0.014, 0.040)), W.trousers(H, bend=0.0050, thigh=0.084, knee=0.066, hem=0.057, floor=0.118, top=1.04, crease=0.0055, stack=0.0, folds=0.6, brk=0.0, tris=1300, color=NAVY, paint="slacks")]
    c = H.cage.centers()
    parts.append(H.skin("ankles", (c[:, 2] < 0.175) & (c[:, 2] > 0.045), 420, tone=tone))
    parts.append(W.shoes(H, "loafer", upper=BROWN, sole="#1A100A", tris=480))
    # Pocket square, watch, briefcase.
    from kit import ops
    from kit.part import Part
    c = W.onto(jo, -0.112, 1.338, lift=0.001)
    puff = lambda p: smax(np.minimum(np.minimum(ell(p, c + V(-0.014, 0, 0.006), (0.018, 0.0085, 0.024)), ell(p, c + V(0.004, 0.001, 0.012), (0.017, 0.0085, 0.024))), ell(p, c + V(0.020, 0.0015, 0.003), (0.015, 0.008, 0.020))), c[2] - 0.006 - p[:, 2], 0.001)
    g = solid(puff, c - 0.045, c + 0.045, 0.0020, 1)
    low = ops.decimate(g, 90)
    tidy(low, np.zeros(len(low.f), int))
    parts.append(Part("puff", H.weigh(low, 10, 0), g, paint="cloth", color=RED, rough=0.55, weave="twill", drop=1, density=1.2))
    parts += [W.cuffs(H, 1.80, 1.905, 0.0375, color=IVORY), watch(H), case()]
    return parts, {}


def turtleneck(H):
    from kit import ops
    from kit.part import Part
    nk, T = H.j["neck"], H.p("menton")[2] - 0.004
    top = lambda q: q[:, 2] + 0.30 * q[:, 1]

    def outer(q):
        d = smin(np.maximum(H.dist(q, 10) - 0.008, q[:, 2] - nk[2] + 0.012), cone(q, nk + V(0, -0.004, -0.05), nk + V(0, 0.018, 0.06), 0.066, 0.059), 0.02)      # not along the jaw
        d = smin(d, H.dist(q, 2) - 0.0065, 0.006)
        return d - 0.0045 * smoothstep(-0.046, -0.041, top(q) - T) * np.sqrt(np.clip((T - top(q)) / 0.008, 0, 1))
    region = lambda q: np.minimum(np.maximum(q[:, 0] - 0.12, 0.03 - q[:, 1]), np.hypot(q[:, 0], q[:, 1] - 0.005) - 0.094)
    g = W.shell(outer, (-0.16, -0.14, 1.08), (0.16, 0.24, 1.60), 0.0036, [lambda q: T - top(q), lambda q: -region(q), lambda q: q[:, 2] - 1.12])
    f = billow(np.stack([g.v[:, 0] * 10, g.v[:, 1] * 6, top(g.v) * 34], 1), 6)
    push(g, f * 0.0030 * smoothstep(1.40, 1.46, g.v[:, 2])).smooth(1, 0.5)
    low = ops.decimate(g, 620)
    tidy(low, (low.normals()[np.where(low.f < 0, low.f[:, [2]], low.f)].mean(1)[:, 1] > 0).astype(int), 0.03)
    return Part("knit", H.weigh(low, 10, 2), g, front=0.008, back=0.010, density=0.95, paint="knit", top=T)


def watch(H):
    from kit import ops
    from kit.part import Part
    a, b = H.j["forearm_l"], H.j["hand_l"]
    d = (b - a) / np.linalg.norm(b - a)
    o = b - d * 0.018
    n = np.cross(d, [0, 1.0, 0])
    n *= np.sign(n[2]) / np.linalg.norm(n)                                    # back of the hand: out and up
    ray = o + n * np.linspace(0, 0.06, 121)[:, None]
    top = ray[int(np.argmax(H.dist(folded(ray), 3) > 0))]

    def f(p):
        r = p - o.astype(np.float32)
        s = r @ d.astype(np.float32)
        rad = np.linalg.norm(r - s[:, None] * d.astype(np.float32), axis=1)
        band = np.maximum(np.maximum(np.abs(H.dist(folded(p), 3) - 0.0030) - 0.0026, np.abs(s) - 0.0105), rad - 0.055)
        t = p - top.astype(np.float32)
        h = t @ n.astype(np.float32)
        u = np.linalg.norm(t - h[:, None] * n.astype(np.float32), axis=1)
        face = smax(u - 0.0225, np.abs(h - 0.0055) - 0.0060, 0.002)
        dial = np.maximum(u - 0.0175, 0.0098 - h)
        return np.maximum(np.minimum(band, face), -dial)
    g = solid(f, o - 0.06, o + 0.06, 0.0016, 1)
    low = ops.decimate(g, 340)
    charts(low, 6, np.stack([d, np.cross(n, d), n]))
    return Part("watch", H.weigh(low, 6, 0), g, group="hard", paint="watch", front=0.004, back=0.004, density=1.6, drop=2, at=[top.tolist(), n.tolist(), d.tolist()])


CASE = np.array([0.0, -0.172, 1.215])
_a = np.radians(14)
AXES = np.array([[np.cos(_a), 0, np.sin(_a)], [0, 1.0, 0], [-np.sin(_a), 0, np.cos(_a)]])


def case():
    from kit import ops
    from kit.part import Part

    def f(p):
        q = (p - CASE.astype(np.float32)) @ AXES.T.astype(np.float32)
        clip = np.minimum(box(q, (-0.10, 0.046, 0.02), (0.022, 0.014, 0.075), 0.006), box(q, (0.10, 0.046, 0.02), (0.022, 0.014, 0.075), 0.006))
        return np.minimum(props.case_shape(q), clip)
    g = solid(f, CASE - 0.25, CASE + 0.25, 0.0032, 1)
    low = ops.decimate(g, 560)
    charts(low, 6, AXES)
    return Part("case", W.rigid(low, "back"), g, group="hard", paint="case", front=0.006, back=0.006, density=0.8, drop=3)


# ---------------------------------------------------------------- painting

def paint_jacket(px, c, **o):
    x, y, z = px.p.T
    P.suit(px, c, CAMEL, None, rough=0.84, scale=0.0022, shade=0.09, **o)
    front = px.n[:, 1] > 0.15
    body = px.q[:, 0] < c.j["upperarm_r"][0] + 0.05
    f = front & body
    edge = np.where(z > BUTTON - 0.045, (x - 0.076) + (z - BUTTON + 0.045) * 1.6, x - 0.076)                     # her left side lies over the right one
    px.h += 0.0016 * px.on(edge) * (f & (z < BUTTON) & (x > -0.02))
    px.groove(np.where(f & (z < BUTTON), edge, 1), 0.0026, 0.0010, 0.55).stitches(np.where(f & (z < BUTTON), edge + 0.006, 1), z, 0.004)
    u, v = np.abs(x) - 0.132, z - 0.945 + 0.10 * (np.abs(x) - 0.132)
    s = np.maximum(np.abs(u) - 0.060, np.abs(v) - 0.022)
    px.h += 0.0013 * px.on(s) * f
    px.groove(np.where(f, s, 1), 0.0022, 0.0007, 0.4).stitches(np.where(f, s + 0.004, 1), u + v, 0.004)
    u, v = x + 0.112, z - 1.326 - 0.12 * (x + 0.112)
    s = np.maximum(np.abs(u) - 0.046, np.abs(v) - 0.0095)
    px.h += 0.0010 * px.on(s) * f
    px.groove(np.where(f, s, 1), 0.0020, 0.0006, 0.4)
    px.groove(np.where(f & (z > 0.98) & (z < 1.28), np.abs(x) - 0.105 - 0.10 * np.abs(z - 1.10), 1), 0.0020, 0.0005, 0.28)          # darts that take in the waist
    t = c.arm(px.q)
    l = (1.86 - t) * np.linalg.norm(c.j["hand_r"] - c.j["forearm_r"])
    for k in range(4):
        px.lay(px.on(np.where(~body & (px.n[:, 1] < 0.2), np.hypot(l - 0.022 - 0.017 * k, (px.p[:, 1] + 0.012) * 1.0), 1) - 0.0062), "#5A3A22", 0.3, 0, 0.0010)


def paint_lapels(px, c, **_):
    P.cloth(px, c, CAMEL, 0.84, "twill", 0.0022, 0.00016, 0.09, 0.06, 0.03)
    px.edges(lin(CAMEL) * 1.35, 0.4)
    x, z = px.p[:, 0], px.p[:, 2]
    px.lay(px.on(np.maximum(np.abs(np.abs(x) - 0.108) - 0.010, np.abs(z - 1.398 - 0.25 * (np.abs(x) - 0.108)) - 0.0011)) * (px.n[:, 1] > 0) * (x < 0), "#8A6236", 0.8)
    px.lay(px.on(np.hypot(x + 0.106, z - 1.372) - 0.0062) * (px.n[:, 1] > 0), GOLD, 0.25, 1.0, 0.0012)


def paint_knit(px, c, top=1.52, **_):
    P.cloth(px, c, IVORY, 0.88, "knit", 0.0030, 0.00030, 0.10, 0.04, 0.03)
    t = px.p[:, 2] + 0.30 * px.p[:, 1] - top
    a = np.arctan2(px.p[:, 0], px.p[:, 1] - 0.004)
    P.ribs(px, smoothstep(-0.10, -0.085, t), a * 0.070, 0.0052, 0.0006, 0.16)
    px.groove(t + 0.0435, 0.0024, 0.0009, 0.35)


def paint_slacks(px, c, **o):
    P.trousers(px, c, **{**o, "color": NAVY, "weave": "twill", "scale": 0.0018, "shade": 0.06})
    px.groove(px.p[:, 2] - 0.158, 0.0024, 0.0010, 0.5)                                                              # turned-up hem


def paint_watch(px, c, at=None, **_):
    top, n, d = (np.asarray(v) for v in at)
    t = px.p - top
    h = t @ n
    r = t - np.outer(h, n)
    u, a = np.linalg.norm(r, axis=1), np.arctan2(r @ np.cross(n, d), r @ d)
    px.base(GOLD, 0.24, 1.0)
    s = (px.p - top) @ d
    link = np.abs(((np.arctan2((px.p - top) @ np.cross(n, d), h + 0.022) * 0.028) % 0.0060) - 0.0030)
    px.groove(np.where(u > 0.023, link - 0.0024, 1), 0.0016, 0.0006, 0.5).groove(np.where(u > 0.023, np.abs(np.abs(s) - 0.0045), 1), 0.0014, 0.0004, 0.4)
    dial = (u < 0.0180) & (h > 0.003)
    px.lay(dial, "#101A30", 0.12, 0.0)
    px.lay(px.on(np.maximum(np.abs(((a / (2 * np.pi) * 12 + 0.5) % 1) - 0.5) * u * 2 * np.pi / 12 - 0.0007, np.abs(u - 0.0145) - 0.0018)) * dial, "#F3E4B0", 0.3, 0.6)
    ang = lambda k: np.maximum(np.abs(r @ (np.cos(k) * np.cross(n, d) - np.sin(k) * d)) - 0.0008, -(r @ (np.cos(k) * d + np.sin(k) * np.cross(n, d))))
    px.lay(px.on(np.minimum(np.maximum(ang(0.6), u - 0.0085), np.maximum(ang(2.7), u - 0.0125))) * dial, "#F3E4B0", 0.3, 0.6)


def paint_case(px, c, **_):
    props.paint_case(px, (px.p - CASE) @ AXES.T)
