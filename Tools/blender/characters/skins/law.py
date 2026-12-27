"""Moot Point, School of Law: long purple coat with shoulder cape, ivory hijab, charcoal waistcoat, a huge gavel on the back and casebooks at the hip."""
import numpy as np

from kit import hair as K
from kit import paint as P
from kit import wear as W
from kit.geo import join, smoothstep, tube
from kit.paint import lin, noise
from kit.sdf import V, billow, box, charts, cone, ell, folded, push, smax, smin, solid, tidy

PURPLE, IVORY, CHARCOAL, GOLD = "#4F2380", "#F3EFE4", "#34363D", "#C9A24B"
CLOSE = 1.075
RING = dict(rx=0.107, ry=0.100, y0=0.004, base=1.40, slope=0.30, flare=0.10)
UP = np.array([0.42, 0.0, 0.907])
MID = np.array([0.000, -0.205, 1.225])


def build(H):
    from kit import ops
    from kit.part import Part
    tone = "#C68E63"
    parts = [H.head(2200, scalp=0.04, ears=False, density=2.1, tone=tone, brows="#1A120D", brow=1.15, blush=1.0), H.eyes(iris=lin("#3A2110")), H.lashes(0.0044), H.teeth(), H.hand(620, tone=tone)]
    parts += hijab(H)
    top = lambda q: q[:, 2] + 0.30 * q[:, 1]
    stand = lambda q, d: smax(d, top(q) - 1.440, 0.003)
    # Coat: fitted waist, wide skirt with a slit in front.
    gap = lambda z: np.where(z > CLOSE, (z - CLOSE) * 0.26, np.where(z < 0.80, (np.maximum(0.80 - z, 0) / 0.46) ** 1.3 * 0.075, -0.02))
    coat, co = W.top(H, "coat", 0.018, ((0.335, 0.272, 0.246), (0.62, 0.230, 0.204), (0.88, 0.190, 0.160), (1.03, 0.137, 0.120), (1.24, 0.158, 0.136)), ((7, 0.0095, 0.4, 2), (4, 0.007, 1.0, -3)), 0.335, 1.90, (0.062, 0.056, 0.047),
                     RING, gap, shape=stand, folds=(0.0035, 0.0070), tris=3300, weigh=(14, 12), paint="coat")
    parts.append(coat)

    def cape(q):
        a = np.arctan2(q[:, 1], q[:, 0] - 0.05)
        e = ell(q, (0.120, -0.006, 1.375), (0.158, 0.132, 0.122))
        return smax(smin(co(q) - 0.012, e, 0.03), top(q) - 1.448, 0.003) - 0.0050 * smoothstep(1.36, 1.24, q[:, 2]) * np.cos(9 * a + 0.6)
    edge = lambda q: q[:, 2] - 1.232 - 0.10 * np.maximum(0.10 - q[:, 0], 0)
    g = W.shell(cape, (-0.44, -0.22, 1.18), (0.44, 0.24, 1.56), 0.0044, [edge, lambda q: W.neck_ring(q, **RING), lambda q: np.maximum(q[:, 0] - 0.050 - 0.24 * (1.45 - q[:, 2]), -q[:, 1])])
    W.crumple(g, H, 0.004, 0.0, 5, 1.20, 1.50)
    low = ops.decimate(g, 1000)
    W.pattern(low, 9.0, split=True, least=0.03)
    parts.append(Part("cape", H.weigh(low, 14, 5), g, paint="cape", front=0.012, back=0.012))
    both = lambda q: np.where(edge(q) > -0.002, np.minimum(co(q), cape(q)), co(q))
    lap = W.lapels(H, both, CLOSE - 0.004, 1.350, 0.150, 0.103, 1.418, hole=lambda q: W.neck_ring(q, **{**RING, "flare": 0.0}), back=0.044, tris=640, height=0.0100, paint="lapels", density=1.1)
    W.ride(lap, *parts[-2:])
    W.hollow(coat, parts[-1], reach=0.030, margin=0.012)
    W.hollow(parts[-1], lap, reach=0.020)
    parts.append(lap)
    vest, _ = W.shirt_front(H, 0.008, 0.096, 0.98, 1.36, paint="vest")
    parts.append(W.ride(vest, coat, free=(0.014, 0.040)))
    parts.append(W.strap(co, H, (0, 0, 1.026), (0, 0, 1), 0.040, name="belt", tris=420, paint="belt", height=0.0060))
    parts.append(W.buttons(co, H, [(-0.004, 0.945), (-0.004, 0.865)], 0.0105, color=GOLD, rough=0.3, metal=0.9))
    parts.append(W.trousers(H, thigh=0.090, knee=0.088, hem=0.098, floor=0.030, top=0.98, stack=0.5, folds=0.8, tris=1100, color=CHARCOAL, weave="twill", crease=0.004))
    parts.append(W.shoes(H, "boot", heel=0.016, thick=0.010, toe=0.017, upper="#1A1A1E", sole="#121214", lace="#1A1A1E", tris=480))
    parts += gavel() + books(co)
    return parts, {}


def hijab(H):
    from kit import ops
    from kit.part import Part
    c, m, n, f, ear = K.center(H), H.p("menton"), H.j["neck"], H.p("glabella"), H.marks["ear_r"]
    top, bot = f[2] + 0.040, m[2] - 0.0015
    zc, hz = (top + bot) / 2, (top - bot) / 2

    def face(q):
        w = np.interp(q[:, 2], [bot, zc - 0.03, zc + 0.03, top], [0.050, 0.0575, 0.0615, 0.057])
        k = (np.sqrt((np.abs(q[:, 0]) / w) ** 2.2 + (np.abs(q[:, 2] - zc) / hz) ** 2.2) - 1) * 0.056
        return np.maximum(k, ear[1] + 0.020 - q[:, 1])

    def scarf(q):
        d = ell(q, c + V(0, -0.018, 0.012), (0.0955, 0.119, 0.115))                                  # hair pinned up below it, so the back is full
        d = smin(d, cone(q, V(0, ear[1] - 0.006, ear[2] + 0.004), V(0, n[1] + 0.004, n[2] - 0.045), 0.0925, 0.088), 0.035)
        d = smin(d, H.dist(q, 14) - 0.0065, 0.012)
        d = smin(d, cone(q, V(0, m[1] - 0.056, m[2] - 0.022), V(0, m[1] - 0.052, n[2] - 0.060), 0.057, 0.078), 0.028)
        d = smin(d, np.maximum(np.maximum(H.dist(q, 14) - 0.030, np.abs(q[:, 0]) - 0.086), q[:, 2] - n[2] + 0.02), 0.02)
        k = face(q)
        w = smoothstep(0.030, 0.003, k)
        return np.minimum(d * (1 - w) + (H.dist(q, 1) - 0.0022) * w, np.where(q[:, 1] > ear[1] + 0.012, H.dist(q, 2) - 0.0030, 1)) - 0.0045 * np.exp(-((k - 0.010) / 0.0050) ** 2)
    low_edge = lambda q: np.minimum(q[:, 2] - np.where(q[:, 1] > 0.02, 1.262 + 1.15 * np.abs(q[:, 0]), n[2] - 0.085), 0.108 + np.maximum(q[:, 2] - n[2] - 0.02, 0) - np.abs(q[:, 0]))
    g = W.shell(scarf, (-0.17, -0.20, 1.23), (0.17, 0.26, H.p("crown")[2] + 0.05), 0.0036, [face, low_edge])
    k, z, x = face(folded(g.v)), g.v[:, 2], g.v[:, 0]
    a = np.arctan2(x, g.v[:, 1] - 0.03)
    f1 = billow(np.stack([k * 26 + 0.5 * np.cos(a), z * 3, a * 0.6], 1), 4)                        # pleats that follow the face
    s = z + 0.62 * x + 0.10 * np.cos(a * 2)                                                        # drawn across from the pin at her right temple
    f2 = billow(np.stack([s * 27, a * 0.8, z * 0], 1), 6)
    push(g, f1 * 0.0060 * smoothstep(0.006, 0.016, k) * smoothstep(0.10, 0.03, k) + f2 * 0.0150 * smoothstep(m[2] + 0.045, m[2] - 0.015, z)).smooth(1, 0.5)
    low = ops.decimate(g, 1700, np.maximum(0.4, 0.95 * smoothstep(0.016, 0.004, np.abs(face(folded(g.v))))), factor=0.3)
    nn = low.normals()[np.where(low.f < 0, low.f[:, [2]], low.f)].mean(1)
    tidy(low, np.where(nn[:, 1] < -0.15, 0, np.where(nn[:, 0] > 0, 1, 2)), 0.04)
    pin = W.disc(W.onto(scarf, 0.060, m[2] - 0.012, lift=0.005), (0.6, 0.8, 0.1), 0.0048, 0.0035, 10)
    return [Part("hijab", H.weigh(low, 8, 3), g, paint="hijab", front=0.010, back=0.012, density=1.15, face=[bot, zc, hz, top]), Part("pin", W.rigid(pin, "neck"), None, group="hard", paint="plain", color=GOLD, rough=0.25, metal=1.0, drop=1)]


def gavel():
    from kit.part import Part
    side = np.array([UP[2], 0, -UP[0]])
    top = MID + UP * 0.305
    s = np.array([-0.112, -0.110, -0.104, -0.076, -0.071, -0.066, 0.066, 0.071, 0.076, 0.104, 0.110, 0.112])
    r = np.array([0.030, 0.052, 0.058, 0.058, 0.0515, 0.050, 0.050, 0.0515, 0.058, 0.058, 0.052, 0.030])
    head = tube(top + side * s[:, None] * 1.28, r * 1.28, 14, up=(0, 1, 0))
    t = np.array([-0.40, -0.395, -0.365, -0.34, -0.20, 0.0, 0.21, 0.25])
    grip = tube(MID + UP * t[:, None], [0.012, 0.0195, 0.022, 0.0165, 0.0180, 0.0155, 0.0155, 0.022], 8, up=(0, 1, 0))
    for i, g in enumerate((head, grip)):
        g.fa["panel"] = np.zeros(len(g.f), int)
    k = dict(group="hard", paint="wood", density=0.8, drop=3)
    return [Part("gavel", W.rigid(head, "back"), None, grain=side.tolist(), middle=top.tolist(), bands=[-0.091, 0.091], **k), Part("handle", W.rigid(grip, "back"), None, grain=UP.tolist(), middle=MID.tolist(), bands=[0.225], **k)]


BOOK = np.array([-0.158, -0.208, 0.930])
_n = np.array([-0.55, -0.835, 0.0])
FRAME = np.stack([np.array([0.835, -0.55, 0.0]), _n, np.array([0, 0, 1.0])])


def books(co):
    from kit import ops
    from kit.part import Part

    def f(p):
        q = (p - BOOK.astype(np.float32)) @ FRAME.T.astype(np.float32)
        d = None
        for i, (w, h, o) in enumerate(((0.068, 0.094, 0.0), (0.063, 0.100, 0.004), (0.070, 0.090, -0.003))):
            c = V(o, (i - 1) * 0.0345, 0)
            e = np.minimum(box(q, c, (w - 0.004, 0.0140, h - 0.004), 0.002), np.minimum(np.minimum(box(q, c + V(0, 0.0148, 0), (w, 0.0022, h), 0.0015), box(q, c - V(0, 0.0148, 0), (w, 0.0022, h), 0.0015)), box(q, c - V(w - 0.004, 0, 0), (0.0045, 0.0165, h), 0.003)))
            d = e if d is None else np.minimum(d, e)
        for z in (-0.045, 0.045):
            d = np.minimum(d, box(q, (0, 0, z), (0.0735, 0.0545, 0.0085), 0.004))
        return d
    g = solid(f, BOOK - 0.15, BOOK + 0.15, 0.0026, 1)
    low = ops.decimate(g, 420)
    charts(low, 6, FRAME)
    return [Part("books", W.rigid(low, "hips"), g, group="hard", paint="books", front=0.006, back=0.006, density=0.9, drop=2)]


# ---------------------------------------------------------------- painting

def paint_coat(px, c, **o):
    x, y, z = px.p.T
    P.top(px, c, PURPLE, 0.84, "twill", 0.0022, 0.00018, 0.07, 0.06, 0.03, stitch=lin(PURPLE) * 1.7, **o)
    front, body = px.n[:, 1] > 0.1, px.q[:, 0] < 0.24
    px.groove(np.where(front & (z < CLOSE) & (z > 0.79), x + 0.013, 1), 0.0024, 0.0012, 0.5)
    px.groove(np.where(~front & body & (z < 1.36), x, 1), 0.0024, 0.0009, 0.45)
    px.groove(np.where(body & (z < 1.30), np.abs(x) - 0.104 - 0.05 * np.abs(z - 1.03), 1), 0.0022, 0.0006, 0.3)
    u, v = np.abs(x) - 0.128, z - 0.86 - 0.35 * (np.abs(x) - 0.128)
    s = np.maximum(np.abs(u) - 0.062, np.abs(v) - 0.021)
    px.h += 0.0013 * px.on(s) * (front & body)
    px.groove(np.where(front & body, s, 1), 0.0024, 0.0008, 0.45)
    px.lay(px.on(np.abs(z - 0.335 - 0.030) - 0.0028) * body, GOLD, 0.45, 0.4, 0.0004)
    t = c.arm(px.q)
    l = (1.90 - t) * np.linalg.norm(c.j["hand_r"] - c.j["forearm_r"])
    px.lay(px.on(np.abs(l - 0.052) - 0.0028) * ~body, GOLD, 0.45, 0.4, 0.0004)


def paint_cape(px, c, **_):
    P.cloth(px, c, PURPLE, 0.84, "twill", 0.0022, 0.00018, 0.07, 0.06, 0.03)
    q = px.q
    e = q[:, 2] - 1.232 - 0.10 * np.maximum(0.10 - q[:, 0], 0)
    px.lay(px.on(np.abs(e - 0.014) - 0.0032), GOLD, 0.45, 0.4, 0.0005)
    px.groove(np.where(np.abs(px.p[:, 0]) < 0.02, px.p[:, 0], 1), 0.0022, 0.0006, 0.3)


def paint_lapels(px, c, **_):
    P.cloth(px, c, PURPLE, 0.82, "twill", 0.0022, 0.00018, 0.07, 0.05, 0.03)
    px.edges(lin(PURPLE) * 1.7, 0.4)
    # Scales of justice, our own drawing, on her left lapel.
    x, z = -px.p[:, 0] - 0.088, px.p[:, 2] - 1.325
    d = P.strokes(x, z, [[(0, -0.012), (0, 0.012)], [(-0.012, 0.0085), (0.012, 0.0085)], [(-0.006, -0.012), (0.006, -0.012)]], 0.0013)
    for s in (-0.012, 0.012):
        d = np.minimum(d, np.maximum(np.hypot(x - s, z + 0.001) - 0.0058, z + 0.001))
    px.lay(px.on(d) * (px.n[:, 1] > 0), GOLD, 0.28, 1.0, 0.0012)


def paint_vest(px, c, **_):
    x, y, z = px.p.T
    P.cloth(px, c, CHARCOAL, 0.80, "twill", 0.0020, 0.00015, 0.08, 0.04, 0.03)
    px.groove(np.where(px.n[:, 1] > 0.2, x + 0.010, 1), 0.0020, 0.0008, 0.45)
    for k in range(6):
        px.lay(px.on(np.hypot(x, z - 1.03 - 0.062 * k) - 0.0058) * (px.n[:, 1] > 0.2), GOLD, 0.3, 0.9, 0.0012)


def paint_belt(px, c, **_):
    x, z = px.p[:, 0], px.p[:, 2] - 1.026
    P.leather(px, c, "#241A33", 0.42)
    px.stitches(np.abs(z) - 0.0155, np.arctan2(px.p[:, 1], x) * 0.16, color="#6B4FA0")
    f = px.n[:, 1] > 0.3
    r = np.maximum(np.abs(x) - 0.027, np.abs(z) - 0.018)
    px.lay(px.on(np.abs(r + 0.0035) - 0.0035) * f, GOLD, 0.25, 1.0, 0.0018).lay(px.on(np.maximum(np.abs(x + 0.004) - 0.018, np.abs(z) - 0.0016)) * f, GOLD, 0.25, 1.0, 0.0014)


def paint_hijab(px, c, face=(1.5, 1.6, 0.1, 1.7), **_):
    P.cloth(px, c, IVORY, 0.80, "twill", 0.0016, 0.00008, 0.035, 0.03, 0.02)
    bot, zc, hz, top = face
    w = np.interp(px.q[:, 2], [bot, zc - 0.03, zc + 0.03, top], [0.050, 0.0575, 0.0615, 0.057])
    k = (np.sqrt((px.q[:, 0] / w) ** 2.2 + (np.abs(px.q[:, 2] - zc) / hz) ** 2.2) - 1) * 0.056
    px.lay(px.on(np.where((px.p[:, 1] > 0.02) & (px.p[:, 2] > zc + 0.02), k - 0.0045, 1)), PURPLE, 0.8)            # band of the cap below it
    px.tint(1 - px.ao, np.array([0.78, 0.70, 0.62]))


def paint_books(px, c, **_):
    q = (px.p - BOOK) @ FRAME.T
    n = px.n @ FRAME.T
    i = np.clip(np.round(q[:, 1] / 0.0345 + 1), 0, 2).astype(int)
    d = np.abs(q[:, 1] - (i - 1) * 0.0345)
    px.base("#808080", 0.55)
    px.col[:] = np.stack([lin("#7A1F2B"), lin("#1F3A5F"), lin("#2F5D43")])[i]
    P.leather(px, c, px.col.copy(), 0.5, edge=0.4)
    pages = (d < 0.0128) & (q[:, 0] > -0.058)
    px.lay(pages, "#E9DFC4", 0.85)
    px.col[pages] *= (0.92 + 0.10 * np.sin(q[pages, 1] * 2 * np.pi / 0.0026))[:, None]
    spine = q[:, 0] < -0.058
    for z in (-0.070, -0.022, 0.022, 0.070):
        px.lay(px.on(np.abs(q[:, 2] - z) - 0.0018) * spine, GOLD, 0.3, 0.9, 0.0004)
    b = np.abs(np.abs(q[:, 2]) - 0.045) - 0.0088
    strap = px.on(b) * ((np.abs(q[:, 1]) > 0.0525) | (np.abs(q[:, 0]) > 0.0718))
    px.lay(strap, "#1B1A1E", 0.45)
    px.lay(px.on(np.maximum(np.abs(q[:, 0]) - 0.011, np.abs(b + 0.0088) - 0.012)) * (n[:, 1] > 0.7) * (np.abs(q[:, 1]) > 0.0525), GOLD, 0.25, 1.0, 0.001)
