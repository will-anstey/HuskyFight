"""Second Shift, College of Professional Studies: sky-blue puffer vest over a rolled-up work shirt, tangerine beanie with pom-pom, long braid, tall roll-top pack with umbrella and steel mug."""
import numpy as np

from kit import hair as K
from kit import paint as P
from kit import wear as W
from kit.geo import join, smoothstep, tube
from kit.native import cells
from kit.paint import lin, noise
from kit.sdf import V, billow, box, charts, cone, ell, folded, path, push, smax, smin, solid, tidy

SKY, GRAY, CHARCOAL, TANGERINE = "#7FC6EE", "#C9CED4", "#3A3F47", "#FF7A14"
BAFFLE, LOW = 0.066, 0.835


def build(H):
    from kit import ops
    from kit.part import Part
    from rig import JOINTS
    tone = "#E0B48C"
    parts = [H.head(2300, density=2.1, tone=tone, brows="#241812", brow=1.25, blush=1.2, freckles=0.0, hair="#3B2A20", hairline=0.050), H.eyes(iris=lin("#2A180E")), H.lashes(0.0050), H.teeth(), H.hand(1000, wrist=0.84, tone=tone)]
    vest_, vo = vest(H)
    W.trunk(vest_[0], H)
    parts += vest_
    n, e, c, chin, sh = H.j["neck"], H.marks["ear_r"], K.center(H), H.p("menton"), H.j["upperarm_r"]
    # Work shirt: sleeves rolled above the elbow, tails below the vest.
    shirt, so = W.top(H, "shirt", 0.012, ((0.80, 0.188, 0.158), (1.00, 0.165, 0.150), (1.20, 0.168, 0.146)), ((7, 0.005, 0.7, 4), (4, 0.004, 0.0, -5)), lambda q: 0.795 + 0.05 * smoothstep(0.09, 0.19, q[:, 0]), 0.93, (0.060, 0.058, 0.055),
                      dict(rx=0.066, ry=0.062, base=1.375, slope=0.30, flare=0.0), shape=lambda q, d: smax(d, q[:, 2] + 0.30 * q[:, 1] - n[2] - 0.022, 0.004), folds=(0.005, 0.009), tris=1900, paint="shirt")
    # Below the vest the shirt moves with it and loses its hidden faces, or it comes through at the sides. The sleeve, which touches the vest under the arm, is told apart by its joints.
    f, own = np.where(shirt.low.f < 0, shirt.low.f[:, [2]], shirt.low.f), shirt.low.at["W"].copy()
    arm = own[:, [i for i, name in enumerate(JOINTS) if name.startswith(("upperarm", "forearm", "hand"))]].sum(1)
    k = (smoothstep(0.60, 0.25, arm) * smoothstep(n[2] - 0.02, n[2] - 0.08, shirt.low.v[:, 2]))[:, None]
    shirt.low.at["W"] = W.ride(shirt, vest_[0]).low.at["W"] * k + own * (1 - k)
    W.hollow(shirt, vest_[0], reach=0.060, margin=0.015, only=lambda q: 0.35 - arm[f].mean(1))
    parts.append(shirt)
    parts.append(rolled(H))
    parts.append(W.trousers(H, thigh=0.090, knee=0.073, hem=0.066, floor=0.034, top=0.96, stack=0.7, folds=0.9, tris=1300, color=CHARCOAL, paint="chinos"))
    parts.append(W.shoes(H, "runner", upper="#8E949B", sole=TANGERINE, lace="#F2F0EA", accent="#E4E7EA", stripe=TANGERINE, heel_tab=TANGERINE, tris=560))
    # Hair: pulled into one braid that lies over her left shoulder.
    start = np.array([-0.062, e[1] - 0.030, e[2] - 0.050])
    dark = dict(color="#3B2A20", light="#7A563C")
    parts += K.cap(H, 0.0075, K.towards(start), 520, line_=dict(forehead=0.050), **dark)
    chest = [W.onto(vo, x, z, lift=0.016) for x, z in ((-0.096, 1.255), (-0.094, 1.165), (-0.088, 1.075))]
    way = [start, start + V(-0.026, 0.012, -0.038), np.array([-0.118, 0.066, 1.385]), np.array([-0.108, 0.140, 1.325]), *chest]
    joints = [(1.33, "chest"), (n[2] + 0.02, "neck"), (chin[2] + 0.03, "head")]
    parts += K.braid(H, way, 0.026, tip=0.60, joints=joints, side=(1, 0.3, 0), tris=1100, **dark)
    t = chest[-1]
    parts += K.tail(H, [t + V(0, 0, 0.004), t + V(0.002, 0.002, -0.030), t + V(0.004, -0.004, -0.066)], [0.012, 0.017, 0.005], 160, name="brush", joints=joints, **dark)
    tie = tube([t + V(0, 0, 0.008), t + V(0, 0, -0.006)], 0.0165, 8, up=(0, 1, 0))
    parts.append(Part("tie", W.rigid(tie, "chest"), None, group="cloth", paint="plain", color=TANGERINE, rough=0.8, drop=2))
    parts += beanie(H) + pack(H, vo, vest_[0])
    return parts, {}


def vest(H):
    from kit import ops
    from kit.part import Part
    sh, n, chin = H.j["upperarm_r"], H.j["neck"], H.p("menton")
    way = np.array([0.90, 0, -0.42])
    p0 = sh + V(0.020, 0, 0.012)
    slope = lambda q: q[:, 2] + 0.05 * np.abs(q[:, 1])

    def hole(q):
        r = q - (sh + V(0, -0.004, -0.056))
        z = r[:, 2] + 0.35 * r[:, 0]
        ring = np.maximum((np.hypot(r[:, 1] / 0.074, z / 0.100) - 1) * 0.074, 0.115 - q[:, 0])
        return np.minimum(np.minimum(ring, np.where(q[:, 2] > 1.27, -(q - p0) @ way, 1.0)), 0.224 - q[:, 0])

    def puffy(q, d):
        neck = cone(q, n + V(0, 0.000, -0.06), n + V(0, 0.022, 0.05), 0.104, 0.088)                                  # stand-up collar
        d = smin(d, neck, 0.03)
        s = np.abs(np.sin(np.pi * (slope(q) - LOW) / BAFFLE))
        d = d - 0.0130 * np.sqrt(s) + 0.002
        return smax(d, q[:, 2] + 0.42 * q[:, 1] - (chin[2] + 0.012), 0.012)
    gap = lambda z: np.where(z > 1.30, 0.004 + (z - 1.30) * 0.34, 0.004 + np.maximum(1.02 - z, 0) ** 1.4 * 0.35)
    v, vo = W.top(H, "vest", 0.024, ((LOW, 0.196, 0.172), (0.98, 0.200, 0.180), (1.20, 0.198, 0.172)), ((3, 0.004, 0.4, 2),), LOW, None, neck=dict(rx=0.074, ry=0.070, y0=0.006, base=1.36, slope=0.2, flare=0.10), opening=gap, hole=hole, shape=puffy,
                  folds=(0.0, 0.0), tris=2700, weigh=(12, 4), paint="vest")
    g = v.high
    q = folded(g.v)
    s = np.abs(np.sin(np.pi * (slope(g.v) - LOW) / BAFFLE))
    a = np.arctan2(g.v[:, 0], g.v[:, 1])
    k = billow(np.stack([a * 5.5, slope(g.v) * 7, a * 0 + np.floor((slope(g.v) - LOW) / BAFFLE) * 3.7], 1), 9)       # gathers that start at the seams
    push(g, k * 0.0055 * (1 - s) ** 0.6 * (0.35 + s))
    v.high = g.smooth(1, 0.4)
    return [v], vo


def rolled(H):
    from kit.part import Part
    a, b, c = (H.j[k] for k in ("upperarm_r", "forearm_r", "hand_r"))
    at = lambda t: a + (b - a) * t if t < 1 else b + (c - b) * (t - 1)
    t = [0.83, 0.835, 0.85, 0.89, 0.925, 0.945, 0.985, 1.005, 1.008, 1.0]
    r = [0.052, 0.0585, 0.0615, 0.0620, 0.0600, 0.0625, 0.0625, 0.0600, 0.0560, 0.0500]
    g = tube([at(x) for x in t], r, 14, up=(0, 0, 1), caps=False)
    g.fa["panel"] = np.zeros(len(g.f), int)
    return Part("roll", H.weigh(g, 6, 1), None, mirror=True, density=0.8, paint="cloth", color=GRAY, rough=0.85, weave="twill", scale=0.002)


def beanie(H):
    from kit import ops
    from kit.part import Part
    c, f, e, crown = K.center(H), H.p("glabella"), H.marks["ear_r"], H.p("crown")
    brim = lambda q: q[:, 2] - (f[2] + 0.020 - 0.42 * np.maximum(f[1] - 0.02 - q[:, 1], 0) + 0.10 * np.maximum(0.03 - q[:, 1], 0))

    def f_(q):
        d = smin(H.dist(q, 10) - 0.013, ell(q, c + V(0, -0.020, 0.028), (0.093, 0.112, 0.112)), 0.02)
        b = brim(q)
        return d - 0.0070 * smoothstep(0.044, 0.039, b) * np.sqrt(np.clip(np.minimum(b + 0.002, 0.046 - b) / 0.010, 0, 1))
    g = W.shell(f_, (-0.15, -0.17, e[2] - 0.09), (0.15, 0.22, crown[2] + 0.07), 0.0036, [brim])
    k = billow(np.stack([g.v[:, 0] * 9, g.v[:, 1] * 9, g.v[:, 2] * 16], 1), 4)
    push(g, k * 0.0045 * smoothstep(0.05, 0.09, brim(g.v)))
    lowp = ops.decimate(g, 780)
    nn = lowp.normals()[np.where(lowp.f < 0, lowp.f[:, [2]], lowp.f)].mean(1)
    tidy(lowp, np.where(nn[:, 2] > 0.75, 2, (nn[:, 1] > 0).astype(int)), 0.04)
    hat = Part("beanie", W.rigid(lowp, "head"), g, paint="beanie", front=0.010, back=0.010, line=[float(f[2] + 0.020), float(f[1] - 0.02)])
    top = np.array([0, c[1] - 0.030, crown[2] + 0.052])
    pom = K.lump(H, top, (0.050, 0.050, 0.046), flow=lambda p: p - top + V(0.3, 0.1, 0.2) * 0.02, tris=300, clumps=0.0, name="pom", color="#F06A08", light="#FF9A48", contrast=0.45, curl=85, rough=0.9)
    g = pom[0].high
    d, _, r = cells(g.v.astype(np.float32), 85, 3)                                                                  # ends of the yarn
    g.v = g.v + g.normals() * (0.0085 * (0.5 - np.clip(d, 0, 1.1)) * (0.7 + 0.6 * r))[:, None]
    return [hat] + pom


PACK = np.array([0.0, -0.248, 1.165])


def pack(H, vo, vest_):
    from kit import ops
    from kit.part import Part

    def f(p):
        q = p - PACK.astype(np.float32)
        d = box(q, (0, 0.010, 0.0), (0.150, 0.078, 0.245), 0.045)
        d = smin(d, box(q, (0, -0.070, -0.090), (0.118, 0.034, 0.120), 0.028), 0.012)                                 # front pocket
        d = smin(d, path(q, [(-0.140, 0.008, 0.262), (0.140, 0.008, 0.262)], [0.036, 0.036]), 0.016)                  # rolled closure
        for s in (-1, 1):
            d = smin(d, box(q, (s * 0.155, 0.004, -0.130), (0.030, 0.052, 0.090), 0.026), 0.010)                       # side pockets
            d = np.minimum(d, box(q, (s * 0.080, -0.078, 0.085), (0.0125, 0.012, 0.120), 0.004))
        return d
    g = solid(f, PACK - V(0.24, 0.16, 0.30), PACK + V(0.24, 0.13, 0.33), 0.0042, 2)
    q = g.v - PACK
    k = billow(np.stack([q[:, 0] * 10, q[:, 1] * 10, q[:, 2] * 16 + 5 * np.abs(q[:, 0])], 1), 5)
    push(g, k * 0.0070 * smoothstep(0.30, 0.10, np.abs(q[:, 2])))
    low = ops.decimate(g, 1000)
    charts(low, 6)
    out = [Part("pack", W.rigid(low, "back"), g, group="cloth", paint="pack", front=0.010, back=0.012, density=0.8)]
    # Shoulder straps over the vest.
    def region(q):
        x = 0.100 - 0.10 * np.maximum(q[:, 2] - 1.30, 0) + 1.0 * np.maximum(1.10 - q[:, 2], 0)
        w = 0.0205 - 0.006 * smoothstep(1.13, 1.09, q[:, 2])
        return np.maximum(np.maximum((np.abs(q[:, 0] - x) - w) * np.where(q[:, 2] < 1.10, 0.75, 1.0), 0.955 - q[:, 2]), -0.075 - q[:, 1])
    out.append(W.ride(W.plate(vo, region, (-0.25, -0.16, 0.93), (0.25, 0.28, 1.50), "straps", 560, height=0.0095, step=0.0032, H=H, paint="strap", edge=0.006), vest_))
    # Umbrella and travel mug in the side pockets, a red light on the pocket.
    u = PACK + V(0.186, 0.004, -0.10)
    s = np.array([-0.08, 0.10, 0.12, 0.30, 0.40, 0.41, 0.43])
    body = tube(u + V(0, 0, 1) * s[:, None], [0.020, 0.025, 0.027, 0.022, 0.011, 0.006, 0.005], 9, up=(0, 1, 0))
    hook = tube(u + np.array([(0, 0, 0.42), (0, 0, 0.475), (0.003, 0.012, 0.505), (0.004, 0.032, 0.512), (0.004, 0.048, 0.498), (0.004, 0.051, 0.480)]), 0.0085, 7, up=(1, 0, 0))
    m = PACK + V(-0.188, 0.004, -0.045)
    s = np.array([-0.11, 0.075, 0.078, 0.082, 0.102, 0.106, 0.118, 0.120])
    mug = tube(m + V(0, 0, 1) * s[:, None], [0.034, 0.0415, 0.0435, 0.0435, 0.0425, 0.036, 0.034, 0.028], 14, up=(0, 1, 0))
    for g_ in (body, hook, mug):
        g_.fa["panel"] = np.zeros(len(g_.f), int)
    k = dict(group="hard", density=0.8, drop=3)
    out += [Part("umbrella", W.rigid(body, "back"), None, paint="umbrella", **k), Part("hook", W.rigid(hook, "back"), None, paint="plain", color="#8A5A30", rough=0.4, **k), Part("mug", W.rigid(mug, "back"), None, paint="mug", middle=m.tolist(), **k)]
    return out


# ---------------------------------------------------------------- painting

def paint_vest(px, c, **o):
    x, y, z = px.p.T
    P.cloth(px, c, SKY, 0.42, "plain", 0.0011, 0.00005, 0.03, 0.05, 0.03)
    s = z + 0.05 * np.abs(y) - LOW
    d = np.abs(((s / BAFFLE + 0.5) % 1) - 0.5) * BAFFLE
    a = np.arctan2(x, y) * 0.19
    px.groove(d, 0.0030, 0.0012, 0.35).stitches(d - 0.0002, a, 0.0045, color="#D8F0FC")
    px.tint(0.6 * smoothstep(0.012, 0.0, d), np.array([0.80, 0.86, 0.94]))
    if "in" in px.at:
        px.lay(px.at["in"] > 0.5, "#27465E", 0.6)
    front = (px.n[:, 1] > 0.05) & (np.abs(x) < 0.09) & (z > LOW)
    e = np.abs(x) - np.where(z > 1.30, 0.004 + (z - 1.30) * 0.34, 0.004 + np.maximum(1.02 - z, 0) ** 1.4 * 0.35)
    px.lay(px.on(np.where(front, e - 0.0045, 1)), "#E9EDF0", 0.35, 0.3, 0.0010)
    px.groove(np.where(front, np.abs(((z % 0.0052) - 0.0026)) + (e > 0.0045), 1), 0.0014, 0.0005, 0.5)
    u, v = x + 0.105, z - 1.232
    px.lay(px.on(np.maximum(np.abs(u) - 0.024, np.abs(v) - 0.014)) * (px.n[:, 1] > 0.1), "#F6F3EA", 0.7, 0, 0.0008)
    px.lay(px.on(P.strokes(u, v, [[(-0.015, 0.004), (-0.004, 0.004)], [(-0.015, -0.004), (0.014, -0.004)], [(0.004, 0.004), (0.014, 0.004)]], 0.0014)) * (px.n[:, 1] > 0.1), TANGERINE, 0.7)


def paint_shirt(px, c, **o):
    P.top(px, c, GRAY, 0.85, "twill", 0.0020, 0.00012, 0.06, 0.05, 0.03, **o)
    x, z = px.p[:, 0], px.p[:, 2]
    f = px.n[:, 1] > 0.2
    px.groove(np.where(f & (np.abs(x) < 0.03), np.abs(np.abs(x) - 0.014), 1), 0.0018, 0.0005, 0.3)
    for k in range(9):
        px.lay(px.on(np.hypot(x, z - 0.84 - 0.066 * k) - 0.0048) * f, "#F4F5F7", 0.35, 0, 0.0010)


def paint_chinos(px, c, **o):
    P.trousers(px, c, **{**o, "color": CHARCOAL, "weave": "twill", "scale": 0.0020, "shade": 0.07})
    z = px.p[:, 2]
    px.lay(px.on(np.abs(z - 0.150) - 0.0210), TANGERINE, 0.7, 0, 0.0016).lay(px.on(np.abs(z - 0.150) - 0.0135), "#DDE3E8", 0.22, 0.55, 0.0004)
    px.groove(np.abs(np.abs(z - 0.150) - 0.0210), 0.0022, 0.0006, 0.4)


def paint_beanie(px, c, line=(1.6, 0.1), **_):
    x, y, z = px.p.T
    P.cloth(px, c, TANGERINE, 0.90, "knit", 0.0044, 0.00045, 0.16, 0.05, 0.04)
    b = z - (line[0] - 0.42 * np.maximum(line[1] - y, 0) + 0.10 * np.maximum(0.03 - y, 0))
    a = np.arctan2(x, y - 0.02)
    P.ribs(px, 1 - 0.55 * smoothstep(0.040, 0.046, b), a * 0.095, 0.0078, 0.0010, 0.26)
    px.groove(b - 0.0425, 0.0034, 0.0014, 0.5)
    u, v = x - 0.0, b - 0.021
    f = y > 0.05
    px.lay(px.on(np.maximum(np.abs(u - 0.030) - 0.015, np.abs(v) - 0.0095)) * f, "#2B2F36", 0.6, 0, 0.0009)
    px.lay(px.on(np.maximum(np.abs(np.abs(u - 0.030) - 0.006) - 0.0022, np.abs(v) - 0.005)) * f, "#F6F3EA", 0.6, 0, 0.0003)


def paint_pack(px, c, **_):
    q = px.p - PACK
    P.cloth(px, c, "#2F4358", 0.62, "twill", 0.0026, 0.00022, 0.10, 0.06, 0.04)
    px.edges(None, 0.35)
    px.lay(px.on(q[:, 2] + 0.176), "#1D2A38", 0.5, 0, 0.0004)                                                          # coated bottom
    belts = np.maximum(np.abs(np.abs(q[:, 0]) - 0.080) - 0.0130, 0) + (np.abs(q[:, 2] - 0.085) > 0.122)
    b = (belts <= 0) & (q[:, 1] < -0.066)
    px.lay(b, "#C9824A", 0.5)
    for z in (0.150, 0.020):
        px.lay(px.on(np.maximum(np.abs(np.abs(q[:, 0]) - 0.080) - 0.0160, np.abs(q[:, 2] - z) - 0.0085)) * (q[:, 1] < -0.060), "#D8DCE0", 0.25, 1.0, 0.0010)
    r = np.maximum(np.abs(q[:, 0]) - 0.090, np.abs(q[:, 2] + 0.090) - 0.092)
    px.stitches(np.where(q[:, 1] < -0.09, r, 1), q[:, 0] + q[:, 2], 0.0050, color="#C9824A")
    px.lay(px.on(np.abs(q[:, 2] + 0.022) - 0.0055) * (q[:, 1] < -0.088) * (np.abs(q[:, 0]) < 0.085), "#DDE3E8", 0.22, 0.5, 0.0006)
    px.groove(np.where(np.abs(q[:, 0]) < 0.17, np.abs(q[:, 2] - 0.222), 1), 0.0030, 0.0012, 0.4)


def paint_strap(px, c, **_):
    P.cloth(px, c, "#2F4358", 0.70, "mesh", 0.0034, 0.0004, 0.14, 0.05, 0.04)
    q = px.q
    x = 0.100 - 0.10 * np.maximum(q[:, 2] - 1.30, 0) + 1.0 * np.maximum(1.10 - q[:, 2], 0)
    px.stitches(np.where(q[:, 2] > 1.12, np.abs(q[:, 0] - x) - 0.0165, 1), q[:, 2] + q[:, 1], 0.0045, color="#C9824A")
    px.lay(px.on(np.maximum(np.abs(q[:, 0] - x) - 0.030, np.abs(q[:, 2] - 1.245) - 0.0055)), "#DDE3E8", 0.25, 0.5, 0.0006)


def paint_umbrella(px, c, **_):
    q = px.p - PACK - V(0.186, 0.004, -0.10)
    a = np.arctan2(q[:, 1], q[:, 0])
    P.cloth(px, c, "#D23B3B", 0.55, "plain", 0.0014, 0.0001, 0.05, 0.05, 0.03)
    px.groove(np.abs(np.sin(a * 4 + q[:, 2] * 14)) * 0.012, 0.0030, 0.0018, 0.45)
    px.lay(px.on(np.abs(q[:, 2] - 0.26) - 0.0075), "#7F1E22", 0.6, 0, 0.0008).lay(q[:, 2] > 0.402, "#C9CDD2", 0.25, 1.0)


def paint_mug(px, c, middle=None, **_):
    q = px.p - np.asarray(middle)
    a = np.arctan2(q[:, 1], q[:, 0])
    px.base("#C2C7CC", 0.26, 1.0)
    px.col *= (1 + 0.05 * np.sin(q[:, 2] * 5200))[:, None]
    px.lay(q[:, 2] > 0.0765, TANGERINE, 0.45, 0.0)
    px.lay(px.on(np.abs(q[:, 2] - 0.010) - 0.026), "#2B2F36", 0.7, 0.0, 0.0010)
    px.lay(px.on(np.abs(q[:, 2] - 0.010) - 0.0025) * (np.sin(a * 9) > -0.4), "#F6F3EA", 0.7)
