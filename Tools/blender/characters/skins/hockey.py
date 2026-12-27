"""Road Trip: a hockey player in the black road set, on skates, with every piece of gear."""
import numpy as np

from kit.geo import Geo, catmull, join, loft, smoothstep, tube
from kit.sdf import V, billow, box, charts, cone, ell, folded, limb_folds, path, push, smax, smin, solid, tidy
from kit.paint import lin, shield, snowflake, strokes, text

BLACK, RED, WHITE, PALM = "#17181D", "#C8102E", "#F1F1EE", "#B9A88A"
HEM = 0.888
NUMBER, NAME = "26", "BOTOLPH"
STICK = (np.array([-0.265, -0.232, 0.76]), np.array([0.235, -0.238, 1.78]))


def paint_order():
    return None


def build(H):
    from kit import ops
    from kit.human import one
    from kit.part import Part
    j = H.j
    sh, el, wr = j["upperarm_r"], j["forearm_r"], j["hand_r"]
    fd = (wr - el) / np.linalg.norm(wr - el)

    # ---- jersey over shoulder, chest and elbow pads
    def jersey(p):
        q = folded(p)
        d = H.dist(q, 14) - np.where(q[:, 0] > 0.3, np.interp(H.arm(q), [1.15, 1.5], [0.026, 0.007]), 0.026)
        d = smin(d, ell(q, (0.212, -0.012, 1.512), (0.100, 0.100, 0.074)), 0.035)
        d = smin(d, ell(q, (0.095, -0.012, 1.462), (0.170, 0.142, 0.090)), 0.035)
        d = smin(d, ell(q, (0.085, 0.045, 1.35), (0.135, 0.132, 0.165)), 0.04)
        d = smin(d, ell(q, (0.085, -0.045, 1.37), (0.138, 0.122, 0.165)), 0.04)
        d = smin(d, cone(q, sh, el, 0.080, 0.071), 0.03)
        d = smin(d, ell(q, el + V(0.006, -0.018, 0.0), (0.078, 0.078, 0.082)), 0.03)
        d = smin(d, cone(q, el, wr, 0.069, 0.049), 0.03)
        z = q[:, 2]
        rx = np.interp(z, [0.8, HEM, 1.0, 1.15, 1.32], [0.276, 0.272, 0.250, 0.230, 0.212])
        ry = np.interp(z, [0.8, HEM, 1.0, 1.15, 1.32], [0.232, 0.228, 0.206, 0.186, 0.166])
        a = np.arctan2(q[:, 1] - 0.008, q[:, 0])
        flute = smoothstep(1.22, HEM, z) * (0.0050 * np.cos(9 * a + 1.1 + 5 * z) + 0.0042 * np.cos(5 * a + 0.4 - 4 * z))
        skirt = (np.hypot(q[:, 0] / rx, (q[:, 1] - 0.008) / ry) - 1) * np.minimum(rx, ry) - flute
        d = smin(d, np.maximum(skirt, z - 1.34), 0.045)
        # Openings: neck, hem and cuffs.
        t = z + 0.42 * (q[:, 1] - 0.012)
        ring = np.hypot(q[:, 0] / 0.079, (q[:, 1] - 0.012) / 0.074)
        d = smax(d, -((ring - 1) * 0.075 - np.maximum(t - 1.548, 0) * 1.25), 0.012)
        d = np.where(t < 1.46, np.maximum(d, -1e3), d)
        d = smax(d, -np.maximum((ring - 1) * 0.075, 1.475 - t), 0.004)
        d = smax(d, HEM - z, 0.006)
        d = np.maximum(d, -np.maximum(skirt + 0.010, z - HEM - 0.05))
        cut = (q - (el + (wr - el) * 0.80)) @ fd.astype(np.float32) - 10 * np.maximum(0.34 - q[:, 0], 0)
        return smax(d, cut, 0.006)

    g = solid(jersey, (-0.62, -0.30, 0.84), (0.62, 0.30, 1.66), 0.0046, 3)
    t = np.where(np.abs(g.v[:, 0]) > 0.25, H.arm(folded(g.v)), 0)
    q = folded(g.v)
    side = np.sign(g.v[:, 0])
    f1, th = limb_folds(q + np.stack([0 * side, 0 * side, side * 0], 1), sh, wr, (0, 0, 1), 21, 1.3, 0.5, 3)
    arm = smoothstep(0.30, 0.42, t) * smoothstep(1.80, 1.62, t) * (0.35 + 0.65 * np.exp(-((t - 0.95) / 0.45) ** 2))
    a = np.arctan2(g.v[:, 1], g.v[:, 0])
    f2 = billow(np.stack([np.cos(a) * 4.2, np.sin(a) * 4.2, g.v[:, 2] * 3.2 + 1.2 * np.abs(np.sin(a))], 1), 8)
    f3 = billow(np.stack([g.v[:, 0] * 9 + g.v[:, 2] * 7, g.v[:, 1] * 6, g.v[:, 2] * 13 - np.abs(g.v[:, 0]) * 9], 1), 11)
    body = (np.abs(g.v[:, 0]) < 0.30) * smoothstep(HEM, HEM + 0.05, g.v[:, 2]) * smoothstep(1.50, 1.30, g.v[:, 2])
    push(g, f1 * arm * 0.011 + body * (f2 * 0.008 + f3 * 0.006))
    g.smooth(2, 0.5)
    low = ops.decimate(g, 3300, np.where(t > 0.3, 0.55, 0.4), factor=0.3)
    c, n = low.centers(), low.face_normals()[0]
    t = H.arm(folded(c))
    sleeve = np.abs(c[:, 0]) > 0.275
    lab = np.where(sleeve, 2 + (n @ [0, 1, 0] > 0) + 2 * (c[:, 0] > 0), (n[:, 1] > 0).astype(int))
    inner = (c[:, 2] < HEM + 0.045) & (np.hypot(c[:, 0], c[:, 1]) > 0) & (np.einsum("ij,ij->i", n[:, :2], c[:, :2]) < 0)
    lab = np.where(inner, 7, lab)
    ring = np.hypot(c[:, 0] / 0.079, (c[:, 1] - 0.012) / 0.074)
    lab = np.where((ring < 1.12) & (c[:, 2] > 1.46) & (np.einsum("ij,ij->i", n[:, :2], c[:, :2] - [0, 0.012]) < 0.03), 8, lab)
    tidy(low, lab, 0.004)
    H.weigh(low, 14, 4)
    parts = [Part("jersey", low, g, paint="jersey", front=0.018, back=0.02, density=1.0)]
    neck = catmull([(0.083 * np.cos(x), 0.012 + 0.079 * np.sin(x) * (1.06 if np.sin(x) > 0 else 1), 1.556 - 0.42 * 0.079 * np.sin(x) - (0.012 * np.exp(-((x - np.pi / 2) / 0.35) ** 2))) for x in np.linspace(0, 2 * np.pi, 16, endpoint=False)], 28, True)
    col = tube(neck, 0.0095, 6, closed=True, flat=1.25)
    parts.append(Part("collar", H.weigh(col, 6, 1), None, paint="collar", density=0.8))

    # ---- padded pants
    hip, kn, an = j["thigh_r"], j["shin_r"], j["foot_r"]
    CUT = 0.638

    def pants(p):
        q = folded(p)
        d = H.dist(q, 10) - 0.014
        d = smin(d, ell(q, (0.164, 0.028, 0.77), (0.083, 0.110, 0.21)), 0.04)
        d = smin(d, ell(q, (0.146, -0.016, 0.95), (0.088, 0.124, 0.14)), 0.04)
        d = smin(d, ell(q, (0.072, -0.074, 0.95), (0.098, 0.074, 0.13)), 0.03)
        d = smin(d, cone(q, hip + V(0.02, 0.005, 0), kn + V(0.012, 0.010, 0.03), 0.105, 0.104), 0.03)
        z = q[:, 2]
        rolls = 0.0035 * smoothstep(0.004, 0.0, np.abs(z - 0.80) - 0.003) + 0.0035 * smoothstep(0.004, 0.0, np.abs(z - 0.925 - 0.1 * (q[:, 1])) - 0.003)
        d = d + rolls
        d = smax(d, np.where(z < 0.90, 0.010 - q[:, 0], -1.0), 0.02)
        d = smax(d, CUT - z, 0.012)
        d = smax(d, z - 1.07, 0.01)
        core = cone(q, hip, kn + (kn - hip) * 0.1, 0.082, 0.080)
        return np.maximum(d, -np.maximum(core, z - CUT - 0.045))

    g = solid(pants, (-0.32, -0.26, 0.60), (0.32, 0.26, 1.12), 0.0046, 2)
    f = billow(np.stack([g.v[:, 0] * 10, g.v[:, 1] * 10, g.v[:, 2] * 22 + np.sin(g.v[:, 1] * 20)], 1), 5)
    push(g, f * 0.0055 * smoothstep(CUT, CUT + 0.04, g.v[:, 2])).smooth(1, 0.5)
    low = ops.decimate(g.take(g.centers()[:, 2] < 1.02), 1500)
    c, n = low.centers(), low.face_normals()[0]
    axis = np.where(c[:, 0] > 0, 1, -1) * (0.11 + (0.9 - c[:, 2]) * 0.09)
    inside = (c[:, 2] < CUT + 0.05) & (((c[:, 0] - axis) * n[:, 0] + (c[:, 1] + 0.005) * n[:, 1]) < 0)
    tidy(low, (n[:, 1] > 0) + 2 * (c[:, 0] > 0) + 4 * inside, 0.01)
    H.weigh(low, 10, 3)
    parts.append(Part("pants", low, g, paint="pants", front=0.015, back=0.015, density=0.8))

    # ---- shin pads under striped socks
    ax = lambda z: hip + (kn - hip) * ((z - hip[2]) / (kn[2] - hip[2])) if z > kn[2] else kn + (an - kn) * ((z - kn[2]) / (an[2] - kn[2]))

    def sock(p):
        d = H.dist(p, 5) - np.interp(p[:, 2], [0.24, 0.30, 0.345], [0.0, 0.003, 0.011])
        d = smin(d, ell(p, kn + V(0.0, 0.046, 0.020), (0.064, 0.047, 0.078)), 0.022)
        d = smin(d, cone(p, kn + V(0.004, 0.026, -0.075), an + V(-0.012, 0.028, 0.17), 0.052, 0.042), 0.02)
        d = smin(d, cone(p, kn + V(0.010, -0.032, -0.11), an + V(0.0, -0.006, 0.18), 0.055, 0.046), 0.03)
        d = smax(d, 0.012 - p[:, 0], 0.01)
        return smax(smax(d, 0.215 - p[:, 2], 0.004), p[:, 2] - 0.715, 0.004)

    g = solid(sock, (-0.02, -0.18, 0.19), (0.30, 0.16, 0.74), 0.0036, 2)
    f, _ = limb_folds(g.v, kn, an, (0, 1, 0), 38, 1.2, 0.5, 6)
    z = g.v[:, 2]
    push(g, f * (0.0022 + 0.0055 * np.exp(-((z - 0.345) / 0.03) ** 2) + 0.004 * np.exp(-((z - 0.60) / 0.06) ** 2) * (g.v[:, 1] < 0))).smooth(1, 0.5)
    low = ops.decimate(g.take((z[g.f].mean(1) > 0.222) & (z[g.f].mean(1) < 0.708)), 760)
    n = low.face_normals()[0]
    tidy(low, (n[:, 1] > 0).astype(int), 0.02)
    H.weigh(low, 5, 2)
    parts.append(Part("sock", low, g, paint="sock", front=0.01, back=0.012, density=1.0, mirror=True))

    # ---- skates
    o, A = H.foot_frame()
    L = lambda p: (p - o.astype(np.float32)) @ A.T.astype(np.float32)
    out = lambda g: Geo(g.v @ A + o, g.f, g.uv, g.at, g.fa)

    def boot(q):
        s, f, u = q[:, 0], q[:, 1], q[:, 2]
        d = cone(q, V(0.0, -0.020, 0.122), V(0.004, 0.105, 0.108), 0.041, 0.047)
        d = smin(d, ell(q, V(0.004, 0.142, 0.106), (0.050, 0.068, 0.040)), 0.02)
        d = smin(d, cone(q, V(0.0, -0.012, 0.135), V(-0.004, 0.004, 0.285), 0.045, 0.056), 0.035)
        d = smin(d, cone(q, V(0.0, 0.03, 0.165), V(0.0, 0.10, 0.125), 0.040, 0.036), 0.03)
        ankle = np.exp(-((u - 0.165) / 0.025) ** 2 - ((f + 0.005) / 0.03) ** 2)
        d = d - 0.006 * ankle
        d = smin(d, ell(q, V(0.0, -0.058, 0.290), (0.036, 0.017, 0.062)), 0.012)           # tendon guard
        d = smax(d, u - 0.292 - 0.9 * np.maximum(-f - 0.036, 0) * 6, 0.008)
        d = smin(d, box(q, V(0.0, 0.062, 0.292), (0.036, 0.010, 0.058), 0.010, _tilt(-0.22)), 0.006)  # tongue
        d = d + 0.0030 * smoothstep(0.0035, 0.0, np.abs(f - 0.128 - 0.18 * (u - 0.11)) - 0.0012)           # toe cap edge
        d = smax(d, 0.080 - u, 0.006)
        hole = np.maximum(np.hypot(s / 0.048, (f - 0.004) / 0.052) - 1, (0.262 - u) * 12) * 0.045
        return np.maximum(d, -hole)

    g = solid(boot, (-0.075, -0.10, 0.07), (0.075, 0.23, 0.37), 0.0028, 2)
    low = ops.decimate(g, 780)
    charts(low, 6, least=0.03)
    g, low = out(g), out(low)
    H.weigh(low, 0, 2)
    w = low.at["W"]
    from rig import J
    u = low.v[:, 2]
    toe = smoothstep(0.075, 0.150, L(low.v)[:, 1]) * 0.55
    w[:] = 0
    shin = smoothstep(0.185, 0.275, u)
    w[:, J["shin_r"]], w[:, J["toes_r"]], w[:, J["foot_r"]] = shin, toe * (1 - shin), (1 - shin) * (1 - toe)
    parts.append(Part("boot", low, g, group="hard", paint="boot", front=0.01, back=0.012, density=1.35, mirror=True))

    def holder(q):
        s, f, u = np.abs(q[:, 0]), q[:, 1], q[:, 2]
        rail = box(np.stack([s * 0, f - 0.045, u - 0.043], 1), (0, 0, 0), (1, 0.112, 0.0085), 0.004)
        a = box(np.stack([s * 0, f - 0.112 + 0.25 * (u - 0.06), u - 0.063], 1), (0, 0, 0), (1, 0.040, 0.022), 0.010)
        b = box(np.stack([s * 0, f + 0.022 - 0.2 * (u - 0.06), u - 0.063], 1), (0, 0, 0), (1, 0.034, 0.022), 0.010)
        prof = smin(rail, np.minimum(a, b), 0.014)
        prof = np.maximum(prof, -(np.hypot((f - 0.112) / 0.020, (u - 0.062) / 0.010) - 1) * 0.010)
        half = 0.0085 + 0.022 * smoothstep(0.055, 0.084, u) + 0.004 * smoothstep(0.03, 0.12, f) * smoothstep(0.055, 0.084, u)
        return smax(prof, s - half, 0.004)

    g = solid(holder, (-0.05, -0.10, 0.025), (0.05, 0.19, 0.095), 0.0021, 1)
    low = ops.decimate(g, 340)
    charts(low, 2, least=0.05)
    g, low = out(g), out(low)
    low.at["W"] = one("foot_r", len(low.v))
    parts.append(Part("holder", low, g, group="hard", paint="holder", front=0.006, back=0.008, density=1.0, mirror=True))
    prof = np.array([(-0.082, 0.041), (-0.088, 0.024), (-0.078, 0.010), (-0.058, 0.0022), (-0.02, 0.0), (0.05, 0.0), (0.115, 0.0008), (0.145, 0.006), (0.165, 0.018), (0.172, 0.033), (0.166, 0.041)])
    top = prof * [0.94, 0] + [0.002, 0.041]
    rows = [np.concatenate([np.stack([np.full(11, x), pr[:, 0], pr[:, 1]], 1)]) for x, pr in ((-0.0022, top), (-0.0022, prof), (0.0022, prof), (0.0022, top))]
    bl = loft(rows, closed=False)
    m, _ = bl.face_normals()
    if (m * (bl.centers() - [0, 0.045, 0.03])).sum() < 0:
        bl = bl.flipped()
    bl = out(bl)
    bl.fa["panel"] = np.repeat([0, 1, 2], 10)
    bl.uv = None
    bl.at["W"] = one("foot_r", len(bl.v))
    parts.append(Part("steel", bl, None, group="hard", paint="steel", density=0.7, mirror=True))

    # ---- gloves
    r = H.body.bind().rot[J["hand_r"]]
    bl_ = lambda v: np.array([v[0], -v[2], v[1]], np.float32)
    X, Y, Z = bl_(r[:, 0]), bl_(r[:, 1]), bl_(r[:, 2])               # back of the hand, up the arm, across

    def glove(p):
        d = None
        for a, rad in (("index", 0.0158), ("middle", 0.0164), ("ring", 0.0158), ("pinky", 0.0146)):
            pts = [j[f"{a}{k}_r"] + X * 0.004 for k in "123"] + [j[a + "_end_r"] + X * 0.002 + (j[a + "_end_r"] - j[a + "3_r"]) * 0.10]
            e = path(p, pts, [rad * 1.05, rad, rad * 0.96, rad * 0.90], bumps=0.0026, pitch=0.026)
            d = e if d is None else smin(d, e, 0.0025)
        e = path(p, [j["thumb1_r"] + X * 0.004, j["thumb2_r"] + X * 0.003, j["thumb3_r"] + X * 0.002, j["thumb_end_r"]], [0.023, 0.0215, 0.0190, 0.0165], bumps=0.0026, pitch=0.030)
        d = smin(d, e, 0.004)
        hand = np.maximum(H.dist(p, 3) - 0.0065, np.maximum((p - wr) @ -Y - 0.10, (p - wr) @ Y - 0.03))
        d = smin(d, hand, 0.006)
        for k, rad, up in ((0.30, 0.0165, 0.011), (0.62, 0.0170, 0.012), (0.93, 0.0160, 0.011)):
            a = wr + (j["index1_r"] - wr) * k + X * up + (j["index1_r"] - j["pinky1_r"]) * 0.10
            b = wr + (j["pinky1_r"] - wr) * k + X * up - (j["index1_r"] - j["pinky1_r"]) * 0.10
            d = smin(d, cone(p, a, b, rad), 0.0025)
        top = wr - fd * 0.108
        e = path(p, [wr + X * 0.002 - Y * 0.004, top + X * 0.004], [0.041, 0.068], bumps=0.0030, pitch=0.036)
        e = smax(e, (p - top) @ -fd.astype(np.float32), 0.008)
        d = smin(d, e, 0.004)
        return np.maximum(d, -np.maximum(cone(p, wr - fd * 0.05, top - fd * 0.03, 0.050, 0.068), (p - (wr - fd * 0.055)) @ fd.astype(np.float32)))

    lo, hi = np.minimum(wr - fd * 0.13, j["middle_end_r"]) - [0.085, 0.10, 0.06], np.maximum(wr - fd * 0.13, j["thumb_end_r"]) + [0.10, 0.05, 0.10]
    lo = np.minimum(lo, wr - 0.09)
    g = solid(glove, lo, hi, 0.0023, 2)
    g.at["palm"] = smoothstep(0.35, 0.65, -(g.smooth(4, 0.5, values=g.normals()) @ X)) * smoothstep(0.035, 0.015, (g.v - wr) @ Y)
    low = ops.decimate(g, 1150)
    n = low.normals()
    n = low.smooth(2, 0.5, values=n)[np.where(low.f < 0, low.f[:, [2]], low.f)].mean(1)
    c = low.centers()
    inner = ((c - (wr - fd * 0.08)) @ fd < 0.035) & (np.einsum("ij,ij->i", n, (c - wr) - np.outer((c - wr) @ fd, fd)) < 0) & ((c - wr) @ fd < -0.05)
    tidy(low, np.where(inner, 3, np.where(n @ X > 0.05, 1, 2)), 0.02)
    H.weigh(low, 0, 1)
    parts.append(Part("glove", low, g, paint="glove", front=0.007, back=0.008, density=1.35, mirror=True))

    # ---- helmet with cage
    edge = lambda y: np.interp(y, [-0.10, -0.05, 0.0, 0.03, 0.055, 0.075, 0.10, 0.13, 0.17], [1.636, 1.636, 1.648, 1.658, 1.676, 1.712, 1.757, 1.769, 1.773])
    skull = lambda q: smin(H.dist(q, 40) - 0.0265, ell(q, (0, 0.040, 1.752), (0.096, 0.120, 0.112)), 0.02)

    def shell(p):
        q = folded(p)
        x, y, z = q.T
        d = skull(q)
        d = d - 0.0045 * np.exp(-((x - 0.0) / 0.017) ** 2) * smoothstep(1.80, 1.83, z) + 0.0022 * np.exp(-((x - 0.026) / 0.004) ** 2) * smoothstep(1.79, 1.82, z)
        d = d - 0.0030 * smoothstep(0.004, 0.0, y - 0.040 - 0.35 * (z - 1.80)) + 0.0035 * np.exp(-((y - 0.043 - 0.35 * (z - 1.80)) / 0.0022) ** 2)
        d = d - 0.0030 * smoothstep(0.014, 0.010, z - edge(y))
        d = d - 0.0035 * smoothstep(0.03, 0.022, np.abs(z - 1.765 - 0.15 * (y - 0.04))) * smoothstep(-0.05, -0.02, y) * smoothstep(0.03, 0.0, y) * smoothstep(0.05, 0.07, x)
        s = np.full(len(p), 9.0, np.float32)
        for a, b, r0 in (((0.046, 0.118, 1.830), (0.052, 0.080, 1.850), 0.0066), ((0.070, 0.112, 1.812), (0.077, 0.078, 1.826), 0.0060), ((0.046, 0.010, 1.862), (0.044, -0.030, 1.850), 0.0066),
                         ((0.072, 0.008, 1.838), (0.068, -0.026, 1.826), 0.0060), ((0.030, -0.076, 1.812), (0.028, -0.088, 1.770), 0.0062), ((0.056, -0.066, 1.800), (0.053, -0.076, 1.764), 0.0058)):
            s = np.minimum(s, cone(q, a, b, r0))
        d = smax(d, -(s - 0.004), 0.003)
        d = smax(d, edge(y) - z, 0.005)
        d = smax(d, -ell(q, (0.095, 0.040, 1.701), (0.055, 0.025, 0.031)), 0.004)
        inner = np.maximum(H.dist(q, 40) - 0.010, z - edge(y) - 0.030)
        return np.maximum(d, -inner)

    g = solid(shell, (-0.14, -0.13, 1.60), (0.14, 0.20, 1.90), 0.0026, 2)
    low = ops.decimate(g, 1700)
    c, n = low.centers(), low.normals()
    n = n[np.where(low.f < 0, low.f[:, [2]], low.f)].mean(1)
    inside = np.einsum("ij,ij->i", n, c - [0, 0.04, 1.74]) < -0.01
    tidy(low, np.where(inside, 4, np.where(c[:, 2] > 1.83, 0, np.where(np.abs(n[:, 0]) > 0.62, 1 + (c[:, 0] > 0), np.where(c[:, 1] > 0.04, 3, 5)))), 0.012)
    low.at["W"] = one("head", len(low.v))
    parts.append(Part("helmet", low, g, group="hard", paint="helmet", front=0.008, back=0.01, density=1.3))
    yc = lambda z: np.interp(z, [1.585, 1.62, 1.66, 1.70, 1.74, 1.783], [0.188, 0.208, 0.224, 0.230, 0.224, 0.206])
    side = lambda z: np.interp(z, [1.59, 1.62, 1.65, 1.70, 1.783], [0.045, 0.070, 0.086, 0.095, 0.100])
    at = lambda x, z: (x, yc(z) - (np.abs(x) / side(z)) ** 2.5 * (yc(z) - 0.108), z)
    bars = []
    half = [(-0.101, 0.082, 1.757), (-0.092, 0.140, 1.775), at(-0.055, 1.783), at(0, 1.785)]
    rim = half + [(-x, y, z) for x, y, z in half[-2::-1]]
    jaw = [(-0.101, 0.082, 1.757), (-0.099, 0.092, 1.712), (-0.091, 0.106, 1.655), (-0.071, 0.140, 1.614), (-0.036, 0.178, 1.590), (0, 0.189, 1.584)]
    rim2 = jaw + [(-x, y, z) for x, y, z in jaw[-2::-1]]
    bars += [tube(catmull(rim, 13), 0.0030, 5), tube(catmull(rim2, 19), 0.0030, 5)]
    for z in (1.703, 1.668, 1.634):
        x = np.linspace(-side(z), side(z), 11)
        bars.append(tube([at(a, z) for a in x], 0.0021, 4))
    for x, z0, z1 in ((0.0, 1.703, 1.584), (0.031, 1.783, 1.590), (-0.031, 1.783, 1.590), (0.062, 1.780, 1.608), (-0.062, 1.780, 1.608)):
        bars.append(tube([at(x, z) for z in np.linspace(z0, z1, 7)], 0.0021, 4))
    g = join(bars)
    g.at["W"] = one("head", len(g.v))
    g.fa["panel"] = np.concatenate([np.full(len(b.f), i) for i, b in enumerate(bars)])
    g.uv = None
    lab = g.fa["panel"] * 2 + _halves(bars)
    g.fa["panel"] = lab
    parts.append(Part("cage", g, None, group="hard", paint="wire", density=0.45, drop=1))
    cup = solid(lambda p: smax(H.dist(p, 3) - 0.0075, ell(p, (0, 0.152, 1.600), (0.037, 0.036, 0.021)), 0.004), (-0.05, 0.09, 1.56), (0.05, 0.20, 1.64), 0.0024, 1)
    low = ops.decimate(cup, 150)
    charts(low, 2, least=0.1)
    low.at["W"] = one("jaw", len(low.v))
    parts.append(Part("chincup", low, cup, group="hard", paint="plain", color="#23242A", rough=0.45, density=0.8, drop=2))
    s = catmull([(0.031, 0.150, 1.604), (0.066, 0.110, 1.612), (0.094, 0.062, 1.648), (0.100, 0.040, 1.672)], 7)
    st = tube(s, 0.0068, 6, flat=0.24, up=(1, 0.4, -0.6))
    st.at["W"] = one("head", len(st.v))
    st.at["W"][:, J["jaw"]] = np.clip((0.09 - st.v[:, 0]) / 0.06, 0, 1) * 0.7
    st.at["W"][:, J["head"]] = 1 - st.at["W"][:, J["jaw"]]
    parts.append(Part("strap", st, None, paint="plain", color="#1B1C21", rough=0.7, density=0.6, mirror=True, drop=2))

    # ---- stick across the back, hidden by the animator while a stick is in the hands
    a, b = STICK
    d = (b - a) / np.linalg.norm(b - a)
    w = np.cross(d, [0, 1, 0]); w /= np.linalg.norm(w)
    k = np.cross(w, d)
    sec = np.array([(1, 0.55), (0.62, 1), (-0.62, 1), (-1, 0.55), (-1, -0.55), (-0.62, -1), (0.62, -1), (1, -0.55)]) * [0.0155, 0.0112]
    shaft = loft([a + d * s + sec[:, :1] * w + sec[:, 1:] * k for s in np.linspace(0, np.linalg.norm(b - a), 5)], True, True, False)
    e = b + d * 0.02
    curve = catmull([b - d * 0.01, e + d * 0.030 + w * 0.012, e + d * 0.066 + w * 0.075, e + d * 0.098 + w * 0.19 + k * 0.012, e + d * 0.112 + w * 0.285 + k * 0.034], 10)
    rings = []
    for i, c in enumerate(curve):
        t = i / 9
        tan = np.gradient(curve, axis=0)[i]; tan /= np.linalg.norm(tan)
        up = np.cross(k, tan); up /= np.linalg.norm(up)
        hgt = np.interp(t, [0, 0.12, 0.35, 0.6, 0.9, 1], [0.016, 0.024, 0.037, 0.038, 0.035, 0.024])
        thk = np.interp(t, [0, 0.2, 0.5, 1], [0.0112, 0.0085, 0.0062, 0.0045])
        rings.append(c + (sec[:, :1] / 0.0155) * up * hgt + (sec[:, 1:] / 0.0112) * k * thk)
    blade = loft(rings, True, True, True)
    m, _ = blade.face_normals()
    if (m * (blade.centers() - curve[np.linalg.norm(blade.centers()[:, None] - curve[None], axis=2).argmin(1)])).sum() < 0:
        blade = blade.flipped()
    m, _ = shaft.face_normals()
    c = shaft.centers()
    if (m * (c - a - np.outer((c - a) @ d, d))).sum() < 0:
        shaft = shaft.flipped()
    g = join([shaft, blade])
    g.uv = None
    n = g.face_normals()[0]
    g.fa["panel"] = np.concatenate([(n[:len(shaft.f)] @ k > 0).astype(int), 2 + (n[len(shaft.f):] @ k > 0)])
    g.at["W"] = one("back", len(g.v))
    parts.append(Part("stick", g, None, group="hard", paint="stick", density=0.8))

    head = H.head(2100, chest=0.045, scalp=0.12, density=2.1, tone="#E8B998", brows="#3E2A1C", brow=1.55, stubble=0.75, stubble_tone="#4A3626", hair="#5A3E28", hairline=0.03, blush=1.3)
    parts += [head, H.eyes(iris=(0.10, 0.20, 0.30)), H.teeth()]
    parts += locks(H, j)
    return parts, {"anim": {"style": "skates", "hide": "stick"}}


def _tilt(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, s], [0, -s, c]])


def _halves(bars):
    """Splits every tube along its length into two strips."""
    out = []
    for b in bars:
        k = b.uv[:, :, 0].mean(1)
        out.append((k > 0).astype(int))
    return np.concatenate(out)


def locks(H, j):
    """Hair that sticks out below the helmet."""
    from kit.human import one
    from kit.part import Part
    rng = np.random.default_rng(4)
    gs = []
    for i, a in enumerate(np.linspace(-1.35, 1.35, 11)):
        r = np.array([np.sin(a) * 0.076, 0.020 - np.cos(a) * 0.082, 1.655 + 0.006 * np.abs(a)])
        o = np.array([np.sin(a), -np.cos(a), 0])
        l = 0.055 + 0.018 * rng.random()
        pts = catmull([r + [0, 0, 0.02], r + o * 0.010 + [0, 0, -0.012], r + o * 0.012 + [0.006 * rng.normal(), 0, -l * 0.7], r + o * 0.026 + [0.010 * rng.normal(), 0, -l]], 6)
        gs.append(tube(pts, np.array([0.017, 0.018, 0.017, 0.014, 0.009, 0.002]), 5, up=o, flat=0.38))
    g = join(gs)
    g.at["W"] = one("head", len(g.v))
    g.fa["panel"] = np.concatenate([np.full(len(x.f), i) for i, x in enumerate(gs)])
    return [Part("hair", g, None, group="hair", paint="hair", density=0.55, color="#4A3322", light="#8A6440")]


# ---------------------------------------------------------------- painting

def paint_jersey(px, c):
    x, y, z = px.p.T
    front = px.n[:, 1] > 0
    q = px.q
    sh, el, wr = c.j["upperarm_r"], c.j["forearm_r"], c.j["hand_r"]
    px.base(BLACK, 0.74).weave("mesh", 0.0042, 0.00035, 0.16).vary(0.05, 7)
    sleeve = np.abs(x) > 0.275
    s = (q - el) @ ((wr - el) / np.linalg.norm(wr - el))
    band = lambda v, a, b: px.on(np.maximum(a - v, v - b))
    for v, m in ((z - HEM, ~sleeve), (s - 0.004, sleeve)):
        a = (0.030, 0.056, 0.064, 0.112, 0.120, 0.146) if m is not sleeve and v is not s else (0.030, 0.056, 0.064, 0.112, 0.120, 0.146)
        k = 0.84 if m[0] == sleeve[0] and m is sleeve else 1.0
        for (lo, hi), col in zip((a[0:2], a[2:4], a[4:6]), (RED, WHITE, RED)):
            px.lay(band(v, lo * k, hi * k) * m, col, 0.70, lift=0.0003)
    # Seams.
    px.groove(np.where(sleeve | (np.abs(x) > 0.2), np.abs(x) - 0.262 - 0.10 * (z - 1.45), 1), 0.003, 0.0010, 0.4)
    yoke = z - 1.475 - 0.10 * np.abs(x)
    px.groove(np.where(~sleeve, yoke, 1), 0.0028, 0.0009, 0.4)
    px.stitches(np.where(~sleeve, yoke - 0.005, 1), x, lift=0.0003)
    for d in (0.010, 0.014):
        px.stitches(np.where(~sleeve, z - HEM - d, 1), np.arctan2(y, x) * 0.23, lift=0.0004)
    px.groove(np.where(~sleeve, z - HEM - 0.018, 1), 0.002, 0.0005, 0.25)
    # Back: name and number. Chest: lettering on an arc, crest, the captain's C.
    twill = lambda d, edge, fill=WHITE, line=RED, where=1.0: px.lay(px.on(d - edge) * where, line, 0.55, lift=0.0006).lay(px.on(d) * where, fill, 0.52, lift=0.0005)
    back = (~front) & (np.abs(x) < 0.25)
    twill(text(x, z - 1.268, NUMBER, 0.262, 0.138, 0.30, 0.20), 0.0085, where=back)
    r = np.hypot(x, z - (1.452 - 0.60))
    twill(text(np.arctan2(x, z - (1.452 - 0.60)) * 0.60, r - 0.60, NAME, 0.046, 0.026, 0.40, 0.21), -1.0, where=back)
    chest = front & (np.abs(x) < 0.25)
    R = 0.40
    r = np.hypot(x, z - (1.432 - R))
    twill(text(np.arctan2(-x, z - (1.432 - R)) * R, r - R, "NORTHEASTERN", 0.050, 0.0225, 0.36, 0.24), 0.0032, where=chest)
    u, v = -x, z - 1.268
    crest(px, u, v, chest)
    twill(text(-x - 0.128, z - 1.352, "C", 0.050, 0.034, 0.3, 0.24), 0.0032, where=chest)
    # Sleeves: small numbers above the elbow. Shoulders: snow crystal.
    d = (el - sh) / np.linalg.norm(el - sh)
    o = np.array([-d[2], 0, d[0]])
    face = (px.n * [1, 1, 1] * np.stack([np.sign(x), np.ones(len(x)), np.ones(len(x))], 1)) @ o > 0.25
    mid = sh + (el - sh) * 0.62
    u, v = (q[:, 1] - mid[1]) * np.sign(x), -(q - mid) @ d
    twill(text(u, v, NUMBER, 0.092, 0.050, 0.30, 0.21), 0.0040, where=face & (np.abs(v) < 0.08) & sleeve)
    k = np.array([0.205, 0.045, 1.575])
    u, v = (q[:, 0] - k[0]) * 0.8 - (q[:, 2] - k[2]) * 0.6, q[:, 1] - k[1]
    top = px.n[:, 2] > 0.25
    px.lay(px.on(snowflake(u, v, 0.028, 0.13)) * top * (np.hypot(u, v) < 0.04), WHITE, 0.55, lift=0.0005)
    px.grit(0.035)
    px.lay(smoothstep(0.5, 0.0, px.ao) * 0.5, lin(BLACK) * 0.4)


def crest(px, u, v, where):
    """Our own badge: two crossed sticks under a snow crystal on a shield."""
    d = shield(u, v, 0.150, 0.176)
    px.lay(px.on(d) * where, RED, 0.50, lift=0.0008)
    px.lay(px.on(d + 0.0055) * where, WHITE, 0.50, lift=0.0003)
    px.lay(px.on(d + 0.0100) * where, "#101116", 0.50, lift=-0.0002)
    sticks = np.minimum(strokes(u, v, [[(-0.048, -0.050), (0.036, 0.022)], [(-0.048, -0.050), (-0.062, -0.040)]], 0.0036, False), strokes(-u, v, [[(-0.048, -0.050), (0.036, 0.022)], [(-0.048, -0.050), (-0.062, -0.040)]], 0.0036, False))
    px.lay(px.on(np.maximum(sticks, d + 0.012)) * where, WHITE, 0.5, lift=0.0004)
    px.lay(px.on(strokes(u, v - 0.0, [[(-0.5, -0.5), (0.5, 0.5)]], 0, False) * 0 + np.hypot(u, v - 0.028) - 0.043) * where, "#101116", 0.5)
    px.lay(px.on(snowflake(u, v - 0.028, 0.041, 0.135)) * where, WHITE, 0.45, lift=0.0005)
    px.lay(px.on(np.hypot(u, v - 0.028) - 0.0085) * where, RED, 0.45, lift=0.0004)


def paint_collar(px, c):
    px.base(RED, 0.7).weave("rib", 0.003, 0.0004, 0.12)


def paint_pants(px, c):
    x, y, z = px.p.T
    px.base("#121317", 0.52).weave("twill", 0.0026, 0.0002, 0.10).vary(0.05, 8)
    side = (px.n[:, 0] * np.sign(x) > 0.25)
    w = np.abs(y + 0.006)
    px.lay(px.on(w - 0.031) * side, WHITE, 0.5, lift=0.0004)
    px.lay(px.on(w - 0.0135) * side, RED, 0.5, lift=0.0003)
    for d in (z - 0.80, z - 0.925 - 0.1 * y):
        px.groove(d, 0.003, 0.0010, 0.45)
        px.stitches(np.abs(d) - 0.006, y, lift=0.0004, color="#30323A")
    px.groove(z - 0.638 - 0.016, 0.002, 0.0006, 0.3)
    px.stitches(z - 0.638 - 0.019, y, lift=0.0004, color="#30323A")
    u, v = y - 0.055, z - 0.720
    px.lay(px.on(snowflake(u, v, 0.021, 0.14)) * side, WHITE, 0.5, lift=0.0004)
    px.edges("#3A3C44", 0.5, 0.0009).grit(0.03)


def paint_sock(px, c):
    x, y, z = px.p.T
    kn, an = c.j["shin_r"], c.j["foot_r"]
    t = np.clip((kn[2] - z) / (kn[2] - an[2]), -0.4, 1)[:, None]
    ax = kn + (an - kn) * t
    a = np.arctan2(y - ax[:, 1], x - ax[:, 0])
    px.base(BLACK, 0.85)
    for lo, hi, col in ((0.330, 0.358, RED), (0.367, 0.425, WHITE), (0.434, 0.462, RED)):
        px.lay(px.on(np.maximum(lo - z, z - hi)), col, 0.85)
    rib = np.cos(a * 58)
    px.h += 0.00045 * rib
    px.col *= (1 + 0.13 * rib)[:, None]
    row = np.sin(z * 2 * np.pi / 0.0042)
    px.h += 0.00012 * row
    px.col *= (1 + 0.05 * row)[:, None]
    tape = np.maximum(px.on(np.abs(z - 0.312 - 0.05 * (y - ax[:, 1])) - 0.0125), px.on(np.abs(z - 0.512 + 0.06 * (y - ax[:, 1])) - 0.0125))
    px.lay(tape * 0.35, "#D8DADC", None, lift=0.0004)
    px.rough += (0.22 - px.rough) * tape
    px.vary(0.06, 9).grit(0.04)


def paint_boot(px, c):
    o, A = c.foot_frame()
    s, f, u = ((px.p - o) @ A.T).T
    px.base("#15161A", 0.42)
    w = np.sin((s + f * 0.6) * 2 * np.pi / 0.0036) * np.sin((u - f * 0.4) * 2 * np.pi / 0.0036)
    px.col *= (1 + 0.14 * w)[:, None]
    toe = f - 0.128 - 0.18 * (u - 0.11)
    px.lay(px.on(-toe), "#0C0D10", 0.20)
    # Tongue and laces on the instep.
    instep = np.abs(s) - 0.0175 - 0.07 * np.clip(f - 0.05, 0, 0.1)
    up = np.maximum(-(f - 0.030 + 0.0 * u), np.maximum(f - 0.112, 0.128 - u))
    gap = np.maximum(instep, up)
    felt = (u > 0.262) & (f > 0.030)
    px.lay(px.on(gap), "#2B2D33", 0.9)
    px.lay(felt * 1.0, "#2B2D33", 0.9)
    along = (f - 0.112) * -0.62 + (u - 0.135) * 0.78
    lace = np.maximum(np.maximum(np.abs(np.abs(((along - np.abs(s) * 0.30) / 0.0165) % 1 - 0.5) * 0.0165) - 0.0033, np.abs(s) - 0.0245), np.maximum(up - 0.004, u - 0.268))
    px.lay(px.on(lace), "#EFEFEA", 0.8, lift=0.0016)
    eyelet = np.hypot(np.abs(s) - 0.0255, (((along - 0.0077) / 0.0165) % 1 - 0.5) * 0.0165)
    px.lay(px.on(np.maximum(eyelet - 0.0028, up)), (0.55, 0.56, 0.58), 0.3, 0.9, lift=0.0004)
    side = np.abs(px.n @ A[0]) > 0.35
    stripe = np.abs((f + 0.010) * 0.80 + (u - 0.17) * 0.45) - 0.0065
    px.lay(px.on(np.maximum(stripe, np.maximum(0.105 - u, u - 0.250))) * side, RED, 0.32, lift=0.0004)
    px.groove(np.where(side, (f + 0.040) + (u - 0.19) * 0.35, 1), 0.002, 0.0007)
    px.stitches(np.where(side, (f + 0.040) + (u - 0.19) * 0.35 - 0.004, 1), u, color="#4A4C55")
    px.lay(px.on(np.abs(u - 0.284) - 0.004) * (~felt), "#2F3138", 0.7)
    px.lay(px.on(u - 0.0835), "#2A2B30", 0.35)
    px.edges("#5A5C63", 0.45, 0.0007).vary(0.05, 14).grit(0.03)


def paint_holder(px, c):
    px.base("#ECECE8", 0.32)
    px.vary(0.02, 20)
    o, A = c.foot_frame()
    s, f, u = ((px.p - o) @ A.T).T
    px.tint(smoothstep(0.045, 0.032, u) * 0.5, np.array([0.72, 0.72, 0.74]))
    px.lay(px.on(np.maximum(np.abs(u - 0.0425) - 0.003, np.maximum(-0.02 - f, f - 0.09)) ) * 0.9, RED, 0.35)
    px.tint(1 - smoothstep(0.2, 0.8, px.ao), np.array([0.6, 0.6, 0.62]))


def paint_steel(px, c):
    o, A = c.foot_frame()
    s, f, u = ((px.p - o) @ A.T).T
    px.base((0.60, 0.62, 0.65), 0.20, 1.0)
    px.rough += 0.10 * (np.sin(f * 2400) * 0.5 + 0.5) * (u < 0.012)
    px.lay((u < 0.0035) * 1.0, (0.78, 0.80, 0.83), 0.12)
    px.cavity = 0


def paint_glove(px, c):
    wr, el = c.j["hand_r"], c.j["forearm_r"]
    d = (wr - el) / np.linalg.norm(wr - el)
    s = (px.p - wr) @ d
    px.base("#17181C", 0.46).vary(0.06, 16)
    leather = np.sin(px.uv[:, 0] * 2 * np.pi / 0.0030) * np.sin(px.uv[:, 1] * 2 * np.pi / 0.0030)
    px.col *= (1 + 0.10 * leather)[:, None]
    palm = px.at.get("palm", np.zeros(len(s)))
    m = smoothstep(0.45, 0.55, palm)
    px.lay(m, PALM, 0.75)
    px.groove((palm - 0.5) * 0.01, 0.002, 0.0008, 0.5)
    px.col *= (1 - 0.20 * m * np.clip(cells_dark(px.p), 0, 1))[:, None]
    cuff = px.on(np.maximum(-0.104 - s, s + 0.070))
    px.lay(cuff, RED, 0.5, lift=0.0004)
    px.lay(px.on(np.abs(s + 0.066) - 0.0025) + px.on(np.abs(s + 0.107) - 0.0022), WHITE, 0.5)
    px.lay(smoothstep(0.35, 0.1, px.ao) * 0.6, "#08080A")
    px.edges("#4A4C54", 0.45, 0.0008).grit(0.03)


def cells_dark(p):
    from kit.native import noise
    n = noise(p, 45, 3, 0.55, 3)
    return (n - n.mean()) * 5


def paint_helmet(px, c):
    x, y, z = px.p.T
    q = px.q
    px.base("#111216", 0.24)
    px.vary(0.03, 12)
    back = px.n[:, 1] < -0.35
    px.lay(px.on(text(x, z - 1.722, NUMBER, 0.036, 0.021, 0.3, 0.22)) * back, WHITE, 0.3, lift=0.0002)
    side = np.abs(px.n[:, 0]) > 0.5
    px.lay(px.on(text((y + 0.034) * np.sign(x), z - 1.722, NUMBER, 0.030, 0.0175, 0.3, 0.22)) * side, WHITE, 0.3, lift=0.0002)
    edge = np.interp(y, [-0.10, -0.05, 0.0, 0.03, 0.055, 0.075, 0.10, 0.13, 0.17], [1.636, 1.636, 1.648, 1.658, 1.676, 1.712, 1.757, 1.769, 1.773])
    px.lay(px.on(np.abs(z - edge - 0.0145) - 0.0016) * (y > 0.08), RED, 0.3)
    inner = np.einsum("ij,ij->i", px.n, px.p - [0, 0.04, 1.74]) < -0.01
    px.lay(inner * 1.0, "#26272C", 0.9)
    for p in ((0.099, 0.074, 1.748), (0.098, -0.030, 1.700), (0.060, 0.148, 1.790), (0.055, -0.080, 1.735)):
        d = np.linalg.norm(q - p, axis=1)
        px.lay(smoothstep(0.0065, 0.0045, d), (0.62, 0.63, 0.65), 0.28, 1.0, lift=0.0006)
        px.lay(smoothstep(0.0022, 0.0012, d), (0.05, 0.05, 0.05), 0.5, 0.0, lift=-0.0006)
    px.lay(smoothstep(0.42, 0.18, px.ao) * 0.8, "#050506", 0.8)
    px.edges("#4A4B52", 0.35, 0.0006)
    from kit.native import noise
    n = noise(px.p * [1, 1, 3], 90, 3, 0.6, 5)
    px.rough += 0.12 * np.clip((n - n.mean()) * 4, 0, 1)


def paint_wire(px, c):
    px.base((0.66, 0.67, 0.69), 0.24, 1.0)
    px.cavity = 0.3


def paint_stick(px, c):
    a, b = STICK
    d = (b - a) / np.linalg.norm(b - a)
    s = (px.p - a) @ d
    n = np.linalg.norm(b - a)
    px.base("#1A1B20", 0.30)
    px.lay(px.on(np.maximum(0.62 - s, s - 0.98)), RED, 0.28)
    px.lay(px.on(np.maximum(0.60 - s, s - 0.615)) + px.on(np.maximum(0.985 - s, s - 1.00)), WHITE, 0.3)
    w = np.cross(d, [0, 1, 0]); w /= np.linalg.norm(w)
    v = (px.p - a) @ w
    px.lay(px.on(text(s - 0.80, v, "NORTHEASTERN", 0.0165, 0.0125, 0.45, 0.22)) * (px.n[:, 1] < 0), WHITE, 0.3)
    grip = px.on(s - 0.20)
    px.lay(grip, "#ECECE6", 0.85, lift=0.0010)
    px.h += 0.0008 * grip * (np.abs(((s + v * 0.5) / 0.014) % 1 - 0.5) < 0.42)
    px.col *= (1 - 0.35 * grip * (np.abs(((s + v * 0.5) / 0.014) % 1 - 0.5) > 0.43))[:, None]
    blade = s > n + 0.004
    along = (px.p - b) @ w
    tape = blade & (along > 0.06) & (along < 0.262)
    px.lay(blade * 1.0, "#26272C", 0.35)
    px.lay(tape * 1.0, "#101013", 0.92, lift=0.0008)
    # Cloth tape: every turn lies over the edge of the one before. Only a breath of ice on it.
    turn = (along + 0.25 * v) / 0.0205
    edge = turn % 1
    px.h += 0.0009 * tape * (1 - edge)
    px.groove(np.where(tape, np.minimum(edge, 1 - edge) * 0.0205, 1), 0.0014, 0.0005, 0.55)
    px.col *= (1 + tape * (0.9 * ((np.floor(turn) * 0.618) % 1) + 0.5 * (1 - edge)))[:, None]
    from kit.native import noise
    k = noise(px.p, 40, 2, 0.5, 3)
    px.lay(np.clip((k - k.mean()) * 1.5, 0, 0.12) * tape, "#8C8F96", 0.9)
