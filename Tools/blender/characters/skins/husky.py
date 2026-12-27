"""Top Dog: our own Siberian husky, upright and athletic, with the charcoal cap, white face and ice-blue eyes of the app icon."""
import numpy as np

from kit.geo import Geo, catmull, join, smoothstep, tube
from kit.sdf import V, billow, box, charts, cone, ell, folded, path, push, smax, smin, solid, tidy
from kit.paint import lin, noise, snowflake, strokes, text

CREAM, GREY, COAL, RED = "#F3EFE6", "#98A1A9", "#33383F", "#C8102E"
C = np.array([0.0, 0.035, 1.665])                                    # middle of the skull
EYE, EYE_R = np.array([0.0415, 0.0835, 0.018]), 0.0195
HIP = np.array([0.0, 0.932, 0.008])                                   # game axes, for the tail
AX = np.array([np.sin(np.radians(13)), np.cos(np.radians(13)), 0.0])       # where the right eye looks
EAR = np.array([0.056, -0.012, 0.080])
_h = np.array([0.026, -0.012, 0.112]); _h = _h / np.linalg.norm(_h)
_v = np.array([0.36, 0.93, 0.0]); _v = _v - _h * (_v @ _h); _v /= np.linalg.norm(_v)
EAR_AXES = np.stack([np.cross(_v, _h), _v, _h])                       # across, forward, up


def tail_points():
    p, out = HIP + [0, -0.030, 0.092], []
    out.append(p)
    for a in (118, 150, 182, 212):
        r = np.radians(a)
        p = p + np.array([0, -np.cos(r), np.sin(r)]) * 0.150
        out.append(p)
    return np.array(out)


g2b = lambda p: np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1)
mouth = lambda y: np.interp(y, [0.060, 0.070, 0.082, 0.105, 0.135, 0.165, 0.185, 0.21], [-0.0475, -0.0535, -0.0600, -0.0650, -0.0655, -0.0625, -0.0600, -0.058])
arm_hole = lambda x, z: np.abs(x) - np.interp(z, [1.05, 1.18, 1.27, 1.36, 1.46], [0.30, 0.262, 0.205, 0.172, 0.150])
neck_hole = lambda p: (np.hypot(p[:, 0] / 0.106, (p[:, 1] - 0.012) / 0.100) - 1) * 0.10 - np.maximum(p[:, 2] + 0.45 * (p[:, 1] - 0.012) - 1.425, 0) * 0.9
hem = lambda y: 0.895 + 0.040 * smoothstep(0.02, -0.10, y)


def opening(q):
    """Signed distance to the opening between the lids of the right eye, along the eyeball."""
    d = q - EYE
    a = np.arctan2(d @ np.array([AX[1], -AX[0], 0]), d @ AX)
    e = np.arcsin(np.clip(d[:, 2] / np.maximum(np.linalg.norm(d, axis=1), 1e-6), -1, 1)) - 0.17 * a
    w = np.clip(1 - (a / 0.95) ** 2, 0, 1)
    return np.where(np.abs(a) < 0.95, np.maximum(e - 0.43 * w ** 0.62, -0.33 * w ** 0.8 - e), np.hypot(np.abs(a) - 0.95, e)) * EYE_R


def muzzle(q):
    """The whole snout with closed mouth; the lips divide it into head and jaw."""
    d = cone(q, (0, 0.050, -0.036), (0, 0.160, -0.041), 0.060, 0.0330)
    d = smin(d, box(q, (0, 0.158, -0.040), (0.026, 0.036, 0.024), 0.022), 0.026)
    d = smin(d, ell(q, (0.0175, 0.170, -0.049), (0.0200, 0.030, 0.0180)), 0.016)
    d = smin(d, cone(q, (0, 0.020, -0.076), (0, 0.142, -0.071), 0.041, 0.0225), 0.014)
    return smax(d, (q[:, 1] - 0.186) + 0.62 * np.maximum(mouth(q[:, 1]) - q[:, 2], 0), 0.012)


def flow_head(p):
    q = p - C
    n = q - np.array([0, 0.205, -0.030])
    f = n / np.linalg.norm(n, axis=1)[:, None]
    f = f + np.array([0, -0.35, -0.10]) + np.stack([np.sign(q[:, 0]) * 0.35 * smoothstep(0.01, 0.06, np.abs(q[:, 0])), 0 * f[:, 0], -0.9 * smoothstep(0.0, -0.06, q[:, 2]) * smoothstep(0.10, 0.02, q[:, 1])], 1)
    return f


def flow_neck(p):
    return np.stack([p[:, 0] * 2.2, (p[:, 1] - 0.0) * 2.2, np.full(len(p), -1.0)], 1)


def build(H):
    from kit import fur, ops
    from kit.human import one
    from kit.part import Part
    from rig import J
    j = H.j
    F = lambda p: folded(p) - C.astype(np.float32)
    parts, cards = [], []
    eye, ax = EYE.astype(np.float32), AX.astype(np.float32)
    tilt = np.radians(7)
    brow = np.array([[np.cos(tilt), 0, np.sin(tilt)], [0, 1, 0], [-np.sin(tilt), 0, np.cos(tilt)]])

    def head(p):
        q = F(p)
        x, y, z = q.T
        d = ell(q, (0, -0.014, 0.010), (0.099, 0.108, 0.094))
        d = smin(d, ell(q, (0.030, 0.050, 0.030), (0.052, 0.052, 0.044)), 0.028)
        d = smin(d, muzzle(q), 0.045)
        d = smin(d, ell(q, (0.066, -0.006, -0.038), (0.050, 0.062, 0.060)), 0.034)
        d = smin(d, ell(q, (0.092, -0.030, -0.072), (0.038, 0.046, 0.052)), 0.030)
        d = smin(d, ell(q, (0.040, 0.081, 0.0425), (0.030, 0.0165, 0.0090), brow), 0.012)          # brow over the eye
        # Socket, lids, eyeball stays free.
        r = np.linalg.norm(q - eye, axis=1)
        d = smin(d, r - EYE_R * 1.16, 0.007)
        d = smax(d, -smax(opening(q), r - EYE_R * 1.5, 0.002), 0.0022)
        d = np.maximum(d, -(r - EYE_R * 0.99))
        d = smax(d, -smax(z - mouth(y), 0.071 - y, 0.006), 0.0035)
        d = np.maximum(d, -box(q, (0, 0.115, -0.063), (0.0185, 0.050, 0.016), 0.010))
        return smax(d, -(z + 0.125), 0.01)

    g = solid(head, C + [-0.17, -0.16, -0.15], C + [0.17, 0.23, 0.12], 0.0027, 2)
    q = F(g.v)
    amount = 0.0002 + 0.0006 * smoothstep(0.02, 0.05, q[:, 2]) + 0.0018 * smoothstep(0.045, 0.085, q[:, 0]) * smoothstep(0.02, -0.04, q[:, 2]) + 0.0008 * smoothstep(0.03, -0.05, q[:, 1])
    amount = amount * smoothstep(0.0, 0.012, np.linalg.norm(q - eye, axis=1) - EYE_R * 1.3)
    g.at["deep"] = muzzle(q)
    fur.lay(g, flow_head, amount, 46)
    d = np.linalg.norm(q - eye, axis=1)
    w = 0.25 + 0.65 * smoothstep(0.045, 0.028, d) + 0.25 * smoothstep(0.09, 0.13, q[:, 1])
    seen = ~((np.linalg.norm(g.centers() - C - EYE * np.where(g.centers()[:, :1] < 0, [-1, 1, 1], [1, 1, 1]), axis=1) < EYE_R * 1.03) & ((g.centers() * np.where(g.centers()[:, :1] < 0, [-1, 1, 1], [1, 1, 1]) - C - EYE) @ AX < EYE_R * 0.35))
    low = ops.decimate(g.take(seen), 2600, w[np.unique(g.f[seen][g.f[seen] >= 0])] if len(g.take(seen).v) != len(w) else w, factor=0.02)
    c, n = low.centers() - C, low.face_normals()[0]
    inside = (n[:, 2] < -0.5) & (c[:, 1] > 0.04) & (c[:, 2] < -0.035)
    tidy(low, np.where(inside, 5, np.where(c[:, 1] < -0.03, 0, np.where(c[:, 0] > 0, 1, 2))), 0.01)
    low.at["W"] = one("head", len(low.v))
    parts.append(Part("head", low, g, group="cloth", paint="fur", density=1.75, front=0.010, back=0.012, zone="head"))
    where = smoothstep(0.055, 0.085, np.abs(low.v[:, 0])) * smoothstep(-0.005, -0.04, low.v[:, 2] - C[2]) + (low.v[:, 1] - C[1] < -0.04) * smoothstep(0.0, -0.04, low.v[:, 2] - C[2])
    k = fur.tufts(low, flow_head, where * (low.v[:, 1] - C[1] < 0.015 + 0.045 * smoothstep(-0.055, -0.085, low.v[:, 2] - C[2])), 140, lambda p: 0.034 + 0.030 * smoothstep(0.02, -0.06, p[:, 2] - C[2]), 0.034, lambda p: tone_column(p), 0.28, 3)
    k.at["W"] = one("head", len(k.v))
    cards.append(k)

    def jaw(p):
        q = F(p)
        x, y, z = q.T
        d = muzzle(q) + 0.0008 + 0.0030 * smoothstep(0.08, 0.13, y) * smoothstep(-0.085, -0.070, z)
        d = smax(d, z - mouth(y) - 0.0022, 0.0025)
        return smax(d, 0.008 - y, 0.01)

    g = solid(jaw, C + [-0.07, 0.0, -0.15], C + [0.07, 0.21, -0.03], 0.0025, 2)
    g.at["deep"] = muzzle(F(g.v))
    fur.lay(g, flow_head, 0.0004, 60)
    low = ops.decimate(g, 440)
    n = low.face_normals()[0]
    tidy(low, (n[:, 2] > 0.6).astype(int), 0.05)
    low.at["W"] = one("jaw", len(low.v))
    parts.append(Part("jaw", low, g, group="cloth", paint="fur", density=1.4, front=0.006, back=0.008, zone="jaw"))
    tongue = solid(lambda p: ell(F(p), (0, 0.105, -0.0735), (0.0175, 0.052, 0.0065)), C + [-0.03, 0.03, -0.09], C + [0.03, 0.17, -0.055], 0.0025, 1)
    low = ops.decimate(tongue, 110)
    tidy(low, (low.face_normals()[0][:, 2] > 0).astype(int), 0.1)
    low.at["W"] = one("jaw", len(low.v))
    parts.append(Part("tongue", low, tongue, group="hard", paint="plain", color="#C9525A", rough=0.35, density=0.6, drop=1))
    # Teeth: canines and a row above and below, white cones.
    pts = [(x, y, s) for s in (1, -1) for x, y in ((0.0150, 0.168), (0.0165, 0.148), (0.0175, 0.128), (0.0180, 0.108))] + [(0.0052, 0.174, 1), (0.0052, 0.166, -1)]
    gs, ws = [], []
    for x, y, s in pts:
        for m in (1, -1):
            big = 0.0115 if y in (0.168,) else 0.0062
            r = 0.0034 if big > 0.01 else 0.0034
            yy = y if s > 0 else y - 0.008
            z = float(mouth(np.array(yy))) + (0.0015 if s > 0 else -0.0020)
            t = tube([C + [m * x, yy, z + s * 0.003], C + [m * x, yy, z - s * big * 0.6], C + [m * x * 0.98, yy, z - s * big]], [r, r * 0.75, r * 0.12], 5, up=(0, 1, 0), caps=False)
            t.at["W"] = one("head" if s > 0 else "jaw", len(t.v))
            t.fa["panel"][:] = len(gs)
            gs.append(t)
    parts.append(Part("teeth", join(gs), None, group="hard", paint="plain", color="#EFE8D8", rough=0.25, density=0.5, drop=1))
    nose = solid(lambda p: np.maximum(smin(ell(F(p), (0, 0.202, -0.0285), (0.0200, 0.0125, 0.0125)), ell(F(p), (0.0085, 0.204, -0.034), (0.0095, 0.0105, 0.0095)), 0.006), -ell(F(p), (0.0098, 0.2155, -0.0320), (0.0042, 0.0050, 0.0036))), C + [-0.03, 0.18, -0.05], C + [0.03, 0.225, -0.01], 0.0013, 1)
    low = ops.decimate(nose, 220)
    charts(low, 2, np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1.0]]), least=0.2)
    low.at["W"] = one("head", len(low.v))
    parts.append(Part("nose", low, nose, group="hard", paint="nose", density=1.4, front=0.004, back=0.004))

    def ear(p):
        q = (F(p) - EAR.astype(np.float32)) @ EAR_AXES.T.astype(np.float32)
        u, v, h = q.T
        t = np.clip(h / 0.112, -0.25, 1)
        w = 0.042 * np.clip(1 - np.clip(t, 0, 1) ** 1.25, 0.0, 1) ** 0.85 + 0.0035
        th = 0.0165 * (1 - 0.62 * np.clip(t, 0, 1))
        d = (np.sqrt((u / w) ** 2 + (v / th) ** 2) - 1) * np.minimum(w, th)
        d = smax(d, np.maximum(h - 0.110, -0.024 - h), 0.006)
        return smax(d, -ell(q, (0, 0.017, 0.040), (0.0255, 0.0150, 0.046)), 0.004)

    e0 = C + EAR
    g = solid(ear, e0 + [-0.045, -0.05, -0.03], e0 + [0.075, 0.05, 0.135], 0.0023, 2)
    fur.lay(g, lambda p: np.tile(_h, (len(p), 1)), 0.0006, 70)
    low = ops.decimate(g, 200)
    n = low.normals()[np.where(low.f < 0, low.f[:, [2]], low.f)].mean(1)
    tidy(low, (n @ _v > 0).astype(int), 0.1)
    low.at["W"] = one("ear_r", len(low.v))
    parts.append(Part("ear", low, g, group="cloth", paint="fur", density=1.3, front=0.005, back=0.006, mirror=True, zone="ear"))
    h = (low.v - C - EAR) @ EAR_AXES.T
    k = fur.tufts(low, lambda p: np.tile(_h - 0.35 * EAR_AXES[0] * np.sign((p - C - EAR) @ EAR_AXES[0])[:, None], 1).reshape(-1, 3), (h[:, 1] > 0.004) * (h[:, 2] < 0.035) * (h[:, 2] > -0.01) * 1.0, 7, 0.042, 0.022, lambda p: np.full(len(p), 2), 0.25, 4)
    k.at["W"] = one("ear_r", len(k.v))
    cards += [k, k.mirrored()]

    # ---- neck and ruff
    def ruff(p):
        q = folded(p)
        d = cone(q, C + [0, -0.030, -0.070], (0, -0.006, 1.40), 0.084, 0.106)
        d = smin(d, ell(q, (0.0, 0.055, 1.425), (0.098, 0.082, 0.105)), 0.03)
        d = smin(d, ell(q, (0.060, -0.030, 1.45), (0.082, 0.088, 0.080)), 0.03)
        return smax(d, 1.33 - q[:, 2], 0.01)

    g = solid(ruff, (-0.2, -0.17, 1.30), (0.2, 0.19, 1.70), 0.0040, 2)
    z = g.v[:, 2]
    fur.lay(g, flow_neck, 0.0036 * smoothstep(1.62, 1.52, z), 30, 0.10)
    low = ops.decimate(g, 1000)
    tidy(low, (low.face_normals()[0][:, 1] > 0).astype(int), 0.05)
    low.at["W"] = H.weigh(low.copy(), 10, 2).at["W"]
    z = low.v[:, 2]
    up = smoothstep(1.46, 1.60, z)
    down = smoothstep(1.46, 1.38, z)
    w = np.zeros((len(z), 44))
    w[:, J["head"]], w[:, J["chest"]], w[:, J["neck"]] = up, down, 1 - up - down
    low.at["W"] = w
    parts.append(Part("ruff", low, g, group="cloth", paint="fur", density=1.0, front=0.018, back=0.018, zone="ruff"))
    k = fur.tufts(low, flow_neck, smoothstep(1.50, 1.52, z + 0.25 * np.minimum(0.06 - low.v[:, 1], 0)) * smoothstep(1.63, 1.57, z), 240, 0.056, 0.036, lambda p: tone_column(p), 0.26, 5)
    z = k.v[:, 2]
    up, down = smoothstep(1.46, 1.60, z), smoothstep(1.46, 1.38, z)
    k.at["W"] = np.zeros((len(z), 44))
    k.at["W"][:, J["head"]], k.at["W"][:, J["chest"]], k.at["W"][:, J["neck"]] = up, down, 1 - up - down
    cards.append(k)

    # ---- arms and hands
    sh, el, wr = j["upperarm_r"], j["forearm_r"], j["hand_r"]
    d1, d2 = (el - sh) / np.linalg.norm(el - sh), (wr - el) / np.linalg.norm(wr - el)

    def limb(p):
        d = H.dist(p, 6) - 0.0115 + 0.0060 * smoothstep(1.6, 2.0, H.arm(p)) - 0.007 * smoothstep(0.0, -0.03, p[:, 1] - 0.0 - (p[:, 0] - 0.385) * 0.4)
        d = smax(d, path(p, [sh, el, wr], [0.100, 0.076, 0.062], 0.03), 0.012)
        return smax(d, (p - (wr + d2 * 0.004)) @ d2.astype(np.float32), 0.006)

    lo, hi = np.minimum(sh, wr) - 0.12, np.maximum(sh, wr) + 0.12
    g = solid(limb, lo, hi, 0.0036, 2)
    arm_flow = lambda p: d1 + (d2 - d1) * smoothstep(0.8, 1.2, H.arm(p))[:, None] + np.array([0, -0.25, 0])
    fur.lay(g, arm_flow, 0.0016, 46)
    low = ops.decimate(g, 620)
    n = low.normals()[np.where(low.f < 0, low.f[:, [2]], low.f)].mean(1)
    tidy(low, (n[:, 1] > 0).astype(int), 0.05)
    H.weigh(low, 4, 2)
    parts.append(Part("arm", low, g, group="cloth", paint="fur", density=1.0, front=0.01, back=0.012, mirror=True, zone="arm"))
    t = H.arm(low.v)
    k = fur.tufts(low, arm_flow, smoothstep(0.0, -0.03, low.v[:, 1] - (low.v[:, 0] - 0.385) * 0.4) * (t > 0.3) * (t < 1.85), 34, 0.056, 0.036, lambda p: tone_column(p), 0.26, 7)
    H.weigh(k, 4, 0)
    cards += [k, k.mirrored()]

    r = H.body.bind().rot[J["hand_r"]]
    b_ = lambda v: np.array([v[0], -v[2], v[1]], np.float32)
    X, Y, Z = b_(r[:, 0]), b_(r[:, 1]), b_(r[:, 2])

    def paw(p):
        d = np.maximum(H.dist(p, 1) - 0.0045, np.maximum((p - wr) @ -Y - 0.088, (p - wr) @ Y - 0.02))
        for a, rad in (("index", 0.0120), ("middle", 0.0124), ("ring", 0.0120), ("pinky", 0.0110)):
            pts = [j[f"{a}{k}_r"] for k in "123"] + [j[a + "_end_r"] - (j[a + "_end_r"] - j[a + "3_r"]) * 0.15]
            d = smin(d, path(p, pts, [rad * 1.02, rad, rad, rad * 0.98]), 0.0030)
            tip = pts[-1] + (j[a + "_end_r"] - j[a + "3_r"]) / np.linalg.norm(j[a + "_end_r"] - j[a + "3_r"]) * 0.009
            d = smin(d, cone(p, tip + X * 0.004, tip + X * 0.002 + (tip - pts[-1]) * 0.9, 0.0036, 0.0012), 0.0015)
            d = smin(d, ell(p, pts[-1] - X * 0.0075, (0.0085, 0.0085, 0.0085)), 0.002)
        pts = [j["thumb1_r"], j["thumb2_r"], j["thumb3_r"], j["thumb_end_r"]]
        d = smin(d, path(p, pts, [0.0165, 0.0150, 0.0140, 0.0122]), 0.005)
        t = pts[-1] + (pts[-1] - pts[-2]) / np.linalg.norm(pts[-1] - pts[-2]) * 0.008
        d = smin(d, cone(p, t, t + (t - pts[-1]) * 0.9, 0.0038, 0.0012), 0.0015)
        m = (j["index1_r"] + j["pinky1_r"]) / 2
        return smin(d, ell(p, m + Y * 0.018 - X * 0.0105, (0.021, 0.021, 0.0125), np.stack([Z, Y, X])), 0.004)

    lo, hi = np.minimum(wr, j["middle_end_r"]) - 0.075, np.maximum(wr, j["thumb_end_r"]) + 0.06
    g = solid(paw, lo, hi, 0.0022, 2)
    fur.lay(g, lambda p: np.tile(-Y, (len(p), 1)), 0.0003, 80)
    g.at["pad"] = smoothstep(0.55, 0.80, -(g.smooth(3, 0.5, values=g.normals()) @ X))
    low = ops.decimate(g, 780)
    n = low.normals()
    n = low.smooth(2, 0.5, values=n)[np.where(low.f < 0, low.f[:, [2]], low.f)].mean(1)
    tidy(low, (n @ X > 0.0).astype(int), 0.04)
    H.weigh(low, 0, 1)
    parts.append(Part("hand", low, g, group="cloth", paint="fur", density=1.15, front=0.005, back=0.006, mirror=True, zone="hand"))

    # ---- jersey
    def jersey(p):
        q = folded(p)
        d = H.dist(q, 14) - 0.024
        z = q[:, 2]
        d = smin(d, ell(q, (0.080, 0.030, 1.27), (0.118, 0.128, 0.150)), 0.03)
        rx = np.interp(z, [0.86, 1.0, 1.12, 1.26], [0.205, 0.197, 0.190, 0.192])
        ry = np.interp(z, [0.86, 1.0, 1.12, 1.26], [0.172, 0.164, 0.158, 0.150])
        a = np.arctan2(q[:, 1] - 0.012, q[:, 0])
        flute = smoothstep(1.16, 0.89, z) * (0.0042 * np.cos(8 * a + 0.7 + 5 * z) + 0.0036 * np.cos(5 * a - 4 * z))
        skirt = (np.hypot(q[:, 0] / rx, (q[:, 1] - 0.012) / ry) - 1) * np.minimum(rx, ry) - flute
        d = smin(d, np.maximum(skirt, z - 1.27), 0.035)
        d = smax(d, arm_hole(q[:, 0], z), 0.008)
        d = smax(d, -neck_hole(q), 0.008)
        d = smax(d, hem(q[:, 1]) - z, 0.006)
        return np.maximum(d, -np.maximum(skirt + 0.010, z - 0.965))

    g = solid(jersey, (-0.30, -0.22, 0.86), (0.30, 0.24, 1.52), 0.0042, 2)
    a = np.arctan2(g.v[:, 1], g.v[:, 0])
    f2 = billow(np.stack([np.cos(a) * 1.7, np.sin(a) * 1.7, g.v[:, 2] * 2.6 + 1.0 * np.abs(np.sin(a))], 1), 8)
    f3 = billow(np.stack([g.v[:, 0] * 9 + g.v[:, 2] * 7, g.v[:, 1] * 6, g.v[:, 2] * 13 - np.abs(g.v[:, 0]) * 9], 1), 11)
    push(g, (f2 * 0.006 + f3 * 0.0055) * smoothstep(0.90, 0.95, g.v[:, 2])).smooth(2, 0.5)
    low = ops.decimate(g, 1560)
    c, n = low.centers(), low.face_normals()[0]
    inner = np.einsum("ij,ij->i", n[:, :2], c[:, :2] - [0, 0.012]) < -0.02
    tidy(low, np.where(inner & (c[:, 2] < 1.0), 3, np.where(inner & (c[:, 2] > 1.36), 4, (n[:, 1] > 0).astype(int))), 0.01)
    H.weigh(low, 14, 3)
    parts.append(Part("jersey", low, g, paint="jersey", front=0.014, back=0.016, density=1.05))

    # ---- shorts and legs
    hip, kn, an = j["thigh_r"], j["shin_r"], j["foot_r"]

    def shorts(p):
        q = folded(p)
        z = q[:, 2]
        d = H.dist(q, 10) - 0.018
        d = smin(d, cone(q, hip + V(0.012, 0.004, 0), kn + V(0.010, 0.006, 0.0), 0.106, 0.112), 0.03)
        a = np.arctan2(q[:, 1] - 0.0, q[:, 0] - np.interp(z, [0.48, 0.9], [0.142, 0.10]))
        d = d - smoothstep(0.80, 0.56, z) * (0.0040 * np.cos(7 * a + 1 + 6 * z) + 0.0036 * np.cos(4 * a - 5 * z))
        d = smax(d, np.where(z < 0.82, 0.008 - q[:, 0], -1.0), 0.016)
        inner = d + 0.0100
        d = smax(smax(d, 0.540 - z, 0.006), z - 0.99, 0.008)
        return np.maximum(d, -np.maximum(inner, z - 0.60))

    g = solid(shorts, (-0.30, -0.20, 0.51), (0.30, 0.22, 1.02), 0.0042, 2)
    f = billow(np.stack([g.v[:, 0] * 9, g.v[:, 1] * 9 + g.v[:, 2] * 6, g.v[:, 2] * 15], 1), 5)
    push(g, f * 0.0055 * smoothstep(0.54, 0.58, g.v[:, 2])).smooth(1, 0.5)
    low = ops.decimate(g.take(g.centers()[:, 2] < 0.955), 1050)
    c, n = low.centers(), low.face_normals()[0]
    mid = np.where(c[:, 0] > 0, 1, -1) * np.interp(c[:, 2], [0.48, 0.9], [0.142, 0.10])
    inside = (c[:, 2] < 0.61) & (((c[:, 0] - mid) * n[:, 0] + c[:, 1] * n[:, 1]) < 0)
    tidy(low, (n[:, 1] > 0) + 2 * (c[:, 0] > 0) + 4 * inside, 0.01)
    H.weigh(low, 10, 3)
    parts.append(Part("shorts", low, g, paint="shorts", front=0.014, back=0.014, density=0.8))

    def leg(p):
        d = H.dist(p, 5) - 0.0105 + 0.013 * smoothstep(0.47, 0.55, p[:, 2]) - 0.010 * smoothstep(-0.02, -0.07, p[:, 1]) * smoothstep(0.50, 0.40, p[:, 2]) * smoothstep(0.12, 0.2, p[:, 2])
        d = smax(d, 0.006 - p[:, 0], 0.008)
        return smax(smax(d, p[:, 2] - 0.66, 0.004), 0.075 - p[:, 2], 0.004)

    g = solid(leg, (-0.01, -0.17, 0.05), (0.28, 0.15, 0.69), 0.0036, 2)
    leg_flow = lambda p: np.stack([0 * p[:, 0], np.full(len(p), -0.30), np.full(len(p), -1.0)], 1)
    fur.lay(g, leg_flow, 0.0016, 44)
    low = ops.decimate(g.take(g.centers()[:, 2] < 0.65), 420)
    tidy(low, (low.normals()[np.where(low.f < 0, low.f[:, [2]], low.f)].mean(1)[:, 1] > 0).astype(int), 0.05)
    H.weigh(low, 4, 2)
    parts.append(Part("leg", low, g, group="cloth", paint="fur", density=0.9, front=0.01, back=0.012, mirror=True, zone="leg"))
    k = fur.tufts(low, leg_flow, (low.v[:, 2] < 0.52) * smoothstep(-0.02, -0.06, low.v[:, 1]), 26, 0.058, 0.038, lambda p: tone_column(p), 0.26, 9)
    H.weigh(k, 4, 0)
    cards += [k, k.mirrored()]
    o, A = H.foot_frame()
    A32, o32 = A.astype(np.float32), o.astype(np.float32)
    TOES = [(-0.034, 0.128), (-0.0115, 0.143), (0.0125, 0.143), (0.035, 0.126)]

    def foot(q):
        s, f, u = q.T
        d = ell(q, (0, -0.030, 0.042), (0.040, 0.044, 0.044))
        d = smin(d, cone(q, V(0, -0.012, 0.085), V(0, 0.060, 0.045), 0.040, 0.038), 0.03)
        d = smin(d, ell(q, (0.0, 0.085, 0.034), (0.050, 0.058, 0.034)), 0.025)
        for a, b in TOES:
            d = smin(d, ell(q, (a, b, 0.024), (0.0155, 0.031, 0.0235)), 0.0035)
            d = smin(d, cone(q, V(a, b + 0.026, 0.022), V(a, b + 0.043, 0.011), 0.0058, 0.0016), 0.0015)
        return smax(d, 0.003 - u, 0.004)

    g = solid(foot, (-0.07, -0.09, -0.01), (0.07, 0.20, 0.14), 0.0027, 2)
    fur.lay(g, lambda p: np.tile([0, 1.0, -0.4], (len(p), 1)), 0.0005, 70)
    low = ops.decimate(g.take(g.centers()[:, 2] > 0.0032), 520)
    charts(low, 6, least=0.06)
    for m in (g, low):
        m.v = m.v @ A + o
    g.at["flow"] = g.at["flow"] @ A
    f = (low.v - o) @ A.T
    toe = smoothstep(0.085, 0.120, f[:, 1])
    w = np.zeros((len(f), 44))
    shin = smoothstep(0.075, 0.12, f[:, 2]) * 0.5
    w[:, J["toes_r"]], w[:, J["foot_r"]], w[:, J["shin_r"]] = toe, 1 - toe - shin * (1 - toe), shin * (1 - toe)
    low.at["W"] = w
    parts.append(Part("foot", low, g, group="cloth", paint="fur", density=1.0, front=0.006, back=0.008, mirror=True, zone="foot"))

    # ---- tail
    tp = tail_points()
    line = catmull(g2b(np.concatenate([tp, [tp[-1] + (tp[-1] - tp[-2]) * 0.55]])), 15)
    rad = np.interp(np.linspace(0, 1, 15), [0, 0.10, 0.35, 0.62, 0.85, 1.0], [0.030, 0.040, 0.062, 0.072, 0.052, 0.012])
    g = solid(lambda p: path(p, line, rad, 0.01), line.min(0) - 0.10, line.max(0) + 0.10, 0.0040, 2)
    tang = np.gradient(line, axis=0)
    tail_flow = lambda p: tang[np.linalg.norm(p[:, None] - line[None], axis=2).argmin(1)] * 25 + 0.35 * (p - line[np.linalg.norm(p[:, None] - line[None], axis=2).argmin(1)]) * 14
    fur.lay(g, tail_flow, 0.0040 * smoothstep(0.0, 0.10, np.linalg.norm(g.v - line[0], axis=1)), 28, 0.11)
    low = ops.decimate(g, 620)
    tidy(low, (low.normals()[np.where(low.f < 0, low.f[:, [2]], low.f)].mean(1)[:, 0] > 0).astype(int), 0.05)

    def tail_w(p):
        b = g2b(tp)
        s = np.linalg.norm(p[:, None] - line[None], axis=2).argmin(1) / 14.0 * 4.55
        w = np.zeros((len(p), 44))
        x = np.clip(s - 0.5, -0.5, 3.0)
        i = np.clip(np.floor(x).astype(int), 0, 2)
        f = smoothstep(0.1, 0.9, np.clip(x - i, 0, 1))
        w[np.arange(len(p)), J["tail1"] + i] = 1 - f
        w[np.arange(len(p)), J["tail1"] + i + 1] += f
        return w
    low.at["W"] = tail_w(low.v)
    low.at["W"] = low.smooth(2, 0.5, values=low.at["W"])
    parts.append(Part("tail", low, g, group="cloth", paint="fur", density=0.9, front=0.018, back=0.018, zone="tail"))
    k = fur.tufts(low, tail_flow, np.linalg.norm(low.v - line[0], axis=1) > 0.06, 130, 0.082, 0.046, lambda p: tone_column(p, "tail"), 0.28, 13)
    k.at["W"] = tail_w(k.v)
    cards.append(k)

    # ---- scarf
    ring = [np.array([0.122 * np.cos(a), 0.010 + 0.118 * np.sin(a), 1.468 - 0.030 * np.sin(a) + 0.006 * np.sin(3 * a)]) for a in np.linspace(0, 2 * np.pi, 25)]
    ends = [([(-0.066, 0.122, 1.435), (-0.090, 0.160, 1.385), (-0.102, 0.172, 1.30), (-0.112, 0.172, 1.20), (-0.118, 0.168, 1.10)], 0.040), ([(-0.056, 0.128, 1.430), (-0.050, 0.174, 1.375), (-0.050, 0.190, 1.30), (-0.052, 0.196, 1.23)], 0.038)]
    ends = [(catmull(a, 9), w) for a, w in ends]

    def scarf(p):
        d = None
        for a, b in zip(ring[:-1], ring[1:]):
            m = (a + b) / 2
            out = np.array([m[0], m[1] - 0.010, 0]); out /= np.linalg.norm(out)
            q = p - m.astype(np.float32)
            t = (b - a) / np.linalg.norm(b - a)
            along, up, o_ = q @ t.astype(np.float32), q[:, 2], q @ out.astype(np.float32)
            wv = 0.0032 * np.cos(up * 190 + along * 25)
            e = np.maximum((np.sqrt((up / 0.032) ** 2 + (o_ / 0.0165) ** 2) - 1) * 0.0165 - wv, np.abs(along) - np.linalg.norm(b - a) * 0.62)
            d = e if d is None else smin(d, e, 0.004)
        d = smin(d, ell(p, (-0.060, 0.130, 1.432), (0.034, 0.026, 0.030)), 0.008)
        for pts, w in ends:
            for i in range(len(pts) - 1):
                m, t = (pts[i] + pts[i + 1]) / 2, pts[i + 1] - pts[i]
                l = np.linalg.norm(t); t = t / l
                n = np.cross([1, 0, 0], t); n /= np.linalg.norm(n)
                s = np.cross(t, n)
                k = i / 8
                d = smin(d, box(p, m, (w * (0.72 + 0.28 * k), 0.0065, l * 0.62), 0.005, np.stack([s, n, t])), 0.004)
        return d

    g = solid(scarf, (-0.17, -0.14, 1.06), (0.17, 0.23, 1.53), 0.0032, 2)
    low = ops.decimate(g, 1120)
    c, n = low.centers(), low.normals()[np.where(low.f < 0, low.f[:, [2]], low.f)].mean(1)
    o_ = c - [0, 0.010, 0]
    lab = np.where((c[:, 2] < 1.40) & (c[:, 1] > 0.13), 4 + (n[:, 1] > 0), (np.einsum("ij,ij->i", n[:, :2], o_[:, :2]) > 0) + 2 * (o_[:, 1] > 0))
    tidy(low, lab, 0.02)
    z = low.v[:, 2]
    w = np.zeros((len(z), 44))
    nk = smoothstep(1.41, 1.45, z)
    w[:, J["neck"]], w[:, J["chest"]] = 0.75 * nk, 1 - 0.75 * nk
    low.at["W"] = w
    parts.append(Part("scarf", low, g, paint="scarf", front=0.008, back=0.010, density=1.0))
    fr = []
    for pts, w in ends:
        t = pts[-1] - pts[-2]; t /= np.linalg.norm(t)
        for x in np.linspace(-w * 0.9, w * 0.9, 8):
            a = pts[-1] + np.array([x, 0, 0])
            fr.append(tube([a, a + t * 0.022 + [0, 0.002, 0], a + t * 0.050], [0.0042, 0.0046, 0.0030], 4, up=(0, 1, 0)))
            fr[-1].fa["panel"][:] = len(fr)
    k = join(fr)
    k.at["W"] = one("chest", len(k.v))
    parts.append(Part("fringe", k, None, paint="plain", color="#EFEDE8", rough=0.9, density=0.5, drop=2))

    # ---- eyes and tufts
    H.marks.update(eye_r=C + EYE, eye_l=(C + EYE) * [-1, 1, 1], eye_radius=EYE_R)
    e = H.eyes(iris=lin("#8FD2F2"), size=1.42, white=(0.42, 0.41, 0.40), pupil=0.25)
    a = np.radians(10)
    c0 = C + EYE
    e.low.v = (e.low.v - c0) @ np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]]) + c0
    e.opts["turn"] = float(a)
    parts.append(e)
    g = join(cards)
    print("  tufts", len(g.f) // 2)
    parts.append(Part("tufts", g, None, group="hair", paint="tufts", strands=True, density=4.0, drop=2, keep=0.7))
    ears = {s: (np.array([m * (C + EAR)[0], (C + EAR)[2], -(C + EAR)[1]]), np.eye(3)) for s, m in (("r", 1), ("l", -1))}
    return parts, {"bind": {"tail": tail_points(), "ears": ears}, "anim": {"ears": {"alive": True, "stiffness": 260, "damping": 14, "length": 0.09, "limit": 0.45, "gravity": 0},
                   "tail": {"alive": True, "stiffness": 70, "damping": 7, "length": 0.28, "limit": 0.6, "gravity": 0}}}


# ---------------------------------------------------------------- colours of the coat

def zones(p, zone=None, wob=0.0):
    """Shares of cream and coal at points; the rest is grey."""
    q = np.abs(p * [1, 0, 0]) + p * [0, 1, 1]
    x, y, z = (q - C).T
    head = (q[:, 2] > 1.60 + 0.35 * (y < 0) * 0) | (y > 0.06) & (q[:, 2] > 1.52)
    if zone in ("head", "jaw", "ear"):
        head[:] = True
    elif zone is not None:
        head[:] = False
    cream, coal = np.zeros(len(p)), np.zeros(len(p))
    line = np.interp(x, [0, 0.005, 0.011, 0.020, 0.032, 0.045, 0.057, 0.068, 0.080, 0.092, 0.104], [0.020, 0.030, 0.050, 0.063, 0.066, 0.060, 0.044, 0.016, -0.018, -0.050, -0.088]) + wob
    back = np.interp(z, [-0.13, -0.06, 0.0, 0.05], [-0.055, -0.035, 0.012, 0.030]) + wob
    c = smoothstep(-0.004, 0.004, line - z) * smoothstep(-0.005, 0.005, y - back)
    c = np.maximum(c, smoothstep(0.075, 0.095, y))
    k = (1 - c) * smoothstep(-0.075, -0.035, y + wob)
    k = np.maximum(k, (1 - c) * smoothstep(0.02, 0.05, z))
    k = k * (0.45 + 0.55 * smoothstep(0.030, 0.062, z + 0.8 * x))
    blaze = smoothstep(1.2, 0.5, np.hypot(x / 0.0095, (z - 0.068) / 0.030) + wob * 30) * 0.8
    cream, coal = np.where(head, c, cream), np.where(head, np.maximum(k * (1 - blaze), 0), coal)
    if zone == "ear":
        cream[:], coal[:] = 0, 1
    b = ~head
    neck = b & (q[:, 2] > 1.30) & (q[:, 0] < 0.19)
    front = smoothstep(-0.012, 0.012, q[:, 1] - 0.012 - 0.25 * (q[:, 0] - 0.05) + wob * 1.5) * smoothstep(0.150, 0.120, q[:, 0] + wob * 2)
    cream = np.where(neck, front, cream)
    coal = np.where(neck, (1 - front) * smoothstep(-0.02, -0.07, q[:, 1] + wob), coal)
    return cream, coal, b & ~neck


def tone_column(p, zone=None):
    cream, coal, rest = zones(p)
    if zone == "tail":
        k = tail_tone(p)
        cream, coal, rest = k[0], k[1], np.zeros(len(p), bool)
    if rest.any():
        a, b = body_tone(p)
        cream, coal = np.where(rest, a, cream), np.where(rest, b, coal)
    return np.where(cream > 0.5, 2, np.where(coal > 0.5, 0, np.where(np.random.default_rng(1).random(len(p)) < 0.3, 3, 1)))


def body_tone(p, wob=0.0):
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    arm = (x > 0.24) & (z > 0.80) | (x > 0.165) & (z > 1.16)
    # Arms: pale from the middle of the forearm, dark on the back of the upper arm.
    s = (x - 0.385) * 0.60 - (z - 1.172) * 0.80
    cream = np.where(arm, smoothstep(0.085, 0.120, s + wob * 2), smoothstep(0.330, 0.285, z + wob * 2))
    cream = np.maximum(cream, np.where(~arm, smoothstep(0.128, 0.098, x + wob) * (z > 0.3), 0))
    coal = np.where(arm, smoothstep(0.0, -0.03, y - (x - 0.385) * 0.35 + wob) * smoothstep(0.06, 0.0, s), smoothstep(-0.02, -0.055, y + wob) * smoothstep(0.38, 0.45, z)) * (1 - cream)
    return cream, coal


def tail_tone(p, wob=0.0):
    line = g2b(tail_points())
    s = np.linalg.norm(p - line[0], axis=1)
    i = np.linalg.norm(p[:, None] - line[None], axis=2).argmin(1)
    cream = np.maximum(smoothstep(3.45, 3.75, i + 0.0 + (np.linalg.norm(p - line[3], axis=1) - 0.10) * 6 * (i >= 3) - 0.0 + wob * 6), 0) * (i >= 3)
    # Underside of the curl is pale.
    mid = line.mean(0)
    inner = smoothstep(0.02, -0.02, np.linalg.norm(p - mid, axis=1) - np.linalg.norm(line[i] - mid, axis=1) + 0.028 + wob)
    cream = np.maximum(cream, inner)
    coal = (1 - cream) * smoothstep(0.03, 0.06, np.linalg.norm(p - mid, axis=1) - np.linalg.norm(line[i] - mid, axis=1) + 0.03 + wob)
    return cream, coal


wobble = lambda px: 0.0012 * noise(px.p, 260, 2, 0.5, 8) - 0.0006


def paint_fur(px, c, zone="head"):
    from kit import paint as P
    q = px.q - C

    def tone(px, t, k):
        wob = 0.0055 * k
        cream, coal, rest = zones(px.p, zone if zone in ("head", "jaw", "ear") else "body", wob)
        if zone == "tail":
            cream, coal = tail_tone(px.p, wob)
        elif rest.any():
            a, b = body_tone(px.p, wob)
            cream, coal = np.where(rest, a, cream), np.where(rest, b, coal)
        if zone in ("hand", "foot"):
            cream[:], coal[:] = 1, 0
        n = noise(px.p, 7, 3, 0.5, 9)
        g = lin(GREY) * (0.80 + 0.5 * (n[:, None] - n.mean()) * 1.4)
        out = g + (lin(CREAM) * 0.95 - g) * cream[:, None]
        return out + (lin(COAL) - out) * coal[:, None]
    P.fur(px, c, tone, clump=62 if zone in ("head", "jaw", "ear", "hand", "foot") else 44, size=0.45 if zone in ("jaw", "hand", "foot", "ear") else np.where(q[:, 1] > 0.06, 0.35, 0.8) if zone == "head" else 1.0)
    if zone in ("head", "jaw"):
        x, y, z = q.T
        r = np.linalg.norm(q - EYE, axis=1)
        o = opening(q) + 0.0010 * noise(px.p, 300, 2, 0.5, 5)
        near = (y > 0.05) * smoothstep(EYE_R * 1.75, EYE_R * 1.45, r)
        px.lay(smoothstep(0.0050, 0.0028, o) * near * 0.97, "#0B0B0D", 0.35)
        px.lay(smoothstep(0.0085, 0.0045, o) * near * 0.4, "#26282C", 0.6)
        # The line runs on from the outer corner and down beside the nose.
        a = q - EYE
        out = np.abs(a[:, 2] - 0.0085 - 0.45 * (x - EYE[0] - 0.018)) - 0.0022 * smoothstep(0.040, 0.012, x - EYE[0])
        px.lay(smoothstep(0.0018, -0.0004, out + wobble(px)) * (x > EYE[0] + 0.014) * smoothstep(0.036, 0.024, x - EYE[0]) * (y > 0.02), "#17181B", 0.6)
        m = np.where(y > 0.066, np.abs(z - mouth(y)), np.hypot(y - 0.069, z - mouth(np.full(len(y), 0.069))))
        px.lay(smoothstep(0.0050, 0.0030, m + 0.6 * wobble(px)) * (y > 0.060) * (y < 0.215), "#141316", 0.4)
        inside = (px.n[:, 2] * (1 if zone == "jaw" else -1) > 0.45) & (y > 0.072) & (m < 0.02)
        px.lay(inside * 1.0, "#141316", 0.4)
        px.lay(inside * smoothstep(-0.0035, -0.0075, px.at["deep"]), "#7E3038", 0.35)
        px.lay(smoothstep(0.0030, 0.0016, np.abs(x)) * (y > 0.176) * (z < -0.036) * (zone == "head"), "#141316", 0.4)
        dots = noise(px.p, 0.25 / px.tex, 1, 0.5, 4)
        spots = np.zeros(len(x))
        for a, b in ((0.150, -0.043), (0.150, -0.052), (0.163, -0.040), (0.163, -0.049), (0.176, -0.044), (0.137, -0.047)):
            spots = np.maximum(spots, smoothstep(0.0019, 0.0009, np.hypot(y - a, z - b)))
        px.lay(spots * (x > 0.015) * 0.8, "#2A2A2E")
        b = smoothstep(0.86, 0.0, np.hypot(x / 0.024, (y - 0.19) / 0.022) + (z < -0.02) * 0.4) * (zone == "head") * (z > -0.034)
        px.lay(b * 0.6, "#2A2B30")
    if zone == "ear":
        e = (q - EAR) @ EAR_AXES.T
        u, v, h = e.T
        m = smoothstep(1.10, 0.70, np.hypot(u / 0.0245, (h - 0.036) / 0.050) + 25 * wobble(px)) * (px.n @ EAR_AXES[1] > 0.1)
        rim = smoothstep(1.55, 1.15, np.hypot(u / 0.0245, (h - 0.036) / 0.052)) * (px.n @ EAR_AXES[1] > 0.1)
        px.lay(rim * 0.55, lin("#C9C4BC"), 0.8)
        px.lay(m * 0.90, lin("#C08079") * (0.35 + 0.75 * px.ao[:, None]), 0.6)
        px.h *= 1 - 0.7 * m
    if zone == "hand":
        wr = c.j["hand_r"]
        pad = np.zeros(len(q))
        for a in ("index", "middle", "ring", "pinky"):
            tip = c.j[a + "_end_r"] - (c.j[a + "_end_r"] - c.j[a + "3_r"]) * 0.15
            pad = np.maximum(pad, smoothstep(0.0135, 0.0115, np.linalg.norm(px.p - tip, axis=1)))
        mid = (c.j["index1_r"] + c.j["pinky1_r"]) / 2
        up = (wr - mid) / np.linalg.norm(wr - mid)
        pad = np.maximum(pad, smoothstep(0.0265, 0.0235, np.linalg.norm(px.p - mid - up * 0.018, axis=1)))
        pad = pad * smoothstep(0.35, 0.65, px.at["pad"])
        px.lay(pad, "#3A3034", 0.65)
        px.h += 0.0006 * pad
        for a in ("index", "middle", "ring", "pinky", "thumb"):
            t = c.j[a + "_end_r"] - c.j[a + "3_r"]
            t /= np.linalg.norm(t)
            end = c.j[a + "_end_r"] - (0.15 * (c.j[a + "_end_r"] - c.j[a + "3_r"]) if a != "thumb" else 0)
            d = (px.p - end) @ t
            px.lay(smoothstep(0.0100, 0.0118, d) * (np.linalg.norm(px.p - end - np.outer(d, t), axis=1) < 0.009), "#26262A", 0.3)
    if zone == "foot":
        o, A = c.foot_frame()
        s, f, u = ((px.p - o) @ A.T).T
        toe = np.array([(-0.034, 0.128), (-0.0115, 0.143), (0.0125, 0.143), (0.035, 0.126)])
        i = np.abs(s[:, None] - toe[:, 0]).argmin(1)
        px.lay(smoothstep(0.0265, 0.0295, f - toe[i, 1]) * (u < 0.032), "#26262A", 0.3)
        px.lay(smoothstep(0.006, 0.003, u) * 0.9, "#3A3034", 0.8)


def paint_nose(px, c):
    px.base("#121215", 0.24)
    from kit.native import cells
    d, g, _ = cells(px.p, 520, 3)
    px.h += 0.00018 * smoothstep(0.0, 0.3, g)
    px.lay(smoothstep(0.5, 0.2, px.ao) * 0.8, "#030303", 0.6)


def paint_eye(px, c, turn=0.0, **k):
    from kit import paint as P
    q = (px.p - np.asarray(k["center"])) @ np.array([[np.cos(turn), np.sin(turn), 0], [-np.sin(turn), np.cos(turn), 0], [0, 0, 1.0]]) + np.asarray(k["center"])
    keep, px.p = px.p, q
    P.eye(px, c, **k)
    px.p = keep


def paint_jersey(px, c):
    x, y, z = px.p.T
    front = px.n[:, 1] > 0
    px.base(RED, 0.72).weave("mesh", 0.0040, 0.00035, 0.13).vary(0.05, 7)
    a = arm_hole(x, z)
    n = neck_hole(px.p)
    h = z - hem(y)
    panel = np.abs(x) - np.interp(z, [0.88, 1.1, 1.26], [0.156, 0.146, 0.172])
    px.lay(px.on(np.maximum(-panel, z - 1.255)), "#F2F2EF", 0.72)
    px.lay(px.on(np.maximum(np.abs(panel) - 0.004, z - 1.255)), "#15161A", 0.6, lift=0.0004)
    px.groove(np.where(z < 1.255, np.abs(panel) - 0.0055, 1), 0.002, 0.0006, 0.3)
    for d in (-a, n, h):
        px.lay(px.on(np.abs(d - 0.011) - 0.0045), "#F2F2EF", 0.7, lift=0.0004)
        px.lay(px.on(d - 0.0065), "#15161A", 0.7, lift=0.0004)
        px.groove(d - 0.0165, 0.002, 0.0006, 0.3)
    twill = lambda d, e, w: px.lay(px.on(d - e) * w, "#15161A", 0.55, lift=0.0006).lay(px.on(d) * w, "#F6F6F3", 0.5, lift=0.0005)
    b, f = (~front) & (np.abs(x) < 0.16), front & (np.abs(x) < 0.17)
    twill(strokes(x, z - 1.135, [[(-0.030, 0.078), (0.006, 0.108), (0.006, -0.108)], [(-0.036, -0.108), (0.046, -0.108)]], 0.0185), 0.0065, b)
    R = 0.42
    zc = 1.288 - R
    r = np.hypot(x, z - zc)
    twill(text(np.arctan2(x, z - zc) * R, r - R, "TOP DOG", 0.046, 0.026, 0.36, 0.22), 0.0030, b)
    twill(text(-x, z - 0.995, "TOP DOG", 0.054, 0.030, 0.36, 0.22), 0.0034, f)
    u, v = (-x + 0.030) / 1.32, (z - 1.180) / 1.32
    d = np.hypot(u, v) - 0.056
    px.lay(px.on(d) * f, "#15161A", 0.5, lift=0.0006).lay(px.on(np.abs(d + 0.006) - 0.0022) * f, "#F6F6F3", 0.5, lift=0.0003)
    px.lay(px.on(snowflake(u, v, 0.043, 0.14)) * f, "#F6F6F3", 0.45, lift=0.0004)
    px.grit(0.03)


def paint_shorts(px, c):
    x, y, z = px.p.T
    px.base("#191B20", 0.66).weave("mesh", 0.0040, 0.0003, 0.14).vary(0.05, 8)
    side = px.n[:, 0] * np.sign(x) > 0.2
    w = np.abs(y + 0.004)
    px.lay(px.on(w - 0.024) * side, "#F2F2EF", 0.65, lift=0.0003)
    px.lay(px.on(w - 0.0135) * side, RED, 0.65, lift=0.0003)
    h = z - 0.540
    px.lay(px.on(np.abs(h - 0.020) - 0.004), "#F2F2EF", 0.65)
    px.groove(h - 0.012, 0.002, 0.0006, 0.3)
    px.groove(np.where(np.abs(x) < 0.02, x, 1), 0.002, 0.0006, 0.3)
    px.grit(0.03)


def paint_scarf(px, c):
    x, y, z = px.p.T
    a = np.arctan2(y - 0.010, x)
    ring = z > 1.40
    s = np.where(ring, a * 0.120, z)
    k = np.where(ring, np.abs((s / 0.090) % 1 - 0.5) * 0.090 - 0.0125, np.abs((s / 0.074) % 1 - 0.5) * 0.074 - 0.011)
    px.base(RED, 0.92)
    px.lay(px.on(k), "#F1EFEA", 0.92)
    # Knitted ribs along the length.
    v = np.where(ring, z + 0.12 * 0, x)
    rib = np.cos(v * 2 * np.pi / 0.0058)
    row = np.cos(s * 2 * np.pi / 0.0042 + 2.2 * np.abs(((v / 0.0058) % 1) - 0.5))
    px.h += 0.0007 * rib + 0.00025 * row
    px.col *= (1 + 0.20 * rib + 0.07 * row)[:, None]
    px.vary(0.06, 11).grit(0.05)


def paint_tufts(px, c):
    from kit import paint as P
    P.tufts(px, c, (COAL, GREY, CREAM, "#6B737B"))
