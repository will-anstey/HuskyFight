"""Load Bearing, College of Engineering: hard hat with a lamp, braids, high-visibility vest over a work shirt, tool belt, knee pads, big boots and a tube of blueprints on the back."""
import numpy as np

from kit import hair as K
from kit import paint as P
from kit import wear as W
from kit.geo import catmull, smoothstep, tube
from kit.native import noise
from kit.paint import lin
from kit.sdf import V, box, charts, cone, ell, folded, path, smax, smin, solid
from skins.cos import brick, gloves, hang, hit, labelled, lathe, local, near, pin, rect, recut, ribbon, rim, ring, seat, shell_of, taut, tuck, unit, worn

ORANGE, LIME, SLATE, SHIRT, LEATHER, TAN = "#FF6A14", "#D9F03A", "#39444F", "#6F8798", "#8A5530", "#C08B4E"
TONE, BLACK, BLUEPRINT = "#6C4530", "#17110E", "#1F55B5"
HEM, CHEST, WAIST = 0.985, 1.172, 1.060                                        # vest: lower edge and the two bands
SLING = (np.array([0.020, 0, 1.20]), np.array([0.771, 0, 0.636]))             # plane of the strap
ENDS = (np.array([0.212, -0.158, 0.950]), np.array([-0.206, -0.150, 1.530]))  # of the blueprint tube
HAT, TILT = np.array([0, 0.034, 1.640]), np.radians(5)
split = lambda z: np.where(z > 1.215, (z - 1.215) * 0.42, -0.02)               # the open neck of the vest


def build(H):
    from kit import ops
    from kit.human import one
    from kit.part import Part
    j = H.j
    nk, ear = j["neck"], H.marks["ear_r"]
    parts = [recut(H.head(2300, scalp=0.12, density=2.0, tone=TONE, brows="#0E0907", brow=1.15, chest=0.03, hair=BLACK, hairline=0.050, blush=0.8), H), H.eyes(iris=lin("#4E2A12")), H.lashes(0.0055), H.teeth()]

    # ---- work shirt: sleeves, yoke and collar, nothing below the armpits because the vest is closed there; at the sides it goes further down, for raised arms
    keep = lambda q: np.maximum(q[:, 0] - 0.235, q[:, 2] - 1.175 + 0.085 * smoothstep(0.09, 0.14, q[:, 0]))
    shirt, so = W.top(H, "shirt", 0.010, None, hem=0.90, arm=1.915, r=(0.064, 0.056, 0.043), neck=dict(rx=0.068, ry=0.066, y0=0.0, base=1.395), hole=keep, folds=(0.003, 0.0085), tris=1350, paint="shirt", density=1.0)
    parts += [shirt, W.collar(H, so, high=nk[2] - 0.002, gap=0.007, spread=0.75, depth=0.038, point=0.064, tris=300, paint="shirt_collar")]

    # ---- vest
    rows = ((0.96, 0.204, 0.176, -0.142), (1.08, 0.190, 0.178, -0.116), (1.20, 0.190, 0.188, -0.106), (1.26, 0.188, 0.180, -0.108))
    a, n = np.array([0.186, -0.014, 1.352], np.float32), unit((0.95, 0, -0.31)).astype(np.float32)

    def armhole(q):                                                              # beyond the shoulder, with a round lower end
        d = smax(-(q - a) @ n, 1.204 + 7 * (q[:, 1] + 0.012) ** 2 - q[:, 2], 0.03)
        return np.minimum(np.interp(q[:, 2], [1.08, 1.135, 1.175], [0.230, 0.205, 0.183]) - q[:, 0], np.where(q[:, 0] < 0.09, 1.0, d))      # nothing under the arm
    vest, vo = W.top(H, "vest", 0.025, None, hem=HEM, arm=None, hole=armhole, neck=dict(rx=0.090, ry=0.084, y0=0.004, base=1.36, slope=0.30, flare=0.2), opening=split,
                     shape=lambda q, d: smin(d, np.maximum(hang(q, rows, ((5, 0.004, 0.8, 4),)), q[:, 2] - 1.29), 0.04), folds=(0.0050, 0), tris=1580, paint="vest", density=1.1)
    parts.append(vest)
    W.trunk(vest, H)                                                             # it has no sleeves: the arms do not pull it up
    on = worn(vo, vest)
    own, k = shirt.low.at["W"].copy(), smoothstep(-0.012, 0.010, armhole(np.abs(shirt.low.v) * [1, 0, 0] + shirt.low.v * [0, 1, 1]))[:, None]
    W.ride(shirt, vest)                                                          # inside the vest the shirt stays with it, outside the sleeves go with the arms
    shirt.low.at["W"] = shirt.low.at["W"] * k + own * (1 - k)
    vest.opts["rim"] = rim(vest.high, lambda v: v[:, 2] > 0)[::5].round(4).tolist()
    lay = dict(H=H, fold=False, height=0.0062, density=1.1)
    low_pocket = lambda p: np.maximum(rect(np.abs(p[:, 0]) - 0.096, p[:, 2] - 1.047, 0.050, 0.050, 0.010), -p[:, 1])
    breast = lambda p: np.maximum(rect(p[:, 0] + 0.112, p[:, 2] - 1.243, 0.034, 0.040, 0.008), -p[:, 1])
    parts.append(W.plate(on, low_pocket, (-0.18, 0.05, 0.98), (0.18, 0.24, 1.11), name="pockets", tris=260, paint="pocket", top=1.097, **lay))
    W.ride(parts[-1], vest)
    parts.append(W.plate(on, breast, (-0.17, 0.02, 1.19), (-0.06, 0.24, 1.30), name="breast", tris=110, paint="pocket", top=1.283, **lay))
    W.ride(parts[-1], vest)
    gs = []
    for x, r, top_, lean, flat in ((-0.098, 0.0046, 0.058, 0.03, 0.6), (-0.112, 0.0060, 0.046, -0.02, 1.0), (-0.127, 0.0044, 0.052, 0.05, 1.0)):
        p, A = seat(on, V(x, 0.4, 1.268), V(0, -1, 0), fold=False, soft=0.012)
        u = unit(A[1] + A[0] * lean)
        o = p + A[2] * (0.0045 + r)
        gs.append(tube([o - u * 0.018, o + u * (top_ - 0.016), o + u * (top_ - 0.015), o + u * top_], [r, r, r * 1.1, r * (0.3 if flat < 1 else 0.8)], 6, up=A[2], flat=flat))
    parts.append(Part("pens", pin(labelled(gs), H, (-0.11, 0.12, 1.25), cloth=vest), None, group="hard", paint="pens", density=0.9, drop=1))
    # Two-way radio on the right side of the chest.
    p, A = seat(on, V(0.104, 0.4, 1.262), V(0, -1, 0), fold=False, soft=0.015)
    o = p + A[2] * 0.016

    def radio(q):
        x, u, y = local(q, o, A).T
        d = box(np.stack([x, u, y], 1), (0, 0, 0), (0.026, 0.044, 0.014), 0.006)
        d = np.minimum(d, box(np.stack([x, u, y], 1), (0, -0.026, 0.004), (0.0275, 0.020, 0.0125), 0.005))
        d = np.minimum(d, path(np.stack([x, u, y], 1), [(-0.016, 0.040, 0), (-0.016, 0.060, 0), (-0.016, 0.110, 0)], [0.0062, 0.0058, 0.0042]))
        return np.minimum(d, cone(np.stack([x, u, y], 1), (0.012, 0.040, 0), (0.012, 0.052, 0), 0.0068))
    g = solid(radio, o - 0.13, o + 0.13, 0.0024, 1)
    low = ops.decimate(g, 260)
    charts(low, 6, frame=A, least=0.04)
    parts.append(Part("radio", pin(low, H, p, cloth=vest), g, group="hard", paint="radio", density=1.2, front=0.004, back=0.006, o=o.tolist(), A=A.tolist(), drop=2))

    # ---- strap over the chest and the pockets, from one end of the tube with drawings to the other
    a, n = SLING
    d = unit(ENDS[1] - ENDS[0])
    l = np.linalg.norm(ENDS[1] - ENDS[0])
    over = lambda p: on(p) - 0.0062 * smoothstep(0.014, -0.004, np.minimum(low_pocket(p), breast(p)))
    down, pts, out = np.cross((0, 1.0, 0), n), [], []
    for t in np.radians(np.linspace(-104, 128, 25)):
        w = V(0, np.cos(t), 0) - down * np.sin(t)
        p, A = seat(over, a + w * 0.36, -w, fold=False, soft=0.016)
        pts.append(p + A[2] * 0.0046), out.append(A[2])
    pts, out = taut(a, pts), np.array(out)
    for _ in range(3):
        out[1:-1] = unit(out[:-2] + out[1:-1] * 2 + out[2:])
    ends = [ENDS[0] + d * 0.066 + V(0.012, 0.037, 0.008), ENDS[1] - d * 0.082 + V(-0.004, 0.038, -0.004)]
    pts, out = np.array([ends[0], *pts, ends[1]]), np.array([unit((0.8, 0.6, 0)), *out, unit((0, 0.75, 0.6))])
    g = ribbon(pts, out, 0.034 + 0.012 * smoothstep(1.30, 1.37, pts[:, 2]), 0.0042, under=False)
    sling = W.ride(Part("sling", H.weigh(g, 12, 2), None, paint="sling", density=1.0, keep=1.4), vest, free=(0.030, 0.080))
    k = smoothstep(0.085, 0.030, np.min([np.linalg.norm(g.v - e, axis=1) for e in ends], 0))[:, None]
    sling.low.at["W"] = sling.low.at["W"] * (1 - k) + one("chest", len(g.v)) * k
    parts.append(sling)
    p, A = seat(over, a + V(0.005, 0.4, -0.006), V(0, -1, 0), fold=False, soft=0.02)
    c_ = np.stack([unit(down), np.cross(A[2], unit(down)), A[2]])
    parts.append(Part("slider", pin(labelled([brick(p + A[2] * 0.0090, (0.017, 0.0225, 0.0024), c_)]), H, p, cloth=vest), None, group="hard", paint="plain", color="#15181B", rough=0.42, density=0.8, drop=2))
    prof = [(0.0, 0.030), (0.0, 0.0405), (0.004, 0.0435), (0.040, 0.0435), (0.0405, 0.0385), (l * 0.5, 0.0385), (l - 0.0555, 0.0385), (l - 0.055, 0.0435), (l - 0.004, 0.0435), (l, 0.0405), (l, 0.030)]
    g = lathe(ENDS[0], d, prof, 14, up=(0, -1, 0), start=True, end=True)
    parts.append(Part("tube", W.rigid(g, "chest"), None, group="hard", paint="tube", density=0.95, keep=1.8))

    # ---- trousers, knee pads, boots
    pants = W.trousers(H, hem=0.073, knee=0.081, thigh=0.098, floor=0.214, forward=-0.008, top=1.005, tris=1300, folds=1.1, stack=1.3, paint="pants", color=SLATE, pockets=True)
    parts.append(pants)
    leg = shell_of(pants)
    from rig import J
    w, z = pants.low.at["W"], pants.low.v[:, 2]
    for s in "rl":                                                               # the belt sits on the hips, and so does the cloth below it: the legs bend further down
        k = w[:, J["thigh_" + s]] * 0.75 * smoothstep(0.885, 0.940, z)
        w[:, J["thigh_" + s]] -= k
        w[:, J["hips"]] += k
    tuck(pants, lambda p: smoothstep(0.898, 0.914, p[:, 2]) * smoothstep(0.968, 0.950, p[:, 2]), 0.009)
    kn = j["shin_r"]

    def pad(p):
        x, y, z = p.T
        r = rect(x - kn[0] - 0.004, (z - kn[2] - 0.004) * 0.86, 0.056, 0.074, 0.034)
        r = np.maximum(r, kn[1] + 0.012 - y)
        t = 0.0135 * np.sqrt(np.clip(-r / 0.020, 0, 1)) + 0.0030 * smoothstep(-0.016, -0.018, rect(x - kn[0] - 0.004, (z - kn[2] + 0.004) * 0.86, 0.056, 0.074, 0.034))
        return np.maximum(leg(p) - np.maximum(t, 0.0005), r)
    g = solid(pad, (-0.0 + kn[0] - 0.08, kn[1] - 0.01, kn[2] - 0.11), (kn[0] + 0.09, kn[1] + 0.17, kn[2] + 0.11), 0.0028, 1)
    g = g.take(leg(g.centers()) > 0.001)
    low = ops.decimate(g, 200)
    charts(low, 2, frame=np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1.0]]), least=0.2)
    parts.append(Part("pads", knee(low, H), g, group="hard", paint="pads", density=1.0, mirror=True, front=0.006, back=0.006))
    bands = []
    for z in (kn[2] + 0.030, kn[2] - 0.042):
        r, w = ring(leg, (kn[0], kn[1], z), (0, 0, 1), 14, 0.0035, 0.13, 0.03, ref=(0, 1, 0))
        bands.append(ribbon(r, w, 0.024, 0.004, closed=True, under=False))
    parts.append(Part("padstraps", knee(labelled(bands), H), None, paint="plain", color="#1B1E22", rough=0.8, density=0.5, mirror=True, drop=2))
    parts.append(W.shoes(H, "tall", tris=620, high=0.132, shaft=0.058, wide=0.0115, thick=0.024, heel=0.008, wall=0.009, lip=0.006, paint="boots", upper=TAN, sole="#3A3129", lace="#E8D9B8", material="suede", density=1.05))

    # ---- tool belt
    belt = lambda f: 0.932 - 0.010 * np.cos(f)
    f = np.linspace(0, 2 * np.pi, 34, endpoint=False)
    way = np.stack([np.sin(f), np.cos(f), f * 0], 1)
    pts = np.array([hit(leg, V(0, 0.004, belt(t)) + w * 0.34, -w, 0.30) + w * 0.0045 for t, w in zip(f, way)])
    parts.append(Part("belt", W.rigid(ribbon(pts, way, 0.052, 0.0065, closed=True, under=False), "hips"), None, paint="belt", density=0.9, keep=1.8))
    o, A = seat(leg, V(0, 0.4, belt(0)), V(0, -1, 0), fold=False, soft=0.02)
    g = [brick(o + A[2] * 0.0140, (0.031, 0.031, 0.0026), A), brick(o + A[2] * 0.0178 + A[0] * 0.012, (0.003, 0.022, 0.0022), A)]
    parts.append(Part("buckle", W.rigid(labelled(g), "hips"), None, group="hard", paint="plain", color=(0.55, 0.52, 0.46), rough=0.32, metal=0.9, density=0.8, drop=2))

    def pouch(at, way, wide, tall, name, **o_):
        o, A = seat(leg, at, way, fold=False, soft=0.02)
        o = o + A[2] * 0.012
        B = lambda x, u, y, c, h, r: box(np.stack([x * (1 + 0.9 * (u - c[1])), u, y], 1), c, h, r)

        def f(q):
            x, u, y = local(q, o, A).T
            y = y + 0.9 * x * x * 4
            d = B(x, u, y, (0, -tall, 0.014), (wide, tall, 0.018), 0.014)
            d = smin(d, B(x, u, y, (0, -tall * 1.28, 0.040), (wide * 0.84, tall * 0.70, 0.019), 0.014), 0.006)
            d = smax(d, -B(x, u, y, (0, 0.0, 0.0155), (wide - 0.009, 0.030, 0.0100), 0.006), 0.003)
            return smax(d, -B(x, u, y, (0, -tall * 0.58, 0.0425), (wide * 0.84 - 0.009, 0.026, 0.0100), 0.006), 0.003)
        g = solid(f, o - 0.24, o + 0.24, 0.0030, 1)
        low = ops.decimate(g, 380)
        charts(low, 6, frame=A, least=0.03)
        parts.append(Part(name, W.rigid(low, "hips"), g, group="cloth", paint="pouch", density=1.0, front=0.006, back=0.008, o=o.tolist(), A=A.tolist(), wide=wide, tall=tall, **o_))
        return o, A
    oR, AR = pouch(V(0.45, 0.010, 0.925), V(-1, 0, 0), 0.064, 0.078, "pouch_r")
    oL, AL = pouch(V(-0.45, 0.032, 0.925), V(1, 0, 0), 0.050, 0.066, "pouch_l")
    gs = []
    at = lambda o, A, x, u, y: o + A[0] * x + A[1] * u + A[2] * y
    for x, y, h, r, k in ((-0.040, 0.013, 0.062, 0.0105, 1.0), (-0.012, 0.014, 0.050, 0.0095, 1.0)):                                       # screwdrivers
        b, u = at(oR, AR, x, -0.02, y), unit(AR[1] + AR[0] * x * 1.5)
        gs.append(tube([b, b + u * 0.030, b + u * 0.034, b + u * (h - 0.004), b + u * (h + 0.006)], [0.0035, 0.0035, r, r * 0.92, r * 0.55], 6, up=AR[2]))
    for s in (-1, 1):                                                                                                                   # pliers
        b = at(oR, AR, 0.028 + s * 0.004, -0.02, 0.014)
        gs.append(tube(catmull([b, b + AR[1] * 0.028 + AR[0] * s * 0.008, b + AR[1] * 0.056 + AR[0] * s * 0.017, b + AR[1] * 0.082 + AR[0] * s * 0.014], 6), [0.005, 0.006, 0.0068, 0.0068, 0.006, 0.004], 5, up=AR[2], flat=0.8))
    b = at(oL, AL, 0.004, 0.006, 0.0145)                                                                                                # folding rule
    gs.append(brick(b, (0.016, 0.046, 0.0055), AL))
    b, u = at(oL, AL, -0.030, -0.02, 0.014), unit(AL[1] - AL[0] * 0.10)
    gs.append(tube([b, b + u * 0.055, b + u * 0.060, b + u * 0.064], [0.0062, 0.0062, 0.0045, 0.0015], 6, up=AL[2]))
    parts.append(Part("tools", W.rigid(labelled(gs), "hips"), None, group="hard", paint="tools", density=0.8, drop=2, mid=[float(oR[1]), float(oL[1])]))
    # Hammer in a loop behind the left hip, tape measure behind the right one.
    p, A = seat(leg, V(-0.30, -0.40, 0.925), unit((0.62, 0.78, 0)), fold=False, soft=0.02)
    o, u = p + A[2] * 0.026, unit(A[1] + A[0] * 0.12)
    s = np.cross(u, A[2])
    gs = [tube([o + u * 0.050, o + u * 0.0, o - u * 0.09, o - u * 0.10, o - u * 0.225, o - u * 0.235], [0.0085, 0.0085, 0.0095, 0.0135, 0.0150, 0.010], 7, up=A[2], flat=0.8),
          tube([o + u * 0.040 + s * x for x in (-0.050, -0.030, -0.016, 0.016, 0.022, 0.036, 0.040, 0.055)], [0.004, 0.0085, 0.0125, 0.0125, 0.0100, 0.0105, 0.0155, 0.0155], 7, up=A[2])]
    parts.append(Part("hammer", W.rigid(labelled(gs), "hips"), None, group="hard", paint="hammer", density=0.9, o=o.tolist(), u=u.tolist(), drop=2))
    p, A = seat(leg, V(0.24, -0.42, 0.925), unit((-0.5, 0.85, 0)), fold=False, soft=0.02)
    o = p + A[2] * 0.030

    def tape(q):
        x, u_, y = local(q, o, A).T
        q2 = np.stack([x, u_, y], 1)
        d = smax(rect(x, u_, 0.034, 0.034, 0.022), np.abs(y) - 0.0185, 0.005)
        d = np.minimum(d, box(q2, (0.022, -0.026, 0), (0.014, 0.008, 0.013), 0.002))
        return d - 0.0015 * smoothstep(0.001, -0.001, np.hypot(x, u_) - 0.020)
    g = solid(tape, o - 0.06, o + 0.06, 0.0022, 1)
    low = ops.decimate(g, 170)
    charts(low, 6, frame=A, least=0.05)
    parts.append(Part("tape", W.rigid(low, "hips"), g, group="hard", paint="tape", density=1.0, o=o.tolist(), A=A.tolist(), front=0.004, back=0.005, drop=2))

    # ---- hard hat
    g = solid(lambda p: hat(p), (-0.16, -0.16, 1.59), (0.16, 0.26, 1.79), 0.0027, 2)
    low = ops.decimate(g, 1150)
    q = into_hat(low.centers())
    m = low.normals()[np.where(low.f < 0, low.f[:, [2]], low.f)].mean(1)
    from kit.sdf import tidy
    inside = np.einsum("ij,ij->i", m, q / np.linalg.norm(q, axis=1)[:, None]) < -0.02
    tidy(low, np.where(inside, 5, np.where(q[:, 2] > 0.075, 0, 1 + (q[:, 0] > 0) + 2 * (q[:, 1] > 0))), 0.012)
    parts.append(Part("hat", W.rigid(low, "head"), g, group="hard", paint="hat", front=0.006, back=0.008, density=1.2, keep=1.3))
    g = solid(lambda p: lamp(into_hat(p)), (-0.05, 0.12, 1.65), (0.05, 0.23, 1.74), 0.0021, 1)
    low = ops.decimate(g, 260)
    charts(low, 6, least=0.04)
    parts.append(Part("lamp", W.rigid(low, "head"), g, group="hard", paint="lamp", front=0.004, back=0.005, density=1.0, drop=2))
    p = from_hat(V(0.1165, 0.060, 0.012))                                       # pencil behind the ear
    u = unit(from_hat(V(0.110, -0.030, 0.004)) - p)
    parts.append(Part("pencil", W.rigid(tube([p - u * 0.055, p - u * 0.042, p + u * 0.085, p + u * 0.094], [0.0006, 0.0046, 0.0046, 0.0046], 6, up=(1, 0, 0)), "head"), None, group="hard", paint="pencil", density=0.9, drop=1, o=p.tolist(), u=u.tolist()))

    # ---- hair: rows under the hat, braids behind and one on each side in front
    c = K.center(H)
    knot = V(0, nk[1] - 0.078, nk[2] + 0.012)
    cap = K.cap(H, 0.0085, K.towards(knot + V(0, 0, 0.06)), tris=560, color=BLACK, light="#4A3A30", freq=70, clumps=0.0020)
    cap[0].low = cap[0].low.take(into_hat(cap[0].low.centers())[:, 2] < 0.030)
    parts += cap
    joints = [(1.24, "chest"), (nk[2] - 0.02, "chest"), (nk[2] + 0.05, "neck"), (H.p("menton")[2] + 0.05, "head")]
    rng, gs = np.random.default_rng(6), []
    back = lambda x, z, r: hit(on, V(x, -0.40, z), V(0, 1, 0)) * [1, 0, 1] + V(0, 1, 0) * (hit(on, V(x, -0.40, z), V(0, 1, 0))[1] - r)
    for i in range(15):
        row, t = i % 2, (i - 7) / 7
        a_ = t * 1.45
        s = V(np.sin(a_) * 0.075, c[1] - 0.012 - np.cos(a_) * 0.088, 1.600 - 0.016 * abs(t) - 0.012 * row)
        k = knot + V(t * 0.030, -0.010 * np.cos(t * 1.5) - 0.007 * row, 0)
        r = 0.0076 * (0.9 + 0.25 * rng.random())
        z1 = 1.262 + 0.030 * abs(t) + 0.016 * rng.random()
        lie = [back(t * w, z, r + 0.004 + 0.008 * row) for w, z in ((0.036, 1.370), (0.050, 1.325), (0.060 + 0.006 * rng.normal(), z1))]
        pts = catmull([s, s * 0.45 + k * 0.55 + V(np.sin(a_) * 0.016, -np.cos(a_) * 0.014, 0.012), k, *lie], 9)
        g = tube(pts, np.interp(np.linspace(0, 1, 9), [0, 0.12, 0.85, 1], [0.8, 1, 0.95, 0.5]) * r, 5, up=(0, 1, 0.01))
        g.fa["panel"][:] = i
        gs.append(g)
    a, n = SLING
    above = lambda p: over(p) - 0.0085 * smoothstep(0.030, 0.018, np.abs((p - a) @ n))                                                  # the left one lies on the strap
    front = lambda x, z, r: hit(above, V(x, 0.40, z), V(0, -1, 0)) + V(0, r, 0)
    for s in (1, -1):
        a_, r = V(s * 0.079, ear[1] + 0.036, 1.602), 0.0072
        pts = catmull([a_, a_ + V(s * 0.010, 0.012, -0.045), V(s * 0.088, ear[1] + 0.050, 1.500), V(s * 0.092, ear[1] + 0.036, 1.440), front(s * 0.088, 1.385, r + 0.006), front(s * 0.080, 1.325, r + 0.005)], 11)
        gs.append(tube(pts, np.interp(np.linspace(0, 1, 11), [0, 0.12, 0.85, 1], [0.8, 1, 0.95, 0.5]) * r, 5, up=(0, 1, 0.01)))
        gs[-1].fa["panel"][:] = 20
    parts.append(Part("braids", W.blend(labelled(gs), joints), None, group="hair", paint="braids", density=0.9, color=BLACK, light="#5A463A"))
    r, w = ring(lambda p: path(p, [knot + V(-0.030, 0, 0), knot + V(0.030, 0, 0)], [0.019, 0.019]), knot, (0, 0.25, 1), 14, 0.002, 0.08, 0.004)
    parts.append(Part("hairtie", W.blend(tube(r, 0.0072, 6, closed=True), joints), None, paint="cloth", color=LIME, weave="rib", density=0.8, drop=2))
    ho = ear + V(0.004, 0.004, -0.042)
    t = np.linspace(0, 2 * np.pi, 11, endpoint=False)
    hoop = tube(np.stack([ho[0] + 0 * t + 0.002 * np.cos(t), ho[1] + np.sin(t) * 0.0115, ho[2] + np.cos(t) * 0.0115], 1), 0.0015, 4, closed=True, up=(1, 0, 0))
    parts.append(Part("hoops", W.rigid(hoop, "head"), None, group="hard", paint="plain", color=(0.90, 0.62, 0.22), rough=0.25, metal=1.0, density=0.6, mirror=True, drop=1))

    parts += gloves(H, 1.84, thick=0.0026, paint="grip", smooth=5)[:1]
    return parts, {}


def knee(g, H):
    """Half shin, half thigh: stays in front of the bent knee."""
    from rig import J
    w = np.zeros((len(g.v), 44))
    k = smoothstep(0.10, -0.10, g.v[:, 2] - H.j["shin_r"][2]) * 0.5 + 0.25
    w[:, J["shin_r"]], w[:, J["thigh_r"]] = k, 1 - k
    g.at["W"] = w
    return g



# ---------------------------------------------------------------- the hat in its own axes: origin in the middle of the rim

_T = np.array([[1, 0, 0], [0, np.cos(TILT), np.sin(TILT)], [0, -np.sin(TILT), np.cos(TILT)]])
into_hat = lambda p: ((np.asarray(p) - HAT) @ _T.T).astype(np.float32)
from_hat = lambda q: np.asarray(q, float) @ _T + HAT


def brim(q):
    """Distance to the outer edge of the brim, seen from above, and the height of the brim."""
    a = np.arctan2(q[:, 0], q[:, 1])
    rx, ry = 0.1285 + 0 * a, 0.1525 + 0.046 * np.exp(-(a / 0.80) ** 4)
    return (np.hypot(q[:, 0] / rx, q[:, 1] / ry) - 1) * np.minimum(rx, ry), -0.16 * np.maximum(q[:, 1] - 0.10, 0) - 0.10 * np.maximum(-q[:, 1] - 0.09, 0)


def hat(p):
    q = into_hat(p)
    x, y, z = q.T
    u = np.abs(x)
    dome = ell(q, (0, 0, -0.004), (0.1165, 0.1405, 0.1180))
    top = smoothstep(0.030, 0.055, z)
    rib = 0.0052 * smoothstep(0.0165, 0.0125, u) + 0.0034 * smoothstep(0.0075, 0.0045, np.abs(u - 0.040 - 0.05 * (0.11 - z)))
    d = dome - rib * top
    out, h = brim(q)
    plate = smax(np.abs(z - h) - 0.0036, out, 0.003)
    d = smin(np.maximum(d, -z - 0.002), plate, 0.010)
    d = d - 0.0022 * smoothstep(0.004, 0.001, np.abs(z - h - 0.0005) - 0.001) * smoothstep(-0.008, -0.004, out)
    inner = np.maximum(ell(q, (0, 0, -0.004), (0.1095, 0.1335, 0.1110)), z - 0.030)
    return np.maximum(d, -np.maximum(inner, -z - 0.05))


def lamp(q):
    o = V(0, 0.1395, 0.045)
    a = np.radians(24)
    f, u = V(0, np.cos(a), np.sin(a)), V(0, -np.sin(a), np.cos(a))
    s = np.stack([q[:, 0], (q - o) @ u, (q - o) @ f], 1)
    d = box(s, (0, 0, 0), (0.030, 0.021, 0.014), 0.007)
    d = np.minimum(d, np.maximum(np.hypot(s[:, 0], s[:, 1]) - 0.0185, np.abs(s[:, 2] - 0.010) - 0.011))
    d = np.maximum(d, -np.maximum(np.hypot(s[:, 0], s[:, 1]) - 0.0150, 0.0185 - s[:, 2]))
    return np.minimum(d, box(s, (0, -0.0, -0.010), (0.036, 0.0125, 0.012), 0.004))


# ---------------------------------------------------------------- painting

def tape_bands(px):
    """Reflective bands of the vest: around the trunk, straight up in front, crossed behind. Distances to the lime cloth and to the silver tape."""
    x, z = px.p[:, 0], px.p[:, 2]
    u = np.abs(x)
    front = px.p[:, 1] > -0.012
    d = np.minimum(np.abs(z - CHEST), np.abs(z - WAIST))
    d = np.where(front, np.minimum(d, np.where(z > CHEST, np.abs(u - 0.098), 1)), np.minimum(d, np.where(z > CHEST, np.minimum(*(P.strokes(x, z, [[(s * 0.102, 1.440), (-s * 0.118, CHEST)]], 0.0, False) for s in (1, -1))), 1)))
    return d - 0.0335, d - 0.0225


def reflective(px, d, e):
    px.lay(px.on(d), LIME, 0.72, lift=0.0005).stitches(d + 0.0035, px.p[:, 0] + px.p[:, 2])
    px.lay(px.on(e), "#C9D0D4", 0.30, 0.55, lift=0.0004)
    k = np.minimum(np.abs(((px.p[:, 0] + px.p[:, 2]) / 0.0095) % 1 - 0.5), np.abs(((px.p[:, 0] - px.p[:, 2]) / 0.0095) % 1 - 0.5))
    px.tint(px.on(e) * smoothstep(0.10, 0.02, k), 0.72)
    px.stitches(e + 0.0030, px.p[:, 0] + px.p[:, 2], color="#7F8890")


def paint_skin(px, c, **o):
    px.ao = 1 - 0.55 * (1 - px.ao)                                              # the hat shades her face in the game already
    P.skin(px, c, **{**o, "tone": TONE})


def paint_vest(px, c, rim=(), **o):
    P.top(px, c, ORANGE, 0.74, "mesh", 0.0034, 0.00022, 0.06, 0.05, 0.02, **{**o, "zip": "#2B3036", "seams": False})
    px.lay(np.clip(1 - px.ao, 0, 1) * 0.25, "#C23A08")
    x, y, z = px.p.T
    seam = np.where(np.abs(px.n[:, 0]) > 0.6, y + 0.014, 1)
    px.groove(np.where(z < 1.20, seam, 1), 0.0022, 0.0007, 0.35)
    reflective(px, *tape_bands(px))
    b = near(px.p, np.asarray(rim))
    px.lay(px.on(b - 0.0085), "#2C343C", 0.8, lift=0.0008)
    px.stitches(b - 0.0068, x + y + z, color="#7F8C99")


def paint_pocket(px, c, top=1.0, **o):
    P.cloth(px, c, ORANGE, 0.74, "twill", 0.0022, 0.00016, 0.06, 0.04, 0.02)
    z = px.p[:, 2]
    if top < 1.2:
        reflective(px, *tape_bands(px))
    px.lay(px.on(top - z - 0.0085), "#2C343C", 0.8, lift=0.0008).stitches(top - z - 0.0068, px.p[:, 0], color="#7F8C99")
    px.edges("#FFB27A", 0.35)


def paint_shirt(px, c, **o):
    P.top(px, c, SHIRT, 0.86, "twill", 0.0020, 0.00018, 0.10, 0.05, 0.02, cuff=0.0, **o)
    check(px)
    t = c.arm(px.q)
    l = (1.915 - t) * 0.236
    on_arm = px.q[:, 0] > c.j["upperarm_r"][0] + 0.05
    px.groove(np.where(on_arm, l - 0.052, 1), 0.0022, 0.0008, 0.4).stitches(np.where(on_arm, l - 0.048, 1), px.p[:, 1] + px.p[:, 2], color="#A8BBC8")
    x = px.p[:, 0]
    f = (px.n[:, 1] > 0.1) & (px.q[:, 0] < 0.10)
    px.groove(np.where(f, np.abs(x) - 0.016, 1), 0.0018, 0.0005, 0.25)
    for z in (1.372, 1.300, 1.228):
        r = np.hypot(x, px.p[:, 2] - z) - 0.0056
        px.lay(px.on(r) * f, "#E9E4D6", 0.35, lift=0.0010)


def check(px):
    """Woven squares in the colours of the sky and of rust."""
    u, v = px.uv.T
    k = lambda a, s, w: smoothstep(w + 0.0012, w - 0.0004, np.abs(((a / s) % 1) - 0.5) * s)
    px.tint(np.clip(k(u, 0.040, 0.0085) + k(v, 0.040, 0.0085), 0, 2) * 0.5, np.array([0.60, 0.62, 0.66]))
    px.lay(np.clip(k(u + 0.020, 0.040, 0.0012) + k(v + 0.020, 0.040, 0.0012), 0, 1) * 0.75, "#E7C7A2")


def paint_shirt_collar(px, c, **o):
    P.cloth(px, c, SHIRT, 0.86, "twill", 0.0020, 0.00018, 0.10, 0.05, 0.02)
    check(px)
    px.edges("#A8BBC8", 0.4)


def paint_pens(px, c, **o):
    x, z = px.p[:, 0], px.p[:, 2]
    px.base("#F2C230", 0.5)
    px.lay((z > 1.314) * (x > -0.1045) * 1.0, "#E9D3A8", 0.8).lay((z > 1.3235) * (x > -0.1045) * 1.0, "#2A2A2C", 0.5)
    px.lay(((x <= -0.1045) & (x > -0.1195)) * 1.0, "#D42B2B", 0.35).lay((x <= -0.1195) * 1.0, "#1E2228", 0.35)


def paint_radio(px, c, o=None, A=None, **_):
    x, u, y = local(px.p, o, A).T
    px.base("#22262B", 0.55)
    front = y > 0.010
    px.lay(px.on(rect(x, u - 0.022, 0.019, 0.0125, 0.003)) * front, "#9FD8C0", 0.12)
    px.lay(px.on(np.minimum(np.abs(u - 0.0255) - 0.0013, np.abs(u - 0.0195) - 0.0013)) * px.on(np.abs(x) - 0.014) * front, "#2C5648", 0.2)
    px.groove(np.where(front & (u < -0.012) & (u > -0.040), ((u / 0.0056) % 1 - 0.5) * 0.0056, 1), 0.0022, 0.0009, 0.6)
    px.lay(px.on(np.maximum(np.abs(u + 0.002) - 0.0035, np.abs(np.abs(x) - 0.010) - 0.005)) * front, ORANGE, 0.45, lift=0.0006)
    px.lay((u > 0.0445) * (x > 0) * 1.0, "#3A4047", 0.4)
    px.edges("#6A727B", 0.5)


def paint_sling(px, c, **o):
    P.cloth(px, c, "#26313C", 0.74, "rib", 0.0032, 0.0004, 0.14, 0.04, 0.03)
    v = np.abs(px.uv[:, 0])
    px.stitches(v - 0.0120, px.uv[:, 1], color="#93A7B8").lay(px.on(v - 0.0028), LIME, 0.7)


def paint_tube(px, c, **o):
    d = unit(ENDS[1] - ENDS[0])
    q = px.p - ENDS[0]
    s, l = q @ d, np.linalg.norm(ENDS[1] - ENDS[0])
    x = np.cross(d, [0, -1.0, 0]); x /= np.linalg.norm(x)
    y = np.cross(x, d)
    a = np.arctan2(q @ x, q @ y) * 0.0385                                              # around, 0 on the side seen from behind
    px.base(BLUEPRINT, 0.50).vary(0.04, 14)
    g = lambda v, p, w: px.on(np.abs((v / p + 0.5) % 1 - 0.5) * p - w)
    px.lay(np.maximum(g(s, 0.0165, 0.0004), g(a, 0.0165, 0.0004)) * 0.35, "#9CC4FF")
    # Our own drawing: a truss bridge with its measures.
    u, v = s - l * 0.5, a
    B = [[(-0.20, -0.018), (0.20, -0.018)], [(-0.16, 0.016), (0.16, 0.016)], [(-0.20, -0.018), (-0.16, 0.016)], [(0.20, -0.018), (0.16, 0.016)]]
    B += [[(x0, 0.016), (x0 + 0.04, -0.018), (x0 + 0.08, 0.016)] for x0 in (-0.16, -0.08, 0.0, 0.08)]
    px.lay(px.on(P.strokes(u, v, B, 0.0014, False)), "#F2F8FF", 0.6)
    px.lay(px.on(np.minimum(P.strokes(u, v, [[(-0.20, -0.031), (0.20, -0.031)], [(-0.20, -0.036), (-0.20, -0.026)], [(0.20, -0.036), (0.20, -0.026)]], 0.0007, False), P.text(-u, v + 0.0385, "42 M", 0.0085, 0.006, 0.4, 0.24))), "#F2F8FF", 0.6)
    px.lay(px.on(P.text(a, u + 0.228, "26", 0.018, 0.013, 0.4, 0.22)), "#F2F8FF", 0.6)
    cap = (s < 0.0402) | (s > l - 0.0552)
    px.lay(cap * 1.0, "#1D2126", 0.45)
    px.lay(px.on(np.minimum(np.abs(s - 0.030), np.abs(s - l + 0.040)) - 0.0045), ORANGE, 0.45, lift=0.0004)
    px.lay(px.on(np.minimum(np.abs(s - 0.066), np.abs(s - l + 0.082)) - 0.012), "#26313C", 0.75, lift=0.0010)     # where the strap holds it
    px.edges("#5A626B", 0.3)


def paint_pants(px, c, **o):
    P.trousers(px, c, **{**o, "color": SLATE, "weave": "twill", "scale": 0.0026, "depth": 0.0003, "shade": 0.10, "stitch": "#8FA0AE"})
    q, kn = px.q, c.j["shin_r"]
    front = px.n[:, 1] > 0.0
    d = rect(q[:, 0] - kn[0] - 0.004, q[:, 2] - kn[2] - 0.045, 0.074, 0.165, 0.006)              # double knees
    px.lay(px.on(np.where(front, d, 1)), "#2C353E", 0.88, lift=0.0008).groove(np.where(front, d, 1), 0.002, 0.0006, 0.3)
    for k in (0.004, 0.010):
        px.stitches(np.where(front, d + k, 1), q[:, 0] + q[:, 2], color="#8FA0AE")
    n = noise(px.p, 22, 4, 0.6, 7)                                                                # chalk and dust
    px.lay(np.clip((n - 0.52) * 3, 0, 1) * smoothstep(0.75, 0.35, q[:, 2]) * 0.22, "#C9BFAE", 0.95)


def paint_pads(px, c, **o):
    kn = c.j["shin_r"]
    x, z = px.p[:, 0] - kn[0] - 0.004, px.p[:, 2] - kn[2] + 0.004
    px.base("#1E2226", 0.62)
    d = rect(x, z * 0.86, 0.056, 0.074, 0.034)
    px.lay(px.on(d + 0.0165), "#2F363D", 0.40)
    px.groove(d + 0.0165, 0.0024, 0.0008, 0.5)
    for k in (-0.022, 0.0, 0.022):
        px.groove(np.where(d < -0.022, z - k, 1), 0.0035, 0.0016, 0.5)
    px.lay(px.on(np.maximum(np.abs(np.abs(z) - 0.044) - 0.0028, np.abs(x) - 0.018)), ORANGE, 0.5)
    px.edges("#6C757E", 0.6, 0.0009).grit(0.03)


def paint_boots(px, c, **o):
    P.shoe(px, c, **o)
    fo, A = c.foot_frame()
    a, f, u = ((px.p - fo) @ A.T).T
    k = o["form"]
    up = u > k["ledge"] + k["heel"] * smoothstep(0.05, 0.0, f)
    px.lay(px.on(np.maximum(k["bend"] + 0.024 - f - 7 * a ** 2, 0.004 - u)) * up, "#8C6231", 0.62, lift=0.0012)                     # toe cap
    e = u - k["rim"]
    px.lay(px.on(-e - 0.020), "#6B4A2A", 0.9, lift=0.0010)                                                                 # padded collar
    px.groove(np.where(up, np.abs(e + 0.020), 1), 0.0024, 0.0010, 0.5)
    n = noise(px.p, 30, 4, 0.6, 3)
    px.lay(np.clip((n - 0.50) * 3.2, 0, 1) * up * smoothstep(0.16, 0.03, u) * 0.35, "#5F5547", 0.95)
    tread = (~up) & (u < k["ledge"] - 0.004) & (np.abs(px.n[:, 2]) < 0.6)
    px.h -= 0.0014 * tread * (np.sin(px.uv[:, 0] * 2 * np.pi / 0.014) > 0.1)
    px.edges("#E0B57A", 0.4)


def paint_belt(px, c, **o):
    P.leather(px, c, LEATHER, 0.52, 0.00016, 0.5, 0.12)
    v = px.uv[:, 0]
    px.groove(np.abs(v) - 0.0215, 0.0018, 0.0006, 0.4).stitches(np.abs(v) - 0.0195, px.uv[:, 1], 0.0065, color="#E3C391")
    f = (px.p[:, 1] > 0.05) & (px.p[:, 0] < 0)
    k = np.hypot(((px.uv[:, 1] / 0.022) % 1 - 0.5) * 0.022, v) - 0.0028
    px.lay(px.on(k) * f, "#1C120B", 0.8, lift=-0.001)


def paint_pouch(px, c, o=None, A=None, wide=0.06, tall=0.07, **_):
    x, u, y = local(px.p, o, A).T
    P.leather(px, c, "#9A6234", 0.55, 0.00018, 0.55, 0.14)
    x = x * (1 + 0.9 * (u + tall))
    d1, d2 = rect(x, u + tall, wide, tall, 0.014), rect(x, u + tall * 1.28, wide * 0.84, tall * 0.70, 0.014)
    outer = y + 3.6 * x * x > 0.045
    d = np.where(outer, d2, d1)
    out = px.n @ np.asarray(A)[2] > 0.3
    px.groove(np.where(out, d + 0.0075, 1), 0.0018, 0.0006, 0.35).stitches(np.where(out, d + 0.0055, 1), x + u, 0.0065, color="#F0D6A6")
    r = np.hypot(np.abs(x) - np.where(outer, wide * 0.84, wide) + 0.012, u + np.where(outer, tall * 0.58, 0) + 0.012) - 0.0042
    px.lay(px.on(r) * out, (0.72, 0.50, 0.24), 0.3, 0.95, 0.0010)
    px.lay(smoothstep(0.55, 0.15, px.ao) * 0.6, "#2A170B")


def paint_tools(px, c, mid=(0, 0), **o):
    p = px.p
    right = p[:, 0] > 0
    y = p[:, 1] - np.where(right, mid[0], mid[1])
    px.base("#C9CDD2", 0.3, 0.9)
    up = p[:, 2] > 0.922
    px.lay((right & (y < -0.026)) * up * 1.0, "#D7262B", 0.35, 0.0).lay((right & (y >= -0.026) & (y < 0.006)) * up * 1.0, "#F4C21F", 0.35, 0.0).lay((right & (y >= 0.006)) * 1.0, "#1F6FD0", 0.4, 0.0)
    px.lay((~right & (y < 0.018)) * 1.0, "#F2D24A", 0.6, 0.0)
    m = ~right & (y < 0.018)
    px.lay(px.on(np.abs((p[:, 2] / 0.010) % 1 - 0.5) * 0.010 - 0.0006) * m, "#2A2A2A", 0.6)
    px.lay((~right & (y >= 0.018)) * 1.0, "#2F9E53", 0.35, 0.0)


def paint_hammer(px, c, o=None, u=None, **_):
    s = (px.p - np.asarray(o)) @ np.asarray(u)
    px.base((0.42, 0.44, 0.47), 0.34, 0.95)
    grip = s < 0.021
    px.lay(grip * 1.0, "#D8A25C", 0.55, 0.0)
    px.lay((s < -0.095) * 1.0, "#20252A", 0.75, 0.0)
    px.lay(px.on(np.abs(s + 0.090) - 0.006) , ORANGE, 0.5, 0.0)
    px.groove(np.where(s < -0.105, ((s / 0.012) % 1 - 0.5) * 0.012, 1), 0.0025, 0.0008, 0.4)
    px.edges("#E8ECF0", 0.4)


def paint_tape(px, c, o=None, A=None, **_):
    x, u, y = local(px.p, o, A).T
    px.base("#F7C61C", 0.42)
    px.lay(px.on(-rect(x, u, 0.0300, 0.0300, 0.019)) , "#23272C", 0.6)
    px.lay(px.on(np.hypot(x, u) - 0.019) * (np.abs(y) > 0.014), "#23272C", 0.45)
    px.lay(px.on(np.maximum(P.strokes(x, u, [[(-0.010, -0.006), (0.0, 0.009), (0.010, -0.006), (-0.010, -0.006)]], 0.0016, False), 0)) * (np.abs(y) > 0.014), "#F7C61C", 0.4)
    px.edges("#FFE9A0", 0.3)


def paint_hat(px, c, **_):
    q = into_hat(px.p)
    x, y, z = q.T
    m = px.n @ _T.T
    outside = (m * q / np.linalg.norm(q, axis=1)[:, None]).sum(1) > -0.02
    px.base(ORANGE, 0.30).vary(0.03, 12)
    px.lay((~outside) * 1.0, "#2A2E33", 0.7)
    a = np.arctan2(x, y)
    band = np.abs(z - 0.022 - 0.022 * np.cos(a) * (np.cos(a) > 0)) - 0.0085                         # elastic that holds the lamp
    b = px.on(band) * outside * (z > 0.004)
    px.lay(b, "#23282E", 0.8, lift=0.0010)
    px.lay(px.on(np.abs(band + 0.0085) - 0.0016) * outside * (z > 0.004), LIME, 0.7)
    # Lettering behind and marks on the sides, all our own.
    r = np.hypot(x, y)
    s = np.arctan2(x, -y) * 0.128

    label = rect(s, z - 0.0530, 0.046, 0.0165, 0.004)
    px.lay(px.on(label) * outside * (y < 0), "#F5F5F0", 0.5, lift=0.0003)
    px.lay(px.on(np.minimum(P.text(s, z - 0.0590, "LOAD", 0.0125, 0.0105, 0.42, 0.22), P.text(s, z - 0.0445, "BEARING", 0.0105, 0.0088, 0.42, 0.22))) * outside * (y < 0), "#1D2126", 0.6)
    side = np.where(x > 0, y, -y) - 0.004
    tri = P.strokes(side, z - 0.056, [[(-0.019, -0.012), (0.0, 0.017), (0.019, -0.012), (-0.019, -0.012)], [(-0.0095, 0.0025), (0.0, -0.012), (0.0095, 0.0025), (-0.0095, 0.0025)]], 0.0018, False)
    px.lay(px.on(rect(side, z - 0.0575, 0.027, 0.023, 0.006)) * outside * (np.abs(x) > 0.05), "#22364E", 0.45, lift=0.0003)
    px.lay(px.on(tri) * outside * (np.abs(x) > 0.05), LIME, 0.5)
    n = noise(px.p, 90, 4, 0.65, 9)                                                                    # scratches from work
    px.lay(smoothstep(0.66, 0.74, n) * outside * 0.35, "#FFC9A0", 0.6)
    px.edges("#FFB27A", 0.5, 0.0008)



def paint_lamp(px, c, **_):
    q = into_hat(px.p)
    a = np.radians(24)
    f, u = V(0, np.cos(a), np.sin(a)), V(0, -np.sin(a), np.cos(a))
    s = q - V(0, 0.1395, 0.045)
    r, v, w = np.hypot(s[:, 0], s @ u), s @ u, s @ f
    px.base("#1C2025", 0.5)
    px.lay(px.on(np.maximum(r - 0.0150, 0.014 - w)), "#FFF7DC", 0.08)
    px.lay(px.on(np.maximum(np.abs(r - 0.0095) - 0.0010, 0.014 - w)) * 0.5, "#B9C4C9", 0.1).lay(px.on(np.maximum(r - 0.0040, 0.014 - w)), "#FFFFFF", 0.05)
    px.lay(px.on(np.maximum(np.abs(np.abs(s[:, 0]) - 0.0255) - 0.0018, np.abs(v) - 0.012)), LIME, 0.5)
    px.edges("#7C858E", 0.5)


def paint_pencil(px, c, o=None, u=None, **_):
    s = (px.p - np.asarray(o)) @ np.asarray(u)
    px.base("#F2B01E", 0.4).lay((s < -0.0425) * 1.0, "#E8CFA2", 0.8).lay((s < -0.0505) * 1.0, "#2A2A2C", 0.5).lay((s > 0.0855) * 1.0, "#D9605A", 0.8)


def paint_braids(px, c, color=BLACK, light="#5A463A", **o):
    """Plaited strands: a herringbone along the tube, with a few coloured beads near the ends."""
    u, v = px.uv.T
    w = np.abs(((u / 0.0235 + 0.5) % 1) - 0.5) * 0.0235
    k = ((v - w * 1.1) / 0.0105) % 1
    s = np.sin(np.pi * k)
    fine = noise(np.stack([u * 900, v * 120 - w * 300, u * 0], 1), 1.0, 2, 0.6, 3)
    a, b = lin(color), lin(light)
    px.base("#000000", 0.50)
    px.col = (a + (b - a) * np.clip(s ** 2 * 0.85 + (fine - fine.mean()) * 1.2, 0, 1)[:, None]).astype(np.float32)
    px.h += 0.0010 * s
    px.tint(smoothstep(0.22, 0.0, k) + smoothstep(0.86, 1.0, k), 0.35)
    px.cavity = 1.2


def paint_grip(px, c, **o):
    """Knitted gloves with a rubber palm."""
    P.cloth(px, c, "#8B959D", 0.88, "knit", 0.0022, 0.00020, 0.10, 0.05, 0.03)
    j = c.j
    along, across = unit(j["middle1_r"] - j["hand_r"]), unit(j["index1_r"] - j["pinky1_r"])
    n = np.cross(along, across)
    if n @ (j["thumb2_r"] - j["middle1_r"]) < 0:                                              # the thumb is on the side of the palm
        n = -n
    t = c.arm(px.q)
    k = smoothstep(-0.05, 0.12, px.n @ n) * smoothstep(2.12, 2.22, t)
    tips = smoothstep(0.022, 0.014, np.min([np.linalg.norm(px.q - j[f"{f}_end_r"], axis=1) for f in ("index", "middle", "ring", "pinky", "thumb")], 0))
    m = np.maximum(k, tips)
    r = noise(px.p, 240, 2, 0.6, 4)
    px.lay(m, "#23282D", 0.62, lift=0.0006)
    px.h += 0.0005 * m * (r - r.mean())
    px.lay(px.on(np.abs(t - 1.965) * 0.23 - 0.004), LIME, 0.8)
    P.ribs(px, smoothstep(2.02, 1.98, t), px.uv[:, 0], 0.0045)
