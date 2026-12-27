"""On Rounds, Bouvé College of Health Sciences: teal scrubs over a white base layer, scrub cap with a bow, coral stethoscope, and a coral
first-aid pack with a twin-bell alarm clock on it that says seven, because the clinical starts at seven."""
import numpy as np

from kit import paint as P
from kit import wear as W
from kit.geo import catmull, smoothstep, tube
from kit.native import noise
from kit.paint import lin
from kit.sdf import V, billow, box, charts, cone, ell, folded, push, smax, smin, solid, tidy
from skins.cos import brick, glide, hang, heart, hit, labelled, lathe, local, motifs, near, outside, pin, rect, recut, ribbon, rim, scatter, seat, shave, shell_of, skirt, stubby, unit, worn

TEAL, DEEP, PANTS, WHITE, CORAL, RED, INK, STEEL = "#17B3A6", "#0D857C", "#149488", "#F4F7F7", "#FF7A68", "#E2503F", "#12363F", (0.62, 0.64, 0.66)
TONE, BLACK, HAIR = "#B97F56", "#1A1614", "#5A483C"
NECK = dict(rx=0.084, ry=0.079, y0=-0.004, base=1.508, slope=0.30, flare=0.5)
VEE, HEM = 1.412, 0.900                                                                  # lowest point of the neckline; lower edge of the top
HANG = ((0.900, 0.226, 0.176, -0.152), (1.00, 0.217, 0.181, -0.147), (1.12, 0.209, 0.186, -0.141), (1.22, 0.211, 0.190, -0.139), (1.32, 0.217, 0.188, -0.143))
PACK, BIG = (0.134, 0.165, 0.060), 1.11                                                   # half sizes of the pack, and its scale
border = lambda y: np.interp(y, [-0.075, -0.030, 0.020, 0.064, 0.155], [1.708, 1.722, 1.760, 1.774, 1.809])      # lower edge of the cap


def build(H):
    from kit import ops
    from kit.human import one
    from kit.part import Part
    j = H.j
    parts = [recut(H.head(2350, scalp=0.12, density=2.0, tone=TONE, brows="#17110E", brow=1.55, chest=0.02, hair=BLACK, hairline=0.050, stubble=0.22, stubble_tone="#1A1310"), H),
             H.eyes(iris=lin("#643C1C")), H.lashes(0.0030), H.teeth(), H.hand(620, tone=TONE, wrist=1.9), stubby(H, 0.0030, 430, BLACK, HAIR)]
    parts[0].paint = "face"                                                                   # the skin of the kit and on it a short beard; the fade below the cap is painted, too

    # ---- scrub cap: close at the brow, full behind, gathered where the ties meet
    def cap(p):
        q = folded(p)
        k = q[:, 2] - border(q[:, 1])
        full = smoothstep(0.03, -0.06, q[:, 1])
        t = 0.0068 + 0.0018 * smoothstep(0.0330, 0.0315, k) + (0.011 + 0.007 * full) * smoothstep(0.024, 0.080, k)
        return smax(H.dist(q, 10) - t, -k, 0.003)
    knot = hit(cap, V(0, -0.30, 1.726), V(0, 1, 0)) + V(0, -0.004, 0)
    g = solid(cap, (-0.13, -0.13, 1.69), (0.13, 0.20, 1.93), 0.0031, 2)
    r = g.v - knot
    far, a = np.linalg.norm(r, axis=1), np.arctan2(r[:, 0], r[:, 2])
    k = smoothstep(0.030, 0.050, g.v[:, 2] - border(g.v[:, 1]))
    h = billow(np.stack([np.cos(a) * 5.5, np.sin(a) * 5.5, far * 7], 1), 4) * 0.0062 * np.exp(-far / 0.10) + billow(g.v * [15, 11, 13], 9) * 0.0036
    push(g, h * k).smooth(1, 0.5)
    g = g.take(H.dist(folded(g.centers()), 2) > 0.0012)
    low = ops.decimate(g, 780)
    n = low.normals()[np.where(low.f < 0, low.f[:, [2]], low.f)].mean(1)
    tidy(low, np.where(n[:, 2] > 0.6, 2, np.where(n[:, 1] < -0.1, 0, np.where(n[:, 0] > 0, 1, 3))), 0.05)
    parts.append(Part("cap", W.rigid(low, "head"), g, paint="cap", density=1.25, front=0.008, back=0.010, spots=scatter(g, 96, 3), knot=knot.tolist()))
    # Bow and ends. The ends hang on the joints of the ears, which are moved to the knot: so they flutter.
    gs = [tube([knot + V(x, -0.004, 0) for x in (-0.0125, -0.008, 0, 0.008, 0.0125)], [0.0060, 0.0092, 0.0102, 0.0092, 0.0060], 6, up=(0, 0, 1))]
    way = [(0.007, -0.009, 0.001), (0.026, -0.018, 0.009), (0.050, -0.020, 0.011), (0.064, -0.011, 0.009), (0.050, -0.002, 0.006), (0.026, -0.001, 0.003), (0.007, -0.004, -0.001)]
    out = [(0, -1, 0.1), (0, -1, 0.1), (0.3, -1, 0.1), (1, 0, 0), (0.3, 1, 0), (0, 1, 0), (0, 1, 0)]
    loop = ribbon(catmull(knot + np.array(way), 10), catmull(np.array(out, float), 10), 0.021, 0.0016)
    gs += [loop, loop.mirrored()]
    parts.append(Part("bow", W.rigid(labelled(gs), "head"), None, paint="tie", density=0.9))
    for s, name in ((1, "ear_r"), (-1, "ear_l")):
        way = [(0.004, -0.007, -0.004), (0.014, -0.014, -0.040), (0.026, -0.017, -0.085), (0.034 - 0.006 * (s > 0), -0.013, -0.128 - 0.014 * (s > 0))]
        p = catmull(knot + np.array(way) * [s, 1, 1], 8)
        g = ribbon(p, np.array([(s * 0.15 * np.sin(x), -1, 0.1) for x in np.linspace(0, 5, 8)]), np.linspace(0.016, 0.023, 8), 0.0015)
        parts.append(Part("end_" + name[-1], W.rigid(g, name), None, paint="tie", density=0.9))
    turn = np.diag([1.0, -1.0, -1.0])                                                         # what hangs is a thing that stands on its head
    ears = {k: (np.array([s * 0.004, knot[2] - 0.004, -(knot[1] - 0.007)]), turn) for k, s in (("r", 1), ("l", -1))}

    # ---- white base layer: sleeves and what the neckline leaves open
    vee = lambda q: np.maximum((q[:, 0] - 0.006 - (q[:, 2] - VEE) * 0.56) * 0.87, 0.03 - q[:, 1])
    keep = lambda q: np.maximum(q[:, 0] - 0.262, np.minimum(0.017 - np.minimum(W.neck_ring(q, **NECK), vee(q)), 1.572 - q[:, 2]))      # not up to the chin
    base, _ = W.top(H, "base", 0.007, None, hem=0.90, arm=1.93, r=(0.062, 0.057, 0.043), neck=dict(rx=0.071, ry=0.067, y0=-0.004, base=1.520, slope=0.30, flare=0.6), hole=keep, folds=(0.003, 0.0060), rings=15, tris=1100, paint="base", cuff=0.034, collar=0.017)
    parts.append(base)

    # ---- scrub top
    slit = lambda q: np.where((q[:, 2] < 0.975) & (q[:, 0] > 0.15), np.abs(q[:, 1] - 0.012) - (0.975 - q[:, 2]) * 0.16, 1.0)
    top, so = W.top(H, "scrub", 0.016, None, hem=HEM, arm=0.60, r=(0.078, 0.079, 0.062), neck=NECK, hole=lambda q: np.minimum(vee(q), slit(q)), folds=(0.0070, 0.010), tris=2500, paint="scrub", front=0.016,
                    shape=lambda q, d: smin(d, np.maximum(hang(q, HANG, ((6, 0.008, 0.4, 3), (3, 0.005, 1.0, -4))), q[:, 2] - 1.33), 0.05))
    skirt(top.low, H, split=0.10)
    parts.append(top)
    on = worn(so, top)
    top.opts["rim"] = rim(top.high, lambda v: (v[:, 2] > 1.38) & (np.abs(v[:, 0]) < 0.14))[::3].round(4).tolist()
    pocket = lambda p: np.maximum(rect(np.abs(p[:, 0]) - 0.116, p[:, 2] - 1.002, 0.061, 0.066, 0.012), -p[:, 1])
    parts.append(outside(W.plate(on, pocket, (-0.21, 0.02, 0.92), (0.21, 0.24, 1.09), name="pockets", tris=420, paint="pocket", H=H, fold=False, height=0.0066), on))
    skirt(parts[-1].low, H, split=0.10)

    # ---- joggers, socks, clogs
    pants = W.trousers(H, ease=0.014, thigh=0.101, knee=0.084, hem=0.056, floor=0.158, top=1.10, tris=1500, folds=1.0, stack=1.5, paint="pants")
    parts.append(pants)
    leg = shell_of(pants)
    for g in (pants.low, pants.high):                                                         # below the top they lie deeper, or the hip comes through it in a sprint
        g.v = g.v - g.normals() * (0.020 * smoothstep(HEM + 0.012, HEM + 0.060, g.v[:, 2]))[:, None]
        k = smoothstep(1.035, 1.085, g.v[:, 2])                                                # their upper edge opens towards the top like a lining: in the air one looks below its hem
        for _ in range(3):
            g.v = g.v + (unit(g.v * [1, 1, 0] - [0, -0.01, 0]) * np.clip(-on(g.v) - 0.009, -0.02, 0.08)[:, None]) * k[:, None]
    k = smoothstep(1.030, 1.070, pants.low.v[:, 2])[:, None]
    near_top = np.array([np.argmin(((top.low.v - v) ** 2).sum(1)) for v in pants.low.v])
    pants.low.at["W"] = pants.low.at["W"] * (1 - k) + top.low.at["W"][near_top] * k
    parts.append(W.plate(leg, lambda p: cargo(p, H), (-0.27, -0.11, 0.62), (0.27, 0.11, 0.84), name="cargo", tris=240, paint="cargo", H=H, fold=False, height=0.0070, joint=None))
    fo = j["foot_r"]
    g = W.shell(lambda q: H.dist(q, 6) - 0.0046, fo + V(-0.09, -0.10, -0.06), fo + V(0.09, 0.12, 0.09), 0.0034, (lambda q: q[:, 2] - 0.072, lambda q: 0.186 - q[:, 2]), 1, fold=False)
    low = ops.decimate(g, 130)
    tidy(low, (low.centers()[:, 1] > fo[1]).astype(int), 0.05)
    parts.append(Part("socks", H.weigh(low, 6, 1), g, paint="socks", density=0.8, mirror=True))
    parts.append(W.shoes(H, "clog", tris=600, thick=0.027, wall=0.012, lip=0.0050, wide=0.010, high=0.004, paint="clogs", upper="#F3F6F5", sole="#DDE4E3", material="leather", rough=0.34))

    # ---- pack on the back
    A = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
    o = V(0, hit(on, V(0, -0.5, 1.335), V(0, 1, 0))[1] + 0.004, 1.322)
    wx, wu, wy = PACK

    def pack(p):
        x, u, y = local(p, o, A).T / BIG
        a, w = np.abs(x), wx - 0.012 * smoothstep(-0.05, 0.17, u)
        q = lambda c, h, r: box(np.stack([a, u, y], 1), c, h, r)
        d = box(np.stack([x * wx / w, u, y], 1), (0, 0, wy), (wx, wu, wy), 0.034)
        d = smin(d, q((0, -0.080, 0.122), (0.103, 0.066, 0.029), 0.018), 0.006)
        d = smin(d, q((0.139, -0.092, 0.058), (0.027, 0.056, 0.037), 0.017), 0.008)
        r = rect(x, u, w, wu, 0.040)
        d = np.minimum(d, np.hypot(r + 0.0080, y - 0.1115) - 0.0036)                             # piping along the front edge
        d = smax(d, -(np.hypot(np.maximum(np.abs(y - 0.072) - 0.002, 0), r) - 0.0022), 0.002)      # the zip
        return (d - 0.0028 * smoothstep(0.004, 0.001, np.abs(a - 0.078) - 0.0125) * (y > 0.02) * (u > -0.02)) * BIG
    g = solid(pack, o + V(-0.21, -0.20, -0.21), o + V(0.21, 0.02, 0.21), 0.0038, 1)
    f = billow(np.stack([g.v[:, 0] * 14, g.v[:, 1] * 12, g.v[:, 2] * 17], 1), 5)
    push(g, f * 0.0035).smooth(1, 0.5)
    low = ops.decimate(g, 1000)
    charts(low, 6, frame=A, least=0.02)
    on_pack = dict(o=o.tolist(), A=A.tolist())
    parts.append(Part("pack", W.rigid(low, "chest"), g, paint="pack", density=1.0, front=0.010, back=0.012, **on_pack))
    # Handle on top.
    t = np.linspace(0, np.pi, 9)
    way = np.stack([np.cos(t) * 0.030, np.full(9, o[1] - 0.030), o[2] + wu * BIG - 0.004 + np.sin(t) ** 0.7 * 0.026], 1)
    parts.append(Part("handle", W.rigid(ribbon(way, np.stack([np.cos(t), 0 * t, np.sin(t) + 0.05], 1), 0.020, 0.0045), "chest"), None, paint="strap", density=0.8, drop=2))

    # ---- alarm clock: seven sharp
    oc = o + (A[1] * 0.104 + A[2] * 0.1200) * BIG

    def clock(p):
        x, u, y = local(p, oc, A).T / BIG
        a, r = np.abs(x), np.hypot(x, u)
        d = smax(r - 0.0600, np.abs(y - 0.012) - 0.019, 0.0055)
        d = smax(d, -np.maximum(r - 0.0510, 0.0265 - y), 0.0015)
        s, m = np.stack([a, u, y], 1), unit((0.56, 0.83, 0.0)).astype(np.float32)
        b = m * 0.0665 + V(0, 0, 0.012)
        d = np.minimum(d, smax(ell(s, b, (0.0265, 0.0265, 0.0265)), -(s - b) @ m, 0.002))
        d = np.minimum(d, cone(s, m * 0.056 + V(0, 0, 0.012), b + m * 0.0290, 0.0036, 0.0040))
        d = np.minimum(d, np.minimum(cone(s, V(0, 0.055, 0.012), V(0, 0.088, 0.012), 0.0032), box(s, (0, 0.090, 0.012), (0.0105, 0.0046, 0.0055), 0.002)))
        return np.minimum(d, cone(s, V(0.034, -0.046, 0.012), V(0.046, -0.066, 0.012), 0.0060, 0.0042)) * BIG
    g = solid(clock, oc + V(-0.10, -0.05, -0.09), oc + V(0.10, 0.017, 0.117), 0.0025, 1)
    low = ops.decimate(g, 620)
    charts(low, 6, frame=A, least=0.015)
    parts.append(Part("clock", W.rigid(low, "chest"), g, group="hard", paint="clock", density=1.35, front=0.004, back=0.006, o=oc.tolist(), A=A.tolist()))

    # ---- bottle and shears in the side pockets
    p = o + (A[0] * 0.143 - A[1] * 0.13 + A[2] * 0.058) * BIG
    g = lathe(p, (0, 0, 1), [(0.0, 0.029), (0.158, 0.029), (0.161, 0.0255), (0.168, 0.0255), (0.170, 0.0300), (0.204, 0.0280), (0.209, 0.0225)], 12, up=(0, -1, 0), end=True)
    parts.append(Part("bottle", W.rigid(g, "chest"), None, group="hard", paint="bottle", density=0.9, z=float(p[2]), at=p.tolist()))
    gs = []
    for x, u, tilt, r in ((-0.016, 0.004, 0.35, 0.0150), (0.014, -0.004, -0.35, 0.0185)):
        c, t = o - A[0] * (0.143 * BIG - x) + A[1] * (u + 0.004) + A[2] * 0.058 * BIG, np.linspace(0, 2 * np.pi, 11, endpoint=False)
        ax = unit(V(np.sin(tilt), 0, np.cos(tilt)))
        gs.append(tube(c + np.outer(np.cos(t) * r * 1.35, ax) + np.outer(np.sin(t) * r, np.cross(V(0, 1, 0), ax)), 0.0042, 5, up=(0, 1, 0), closed=True))
        gs.append(tube([c - ax * r * 1.3, c - ax * (r * 1.3 + 0.022), V(0, 0, -0.050) + o + (A[2] * 0.058 - A[0] * 0.143) * BIG], [0.0046, 0.0050, 0.0050], 5, up=(0, 1, 0)))
    parts.append(Part("shears", W.rigid(labelled(gs), "chest"), None, group="hard", paint="plain", color="#F6C945", rough=0.35, density=0.8, drop=2))

    # ---- shoulder straps, with badge and watch
    way = [(0.076, o[1], 1.470), (0.094, -0.085, 1.555), (0.108, -0.010, 1.575), (0.120, 0.070, 1.530), (0.138, 0.135, 1.430), (0.158, 0.145, 1.330), (0.190, 0.090, 1.250), (0.205, 0.000, 1.212), (0.165, -0.100, 1.195), (0.112, o[1], 1.185)]
    gs, first = [], {}
    for s in (1, -1):
        p, n = glide(on, np.array(way) * [s, 1, 1], 22, 0.0048, 0.020)
        g = ribbon(p, n, 0.046 - 0.020 * smoothstep(11, 15, np.arange(22)), 0.0080, under=False)
        H.weigh(g, 14, 2)
        k = (smoothstep(-0.02, -0.09, g.v[:, 1]))[:, None]
        g.at["W"] = g.at["W"] * (1 - k) + one("chest", len(g.v)) * k
        gs.append(g)
        first[s] = (p, n)
    parts.append(Part("straps", labelled(gs), None, paint="strap", density=1.0))
    p, n = (a[9] for a in first[-1])                                                          # badge on its reel, on the left strap
    f = unit(np.cross(V(0, 0, 1), n))
    B = np.stack([f, np.cross(n, f), n])
    c = p + n * 0.0065
    gs = [W.disc(c, n, 0.0135, 0.0042, 10), brick(c - B[1] * 0.024 + n * 0.0035, (0.0040, 0.0125, 0.0010), B), brick(c - B[1] * 0.071 + n * 0.0040, (0.0275, 0.0385, 0.0011), B)]
    parts.append(Part("badge", pin(labelled(gs), H, c), None, group="hard", paint="badge", density=1.9, drop=1, o=(c - B[1] * 0.071).tolist(), A=B.tolist()))
    p, n = (a[9] for a in first[1])                                                           # fob watch, upside down for whoever wears it
    f = unit(np.cross(V(0, 0, 1), n))
    B = np.stack([f, np.cross(n, f), n])
    c = p + n * 0.0055 - B[1] * 0.030
    gs = [brick(c + B[1] * 0.026, (0.0085, 0.0145, 0.0022), B), lathe(c, n, [(0, 0.0155), (0.0050, 0.0160), (0.0068, 0.0140), (0.0066, 0.0125)], 12, up=B[1], end=True)]
    parts.append(Part("watch", pin(labelled(gs), H, c), None, group="hard", paint="watch", density=1.7, drop=1, o=c.tolist(), A=B.tolist()))

    # ---- stethoscope round the neck
    hold = lambda p: smoothstep(1.520, 1.548, p[:, 2] + 0.25 * p[:, 1])
    both = lambda p: on(p) * (1 - hold(p)) + (H.dist(folded(p), 8) - 0.005) * hold(p)
    way = [(0.062, 0.19, 1.302), (0.066, 0.185, 1.36), (0.074, 0.155, 1.44), (0.086, 0.10, 1.505), (0.090, 0.040, 1.548), (0.080, -0.020, 1.574), (0.052, -0.068, 1.582), (0, -0.086, 1.580)]
    way = way + [(-x, y, z) for x, y, z in way[-2:0:-1]] + [(-0.066, 0.185, 1.385)]
    p, n = glide(both, way, 38, 0.0074, 0.016)
    hose = tube(p, 0.0067, 6, up=(0, 0, 1.0))
    e, t, m = p[-1], unit(p[-1] - p[-3]), n[-1]
    side = unit(np.cross(m, t))
    gs = [brick(e + t * 0.006, (0.0085, 0.0105, 0.0070), np.stack([side, t, m]))]
    for s in (1, -1):
        way = [e + t * 0.010 + side * s * 0.005, e + t * 0.045 + side * s * 0.018, e + t * 0.085 + side * s * 0.026, e + t * 0.118 + side * s * 0.021, e + t * 0.134 + side * s * 0.009]
        q, w = glide(on, way, 8, 0.0062, 0.016, 3)
        gs.append(tube(q, 0.0036, 5, up=m))
        d = unit(q[-1] - q[-2])
        gs.append(tube([q[-1] - d * 0.004, q[-1] + d * 0.002, q[-1] + d * 0.009, q[-1] + d * 0.013], [0.0040, 0.0072, 0.0066, 0.0030], 6, up=m))
    parts.append(Part("hose", H.weigh(hose, 14, 1), None, group="hard", paint="hose", density=0.9))
    fork = Part("fork", H.weigh(labelled(gs), 14, 1), None, group="hard", paint="fork", density=0.9, drop=1, e=e.tolist(), t=t.tolist())
    parts.append(fork)
    q, B = seat(on, V(p[0][0] - 0.001, 0.4, p[0][2] - 0.026), V(0, -1, 0), fold=False, soft=0.018)
    bell = lathe(q + B[2] * 0.0010, B[2], [(0, 0.0215), (0.0030, 0.0240), (0.0075, 0.0240), (0.0090, 0.0215), (0.0095, 0.0125), (0.0160, 0.0115), (0.0175, 0.0095)], 14, up=B[1], end=True)
    stem = tube([p[0], q + B[2] * 0.0125 + B[1] * 0.012, q + B[2] * 0.0125], [0.0052, 0.0046, 0.0046], 6, up=B[2])
    parts.append(Part("bell", pin(labelled([bell, stem]), H, q), None, group="hard", paint="bell", density=1.1, drop=2, o=q.tolist(), A=B.tolist()))

    # ---- what a pocket needs: notebook and pens on the right, a roll of tape on the left
    gs = []
    q, B = seat(on, V(0.128, 0.4, 1.062), V(0, -1, 0), fold=False, soft=0.02)
    gs.append(brick(q + B[2] * 0.0035 + B[1] * 0.012, (0.026, 0.026, 0.0045), B))
    for x, r, up in ((-0.036, 0.0048, 0.040), (-0.047, 0.0042, 0.033)):
        b = q + B[0] * x + B[2] * 0.0040
        gs.append(tube([b - B[1] * 0.010, b + B[1] * (up - 0.016), b + B[1] * (up - 0.0155), b + B[1] * up], [r, r, r * 1.12, r * 0.75], 6, up=B[2]))
    kit = labelled(gs)
    kit.at["W"] = np.repeat(top.low.at["W"][[np.argmin(((top.low.v - q) ** 2).sum(1))]], len(kit.v), 0)      # moves with the cloth, not with the thigh below it
    parts.append(Part("kit", kit, None, group="hard", paint="kit", density=1.0, drop=1, o=q.tolist(), A=B.tolist()))
    return parts, {"bind": {"ears": ears}, "anim": {"ears": {"stiffness": 90, "damping": 7, "length": 0.13, "limit": 0.75, "gravity": 1}}}


def cargo(p, H):
    """Pockets on the outside of both thighs."""
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    return np.maximum(rect(y - 0.004, z - 0.730, 0.056, 0.074, 0.012), H.j["thigh_r"][0] + 0.02 - x)


# ---------------------------------------------------------------- painting

def fabric(px, c, color, **o):
    P.cloth(px, c, color, 0.84, "twill", 0.0021, 0.00016, 0.06, 0.04, 0.02)
    px.lay(np.clip(1 - px.ao, 0, 1) * 0.30, "#07585C")
    return px


def paint_face(px, c, **o):
    P.skin(px, c, **o)
    shave(px, c, BLACK, HAIR)


def paint_scrub(px, c, rim=(), **o):
    P.top(px, c, TEAL, 0.84, "twill", 0.0021, 0.00016, 0.06, 0.04, 0.02, **{**o, "stitch": "#8FE4DB", "seams": False})
    x, y, z = px.p.T
    arm = np.where(z > 1.375, px.q[:, 0] - 0.214 + 0.5 * np.maximum(z - 1.47, 0) ** 1.0 * 0.35, 1)               # armholes
    px.groove(arm, 0.0022, 0.0009, 0.38).stitches(arm + 0.0045, y + z, color="#4CC9BC")
    px.groove(np.where((px.n[:, 2] > 0.5) & (px.q[:, 0] < 0.212), y + 0.016, 1), 0.0022, 0.0007, 0.3)
    trunk = px.q[:, 0] < c.j["upperarm_r"][0] + 0.03
    side = np.where(trunk & (np.abs(px.n[:, 0]) > 0.35) & (z < 1.40), np.abs(y - 0.012) - 0.047, 1)
    px.lay(px.on(side), DEEP).groove(side, 0.0020, 0.0006, 0.3).stitches(side - 0.004, z, color="#8FE4DB")
    b = near(px.p, np.asarray(rim))
    px.lay(px.on(b - 0.024), DEEP, 0.84, lift=0.0007).stitches(b - 0.0215, x + z + y, color="#8FE4DB").lay(px.on(np.abs(b - 0.0265) - 0.0021), CORAL, 0.75, lift=0.0006)
    s = np.where(px.q[:, 0] > c.j["upperarm_r"][0] + 0.05, (0.60 - c.arm(px.q)) * np.linalg.norm(c.j["forearm_r"] - c.j["upperarm_r"]), 1)
    px.lay(px.on(s - 0.0050), CORAL, 0.75, lift=0.0006)
    px.lay(np.clip(1 - px.ao, 0, 1) * 0.30, "#07585C")
    # On the right sleeve a patch of our own: a heart with a beat.
    f = (px.p[:, 0] > 0) & (px.n[:, 0] > 0.2)
    a = c.j["upperarm_r"] * 0.60 + c.j["forearm_r"] * 0.40
    d = unit(c.j["forearm_r"] - c.j["upperarm_r"])
    v, u = -(px.p - a) @ d, -(px.p[:, 1] - a[1] - 0.010)
    r = np.where(f & (px.n @ np.cross([0, 1.0, 0], d) * np.sign(np.cross([0, 1.0, 0], d)[0]) > 0.35), np.hypot(u, v - 0.004) - 0.0230, 1)
    px.lay(px.on(r), WHITE, 0.7, lift=0.0008).stitches(r + 0.0022, np.arctan2(u, v) * 0.021, color=CORAL)
    px.lay(px.on(np.where(r < 0, heart(u, v - 0.004, 0.026), 1)), CORAL, 0.7)


def paint_pocket(px, c, **o):
    fabric(px, c, TEAL)
    x, z = px.q[:, 0] - 0.116, px.p[:, 2] - 1.002
    d = rect(x, z, 0.061, 0.066, 0.012)
    px.lay(px.on(0.066 - z - 0.0150), DEEP).stitches(0.066 - z - 0.0130, x, color="#8FE4DB").lay(px.on(np.abs(0.066 - z - 0.0170) - 0.0018), CORAL, 0.75, lift=0.0005)
    px.stitches(np.where(z < 0.045, d + 0.0045, 1), x + z, color="#8FE4DB").edges("#7FE0D6", 0.3)


def paint_base(px, c, **o):
    P.top(px, c, "#EEF3F4", 0.88, "knit", 0.0021, 0.00020, 0.05, 0.03, 0.02, **o)
    px.lay(np.clip(1 - px.ao, 0, 1) * 0.35, "#8FB2BC")


def paint_pants(px, c, **o):
    P.trousers(px, c, **{**o, "color": PANTS, "weave": "twill", "scale": 0.0021, "depth": 0.00018, "shade": 0.06, "stitch": "#7FD8CE", "pockets": False, "back_pockets": False})
    z = px.p[:, 2] - o["floor"]
    w = z - 0.042
    P.ribs(px, px.on(w), px.uv[:, 0], 0.0055)
    px.lay(px.on(w), DEEP).groove(w, 0.003, 0.0012, 0.4)
    px.lay(np.clip(1 - px.ao, 0, 1) * 0.30, "#06494E")


def paint_cargo(px, c, **o):
    fabric(px, c, PANTS)
    y, z = px.p[:, 1] - 0.004, px.p[:, 2] - 0.730
    d = rect(y, z, 0.056, 0.074, 0.012)
    flap = 0.074 - z - 0.034 - 0.10 * np.maximum(0.030 - np.abs(y), 0)
    px.lay(px.on(flap), DEEP, lift=0.0012).groove(flap, 0.0026, 0.0010, 0.4).stitches(flap + 0.004, y, color="#7FD8CE")
    px.stitches(d + 0.0045, y + z, color="#7FD8CE").groove(np.where(z < 0.03, np.abs(y) - 0.010, 1), 0.0022, 0.0006, 0.3)
    px.lay(px.on(np.maximum(np.abs(y - 0.045) - 0.0055, np.abs(z - 0.020) - 0.011)), CORAL, 0.7, lift=0.0008)


def paint_socks(px, c, **o):
    P.cloth(px, c, CORAL, 0.9, "knit", 0.0022, 0.00022, 0.08, 0.04, 0.02)
    P.ribs(px, smoothstep(0.145, 0.150, px.p[:, 2]), px.uv[:, 0], 0.0045)
    px.lay(px.on(np.abs(px.p[:, 2] - 0.139) - 0.0030), WHITE)


def paint_clogs(px, c, **o):
    P.shoe(px, c, **o)
    fo, A = c.foot_frame()
    a, f, u = ((px.p - fo) @ A.T).T
    k = o["form"]
    up = u > k["ledge"] + 0.0005
    side = np.abs(px.n @ A[0]) > 0.4
    px.lay(px.on(np.abs(u - k["ledge"] + 0.0062) - 0.0022) * ~up, CORAL, 0.5)
    band = np.abs(f - 0.006 - 0.35 * (u - k["ledge"])) - 0.0090                                      # strap from the instep round the heel
    px.lay(px.on(np.maximum(band, 0.004 - u + k["ledge"])) * up, CORAL, 0.45, lift=0.0014)
    px.groove(np.where(up & side, band - 0.0012, 1), 0.0016, 0.0005, 0.3)
    r = np.hypot(((f - 0.046) / 0.0125 + 0.5) % 1 - 0.5, (u - k["ledge"] - 0.021) / 0.0125) * 0.0125 - 0.0030      # holes for air
    px.lay(px.on(np.where((f > 0.040) & (f < 0.090), r, 1)) * up * side, "#5C6B6E", 0.8, lift=-0.0012)
    px.lay(np.clip(1 - px.ao, 0, 1) * 0.25, "#8FA9AE")


def paint_cap(px, c, spots=(), knot=(0, 0, 0), **o):
    P.cloth(px, c, "#12A093", 0.86, "plain", 0.0021, 0.00014, 0.05, 0.03, 0.02)
    i, u, v = motifs(px, spots)
    big = i % 5 != 0
    px.lay(px.on(np.where(big, heart(u, v, 0.0165), 1)), CORAL, 0.8)
    px.lay(px.on(np.where(big, np.hypot(np.abs(u) - 0.0115, v) - 0.0017, 1)), WHITE, 0.8)
    beat = P.strokes(u, v, [[(-0.013, 0), (-0.006, 0), (-0.003, 0.005), (0.001, -0.007), (0.004, 0.003), (0.006, 0), (0.013, 0)]], 0.0011, False)
    px.lay(px.on(np.where(big, 1, beat)), WHITE, 0.8)
    k = px.p[:, 2] - border(px.p[:, 1])
    px.lay(px.on(k - 0.0270), DEEP, 0.84, lift=0.0006).stitches(k - 0.0245, np.arctan2(px.p[:, 0], px.p[:, 1] - 0.03) * 0.09, color="#8FE4DB").groove(k - 0.0270, 0.0022, 0.0008, 0.35)
    px.lay(px.on(np.abs(k - 0.0305) - 0.0026), CORAL, 0.8, lift=0.0005)
    px.lay(np.clip(1 - px.ao, 0, 1) * 0.35, "#07585C")


def paint_tie(px, c, **o):
    P.cloth(px, c, CORAL, 0.84, "plain", 0.0021, 0.00014, 0.06, 0.05, 0.02)
    px.stitches(np.abs(px.uv[:, 0]) - 0.0072, px.uv[:, 1], color="#FFD0C6")


def paint_pack(px, c, o=None, A=None, **_):
    x, u, y = local(px.p, o, A).T / BIG
    a = np.abs(x)
    w = PACK[0] - 0.012 * smoothstep(-0.05, 0.17, u)
    r = rect(x, u, w, PACK[1], 0.040)
    P.cloth(px, c, CORAL, 0.62, "twill", 0.0030, 0.00022, 0.08, 0.05, 0.03)
    foot = u + 0.128
    px.lay(px.on(foot), RED, 0.7).groove(foot, 0.0024, 0.0008, 0.35)
    px.lay(smoothstep(0.020, 0.004, y) * 1.0, INK, 0.85)                                            # padding against the back
    zip_ = np.abs(y - 0.072) - 0.0036
    px.lay(px.on(np.where(r > -0.012, zip_, 1)), INK, 0.6)
    px.h += 0.0004 * px.on(zip_) * np.sign(np.sin((x + u) * 2 * np.pi / 0.0046)) * (r > -0.012)
    tube_ = np.hypot(r + 0.0080, y - 0.1115) - 0.0046
    px.lay(px.on(tube_) * (px.n @ np.asarray(A)[2] > -0.2) * (y > 0.106), WHITE, 0.45)
    band = np.where((u > -0.02) & (y > 0.02), np.abs(a - 0.078) - 0.0125, 1)                          # webbing
    px.lay(px.on(band), INK, 0.75).stitches(np.abs(band + 0.0030), u + y, color="#7FA9AE")
    out = px.n @ np.asarray(A)[2] > 0.45
    front = out & (y > 0.135)
    pk = np.where(y > 0.118, rect(x, u + 0.080, 0.103, 0.066, 0.018), 1)
    px.stitches(np.where(out, pk + 0.0095, 1), x + u, color="#FFD0C6")
    z2 = np.where(front, np.abs(u + 0.036) - 0.0030, 1)
    px.lay(px.on(np.maximum(z2, a - 0.090)), INK, 0.6)
    px.h += 0.0004 * px.on(np.maximum(z2, a - 0.090)) * np.sign(np.sin(x * 2 * np.pi / 0.0046))
    # Our own mark: a white heart with its beat, drawn in one line.
    m = u + 0.091
    beat = P.strokes(x, m, [[(-0.080, 0), (-0.024, 0), (-0.014, 0.011), (-0.001, -0.022), (0.011, 0.017), (0.018, 0), (0.080, 0)]], 0.0024, False)
    hrt = heart(x, m, 0.072)
    px.lay(px.on(np.where(front & (hrt > 0.004), beat, 1)), WHITE, 0.5, lift=0.0004)
    px.lay(px.on(np.where(front, hrt, 1)), WHITE, 0.5, lift=0.0006).lay(px.on(np.where(front & (hrt < 0), beat, 1)), RED, 0.5)
    px.edges("#FFC2B6", 0.3).lay(np.clip(1 - px.ao, 0, 1) * 0.35, "#8E2A2A")


def paint_strap(px, c, **o):
    P.cloth(px, c, INK, 0.80, "rib", 0.0032, 0.0004, 0.12, 0.04, 0.03)
    v = np.abs(px.uv[:, 0])
    px.lay(px.on(np.abs(v - 0.0150) - 0.0020), CORAL, 0.7).stitches(v - 0.0095, px.uv[:, 1], color="#7FA9AE")


def paint_clock(px, c, o=None, A=None, **_):
    x, u, y = local(px.p, o, A).T / BIG
    r, a = np.hypot(x, u), np.arctan2(x, u)
    px.base(TEAL, 0.28, 0.0)
    bell = (r > 0.0625) & (u > 0.02)
    px.lay(bell * 1.0, (0.80, 0.60, 0.30), 0.24, 0.95).lay((r > 0.0605) * (u < 0) * 1.0, (0.70, 0.72, 0.74), 0.3, 0.9)
    px.lay(px.on(np.abs(r - 0.0545) - 0.0036) * (y > 0.026), "#E9EEEE", 0.25, 0.7)
    dial = px.on(r - 0.0512) * (y > 0.020) * (y < 0.0290)
    px.lay(dial, "#FBFBF6", 0.4)
    k = (a / (np.pi / 6) + 0.5) % 1 - 0.5
    hour = np.maximum(np.abs(k * np.pi / 6 * r) - 0.0016, np.abs(r - 0.0435) - 0.0040)
    dot = np.maximum(np.abs(((a / (np.pi / 30) + 0.5) % 1 - 0.5) * np.pi / 30 * r) - 0.0006, np.abs(r - 0.0462) - 0.0014)
    px.lay(px.on(np.minimum(hour, dot)) * dial, "#1B2A30", 0.5)
    h7 = 7 * np.pi / 6
    hand = np.minimum(P.strokes(x, u, [[(-np.sin(h7) * 0.007, -np.cos(h7) * 0.007), (np.sin(h7) * 0.027, np.cos(h7) * 0.027)]], 0.0030, False), P.strokes(x, u, [[(0, -0.008), (0, 0.040)]], 0.0021, False))
    px.lay(px.on(np.minimum(hand, r - 0.0045)) * dial, "#1B2A30", 0.4).lay(px.on(P.strokes(x, u, [[(0.006, 0.0035), (-0.034, -0.020)]], 0.0007, False)) * dial, RED, 0.4)
    for s in (12, 3, 6, 9):
        b = s * np.pi / 6
        px.lay(px.on(P.text(x - np.sin(b) * 0.0315, u - np.cos(b) * 0.0315, str(s), 0.0120, 0.0062, 0.34, 0.24)) * dial * (hand > 0.002), "#1B2A30", 0.5)
    px.edges("#E8F6F4", 0.35)


def paint_bottle(px, c, z=0.0, at=(0, 0, 0), **_):
    s = px.p[:, 2] - z
    px.base(WHITE, 0.32)
    px.lay((s > 0.1595) * 1.0, STEEL, 0.25, 0.95).lay((s > 0.1692) * 1.0, INK, 0.45, 0.0)
    px.lay(px.on(np.abs(s - 0.134) - 0.0085), TEAL, 0.35)
    a = np.arctan2(px.p[:, 0] - at[0], -(px.p[:, 1] - at[1])) * 0.029
    px.lay(px.on(heart((a + 0.0225) % 0.045 - 0.0225, s - 0.134, 0.0110)), WHITE, 0.4)


def paint_badge(px, c, o=None, A=None, **_):
    x, u, y = local(px.p, o, A).T
    px.base(WHITE, 0.30)
    reel = u > 0.056
    px.lay(reel * 1.0, CORAL, 0.35).lay(px.on(np.abs(np.hypot(x, u - 0.071) - 0.0085) - 0.0012) * reel, WHITE, 0.35)
    px.lay((np.abs(x) < 0.0045) * (u > 0.036) * (u < 0.058) * 1.0, "#DCE6E8", 0.25)
    f = (px.n @ np.asarray(A)[2] > 0.5) & (u < 0.0386)
    px.lay(px.on(0.0215 - u) * f, CORAL, 0.35).lay(px.on(P.text(x, u - 0.0300, "ON CALL", 0.0085, 0.0054, 0.4, 0.24)) * f, WHITE, 0.35)
    ph = rect(x + 0.0115, u - 0.0035, 0.0115, 0.0140, 0.0015)
    px.lay(px.on(ph) * f, "#BFE9E4", 0.3)
    px.lay(px.on(np.maximum(np.minimum(np.hypot(x + 0.0115, u - 0.0055) - 0.0052, np.hypot((x + 0.0115) * 0.8, u + 0.0125) - 0.0085), ph)) * f, TONE, 0.4)
    px.lay(px.on(np.maximum(np.maximum(np.hypot(x + 0.0115, u - 0.0065) - 0.0060, 0.0080 - u), ph)) * f, TEAL, 0.4)
    px.lay(px.on(heart(x - 0.0135, u - 0.0090, 0.0125)) * f, CORAL, 0.35)
    for k, l in ((-0.0040, 0.0110), (-0.0090, 0.0085)):
        px.lay(px.on(np.maximum(np.abs(u - k) - 0.0012, np.abs(x - 0.0135) - l)) * f, "#7D9096", 0.4)
    for k, l in ((-0.0195, 0.0205), (-0.0245, 0.0205), (-0.0295, 0.0140)):
        px.lay(px.on(np.maximum(np.abs(u - k) - 0.0013, np.abs(x + 0.0205 - l) - l)) * f, "#7D9096", 0.4)


def paint_watch(px, c, o=None, A=None, **_):
    x, u, y = local(px.p, o, A).T
    r = np.hypot(x, u)
    px.base(CORAL, 0.35)
    d = px.on(r - 0.0118) * (y > 0.0055)
    px.lay(d, "#FFFFFF", 0.15)
    px.lay(px.on(np.minimum(P.strokes(x, u, [[(0, 0), (0.0040, 0.0060)]], 0.0010, False), P.strokes(x, u, [[(0, 0), (0, -0.0092)]], 0.0008, False))) * d, "#1B2A30", 0.4)
    px.lay(px.on(np.abs(((np.arctan2(x, u) / (np.pi / 6) + 0.5) % 1 - 0.5) * np.pi / 6 * r) - 0.0005) * px.on(np.abs(r - 0.0103) - 0.0010) * d, "#1B2A30", 0.4)


def paint_hose(px, c, **o):
    px.base(CORAL, 0.34).vary(0.03, 20)


def paint_fork(px, c, e=None, t=None, **_):
    s = (px.p - np.asarray(e)) @ np.asarray(t)
    px.base((0.72, 0.74, 0.76), 0.22, 0.95).lay((s < 0.0168) * 1.0, CORAL, 0.35, 0.0).lay((s > 0.127) * 1.0, "#22282B", 0.55, 0.0)


def paint_bell(px, c, o=None, A=None, **_):
    x, u, y = local(px.p, o, A).T
    r = np.hypot(x, u)
    px.base((0.74, 0.76, 0.78), 0.20, 0.95)
    px.lay(px.on(np.abs(y - 0.0055) - 0.0014) * (r > 0.022), CORAL, 0.4, 0.0)
    px.lay(px.on(np.abs(r - 0.0065) - 0.0010) * (y > 0.016), "#8A9094", 0.3)


def paint_kit(px, c, o=None, A=None, **_):
    x, u, y = local(px.p, o, A).T
    px.base("#F7D65A", 0.6)
    book = x > -0.030
    px.lay(px.on(np.abs(x + 0.020) - 0.0024) * book, INK, 0.6).lay(book * (np.abs(px.n @ np.asarray(A)[1]) > 0.7) * 1.0, "#F6F3E8", 0.8)
    px.lay((~book & (x > -0.0415)) * 1.0, "#E9EEF0", 0.35).lay((~book & (x <= -0.0415)) * 1.0, RED, 0.4).lay((~book & (u > 0.0195 + 0.007 * (x > -0.0415))) * 1.0, INK, 0.4)
