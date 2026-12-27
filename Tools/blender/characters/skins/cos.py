"""Peer Reviewed, College of Science: open lab coat over a yellow T-shirt, goggles in the hair, blue gloves, a bandolier of test tubes and a big flask on the back.
The helpers at the end (places on a surface, ribbons, rings, coats that hang) are also used by coe.py, bouve.py and mills.py."""
import numpy as np

from kit import hair as K
from kit import paint as P
from kit import wear as W
from kit.geo import Geo, catmull, grid, join, loft, smoothstep, tube
from kit.native import cells, noise
from kit.paint import lin
from kit.sdf import V, box, charts, cone, ell, folded, path, smax, smin, solid, tidy

WHITE, YELLOW, BLUE, PIPE, NAVY = "#F0F3F6", "#FFD23F", "#2F7FD1", "#6F90B0", "#1F2A44"
TONE, BLACK, CURL = "#7A4A30", "#1B1512", "#54443A"
LIQUIDS = ["#FF5A2E", "#FFC21F", "#3BD16A", "#2A9BFF", "#A748E8", "#FF5FA2"]
SLING, TUBES = (np.array([0, 0, 1.19]), np.array([0.826, 0, -0.563])), 0.0305          # plane of the strap; distance between the test tubes
BIG = 1.22                                                                              # size of the flask
RING = dict(rx=0.080, ry=0.076, y0=0.0, base=1.380, slope=0.30, flare=0.0)
gap = lambda z: np.interp(z, [0.50, 0.80, 1.02, 1.20, 1.34, 1.46], [0.135, 0.096, 0.074, 0.062, 0.057, 0.060])      # half the opening of the coat
COAT = dict(back=0.75, side=(-0.12, 0.02))                                             # how far the coat follows the legs, see skirt
HANG = ((0.54, 0.268, 0.196, -0.212), (0.75, 0.236, 0.210, -0.180), (0.92, 0.210, 0.217, -0.152), (1.04, 0.206, 0.220, -0.126), (1.16, 0.208, 0.202, -0.126), (1.26, 0.206, 0.176, -0.136))


def build(H):
    from kit import ops
    from kit.part import Part
    j = H.j
    nk, ear = j["neck"], H.marks["ear_r"]
    curls = lambda q: 0.007 + 0.021 * smoothstep(ear[2] + 0.030, ear[2] + 0.090, q[:, 2])
    parts = [recut(H.head(2300, scalp=0.2, density=2.0, tone=TONE, brows="#130D0A", brow=1.35, chest=0.03, hair=BLACK, hairline=0.050, stubble=0.55, stubble_tone="#1A120E"), H), H.eyes(iris=lin("#553016")), H.lashes(0.0030), H.teeth()]
    parts[0].paint = "face"
    parts += K.coils(H, curls, size=0.0085, depth=0.0042, tris=1050, color=BLACK, light="#54443A")
    parts.append(stubby(H, 0.0042, 300, BLACK, CURL, field=goatee, inset=0.0040))

    # ---- T-shirt: only what the coat leaves open
    side = lambda q: np.minimum(np.where(q[:, 2] > 1.12, 0.150, 0.172) - q[:, 0], q[:, 1] - 0.02)
    tee, _ = W.top(H, "tee", 0.007, hem=0.862, arm=None, hole=side, neck=dict(rx=0.071, ry=0.067, y0=0.0, base=1.385), tris=640, paint="tee", density=1.05, collar=0.017)
    parts.append(tee)

    # ---- coat
    def shape(q, d):
        d = smin(d, np.maximum(hang(q, HANG, ((6, 0.012, 0.5, 2), (4, 0.007, 1.3, -3))), q[:, 2] - 1.28), 0.04)
        d = smin(d, cone(q, nk + V(0, -0.016, -0.06), nk + V(0, 0.000, 0.05), 0.093, 0.082), 0.022)
        return smax(d, q[:, 2] + 0.30 * q[:, 1] - nk[2] - 0.004, 0.003)
    vent = lambda q: np.where((q[:, 1] < 0) & (q[:, 2] < 0.79), q[:, 0] - 0.003, 1.0)
    coat, co = W.top(H, "coat", 0.021, None, hem=0.545, arm=1.50, r=(0.067, 0.061, 0.049), neck=RING, opening=gap, hole=vent, shape=shape, folds=(0.0055, 0.010), tris=2700, paint="coat", front=0.016)
    skirt(coat.low, H, **COAT)
    parts.append(coat)
    on = worn(co, coat)                                                      # the coat with its folds: what lies on it follows them
    edge = rim(coat.high, lambda v: (v[:, 2] > 1.36) & (np.abs(v[:, 0]) < 0.10))
    a, b = j["forearm_r"], j["hand_r"]
    roll = [(1.36, 0.0535), (1.375, 0.0610), (1.43, 0.0625), (1.50, 0.0610), (1.525, 0.0570), (1.515, 0.0510)]
    cuff = lathe(a, b - a, [((t - 1) * np.linalg.norm(b - a), r) for t, r in roll], 14)
    parts.append(Part("rolls", H.weigh(cuff, 6, 0), None, mirror=True, paint="rolls", density=0.9))
    lap = [(0.070, 1.408), (0.0585, 1.32), (0.0635, 1.20), (0.071, 1.12), (0.080, 1.20), (0.094, 1.285), (0.123, 1.338), (0.094, 1.352)]
    col = [(0.070, 1.408), (0.093, 1.348), (0.114, 1.374), (0.107, 1.406), (0.100, 1.434), (0.070, 1.442)]

    def collar(p):
        x, y, z = folded(p).T
        return np.where(y > 0.035, np.minimum(W.poly(x, z, lap), W.poly(x, z, col)), np.where(z > 1.33, near(p, edge) - 0.041, 1.0))
    lay = dict(H=H, fold=False, height=0.0062)
    parts.append(W.plate(on, collar, (-0.15, -0.16, 1.10), (0.15, 0.24, 1.50), name="collar", tris=600, paint="collar", density=1.05, edge=0.004, **lay))
    parts[-1].opts["rim"] = edge[::2].round(4).tolist()
    # Pockets, belt at the back, buttons.
    pocket = W.plate(on, lambda p: np.maximum(rect(np.abs(p[:, 0]) - 0.158, p[:, 2] - 0.800, 0.070, 0.082, 0.014), -p[:, 1]), (-0.29, 0.02, 0.68), (0.29, 0.26, 0.91), name="pocket", tris=300, paint="pocket", top=0.882, **lay)
    parts.append(W.plate(on, lambda p: np.maximum(rect(p[:, 0] + 0.127, p[:, 2] - 1.226, 0.044, 0.052, 0.010), -p[:, 1]), (-0.20, 0.05, 1.15), (-0.06, 0.24, 1.30), name="breast", tris=120, paint="pocket", top=1.278, density=1.15, **lay))
    parts.append(W.plate(on, lambda p: np.maximum(rect(p[:, 0], p[:, 2] - 1.005, 0.118, 0.020, 0.006), p[:, 1]), (-0.16, -0.21, 0.96), (0.16, -0.04, 1.05), name="halfbelt", tris=130, paint="pocket", top=9.0, **lay))
    b1 = W.buttons(co, H, [(-(gap(z) + 0.017), z) for z in (1.085, 0.975, 0.865)], 0.0085, color="#B9C6D3", rough=0.35)
    b2 = [seat(on, V(s * 0.100, -0.4, 1.005), V(0, 1, 0), fold=False) for s in (1, -1)]
    b2 = Part("studs", H.weigh(labelled([W.disc(p + A[2] * 0.0055, A[2], 0.0085) for p, A in b2]), 10, 0), None, group="hard", drop=1, density=0.8, paint="plain", color="#B9C6D3", rough=0.35)
    skirt(b1.low, H, **COAT), skirt(pocket.low, H, **COAT)
    parts += [pocket, b1, b2]

    # ---- pens in the breast pocket
    gs = []
    for x, r, top, lean in ((-0.106, 0.0042, 0.060, 0.05), (-0.124, 0.0044, 0.052, -0.04), (-0.145, 0.0068, 0.048, 0.03)):
        p, A = seat(on, V(x, 0.4, 1.262), V(0, -1, 0), fold=False, soft=0.012)
        u = unit(A[1] + A[0] * lean)
        o = p + A[2] * (0.0040 + r)
        gs.append(tube([o - u * 0.02, o + u * (top - 0.024), o + u * (top - 0.0235), o + u * (top - 0.002), o + u * top], [r, r, r * 1.12, r * 1.12, r * 0.7], 6, up=A[2]))
        gs.append(brick(o + u * (top - 0.018) + A[2] * r * 1.35, (0.0014, 0.015, 0.0012), np.stack([A[0], u, A[2]])))
    parts.append(Part("pens", pin(labelled(gs), H, (-0.125, 0.12, 1.25)), None, group="hard", paint="pens", density=0.9, drop=1))

    # ---- bandolier with six test tubes
    a, n = SLING
    e = np.array([n[2], 0, -n[0]])                                          # down along the strap, seen from the front
    sling = W.strap(on, H, a, n, 0.038, height=0.0105, step=0.0034, tris=560, name="sling", paint="sling")
    skirt(sling.low, H, **COAT)
    parts.append(sling)
    gs, w = [], []
    for k in range(6):
        p, A = seat(co, a + e * (k - 2.5) * TUBES + V(0, 0.4, 0), V(0, -1, 0))
        u = unit(-n - A[2] * (-n @ A[2]))
        o = p + A[2] * 0.0165
        prof = [(-0.050, 0.0030), (-0.047, 0.0072), (-0.041, 0.0096), (0.030, 0.0096), (0.0305, 0.0112), (0.036, 0.0112), (0.0365, 0.0082), (0.050, 0.0092), (0.0505, 0.0060)]
        g = tube([o + u * s for s, _ in prof], [r for _, r in prof], 8, up=A[2])
        pin(g, H, p)
        gs.append(g)
    parts.append(Part("tubes", labelled(gs), None, group="hard", paint="tubes", density=1.25, drop=2, a=a.tolist(), along=e.tolist(), keep=0.7))

    # ---- flask on the back
    o, A = seat(co, V(0, -0.45, 1.185), V(0, 1, 0))
    o = o - A[1] * 0.105 * BIG + A[2] * 0.044 * BIG

    def flask(p):
        x, u, y = local(p, o, A).T / BIG
        r = np.interp(u, [-0.02, 0.0, 0.016, 0.132, 0.150, 0.190, 0.194, 0.206, 0.210, 0.24], [0.066, 0.076, 0.082, 0.0290, 0.0255, 0.0250, 0.0300, 0.0300, 0.0235, 0.0255])
        f = np.interp(u, [0, 0.03, 0.14], [0.50, 0.52, 1.0])
        d = (np.hypot(x / r, y / (r * f)) - 1) * r * f * 0.86
        d = smax(d, np.maximum(-u, u - 0.232), 0.010)
        band = np.maximum(np.maximum(np.abs(u - 0.036) - 0.013, 0), 0)
        return (d - 0.0035 * smoothstep(0.003, 0.0, band) - 0.004 * smoothstep(0.0035, 0.0, np.maximum(np.abs(u - 0.160) - 0.007, 0))) * BIG
    g = solid(flask, o - 0.32, o + 0.32, 0.0034, 1)
    low = ops.decimate(g, 520)
    charts(low, 4, frame=A[[0, 2, 1]], least=0.05)
    parts.append(Part("flask", pin(low, H, (0, -0.12, 1.24)), g, group="hard", paint="flask", density=1.05, front=0.006, o=o.tolist(), A=A.tolist()))

    # ---- goggles pushed up into the hair, with their strap
    c, f, u = goggle_frame(H)

    def body(p):
        q = folded(p)
        s, v = arc(q, c, f, u)
        k = H.dist(q, 40)
        o_ = outline(s, v)
        d = smax(o_, np.abs(k - 0.028) - 0.018 + 0.004 * smoothstep(0.03, 0.09, s), 0.008)
        d = smax(d, -np.maximum(o_ + 0.0095, 0.0415 - k), 0.0015)
        for x in (0.026, 0.056):                                                                       # vents along the upper edge
            w = c + (f * np.cos(x / 0.118) + V(1, 0, 0) * np.sin(x / 0.118)) * 0.155 + u * 0.037
            d = np.minimum(d, ell(q, w - (f * np.cos(x / 0.118) + V(1, 0, 0) * np.sin(x / 0.118)) * 0.012, (0.0085, 0.0085, 0.0065), np.stack([V(1, 0, 0), f, u])))
        return d
    g = solid(body, c + V(-0.13, 0.0, -0.02), c + V(0.13, 0.19, 0.19), 0.0026, 1)
    low = ops.decimate(g, 720)
    charts(low, 6, frame=np.stack([V(1, 0, 0), f, u]), least=0.03)
    parts.append(Part("goggles", W.rigid(low, "head"), g, group="hard", paint="goggles", density=1.15, o=c.tolist(), f=f.tolist(), u=u.tolist()))
    turn = np.radians(np.linspace(46, 180, 12))
    pts, outs = [], []
    for t in np.concatenate([turn, 2 * np.pi - turn[-2::-1]]):
        el = np.radians(np.interp(np.degrees(np.pi - abs(np.pi - t)), [46, 90, 135, 180], [27, 14, 4, -3]))
        d = V(np.sin(t) * np.cos(el), np.cos(t) * np.cos(el), np.sin(el))
        h = lambda p: H.dist(folded(p), 3) - np.maximum(curls(folded(p)), 0.004) - 0.0015
        pts.append(hit(h, c + d * 0.24, -d, 0.2))
        outs.append(d)
    band = ribbon(catmull(pts, 26), catmull(outs, 26), 0.021, 0.0045)
    parts.append(Part("band", W.rigid(band, "head"), None, paint="band", density=0.9))

    # ---- gloves and bare forearms
    parts += [forearm(H, 1.42, 1.90, 170, sink=1.79, tone=TONE), *gloves(H, 1.80, color=BLUE)]

    def below(p):                                                             # all of the trousers that the coat covers, not what its opening and the slit at the back show
        x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
        sides = np.where(y > 0, smoothstep(gap(z) + 0.02, gap(z) + 0.055, x), smoothstep(0.05, 0.10, x))
        return np.maximum(smoothstep(0.60, 0.68, z) * sides, smoothstep(0.950, 0.985, z))
    parts.append(tuck(W.trousers(H, color=NAVY, jeans=True, top=1.075, stitch="#C98A3A", hem=0.076, forward=-0.007), below, 0.021))      # up to the ribs: in the air one looks below the coat
    parts.append(W.shoes(H, "runner", upper="#F4F5F3", sole=YELLOW, lace="#C9D3DD", accent="#F4F5F3", stripe=BLUE, heel_tab=BLUE))
    parts[-1].opts["toe"] = "#E3E8EC"                                         # the name is taken by the length of the toe
    return parts, {}


# ---------------------------------------------------------------- painting

def paint_tee(px, c, **o):
    P.top(px, c, YELLOW, 0.86, "knit", 0.0020, 0.00016, 0.05, 0.04, 0.02, band_color="#F2B71E", **o)
    # Our own beaker, drawn with a marker: it bubbles over and is pleased about it.
    f, s = px.n[:, 1] > 0.1, 0.050
    u, v = -px.p[:, 0] / s, (px.p[:, 2] - 1.020) / s
    ink = "#1D3557"
    glass = [[(-0.62, 0.62), (-0.50, 0.52), (-0.50, -0.62), (-0.40, -0.74), (0.40, -0.74), (0.50, -0.62), (0.50, 0.52), (0.62, 0.62)]]
    inside = np.maximum(np.abs(u) - 0.44, np.maximum(-0.68 - v, v - 0.10 - 0.06 * np.sin(u * 9)))
    px.lay(px.on(inside * s) * f, "#4FB7F0", 0.8)
    for x, y, r in ((-0.20, 0.42, 0.13), (0.14, 0.62, 0.17), (-0.10, 0.92, 0.11), (0.34, 0.98, 0.09), (0.26, 0.30, 0.08)):
        k = np.hypot(u - x, v - y)
        px.lay(px.on((k - r) * s) * f, "#8AD8FF", 0.8).lay(px.on((np.abs(k - r) - 0.032) * s) * f, ink, 0.8)
    line = P.strokes(u, v, glass + [[(0.26, -0.38), (0.46, -0.38)], [(0.30, -0.12), (0.46, -0.12)]], 0.040, False)
    eyes = np.minimum(np.hypot(u + 0.20, (v + 0.16) * 0.8), np.hypot(u - 0.10, (v + 0.16) * 0.8)) - 0.062
    smile = np.maximum(np.abs(np.hypot(u + 0.05, v + 0.28) - 0.17) - 0.034, v + 0.32)
    px.lay(px.on(np.minimum(np.minimum(line, eyes), smile) * s) * f, ink, 0.8)


def white(px, c, **o):
    P.top(px, c, WHITE, 0.80, "twill", 0.0019, 0.00014, 0.035, 0.022, 0.018, **o)
    px.lay(np.clip(1.0 - px.ao, 0, 1) * 0.35, "#9DB2C6")                         # snow is white as well: folds go blue
    return px


def paint_coat(px, c, **o):
    white(px, c, **o)
    q, (x, y, z) = px.q, px.p.T
    trunk = q[:, 0] < c.j["upperarm_r"][0] + 0.09
    front, behind = px.p[:, 1] > 0.02, px.p[:, 1] < 0
    e = np.where(front & trunk, q[:, 0] - gap(z), 1.0)
    px.lay(px.on(e - 0.0055), PIPE, 0.7, lift=0.0006)
    px.stitches(e - 0.034, z).groove(e - 0.034, 0.0016, 0.0003, 0.12)
    h = np.where(trunk, z - 0.545, 1.0)
    px.lay(px.on(h - 0.006), PIPE, 0.7, lift=0.0006)
    px.groove(np.where(behind & trunk & (z < 1.36) & (z > 0.78), x, 1), 0.0022, 0.0007, 0.28)
    px.lay(px.on(np.where(behind & (z < 0.80), np.abs(x) - 0.0085, 1)), PIPE, 0.7)
    yoke = np.where(behind & trunk, z - 1.330 - 0.05 * np.abs(x), 1)
    px.groove(yoke, 0.0022, 0.0007, 0.28).stitches(yoke - 0.005, x)
    px.groove(np.where(~behind & trunk & (z < 1.22) & (z > 0.93), q[:, 0] - 0.122 - 0.05 * (1.2 - z), 1), 0.0020, 0.0005, 0.2)


def paint_rolls(px, c, **o):
    P.cloth(px, c, WHITE, 0.80, "twill", 0.0019, 0.00014, 0.035, 0.02, 0.018)
    t = c.arm(px.q)
    px.lay(px.on(np.abs(t - 1.392) * 0.25 - 0.0022), PIPE, 0.7, lift=0.0006)
    px.stitches((t - 1.415) * 0.25, px.uv[:, 0])


def paint_collar(px, c, rim=(), **o):
    P.cloth(px, c, WHITE, 0.78, "twill", 0.0019, 0.00014, 0.035, 0.02, 0.018)
    px.lay(np.clip(1.0 - px.ao, 0, 1) * 0.35, "#9DB2C6").edges("#FFFFFF", 0.3)
    x, y, z = px.q.T
    lap = [(0.0585, 1.32), (0.0635, 1.20), (0.071, 1.12), (0.080, 1.20), (0.094, 1.285), (0.123, 1.338), (0.094, 1.352)]
    col = [(0.093, 1.348), (0.114, 1.374), (0.107, 1.406)]
    way = lambda l: P.strokes(x, z, [l], 0.0, False)
    d = np.where(y > 0.035, np.minimum(way(lap), way(col)), 0.041 - near(px.p, np.asarray(rim)))
    px.lay(px.on(d - 0.0042), PIPE, 0.7, lift=0.0005)
    px.stitches(d - 0.0095, x + z + y)


def paint_face(px, c, **o):
    px.ao = 1 - 0.70 * (1 - px.ao)                                                      # goggles and hair take too much light from a dark face
    P.skin(px, c, **o)
    shave(px, c, BLACK, CURL, field=goatee)


def paint_pocket(px, c, top=0.0, **o):
    P.cloth(px, c, WHITE, 0.78, "twill", 0.0019, 0.00014, 0.035, 0.02, 0.018)
    z = px.p[:, 2]
    px.lay(px.on(np.abs(z - top + 0.004) - 0.0042), PIPE, 0.7, lift=0.0006).groove(z - top + 0.022, 0.0018, 0.0005, 0.2).stitches(z - top + 0.0195, px.p[:, 0])
    px.edges("#FFFFFF", 0.3)
    if top > 5:
        px.stitches(np.abs(z - 1.005) - 0.015, px.p[:, 0])
    if top < 1:                                                                        # a stamp on the right pocket
        a = np.radians(9)
        u, v = -(px.p[:, 0] - 0.156), z - 0.792
        u, v = u * np.cos(a) + v * np.sin(a), v * np.cos(a) - u * np.sin(a)
        d = np.minimum(np.minimum(P.text(u, v - 0.0112, "PEER", 0.0165, 0.0110, 0.42, 0.25), P.text(u, v + 0.0108, "REVIEWED", 0.0165, 0.0094, 0.36, 0.25)), np.abs(rect(u, v, 0.0535, 0.0285, 0.004)) - 0.0014)
        n = noise(px.p, 260, 2, 0.6, 4)
        px.lay(px.on(d) * (0.55 + 0.45 * smoothstep(-0.30, 0.02, n - n.mean())) * (px.p[:, 0] > 0) * 0.92, "#C02F2A", 0.8)


def paint_pens(px, c, **o):
    x = px.p[:, 0] + 0.0
    for lo, hi, col in ((-0.115, 0.0, BLUE), (-0.1345, -0.115, "#D9303E"), (-0.2, -0.1345, "#F7E23A")):
        px.lay(((x > lo) & (x <= hi)) * 1.0, col, 0.28)
    px.lay(((px.p[:, 2] > 1.318) & (x < -0.1345)) * 1.0, "#2B2F38")


def paint_sling(px, c, **o):
    P.cloth(px, c, "#2C3E58", 0.72, "rib", 0.0030, 0.0004, 0.12, 0.04, 0.03)
    a, n = SLING
    d = (px.p - a) @ n
    px.lay(px.on(np.abs(np.abs(d) - 0.0125) - 0.0018), YELLOW, 0.7, lift=0.0003)
    px.stitches(np.abs(d) - 0.0165, px.p[:, 2] + px.p[:, 1], color="#8FA6BF")


def paint_tubes(px, c, a=None, along=None, **o):
    a, e = np.asarray(a), np.asarray(along)
    s = (px.p - a) @ e
    k = np.clip(np.round(s / TUBES + 2.5), 0, 5).astype(int)
    u = -(px.p - a) @ SLING[1]                                                      # along the tube, the cork at the end
    u = u + 0.0
    tone = np.stack([lin(x) for x in LIQUIDS])[k]
    glass = lin("#D6E6EC")
    px.base(glass, 0.07)
    level = u - 0.014 - 0.0012 * np.cos(s * 300)
    px.lay(px.on(level), tone, 0.06)
    d, _, r = cells(px.p, 170, 3)
    px.lay(smoothstep(0.30, 0.20, d) * (r > 0.45) * px.on(level + 0.002), np.clip(tone * 1.7 + 0.15, 0, 0.9), 0.06)
    px.lay(px.on(np.abs(level) - 0.0010), np.clip(tone * 1.5 + 0.12, 0, 0.9), 0.06)
    px.lay(px.on(np.abs(u - 0.0335) - 0.0030), "#F4FAFC", 0.08)
    cork = u > 0.0368
    px.lay(cork * 1.0, "#B98A56", 0.9)
    n = noise(px.p, 420, 2, 0.6, 4)
    px.lay(cork * smoothstep(0.56, 0.66, n), "#7A5530")
    px.lay(px.on(np.abs(u + 0.006) - 0.0055), "#22334A", 0.75, lift=0.0010)          # elastic loops
    px.cavity = 0.4


def paint_flask(px, c, o=None, A=None, **_):
    x, u, y = local(px.p, o, A).T / BIG
    px.base("#DCE9EE", 0.07)
    level = u - 0.118 - 0.002 * np.sin(x * 160)
    deep = lin("#F09A12") + (lin("#FFDB3E") - lin("#F09A12")) * smoothstep(0.02, 0.11, u)[:, None]
    px.lay(px.on(level), deep, 0.06)
    for f, s, r0 in ((62, 1, 0.33), (120, 4, 0.30)):
        d, _, r = cells(px.p, f, s)
        m = px.on(level + 0.003) * (r > 0.55)
        px.lay(smoothstep(r0, r0 - 0.06, d) * m, "#FFF0A0", 0.06).lay(smoothstep(0.05, 0.02, np.abs(d - r0 + 0.02)) * m * 0.7, "#D98508")
    px.lay(px.on(np.abs(level) - 0.0016), "#FFF3B8", 0.06)
    for k in range(5):                                                                  # marks for reading the level
        px.lay(px.on(np.maximum(np.abs(u - 0.062 - 0.013 * k) - 0.0009, np.abs(x - 0.030 + 0.0035 * k) - (0.010 if k % 2 == 0 else 0.006))) * (y > 0), "#FFFFFF", 0.4)
    label = np.maximum(np.abs(x + 0.012) - 0.026, np.abs(u - 0.075) - 0.015)
    px.lay(px.on(label) * (y > 0), "#F7F7F2", 0.65, lift=0.0004)
    px.lay(px.on(np.minimum(P.text(x + 0.012, u - 0.079, "26", 0.012, 0.0085, 0.4, 0.24), np.maximum(np.abs(u - 0.0665) - 0.0012, np.abs(x + 0.012) - 0.019))) * (y > 0), "#D9303E", 0.6)
    px.lay(px.on(np.abs(u - 0.036) - 0.0135), "#2C3E58", 0.7, lift=0.0004)
    px.stitches(np.abs(u - 0.036) - 0.0105, x + y, color="#8FA6BF")
    px.lay(px.on(np.maximum(np.abs(u - 0.036) - 0.0095, np.abs(x) - 0.012)) * (y > 0), "#C6CCD4", 0.3, 0.9, 0.0008)
    px.lay(px.on(np.abs(u - 0.160) - 0.0078), "#8E979F", 0.32, 0.9)
    stop = u > 0.2085
    px.lay(stop * 1.0, "#2B2E35", 0.75)
    px.lay(smoothstep(0.55, 0.9, np.cos(np.arctan2(y, x) * 1.0 - 2.2)) * (u > 0.045) * ~stop * 0.35, "#FFFFFF", 0.05)
    px.cavity = 0.5


def paint_goggles(px, c, o=None, f=None, u=None, **_):
    s, v = arc(px.q, o, np.asarray(f), np.asarray(u))
    d = outline(s, v)
    px.base("#A9C3D6", 0.34)
    up = (px.n @ np.asarray(f) + np.abs(px.n[:, 0]) * 0.8) > 0.35
    lens = px.on(d + 0.0100) * up
    k = smoothstep(-0.034, 0.034, v)[:, None]
    px.lay(lens, lin("#4C86AE") * (1 - k) + lin("#CDEBF5") * k, 0.05)
    x = np.sign(px.p[:, 0]) * s
    for a, b in ((0.018, 0.0085), (0.036, 0.0035), (-0.048, 0.006)):                    # a window in the reflection
        px.lay(px.on(np.abs(x - a - v * 0.55) - b) * lens * 0.75, "#F6FCFF", 0.04)
    px.groove(np.where(up, d + 0.0098, 1), 0.0024, 0.0010, 0.55)
    px.edges("#DCE9F2", 0.4)
    px.cavity = 0.7


def paint_band(px, c, **o):
    P.cloth(px, c, YELLOW, 0.75, "rib", 0.0034, 0.0004, 0.14, 0.03, 0.03)
    v = px.uv[:, 0]
    px.lay(px.on(np.abs(np.abs(v) - 0.0060) - 0.0012), "#24344C", 0.7)
    px.lay(px.on(np.maximum(np.abs(px.p[:, 0] - 0.030) - 0.008, 9 * (px.p[:, 1] > 0))), "#24344C", 0.4, lift=0.0008)


def paint_glove(px, c, color=BLUE, **o):
    px.base(color, 0.36).vary(0.06, 22, 3)
    a = noise(px.p * [1, 1, 1], 95, 3, 0.55, 5)
    fold = np.clip(1 - np.abs(a - np.median(a)) * 14, 0, 1)
    t = c.arm(px.q)
    k = smoothstep(2.35, 1.95, t) * 0.8 + 0.25
    px.h += 0.0006 * fold * k
    px.col *= (1 + 0.16 * (fold - 0.3) * k)[:, None]
    for f in ("index", "middle", "ring", "pinky"):
        for i in "23":
            r = np.linalg.norm(px.q - c.j[f"{f}{i}_r"], axis=1)
            px.tint(np.exp(-(r / 0.009) ** 2) * 0.35, 1.5)
    px.edges(None, 0.35).grit(0.02)


# ---------------------------------------------------------------- the goggles in their own flat coordinates

def goggle_frame(H):
    a = np.radians(43)
    return V(0, 0.030, H.p("crown")[2] - 0.116), V(0, np.cos(a), np.sin(a)), V(0, -np.sin(a), np.cos(a))


def arc(q, c, f, u):
    p = np.asarray(q) - np.asarray(c)
    return np.arctan2(p[:, 0], np.maximum(p @ f, 1e-3)) * 0.118, p @ u


def outline(s, v):
    """Two lenses in one frame, with a bridge for the nose."""
    d = rect(s, v - 0.002, 0.090, 0.036 - 0.008 * smoothstep(0.045, 0.09, s), 0.024)
    return smax(d, -(np.hypot(s / 0.017, (v + 0.042) / 0.021) - 1) * 0.017, 0.008)


# ---------------------------------------------------------------- helpers for own things

def unit(v):
    """Length 1, also for a list of vectors."""
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def rect(x, y, w, h, r=0.0):
    """Rectangle with round corners in a plane, half sizes w and h."""
    a, b = np.abs(x) - (w - r), np.abs(y) - (h - r)
    return np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0) - r


def local(p, o, A):
    """Points in a frame: axes of A are across, up, outwards."""
    return (p - np.asarray(o, np.float32)) @ np.asarray(A, np.float32).T


def hit(fn, o, d, far=0.5, n=900):
    """Where the ray from o along d meets a shape."""
    t = np.linspace(0, far, n)
    o, d = np.asarray(o, float), unit(d)
    h = fn((o + d * t[:, None]).astype(np.float32))
    i = int(np.argmax(h < 0))
    if h[i] >= 0:
        raise ValueError(f"nothing at {o} towards {d}")
    return o + d * (t[i] if i == 0 else t[i - 1] + (t[i] - t[i - 1]) * h[i - 1] / (h[i - 1] - h[i]))


def worn(outer, part):
    """The surface of a garment with its folds, in real (not folded) points: what lies on it is neither swallowed nor left in the air."""
    from kit.native import BVH
    g = part.high
    t = g.f.reshape(-1)[g.triangles()[0]]
    tree, k = BVH(g.v, t), np.clip(outer(folded(g.v)), -0.03, 0.03).astype(np.float32)

    def f(p):
        _, tri, b = tree.nearest(p)
        return outer(folded(p)) - (k[t[tri]] * b).sum(1)
    return f


def rim(g, where):
    """Points on the open border of a mesh, where(points) picks the piece."""
    v = g.v[np.concatenate(g.loops())]
    return v[where(v)]


def near(p, pts):
    """Distance to the nearest of some points."""
    from kit.native import BVH
    q = np.asarray(pts, np.float32)
    k = np.arange(len(q))
    return BVH(q, np.stack([k, k, k], 1)).nearest(p)[0]


def goatee(q, f, ear, s):
    """Signed distance to a short beard around mouth and chin, in folded points. Same arguments as whiskers."""
    x, y, z = q.T
    m = f["mouth_corner"]
    w = np.interp(z, [f["menton"][2] - 0.012 * s, f["menton"][2], f["chin"][2], f["lip_bottom"][2] - 0.004 * s, f["lip_bottom"][2]], np.array([0.016, 0.0245, 0.0265, 0.013, 0.009]) * s)
    chin = np.maximum(x - w, np.maximum(z - f["lip_bottom"][2] + 0.002 * s, f["menton"][2] - 0.014 * s - z))
    t = np.clip(x / m[0], 0, 1.2)
    top, low = f["lip_top"][2] + (0.0090 - 0.0066 * t ** 2) * s, f["lip_top"][2] + (0.0006 - 0.0045 * t ** 2.4) * s
    lip = np.maximum(np.maximum(z - top, low - z), x - m[0] - 0.005 * s)
    side = path(np.stack([x, z * 0, z], 1), [(m[0] + 0.0035 * s, 0, m[2] + 0.001 * s), (m[0] + 0.0010 * s, 0, m[2] - 0.016 * s), (0.0215 * s, 0, f["chin"][2] - 0.002 * s)], [0.0050 * s, 0.0056 * s, 0.0070 * s], 0.004)
    return np.maximum(smin(smin(chin, side, 0.006), lip, 0.003), m[1] - 0.045 * s - y)


def seat(outer, o, d, up=(0, 0, 1), fold=True, soft=0.006):
    """A place on a garment: the point, and the axes across (reading direction from outside), up and outwards."""
    fn = (lambda p: outer(folded(p))) if fold else outer
    p = hit(fn, o, d)
    k = np.concatenate([np.eye(3), -np.eye(3)]) * soft
    h = fn((p + k).astype(np.float32))
    n = unit(h[:3] - h[3:])
    a = unit(np.cross(up, n))
    return p, np.stack([a, np.cross(n, a), n])


def pin(g, H, p, rounds=14, cloth=None):
    """The whole thing moves with one place of the body, or of the garment (a part) on which it sits, and keeps its shape."""
    if cloth is not None:
        g.at["W"] = np.repeat(cloth.low.at["W"][[np.argmin(((cloth.low.v - np.asarray(p)) ** 2).sum(1))]], len(g.v), 0)
        return g
    t, _, _, w = H.soft(rounds)
    _, tri, b = t.nearest(np.asarray(p, np.float32)[None])
    g.at["W"] = np.repeat(np.einsum("ijk,ij->ik", w[tri], b), len(g.v), 0)
    return g


def labelled(gs):
    """Joins pieces that already have their pattern; each keeps charts of its own."""
    n = 0
    for g in gs:
        g.fa = {"panel": np.unique(g.fa.get("panel", np.zeros(len(g.f), int)), return_inverse=True)[1].reshape(-1) + n}
        n = g.fa["panel"].max() + 1
    return join(gs)


def brick(c, h, A):
    """A box with half sizes h along the rows of A."""
    s = np.array([(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)], float) * h
    f = np.array([(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (3, 0, 4, 7)])
    k = [(0, 1), (0, 1), (0, 2), (0, 2), (1, 2), (1, 2)]
    uv = np.stack([s[f[i]][:, list(k[i])] for i in range(6)])
    g = Geo(np.asarray(c, float) + s @ np.asarray(A, float), f, uv)
    if np.linalg.det(np.asarray(A, float)) < 0:
        g = g.flipped()
    g.fa["panel"] = np.arange(6)
    return g


def lathe(o, d, prof, sides=12, up=(0, 0, 1), flat=1.0, start=False, end=False):
    """Turned shape around the axis from o along d. prof: (place on the axis, radius); it may run backwards for folded edges."""
    o, d = np.asarray(o, float), unit(d)
    n = unit(np.asarray(up, float) - d * (np.asarray(up, float) @ d))
    s, t = np.cross(n, d), np.linspace(0, 2 * np.pi, sides, endpoint=False)
    return loft([o + d * x + r * (np.cos(t)[:, None] * s + flat * np.sin(t)[:, None] * n) for x, r in prof], True, start, end)


def ribbon(pts, out, width, thick=0.003, closed=False, soft=0.82, under=True):
    """A flat strap along a curve. out: direction away from the body per point, width: number or one per point. The edges are round on the outside.
    under=False leaves out the side that lies on the cloth."""
    p, n = np.asarray(pts, float), np.asarray(out, float)
    n = np.broadcast_to(n, p.shape)
    t = (np.roll(p, -1, 0) - np.roll(p, 1, 0)) if closed else np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    n = n - t * (n * t).sum(1, keepdims=True)
    n /= np.linalg.norm(n, axis=1)[:, None]
    s = np.cross(n, t)
    w = np.broadcast_to(np.asarray(width, float), (len(p),))[:, None] / 2
    sec = [(1, -0.5), (1, 0.1), (soft, 0.5), (-soft, 0.5), (-1, 0.1), (-1, -0.5)]
    rings = np.stack([p + s * w * a + n * thick * b for a, b in sec], 1)
    k, c = len(p), len(sec)
    f = grid(k + 1 if closed else k, c, True)
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    if closed:
        f = np.where(f >= k * c, f - k * c, f)
        along = np.append(along, along[-1] + np.linalg.norm(p[0] - p[-1]))
    i = np.repeat(np.arange(len(along) - 1), c)
    m = np.tile(np.arange(c), len(along) - 1)
    across = np.array([(a * w.mean() + np.sign(a) * thick * (0.5 - b)) for a, b in sec])
    across = np.append(across, across[-1] - 2 * w.mean())
    U = lambda a, b: np.stack([across[b], along[a]], 1)
    uv = np.stack([U(i, m), U(i, m + 1), U(i + 1, m + 1), U(i + 1, m)], 1)
    g = Geo(rings.reshape(-1, 3), f, uv)
    g.fa["panel"] = np.where(m == c - 1, 1, 0)
    if (g.face_normals()[0] * n[i]).sum(1)[m == 2].sum() < 0:
        g = g.flipped()
    if not closed:                                              # ends
        caps = Geo(g.v, [[0, 1, 2, 5], [2, 3, 4, 5], [6 * k - 6, 6 * k - 1, 6 * k - 4, 6 * k - 5], [6 * k - 1, 6 * k - 2, 6 * k - 3, 6 * k - 4]])
        q = np.array([(a * w.mean(), b * thick) for a, b in sec])
        caps.uv = q[caps.f % 6]
        caps.fa["panel"] = np.array([2, 2, 3, 3])
        a = caps.face_normals()[0]
        bad = np.array([a[0] @ t[0] > 0, a[1] @ t[0] > 0, a[2] @ t[-1] < 0, a[3] @ t[-1] < 0])
        if bad.any():
            x = caps.flipped()
            caps.f[bad], caps.uv[bad] = x.f[bad], x.uv[bad]
        g = Geo(g.v, np.concatenate([g.f, caps.f]), np.concatenate([g.uv, caps.uv]), None, {"panel": np.concatenate([g.fa["panel"], caps.fa["panel"]])})
    return g if under else g.take(g.fa["panel"] != 1)


def whiskers(q, f, ear, s):
    """Signed distance to a short full beard in folded points: sideburns, jaw, chin, moustache. f: places in the face, s: size of the person."""
    x, y, z = q.T
    m, lip = f["mouth_corner"], f["lip_bottom"][2]
    side = np.interp(y, ear[1] + np.array([0.028, 0.035, 0.048, 0.070, 0.092, 0.113]) * s, ear[2] + np.array([0.062, 0.012, -0.022, -0.040, -0.049, -0.053]) * s)
    front = np.interp(x, [0, 0.009 * s, 0.017 * s, 0.027 * s, m[0]], [lip - 0.002 * s, lip - 0.002 * s, lip - 0.011 * s, lip - 0.006 * s, m[2] - 0.002 * s])
    low = np.interp(y, [ear[1] + 0.016 * s, ear[1] + 0.055 * s, f["menton"][1]], [ear[2] - 0.076 * s, f["menton"][2] - 0.009 * s, f["menton"][2] - 0.012 * s])
    d = np.maximum(np.maximum(z - np.where(x < m[0], front, side), low - z), ear[1] + 0.0155 * s - y)
    t = np.clip(x / m[0], 0, 1.3)
    lt = f["lip_top"][2]
    hair = np.maximum(np.maximum(z - lt - (0.0090 - 0.0062 * t ** 2) * s, lt + (0.0010 - 0.0048 * t ** 2.4) * s - z), x - m[0] - 0.0045 * s)
    link = np.hypot(x - m[0] - 0.0035 * s, np.maximum(np.abs(z - m[2] + 0.004 * s) - 0.009 * s, 0)) - 0.0048 * s
    return np.where(y > ear[1] + 0.09 * s, np.minimum(d, np.minimum(hair, link)), d)


def shave(px, c, color, light, dense=1.0, rough=0.62, field=None):
    """Paints the beard of whiskers (or another field) into the skin, every hair a stroke, thinner towards its borders."""
    d = (field or whiskers)(px.q, c.face, c.marks["ear_r"], c.scale)
    p = px.p
    t = np.stack([p[:, 0] * 5, 0.25 - 4 * np.abs(p[:, 0]), np.full(len(p), -1.0)], 1)
    t -= px.n * (t * px.n).sum(1, keepdims=True)
    t /= np.maximum(np.linalg.norm(t, axis=1), 1e-6)[:, None]
    fine, mid = P.lic(p, t.astype(np.float32), 0.40 / px.tex, 9 * px.tex, 7, 7), P.lic(p, t.astype(np.float32), 0.12 / px.tex, 14 * px.tex, 5, 7)
    m = smoothstep(0.0035, -0.0075, d) * dense
    m = np.clip(smoothstep(0.25, 0.75, m + 0.42 * fine * smoothstep(1.0, 0.6, m) * (m > 0.02)), 0, 1)
    a, b = lin(color), lin(light)
    k = np.clip(0.35 + 0.45 * fine + 0.30 * mid, 0, 1)[:, None]
    px.lay(m * 0.96, (a + (b - a) * k).astype(np.float32), rough)
    px.h += (0.00030 * fine + 0.00045 * mid) * m


def stubby(H, thick=0.0030, tris=420, color="#1B1512", light="#4A3C33", field=None, inset=0.0062, **opts):
    """The raised middle of that beard. Its edge lies where the painted beard is already full, so no border shows."""
    from kit import fur, ops
    from kit.part import Part
    f, ear, s = {k: H.p(k) for k in ("lip_top", "lip_up", "lip_low", "lip_bottom", "menton", "chin", "nose_base")}, H.marks["ear_r"], H.scale
    f["mouth_corner"] = H.p("mouth_corner_r")
    m = f["menton"]
    inner = lambda q: np.maximum((field or whiskers)(q, f, ear, s) + inset * s, z_cap(q))
    z_cap = lambda q: q[:, 2] - ear[2] - 0.030 * s

    def shape(p):
        q = folded(p)
        r = inner(q)
        return np.maximum(H.dist(q, 1) - np.maximum(thick * smoothstep(0.0, -0.0095 * s, r), 0.0003), r)
    g = solid(shape, (-0.11, ear[1], m[2] - 0.05), (0.11, m[1] + 0.06, ear[2] + 0.05), 0.0024, 1)
    fur.lay(g, lambda p: np.stack([p[:, 0] * 5, 0.25 - 4 * np.abs(p[:, 0]), np.full(len(p), -1.0)], 1), 0.0005, 110, 0.022, 3)
    g = g.take(H.dist(folded(g.centers()), 1) > 0.0003)
    low = ops.decimate(g, tris)
    c = low.centers()[:, 0]
    tidy(low, np.where(np.abs(c) < 0.034, 0, np.where(c > 0, 1, 2)), 0.05)
    H.weigh(low, 0, 1)
    return Part("beard", low, g, group="hair", front=0.004, back=0.006, density=1.35, **{"paint": "locks", "color": color, "light": light, "rough": 0.62, "contrast": 0.8, **opts})


def outside(part, fn, depth=0.004):
    """Leaves out the wall that a plate has inside the body."""
    for k in ("low", "high"):
        g = getattr(part, k)
        setattr(part, k, g.take(fn(g.centers().astype(np.float32)) > -depth))
    return part


def recut(head, H):
    """The kit lays scalp, neck and chest out as one chart, which folds over itself on some bodies: hair colour lands on the nape. Four charts do not. (Remedy of khoury.py)"""
    from kit import ops
    g = head.low
    m = g.fa["panel"] == 0
    s = g.take(m)
    c, n = s.centers(), s.smooth(2, 0.5, values=s.normals())[np.where(s.f < 0, s.f[:, [2]], s.f)].mean(1)
    s.uv = None
    s.fa.pop("panel", None)
    high = c[:, 2] > H.marks["ear_r"][2] - 0.005
    tidy(s, np.where(high, 0, 2) + np.where(high, c[:, 0] > 0, n[:, 1] > 0), 0.05)
    ops.unwrap(s)
    g.uv[m] = s.uv
    g.fa["panel"][m] = 10 + s.fa["panel"]
    return head


def shell_of(part):
    """Signed distance to the finished surface of a garment, folds included."""
    from kit.native import BVH
    g = part.high
    t = g.f.reshape(-1)[g.triangles()[0]]
    tree, n = BVH(g.v, t), g.normals().astype(np.float32)

    def f(p):
        p = np.asarray(p, np.float32)
        d, tri, b = tree.nearest(p)
        q = np.einsum("ijk,ij->ik", tree.v[t[tri]], b)
        return d * np.where(np.einsum("ij,ij->i", np.einsum("ijk,ij->ik", n[t[tri]], b), p - q) < 0, -1, 1)
    return f


def glide(fn, guides, n, lift=0.0, soft=0.012, rounds=8, closed=False):
    """A curve through guide points, laid on a surface: its points and the directions away from the surface."""
    p = catmull(np.asarray(guides, float), n, closed)
    k = np.concatenate([np.eye(3), -np.eye(3)]) * soft
    for i in range(rounds):
        h = fn((p[:, None] + k).reshape(-1, 3).astype(np.float32)).reshape(-1, 6)
        w = unit(h[:, :3] - h[:, 3:])
        p = p + w * (lift - fn(p.astype(np.float32)))[:, None]
        if i < rounds - 2:
            p[1:-1] = p[1:-1] * 0.5 + (p[:-2] + p[2:]) * 0.25
    return p, w


def scatter(g, n, seed=1, where=None):
    """n places spread evenly over a mesh, each with its own direction on it: for printed fabric (motifs reads them)."""
    v, m = g.v, g.normals()
    if where is not None:
        k = where(v)
        v, m = v[k], m[k]
    rng = np.random.default_rng(seed)
    i = [int(rng.integers(len(v)))]
    d = np.linalg.norm(v - v[i[0]], axis=1)
    for _ in range(n - 1):
        i.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(v - v[i[-1]], axis=1))
    a = unit(np.cross(m[i], unit(rng.normal(size=(n, 3)))))
    return np.concatenate([v[i], a, np.cross(m[i], a)], 1).round(4).tolist()


def motifs(px, spots):
    """For every texel the number of the nearest place of scatter and the coordinates around it, in metres."""
    from kit.native import BVH
    s = np.asarray(spots, np.float32)
    k = np.arange(len(s))
    i = BVH(s[:, :3], np.stack([k, k, k], 1)).nearest(px.p)[1]
    d = px.p - s[i, :3]
    return i, (d * s[i, 3:6]).sum(1), (d * s[i, 6:9]).sum(1)


def heart(x, y, size):
    """Signed distance to a heart, size is its height, the middle at 0."""
    s = size / 1.05
    a, b = np.abs(x) / s, y / s + 0.55
    top = np.hypot(a - 0.25, b - 0.75) - 0.35355
    m = 0.5 * np.maximum(a + b, 0)
    low = np.sqrt(np.minimum(a ** 2 + (b - 1) ** 2, (a - m) ** 2 + (b - m) ** 2)) * np.sign(a - b)
    return np.where(a + b > 1, top, low) * s


def taut(center, pts, rounds=400):
    """A strap under tension: spans the hollows between the places where it touches. pts lie in one plane around center, ordered by angle."""
    c = np.asarray(center, float)
    d = np.asarray(pts, float) - c
    r = np.linalg.norm(d, axis=1)
    u, r0 = d / r[:, None], r.copy()
    a = np.arccos(np.clip((u[1:] * u[:-1]).sum(1), -1, 1))
    s, e = a[:-1], a[1:]
    for _ in range(rounds):
        chord = r[:-2] * r[2:] * np.sin(s + e) / (r[:-2] * np.sin(s) + r[2:] * np.sin(e))
        r[1:-1] = np.maximum(r0[1:-1], chord)
    return c + u * r[:, None]


def ring(fn, a, d, n=16, lift=0.002, far=0.14, near=0.010, ref=(0, 0, 1)):
    """Points around the axis through a along d that lie lift above a shape: beads, bands, belts."""
    a, d = np.asarray(a, float), unit(d)
    x = unit(np.asarray(ref, float) - d * (np.asarray(ref, float) @ d))
    y = np.cross(d, x)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    way = np.cos(t)[:, None] * x + np.sin(t)[:, None] * y
    r = np.linspace(near, far, 260)
    h = fn((a + way[:, None] * r[None, :, None]).reshape(-1, 3).astype(np.float32)).reshape(n, -1) - lift
    i = np.maximum(np.argmax(h > 0, 1), 1)
    k = np.arange(n)
    return a + way * (r[i - 1] + (r[1] - r[0]) * h[k, i - 1] / (h[k, i - 1] - h[k, i]))[:, None], way


def hang(q, rows, flutes=(), bulge=2.0):
    """Cloth around the trunk with a front and a back of its own: rows (z, half width, front, back) from the hem up."""
    t = np.asarray(rows, float)
    z = q[:, 2]
    rx, f, b = (np.interp(z, t[:, 0], t[:, k]) for k in (1, 2, 3))
    y0, ry = (f + b) / 2, (f - b) / 2
    x, y = np.abs(q[:, 0]) / rx, np.abs(q[:, 1] - y0) / ry
    a = np.arctan2(q[:, 1] - y0, q[:, 0])
    k = sum((d * np.cos(n * a + p + w * z) for n, d, p, w in flutes), 0.0 * a) * smoothstep(t[0, 0] + 0.75 * (t[-1, 0] - t[0, 0]), t[0, 0], z)
    return ((x ** bulge + y ** bulge) ** (1 / bulge) - 1) * np.minimum(rx, ry) - k


def skirt(g, H, back=0.60, front=0.95, split=0.03, reach=0.16, side=(-0.06, 0.10)):
    """Below the hips a coat hangs between hips and thighs instead of sticking to the legs. split: half the width in which a closed hem passes from one leg to the other.
    back, front: how much of the way of the legs it goes there. side: from where to where (y) it changes from one to the other."""
    from rig import J
    x, y, z = g.v.T
    hip = H.j["thigh_r"][2]
    calm = smoothstep(hip + 0.26, hip + 0.10, z) * (np.abs(x) < 0.31)                       # the seat does not crumple the cloth above it
    for s in "rl":
        w = g.at["W"][:, J["thigh_" + s]] * calm
        g.at["W"][:, J["thigh_" + s]] -= w
        g.at["W"][:, J["hips"]] += w
    k = smoothstep(hip + 0.06, hip - reach, z) * (back + (front - back) * smoothstep(*side, y))
    r = smoothstep(-split, split, x)
    w = np.zeros_like(g.at["W"])
    w[:, J["hips"]], w[:, J["thigh_r"]], w[:, J["thigh_l"]] = 1 - k, k * r, k * (1 - r)
    m = (smoothstep(hip + 0.12, hip + 0.02, z) * (np.abs(x) < 0.31))[:, None]
    g.at["W"] = g.at["W"] * (1 - m) + w * m
    return g


def tuck(part, how, depth=0.020):
    """What other clothes hide lies deeper, so that it does not come through them when the body moves. how: 0...1 for points."""
    for g in (part.low, part.high):
        if g is not None:
            g.v = g.v - g.normals() * (depth * how(g.v))[:, None]
    return part


def forearm(H, t0, t1, tris=160, sink=None, **paint):
    """Bare skin of both arms between two places (1 elbow, 2 wrist). sink: from there on it lies deeper, below a glove."""
    import body as B
    t = H.arm(H.cage.centers())
    out = H.skin("forearm", (B.part_faces("forearm_r") | B.part_faces("upperarm_r") | B.part_faces("hands_r")) & (t > t0) & (t < t1), tris, 0.8, mirror=True, **paint)
    if sink:
        for g in (out.low, out.high):
            if g is not None:
                g.v = g.v - g.normals() * (0.0055 * smoothstep(sink, sink + 0.03, H.arm(g.v)))[:, None]
    return out


def gloves(H, end=1.80, thick=0.0012, tris=600, bead=0.0022, paint="glove", smooth=4, **opts):
    """Thin gloves over the whole hand, with a rolled edge on the forearm."""
    from kit.part import Part
    h = H.hand(tris, wrist=end - 0.12)
    for g in (h.low, h.high):
        g.v = g.v + g.normals() * thick
    h.high.smooth(smooth, 0.5)
    h.high.at = {}
    a, b = H.j["forearm_r"], H.j["hand_r"]
    o, up = a + (b - a) * (end - 0.985), unit(a - b)
    for k in ("low", "high"):                                                # one straight cut under the bead, or the rows of faces end in teeth
        g = getattr(h, k)
        over = (g.v - o) @ up
        g = g.take(over[np.where(g.f < 0, g.f[:, [2]], g.f)].min(1) < 0)
        g.v = g.v - np.maximum((g.v - o) @ up, 0)[:, None] * up
        setattr(h, k, g)
    r, _ = ring(lambda p: H.dist(p, 2), a + (b - a) * (end - 0.985), b - a, 12, thick + 0.0004)
    t = tube(r, bead, 5, up=unit(b - a), closed=True)
    t.fa["panel"] = np.zeros(len(t.f), int)
    out = Part("glove", h.low, h.high, group="hard", paint=paint, density=1.1, front=0.005, back=0.008, mirror=True, keep=0.9, **opts)
    return [out, Part("bead", H.weigh(t, 4, 0), None, group="hard", paint=paint, density=0.7, mirror=True, drop=2, **opts)]
