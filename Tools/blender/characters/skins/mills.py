"""Coast to Coast, Mills College at Northeastern: straight off the plane from Oakland. A poppy shirt open over a T-shirt, rolled linen trousers and bare
ankles, sunglasses in the curls, the neck pillow still on, and a canvas tote with picture books and a pair of flip-flops. Nose and ears are red already."""
import numpy as np

from kit import hair as K
from kit import paint as P
from kit import wear as W
from kit.geo import catmull, loft, smoothstep, tube
from kit.native import cells, noise
from kit.paint import lin
from kit.sdf import V, billow, box, charts, cone, ell, folded, path, push, smax, smin, solid, tidy
from skins.cos import brick, glide, hang, hit, labelled, lathe, local, motifs, near, outside, pin, rect, recut, ribbon, rim, ring, scatter, seat, shave, shell_of, skirt, stubby, unit, worn

BLUE, CREAM, GOLD, LINEN, CANVAS, INK, POPPY = "#587FB2", "#F6F0E0", "#E9A728", "#E8DABA", "#E9DDC2", "#22344F", "#F3A41E"
TONE, BROWN, CURL = "#D9AE8A", "#3A2618", "#8F623E"
HEM, SUN = 0.868, 1.105                                                                   # edge of the shirt; middle of the sun on the T-shirt
RING = dict(rx=0.088, ry=0.082, y0=-0.002, base=1.436, slope=0.30, flare=0.0)
HANG = ((0.868, 0.258, 0.238, -0.184), (0.97, 0.249, 0.243, -0.170), (1.06, 0.241, 0.248, -0.152), (1.14, 0.237, 0.242, -0.142), (1.22, 0.232, 0.214, -0.141), (1.30, 0.230, 0.188, -0.143))
TEE = ((0.893, 0.206, 0.224, -0.13), (1.00, 0.210, 0.233, -0.12), (1.10, 0.216, 0.237, -0.115), (1.16, 0.212, 0.225, -0.115), (1.23, 0.206, 0.192, -0.12), (1.29, 0.204, 0.175, -0.13))
LAPEL = [(0.066, 1.470), (0.062, 1.370), (0.068, 1.292), (0.094, 1.338), (0.120, 1.388), (0.106, 1.408), (0.132, 1.434), (0.118, 1.472)]
gap = lambda z: np.interp(z, [0.86, 1.00, 1.10, 1.22, 1.34, 1.46], [0.132, 0.116, 0.107, 0.088, 0.065, 0.061])      # half the opening of the shirt
LENS = (0.0335, 0.0285, 0.0225, 0.013)                                                    # middle, half width, half height and corner of a lens


def build(H):
    import body as B
    from kit import ops
    from kit.human import one
    from kit.part import Part
    j = H.j
    nk, ear = j["neck"], H.marks["ear_r"]
    parts = [recut(H.head(2350, scalp=0.12, density=2.0, tone=TONE, brows="#2C1B10", brow=1.35, chest=0.03, hair=BROWN, hairline=0.052, stubble=0.12, stubble_tone=BROWN, blush=1.9), H),
             H.eyes(iris=lin("#744C28")), H.lashes(0.0030), H.teeth(), H.hand(880, tone=TONE, wrist=0.80, blush=1.4), stubby(H, 0.0036, 420, BROWN, CURL)]
    parts[0].paint = "face"

    # ---- loose curls down to the jaw
    hair = K.bob(H, low=1.574, wide=0.012, fringe=False, part=0.015, tris=700, face=0.036, clumps=0.0004, color=BROWN, light=CURL, curl=95, rough=0.60, line_=dict(forehead=0.052))[0]
    skull = lambda p: H.dist(folded(p), 3)

    def tufted(g):                                                                            # tufts make the outline, curls only the surface
        d, _, r = cells(g.v.astype(np.float32), 1 / 0.0420, 6)
        g.v = g.v + g.normals() * (0.0150 * (0.42 - np.clip(d, 0, 1.0) ** 2) * (0.7 + 0.6 * r))[:, None]
        return g.smooth(3, 0.5)

    def curled(g):
        d, _, r = cells(g.v.astype(np.float32), 1 / 0.0165, 3)
        g.v = g.v + g.normals() * (0.0068 * (0.50 - np.clip(d, 0, 1.0) ** 1.4) * (0.65 + 0.7 * r) - 0.0022 * np.exp(-(d / 0.16) ** 2))[:, None]
    g = hair.high
    tufted(g)
    low = iron_(ops.decimate(g, 1330), g)
    curled(g)
    n = low.smooth(1, 0.5, values=low.normals())[np.where(low.f < 0, low.f[:, [2]], low.f)].mean(1)
    tidy(low, np.where(n[:, 2] > 0.6, 2, np.where(n[:, 1] < -0.1, 0, np.where(n[:, 0] > 0, 1, 3))), 0.05)
    hair.low = W.rigid(low, "head")
    hair.front = hair.back = 0.014
    parts.append(hair)
    locks = []                                                                                # some of it falls into the forehead
    for x, z, r, k, lean in ((-0.063, 1.722, 0.0110, 1.6, 26), (-0.045, 1.731, 0.0125, 1.7, -8), (-0.025, 1.728, 0.0120, 2.0, 14), (-0.004, 1.737, 0.0125, 1.5, -10), (0.016, 1.729, 0.0125, 2.0, 16), (0.037, 1.734, 0.0120, 1.6, -12), (0.057, 1.724, 0.0115, 1.8, -24)):
        p, n = hit(skull, V(x, 0.32, z), V(0, -1, 0)), unit(V(x * 1.3, 0.12, 0.035))
        u = unit(V(np.sin(np.radians(lean)), 0, np.cos(np.radians(lean))))
        u = unit(u - n * (u @ n))
        locks.append((p + n * 0.0030, np.stack([np.cross(u, n), n, u]), (r, r * 0.85, r * k)))

    def fringe(p):
        d = ell(p, *[locks[0][i] for i in (0, 2, 1)])
        for o_, a_, r_ in locks[1:]:
            d = smin(d, ell(p, o_, r_, a_), 0.0035)
        return d
    g = solid(fringe, (-0.10, 0.04, 1.68), (0.10, 0.21, 1.79), 0.0026, 1)
    g = g.take(skull(g.centers()) > 0.0008)
    g.v = g.v + g.normals() * (0.0022 * np.sin(g.v[:, 2] * 420 + g.v[:, 0] * 260))[:, None]
    g.at["flow"] = np.tile([0.0, 0.0, -1.0], (len(g.v), 1))
    low = iron_(ops.decimate(g, 360), g)
    charts(low, 6, least=0.04)
    curled(g)
    parts.append(Part("fringe", W.rigid(low, "head"), g, group="hair", paint=hair.paint, density=1.1, front=0.010, back=0.012, drop=2, **hair.opts))

    # ---- sunglasses, pushed up
    mop, c, t = shell_of(hair), K.center(H), np.radians(50)
    A = np.array([[-1, 0, 0], [0, -np.sin(t), np.cos(t)], [0, np.cos(t), np.sin(t)]])
    o = hit(mop, c + A[2] * 0.30, -A[2]) + A[2] * 0.0065

    def shades(p):
        x, v, w = local(p, o, A).T
        a, w = np.abs(x), w + 2.4 * x ** 2
        r = rect(a - LENS[0], v, *LENS[1:])
        d = np.minimum(smax(np.abs(r + 0.0004) - 0.0036, np.abs(w) - 0.0034, 0.0015), smax(r, np.abs(w + 0.0006) - 0.0014, 0.0004))
        s = np.stack([a, v, w], 1)
        return np.minimum(d, np.minimum(box(s, (0, 0.007, 0), (0.010, 0.0032, 0.0032), 0.001), box(s, (0.0635, 0.0125, -0.001), (0.0060, 0.0050, 0.0036), 0.001)))
    g = solid(shades, o + V(-0.08, -0.05, -0.05), o + V(0.08, 0.05, 0.05), 0.0020, 1)
    low = ops.decimate(g, 420)
    charts(low, 6, frame=A, least=0.02)
    parts.append(Part("shades", W.rigid(low, "head"), g, group="hard", paint="shades", density=1.3, keep=1.7, front=0.003, back=0.004, o=o.tolist(), A=A.tolist()))
    a = o + A[1] * 0.0125 - A[2] * (2.4 * 0.0665 ** 2 + 0.001)
    e = V(0.098, ear[1] - 0.010, ear[2] + 0.050)
    side = tube(catmull([a + V(0.0665, 0, 0), a * 0.62 + e * 0.38 + V(0.079, 0, 0.004) * [1, 0, 1] - e * [0.38, 0, 0], e], 7), 0.0026, 5, up=(1, 0, 0), flat=0.7)
    parts.append(Part("temples", W.rigid(side, "head"), None, group="hard", paint="plain", color="#F4EDDD", rough=0.3, density=0.8, mirror=True, drop=2))

    # ---- T-shirt over the belly
    side = lambda q: np.minimum(np.where(q[:, 2] > 1.22, 0.150, 0.186) - q[:, 0], q[:, 1] - 0.02)
    tee, to = W.top(H, "tee", 0.009, None, hem=0.893, arm=None, hole=side, neck=dict(rx=0.074, ry=0.070, y0=0.0, base=1.436), folds=(0.0045, 0), tris=780, paint="tee", density=1.05, collar=0.017,
                    shape=lambda q, d: smin(d, np.maximum(hang(q, TEE, ((5, 0.004, 0.6, 3),)), q[:, 2] - 1.30), 0.04))
    parts.append(tee)

    # ---- shirt
    def shape(q, d):
        d = smin(d, np.maximum(hang(q, HANG, ((6, 0.011, 0.5, 2), (4, 0.007, 1.3, -3))), q[:, 2] - 1.31), 0.05)
        return smax(d, q[:, 2] + 0.30 * q[:, 1] - nk[2] - 0.002, 0.003)
    slit = lambda q: np.where((q[:, 2] < 0.95) & (q[:, 0] > 0.17), np.abs(q[:, 1] - 0.03) - (0.95 - q[:, 2]) * 0.20, 1.0)
    shirt, so = W.top(H, "shirt", 0.020, None, hem=HEM, arm=0.88, r=(0.080, 0.086, 0.078), neck=RING, opening=gap, hole=slit, shape=shape, folds=(0.0070, 0.0105), tris=2450, paint="shirt", front=0.016)
    shirt.opts["spots"] = scatter(shirt.high, 170, 4)
    skirt(shirt.low, H, split=0.09)
    parts.append(shirt)
    on = worn(so, shirt)
    lay = dict(H=H, fold=False, height=0.0062)
    parts.append(outside(W.plate(on, lambda p: np.where(p[:, 1] > 0.02, W.poly(np.abs(p[:, 0]), p[:, 2], LAPEL), 1.0), (-0.16, 0.0, 1.27), (0.16, 0.24, 1.50), name="collar", tris=360, paint="shirt", edge=0.004, spots=shirt.opts["spots"], **lay), on))
    pocket = lambda p: np.maximum(rect(p[:, 0] + 0.158, p[:, 2] - 1.268, 0.039, 0.044, 0.008), -p[:, 1])
    parts.append(outside(W.plate(on, pocket, (-0.21, 0.02, 1.21), (-0.10, 0.24, 1.33), name="breast", tris=170, paint="shirt", spots=shirt.opts["spots"], **lay), on))
    b = W.buttons(so, H, [(-(gap(z) + 0.014), z) for z in (1.215, 1.120, 1.025, 0.930)], 0.0075, color="#F1E6CC", rough=0.35)
    skirt(b.low, H, split=0.09)
    parts.append(b)
    q, C = seat(on, V(-0.156, 0.4, 1.300), V(0, -1, 0), fold=False, soft=0.02)                  # boarding pass
    C = turned(C, 7)
    q = q + C[2] * 0.0036 + C[1] * 0.014
    parts.append(Part("pass", pin(brick(q, (0.0265, 0.0430, 0.0008), C), H, q), None, group="hard", paint="pass", density=1.8, drop=1, o=q.tolist(), A=C.tolist()))

    # ---- linen trousers with rolled hems, bare ankles, canvas shoes
    pants = W.trousers(H, ease=0.013, thigh=0.107, knee=0.090, hem=0.079, floor=0.240, top=1.00, tris=1300, folds=1.0, stack=0.8, paint="linen")      # ends inside the rolled hem
    parts.append(pants)
    leg, fo, kn = shell_of(pants), j["foot_r"], j["shin_r"]
    rings = []
    for z, lift in ((0.2560, -0.0040), (0.2180, -0.0025), (0.2110, 0.0030), (0.2105, 0.0095), (0.2190, 0.0128), (0.2550, 0.0136), (0.2660, 0.0112), (0.2680, 0.0010)):
        h = max(z, 0.256)
        r, w = ring(leg, fo + (kn - fo) * ((h - fo[2]) / (kn[2] - fo[2])), (0, 0, 1), 16, 0.0, 0.17, 0.03, ref=(0, 1, 0))
        rings.append(r * [1, 1, 0] + V(0, 0, z) + w * lift)
    parts.append(Part("rolls", H.weigh(loft(rings, True), 10, 0), None, mirror=True, paint="rolls", density=0.8, keep=1.8))
    z = H.cage.centers()[:, 2]
    parts.append(H.skin("shins", B.part_faces("calf_r", "foot_r") & (z < 0.30) & (z > 0.082), 200, 0.8, mirror=True, tone=TONE, blush=1.0))
    parts.append(W.shoes(H, "sneaker", tris=600, high=0.010, upper="#C9B083", sole="#F5EFDF", lace="#FBF6EA", accent=GOLD, heel_tab=BLUE))
    parts[-1].opts["toe"] = "#F5EFDF"

    # ---- neck pillow
    deg = np.linspace(-140, 140, 23)
    a, m = np.radians(deg), np.abs(deg)
    way = np.stack([np.sin(a) * 0.122, -0.006 - np.cos(a) * 0.114, np.interp(m, [0, 60, 100, 140], [1.520, 1.532, 1.519, 1.474])], 1)
    rad = np.interp(m, [0, 60, 110, 140], [0.047, 0.051, 0.050, 0.044])
    welt = way + unit(np.stack([np.sin(a), -np.cos(a), 0 * a - 0.15], 1)) * (rad[:, None] + 0.0005)

    def pillow(p):
        d = np.minimum(path(p, way, rad, 0.004), path(p, welt, np.full(len(welt), 0.0030)))
        return smax(d, 0.002 - H.dist(folded(p), 8), 0.004)
    g = solid(pillow, (-0.19, -0.19, 1.42), (0.19, 0.17, 1.60), 0.0040, 1)
    push(g, billow(g.v * [17, 17, 24], 7) * 0.0042).smooth(1, 0.5)
    g = g.take(H.dist(folded(g.centers()), 8) > 0.0045)
    low = ops.decimate(g, 640)
    n = low.normals()[np.where(low.f < 0, low.f[:, [2]], low.f)].mean(1)
    tidy(low, (n[:, 2] > 0).astype(int) + 2 * (low.centers()[:, 0] > 0), 0.04)
    w = H.weigh(low, 20, 4).at["W"]
    low.at["W"] = w * 0.35 + one("chest", len(low.v)) * 0.65
    parts.append(Part("pillow", low, g, paint="pillow", density=1.0, front=0.008, back=0.010, welt=catmull(welt, 420).round(4).tolist(), spots=scatter(g, 24, 2, lambda v: v[:, 2] > 1.485)))

    # ---- tote on the back
    t = np.radians(4)
    A = np.array([[np.cos(t), 0, -np.sin(t)], [np.sin(t), 0, np.cos(t)], [0, -1, 0]])
    o = hit(on, V(-0.078, -0.5, 1.075), V(0, 1, 0)) + V(0, 0.004, 0)

    def sack(p):
        x, u, y = local(p, o, A).T
        full = 0.020 * np.clip(1 - (x / 0.20) ** 2, 0, 1) * smoothstep(0.19, -0.06, u)
        y = y - 0.056
        y = np.where(y > 0, y * 0.050 / (0.050 + full), y)
        w = 0.176 + 0.010 * smoothstep(0.17, -0.15, u)
        d = box(np.stack([x * 0.178 / w, u, y], 1), (0, 0, 0), (0.178, 0.190 + 0.004 * 0, 0.050), 0.030)
        d = np.where(u > 0.10, np.maximum(box(np.stack([x * 0.178 / w, np.minimum(u, 0.10), y], 1), (0, 0, 0), (0.178, 0.190, 0.050), 0.030), u - 0.190 - 0.004 * np.sin(x * 34 + 1)), d)
        return smax(d, -box(np.stack([x, u, y], 1), (0, 0.215, 0), (0.166, 0.090, 0.0385), 0.018), 0.004)
    g = solid(sack, o + V(-0.23, -0.17, -0.23), o + V(0.23, 0.02, 0.23), 0.0038, 1)
    f = local(g.v, o, A)
    push(g, (billow(np.stack([f[:, 0] * 13 + f[:, 1] * 5, f[:, 2] * 12, f[:, 1] * 9 - np.abs(f[:, 0]) * 12], 1), 12) * 0.0062 * smoothstep(0.19, 0.12, f[:, 1]))).smooth(1, 0.5)
    low = ops.decimate(g, 900)
    charts(low, 6, frame=A, least=0.02)
    on_bag = dict(o=o.tolist(), A=A.tolist())
    parts.append(Part("tote", W.rigid(low, "back"), g, paint="tote", density=1.15, front=0.010, back=0.012, **on_bag))
    # What is in it: three picture books, the notebook, pencils.
    gs, frames = [], []
    for x, u, y, w, h, d, roll in ((-0.088, 0.150, 0.072, 0.066, 0.108, 0.0085, 5), (0.066, 0.142, 0.078, 0.074, 0.098, 0.0070, -6), (-0.020, 0.150, 0.052, 0.082, 0.122, 0.0060, -2), (0.105, 0.165, 0.040, 0.050, 0.092, 0.0100, 9)):
        C, at = turned(A, roll), o + A[0] * x + A[1] * u + A[2] * y
        gs.append(brick(at, (w, h, d), C))
        frames.append([at.tolist(), C.tolist(), [w, h, d]])
    parts.append(Part("books", W.rigid(labelled(gs), "back"), None, group="hard", paint="books", density=1.0, drop=2, keep=2.2, frames=frames))
    gs = []
    for k, (x, y, lean, r, l) in enumerate(((-0.150, 0.045, -0.16, 0.0042, 0.105), (-0.139, 0.058, -0.05, 0.0042, 0.088), (-0.148, 0.070, 0.10, 0.0050, 0.098))):
        b, u = o + A[0] * x + A[1] * 0.150 + A[2] * y, unit(A[1] + A[0] * lean)
        gs.append(tube([b - u * 0.02, b + u * (l - 0.012), b + u * (l - 0.0115), b + u * l], [r, r, r * 0.95, r * 0.12], 6, up=A[2]))
    parts.append(Part("pencils", W.rigid(labelled(gs), "back"), None, group="hard", paint="pencils", density=0.9, drop=1, **on_bag))

    # ---- flip-flops, tied to the bag
    knot = o + A[0] * 0.170 + A[1] * 0.176 + A[2] * 0.050
    way = [knot]
    for k, (roll, x, y) in enumerate(((9, 0.034, 0.030), (-12, 0.098, 0.034))):
        C = turned(np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float), roll)
        at = knot + V(x, 0, -0.112)
        at[1] = hit(on, V(at[0], -0.5, at[2]), V(0, 1, 0))[1] - y + 0.014

        def flop(p, at=at, C=C):
            x, u, y = local(p, at, C).T
            s = np.stack([np.abs(x), u, y], 1)
            d = smax(cone(s * [1, 1, 0], V(0, -0.078, 0), V(0.002, 0.060, 0), 0.031, 0.0385), np.abs(y) - 0.0070, 0.003)
            return np.minimum(d, path(s, [(0, 0.052, 0.004), (0.003, 0.046, 0.017), (0.020, 0.024, 0.021), (0.034, -0.006, 0.006)], [0.0042, 0.0050, 0.0058, 0.0062], 0.003))
        g = solid(flop, at - 0.13, at + 0.13, 0.0030, 1)
        low = ops.decimate(g, 170)
        charts(low, 6, frame=C, least=0.04)
        parts.append(Part(f"flop_{k}", W.rigid(low, "back"), g, group="hard", paint="flop", density=0.95, front=0.005, back=0.006, drop=2, o=at.tolist(), A=C.tolist()))
        way.append(at + C[1] * 0.054 + C[2] * 0.012)
    gs = [tube(catmull([way[0], (way[0] + way[k]) / 2 + V(0, -0.006, 0.005), way[k]], 5), 0.0022, 4, up=(0, 1, 0)) for k in (1, 2)]
    parts.append(Part("cord", W.rigid(labelled(gs), "back"), None, paint="plain", color="#F3EBD6", rough=0.8, density=0.6, drop=1))

    # ---- strap: over the right shoulder, across the chest, round the left side
    over = lambda p: 0.0075 * smoothstep(0.012, -0.002, W.poly(np.abs(p[:, 0]), p[:, 2], LAPEL)) * (p[:, 1] > 0.02)      # climbs over the collar
    both = lambda p: np.minimum(on(p) - over(p), to(folded(p)))
    guide = [(0.094, -0.160, 1.235), (0.116, -0.135, 1.330), (0.136, -0.095, 1.420), (0.142, -0.030, 1.478), (0.130, 0.050, 1.455), (0.085, 0.120, 1.385), (0.018, 0.185, 1.298), (-0.072, 0.235, 1.206), (-0.158, 0.200, 1.150), (-0.226, 0.100, 1.134),
             (-0.248, 0.000, 1.146), (-0.248, -0.085, 1.182), (-0.236, -0.150, 1.236)]
    p, n = glide(both, guide, 34, 0.0044, 0.018)
    g = ribbon(p, n, 0.037, 0.0042, under=False)
    H.weigh(g, 14, 2)
    s = np.repeat(np.linspace(0, 1, 34), 6)[:len(g.v)] if len(g.v) == 34 * 6 else np.clip(np.linalg.norm(g.v[:, None] - p[None], axis=2).argmin(1) / 33, 0, 1)
    k = np.maximum(smoothstep(0.13, 0.02, s), smoothstep(0.88, 0.98, s))[:, None]
    g.at["W"] = g.at["W"] * (1 - k) + one("back", len(g.v)) * k
    parts.append(Part("sling", g, None, paint="sling", density=1.0, keep=1.4))
    i = 15                                                                                    # luggage tag on the chest
    f = unit(np.cross(V(0, 0, 1), n[i]))
    C = turned(np.stack([f, np.cross(n[i], f), n[i]]), -8)
    q = p[i] + n[i] * 0.0040 - C[1] * 0.040
    gs = [ribbon(np.stack([q + C[1] * 0.036 + C[2] * 0.001, q + C[1] * 0.052 + C[2] * 0.0035, q + C[1] * 0.062 + C[2] * 0.001]), C[2], 0.009, 0.0012), brick(q, (0.0175, 0.0370, 0.0009), C)]
    parts.append(Part("tag", pin(labelled(gs), H, q), None, group="hard", paint="tag", density=1.7, drop=1, o=q.tolist(), A=C.tolist()))

    # ---- a friend's bracelet, and a watch that still shows the time in Oakland
    a, b = j["forearm_r"], j["hand_r"]
    r, w = ring(lambda p: H.dist(p, 2), a + (b - a) * 0.90, b - a, 12, 0.0020, 0.10, 0.006)
    parts.append(Part("bracelet", H.weigh(ribbon(r, w, 0.0125, 0.0028, closed=True, under=False), 4, 0), None, paint="bracelet", density=1.4, drop=1))
    band = ribbon((r * [-1, 1, 1])[::-1], (w * [-1, 1, 1])[::-1], 0.0170, 0.0030, closed=True, under=False)
    k = int(np.argmax(w @ unit(V(0.75, 0.25, 0.60))))
    o, d, up = r[k] * [-1, 1, 1], w[k] * [-1, 1, 1], unit((b - a) * [-1, 1, 1])
    case = lathe(o + d * 0.0005, d, [(0.0, 0.0160), (0.0050, 0.0172), (0.0072, 0.0158), (0.0066, 0.0140)], 14, up=up, end=True)
    parts.append(Part("watch", pin(labelled([band, case]), H, o), None, group="hard", paint="watch", density=1.6, drop=1, o=o.tolist(), d=d.tolist(), up=up.tolist()))
    return parts, {"anim": {"back": {"stiffness": 110, "damping": 7, "length": 0.36, "limit": 0.20, "gravity": 0.5}}}


def iron_(low, high):
    """The same for a mesh that is not a part yet."""
    from types import SimpleNamespace
    from kit import ops
    return ops.iron([SimpleNamespace(low=low, high=high)])[0].low


def turned(A, degrees):
    """The axes turned in their own plane, against the clock."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.stack([A[0] * c + A[1] * s, A[1] * c - A[0] * s, A[2]])


# ---------------------------------------------------------------- painting

def paint_face(px, c, **o):
    P.skin(px, c, **o)
    near_ = lambda p, a, b: smoothstep(a, b, np.linalg.norm(px.q - np.asarray(p), axis=1))
    px.lay(near_(c.face["nose_tip"], 0.026, 0.006) * 0.20, "#D4553F")                          # December
    px.lay(near_(c.marks["ear_r"], 0.040, 0.018) * smoothstep(0.070, 0.080, px.q[:, 0]) * 0.26, "#D4553F")
    shave(px, c, BROWN, CURL)


def paint_watch(px, c, o=None, d=None, up=None, **_):
    d, up = np.asarray(d), np.asarray(up)
    q = px.p - np.asarray(o)
    h, u, v = q @ d, q @ np.cross(up, d), q @ up
    r = np.hypot(u, v)
    px.base(INK, 0.6)
    f = (r < 0.0176) & (h > 0.0002)
    px.lay(f * 1.0, "#D8A33A", 0.25, 1.0)
    m = f & (r < 0.0141)
    px.lay(m * 1.0, "#FBF7EC", 0.25, 0.0)
    a = np.arctan2(u, v)
    px.lay(px.on(np.where(m, np.maximum(np.abs(((a / (np.pi / 6) + 0.5) % 1 - 0.5) * np.pi / 6 * r) - 0.0005, 0.0108 - r), 1)), INK, 0.4)
    px.lay(px.on(np.where(m, P.strokes(u, v, [[(0, 0), (0.0058, 0.0034)], [(0, 0), (-0.0008, 0.0100)]], 0.0009, False), 1)), "#D9483B", 0.4)


def poppies(px, spots):
    """Our own print: golden poppies and sprigs."""
    i, u, v = motifs(px, spots)
    r, a = np.hypot(u, v), np.arctan2(v, u)
    size = 0.0295 * (0.80 + 0.35 * ((i * 0.618) % 1))
    flower = i % 3 != 2
    edge = np.where(flower, r - size * (0.79 + 0.21 * np.abs(np.cos(2 * a)) ** 0.7), 1)
    px.lay(px.on(edge - 0.0024), CREAM, 0.85).lay(px.on(edge), POPPY, 0.85)
    px.lay(px.on(edge) * smoothstep(size * 0.80, size * 0.10, r) * 0.9, "#D85F12")
    petal = r * np.abs((a / (np.pi / 2)) % 1 - 0.5) * np.pi / 2
    px.lay(px.on(np.where(flower & (r > size * 0.22) & (edge < -0.0015), petal - 0.0006, 1)) * 0.8, "#B34E10")
    px.lay(px.on(np.where(flower, r - 0.0042, 1)), "#5E2A12").lay(px.on(np.where(flower, np.abs(r - 0.0066) - 0.0009, 1)) * (np.sin(a * 9) > 0), "#FFE08A")
    leaf = np.minimum(P.strokes(u, v, [[(-0.027, -0.010), (0.0, 0.0), (0.027, 0.005)]], 0.0011, False),
                      P.strokes(u, v, [[(-0.015, -0.005), (-0.021, 0.008)], [(-0.003, 0), (-0.008, 0.015)], [(0.011, 0.002), (0.009, 0.018)], [(-0.009, -0.003), (-0.003, -0.017)], [(0.005, 0.001), (0.013, -0.013)], [(0.021, 0.004), (0.029, -0.006)]], 0.0031, False))
    px.lay(px.on(np.where(flower, 1, leaf)), "#DCE9F5", 0.85)


def paint_shirt(px, c, spots=(), cut=None, **o):
    P.top(px, c, BLUE, 0.88, "plain", 0.0026, 0.00022, 0.07, 0.05, 0.02, cut=cut, stitch="#A9C3E0", **o) if cut else P.cloth(px, c, BLUE, 0.88, "plain", 0.0026, 0.00022, 0.07, 0.05, 0.02)
    poppies(px, spots)
    x, y, z = px.p.T
    if cut:
        e = np.where((y > 0.03) & (px.q[:, 0] < 0.20), px.q[:, 0] - gap(z), 1)
        px.groove(e - 0.028, 0.0018, 0.0005, 0.25).stitches(e - 0.0045, z, color="#A9C3E0")
    else:
        d = W.poly(np.abs(x), z, LAPEL) if z.max() > 1.42 else rect(x + 0.158, z - 1.268, 0.039, 0.044, 0.008)
        px.stitches(d + 0.0045, x + z, color="#C9DAEC").edges("#8FB0D6", 0.35)
        if z.max() < 1.42:
            px.lay(px.on(1.312 - z - 0.012), BLUE).groove(1.312 - z - 0.012, 0.0018, 0.0005, 0.3)
    px.lay(np.clip(1 - px.ao, 0, 1) * 0.35, "#1E3560")


def paint_tee(px, c, **o):
    P.top(px, c, CREAM, 0.88, "knit", 0.0020, 0.00016, 0.05, 0.035, 0.02, band_color=BLUE, **o)
    px.lay(np.clip(1 - px.ao, 0, 1) * 0.35, "#B9A87E")
    # A sun with sunglasses, on the roundest place.
    f, s = px.n[:, 1] > 0.1, 0.050
    u, v = -px.p[:, 0] / s, (px.p[:, 2] - SUN) / s
    r, a = np.hypot(u, v), np.arctan2(u, v)
    k = ((a / (2 * np.pi / 13) + 0.5) % 1 - 0.5) * 2 * np.pi / 13 * r
    ray = np.maximum(np.abs(k) - 0.20 * np.clip(1.78 - r, 0, 1), np.maximum(1.22 - r, r - 1.74))
    px.lay(px.on(np.minimum(ray, r - 1.06) * s) * f, GOLD, 0.8)
    for x in (-0.62, 0.62):
        px.lay(px.on((np.hypot(u - x, v + 0.24) - 0.13) * s) * f, "#EF7B3C", 0.8)
    g = np.minimum(rect(np.abs(u) - 0.40, v - 0.16, 0.33, 0.24, 0.13), np.maximum(np.abs(v - 0.30) - 0.055, np.abs(u) - 0.98))
    smile = np.maximum(np.abs(np.hypot(u, v + 0.10) - 0.52) - 0.055, v + 0.40)
    px.lay(px.on(np.minimum(g, smile) * s) * f, INK, 0.8)
    px.lay(px.on(np.minimum(P.strokes(u, v, [[(-0.56, 0.06), (-0.44, 0.27)], [(0.26, 0.06), (0.38, 0.27)]], 0.035, False), 9) * s) * f, "#BFD3EA", 0.8)


def paint_linen(px, c, **o):
    P.trousers(px, c, **{**o, "color": LINEN, "weave": "plain", "scale": 0.0027, "depth": 0.0003, "shade": 0.09, "vary": 0.06, "stitch": "#C4AE80"})
    px.lay(np.clip(1 - px.ao, 0, 1) * 0.40, "#9A8354")


def paint_rolls(px, c, **o):
    P.cloth(px, c, "#F7F0DF", 0.88, "plain", 0.0027, 0.0003, 0.09, 0.05, 0.02)
    z = px.p[:, 2]
    px.lay(px.on(np.minimum(np.abs(z - 0.2425) - 0.0022, np.abs(z - 0.2500) - 0.0012)), BLUE, 0.88)
    px.lay(np.clip(1 - px.ao, 0, 1) * 0.35, "#9A8354")


def paint_pillow(px, c, welt=(), spots=(), **o):
    P.cloth(px, c, GOLD, 0.94, None, vary=0.05, grit=0.05)
    n = noise(px.p, 260, 2, 0.6, 5)                                                            # short pile
    px.h += 0.0006 * (n - n.mean())
    px.col *= (1 + 0.30 * (n - n.mean()))[:, None]
    i, u, v = motifs(px, spots)
    k = 0.0210                                                                                 # paper planes
    wing = W.poly(u / k, v / k, [(1.0, 0.0), (-0.85, 0.72), (-0.42, 0.06), (-0.85, -0.42)]) * k
    m = np.hypot(u, v) < 0.030
    px.lay(px.on(np.where(m, wing, 1)), CREAM, 0.9).lay(px.on(np.where(m, np.maximum(P.strokes(u / k, v / k, [[(0.95, 0.0), (-0.45, 0.06)]], 0.045, False) * k, wing), 1)), "#C9B98F", 0.9)
    px.lay(px.on(near(px.p, np.asarray(welt)) - 0.0050), BLUE, 0.85)
    px.lay(np.clip(1 - px.ao, 0, 1) * 0.40, "#8A4E0C")


def paint_shades(px, c, o=None, A=None, **_):
    x, v, w = local(px.p, o, A).T
    r = rect(np.abs(x) - LENS[0], v, *LENS[1:])
    px.base("#F4EDDD", 0.28)
    lens = px.on(r + 0.0030)
    t = smoothstep(-0.020, 0.022, v)
    px.lay(lens, (lin("#D9791A") * (1 - t[:, None]) + lin("#3E1E0A") * t[:, None]).astype(np.float32), 0.05)
    px.lay(lens * px.on(np.abs(x * 0.55 + v - 0.004 - 0.018 * np.sign(x)) - 0.0030) * 0.35, "#FFE9C4")


def paint_pass(px, c, o=None, A=None, **_):
    x, u, y = local(px.p, o, A).T
    px.base("#FBFAF5", 0.6)
    px.lay(px.on(0.0290 - u), BLUE, 0.6).lay(px.on(P.text(x, u - 0.0360, "OAK BOS", 0.0088, 0.0050, 0.34, 0.24)), "#FFFFFF", 0.6)
    for k in range(17):
        px.lay(px.on(np.maximum(np.abs(x + 0.0200 - k * 0.0025) - 0.0003 - 0.0005 * ((k * 7) % 3), np.abs(u - 0.0185) - 0.0060)), INK, 0.6)


def paint_tag(px, c, o=None, A=None, **_):
    x, u, y = local(px.p, o, A).T
    px.base("#FBFAF5", 0.6)
    px.lay((u > 0.0372) * 1.0, "#FBFAF5", 0.6)
    px.lay(px.on(P.text(x, u - 0.0195, "BOS", 0.0160, 0.0090, 0.34, 0.24)), INK, 0.6)
    px.lay(px.on(np.maximum(np.abs(u + 0.0010) - 0.0040, np.abs(x) - 0.0150)), "#E2503F", 0.6)
    for k in range(13):
        px.lay(px.on(np.maximum(np.abs(u + 0.0110 + k * 0.0017) - 0.0002 - 0.0004 * ((k * 5) % 3 == 0), np.abs(x) - 0.0140)), INK, 0.6)


def paint_tote(px, c, o=None, A=None, **_):
    x, u, y = local(px.p, o, A).T
    n = px.n @ np.asarray(A).T
    P.cloth(px, c, CANVAS, 0.90, "plain", 0.0030, 0.00035, 0.10, 0.06, 0.03)
    px.lay(np.clip(1 - px.ao, 0, 1) * 0.45, "#8E7B52")
    px.groove(np.where(u < 0.165, u - 0.160, 1), 0.0022, 0.0006, 0.25).stitches(u - 0.163, x + y, color="#FBF5E4")
    edge = np.maximum(np.abs(n[:, 0]), 0) > 0.72
    px.lay(px.on(np.where(edge, 0, 1) * 1.0 + 0.3) * 0, CANVAS)
    out = (n[:, 2] > 0.35) & (y > 0.06)
    # Our own print: the sun goes down over the bay.
    r, a = np.hypot(x, u - 0.006), np.arctan2(x, u - 0.006)
    i = np.round(a / (np.pi / 10))
    k = (a - i * np.pi / 10) * r
    sun = np.maximum(np.minimum(r - 0.060, np.maximum(np.abs(k) - 0.0046 * np.clip((0.150 - r) / 0.076, 0, 1), np.maximum(0.073 - r, r - np.where(i % 2 == 0, 0.112, 0.097)))), 0.006 - u)
    px.lay(px.on(np.where(out, sun, 1)), GOLD, 0.85)
    px.lay(px.on(np.where(out, np.maximum(r - 0.060, 0.006 - u), 1)) * smoothstep(0.035, 0.008, u) * 0.75, "#E4702A")
    for b, l, tone in ((-0.010, 0.128, BLUE), (-0.034, 0.112, BLUE), (-0.058, 0.090, "#8FB0D6")):
        px.lay(px.on(np.where(out, np.maximum(np.abs(u - b - 0.0055 * np.sin(x * 2 * np.pi / 0.056 + b * 60)) - 0.0050, np.abs(x) - l), 1)), tone, 0.85)
    px.lay(px.on(np.where(out, P.text(x, u + 0.100, "TELL ME A STORY", 0.0215, 0.0128, 0.34, 0.24), 1)), INK, 0.85)
    for s in (1, -1):                                                                          # where the strap is sewn on
        d = np.where(n[:, 2] > 0.35, rect(x - s * 0.150, u - 0.150, 0.0185, 0.024, 0.002), 1)
        px.lay(px.on(d), "#F6EFDC", lift=0.0012).stitches(d + 0.0035, x + u, color=BLUE)
    px.lay(smoothstep(0.35, 0.10, px.ao) * 0.6, "#5A4A2C")


def paint_books(px, c, frames=(), **_):
    px.base("#FFFFFF", 0.45)
    d = np.stack([np.max(np.abs(local(px.p, o, A)) - np.asarray(h), axis=1) for o, A, h in frames])
    k = d.argmin(0)
    cover = ("#D9483B", "#F2B93B", "#2C8C92", "#22344F")
    for i, (o, A, h) in enumerate(frames):
        m = k == i
        x, u, y = local(px.p, o, A).T
        w, t, b = h
        px.lay(m * 1.0, cover[i], 0.40)
        n = px.n @ np.asarray(A).T
        px.lay((m & (n[:, 1] > 0.7) & (np.abs(y) < b - 0.0022)) * 1.0, "#F7F1E2", 0.85)
        px.lay((m & (np.abs(n[:, 0]) > 0.7) & (np.abs(y) < b - 0.0022) & (x * (1 if i % 2 else -1) > 0)) * 1.0, "#F7F1E2", 0.85)
        f = m & (np.abs(n[:, 2]) > 0.7)
        q = t - u
        if i == 0:                                                                             # a moon and a hill
            px.lay(px.on(np.where(f, np.maximum(np.hypot(x - 0.010, q - 0.040) - 0.020, 0.020 - np.hypot(x - 0.021, q - 0.034)), 1)), "#FFE9A8", 0.4)
            for a, b2, r in ((-0.030, 0.022, 0.0022), (-0.042, 0.048, 0.0016), (0.040, 0.018, 0.0018), (0.036, 0.060, 0.0015)):
                px.lay(px.on(np.where(f, np.hypot(x - a, q - b2) - r, 1)), "#FFFFFF", 0.4)
        elif i == 1:                                                                           # a whale
            body = np.minimum(np.maximum(np.hypot(x / 1.5, q - 0.052) - 0.022, 0.044 - q), np.hypot(x - 0.040, q - 0.036) - 0.008)
            px.lay(px.on(np.where(f, body, 1)), "#2F62A8", 0.4).lay(px.on(np.where(f, np.hypot(x + 0.018, q - 0.052) - 0.0020, 1)), "#FFFFFF", 0.4)
            px.lay(px.on(np.where(f, P.strokes(x, q, [[(-0.008, 0.038), (-0.008, 0.026)], [(-0.008, 0.026), (-0.016, 0.019)], [(-0.008, 0.026), (0.0, 0.019)]], 0.0018, False), 1)), "#FFFFFF", 0.4)
        elif i == 2:                                                                           # stripes and a star
            px.lay(px.on(np.where(f, np.abs((q / 0.020) % 1 - 0.5) * 0.020 - 0.0034, 1)), "#F6F0E0", 0.4)
        else:                                                                                  # the notebook
            px.lay(px.on(np.where(f, rect(x, q - 0.034, 0.028, 0.013, 0.002), 1)), "#F6F0E0", 0.6).lay(px.on(np.where(f, P.text(x, 0.034 - q, "IDEAS", 0.0095, 0.0066, 0.34, 0.24), 1)), INK, 0.6)
            px.lay(px.on(np.where(f, np.abs(x - 0.041) - 0.0025, 1)), GOLD, 0.5)
    px.edges("#FFFFFF", 0.25)


def paint_pencils(px, c, o=None, A=None, **_):
    x, u, y = local(px.p, o, A).T
    k = np.where(y < 0.0515, 0, np.where(y < 0.064, 1, 2))
    px.base(GOLD, 0.4)
    px.lay((k == 1) * 1.0, "#D9483B", 0.4).lay((k == 2) * 1.0, "#5FA8D8", 0.4)
    l = np.array([0.105, 0.088, 0.098])[k]
    px.lay((u > 0.150 + l * 0.985 - 0.0125) * 1.0, "#EBCFA0", 0.8).lay((u > 0.150 + l * 0.985 - 0.0040) * 1.0, "#2B2622", 0.5)


def paint_flop(px, c, o=None, A=None, **_):
    x, u, y = local(px.p, o, A).T
    edge = cone(np.stack([np.abs(x), u, 0 * u], 1).astype(np.float32), V(0, -0.078, 0), V(0.002, 0.060, 0), 0.031, 0.0385)
    px.base("#F6C945", 0.7)
    px.lay((y < 0.0045) * 1.0, "#E4572E", 0.7).lay(px.on(np.abs(y + 0.0005) - 0.0014) * (edge > -0.004), "#F6F0E0", 0.7)
    top = (y > 0.0050) & (y < 0.0085)
    px.lay(px.on(np.where(top, np.abs(edge + 0.0070) - 0.0010, 1)), "#E4572E", 0.7)
    px.lay((y > 0.0092) * 1.0, BLUE, 0.45)
    px.h -= 0.0006 * (y < -0.004) * (np.sin(u * 2 * np.pi / 0.008) > 0)


def paint_sling(px, c, **o):
    P.cloth(px, c, "#F3EBD6", 0.88, "twill", 0.0030, 0.0004, 0.12, 0.05, 0.03)
    v = np.abs(px.uv[:, 0])
    px.lay(px.on(np.abs(v - 0.0068) - 0.0026), BLUE, 0.85).stitches(v - 0.0148, px.uv[:, 1], color="#C4AE80")
    px.lay(np.clip(1 - px.ao, 0, 1) * 0.35, "#8E7B52")


def paint_bracelet(px, c, **o):
    v, s = px.uv.T
    k = np.floor((s + np.abs(v) * 0.9) / 0.0062).astype(int) % 4
    px.base("#FFFFFF", 0.85)
    px.col[:] = np.stack([lin(t) for t in (GOLD, "#D9483B", CREAM, "#2C8C92")])[k]
