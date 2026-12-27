"""Loot containers: move-in bins, lockers, the vending machine and the supply crate.

The origin is on the floor under the centre of the footprint, the back is at +Z and they are used from -Z. Collision is
one box per solid thing. Contents are only modelled where the container is open.
"""
import math

import numpy as np

import items_kit as kit
from items_kit import BACK, DOWN, FWD, LEFT, RIGHT, UP, bend, circle, curve, outline, rect, ring3, unit, vec
from items_weapons import inside_out, puck

METAL, WOOD, FABRIC, PLASTIC = 2, 3, 10, 14  # HFCore.SurfaceTag


def up_facing(q):
    """Makes a surface look upwards."""
    if len(q.N) and q.N[:, 1].sum() < 0:
        q.N = -q.N
        q.orient()
    return q


def drape(m, path, width, mat, n=(14, 18), wave=0.006, folds=3.0, at=0.0, taper=0.0, to=9, face=(0, 1, -1)):
    """Cloth hanging along a path of (z, y) points, centred on x = at."""
    p = curve(path, 5) if m.lod == 0 else curve(path, 3)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    d = np.gradient(p, axis=0)
    nn = np.stack([-d[:, 1], d[:, 0]], 1) / np.linalg.norm(d, axis=1)[:, None]

    def fn(u, v):
        q = v * s[-1]
        z, y = np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])
        a, b = np.interp(q, s, nn[:, 0]), np.interp(q, s, nn[:, 1])
        w = wave * (np.sin(u * 6.283 * folds + 0.8 + 2.0 * v) + 0.5 * np.sin(u * 6.283 * folds * 1.7 + 2.1)) * np.clip(q / 0.08, 0, 1)
        return np.stack([at + (u - 0.5) * width * (1 - taper * v), y + b * w, z + a * w], -1)
    q = m.surface(fn, *n, mat, to=to, flip=False)
    if len(q.P) and (q.N @ np.asarray(face, float)).sum() < 0:
        q.N = -q.N
        q.orient()
    return q.uv01(width, s[-1])


# ---------------------------------------------------------------- move-in bin

BW, BD, BY0, BY1 = 0.880, 0.580, 0.175, 0.690


def tub(m, rim=True):
    """Red tub with a rolled rim on a steel frame with casters."""
    m.loft([(rect(0.750, 0.450), (0, BY0, 0), RIGHT, FWD), (rect(BW - 0.012, BD - 0.012), (0, BY1, 0), RIGHT, FWD)], "plastic_red", r=0.055, k=4, cap=(1, 0), b=(0.014, 0))
    if rim:
        o = outline(rect(BW, BD), 0.060, 5 if m.lod == 0 else 2).P[:-1]
        m.sweep(np.stack([o[:, 0], np.full(len(o), BY1), -o[:, 1]], 1), None, "plastic_red", closed=True, prof=outline(rect(0.030, 0.030), 0.010, 2), up=UP)
    inside_out(m.loft([(rect(0.780, 0.480), (0, BY0 + 0.20, 0), RIGHT, FWD), (rect(BW - 0.030, BD - 0.030), (0, BY1, 0), RIGHT, FWD)], "plastic_red", r=0.050, k=3, cap=(0, 0)))
    if m.lod < 2:
        t = 0.155  # swage below the lettering
        w, d = 0.750 + (BW - 0.762) * t, 0.450 + (BD - 0.462) * t
        q = outline(rect(w + 0.004, d + 0.004), 0.056, 4 if m.lod == 0 else 2).P[:-1]
        m.sweep(np.stack([q[:, 0], np.full(len(q), BY0 + (BY1 - BY0) * t), -q[:, 1]], 1), 0.0070, "plastic_red", 6, closed=True, to=0)
    # Lettering lies on the leaning walls.
    k = (BD - 0.462) / 2 / (BY1 - BY0)
    kx = (BW - 0.762) / 2 / (BY1 - BY0)
    for s, n, u in ((-1, FWD, UP), (1, BACK, UP)):
        at = lambda y: (0, y, s * (0.225 + k * (y - BY0)))
        up, nn = unit((0, 1, s * k)), unit((0, -k, s))
        m.decal("s_movein", at(0.470), nn, up, 0.600, to=1, lift=0.0010), m.decal("s_lobby", at(0.355), nn, up, 0.330, to=0, lift=0.0010)
    for s in (1, -1):
        at = lambda y: (s * (0.375 + kx * (y - BY0)), y, 0)
        m.decal("s_26", at(0.450), unit((s, -kx, 0)), unit((s * kx, 1, 0)), 0.190, to=1, lift=0.0010)
    # Frame, casters and the push bar with taped grips.
    f = [vec(x, BY0 - 0.012, z) for x, z in ((-0.360, -0.210), (0.360, -0.210), (0.360, 0.210), (-0.360, 0.210))]
    m.sweep(bend(f + [f[0]], 0.03, 3)[:-1], 0.0125, "metal_black", 8, closed=True, to=1)
    for x in (-0.310, 0.310):
        for z in (-0.165, 0.165):
            m.lathe([(-0.016, 0), (-0.016, 0.050), (-0.013, 0.056, 0.003), (0.013, 0.056, 0.003), (0.016, 0.050), (0.016, 0)], (x, 0.056, z), RIGHT, "rubber_black", 18)
            m.lathe([(-0.0175, 0), (-0.0175, 0.020, 0.002), (0.0175, 0.020, 0.002), (0.0175, 0)], (x, 0.056, z), RIGHT, "metal_galvanized", 10, to=0)
            for s in (1, -1):
                m.extrude([(-z - 0.013, 0.048), (-z + 0.013, 0.048), (-z + 0.022, 0.140), (-z - 0.022, 0.140)], x + s * 0.021 - 0.0018, x + s * 0.021 + 0.0018, "metal_galvanized", r=0.006, k=2, b=0, to=1)
            m.box((0.064, 0.006, 0.064), (x, 0.143, z), "metal_galvanized", r=0.004, b=0.001, to=1)
            m.lathe([(0.140, 0.018), (0.158, 0.018)], (x, 0, z), UP, "metal_black", 10, to=0)
    p = bend([(0.395, 0.590, -0.190), (0.445, 0.930, -0.190), (0.445, 0.930, 0.190), (0.395, 0.590, 0.190)], 0.05, 4)
    m.sweep(p, 0.0120, "metal_black", 10)
    c = circle(0, 0, 0.0145, 12)
    m.wrap(c, (0.445, 0.930, -0.135), (0.445, 0.930, 0.135), RIGHT, UP, "prop_tape_white", r=0, band=0.022, tilt=0.4, caps=(1, 1), to=1)
    m.solid((0, 0.360, 0), (BW + 0.02, 0.720, BD + 0.02), PLASTIC)


def lumps(x, z):
    """Things that push the blanket up."""
    return 0.085 * np.exp(-((x + 0.20) ** 2 + (z - 0.05) ** 2) / 0.020) + 0.060 * np.exp(-((x - 0.17) ** 2 + (z + 0.06) ** 2) / 0.030) - 0.020 * np.cos(x * 9)


def bin_closed(m):
    """Full bin under a quilted moving blanket and two straps."""
    tub(m, rim=m.lod < 2)
    y = BY1 - 0.120
    quilt = lambda x, z: lumps(x, z) + (0.0055 * (np.abs(np.sin((x + z) * 34)) + np.abs(np.sin((x - z) * 34))) - 0.006 if m.lod == 0 else 0)
    top = m.pillow(BW + 0.076, BD + 0.076, 0.120 + 0.045, "fabric_navy", (0, y, 0), n=30, p=12, corner=0.07, bump=quilt, low=0)
    q = m.parts[-1]
    if m.lod < 2:  # the hem hangs in folds
        def hang(P):
            t = np.clip((y + 0.105 - P[:, 1]) / 0.105, 0, 1)
            a = np.arctan2(P[:, 2] / BD, P[:, 0] / BW)
            r = 1 + 0.018 * t * np.sin(a * 22) + 0.010 * t
            return np.stack([P[:, 0] * r, P[:, 1] - 0.016 * t * np.sin(a * 5 + 1), P[:, 2] * r], 1)
        q.warp(hang)
    for x in (-0.250, 0.250):
        # Over the blanket, down its hem and back under it to a hook on the tub.
        zs = np.concatenate([[-0.290, -0.341, -0.341], np.linspace(-0.305, 0.305, 16 if m.lod == 0 else 6), [0.341, 0.341, 0.290]])
        h = [float(top(x, np.clip(z, -0.31, 0.31))) + 0.004 for z in zs]
        h[0], h[1], h[2] = h[-1], h[-2], h[-3] = BY1 - 0.150, BY1 - 0.122, BY1 + 0.005
        P = np.stack([np.full(len(zs), x), h, zs], 1)
        ctr = vec(x, 0.45, 0)
        m.sweep(P, None, "prop_tape_red", prof=outline(rect(0.034, 0.0030)), up=np.array([unit(p - ctr) for p in P]), to=9)
        m.box((0.048, 0.052, 0.012), (x, BY1 - 0.055, -0.344), "metal_galvanized", r=0.004, to=1)
    m.print_on("tape_note", top, 0.0, -0.170, 0.230, mat="prop_items", to=1, lift=0.0110, n=(10, 3), turn=6)
    m.solid((0, 0.780, 0), (BW, 0.120, BD), FABRIC)


def bag(m, name, at, h=0.170, w=None, tilt=(0, 0, 0), n=6):
    """Sealed snack bag, puffed up in the middle. Its front looks to -Z."""
    w = w or h * 0.72

    def fn(s):
        def f(u, v):
            a, b = 2 * u - 1, 2 * v - 1
            e = np.clip(1 - np.abs(a) ** 2.6, 0, 1) * np.clip(1 - np.abs(b) ** 4, 0, 1)
            return np.stack([-(u - 0.5) * w * s * (1 - 0.05 * np.cos(b * 1.5)), (0.5 - v) * h, -s * (0.0015 + 0.105 * h * 1.6 * e ** 0.7)], -1)
        return f
    g = m.mark()
    for s in (1, -1):
        q = m.surface(fn(s), n, n + 2, "prop_items_gloss", flip=False)
        if (q.N[:, 2].sum() < 0) != (s > 0):
            q.N = -q.N
            q.orient()
        q.rect(name)
    x, y, z = tilt
    m.group(g).rot("x", x).rot("y", y).rot("z", z).move(*at)


def bin_open(m):
    """The blanket is thrown back: pillow, rug, lamp, books, cactus, stick and snacks."""
    tub(m)
    heap = lambda x, z: 0.030 * np.sin(x * 11 + 1) * np.cos(z * 13) + 0.010 * np.sin(x * 37 + z * 29)
    m.pillow(BW - 0.095, BD - 0.095, 0.085, "prop_cotton_grey", (0, 0.545, 0), n=14, p=8, corner=0.10, bump=heap, low=0)
    # Blanket over the back edge.
    q = drape(m, [(0.130, 0.640), (0.215, 0.700), (0.290, 0.728), (0.322, 0.690), (0.326, 0.560), (0.322, 0.360), (0.314, 0.352)], 0.740, "fabric_navy", (18, 26), 0.010, 3.4, -0.02, face=(0, 1, 1))
    m.add(q.lining())
    # Bed pillow leaning in the corner.
    g = m.mark()
    m.pillow(0.420, 0.290, 0.068, "prop_cotton_white", (0, 0, 0), n=12, p=2.6, corner=0.10, low=0.060, bump=lambda x, z: 0.006 * np.sin(x * 22) * np.cos(z * 25))
    m.group(g).rot("x", 52).rot("y", 14).move(-0.175, 0.745, 0.110)
    # Rolled rug and a poster tube.
    a, d = vec(0.330, 0.420, 0.120), unit((-0.30, 1, 0.16))
    for f0, f1 in ((0, 0.36), (0.36, 0.72)):
        m.lathe([(f0, 0.052), (f1, 0.052)], a, d, "prop_items", 18).rect("rug", flip=True)
    m.disc(a + d * 0.7205, d, 0.052, name="roll_red", n=18)
    m.lathe([(0.300, 0.0535), (0.300, 0.0560), (0.316, 0.0560), (0.316, 0.0535)], a, d, "prop_tape_white", 18, to=1)
    a, d = vec(0.180, 0.400, 0.170), unit((0.10, 1, 0.22))
    m.lathe([(0, 0.030), (0.680, 0.030)], a, d, "cardboard", 14, to=1)
    m.lathe([(0.665, 0.031), (0.690, 0.031, 0.002), (0.690, 0.022), (0.684, 0.021), (0.684, 0)], a, d, "plastic_white", 14, to=1)
    # Desk lamp with a warm bulb.
    p = bend([(-0.020, 0.560, 0.050), (0.020, 0.900, 0.060), (-0.110, 1.060, -0.020)], 0.02, 3)
    m.sweep(p, 0.0070, "metal_brushed", 8, to=1)
    c, d = vec(-0.125, 1.055, -0.030), unit((-0.55, -0.85, -0.45))
    m.lathe([(-0.034, 0), (-0.034, 0.024, 0.004), (0.006, 0.032), (0.085, 0.078, 0.002), (0.085, 0.074), (0.010, 0.029), (0.010, 0)], c, d, "plastic_red", 20)
    m.ball(0.026, c + d * 0.050, "prop_glow_warm", 12, to=1)
    # Books and a cactus.
    y = 0.625
    for i, (w, h, dd, mat, r) in enumerate(((0.190, 0.034, 0.140, "plastic_blue", 6), (0.175, 0.026, 0.130, "metal_red", -4), (0.165, 0.030, 0.120, "plastic_black", 11))):
        g = m.mark()
        m.box((w - 0.006, h - 0.006, dd - 0.004), (0.002, h / 2, 0.003), "paper_white", r=0, b=0, to=1)
        for yy in (0.0016, h - 0.0016):
            m.box((w, 0.0032, dd), (0, yy, 0), mat, r=0.001, b=0, to=9 if yy > 0.01 else 1)
        m.box((w, h, 0.004), (0, h / 2, -dd / 2), mat, r=0.001, b=0)
        m.group(g).rot("y", r).move(0.110, y, -0.140)
        y += h
    m.lathe([(0, 0.030), (0.055, 0.042), (0.062, 0.046, 0.002), (0.074, 0.046, 0.002), (0.074, 0.039), (0.066, 0.038), (0.066, 0)], (0.115, y, -0.140), UP, "plastic_white", 16, to=1)
    g = m.mark()
    k = m.ball(0.034, (0, 0, 0), "prop_items", 16, (1, 1.75, 1))
    if m.lod == 0:
        k.warp(lambda P: P * np.stack([1 + 0.09 * np.cos(8 * np.arctan2(P[:, 2], P[:, 0]))] * 3, 1) ** (1, 0, 1))
    k.rect("swatch_green")
    m.ball(0.013, (0.036, 0.018, 0), "prop_items", 8, (1, 1.5, 1), to=1).rect("swatch_green"), m.ball(0.009, (0, 0.060, 0), "prop_items", 8, to=1).rect("swatch_pink")
    m.group(g).move(0.115, y + 0.105, -0.140)
    # Taped stick, snacks, a hoodie sleeve over the edge and fairy lights on the rim.
    a, d = vec(-0.360, 0.330, -0.060), unit((0.04, 1, -0.10))
    s = unit(np.cross(d, RIGHT))
    m.loft([(rect(0.021, 0.030), a, RIGHT, s), (rect(0.021, 0.030), a + d * 0.86, RIGHT, s)], "metal_black", r=0.005, k=2, cap=(0, 1))
    m.loft([(rect(0.012, 0.062), a + d * 0.83 + s * 0.010, RIGHT, unit(d * 0.7 + s * 0.4)), (rect(0.010, 0.074), a + d * 0.97 - s * 0.120, RIGHT, unit(d + s * 0.35)), (rect(0.008, 0.066), a + d * 1.01 - s * 0.250, RIGHT, unit(d + s * 0.25))], "prop_tape_black", r=0.004, k=2)
    bag(m, "snack_4", (-0.080, 0.715, -0.170), 0.190, tilt=(24, 12, 9)), bag(m, "snack_7", (0.275, 0.700, -0.150), 0.180, tilt=(20, -18, -14)), bag(m, "snack_1", (-0.260, 0.705, -0.165), 0.175, tilt=(30, 20, -12))
    if m.lod < 2:
        o = outline(rect(BW + 0.002, BD + 0.002), 0.060, 5).P[:-1]
        u = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.vstack([o, o[:1]]), axis=0), axis=1))])
        t = np.linspace(0.02, 0.62, 44 if m.lod == 0 else 16) * u[-1]
        P = np.stack([np.interp(t, u, np.r_[o[:, 0], o[0, 0]]), BY1 + 0.018 + 0.010 * np.sin(t * 26), -np.interp(t, u, np.r_[o[:, 1], o[0, 1]])], 1)
        m.sweep(P, 0.0022, "plastic_black", 4, cap=False, to=0)
        for i in range(2, len(P) - 1, 4 if m.lod == 0 else 2):
            m.ball(0.0095, P[i] + (0, 0.009, 0), "prop_glow_warm", 7, (1, 1.35, 1))


# ---------------------------------------------------------------- locker

LW, LD, LH = 0.380, 0.450, 1.850


def locker_body(m, open_=False):
    t, y0 = 0.012, 0.070
    m.box((LW - 0.03, y0, LD - 0.05), (0, y0 / 2, 0.010), "plastic_black", r=0.004, b=0.002, axis="y")
    if open_ and m.lod < 2:
        for s in (1, -1):
            m.box((t, LH - y0, LD), (s * (LW - t) / 2, (LH + y0) / 2, 0), "metal_grey", r=0.002, b=0.002, axis="y")
        for y in (y0 + t / 2, LH - t / 2, 1.480):
            m.box((LW - 2 * t if y != LH - t / 2 else LW, t, LD - (0.040 if y == 1.480 else 0)), (0, y, 0.004 if y == 1.480 else 0), "metal_grey", r=0.002, b=0.002, axis="y")
        m.box((LW - 2 * t, LH - y0, 0.006), (0, (LH + y0) / 2, LD / 2 - 0.004), "metal_grey", r=0, b=0, axis="z")
    else:
        m.box((LW, LH - y0, LD - 0.020), (0, (LH + y0) / 2, 0.010), "metal_grey", r=0.004, b=0.003, axis="y")
    m.solid((0, LH / 2, 0), (LW, LH, LD), METAL)


def locker_door(m, inside=False):
    """Red door with louvres, a lift latch, a lock and stickers. It hinges at -X and faces -Z."""
    w, h, y0, z = LW - 0.012, LH - 0.094, 0.082, -LD / 2
    m.extrude(rect(w, h, 0, y0 + h / 2), -z - 0.018, -z, "metal_red", r=0.004, k=1, b=0.003, axis="z")
    m.extrude(rect(w - 0.050, h - 0.560, 0, y0 + h / 2), -z - 0.001, -z + 0.0035, "metal_red", r=0.012, k=2, b=0.0035, axis="z", to=1)
    for c in (y0 + 0.140, y0 + h - 0.140):
        for i in range(6 if m.lod == 0 else 0):
            y = c + (i - 2.5) * 0.030
            m.box((0.190, 0.0026, 0.020), (0, y, z - 0.004), "metal_red", r=0, b=0).rot("x", 40, (0, y, z - 0.004))
            m.box((0.186, 0.009, 0.0008), (0, y - 0.0075, z - 0.0002), "rubber_black", r=0, b=0)
        if m.lod == 1:
            m.box((0.190, 0.160, 0.001), (0, c, z - 0.0005), "rubber_black", r=0, b=0)
    x = 0.118
    m.box((0.056, 0.170, 0.006), (x, 1.020, z - 0.005), "metal_black", r=0.008, k=2, b=0.002, axis="z", to=1)
    m.extrude([(-z + 0.005, 1.062), (-z + 0.026, 1.052), (-z + 0.030, 1.000), (-z + 0.022, 0.985), (-z + 0.005, 0.995)], x - 0.013, x + 0.013, "chrome", r=0.004, k=2, b=0.002, axis="x")
    m.lathe([(0.007, 0.0215), (0.024, 0.0215, 0.002), (0.024, 0.0150), (0.030, 0.0140, 0.001), (0.030, 0)], (x, 0.918, z), FWD, "metal_black", 20, to=1)
    m.lathe([(0.0242, 0.0205), (0.0245, 0.0160)], (x, 0.918, z), FWD, "plastic_white", 20, to=0)
    m.sweep(bend([(x - 0.013, 0.930, z - 0.015), (x - 0.013, 0.964, z - 0.015), (x + 0.013, 0.964, z - 0.015), (x + 0.013, 0.930, z - 0.015)], 0.012, 3), 0.0032, "chrome", 6, to=0)
    m.decal("locker_plate", (0, 1.560, z - 0.0040), FWD, UP, 0.105, mat="prop_items", to=1)
    m.decal("sticker_flake", (-0.070, 1.290, z - 0.0040), FWD, unit((0.2, 1, 0)), 0.085, to=1), m.decal("sticker_26", (0.035, 1.230, z - 0.0042), FWD, unit((-0.15, 1, 0)), 0.070, to=0)
    m.decal("sticker_man", (-0.090, 0.560, z - 0.0040), FWD, unit((-0.3, 1, 0)), 0.080, to=0), m.decal("tape_note", (-0.022, 1.425, z - 0.0042), FWD, unit((0.05, 1, 0)), 0.170, mat="prop_items", to=0)
    for y in (0.300, 0.960, 1.640):
        m.lathe([(y - 0.035, 0), (y - 0.035, 0.0060, 0.001), (y + 0.035, 0.0060, 0.001), (y + 0.035, 0)], (-LW / 2, 0, z + 0.004), UP, "metal_brushed", 8, to=0)
    if inside:
        q = z + 0.0185
        m.decal("poster", (-0.010, 1.230, q), BACK, unit((0.02, 1, 0)), 0.240, mat="prop_items", to=1)
        m.decal("photo", (0.070, 0.900, q), BACK, unit((0.12, 1, 0)), 0.110, mat="prop_items"), m.decal("photo", (-0.070, 0.850, q + 0.0003), BACK, unit((-0.10, 1, 0)), 0.110, mat="prop_items")
        m.decal("tape_note2", (0, 1.440, q), BACK, UP, 0.180, mat="prop_items")
        m.box((LW - 0.06, 0.018, 0.010), (0, 0.740, q + 0.004), "metal_grey", r=0.002, b=0.002, to=1)


def locker_closed(m):
    locker_body(m)
    locker_door(m)


def skate(m, x, z, turn):
    """Hockey skate from its side profile, toe to -Z."""
    g = m.mark()
    m.extrude([(-0.090, 0.075), (-0.098, 0.130), (-0.082, 0.245), (0.000, 0.262), (0.016, 0.190), (0.070, 0.140), (0.135, 0.118), (0.142, 0.085), (0.128, 0.072)], -0.036, 0.036, "leather_black", r=0.018, k=2, b=0.014, bk=2)
    m.extrude([(-0.078, 0.240), (-0.074, 0.272), (-0.010, 0.286), (-0.004, 0.256)], -0.026, 0.026, "plastic_white", r=0.008, k=2, b=0.006, to=1)
    m.extrude([(-0.082, 0.074), (0.120, 0.074), (0.108, 0.028), (0.080, 0.028), (0.052, 0.058), (-0.020, 0.058), (-0.046, 0.028), (-0.076, 0.028)], -0.011, 0.011, "plastic_white", r=0.004, k=1, b=0.003, to=1)
    m.extrude([(-0.100, 0.030), (0.118, 0.030), (0.138, 0.040), (0.140, 0.026), (0.118, 0.006), (-0.088, 0.004), (-0.106, 0.014)], -0.0018, 0.0018, "chrome", r=0.004, k=1, b=0)
    for i in range(5 if m.lod == 0 else 0):
        f, y = 0.012 + 0.018 * i - 0.008, 0.238 - 0.0245 * i
        m.rod((-0.020, y, -f - 0.012), (0.020, y - 0.004, -f - 0.012), 0.0028, "plastic_white", 5)
    m.group(g).rot("y", turn).move(x, 0.082, z)


def locker_open(m):
    """Door swung wide: helmet and pucks on the shelf, a jersey on its hook, skates and a stick below."""
    locker_body(m, True)
    g = m.mark()
    locker_door(m, True)
    m.group(g).rot("y", 112, (-LW / 2, 0, -LD / 2))
    if m.lod == 2:
        m.box((LW - 0.03, LH - 0.12, 0.004), (0, LH / 2 + 0.03, -LD / 2 + 0.012), "rubber_black", r=0, b=0, axis="z")
        m.box((0.26, 0.60, 0.02), (0.01, 1.08, -LD / 2 + 0.010), "prop_cotton_red", r=0, b=0, axis="z")
        return
    # Helmet.
    y = 1.486
    h = m.ball(0.112, (0.030, y + 0.004, 0.020), "metal_red", 20, (0.92, 1.12, 1.18), half=True)
    m.lathe([(0, 0.1040), (0.012, 0.1060, 0.003), (0.022, 0.1035)], (0, 0, 0), UP, "metal_black", 20, to=0).scale((0.95, 1, 1.20)).move(0.030, y, 0.020)
    m.lathe([(0.0, 0.040), (0.004, 0.036), (0.004, 0)], (0.030, y + 0.060, -0.090), unit((0, 0.55, -1)), "plastic_white", 14, to=0)
    for i in range(5 if m.lod == 0 else 0):  # cage
        x = 0.030 + (i - 2) * 0.030
        m.sweep(curve([(x, y + 0.055, -0.098 + abs(i - 2) * 0.012), (x, y + 0.030, -0.124 + abs(i - 2) * 0.014), (x, y + 0.002, -0.120 + abs(i - 2) * 0.014)], 3), 0.0018, "chrome", 4, cap=False)
    puck(m, (-0.120, y + 0.014, -0.100), n=18, k=1, to=1), puck(m, (-0.118, y + 0.040, -0.096), n=18, k=1, to=1)
    m.lathe([(0, 0.022), (0, 0.040, 0.002), (0.028, 0.040, 0.002), (0.028, 0.022), (0, 0.022)], (-0.120, y + 0.054, -0.098), UP, "prop_tape_white", 16, to=0)
    # Jersey.
    def jersey(u, v):
        x = (u - 0.5) * (0.215 + 0.085 * np.sin(np.clip(v * 3.2, 0, 1.57)))
        fold = 0.014 * np.sin(u * 17 + v * 1.5) * (0.35 + v) + 0.006 * np.sin(u * 39 + 1)
        return np.stack([x + 0.008, 1.395 - 0.045 * (np.abs(u - 0.5) * 2) ** 1.5 * (1 - v) - 0.620 * v - 0.012 * np.sin(u * 9) * v, -0.075 - 0.030 * np.sin(np.pi * u) + fold], -1)
    q = m.surface(jersey, 22, 12, "prop_cotton_red", flip=False)
    if q.N[:, 2].sum() > 0:
        q.N = -q.N
        q.orient()
    q.uv01(0.30, 0.62)

    def band(v0, v1, cell, u0=0.0, u1=1.0, n=22):
        b = m.surface(lambda u, v: jersey(u0 + (u1 - u0) * u, v0 + (v1 - v0) * v) - (0, 0, 0.0022), n, 3, "prop_items_decal" if cell[0] == "s" and cell[1] == "_" else "prop_items", flip=False, to=1)
        if b.N[:, 2].sum() > 0:
            b.N = -b.N
            b.orient()
        b.S[:, 0] = 1 - b.S[:, 0]
        b.rect(cell).props(occlude=False)
    band(0.72, 0.78, "swatch_white"), band(0.80, 0.86, "swatch_black"), band(0.88, 0.94, "swatch_white")
    band(0.22, 0.56, "s_26", 0.16, 0.84, 16)
    m.sweep(bend([(0.008, 1.392, -0.060), (0.008, 1.430, -0.060), (0.008, 1.440, 0.060)], 0.012, 3), 0.0045, "chrome", 6, to=0)
    m.sweep(curve([(-0.100, 1.352, -0.066), (0.008, 1.402, -0.062), (0.116, 1.352, -0.066)], 4), 0.0060, "wood_oak", 7, to=0)
    # Skates and a stick.
    skate(m, -0.060, -0.060, 8), skate(m, 0.055, -0.020, -6)
    a, b = vec(0.140, 0.090, 0.120), vec(0.165, 1.450, 0.190)
    d = unit(b - a)
    s = unit(np.cross(d, RIGHT))
    m.loft([(rect(0.021, 0.030), a, RIGHT, s), (rect(0.021, 0.030), b, RIGHT, s)], "wood_ply", r=0.005, k=1, cap=(0, 1), to=1)
    m.pillow(0.150, 0.110, 0.030, "prop_cotton_white", (-0.080, 0.084, 0.120), n=6, low=0, to=0)


# ---------------------------------------------------------------- vending machine

VW, VD, VH = 0.950, 0.820, 1.850


def vending(m):
    """Snack machine: lit header, shelves of invented snacks and drinks behind glass, keypad and a warm pickup bin."""
    z = -VD / 2
    m.solid((0, VH / 2, 0), (VW, VH, VD), METAL)
    m.box((VW - 0.06, 0.060, VD - 0.08), (0, 0.030, 0.010), "plastic_black", r=0.004, b=0.002, axis="y")
    win = (-0.180, 0.435, 0.560, 1.590)  # window in x and y, which sits left of the controls as seen from the front
    y0 = 0.060
    # Shell: back, sides and top as one box behind a front frame that is cut open for the window.
    if m.lod < 2:
        t = 0.025
        m.box((VW, VH - y0, 0.020), (0, (VH + y0) / 2, VD / 2 - 0.010), "metal_red", r=0.004, b=0.004, axis="z")
        for s in (1, -1):
            m.box((t, VH - y0, VD - 0.050), (s * (VW - t) / 2, (VH + y0) / 2, 0.015), "metal_red", r=0.004, b=0.004, axis="x")
        m.box((VW - 0.004, t, VD - 0.050), (0, VH - t / 2, 0.015), "metal_red", r=0.004, b=0.004, axis="y")
        m.extrude(rect(VW, VH - y0, 0, (VH + y0) / 2), -z - 0.045, -z, "metal_black", r=0.022, k=3, b=0.012, bk=2, axis="z", holes=[[(win[0], win[2]), (win[1], win[2]), (win[1], win[3]), (win[0], win[3])]])
        # Lit cabinet.
        zi = z + 0.420
        m.card((win[1] + 0.01, win[3] + 0.03, zi), (win[0] - 0.01, win[3] + 0.03, zi), (win[0] - 0.01, win[2] - 0.03, zi), (win[1] + 0.01, win[2] - 0.03, zi), "plastic_white")
        for x, s in ((win[0], 1), (win[1], -1)):
            a, b = (x - s * 0.004, win[3], z + 0.040), (x - s * 0.004, win[3], zi)
            m.card(b, a, (a[0], win[2], a[2]), (b[0], win[2], b[2]), "plastic_white", both=True)
        m.card((win[1], win[3] + 0.002, z + 0.040), (win[0], win[3] + 0.002, z + 0.040), (win[0], win[3] + 0.002, zi), (win[1], win[3] + 0.002, zi), "plastic_white", both=True)
        m.box((win[1] - win[0] - 0.060, 0.012, 0.030), ((win[0] + win[1]) / 2, win[3] - 0.008, z + 0.075), "light_panel", r=0, b=0)
        rows = 5
        for r in range(rows):
            y = win[2] + 0.010 + r * 0.205
            m.box((win[1] - win[0], 0.010, 0.330), ((win[0] + win[1]) / 2, y, z + 0.225), "metal_white", r=0, b=0)
            m.box((win[1] - win[0], 0.026, 0.004), ((win[0] + win[1]) / 2, y - 0.002, z + 0.058), "plastic_black", r=0, b=0, to=1)
            n = 7 if r == 0 else 5
            for i in range(n):
                x = win[1] - (win[1] - win[0]) * (i + 0.5) / n
                if r == 0:
                    for k in range(2 if m.lod == 0 else 1):
                        c = (x, y + 0.005, z + 0.105 + k * 0.080)
                        m.lathe([(0.004, 0.0270), (0.008, 0.0320), (0.112, 0.0320), (0.120, 0.0265)], c, UP, "prop_items_glow", 14 if k == 0 else 8, a0=0, a1=180, start=RIGHT).rect(f"drink_{(i * 3 + 1) % 4}", flip=True)
                        m.lathe([(0.119, 0.0268), (0.121, 0.0255), (0.121, 0)], c, UP, "metal_brushed", 10, to=0)
                else:
                    cell = f"snack_{(i + (r - 1) * 5) % 12}"
                    for k in range(3 if m.lod == 0 else 1):
                        if k == 0 and m.lod == 0:
                            def puff(u, v, x=x, y=y):
                                a, b = 2 * u - 1, 2 * v - 1
                                e = np.clip(1 - np.abs(a) ** 2.6, 0, 1) * np.clip(1 - np.abs(b) ** 4, 0, 1)
                                return np.stack([x - a * 0.0480, y + 0.008 + (1 - v) * 0.150, z + 0.098 - 0.020 * e ** 0.7 + 0.012 * (1 - v)], -1)
                            q = m.surface(puff, 5, 6, "prop_items_glow", flip=False)
                            if q.N[:, 2].sum() > 0:
                                q.N = -q.N
                                q.orient()
                            q.rect(cell)
                        else:
                            zz = z + 0.098 + k * 0.060
                            m.card((x + 0.048, y + 0.158, zz + 0.012), (x - 0.048, y + 0.158, zz + 0.012), (x - 0.048, y + 0.008, zz), (x + 0.048, y + 0.008, zz), "prop_items_glow", cell)
                if m.lod == 0:  # price tags
                    m.card((x + 0.017, y + 0.008, z + 0.0555), (x - 0.017, y + 0.008, z + 0.0555), (x - 0.017, y - 0.012, z + 0.0555), (x + 0.017, y - 0.012, z + 0.0555), "prop_items_glow", "swatch_yellow" if (i + r) % 4 == 0 else "swatch_white")
        m.extrude([(win[0] - 0.004, win[2] - 0.004), (win[1] + 0.004, win[2] - 0.004), (win[1] + 0.004, win[3] + 0.004), (win[0] - 0.004, win[3] + 0.004)], -z - 0.030, -z - 0.026, "glass_clear", b=0, axis="z", cap=(0, 1))
        # Cold light runs round the window.
        g = 0.006
        for a, b in (((win[0], win[2]), (win[1], win[2])), ((win[1], win[2]), (win[1], win[3])), ((win[1], win[3]), (win[0], win[3])), ((win[0], win[3]), (win[0], win[2]))):
            m.box((abs(a[0] - b[0]) + 0.020, abs(a[1] - b[1]) + 0.020 if a[0] == b[0] else 0.007, 0.006) if a[0] != b[0] else (0.007, abs(a[1] - b[1]) + 0.007, 0.006), ((a[0] + b[0]) / 2 + (0.0065 * np.sign(a[0] - 0.12) if a[0] == b[0] else 0), (a[1] + b[1]) / 2 + (0.0065 * np.sign(a[1] - 1.0) if a[1] == b[1] else 0), z - 0.001), "prop_glow_ice", r=0, b=0)
    else:
        m.box((VW, VH - y0, VD), (0, (VH + y0) / 2, 0), "metal_red", r=0, b=0, axis="y")
        m.box((VW - 0.01, VH - y0 - 0.01, 0.004), (0, (VH + y0) / 2, z - 0.001), "metal_black", r=0, b=0, axis="z")
        w, h = (win[1] - win[0]) / 4, (win[3] - win[2]) / 4
        for r in range(4):
            for i in range(4):
                x1, y1 = win[1] - i * w, win[2] + (r + 1) * h
                m.card((x1, y1, z - 0.004), (x1 - w, y1, z - 0.004), (x1 - w, y1 - h, z - 0.004), (x1, y1 - h, z - 0.004), "prop_items_glow", f"snack_{(i + r * 4) % 12}")
    # Header and side art.
    m.decal("vend_header", (0, 1.722, z - 0.0005), FWD, UP, 0.860, 0.200, mat="prop_items_lit", to=9, lift=0.004)
    for s in (1, -1):
        m.decal("vend_side", (s * VW / 2, 0.955, 0.010), RIGHT * s, UP, 0.560, 1.680, mat="prop_items", to=9, lift=0.0012)
    # Controls.
    x = -0.330
    m.box((0.200, 0.560, 0.008), (x, 1.230, z - 0.002), "metal_brushed", r=0.010, k=2, b=0.003, axis="z", to=1)
    m.decal("vend_keypad", (x, 1.330, z - 0.0062), FWD, UP, 0.150, mat="prop_items_lit", to=9), m.decal("vend_pay", (x, 1.120, z - 0.0062), FWD, UP, 0.110, mat="prop_items_lit", to=1)
    m.box((0.090, 0.012, 0.012), (x, 1.012, z - 0.008), "plastic_black", r=0.003, to=0), m.box((0.070, 0.0035, 0.004), (x, 1.012, z - 0.0145), "prop_glow_ice", r=0, b=0, to=0)
    m.decal("tape_note2", (x, 0.880, z - 0.0005), FWD, unit((0.04, 1, 0)), 0.150, mat="prop_items")
    # Pickup bin: a deep flap with a warm glow behind it.
    m.box((0.560, 0.200, 0.010), (0.1275, 0.330, z - 0.003), "metal_brushed", r=0.012, k=2, b=0.003, axis="z", to=1)
    m.box((0.500, 0.150, 0.016), (0.1275, 0.330, z - 0.006), "plastic_black", r=0.010, k=2, b=0.004, axis="z", to=1)
    m.box((0.470, 0.012, 0.006), (0.1275, 0.262, z - 0.014), "prop_glow_warm", r=0, b=0, to=1)
    m.decal("s_push", (0.1275, 0.340, z - 0.0144), FWD, UP, 0.150)
    for px in (-0.42, 0.42):
        m.box((0.050, 0.060, 0.050), (px, 0.030, z + 0.060), "rubber_black", r=0.006, to=0)


# ---------------------------------------------------------------- supply crate

CW, CD, CH = 1.040, 0.800, 0.780


def crate(m):
    """Black transit case with red corner guards, straps and a beacon."""
    y0 = 0.085
    m.box((CW - 0.030, CH - y0 - 0.150, CD - 0.030), (0, y0 + (CH - y0 - 0.150) / 2, 0), "plastic_black", r=0.020, k=2, b=0.010, axis="y")
    m.box((CW - 0.030, 0.142, CD - 0.030), (0, CH - 0.071, 0), "plastic_black", r=0.020, k=2, b=0.012, axis="y")
    m.box((CW - 0.044, 0.012, CD - 0.044), (0, CH - 0.147, 0), "metal_brushed", r=0.018, k=2, b=0, axis="y", to=1)
    # Moulded ribs on all sides.
    if m.lod < 2:
        for x in (-0.300, 0.300):
            for s in (1, -1):
                m.box((0.050, CH - y0 - 0.190, 0.016), (x, y0 + (CH - y0 - 0.150) / 2, s * (CD / 2 - 0.014)), "plastic_black", r=0.006, b=0.004, axis="z", to=0)
        for z in (-0.180, 0.180):
            for s in (1, -1):
                m.box((0.016, CH - y0 - 0.190, 0.050), (s * (CW / 2 - 0.014), y0 + (CH - y0 - 0.150) / 2, z), "plastic_black", r=0.006, b=0.004, axis="x", to=0)
    # Corner guards.
    for sx in (1, -1):
        for sz in (1, -1):
            for y, h in ((y0 + 0.060, 0.120), (CH - 0.055, 0.115)):
                m.box((0.130, h, 0.130), (sx * (CW / 2 - 0.064), y, sz * (CD / 2 - 0.064)), "metal_red", r=0.018, k=2, b=0.010, axis="y", to=9 if y > 0.4 else 1)
    # Skids with crushed-foam pads.
    for x in (-0.330, 0.330):
        m.box((0.110, 0.050, CD - 0.040), (x, 0.062, 0), "metal_black", r=0.006, b=0.004)
        m.box((0.130, 0.040, CD - 0.020), (x, 0.020, 0), "rubber_black", r=0.010, b=0.006, to=1)
    # Straps with buckles, latches, lettering.
    for x in (-0.215, 0.215):
        c = bend([(x, y0 - 0.004, -CD / 2 + 0.010), (x, CH + 0.003, -CD / 2 + 0.010), (x, CH + 0.003, CD / 2 - 0.010), (x, y0 - 0.004, CD / 2 - 0.010)], 0.02, 2)
        m.sweep(c, None, "prop_tape_red", prof=outline(rect(0.052, 0.005)), up=np.array([unit(p - vec(x, 0.42, 0)) for p in c]), to=9)
        m.box((0.070, 0.062, 0.016), (x, 0.520, -CD / 2 + 0.002), "metal_brushed", r=0.006, b=0.003, axis="z", to=1)
    for x in (-0.400, 0.0, 0.400):
        m.box((0.060, 0.075, 0.018), (x, CH - 0.150, -CD / 2 + 0.008), "metal_brushed", r=0.006, b=0.003, axis="z", to=1)
        m.box((0.034, 0.050, 0.012), (x, CH - 0.150, -CD / 2 - 0.004), "metal_red", r=0.004, b=0.002, axis="z", to=0)
    for s, n in ((-1, FWD), (1, BACK)):
        q = s * (CD / 2 - 0.0150)
        m.decal("s_supply", (0, 0.405, q), n, UP, 0.360, to=1), m.decal("s_rations", (0, 0.325, q), n, UP, 0.300, to=0), m.decal("i_snowflake", (0, 0.215, q), n, UP, 0.110, to=1)
        for x in (-0.400, 0.400):
            m.decal("i_arrow", (x, 0.330, q), n, UP, 0.075, to=0)
    for s in (1, -1):
        q = s * (CW / 2 - 0.0150)
        m.decal("s_supply", (q, 0.440, 0), RIGHT * s, UP, 0.300, to=1), m.decal("i_chevrons", (q, 0.330, 0), RIGHT * s, UP, 0.280, to=1)
        # Fold-down handles.
        m.box((0.006, 0.060, 0.180), (s * (CW / 2 - 0.013), 0.560, 0), "metal_black", r=0.006, b=0.002, axis="x", to=1)
        m.sweep(bend([(s * (CW / 2 - 0.010), 0.570, -0.062), (s * (CW / 2 + 0.012), 0.540, -0.062), (s * (CW / 2 + 0.012), 0.540, 0.062), (s * (CW / 2 - 0.010), 0.570, 0.062)], 0.012, 3), 0.0070, "metal_brushed", 7, to=0)
    m.print_on("s_supply", lambda x, z: np.full(np.shape(x), CH), 0, -0.130, 0.340, to=1, n=(1, 1), lift=0.0010)
    # Beacon.
    m.lathe([(CH - 0.002, 0.070), (CH + 0.018, 0.066, 0.004), (CH + 0.018, 0.048)], (0, 0, 0.180), UP, "metal_black", 20, to=1)
    m.lathe([(CH + 0.016, 0.046), (CH + 0.060, 0.044, 0.018), (CH + 0.078, 0.020), (CH + 0.080, 0)], (0, 0, 0.180), UP, "led_red", 18, k=3)
    for a in range(4 if m.lod == 0 else 0):
        t = math.radians(a * 90 + 45)
        d = vec(math.cos(t), 0, math.sin(t))
        m.sweep(bend([d * 0.060 + (0, CH + 0.014, 0.180), d * 0.058 + (0, CH + 0.070, 0.180), (0, CH + 0.094, 0.180)], 0.02, 3), 0.0035, "metal_black", 5, cap=False)
    m.socket("beacon", (0, CH + 0.060, 0.180), UP, BACK)
    m.solid((0, CH / 2, 0), (CW, CH, CD), PLASTIC)


def canopy(m, top, R, depth, gores=12, sag=0.10, lean=(0, 0)):
    """Round parachute with scalloped gores. Returns the points where the lines start."""
    rim = []
    for i in range(gores):
        a0, a1 = 2 * math.pi * i / gores, 2 * math.pi * (i + 1) / gores

        def fn(u, v):
            a = a0 + (a1 - a0) * u
            t = 0.10 + 0.90 * v                      # vent in the crown
            b = 1 + 0.055 * np.sin(np.pi * u) * np.sin(np.pi * t * 0.75)  # gores belly out between the lines
            r = R * np.sin(np.pi / 2 * t) ** 0.92 * b * (1 - 0.06 * np.clip(t - 0.85, 0, 1) / 0.15)
            y = top - depth * (1 - np.cos(np.pi / 2 * t)) + sag * np.sin(np.pi * u) * np.clip((t - 0.7) / 0.3, 0, 1) ** 2
            return np.stack([r * np.cos(a) + lean[0] * t, y, r * np.sin(a) + lean[1] * t], -1)
        up_facing(m.surface(fn, 4, 7, "prop_canopy_red" if i % 2 == 0 else "prop_canopy_white", flip=False)).uv01(R * 0.5, R * 1.4)
        rim.append(np.array(fn(np.array(0.0), np.array(1.0)), float))
    return rim


def supply_crate(m):
    """The case hanging from its small parachute."""
    crate(m)
    rim = canopy(m, 4.300, 1.550, 1.050)
    hub = vec(0, 1.900, 0)
    corners = [vec(sx * (CW / 2 - 0.040), CH - 0.010, sz * (CD / 2 - 0.040)) for sx, sz in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    for i, p in enumerate(rim):
        if m.lod < 2 or i % 3 == 0:
            m.rod(p, hub + unit(p - hub) * 0.05, (0.0060, 0.013, 0.032)[m.lod], "plastic_white", 4)
    for c in corners:
        d = unit(hub - c)
        m.sweep(np.array([c, c + d * 0.5, hub]), None, "prop_tape_red", prof=outline(rect(0.040, 0.006)), up=unit(np.cross(d, (d[2], 0, -d[0]))), to=9)
        m.box((0.050, 0.034, 0.050), c + (0, 0.014, 0), "metal_brushed", r=0.008, to=1)
    m.ball(0.052, hub, "metal_brushed", 12, to=1)
    m.socket("canopy", (0, 4.300, 0), UP, BACK)


def supply_crate_landed(m):
    """The same case on the ground, its parachute collapsed over the back edge."""
    crate(m)
    nu, nv = ((42, 34), (22, 18), (14, 12))[m.lod]
    # Down the back of the case and out over the ground, as (z, y).
    path = curve([(0.262, CH + 0.004), (0.310, CH + 0.034), (0.392, CH + 0.022), (0.446, CH - 0.080), (0.500, 0.420), (0.600, 0.150), (0.860, 0.050), (1.300, 0.040), (1.700, 0.012)], 6)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    d = np.gradient(path, axis=0)
    n = np.stack([-d[:, 1], d[:, 0]], 1) / np.linalg.norm(d, axis=1)[:, None]

    def cloth(u, v):
        a = 2 * u - 1
        q = v * s[-1] * (1 - 0.20 * a * a + 0.020 * np.abs(np.sin(np.pi * 8 * u)))  # round hem, scalloped between the seams
        z, y, nz, ny = (np.interp(q, s, k) for k in (path[:, 0], path[:, 1], n[:, 0], n[:, 1]))
        f = np.clip(q / 0.10, 0, 1)
        flat = np.clip((q - 0.95) / 0.35, 0, 1)
        w = 0.021 * (1.5 + np.sin(np.pi * 8 * u - 0.6) + 0.5 * np.sin(u * 61 + 3 * v))                       # gores between the seams
        w = w + flat * 0.030 * (1 + np.sin(q * 17 + 5 * a * a + 2.2 * np.sin(u * 9))) * np.sin(np.pi * np.clip(1.02 * v, 0, 1))  # crumpled on the ground
        w = w * np.clip((s[-1] * 1.02 - q) / 0.05, 0, 1)
        half = 0.50 + 0.72 * np.clip(q / s[-1], 0, 1) ** 1.3
        return np.stack([a * half + 0.05 * v, y + ny * w * f, z + nz * w * f], -1)
    q = m.surface(cloth, nu, nv, "prop_canopy_red", lod=False, flip=False)
    if (q.N @ vec(0, 1, 0.4)).sum() < 0:
        q.N = -q.N
        q.orient()
    q.uv01(1.7, s[-1])
    # White gores alternate with the red ones. grid() lists its triangles row by row, so the remainder is the column.
    k = (np.arange(len(q.T)) % nu) * 8 // nu % 2 == 1
    w = q.copy()
    w.mat, w.T = "prop_canopy_white", q.T[k]
    q.T = q.T[~k]
    m.add(w)
    for i in range(8 if m.lod == 0 else 0):  # lines run from the corner rings over the cloth
        e = -1 if i < 4 else 1
        u = 0.5 + e * (0.06 + 0.125 * (i % 4))
        t = np.linspace(0.12, 0.90 - 0.12 * (i % 2), 22)
        P = cloth(u + 0.018 * np.sin(t * 9 + i), t) + (0, 0.006, 0.003)
        m.sweep(np.vstack([[(e * (CW / 2 - 0.040), CH + 0.014, CD / 2 - 0.040)], P]), 0.0042, "plastic_white", 4, cap=False)
    for sx in (1, -1):
        for sz in (1, -1):
            m.box((0.050, 0.034, 0.050), (sx * (CW / 2 - 0.040), CH + 0.004, sz * (CD / 2 - 0.040)), "metal_brushed", r=0.008, to=1)


BIN = dict(distances=(8, 24, 145), reach=0.18, floor=0.0, grime=0.5)
CASE = dict(distances=(9, 28, 145), reach=0.18, floor=0.0, grime=0.45)
MODELS = {
    "bin_closed": (bin_closed, BIN), "bin_open": (bin_open, BIN), "locker_closed": (locker_closed, CASE), "locker_open": (locker_open, CASE), "vending": (vending, dict(CASE, grime=0.3)),
    "supply_crate": (supply_crate, dict(CASE, distances=(14, 60, 1e9))), "supply_crate_landed": (supply_crate_landed, dict(CASE, distances=(14, 60, 1e9))),
}
