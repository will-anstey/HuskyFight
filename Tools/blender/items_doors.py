"""Door leaves. The origin is on the hinge edge at floor level, the leaf runs towards +X and is centred on z = 0.

The game scales a leaf to its opening, swings it both ways and turns the second leaf of a pair round by 180 degrees, so
hardware sits on both faces and the glass doors are the same from either side. -Z is the side a door is walked in from.
<name>_broken is the same leaf after its glass has been smashed; its window is free in the collision boxes as well.
"""
import numpy as np

import items_kit as kit
from items_kit import BACK, DOWN, FWD, LEFT, RIGHT, UP, bend, outline, rect, unit, vec

W, H, H2, T = 0.95, 2.10, 2.30, 0.044   # leaf sizes in metres; H2 is door_glass_double
GAP = 0.008                             # clearance above the floor
F = T / 2
METAL, WOOD, GLASS = 2, 3, 4            # HFCore.SurfaceTag


def frame_rect(x0, x1, y0, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def leaf(m, h, mat, surface, hole=None, b=0.0022, free=False):
    """hole is a window as (x0, x1, y0, y1). With free, collision leaves it open."""
    m.extrude(frame_rect(0, W, GAP, h), -F, F, mat, r=0, b=b, holes=[frame_rect(*hole)] if hole else (), axis="z")
    if not free:
        return m.solid((W / 2, h / 2, 0), (W, h, T + 0.006), surface)
    x0, x1, y0, y1 = hole
    for a, b, c, d in ((0, x0, 0, h), (x1, W, 0, h), (x0, x1, 0, y0), (x0, x1, y1, h)):
        m.solid(((a + b) / 2, (c + d) / 2, 0), (b - a, d - c, T + 0.006), surface)


def shards(m, x0, x1, y0, y1, seed, t):
    """What stays of a broken pane: teeth along the frame, the longest in the corners. Broken edges are white."""
    g = np.random.default_rng(seed)
    size, e = min(1.0, (x1 - x0) / 0.55), 0.003
    sides = (((x0, y0), (1, 0), (0, 1), x1 - x0), ((x1, y0), (0, 1), (-1, 0), y1 - y0), ((x1, y1), (-1, 0), (0, -1), x1 - x0), ((x0, y1), (0, -1), (1, 0), y1 - y0))
    out = []
    for o, u, v, length in sides:
        o, u, v = np.array(o), np.array(u, float), np.array(v, float)
        at = lambda s, d: tuple(o + u * s + v * d)
        a, b = g.uniform(0.10, 0.27, 2) * size          # corner at the start of this side
        k = (a + b) / 2 * g.uniform(0.32, 0.72, 2)
        q = np.radians([g.uniform(20, 36), g.uniform(52, 72)])
        out.append((a * b, [at(-e, -e), at(a, -e)] + [at(r * np.cos(w), r * np.sin(w)) for r, w in zip(k, q)] + [at(-e, b)]))
        s = a + g.uniform(0.0, 0.05)
        while s < length - 0.12 * size:
            w = g.uniform(0.030, 0.150) * size
            w = min(w, length - 0.10 * size - s)
            if g.random() < 0.80 and w > 0.015:
                n = 1 if w < 0.06 else int(g.integers(1, 4))
                d = min(w * g.uniform(0.35, 1.0), 0.105 * size)
                tips = np.sort(g.uniform(0.12, 0.88, n))
                out.append((w * d / 2, [at(s, -e), at(s + w, -e)] + [at(s + w * tips[i], d * (1 if i == n // 2 else g.uniform(0.3, 0.75))) for i in range(n)[::-1]]))
            s += w + g.uniform(-0.002, 0.030)
    out.sort(key=lambda p: -p[0])
    for area, p in out[:(99, 26, 8)[m.lod]]:
        m.extrude(p, -t, t, "prop_clear", b=0.0034, edge="ice_frost", axis="z", crease=1)   # clear glass alone would not be seen


def hinges(m, ys, mat="metal_brushed"):
    """Barrels on both faces in line with the turning axis."""
    g = m.mark()
    for y in ys:
        m.lathe([(y - 0.052, 0), (y - 0.052, 0.0072, 0.001), (y - 0.018, 0.0072), (y - 0.018, 0.0064), (y - 0.0165, 0.0064), (y - 0.0165, 0.0072), (y + 0.0165, 0.0072), (y + 0.0165, 0.0064), (y + 0.018, 0.0064), (y + 0.018, 0.0072), (y + 0.052, 0.0072, 0.001), (y + 0.052, 0)], (0, 0, -F - 0.004), UP, mat, 10, to=0)
        m.box((0.030, 0.100, 0.0016), (0.016, y, -F - 0.0004), mat, r=0.0006, b=0, to=1)
    m.mirror(g, 2)


def lever(m, x, y, mat="metal_brushed"):
    """Lever handle on a plate with a lock cylinder, on both faces, and the latch in the edge."""
    g = m.mark()
    m.extrude(rect(0.046, 0.190, x, y - 0.030), F, F + 0.0075, mat, r=0.010, k=3, b=0.0022, axis="z", to=1)
    m.lathe([(F + 0.006, 0.0165), (F + 0.012, 0.0150, 0.002), (F + 0.012, 0)], (x, y, 0), FWD, mat, 16, to=0)
    m.sweep(bend([(x, y, -F), (x, y, -F - 0.047), (x - 0.128, y, -F - 0.047), (x - 0.128, y, -F - 0.030)], 0.016, 4), 0.0092, mat, 10)
    m.lathe([(F + 0.007, 0.0130), (F + 0.0125, 0.0125, 0.001), (F + 0.0125, 0)], (x, y - 0.080, 0), FWD, "brass", 14, to=0)
    m.box((0.0022, 0.010, 0.001), (x, y - 0.080, -F - 0.0127), "rubber_black", r=0, b=0, to=0)
    for dy in (0.052, -0.112):
        m.bolt((x, y + dy, -F - 0.0075), FWD, 0.0034, 0.0012, mat, socket=False, n=8)
    m.mirror(g, 2)
    m.box((0.0016, 0.180, 0.026), (W, y - 0.030, 0), mat, r=0.0006, b=0, to=0)
    m.box((0.010, 0.026, 0.014), (W + 0.002, y, 0), mat, r=0.002, to=0)


def closer(m, h, side=1, mat="metal_grey"):
    """Door closer near the hinge with its arm folded flat, on the inner face."""
    g, y, z = m.mark(), h - 0.082, -F - 0.022
    m.box((0.262, 0.056, 0.042), (0.178, y, z), mat, r=0.006, k=2, b=0.004, to=1)
    for x in (0.043, 0.313):
        m.box((0.010, 0.058, 0.044), (x, y, z), "plastic_black", r=0.004, to=0)
    m.lathe([(0.027, 0.013), (0.040, 0.013, 0.001), (0.040, 0)], (0.105, y, z), UP, mat, 12, to=0)
    a, b = vec(0.105, y + 0.0385, z), vec(0.385, y + 0.0385, z - 0.004)
    m.box((0.300, 0.006, 0.019), (a + b) / 2, mat, r=0.002, to=1)
    m.box((0.345, 0.005, 0.016), (0.214, y + 0.0445, z - 0.002), mat, r=0.002, to=0)
    m.lathe([(0.030, 0.0105), (0.050, 0.0105, 0.001), (0.050, 0)], (0.385, y, z - 0.003), UP, mat, 10, to=0)
    if side < 0:
        m.group(g).scale((1, 1, -1))


def plate(m, x0, x1, y0, y1, mat="metal_brushed", t=0.0014, screws=True, to=1):
    """Screwed-on plate on both faces."""
    g = m.mark()
    m.extrude(frame_rect(x0, x1, y0, y1), F - 0.0002, F + t, mat, r=0.004, k=1, b=t * 0.6, axis="z", to=to)
    if screws and m.lod == 0:
        n = max(2, round((x1 - x0) / 0.28))
        for i in range(n + 1):
            for y in (y0 + 0.014, y1 - 0.014):
                m.lathe([(0, 0.0036), (0.0008, 0.0030), (0.0008, 0)], (x0 + 0.014 + (x1 - x0 - 0.028) * i / n, y, -F - t), FWD, mat, 6)
    m.mirror(g, 2)


def pull(m, x, y0, y1, r=0.0135, out=0.052, mat="metal_brushed", both=True):
    """Tubular pull handle on stand-offs."""
    g = m.mark()
    m.lathe([(y0, 0), (y0, r, 0.002), (y1, r, 0.002), (y1, 0)], (x, 0, -F - out), UP, mat, 14)
    for y in (y0 + 0.055, y1 - 0.055):
        m.lathe([(F - 0.001, 0.0160), (F + 0.004, 0.0160, 0.001), (F + 0.004, 0.0085), (F + out - r * 0.7, 0.0085)], (x, y, 0), FWD, mat, 12, to=1)
    if both:
        m.mirror(g, 2)
    elif both is None:
        m.group(g).scale((1, 1, -1))


# ---------------------------------------------------------------- leaves

def door_wood(m):
    """Oak leaf with fine metal inlays, a kick plate, a lever and a closer."""
    leaf(m, H, "wood_oak", WOOD)
    x = 0.735
    g = m.mark()
    for y in (0.640, 1.060, 1.480, 1.900) if m.lod < 2 else ():
        m.box((x - 0.002, 0.0055, 0.0008), (x / 2, y, -F - 0.0002), "metal_brushed", r=0, b=0, to=1)
    m.box((0.0055, H - GAP - 0.262, 0.0008), (x, (H + GAP + 0.254) / 2, -F - 0.0002), "metal_brushed", r=0, b=0, to=1)
    m.mirror(g, 2)
    plate(m, 0.012, W - 0.012, 0.022, 0.262, to=9)
    hinges(m, (0.300, 1.050, 1.800))
    lever(m, 0.882, 1.020)
    closer(m, H)


def door_wood_glass(m, broken=False):
    """Oak leaf with a tall window beside the handle."""
    a = (0.520, 0.790, 0.700, 1.905)
    leaf(m, H, "wood_oak", WOOD, a, free=broken)
    g = m.mark()
    m.extrude(frame_rect(a[0] - 0.020, a[1] + 0.020, a[2] - 0.020, a[3] + 0.020), F - 0.001, F + 0.007, "metal_black", r=0.004, k=1, b=0.0022, axis="z", holes=[frame_rect(a[0] + 0.004, a[1] - 0.004, a[2] + 0.004, a[3] - 0.004)])
    m.mirror(g, 2)
    if broken:
        shards(m, *a, 5, 0.0035)
    else:
        m.extrude(frame_rect(*a), -0.0035, 0.0035, "glass_clear", b=0, axis="z")
    plate(m, 0.012, W - 0.012, 0.022, 0.262, to=9)
    hinges(m, (0.300, 1.050, 1.800))
    lever(m, 0.882, 1.020)
    closer(m, H)


def door_metal(m):
    """Painted steel leaf: pressed panels, a louvre, a push bar inside and a pull handle outside."""
    leaf(m, H, "metal_grey", METAL, b=0.003)
    g = m.mark()
    for y0, y1 in ((1.180, 1.985), (0.640, 0.900)):
        m.extrude(frame_rect(0.105, W - 0.105, y0, y1), F - 0.001, F + 0.0045, "metal_grey", r=0.014, k=2, b=0.0045, axis="z", to=1)
    # Louvre.
    lo = (0.235, W - 0.235, 0.215, 0.520)
    m.extrude(frame_rect(lo[0] - 0.022, lo[1] + 0.022, lo[2] - 0.022, lo[3] + 0.022), F - 0.001, F + 0.007, "metal_grey", r=0.004, k=1, b=0.002, axis="z", holes=[frame_rect(*lo)] if m.lod == 0 else (), to=1)
    if m.lod == 0:
        m.extrude(frame_rect(*lo), F, F + 0.0006, "rubber_black", b=0, axis="z", cap=(0, 1))
        for i in range(10):
            m.box((lo[1] - lo[0], 0.0035, 0.020), (W / 2, lo[2] + 0.018 + i * 0.030, -F - 0.004), "metal_grey", r=0, b=0).rot("x", -38, (0, lo[2] + 0.018 + i * 0.030, -F - 0.004))
    m.box((W - 0.004, 0.030, 0.006), (W / 2, GAP + 0.016, -F - 0.002), "rubber_black", r=0.001, b=0.001, to=0)
    m.mirror(g, 2)
    hinges(m, (0.300, 1.050, 1.800))
    # Inside: push bar with a red pad.
    y = 1.020
    m.box((W - 0.110, 0.056, 0.020), (W / 2, y, -F - 0.010), "metal_brushed", r=0.003, k=1, b=0.002)
    m.box((0.600, 0.046, 0.034), (0.500, y, -F - 0.036), "metal_red", r=0.010, k=3, b=0.004)
    for x, s in ((0.115, 0.120), (0.862, 0.060)):
        m.box((s, 0.064, 0.050), (x, y, -F - 0.025), "metal_black", r=0.008, k=2, b=0.004, to=1)
    m.decal("s_push", (0.500, y, -F - 0.053), FWD, UP, 0.078, to=1)
    closer(m, H)
    # Outside: pull handle and lock.
    pull(m, 0.868, 0.900, 1.190, 0.0115, 0.050, both=None)
    m.lathe([(F, 0.026), (F + 0.004, 0.026, 0.001), (F + 0.004, 0.0125), (F + 0.010, 0.0125, 0.001), (F + 0.010, 0)], (0.868, 1.265, 0), BACK, "metal_brushed", 16, to=1)


def glazed(m, h, stile=0.064, top=0.088, bottom=0.205, bar=(0.760, 1.460), broken=False):
    """Aluminium frame around a clear pane, the same from both sides. broken leaves shards in the frame."""
    a = (stile, W - stile, GAP + bottom, h - top)
    leaf(m, h, "window_frame_dark", METAL if broken else GLASS, a, 0.003, broken)
    if broken:
        shards(m, *a, 8, 0.004)
    else:
        m.extrude(frame_rect(a[0] - 0.004, a[1] + 0.004, a[2] - 0.004, a[3] + 0.004), -0.004, 0.004, "glass_clear", b=0, axis="z")
    g = m.mark()
    m.extrude(frame_rect(*a), 0.004, 0.0125, "rubber_black", b=0, axis="z", holes=[frame_rect(a[0] + 0.007, a[1] - 0.007, a[2] + 0.007, a[3] - 0.007)], to=0)
    # Groove along the bottom rail, pivots at the hinge edge.
    m.box((W - 0.030, 0.004, 0.0010), (W / 2, GAP + bottom - 0.040, -F), "metal_brushed", r=0, b=0, to=1)
    for y in (GAP + 0.030, h - 0.032):
        m.box((0.090, 0.040, 0.006), (0.048, y, -F - 0.002), "metal_brushed", r=0.003, b=0.0015, to=0)
    m.lathe([(F, 0.0150), (F + 0.003, 0.0150, 0.001), (F + 0.003, 0.0105), (F + 0.007, 0.0105, 0.001), (F + 0.007, 0)], (W - stile - 0.030, GAP + 0.100, 0), FWD, "metal_brushed", 14, to=0)
    m.mirror(g, 2)
    pull(m, W - 0.056, *bar)
    for n, z in ((FWD, -1), (BACK, 1)):
        # A band of snowflakes keeps people from walking into the pane.
        for i in range(6 if m.lod == 0 and not broken else 0):
            m.decal("i_snowflake", (a[0] + (a[1] - a[0]) * (i + 0.5) / 6, 1.420 + 0.012 * (-1) ** i, z * 0.0040), n, UP, 0.040)
        m.decal("s_push", (W - stile / 2, bar[1] + 0.080, z * F), n, UP, 0.046, to=0)


def door_glass(m, broken=False):
    glazed(m, H, broken=broken)


def door_glass_double(m, broken=False):
    glazed(m, H2, bar=(0.700, 1.600), broken=broken)


DOOR = dict(distances=(9, 30, 145), reach=0.10, grime=0.30)
MODELS = {n: (f, DOOR) for n, f in (("door_wood", door_wood), ("door_wood_glass", door_wood_glass), ("door_metal", door_metal), ("door_glass", door_glass), ("door_glass_double", door_glass_double))}
MODELS |= {f"{f.__name__}_broken": (lambda m, f=f: f(m, True), DOOR) for f in (door_wood_glass, door_glass, door_glass_double)}
