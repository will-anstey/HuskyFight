"""The eight gadgets. Side profiles are (f, y) with f towards the muzzle; the origin is the centre of the right-hand grip.

Shared language: black side plates bolted over a core, T-slot rail as the backbone, red printed brackets, brushed metal
where things get cold, frosted tanks, hockey tape wherever a hand goes, stencilled names.
"""
import math

import numpy as np

import items_kit as kit
from items_kit import BACK, DOWN, FWD, LEFT, RIGHT, UP, Part, arc, bend, bez, circle, curve, grid, outline, rect, ring3, slot, unit, vec


# ---------------------------------------------------------------- shared details

def both(m, name, f, y, x, w, h=None, up=UP, **k):
    """The same decal on the right and on the left side."""
    m.decal(name, (x, y, -f), RIGHT, up, w, h, **k)
    m.decal(name, (-x, y, -f), LEFT, up, w, h, **k)


def sides(m, pts, x0, x1, mat="metal_black", r=0.004, b=0.0012, holes=(), bolts=(), edge="metal_brushed", **k):
    """A pair of side plates with bare-metal rims and bolts at (f, y)."""
    m.extrude(pts, x0, x1, mat, r=r, b=b, holes=holes, edge=edge, **k)
    m.extrude(pts, -x1, -x0, mat, r=r, b=b, holes=holes, edge=edge, **k)
    for f, y in bolts:
        m.bolt((x1, y, -f), RIGHT, 0.0036, 0.0032)
        m.bolt((-x1, y, -f), LEFT, 0.0036, 0.0032)


def vents(m, holes, box, x_back, x_front, mat="prop_glow_ice"):
    """Cold glow behind side plates. Far LODs paint the slots on the plate instead of cutting them."""
    if m.lod == 0:
        shapes, x = [box], x_back
    elif m.lod == 1:
        shapes, x = holes, x_front + 0.0006
    else:
        return
    for h in shapes:
        for s in (1, -1):
            m.extrude(h, s * x - 0.0004, s * x, mat, b=0, cap=(s < 0, s > 0)).props(occlude=False)


def fins(m, f0, f1, count, s0, s1, y, mat="metal_brushed", t=0.003, r=0.010, rods=0.0185, core=0.017):
    """Stack of square cooling plates on a frosted glowing tube, held by four threaded rods."""
    n = count if m.lod == 0 else (max(4, round(count * 0.55)) if m.lod == 1 else 3)
    for i in range(n):
        f = f0 + (f1 - f0) * i / (n - 1)
        s = s0 + (s1 - s0) * i / (n - 1)
        h = t / 2 * (1, 1.8, 5)[m.lod]
        m.extrude(rect(s, s, 0, y), f - h, f + h, mat, r=r, k=1, b=0.0007, axis="z")
    m.lathe([(f0, core), (f1, core)], (0, y, 0), FWD, "prop_frost", 14).uv01(1, 1)
    for x in (-rods, rods):
        for v in (-rods, rods):
            m.rod((x, y + v, -f0 + 0.006), (x, y + v, -f1 - 0.007), 0.0024, "metal_brushed", 5, to=0)
            m.nut((x, y + v, -f1 - t / 2), FWD, 0.0048, 0.0036)


def reflex(m, f, y, w=0.040, h=0.036):
    """Reflex sight cut from acrylic: a frame, a clear pane and a red dot."""
    m.box((0.026, 0.008, 0.046), (0, y + 0.004, -f), "metal_black", r=0.002, to=1)
    c = y + 0.008 + h / 2
    hole = outline(rect(w - 0.010, h - 0.010, 0, c), 0.006, 2).P[:-1]
    m.extrude(rect(w, h, 0, c), f - 0.004, f + 0.004, "metal_black", r=0.009, k=2, b=0.001, holes=[hole], axis="z")
    if m.lod == 0:
        m.extrude(rect(w - 0.009, h - 0.009, 0, c), f - 0.0005, f + 0.0005, "prop_clear", r=0.006, k=1, b=0, axis="z")
        m.extrude(circle(0, c, 0.0014, 6), f - 0.0012, f - 0.0010, "led_red", b=0, axis="z", crease=80, cap=(1, 0))
        m.cyl(0.004, -0.004, 0.004, "plastic_red", n=8, b=0.0008).rot("y", 90).move(w / 2 - 0.004, y + 0.006, -f - 0.012)
    m.socket("sight", (0, c, -f + 0.004))


def valve(m, at, dir, r=0.013, mat="plastic_red"):
    """Small hand wheel."""
    if m.lod:
        return
    d = unit(dir)
    at = np.asarray(at, float)
    c = at + d * 0.010
    m.rod(at, c, 0.0035, "brass", 6)
    m.sweep(ring3(c, r, d, 14), 0.0026, mat, 5, closed=True)
    for q in ring3(c, r, d, 3):
        m.rod(c, q, 0.0018, mat, 4)
    m.lathe([(-0.003, 0.0045), (0.003, 0.0045, 0.001), (0.003, 0)], c, d, mat, 8)


def tape_sleeve(m, f0, f1, y, w=0.034, h=0.032, mat="prop_tape_black", ring="prop_print_red", r=0.010):
    """Taped forward hand hold with a printed stop at each end."""
    m.wrap(rect(w, h), (0, y, -f0), (0, y, -f1), RIGHT, UP, mat, r=r, k=2, band=0.020, tilt=0.35, caps=(m.lod > 0, m.lod > 0))
    for f in (f0, f1):
        m.extrude(rect(w + 0.008, h + 0.007, 0, y), f - 0.003, f + 0.003, ring, r=r + 0.002, k=2, b=0.0012, axis="z", to=0)
    m.socket("foregrip", (0, y, -(f0 + f1) / 2))


def side_handle(m, f, y0, y1, r=0.0175, mat="prop_tape_black", lean=8.0, cap="prop_print_red", x=0.0):
    """Taped upright forward handle."""
    d = unit((0, -math.cos(math.radians(lean)), -math.sin(math.radians(lean))))
    a = vec(x, y0, -f)
    L = (y0 - y1) / -d[1]
    c = [(r * math.cos(q), r * math.sin(q)) for q in np.arange(kit.segs(16)) * 2 * math.pi / kit.segs(16)]
    m.lathe([(-0.004, 0), (-0.004, r + 0.005, 0.002), (0.004, r + 0.004, 0.002), (0.004, 0)], a, d, cap, 16, to=1)
    m.wrap(c, a, a + d * L, RIGHT, np.cross(d, RIGHT), mat, r=0, band=0.021, tilt=0.4, caps=(0, m.lod > 0))
    m.lathe([(L - 0.004, r + 0.001), (L, r + 0.005, 0.002), (L + 0.007, r + 0.004, 0.004), (L + 0.010, 0)], a, d, cap, 16, to=1)
    m.socket("foregrip", a + d * L * 0.48)


def inside_out(p):
    """Turns a part so that its surface faces inwards, for the inside of ducts."""
    p.N = -p.N
    return p.orient()


def balls(m, centers, r, mat, n=6, rings=5, to=9):
    """Many small balls with round normals, each turned a little differently."""
    if not len(centers) or to < m.lod:
        return Part(mat=mat)
    a, b = np.arange(n) * 2 * math.pi / n, np.pi * np.arange(1, rings) / rings
    V = [(0, 1, 0)] + [(math.sin(t) * math.cos(q), math.cos(t), math.sin(t) * math.sin(q)) for t in b for q in a] + [(0, -1, 0)]
    F, last = [], len(V) - 1
    for i in range(n):
        F += [(0, 1 + i, 1 + (i + 1) % n), (last, last - n + i, last - n + (i + 1) % n)]
        for k in range(rings - 2):
            o = 1 + k * n
            F += [(o + i, o + (i + 1) % n, o + n + i), (o + (i + 1) % n, o + n + (i + 1) % n, o + n + i)]
    V, F = np.array(V, float), np.array(F)
    P, N, T = [], [], []
    for i, c in enumerate(centers):
        q, w = i * 2.399, 0.5 + 0.4 * math.sin(i * 1.7)
        R = np.array([[math.cos(q), 0, math.sin(q)], [0, 1, 0], [-math.sin(q), 0, math.cos(q)]]) @ np.array([[1, 0, 0], [0, math.cos(w), -math.sin(w)], [0, math.sin(w), math.cos(w)]])
        v = V @ R
        P.append(np.asarray(c, float) + v * r), N.append(v), T.append(F + len(V) * i)
    P = np.concatenate(P)
    return m.add(Part(P, np.concatenate(N), P[:, :2], np.concatenate(T), mat).orient(), to)


# ---------------------------------------------------------------- hockey stick

def hockey_stick(m):
    """Taped composite stick, 1.27 m. The blade rises at the far end."""
    m.socket("grip", (0, 0, 0)), m.socket("foregrip", (0, 0, -0.36))
    m.socket("muzzle", (0, 0.13, -1.01)), m.socket("sight", (0, 0.02, 0))
    sec = lambda w, h: rect(w, h)
    # Shaft with a slight taper, then the neck that turns into the blade.
    shaft = [(sec(0.021, 0.030), (0, 0, 0.165), RIGHT, UP), (sec(0.021, 0.030), (0, 0, -0.60), RIGHT, UP), (sec(0.019, 0.027), (0, 0, -0.82), RIGHT, UP)]
    m.loft(shaft, "metal_black", r=0.0055, k=2, cap=(1, 0))
    ang = math.radians(43)
    u, v = vec(0, math.sin(ang), -math.cos(ang)), vec(0, math.cos(ang), math.sin(ang))
    heel = vec(0, 0.004, -0.895)
    blade = lambda s, h, t, dx=0.0: (sec(t, h), heel + u * s + v * (h - 0.066) * 0.45 + vec(0.045 * max(0, s) ** 1.6 + dx, 0, 0), RIGHT, v)
    mid = unit(UP + v)
    neck = [shaft[-1], (sec(0.016, 0.030), (0, 0.000, -0.850), RIGHT, unit(UP * 3 + v)), (sec(0.012, 0.056), (0, 0.004, -0.884), RIGHT, mid), blade(0.035, 0.070, 0.0095), blade(0.12, 0.071, 0.0085), blade(0.20, 0.071, 0.0080), blade(0.255, 0.066, 0.0075), blade(0.288, 0.050, 0.0070), blade(0.302, 0.024, 0.0060)]
    m.loft(neck, "metal_black", r=0.0032, k=1, cap=(0, 1), crease=60)
    # Black cloth tape on the blade in overlapping bands, a white strip near the heel.
    n = 9 if m.lod == 0 else 2 if m.lod == 1 else 1
    a, z = 0.050, 0.262
    for i in range(n):
        s0, s1 = a + (z - a) * i / n, a + (z - a) * (i + 1) / n
        q = lambda s, g: (lambda b: (sec(0.0085 + g, 0.0715 + g - 0.010 * max(0, (s - 0.215) / 0.047)), b[1], b[2], b[3]))(blade(s, 0.0715 - 0.010 * max(0, (s - 0.215) / 0.047), 0.0085))
        m.loft([q(s0, 0.0040), q(s1 + 0.001, 0.0026)], "prop_tape_white" if i == 0 and n > 2 else "prop_tape_black", r=0.0035, k=1, cap=(i == 0, i == n - 1))
    # Red and white graphics on the shaft.
    ring = lambda f0, f1, mat, to=9, g=0.0005: m.loft([(sec(0.021 + 2 * g, 0.030 + 2 * g), (0, 0, -f0), RIGHT, UP), (sec(0.021 + 2 * g, 0.030 + 2 * g), (0, 0, -f1), RIGHT, UP)], mat, r=0.006, k=2, cap=(0, 0), to=to)
    ring(0.150, 0.330, "metal_red"), ring(0.338, 0.348, "plastic_white", 1), ring(0.132, 0.142, "plastic_white", 1), ring(0.52, 0.535, "metal_red", 1), ring(0.545, 0.550, "plastic_white", 0)
    both(m, "s_topdog", 0.240, 0, 0.0111, 0.120, 0.0195, to=1)
    m.decal("s_26", (0.0106, 0, -0.470), RIGHT, UP, 0.028, 0.021), m.decal("s_26", (-0.0106, 0, -0.470), LEFT, UP, 0.028, 0.021)
    # Grip: white tape with a candy-cane ridge underneath, and a knob at the butt.
    m.wrap(sec(0.021, 0.030), (0, 0, 0.150), (0, 0, -0.118), RIGHT, UP, "prop_tape_white", r=0.0055, band=0.030, tilt=0.5, grow=0.0012, caps=(0, m.lod > 0))
    if m.lod == 0:
        o = outline(sec(0.0245, 0.0335), 0.0065, 2)
        per, turns, steps = o.U[-1], 7, 12
        pts = []
        for i in range(turns * steps + 1):
            t = i / steps * per % per
            j = np.interp(t, o.U, o.P[:, 0]), np.interp(t, o.U, o.P[:, 1])
            pts.append((j[0], j[1], 0.142 - 0.250 * i / (turns * steps)))
        m.sweep(pts, 0.0019, "prop_tape_white", 4, cap=False)
    m.loft([(sec(0.026, 0.035), (0, 0, 0.176), RIGHT, UP), (sec(0.030, 0.039), (0, 0, 0.163), RIGHT, UP), (sec(0.027, 0.036), (0, 0, 0.146), RIGHT, UP)], "prop_tape_white", r=0.009, k=2, b=(0.003, 0.002), crease=70)


# ---------------------------------------------------------------- frostbite

def frostbite(m):
    """One-hand canister blaster: the frosted canister is the body, with a finned nozzle in front and a dial behind."""
    m.grip(length=0.106)
    m.trigger(top=0.050, front=0.078)
    m.socket("grip", (0, 0, 0)), m.socket("foregrip", (-0.012, -0.020, -0.026)), m.socket("muzzle", (0, 0.106, -0.206)), m.socket("sight", (0, 0.153, 0.052))
    ax = 0.106
    # Chassis with the name.
    m.extrude([(-0.064, 0.050), (-0.060, 0.044), (0.092, 0.044), (0.128, 0.056), (0.132, 0.072), (-0.064, 0.072)], -0.014, 0.014, "metal_black", r=0.004, b=0.0018)
    both(m, "s_frostbite", 0.024, 0.0582, 0.0140, 0.086, to=1)
    for f, y in ((-0.054, 0.058), (0.106, 0.060)):
        m.bolt((0.014, y, -f), RIGHT, 0.0033, 0.003), m.bolt((-0.014, y, -f), LEFT, 0.0033, 0.003)
    # Canister in two printed saddle clamps.
    m.tank(-0.074, 0.080, 0.0320, ax, n=24, dome=0.55)
    m.decal_round("s_minus40", (0, ax, 0), FWD, 0.0320, 0.004, RIGHT, 0.044, n=4, to=1, lift=0.0006)
    m.decal_round("s_minus40", (0, ax, 0), FWD, 0.0320, 0.004, LEFT, 0.044, n=4, to=1, lift=0.0006)
    for f in (-0.046, 0.052):
        m.lathe([(f - 0.0065, 0.0315), (f - 0.0065, 0.0362, 0.0012), (f + 0.0065, 0.0362, 0.0012), (f + 0.0065, 0.0315)], (0, ax, 0), FWD, "prop_print_red", 24)
        m.box((0.022, 0.012, 0.013), (0, 0.072, -f), "prop_print_red", r=0.002, to=0)
        m.box((0.013, 0.010, 0.013), (0, ax + 0.0385, -f), "prop_print_red", r=0.002, to=1)
        m.rod((-0.009, ax + 0.0395, -f), (0.009, ax + 0.0395, -f), 0.0021, "metal_brushed", 6, to=0)
    # Sight bar across the clamps.
    m.box((0.011, 0.005, 0.124), (0, ax + 0.0455, -0.003), "metal_black", r=0.0012)
    for x in (-0.0042, 0.0042):
        m.box((0.0028, 0.007, 0.004), (x, ax + 0.051, 0.054), "metal_black", r=0.0006, to=0)
    m.box((0.003, 0.0065, 0.005), (0, ax + 0.051, -0.060), "led_red", r=0.0008, to=0)
    # Dial facing the player.
    m.lathe([(-0.100, 0), (-0.100, 0.0225, 0.002), (-0.082, 0.0245, 0.002), (-0.074, 0.0245, 0.001), (-0.070, 0.018)], (0, ax, 0), FWD, "metal_black", 20)
    m.gauge((0, ax, 0.1025), BACK, UP, 0.0205, 0.006, n=18)
    # Valve block, lever and finned nozzle.
    m.lathe([(0.076, 0), (0.076, 0.0215, 0.0015), (0.100, 0.0215, 0.0015), (0.100, 0.013)], (0, ax, 0), FWD, "metal_brushed", 8, crease=20)
    m.lathe([(0.0795, 0.0222), (0.0795, 0.0250, 0.001), (0.0865, 0.0250, 0.001), (0.0865, 0.0222)], (0, ax, 0), FWD, "plastic_red", 20, to=1)
    m.rod((0, ax + 0.020, -0.092), (0, ax + 0.032, -0.092), 0.0042, "brass", 8, to=0)
    m.extrude([(-0.0055, 0.082), (0.0055, 0.082), (0.0055, 0.098), (0.0035, 0.128), (-0.0035, 0.128), (-0.0055, 0.098)], ax + 0.031, ax + 0.0355, "plastic_red", r=0.0025, b=0.001, axis="y", to=1)
    prof = [(0.099, 0.0125)]
    for i in range(5 if m.lod == 0 else 2 if m.lod == 1 else 0):
        f = 0.104 + i * (0.0088 if m.lod == 0 else 0.022)
        q = 0.0205 - 0.0006 * i
        t = 0.0036 if m.lod == 0 else 0.010
        prof += [(f, 0.0125), (f, q), (f + t, q), (f + t, 0.0125)]
    prof += [(0.150, 0.0125)]
    m.lathe(prof, (0, ax, 0), FWD, "metal_brushed", 18)
    m.lathe([(0.149, 0.0125), (0.153, 0.0165, 0.001), (0.160, 0.0165, 0.002), (0.196, 0.0225, 0.001), (0.196, 0.0190), (0.164, 0.0105), (0.164, 0)], (0, ax, 0), FWD, "metal_black", 20)
    m.lathe([(0.195, 0.0185), (0.195, 0.0243, 0.0012), (0.206, 0.0250, 0.0015), (0.206, 0.0205, 0.0008), (0.197, 0.0185)], (0, ax, 0), FWD, "prop_print_red", 20)
    m.lathe([(0.1665, 0.0110), (0.1665, 0)], (0, ax, 0), FWD, "prop_glow_ice", 12, to=1)
    # Bleed line on the left side.
    m.hose([(-0.021, ax, -0.090), (-0.043, ax - 0.004, -0.076), (-0.045, ax - 0.012, -0.010), (-0.040, ax - 0.012, 0.058), (-0.022, ax - 0.004, 0.086)], 0.0032, n=6, steps=4, to=0)


# ---------------------------------------------------------------- flurry

def flurry(m):
    """Small two-hand pellet blaster made from a cordless drill, with a snow-globe drum on top."""
    m.grip(length=0.104, cap=None)
    m.trigger(guard="plastic_black")
    m.socket("grip", (0, 0, 0)), m.socket("muzzle", (0, 0.098, -0.362)), m.socket("sight", (0, 0.248, 0.02))
    ax = 0.100
    # Battery foot.
    m.extrude([(-0.052, -0.054), (0.034, -0.054), (0.044, -0.064), (0.044, -0.092), (0.036, -0.100), (-0.050, -0.100), (-0.056, -0.092), (-0.056, -0.060)], -0.031, 0.031, "plastic_black", r=0.006, b=0.004)
    m.extrude([(-0.0565, -0.070), (0.0445, -0.070), (0.0445, -0.080), (-0.0565, -0.080)], -0.0318, 0.0318, "prop_print_red", r=0.001, b=0.001, to=1)
    m.decal("led_bar", (0, -0.089, 0.0562), BACK, UP, 0.036, mat="prop_items_lit")
    m.box((0.026, 0.012, 0.004), (0, -0.064, 0.0560), "plastic_red", r=0.0015, to=0)
    # Motor housing with cooling ribs and a speed dial at the back.
    m.lathe([(-0.106, 0.0340), (-0.088, 0.0375, 0.004), (0.030, 0.0400, 0.004), (0.050, 0.0360, 0.003), (0.052, 0)], (0, ax, 0), FWD, "prop_print_red", 24)
    m.lathe([(-0.136, 0), (-0.136, 0.0240, 0.003), (-0.126, 0.0300, 0.003), (-0.100, 0.0335)], (0, ax, 0), FWD, "plastic_black", 20)
    for i in range(12 if m.lod == 0 else 0):
        a = math.radians(i * 30 + 15)
        m.box((0.0045, 0.010, 0.030), (0, 0.0325, 0), "plastic_black", r=0.001, b=0, k=1, axis="z").rot("z", math.degrees(a)).move(0, ax, 0.116)
    m.lathe([(0, 0), (0, 0.0145), (0.007, 0.0130, 0.0015), (0.007, 0)], (0, ax, 0.135), BACK, "plastic_red", 14, to=1)
    m.box((0.003, 0.010, 0.002), (0, ax + 0.006, 0.1425), "plastic_white", r=0.0005, b=0, to=0)
    m.lathe([(-0.060, 0.0386), (-0.060, 0.0400, 0.0008), (-0.050, 0.0404, 0.0008), (-0.050, 0.0390)], (0, ax, 0), FWD, "plastic_black", 24, to=0)
    # Feed block that cradles the drum, on a rail.
    c, R, w = (0.118, 0.176), 0.066, 0.028
    q = math.degrees(math.asin((c[1] - 0.124) / (R + 0.0035)))
    m.extrude([(0.040, 0.068), (0.196, 0.068), (0.204, 0.077), (0.204, 0.114), (0.194, 0.124)] + arc(*c, R + 0.0035, -q, -180 + q, 10) + [(0.040, 0.124)], -0.024, 0.024, "metal_black", r=0.003, b=0.0016, crease=24)
    both(m, "s_flurry", 0.124, 0.0855, 0.0240, 0.100, to=1)
    for f, y in ((0.052, 0.077), (0.194, 0.077), (0.194, 0.113), (0.052, 0.113)):
        m.bolt((0.024, y, -f), RIGHT, 0.0035, 0.003), m.bolt((-0.024, y, -f), LEFT, 0.0035, 0.003)
    m.tslot(0.020, 0.262, (0, 0.058, 0), to=1)
    m.box((0.0215, 0.0215, 0.005), (0, 0.058, -0.2645), "prop_print_red", r=0.002, to=0)
    # Drum.
    o = vec(0, c[1], -c[0])
    for s in (1, -1):
        d = RIGHT * s
        m.lathe([(w - 0.005, R - 0.007), (w - 0.005, R + 0.002, 0.0012), (w + 0.003, R + 0.002, 0.0012), (w + 0.003, R - 0.007, 0.001), (w - 0.005, R - 0.007)], o, d, "prop_print_red", 30, to=1)
        m.lathe([(w - 0.004, 0.017), (w + 0.007, 0.0165, 0.0015), (w + 0.007, 0)], o, d, "prop_print_red", 16, to=1)
        if m.lod == 0:
            for i in range(3):
                m.box((0.0035, R - 0.018, 0.0085), (s * (w + 0.0005), (R + 0.010) / 2, 0), "prop_print_red", r=0.001, b=0.0008).rot("x", i * 120 + 60).move(*o)
            m.lathe([(w - 0.003, R - 0.008), (w - 0.003, 0.016)], o, d, "prop_clear", 24)
            m.decal("sticker_flake", o + d * (w + 0.007), d, UP, 0.029)
    if m.lod == 0:
        m.lathe([(-w + 0.004, R - 0.001), (w - 0.004, R - 0.001)], o, RIGHT, "prop_clear", 30)
        # Pellets settle in the lower two thirds.
        at, r = [], 0.0094
        for k in (-1, 1):
            for j in range(-4, 3):
                for i in range(-4, 5):
                    x, y = (i + 0.5 * (j % 2)) * r * 2.06, j * r * 1.80 - 0.001
                    if 0.0185 < math.hypot(x, y) < R - 0.0115 and y < 0.018 + 0.006 * math.sin(i * 2.1 + k):
                        at.append((k * (w - 0.0145) + 0.0012 * math.sin(i * 5 + j * 3), c[1] + y, -c[0] - x))
        balls(m, at, r, "snow")
        m.add(m.lathe([(-w + 0.018, 0.049), (w - 0.018, 0.049)], o, RIGHT, "snow", 12, a0=-105, a1=105).lining(0.001))
        m.rod(o - RIGHT * w, o + RIGHT * w, 0.0165, "prop_print_red", 12)
    elif m.lod == 1:
        m.lathe([(-w, 0), (-w, R), (w, R), (w, 0)], o, RIGHT, "snow", 24)
    else:
        for s in (RIGHT, LEFT):
            m.lathe([(w, R - 0.014), (w, 0)], o, s, "snow", 24)
        m.lathe([(-w, R - 0.014), (-w, R), (w, R), (w, R - 0.014)], o, RIGHT, "prop_print_red", 24)
    # Notch and post on the drum rim.
    m.box((0.012, 0.010, 0.010), (0, c[1] + R + 0.004, -c[0]), "metal_black", r=0.002, to=0)
    m.box((0.003, 0.006, 0.004), (0, c[1] + R + 0.0115, -c[0]), "led_red", r=0.0006, to=0)
    # Three spinning tubes in printed spacers.
    by = 0.098
    if m.lod < 2:
        for i in range(3):
            a = math.radians(90 + i * 120)
            x, y = 0.0125 * math.cos(a), by + 0.0125 * math.sin(a)
            m.lathe([(0.200, 0.0082), (0.358, 0.0082, 0.0008), (0.358, 0.0058), (0.345, 0.0055), (0.345, 0)], (x, y, 0), FWD, "metal_brushed", 12)
    else:
        m.cyl(0.019, 0.200, 0.358, "metal_brushed", y=by)
    for f0, f1, r in ((0.204, 0.216, 0.029), (0.262, 0.269, 0.026), (0.322, 0.336, 0.027)):
        m.lathe([(f0, 0), (f0, r, 0.002), (f1, r, 0.002), (f1, 0)], (0, by, 0), FWD, "prop_print_red" if f0 != 0.204 else "metal_black", 20, to=1)
    m.lathe([(0.3452, 0.0058), (0.3452, 0)], (0, by, 0), FWD, "prop_glow_ice", 8, to=0)
    side_handle(m, 0.232, 0.050, -0.050)


# ---------------------------------------------------------------- blizzard

def blizzard(m):
    """Full-size automatic frost rifle: finned heat exchanger, water-bottle coolant tank, hockey-stick stock."""
    m.grip()
    m.trigger()
    m.socket("grip", (0, 0, 0))
    ax = 0.098
    # Core and vented side plates over a cold glow.
    m.extrude([(-0.105, 0.058), (0.196, 0.052), (0.206, 0.062), (0.206, 0.128), (0.194, 0.138), (-0.084, 0.138), (-0.110, 0.116)], -0.018, 0.018, "metal_black", r=0.003, k=1, b=0.0015)
    pl = [(-0.098, 0.066), (0.062, 0.066), (0.074, 0.057), (0.190, 0.057), (0.198, 0.065), (0.198, 0.120), (0.187, 0.131), (-0.079, 0.131), (-0.098, 0.113)]
    holes = [slot(0.100 + i * 0.022, 0.096, 0.050, 0.0095, 64, 3) for i in range(4)]
    sides(m, pl, 0.0196, 0.0236, holes=holes if m.lod == 0 else (), bolts=[(-0.089, 0.076), (-0.074, 0.121), (0.082, 0.064), (0.189, 0.066), (0.182, 0.123)])
    vents(m, holes, rect(0.094, 0.052, 0.133, 0.096), 0.0186, 0.0236)
    both(m, "s_blizzard", -0.018, 0.097, 0.0236, 0.128, to=1)
    # Backbone rail with printed end caps.
    m.tslot(-0.095, 0.300, (0, 0.148, 0))
    m.box((0.0215, 0.0215, 0.005), (0, 0.148, -0.3025), "prop_print_red", r=0.002, to=1)
    m.box((0.0215, 0.0215, 0.005), (0, 0.148, 0.0975), "prop_print_red", r=0.002, to=1)
    # Heat exchanger and muzzle.
    fins(m, 0.217, 0.428, 13, 0.066, 0.052, ax)
    m.lathe([(0.430, 0.021), (0.440, 0.021), (0.446, 0.028, 0.002), (0.454, 0.022), (0.476, 0.022), (0.482, 0.029, 0.002), (0.522, 0.034, 0.002), (0.523, 0.029), (0.486, 0.019), (0.486, 0)], (0, ax, 0), FWD, "metal_black", 20)
    m.lathe([(0.457, 0.0225), (0.457, 0.0262, 0.001), (0.474, 0.0262, 0.001), (0.474, 0.0225)], (0, ax, 0), FWD, "prop_print_red", 20, to=1)
    m.lathe([(0.4885, 0.0190), (0.4885, 0)], (0, ax, 0), FWD, "prop_glow_ice", 14, to=1)
    m.socket("muzzle", (0, ax, -0.524))
    # Lower rail with the taped hand hold.
    m.tslot(0.150, 0.425, (0, 0.040, 0), to=1)
    for f in (0.205, 0.405):
        m.box((0.026, 0.024, 0.016), (0, 0.058, -f), "prop_print_red", r=0.003, to=1)
    m.box((0.0215, 0.0215, 0.005), (0, 0.040, -0.4275), "prop_print_red", r=0.002, to=0)
    tape_sleeve(m, 0.245, 0.365, 0.040)
    # Coolant bottle, upside down in a printed socket and tipped forward.
    d = unit((0, -math.cos(math.radians(13)), -math.sin(math.radians(13))))
    o = vec(0, 0.060, -0.112)
    m.lathe([(0, 0), (0, 0.036, 0.003), (0.020, 0.040, 0.003), (0.030, 0.040, 0.002), (0.030, 0.034)], o, d, "prop_print_red", 20)
    m.lathe([(0.030, 0.0365), (0.043, 0.0365, 0.0015), (0.046, 0.030)], o, d, "plastic_black", 20, to=1)
    body = [(0.044, 0.026), (0.052, 0.0335, 0.006), (0.102, 0.0345, 0.004), (0.113, 0.0295, 0.008), (0.127, 0.0295, 0.008), (0.138, 0.0345, 0.004), (0.180, 0.0345)]
    m.lathe(body, o, d, "prop_frost", 20, k=2).uv01(2, 1)
    m.lathe([(0.176, 0.0364), (0.190, 0.0364, 0.005), (0.196, 0.030), (0.196, 0)], o, d, "rubber_black", 20)
    for s in (RIGHT, LEFT):
        m.decal_round("label_coolant", o, d, 0.0345, 0.079, s, 0.050, mat="prop_items", around=True, n=4)
        m.decal_round("i_ticks", o, d, 0.0345, 0.160, s, 0.0085, h=0.034, around=True, n=2)
    m.hose([(0.028, 0.052, -0.146), (0.044, 0.058, -0.176), (0.047, 0.082, -0.206), (0.033, 0.098, -0.219)], 0.0045, n=6, steps=4)
    # Hockey-stick stock with a tape knob, a strut and a rubber butt.
    a, z = vec(0, 0.106, 0.104), vec(0, 0.094, 0.338)
    n = unit(z - a)
    v = unit(np.cross(RIGHT, n))
    m.loft([(rect(0.021, 0.031), a, RIGHT, v), (rect(0.021, 0.031), z, RIGHT, v)], "metal_black", r=0.005, k=2, cap=(0, 0))
    m.wrap(rect(0.021, 0.031), a + n * 0.150, a + n * 0.228, RIGHT, v, "prop_tape_white", r=0.005, band=0.019, tilt=0.4, caps=(1, 0))
    for s in (0.120, 0.130):
        m.wrap(rect(0.021, 0.031), a + n * s, a + n * (s + 0.006), RIGHT, v, "plastic_red", r=0.005, step=0, grow=0.0003, to=0)
    m.extrude([(-0.100, 0.082), (-0.140, 0.082), (-0.146, 0.090), (-0.146, 0.122), (-0.100, 0.130)], -0.016, 0.016, "prop_print_red", r=0.005, b=0.0025)
    m.rod((0, 0.066, 0.100), (0, 0.022, 0.336), 0.0065, "metal_brushed", 8)
    m.extrude([(-0.330, 0.120), (-0.330, 0.004), (-0.338, 0.002), (-0.338, 0.122)], -0.017, 0.017, "prop_print_red", r=0.002, b=0.001, to=1)
    m.extrude([(-0.338, 0.126), (-0.352, 0.126), (-0.364, 0.070), (-0.360, 0.004), (-0.348, -0.006), (-0.338, -0.004)], -0.019, 0.019, "rubber_black", r=0.007, k=1, b=0.004)
    # Sights, readout, gauge and controls.
    reflex(m, 0.030, 0.158)
    m.extrude([(0.276, 0.158), (0.294, 0.158), (0.288, 0.178), (0.282, 0.178)], -0.0025, 0.0025, "metal_black", r=0.001, b=0.0006, to=1)
    m.box((0.004, 0.005, 0.0055), (0, 0.180, -0.285), "led_red", r=0.0008, to=0)
    m.decal("screen_cold", (0, 0.127, 0.0972), (0, 0.026, 0.022), UP, 0.030, mat="prop_items_lit")
    m.gauge((-0.031, 0.150, 0.060), BACK, UP, 0.0150, n=16, stem=(-0.010, 0.150, 0.040))
    valve(m, (-0.0236, 0.080, -0.036), LEFT)
    m.rod((0.022, 0.119, -0.064), (0.043, 0.119, -0.064), 0.0035, "metal_brushed", 6, to=0)
    m.lathe([(0, 0), (0, 0.007, 0.002), (0.016, 0.0055, 0.002), (0.016, 0)], (0.040, 0.119, -0.064), RIGHT, "plastic_red", 10, to=1)
    m.decal("tape_note", (0.0236, 0.1235, -0.128), RIGHT, UP, 0.060, mat="prop_items")
    m.decal("s_frozen", (-0.0236, 0.1235, -0.128), LEFT, UP, 0.060)


# ---------------------------------------------------------------- snowblower

def auger(m, x0, x1, r0, r1, turns, at, mat="metal_brushed", t=0.004, teeth=True):
    """Serrated helical ribbon along x."""
    n = max(6, round((18, 8, 6)[m.lod] * turns))
    a = np.linspace(0, 2 * math.pi * turns, n + 1)
    x = np.linspace(x0, x1, n + 1)
    hand = 1 if x1 > x0 else -1
    out = np.where(np.arange(n + 1) % 2 == 0, r1, r1 * 0.90) if teeth and m.lod == 0 else np.full(n + 1, r1)
    c = np.stack([np.zeros(n + 1), np.sin(a), -np.cos(a)], 1)
    ctr = np.stack([x, np.zeros(n + 1), np.zeros(n + 1)], 1) + np.asarray(at)
    nx = np.stack([np.ones(n + 1), -np.cos(a) * 0.25 * hand, -np.sin(a) * 0.25 * hand], 1)
    nx /= np.linalg.norm(nx, axis=1)[:, None]
    for s in (1, -1):
        P = np.stack([ctr + c * r0 + RIGHT * s * t / 2, ctr + c * out[:, None] + RIGHT * s * t / 2])
        uv = np.stack([np.stack([a * r1, np.full(n + 1, v)], 1) for v in (0, r1 - r0)])
        g = grid(P, np.stack([nx * s] * 2), uv, mat, np.array([[0.0], [0.9]]))
        m.add(g)
    P = np.stack([ctr + c * out[:, None] + RIGHT * s * t / 2 for s in (-1, 1)])
    m.add(grid(P, np.stack([c, c]), np.stack([np.stack([a * r1, np.full(n + 1, v)], 1) for v in (0, t)]), mat, np.ones((2, n + 1))))


def snowblower(m):
    """Stubby scatter gun: the front half of a two-stage snow thrower with a pistol grip, running in reverse."""
    m.grip()
    m.trigger(front=0.080)
    m.socket("grip", (0, 0, 0)), m.socket("muzzle", (0, 0.085, -0.430)), m.socket("sight", (0, 0.262, 0.04))
    cy, cf, R = 0.085, 0.335, 0.100
    # Auger housing: a rolled steel shell, open at the front, between two side plates.
    back = arc(cf, cy, R, 270, 90, 12)
    outer = [(0.422, cy - R + 0.002)] + back + [(0.396, cy + R)]
    inner = [(0.396, cy + R - 0.0035)] + arc(cf, cy, R - 0.0035, 90, 270, 12) + [(0.422, cy - R + 0.0055)]
    m.extrude(outer + inner, -0.128, 0.128, "metal_red", b=0, cap=(0, 0), crease=40)
    pl = [(0.428, cy - R - 0.004), (cf, cy - R - 0.004)] + arc(cf, cy, R + 0.004, 262, 98, 9) + [(cf, cy + R + 0.004), (0.400, cy + R + 0.004), (0.428, cy + 0.066)]
    for s in (1, -1):
        m.extrude(pl, min(s * 0.128, s * 0.1325), max(s * 0.128, s * 0.1325), "metal_red", r=0.003, k=1, b=0.0014, crease=40)
        # Skid shoes, scraper and bearing caps.
        m.extrude([(0.300, -0.030), (0.408, -0.030), (0.422, -0.018), (0.422, 0.022), (0.300, 0.022)], min(s * 0.1328, s * 0.1372), max(s * 0.1328, s * 0.1372), "metal_black", r=0.006, k=1, b=0.0012, to=1)
        for f in (0.322, 0.396):
            m.bolt((s * 0.1372, 0.004, -f), RIGHT * s, 0.0045, 0.0035)
        m.lathe([(0.1325, 0.019), (0.138, 0.017, 0.001), (0.138, 0.007), (0.142, 0.007, 0.001), (0.142, 0)], (0, cy, -cf - 0.010), RIGHT * s, "metal_black", 12, to=1)
        m.decal("s_twostage", (s * 0.1325, cy + 0.052, -cf), RIGHT * s, UP, 0.128, to=1)
        m.decal("i_snowflake", (s * 0.1325, cy - 0.038, -cf + 0.040), RIGHT * s, UP, 0.040, to=1)
    m.box((0.256, 0.012, 0.005), (0, cy - R + 0.004, -0.4235), "metal_brushed", r=0.0015, to=1)
    # Auger with its gearbox.
    at = (0, cy, -cf - 0.010)
    m.rod(at - RIGHT * 0.128, at + RIGHT * 0.128, 0.0105, "metal_black", 10)
    m.ball(0.027, at, "metal_black", 14, (0.9, 1, 1))
    auger(m, 0.016, 0.124, 0.010, 0.086, 1.75, at), auger(m, -0.016, -0.124, 0.010, 0.086, 1.75, at)
    # Impeller housing with a bolted flange.
    hy = 0.100
    m.lathe([(0.148, 0.050), (0.150, 0.080, 0.004), (0.232, 0.080), (0.232, 0)], (0, hy, 0), FWD, "metal_black", 26)
    m.lathe([(0.224, 0.080), (0.224, 0.088, 0.0012), (0.234, 0.088, 0.0012), (0.234, 0.080)], (0, hy, 0), FWD, "metal_brushed", 26, to=0)
    for i in range(8):
        a = math.radians(i * 45 + 22.5)
        m.bolt((0.0838 * math.cos(a), hy + 0.0838 * math.sin(a), -0.224), BACK, 0.0036, 0.003)
    # Discharge chute on a toothed ring, now the hopper.
    m.lathe([(0, 0.046), (0, 0.052, 0.001), (0.007, 0.052, 0.001), (0.007, 0.040)], (0, 0.172, -0.190), UP, "metal_black", 20, to=1)
    for i in range(14 if m.lod == 0 else 0):
        a = math.radians(i * 360 / 14)
        m.box((0.006, 0.006, 0.006), (0.054 * math.cos(a), 0.1755, -0.190 + 0.054 * math.sin(a)), "metal_black", r=0.001, b=0)
    secs, spine = [], curve([(0.190, 0.177, 0), (0.190, 0.222, 0), (0.197, 0.262, 18), (0.215, 0.298, 38), (0.244, 0.325, 56), (0.276, 0.340, 66)], 2)
    for i, (f, y, tilt) in enumerate(spine):
        t, q = math.radians(tilt), max(0, (i / (len(spine) - 1) - 0.2) / 0.8)
        secs.append((0.076 + 0.018 * q, 0.068 - 0.016 * q, vec(0, y, -f), vec(0, -math.sin(t), -math.cos(t))))
    m.loft([(rect(w, d), o, RIGHT, v) for w, d, o, v in secs], "metal_red", r=0.012, k=2, cap=(0, 0))
    if m.lod < 2:
        p = m.loft([(rect(w - 0.007, d - 0.007), o, RIGHT, v) for w, d, o, v in secs[-len(secs) // 2:]], "metal_black", r=0.009, k=2, cap=(1, 0))
        inside_out(p)
        w, d, o, v = secs[-1]
        hole = outline(rect(w - 0.007, d - 0.007), 0.009, 2).P[:-1]
        rim = outline(rect(w + 0.003, d + 0.003), 0.013, 2).P[:-1]
        n = np.cross(v, RIGHT)
        n = n if n @ FWD > 0 else -n
        m.add(kit.fill([rim, hole], (RIGHT, v), o + n * 0.001, n, "metal_black"))
        m.loft([(rect(w + 0.003, d + 0.003), o - n * 0.010, RIGHT, v), (rect(w + 0.003, d + 0.003), o + n * 0.001, RIGHT, v)], "metal_black", r=0.013, k=2, cap=(0, 0), to=0)
    both(m, "s_reversed", 0.189, 0.212, 0.0381, 0.054, to=1)
    # Engine block, cooling fins on the right, muffler on the left.
    m.extrude([(-0.098, 0.056), (0.150, 0.056), (0.154, 0.064), (0.154, 0.146), (0.138, 0.160), (-0.088, 0.160), (-0.102, 0.146)], -0.044, 0.044, "metal_black", r=0.005, k=1, b=0.003)
    k = (6, 3, 1)[m.lod]
    for i in range(k):
        x = 0.050 + (0.008 * i if m.lod == 0 else 0.017 * i)
        t = (0.0034, 0.008, 0.04)[m.lod]
        m.extrude(rect(0.092, 0.080, 0.034, 0.108), x, x + t, "metal_brushed", r=0.009, k=1, b=0.0008)
    m.cyl(0.024, -0.044, -0.090, "metal_black", n=14, b=0.002, to=0).rot("y", 90).move(0, 0.108, -0.034)
    m.box((0.007, 0.050, 0.060), (0.0965, 0.108, -0.034), "prop_print_red", r=0.003, to=1)
    m.decal("s_lab", (0.100, 0.108, -0.034), RIGHT, UP, 0.046, to=1)
    m.box((0.034, 0.046, 0.096), (-0.061, 0.112, -0.050), "metal_brushed", r=0.008, k=2, to=1)
    for i in range(4 if m.lod == 0 else 0):
        m.box((0.002, 0.026, 0.006), (-0.0785, 0.112, -0.020 - i * 0.020), "rubber_black", r=0.001, b=0)
    m.decal("s_mittens", (-0.0442, 0.071, -0.028), LEFT, UP, 0.108)
    # Recoil starter with a T-handle, facing the player.
    m.lathe([(0.100, 0), (0.100, 0.064), (0.106, 0.064, 0.002), (0.122, 0.058, 0.006), (0.128, 0.030, 0.004), (0.128, 0)], (0, 0.112, 0), BACK, "metal_red", 26, k=2)
    for i in range(8 if m.lod == 0 else 0):
        a = math.radians(i * 45 + 10)
        m.box((0.0055, 0.019, 0.004), (0, 0.044, 0.1235), "rubber_black", r=0.002, b=0, axis="z").rot("x", -9, (0, 0.044, 0.1235)).rot("z", math.degrees(a)).move(0, 0.112, 0)
    m.lathe([(0.127, 0), (0.127, 0.015), (0.133, 0.013, 0.002), (0.133, 0)], (0, 0.112, 0), BACK, "metal_brushed", 12, to=1)
    m.rod((0.036, 0.150, 0.116), (0.040, 0.158, 0.140), 0.0022, "plastic_white", 5, to=0)
    m.rod((0.020, 0.163, 0.143), (0.060, 0.155, 0.143), 0.0062, "rubber_black", 8, 0.002, to=1)
    # Slush tank strapped on top.
    ty = 0.196
    m.tank(-0.088, 0.112, 0.036, ty, n=22, dome=0.6)
    for f in (-0.040, 0.066):
        m.lathe([(f - 0.006, 0.0355), (f - 0.006, 0.0385, 0.001), (f + 0.006, 0.0385, 0.001), (f + 0.006, 0.0355)], (0, ty, 0), FWD, "prop_print_red", 22, to=1)
        m.box((0.050, 0.014, 0.012), (0, 0.164, -f), "prop_print_red", r=0.002, to=0)
    m.lathe([(0.032, 0.013), (0.040, 0.013), (0.040, 0.016, 0.001), (0.050, 0.0155, 0.002), (0.050, 0)], (0, ty, -0.014), UP, "plastic_red", 14, to=1)
    for s in (RIGHT, LEFT):
        m.decal_round("s_slush_k", (0, ty, 0), FWD, 0.0360, 0.013, s, 0.062, n=4, to=1, lift=0.0006)
    m.hose([(0, ty, -0.112), (0, ty - 0.006, -0.128), (0.010, 0.186, -0.142), (0.024, 0.176, -0.152)], 0.0048, n=6, steps=3, to=0)
    # Handlebar bent into a forward hold.
    p = bend([(0, 0.062, -0.092), (0, -0.030, -0.104), (0, -0.030, -0.226), (0, 0.022, -0.246)], 0.024, 4)
    m.sweep(p, 0.0105, "metal_brushed", 10, to=1)
    c = [(0.0145 * math.cos(q), 0.0145 * math.sin(q)) for q in np.arange(kit.segs(14)) * 2 * math.pi / kit.segs(14)]
    m.wrap(c, (0, -0.030, -0.120), (0, -0.030, -0.208), RIGHT, UP, "prop_tape_black", r=0, band=0.020, tilt=0.4, caps=(1, 1), to=1)
    m.socket("foregrip", (0, -0.030, -0.164))


# ---------------------------------------------------------------- slapshot

PUCK_R, PUCK_H = 0.038, 0.0254


def puck(m, at, to=9, n=26, mat="rubber_black", d=UP, stripe=True, k=2, caps=True):
    """Hockey puck: rounded rims and a printed band. caps=False leaves out faces hidden in a stack."""
    r, h = PUCK_R, PUCK_H / 2
    inner = 0 if caps else r - 0.006
    m.lathe([(-h, inner), (-h, r, 0.0028), (h, r, 0.0028), (h, inner)], at, d, mat, n, k=k, to=to)
    if stripe:
        m.lathe([(-h * 0.22, r + 0.0002), (h * 0.22, r + 0.0002)], at, d, "plastic_red", n, to=min(to, 1)).props(occlude=False)


def slapshot(m):
    """Puck launcher: a strip of rink between two rails, a taped blade on springs and a tower of pucks."""
    m.grip()
    m.trigger()
    m.socket("grip", (0, 0, 0)), m.socket("muzzle", (0, 0.1045, -0.492)), m.socket("sight", (0, 0.200, -0.02))
    # Rink floor with painted lines.
    m.box((0.082, 0.008, 0.500), (0, 0.088, -0.245), "plastic_white", r=0.001, b=0)
    for f, c, h in ((0.300, "swatch_red", 0.0065), (0.225, "swatch_blue", 0.0065), (0.385, "swatch_blue", 0.0065), (0.455, "swatch_red", 0.003)):
        m.decal(c, (0, 0.092, -f), UP, FWD, 0.080, h, mat="prop_items")
    for x in (-0.050, 0.050):
        m.tslot(-0.070, 0.492, (x, 0.100, 0))
        m.box((0.0212, 0.0212, 0.004), (x, 0.100, -0.4938), "prop_print_red", r=0.0015, to=0)
    for f in (0.262, 0.460):
        m.box((0.122, 0.010, 0.020), (0, 0.082, -f), "prop_print_red", r=0.002, to=1)
    # Side plates tie the rails to the grip.
    pl = [(-0.084, 0.050), (0.078, 0.050), (0.116, 0.086), (0.224, 0.086), (0.230, 0.092), (0.230, 0.106), (0.222, 0.113), (-0.066, 0.113), (-0.084, 0.096)]
    sides(m, pl, 0.0605, 0.0645, r=0.004, bolts=[(-0.074, 0.060), (-0.062, 0.104), (0.070, 0.060), (0.218, 0.100), (0.148, 0.100)])
    both(m, "s_slapshot", 0.018, 0.082, 0.0645, 0.128, to=1)
    m.extrude([(-0.076, 0.050), (0.080, 0.050), (0.098, 0.066), (0.098, 0.084), (-0.076, 0.084)], -0.0600, 0.0600, "metal_black", r=0.003, k=1, b=0)
    # Forward hold on a centre rail.
    m.tslot(0.095, 0.470, (0, 0.073, 0), to=1)
    tape_sleeve(m, 0.262, 0.386, 0.058, 0.036, 0.034)
    # The blade: a cut-off stick blade on a sliding carriage, drawn back against two springs.
    m.box((0.122, 0.014, 0.018), (0, 0.1175, -0.018), "prop_print_red", r=0.003)
    m.box((0.040, 0.034, 0.014), (0, 0.126, -0.028), "prop_print_red", r=0.004, to=1)
    b = m.box((0.076, 0.058, 0.010), (0, 0.1245, -0.041), "prop_tape_black", r=0.006, k=2, b=0.003, axis="z")
    b.warp(lambda P: P + np.stack([0 * P[:, 0], 0 * P[:, 0], -4.0 * P[:, 0] ** 2], 1))
    for i in range(4 if m.lod == 0 else 0):  # bands of tape
        x = -0.027 + i * 0.018
        q = m.box((0.0165, 0.0605, 0.0122), (x, 0.1245, -0.041), "prop_tape_black" if i else "prop_tape_white", r=0.004, k=1, b=0.002, axis="z")
        q.warp(lambda P: P + np.stack([0 * P[:, 0], 0 * P[:, 0], -4.0 * P[:, 0] ** 2], 1))
    for x in (-0.050, 0.050):
        if m.lod == 0:
            m.spring((x, 0.1195, -0.030), (x, 0.1195, -0.228), 0.0078, 0.0019, 10, steps=6, n=4)
        else:
            m.rod((x, 0.1195, -0.030), (x, 0.1195, -0.228), 0.0068, "metal_brushed", 5)
        m.box((0.018, 0.018, 0.012), (x, 0.1175, -0.234), "metal_brushed", r=0.002, to=1)
    # Plunger with a puck for a knob.
    m.rod((0, 0.122, -0.010), (0, 0.122, 0.105), 0.0052, "metal_brushed", 8)
    m.lathe([(0, 0), (0, 0.022, 0.003), (0.015, 0.022, 0.003), (0.015, 0)], (0, 0.122, 0.101), BACK, "rubber_black", 18, to=1)
    m.lathe([(0.0150, 0.010), (0.0155, 0.010), (0.0155, 0)], (0, 0.122, 0.101), BACK, "plastic_red", 12, to=0)
    m.extrude([(-0.072, 0.112), (-0.058, 0.112), (-0.058, 0.134), (-0.072, 0.134)], -0.014, 0.014, "prop_print_red", r=0.004, b=0.0015, to=1)
    # Tower of pucks in a rod cage.
    f = 0.118
    puck(m, (0, 0.105, -f), n=20, k=1)
    if m.lod:
        m.lathe([(0.119, PUCK_R), (0.256, PUCK_R), (0.256, 0)], (0, 0, -f), UP, "rubber_black", 20)
    for i in range(5):
        y = 0.1325 + i * 0.0262
        if m.lod == 0:
            puck(m, (0, y, -f), n=20, k=1, caps=False)
        else:
            m.lathe([(y - 0.0030, PUCK_R + 0.0004), (y + 0.0030, PUCK_R + 0.0004)], (0, 0, -f), UP, "plastic_red", 20, to=1).props(occlude=False)
    for y0, y1 in ((0.1125, 0.1195), (0.246, 0.254)):
        m.lathe([(y0, 0.0400), (y0, 0.0490, 0.0015), (y1, 0.0490, 0.0015), (y1, 0.0400)] + [(y0, 0.0400)] * (m.lod == 0), (0, 0, -f), UP, "prop_print_red", 20)
    m.lathe([(0.252, 0.0410), (0.2575, 0.0400, 0.002), (0.2575, 0.012), (0.264, 0.012, 0.002), (0.264, 0)], (0, 0, -f), UP, "metal_black", 20, to=1)
    m.decal("sticker_26", (0, 0.2640, -f), UP, FWD, 0.022)
    for x in (-0.0315, 0.0315):
        for g in (-0.0315, 0.0315):
            m.lathe([(0.112, 0.003), (0.252, 0.003)], (x, 0, -f - g), UP, "metal_brushed", 6, to=1)
    # Muzzle framed by a little goal.
    for x in (-0.050, 0.050):
        p = bend([(x, 0.106, -0.478), (x, 0.182, -0.478), (0, 0.182, -0.478)], 0.012, 3)
        m.sweep(p, 0.0062, "plastic_red", 7, cap=False)
        m.sweep(bend([(x, 0.180, -0.478), (x, 0.176, -0.450), (x, 0.108, -0.412)], 0.014, 3), 0.0044, "plastic_red", 6, cap=False, to=1)
    m.rod((-0.050, 0.130, -0.424), (0.050, 0.130, -0.424), 0.0036, "plastic_red", 6, to=0)
    m.box((0.004, 0.009, 0.004), (0, 0.192, -0.478), "led_red", r=0.0008, to=0)
    # Puck chiller on the left, with its line to the tower.
    m.tank(0.105, 0.222, 0.0205, 0.062, -0.046, n=14)
    m.lathe([(0.150, 0.0203), (0.150, 0.0230, 0.001), (0.162, 0.0230, 0.001), (0.162, 0.0203)], (-0.046, 0.062, 0), FWD, "prop_print_red", 14, to=0)
    m.hose([(-0.046, 0.062, -0.222), (-0.066, 0.066, -0.240), (-0.082, 0.100, -0.226), (-0.072, 0.134, -0.176), (-0.044, 0.140, -0.138)], 0.0038, n=6, steps=3, to=0)
    m.decal("plate_warning", (0.0645, 0.0995, -0.182), RIGHT, UP, 0.020, mat="prop_items")
    # Shoulder pad borrowed from a shin guard.
    for x in (-0.020, 0.020):
        m.rod((x, 0.072, 0.070), (x, 0.072, 0.236), 0.0065, "metal_brushed", 8, to=9)
    m.extrude([(-0.232, 0.120), (-0.246, 0.128), (-0.256, 0.118), (-0.262, 0.064), (-0.256, 0.006), (-0.246, -0.004), (-0.232, 0.004)], -0.032, 0.032, "plastic_white", r=0.007, k=1, b=0.005)
    m.extrude([(-0.255, 0.112), (-0.272, 0.106), (-0.279, 0.064), (-0.272, 0.018), (-0.255, 0.012)], -0.026, 0.026, "rubber_black", r=0.006, k=1, b=0.005)
    for y in (0.036, 0.092):
        m.box((0.0655, 0.012, 0.018), (0, y, 0.243), "prop_print_red", r=0.002, to=1)


# ---------------------------------------------------------------- icicle

def ice_lance(m, f0, f1, r, y=0.0, x=0.0, n=12, to=9, seed=1, mat="prop_ice"):
    """Icicle along the forward axis: lumpy, ringed and pointed."""
    k = (13, 7, 4)[m.lod]
    prof = []
    for i in range(k + 1):
        t = i / k
        q = r * (1 - t ** 1.7) * (1 + 0.10 * math.sin(t * 23 + seed) * (1 - t)) + 0.0004
        prof.append((f0 + (f1 - f0) * t, q))
    p = m.lathe([(f0, 0)] + prof + [(f1 + r * 0.25, 0)], (x, y, 0), FWD, mat, n, crease=60, to=to)
    if len(p.P):
        ph = p.P[:, 2] * 60
        p.warp(lambda P: P + np.stack([np.sin(P[:, 2] * 41 + seed) * r * 0.10, np.cos(P[:, 2] * 33 + seed * 2) * r * 0.08, 0 * P[:, 2]], 1))
        p.uv01(1, (f1 - f0) / 0.18)
    return p


def icicle(m):
    """Long-range coil rail: four copper coils throw a lance of ice with an iron core."""
    m.grip()
    m.trigger()
    m.socket("grip", (0, 0, 0)), m.socket("muzzle", (0, 0.135, -0.612)), m.socket("sight", (0, 0.205, 0.088))
    ax = 0.135
    # Receiver: core, side plates with lightening holes, open breech.
    m.extrude([(-0.096, 0.055), (0.112, 0.055), (0.118, 0.062), (0.118, 0.104), (-0.104, 0.104), (-0.104, 0.064)], -0.016, 0.016, "metal_black", r=0.003, k=1, b=0.0015)
    pl = [(-0.102, 0.060), (0.080, 0.060), (0.112, 0.070), (0.120, 0.080), (0.120, 0.132), (0.108, 0.142), (0.040, 0.142), (0.030, 0.128), (-0.040, 0.128), (-0.050, 0.142), (-0.092, 0.142), (-0.102, 0.132)]
    holes = [slot(0.098, 0.104, 0.040, 0.009, 90, 3), slot(0.080, 0.104, 0.040, 0.009, 90, 3)]
    sides(m, pl, 0.0195, 0.0235, holes=holes if m.lod == 0 else (), bolts=[(-0.092, 0.070), (-0.086, 0.132), (0.052, 0.132), (0.110, 0.133), (0.066, 0.069)])
    vents(m, holes, rect(0.040, 0.050, 0.089, 0.104), 0.0186, 0.0235)
    both(m, "s_icicle", -0.018, 0.098, 0.0235, 0.092, to=1)
    # Rail.
    m.tslot(0.105, 0.560, (0, 0.078, 0), h=0.040)
    m.box((0.0215, 0.0415, 0.005), (0, 0.078, -0.5625), "prop_print_red", r=0.002, to=1)
    # Lance, bolt and handle.
    ice_lance(m, 0.030, 0.612, 0.0150, ax, n=12)
    m.lathe([(0.012, 0.0158), (0.036, 0.0158, 0.001), (0.040, 0.013)], (0, ax, 0), FWD, "metal_brushed", 14, to=1)
    m.lathe([(-0.112, 0), (-0.112, 0.0125, 0.002), (0.014, 0.0125, 0.001), (0.014, 0)], (0, ax, 0), FWD, "metal_brushed", 14)
    m.rod((0.008, ax, 0.036), (0.052, ax - 0.014, 0.048), 0.0042, "metal_brushed", 6, to=1)
    m.ball(0.0105, (0.056, ax - 0.015, 0.049), "plastic_red", 10, to=1)
    # Coils on printed feet, with their wiring.
    for i in range(4):
        f = 0.158 + i * 0.102
        w = 0.0145
        if m.lod < 2:
            prof, turns = [(f - w, 0.0275), (f + w, 0.0275)], 3
            if m.lod == 0:
                prof = [(f - w + 2 * w * (j + q) / turns, 0.0262 + 0.0024 * (q > 0)) for j in range(turns) for q in (0, 0.5)] + [(f + w, 0.0262)]
            m.lathe(prof, (0, ax, 0), FWD, "prop_copper", 16, crease=80)
            inside_out(m.lathe([(f - w - 0.0044, 0.0185), (f + w + 0.0044, 0.0185)], (0, ax, 0), FWD, "prop_print_red", 16))
            for s in (-1, 1):
                a, b = f + s * w, f + s * (w + 0.0044)  # inner and outer face of a flange
                rim = [(b, 0.0185), (b, 0.0325, 0.0008), (a, 0.0325)] + [(a, 0.0262)] * (m.lod == 0)
                m.lathe(rim[::-1] if s > 0 else rim, (0, ax, 0), FWD, "prop_print_red", 16, k=1)
        else:
            m.lathe([(f - 0.018, 0.016), (f - 0.018, 0.0325), (f + 0.018, 0.0325), (f + 0.018, 0.016)], (0, ax, 0), FWD, "prop_print_red", 18)
        m.box((0.024, 0.014, 0.026), (0, 0.103, -f), "prop_print_red", r=0.002, to=1)
        for s, c in ((1, "plastic_red"),):
            m.sweep(curve([(s * 0.0105, 0.0865, -f + 0.040), (s * 0.020, 0.090, -f + 0.032), (s * 0.026, 0.108, -f + 0.016), (s * 0.024, 0.118, -f + 0.004)], 2), 0.0016, c, 3, cap=False, to=0)
    # Capacitor bank under the rail.
    for i in range(3):
        f = 0.130 + i * 0.036
        m.lathe([(0.008, 0.0162), (0.052, 0.0162, 0.002), (0.052, 0)], (0, 0.056, -f), DOWN, "plastic_blue", 13, to=1)
        m.lathe([(0.030, 0.0164), (0.036, 0.0164)], (0, 0.056, -f), DOWN, "plastic_white", 13, to=0).props(occlude=False)
    m.box((0.038, 0.014, 0.114), (0, 0.052, -0.166), "prop_print_red", r=0.003)
    if m.lod == 2:
        m.box((0.030, 0.050, 0.100), (0, 0.024, -0.166), "plastic_blue", r=0.002)
    tape_sleeve(m, 0.262, 0.386, 0.074, 0.034, 0.050)
    # Ski poles folded forward as a bipod.
    m.box((0.044, 0.018, 0.022), (0, 0.050, -0.420), "metal_black", r=0.003, to=1)
    for x in (-0.017, 0.017):
        m.lathe([(0, 0), (0, 0.0052), (0.150, 0.0042), (0.160, 0.0022), (0.172, 0)], (x, 0.046, -0.420), FWD, "metal_brushed", 8, to=1)
        c = (x * 1.25, 0.046, -0.552)
        m.sweep(ring3(c, 0.0195, FWD, 12), 0.0024, "plastic_red", 4, closed=True, to=0)
        for q in range(3 if m.lod == 0 else 0):
            m.box((0.0028, 0.036, 0.0022), (0, 0, 0), "plastic_red", r=0, b=0, axis="y").rot("z", q * 60).move(*c)
    # Telescope with a big blue objective.
    sy = 0.205
    m.lathe([(-0.088, 0.0165), (-0.088, 0.0205, 0.002), (-0.058, 0.0205, 0.002), (-0.046, 0.0155, 0.004), (0.104, 0.0155, 0.004), (0.128, 0.0255, 0.004), (0.186, 0.0255, 0.0015), (0.186, 0.0220), (0.178, 0.0215)], (0, sy, 0), FWD, "metal_black", 18)
    m.lathe([(0.166, 0.0257), (0.166, 0.0270, 0.0006), (0.174, 0.0270, 0.0006), (0.174, 0.0257)], (0, sy, 0), FWD, "plastic_red", 18, to=1)
    m.lathe([(0.176, 0.0222), (0.179, 0.012), (0.180, 0)], (0, sy, 0), FWD, "prop_lens", 18, crease=60)
    if m.lod == 2:
        m.lathe([(0.088, 0.0205), (0.088, 0)], (0, sy, 0), BACK, "prop_lens", 18)
        m.box((0.012, 0.070, 0.090), (0, 0.165, -0.028), "prop_print_red", r=0, b=0)
    m.lathe([(0.083, 0.0170), (0.0855, 0)], (0, sy, 0), BACK, "prop_lens", 16, crease=60, to=1)
    m.lathe([(0.014, 0.0095), (0.024, 0.0095, 0.001), (0.024, 0.0075), (0.030, 0.0070, 0.001), (0.030, 0)], (0, sy, -0.034), UP, "metal_black", 9, to=0)
    m.lathe([(0.014, 0.0095), (0.024, 0.0095, 0.001), (0.024, 0.0075), (0.030, 0.0070, 0.001), (0.030, 0)], (0, sy, -0.034), RIGHT, "metal_black", 9, to=0)
    for f in (-0.022, 0.078):
        m.lathe([(f - 0.006, 0.0150), (f - 0.006, 0.0195, 0.001), (f + 0.006, 0.0195, 0.001), (f + 0.006, 0.0150)], (0, sy, 0), FWD, "prop_print_red", 14, to=1)
        m.extrude([(-0.0235, 0.126), (-0.0135, 0.126), (-0.0135, 0.166), (0.0135, 0.166), (0.0135, 0.126), (0.0235, 0.126), (0.0235, 0.170), (0.012, 0.190), (-0.012, 0.190), (-0.0235, 0.170)], f - 0.006, f + 0.006, "prop_print_red", r=0.002, k=1, b=0, axis="z", to=1)
    # Stock around a cryo bottle.
    m.tank(-0.268, -0.112, 0.0255, 0.096, n=15, dome=0.5)
    for f in (-0.130, -0.246):
        m.lathe([(f - 0.007, 0.0250), (f - 0.007, 0.0295, 0.001), (f + 0.007, 0.0295, 0.001), (f + 0.007, 0.0250)], (0, 0.096, 0), FWD, "prop_print_red", 15, to=1)
    m.extrude([(-0.100, 0.060), (-0.100, 0.086), (-0.122, 0.068), (-0.250, 0.062), (-0.290, 0.040), (-0.290, 0.002), (-0.276, -0.006), (-0.264, 0.004), (-0.240, 0.044), (-0.130, 0.052)], -0.0075, 0.0075, "metal_black", r=0.006, k=1, b=0.002)
    m.wrap(rect(0.036, 0.016), (0, 0.1275, 0.150), (0, 0.1275, 0.232), RIGHT, UP, "prop_tape_black", r=0.006, band=0.021, tilt=0.4, caps=(1, 1), to=1)
    m.extrude([(-0.268, 0.122), (-0.268, 0.066), (-0.286, 0.040), (-0.286, 0.000), (-0.297, -0.002), (-0.297, 0.126)], -0.014, 0.014, "prop_print_red", r=0.003, k=1, b=0.001)
    m.extrude([(-0.297, 0.130), (-0.310, 0.130), (-0.320, 0.072), (-0.314, 0.000), (-0.302, -0.010), (-0.297, -0.006)], -0.019, 0.019, "rubber_black", r=0.006, k=1, b=0.004)
    m.decal("s_lick", (0.0235, 0.0675, 0.034), RIGHT, UP, 0.070), m.decal("tape_note2", (-0.0235, 0.0695, 0.036), LEFT, UP, 0.058, mat="prop_items")


# ---------------------------------------------------------------- tee cannon

def shirt_roll(m, f0, f1, r, at=(0, 0, 0), dir=FWD, color="red", band="plastic_white", n=18, to=9, bands=True):
    """T-shirt rolled up tight: a spiral end, soft waists under two rubber bands and a loose outer edge."""
    L, mat, at, d = f1 - f0, f"prop_cotton_{color}", np.asarray(at, float), unit(dir)
    prof = [(f0 - 0.001, r * 0.86), (f0, r * 0.93, 0.004), (f0 + 0.008, r, 0.007), (f0 + L * 0.27, r), (f0 + L * 0.31, r * 0.90), (f0 + L * 0.35, r), (f0 + L * 0.65, r), (f0 + L * 0.69, r * 0.90), (f0 + L * 0.73, r), (f1 - 0.008, r, 0.007), (f1, r * 0.93, 0.004), (f1 + 0.001, r * 0.86)]
    if m.lod:
        prof = [(f0, r * 0.94), (f1, r * 0.94)]
    m.lathe(prof, at, d, mat, n, k=3, to=to, crease=60)
    for f, s in ((f0, -1), (f1, 1)):
        m.disc(at + d * (f + s * (0.0009 if m.lod == 0 else 0)), d * s, r * (0.87 if m.lod == 0 else 0.94), name=f"roll_{color}", n=n, to=to)
    if m.lod == 0:  # the last layer ends in a visible hem
        u = kit.across(d)
        v = np.cross(d, u)
        c = u * math.cos(0.7) + v * math.sin(0.7)
        for a, b in ((0.008 / L, 0.28), (0.34, 0.66), (0.72, 1 - 0.008 / L)):
            m.rod(at + d * (f0 + L * a) + c * r, at + d * (f0 + L * b) + c * r, 0.0022, mat, 5)
    if bands and m.lod < 2:
        for q in (0.31, 0.69):
            m.lathe([(f0 + L * q - 0.0030, r * 0.90), (f0 + L * q, r * 0.965), (f0 + L * q + 0.0030, r * 0.90)], at, d, band, n, crease=90, to=min(to, 1))


def tee_cannon(m):
    """Shoulder-fired shirt cannon: a big red tube, an air bottle and a dial that you cannot miss."""
    m.grip()
    m.trigger()
    m.socket("grip", (0, 0, 0)), m.socket("muzzle", (0, 0.130, -0.545)), m.socket("sight", (-0.026, 0.222, -0.358))
    ax, R = 0.130, 0.060
    # Barrel with varsity bands, a rubber lip and a shirt waiting inside.
    m.lathe([(f, R) for f in ((-0.195, -0.170, -0.050, -0.008, 0.060, 0.325, 0.385, 0.490, 0.510) if m.lod == 0 else (-0.195, -0.170, 0.490, 0.510))], (0, ax, 0), FWD, "metal_red", 28)
    for f0, f1 in ((0.415, 0.440), (0.450, 0.458), (0.397, 0.405)):
        m.lathe([(f0, R + 0.0005), (f1, R + 0.0005)], (0, ax, 0), FWD, "plastic_white", 28, to=9 if f0 == 0.415 else 0).props(occlude=False)
    m.lathe([(0.505, R), (0.505, R + 0.0055, 0.002), (0.540, R + 0.0065, 0.004), (0.545, R - 0.001, 0.002), (0.530, 0.0530), (0.420, 0.0530), (0.420, 0)], (0, ax, 0), FWD, "rubber_black", 28, k=2)
    if m.lod == 0:  # only its rolled end shows
        m.lathe([(0.470, 0.0490), (0.508, 0.0490, 0.007), (0.516, 0.0456, 0.004), (0.517, 0.0421)], (0, ax, 0), FWD, "prop_cotton_red", 22, k=3, crease=60)
        m.disc((0, ax, -0.5169), FWD, 0.0426, name="roll_red", n=22)
    else:
        m.disc((0, ax, -0.515), FWD, 0.0520, name="roll_red" if m.lod == 1 else None, mat="prop_items" if m.lod == 1 else "prop_cotton_red", n=20)
    for s in (RIGHT, LEFT):
        m.decal_round("s_teecannon", (0, ax, 0), FWD, R, 0.202, s, 0.250, n=6, to=1)
    m.decal_round("s_freeshirts", (0, ax, 0), FWD, R + 0.0005, 0.427, UP, 0.066, h=0.0135, around=True, up=FWD, n=6)
    # Breech: screw cap with lugs, a brushed dome and the release valve.
    m.lathe([(-0.240, 0.044), (-0.236, R + 0.006, 0.004), (-0.190, R + 0.006, 0.002), (-0.190, R)], (0, ax, 0), FWD, "metal_black", 28)
    for i in range(8 if m.lod == 0 else 0):
        m.box((0.012, 0.009, 0.036), (0, R + 0.007, 0.212), "metal_black", r=0.002, b=0.0012, axis="z").rot("z", i * 45 + 22.5).move(0, ax, 0)
    m.lathe([(0.236, 0.050), (0.252, 0.0475, 0.006), (0.274, 0.036, 0.010), (0.284, 0.014), (0.284, 0)], (0, ax, 0), BACK, "metal_brushed", 24, k=2, crease=40)
    m.lathe([(0.280, 0.012), (0.296, 0.012, 0.001), (0.296, 0.008), (0.304, 0.008, 0.001), (0.304, 0)], (0, ax, 0), BACK, "brass", 10, to=1)
    m.decal("s_psi", (0, ax + 0.0565, 0.2395), BACK, UP, 0.034)
    # Rail, clamps and handles.
    m.tslot(-0.060, 0.378, (0, 0.056, 0), to=1)
    for f in (-0.030, 0.358):
        m.lathe([(f - 0.012, R), (f - 0.012, R + 0.0062, 0.0015), (f + 0.012, R + 0.0062, 0.0015), (f + 0.012, R)], (0, ax, 0), FWD, "prop_print_black", 28, to=1)
        m.box((0.034, 0.016, 0.024), (0, 0.066, -f), "prop_print_black", r=0.003, to=1)
        m.box((0.016, 0.014, 0.024), (0, ax + R + 0.011, -f), "prop_print_black", r=0.003, to=0)
        m.rod((-0.011, ax + R + 0.012, -f), (0.011, ax + R + 0.012, -f), 0.0026, "metal_brushed", 6, to=0)
    side_handle(m, 0.250, 0.046, -0.058, mat="prop_tape_white")
    # Foam saddle for the shoulder.
    top = arc(0, ax, R + 0.001, 235, 305, 6)
    m.extrude(top + [(0.044, 0.064), (0.040, 0.050), (0.0, 0.044), (-0.040, 0.050), (-0.044, 0.064)], -0.175, -0.066, "rubber_black", r=0.006, k=1, b=0.005, axis="z")
    m.extrude(rect(0.090, 0.004, 0, 0.0675), -0.180, -0.061, "prop_print_red", r=0.001, b=0.001, axis="z", to=0)
    # Air bottle on the right, away from the player's head.
    tx, ty = 0.094, 0.128
    m.tank(-0.176, 0.056, 0.0310, ty, tx, n=22, dome=0.6)
    for f in (-0.120, 0.004):
        m.lathe([(f - 0.007, 0.0305), (f - 0.007, 0.0345, 0.001), (f + 0.007, 0.0345, 0.001), (f + 0.007, 0.0305)], (tx, ty, 0), FWD, "prop_print_black", 22, to=1)
        m.box((0.020, 0.022, 0.014), (0.064, ty, -f), "prop_print_black", r=0.002, to=1)
    m.lathe([(0.176, 0.014), (0.190, 0.014, 0.001), (0.190, 0.009), (0.200, 0.009, 0.001), (0.200, 0)], (tx, ty, 0), BACK, "brass", 10, to=1)
    m.hose([(tx, ty, 0.198), (tx - 0.006, ty + 0.010, 0.232), (tx - 0.044, ty + 0.018, 0.262), (0.020, ax + 0.012, 0.268)], 0.0055, n=7, steps=4, to=1)
    m.decal_round("sticker_man", (tx, ty, 0), FWD, 0.0310, -0.058, RIGHT, 0.036, n=4)
    # The dial.
    m.gauge((0, 0.234, 0.036), (0, 0.30, 0.95), UP, 0.0345, 0.018, face="gauge_white", bezel="chrome", n=24, stem=(0, 0.188, 0.012))
    m.lathe([(0, 0.010), (0.010, 0.010, 0.001), (0.010, 0.007)], (0, 0.188, 0.012), UP, "brass", 6, to=0, crease=20)
    # Quick-release lever.
    m.lathe([(0, 0.013), (0.012, 0.012, 0.001), (0.012, 0)], (0, 0.189, -0.070), UP, "metal_brushed", 12, to=0)
    m.box((0.014, 0.005, 0.082), (0, 0.206, -0.096), "plastic_red", r=0.002, to=1).rot("x", 9, (0, 0.204, -0.070))
    # Ring sight.
    m.sweep(ring3((-0.026, 0.222, -0.358), 0.013, FWD, 16), 0.0016, "metal_black", 5, closed=True, to=0)
    m.rod((-0.022, 0.180, -0.358), (-0.026, 0.210, -0.358), 0.0022, "metal_black", 5, to=0)


# Weapons are always drawn while somebody holds them, so the last LOD has no limit.
WEAPON = dict(distances=(9, 32, 1e9), reach=0.10, trim=True)
MODELS = {
    "hockeyStick": (hockey_stick, WEAPON), "frostbite": (frostbite, WEAPON), "flurry": (flurry, WEAPON), "blizzard": (blizzard, WEAPON),
    "snowblower": (snowblower, WEAPON), "slapshot": (slapshot, WEAPON), "icicle": (icicle, WEAPON), "teeCannon": (tee_cannon, WEAPON),
}
