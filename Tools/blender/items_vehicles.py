"""The glider and the airship.

Glider: the origin is the middle of the harness bar, which the game puts at the hands (2.05 m above the feet).
Airship: the origin is on the cabin floor. Up to 40 players stand within 4.1 m fore and aft and 1.2 m to either side.
Its propellers and the lit lenses of its beacons are meshes of their own; the sockets of the ship say where they belong.
"""
import math

import numpy as np

import items_kit as kit
from items_kit import BACK, DOWN, FWD, RIGHT, UP, bend, curve, outline, rect, ribbon, ring3, unit, vec
from items_layout import strokes
from items_containers import up_facing


# ---------------------------------------------------------------- glider

SPAN, CHORD, LINE = 4.30, 1.50, 2.85      # metres; LINE is the radius of the arched wing around the bar
NOSE_CUT = 0.075                          # the lower skin starts here, which leaves the cells open in front
CELLS = "krrkkkrrk"                       # one letter per cell: black or red


def wing(q, s, upper):
    """Point of the wing. q runs from tip to tip in -1..1, s along the chord from the nose in 0..1."""
    a = q * SPAN / 2 / LINE
    c = CHORD * (1 - 0.26 * np.abs(q) ** 2.4)
    th = 0.215 * (1 - 0.35 * np.abs(q) ** 3)
    h = th * (2.6 * np.sqrt(np.clip(s, 0, 1)) - 1.6 * s - 1.0 * s ** 2) * 0.62 if upper else -th * 0.16 * np.sin(np.pi * np.clip(s, 0, 1)) ** 0.7
    r = LINE + h - 0.13 * s                 # nose up
    return np.stack([r * np.sin(a), r * np.cos(a), -CHORD * 0.46 + (CHORD - c) * 0.4 + c * s], -1)


def skin(q, s, upper, lift=0.0):
    """The wing with its cells puffed up by the wind."""
    u = ((q + 1) * len(CELLS) / 2) % 1.0
    puff = np.sin(np.pi * u) ** 0.8
    if upper:
        k = 0.040 * puff * np.sin(np.pi * np.clip(s * 0.93 + 0.05, 0, 1)) ** 0.6 + lift
    else:
        k = -0.026 * puff * np.sin(np.pi * np.clip((s - NOSE_CUT) / (1 - NOSE_CUT), 0, 1)) ** 0.6 - lift
    a = q * SPAN / 2 / LINE
    return wing(q, s, upper) + np.stack([np.sin(a), np.cos(a), 0 * a], -1) * np.asarray(k)[..., None]


def glider(m):
    """Ram-air wing with nine cells, lines to two risers and a taped bar."""
    m.socket("grip", (0.22, 0, 0)), m.socket("foregrip", (-0.22, 0, 0)), m.socket("canopy", (0, LINE, 0))
    n = len(CELLS)
    mats = {"k": "prop_canopy_black", "r": "prop_canopy_red"}
    nose = NOSE_CUT
    for i, c in enumerate(CELLS):
        q0, q1 = -1 + 2 * i / n, -1 + 2 * (i + 1) / n
        # Just inside the cell, so that the puff does not wrap around to the neighbour.
        across = lambda u: q0 + (q1 - q0) * np.clip(u, 1e-6, 1 - 1e-6)
        top = lambda u, v: skin(across(u), v ** 1.6, True)
        low = lambda u, v: skin(across(u), nose + (1 - nose) * v, False)
        size = SPAN / n
        up_facing(m.surface(top, 4, 11, mats[c], flip=False)).uv01(size, CHORD)
        b = up_facing(m.surface(low, 4, 6, mats[c], flip=False)).uv01(size, CHORD)
        b.N = -b.N
        b.orient()
        if m.lod < 2:  # dark inside of the cell and a white lip along its mouth
            a = [wing(np.array(q), np.array(0.16), t) for q, t in ((q0, True), (q1, True), (q1, False), (q0, False))]
            m.card(a[1], a[0], a[3], a[2], "prop_canopy_black")
            lip = [wing(np.array(q0 + (q1 - q0) * u), np.array(nose), False) for u in np.linspace(0, 1, 4)]
            m.sweep(lip, 0.007, "prop_canopy_white", 4, cap=False, to=0)
        if m.lod == 0:  # ribs
            for q in ((q0, q1) if i == n - 1 else (q0,)):
                s = np.linspace(0, 1, 9) ** 1.4
                P = np.stack([wing(np.full(9, q), s, True), wing(np.full(9, q), np.maximum(s, nose), False)])
                a = q * SPAN / 2 / LINE
                N = np.broadcast_to(vec(math.cos(a), -math.sin(a), 0), P.shape)
                m.add(kit.grid(P, N.copy(), np.stack([np.stack([s * CHORD, np.full(9, v)], 1) for v in (0, 0.2)]), "prop_canopy_black"))
    # Tip stabilisers hang down on both sides.
    for sgn in (1, -1):
        def fin(u, v):
            p = wing(np.full(np.shape(u), 1.0 * sgn), 0.05 + 0.93 * u, False)
            a = SPAN / 2 / LINE * sgn
            return p + np.stack([np.full(np.shape(u), math.cos(a) * 0.10 * sgn), np.full(np.shape(u), -0.40), 0 * u + 0.10], -1) * (v * np.sin(np.pi * (0.10 + 0.80 * u)))[..., None]
        m.surface(fin, 8, 3, "prop_canopy_red").uv01(CHORD, 0.4)
    # Large snowflake across the three black cells in the middle, above and below.
    for up in (True, False):
        w = 0.98
        f = lambda u, v: skin((0.5 - u) * 2 * w / SPAN, 0.20 + w / CHORD * v, up, (0.010, 0.016, 0.045)[m.lod])
        q = m.surface(f, *((14, 10), (8, 6), (3, 2))[m.lod], "prop_items_decal", flip=False, lod=False)
        if (q.N[:, 1].sum() > 0) != up:
            q.N = -q.N
            q.orient()
        q.rect("i_snowflake").props(occlude=False)
    # Lines gather at two riser rings.
    ring = {s: vec(s * 0.27, 0.52, 0.0) for s in (1, -1)}
    ribs = range(n + 1) if m.lod == 0 else (0, 2, 4, 5, 7, 9) if m.lod == 1 else (0, 3, 6, 9)
    for i in ribs:
        q = -1 + 2 * i / n
        s = 1 if q > 0 else -1
        k = ring[s]
        fork = k + (wing(np.array(q), np.array(0.45), False) - k) * 0.62
        ends = (0.12, 0.42, 0.74) if m.lod == 0 else (0.16, 0.70) if m.lod == 1 else (0.42,)
        r = (0.0036, 0.010, 0.026)[m.lod]    # about one pixel wide at the distance of each LOD, or they would flicker
        for e in ends:
            m.rod(wing(np.array(q), np.array(e), False), fork, r, "plastic_white", 3)
        m.rod(fork, k, r * 1.25, "plastic_white", 3)
    for s in (1, -1):  # brake lines to toggles beside the bar
        t = vec(s * 0.335, 0.105, 0.020)
        m.rod(wing(np.array(0.80 * s), np.array(0.985), False), t, (0.0032, 0.009, 0.024)[m.lod], "metal_red", 3)
        m.sweep(curve([t, t + (s * 0.018, -0.050, 0), t + (0, -0.075, 0), t + (-s * 0.018, -0.050, 0), t], 3), 0.0065, "prop_tape_red", 6, to=0)
        # Webbing, ring and harness.
        k = ring[s]
        m.sweep(ring3(k, 0.030, FWD, 16), 0.0055, "metal_brushed", 6, closed=True, to=1)
        for z in (-0.020, 0.020):
            p = np.array([k + (0, -0.028, 0), k + (0, -0.200, z), vec(s * 0.262, 0.012, z * 0.8)])
            m.sweep(p, None, "prop_tape_red", prof=outline(rect(0.030, 0.0030)), up=RIGHT, to=1 if z > 0 else 9)
        m.box((0.026, 0.046, 0.060), (s * 0.262, 0.0, 0), "prop_print_red", r=0.008, k=2, b=0.003, axis="x", to=1)
    # Bar.
    m.lathe([(-0.320, 0), (-0.320, 0.0190, 0.004), (-0.296, 0.0190, 0.004), (-0.294, 0.0125), (0.294, 0.0125), (0.296, 0.0190, 0.004), (0.320, 0.0190, 0.004), (0.320, 0)], (0, 0, 0), RIGHT, "metal_black", 14, k=2)
    c = [(0.0145 * math.cos(a), 0.0145 * math.sin(a)) for a in np.arange(kit.segs(12)) * 2 * math.pi / kit.segs(12)]
    for x in (-0.22, 0.22):
        m.wrap(c, (x - 0.062, 0, 0), (x + 0.036 if x > 0 else x + 0.062, 0, 0), FWD, UP, "prop_tape_white", r=0, band=0.022, tilt=0.4, caps=(1, 1), to=1)
    m.lathe([(-0.030, 0.0170, 0.002), (0.030, 0.0170, 0.002)], (0, 0, 0), RIGHT, "prop_print_red", 14, to=0)


# ---------------------------------------------------------------- airship

LENGTH, RADIUS, AXIS = 60.0, 8.1, 10.9     # hull size, and height of its axis above the cabin floor
NOSE = 0.36                                # share of the length in front of the widest section


def hull_r(t):
    a = np.clip((NOSE - t) / NOSE, 0, 1)
    b = np.clip((t - NOSE) / (1 - NOSE), 0, 1)
    return RADIUS * np.where(t < NOSE, np.sqrt(np.maximum(1 - a ** 2, 0)), np.maximum(1 - b ** 2.15, 0) ** 0.92)


def hull(t, phi, lift=0.0):
    """Point on the hull: t from nose to tail, phi around it from the belly (0) over +X. lift is measured outwards."""
    t = np.asarray(t, float)
    r = hull_r(t) * (1 + 0.006 * np.cos(np.asarray(phi) * 13)) + lift
    return np.stack([r * np.sin(phi), AXIS - r * np.cos(phi), (t - 0.44) * LENGTH + 0 * r], -1)


def on_hull(m, lines, place, w, lift, mat):
    """Lines 2 w wide lying on the hull. place turns page coordinates in metres into (t, phi)."""
    step = (0.8, 1.2, 2.4)[m.lod]             # long steps would cut through the round hull
    out, dt = kit.Part(mat=mat), 1e-3
    for line in lines:
        L, R = ribbon(line, w)
        for i in range(len(L) - 1):
            k = max(1, math.ceil(max(np.linalg.norm(L[i + 1] - L[i]), np.linalg.norm(R[i + 1] - R[i])) / step))
            f = np.linspace(0, 1, k + 1)[:, None]
            a, b = L[i] + (L[i + 1] - L[i]) * f, R[i] + (R[i + 1] - R[i]) * f
            G = np.stack([a + (b - a) * e for e in np.linspace(0, 1, 3 if m.lod == 0 else 2)])
            t, phi = place(G[..., 0], G[..., 1])
            P = hull(t, phi, lift)
            N = np.cross(hull(t + dt, phi, lift) - hull(t - dt, phi, lift), hull(t, phi + dt, lift) - hull(t, phi - dt, lift))
            N /= np.linalg.norm(N, axis=2)[..., None]
            if (N * (P - vec(0, AXIS, 0))).sum() < 0:
                N = -N
            out = out + kit.grid(P, N, np.stack([t * LENGTH, G[..., 1]], -1), mat)
    return m.add(out).props(occlude=False, ao=0.6)


def lettering(m, text, side, height, t_mid, lift, stroke, mat, base=0.17):
    """Letters on the flank of the hull. They read from left to right on both sides."""
    lines, _, total = strokes(text, base)
    r0, d = float(hull_r(np.array([t_mid]))[0]), 1 if side < 0 else -1
    place = lambda x, y: (t_mid + (x - total * height / 2) * d / LENGTH, side * (np.pi / 2 + 0.06 + (y - height / 2) / r0))
    return on_hull(m, [np.array(q, float) * height for q in lines], place, stroke * height / 2, lift, mat)


def snowflake(r):
    """Centrelines of a snowflake with six arms."""
    out = []
    for i in range(6):
        a = math.radians(60 * i)
        d = np.array([math.cos(a), math.sin(a)])
        out.append([d * r * 0.0, d * r])
        for q, l in ((0.46, 0.34), (0.74, 0.24)):
            for b in (a + math.radians(58), a - math.radians(58)):
                out.append([d * r * q, d * r * q + np.array([math.cos(b), math.sin(b)]) * r * l])
    return out


PROPELLERS = {"propeller_left": (-4.05, 1.70, 3.02), "propeller_right": (4.05, 1.70, 3.02), "propeller_tail": (0, AXIS, 34.15)}   # hubs


def propeller(m, r, blades):
    """Pushing propeller around the origin, its axis is Z. The game turns it. The white tips draw a ring in the air."""
    for i in range(blades):
        a = 2 * math.pi * i / blades
        rad, tan = vec(math.cos(a), math.sin(a), 0), vec(-math.sin(a), math.cos(a), 0)

        def section(q, w, twist):
            u = tan * math.cos(math.radians(twist)) + BACK * math.sin(math.radians(twist))
            return rect(w * r, 0.020 * r), rad * q * r, u, np.cross(rad, u)
        inner = [(0.10, 0.10, 62), (0.30, 0.20, 44), (0.62, 0.19, 27), (0.88, 0.135, 18)] if m.lod < 2 else [(0.10, 0.14, 50), (0.88, 0.14, 18)]
        m.loft([section(*q) for q in inner], "prop_airship_propeller", r=0.008 * r, k=1, cap=(0, 0), crease=60)
        m.loft([section(*q) for q in ((0.88, 0.135, 18), (0.97, 0.10, 16), (1.0, 0.05, 15))], "metal_white", r=0.008 * r, k=1, cap=(0, 1), crease=60)
    m.lathe([(-0.10 * r, 0), (-0.10 * r, 0.115 * r), (0.08 * r, 0.110 * r, 0.03 * r), (0.26 * r, 0.02 * r), (0.27 * r, 0)], (0, 0, 0), BACK, "metal_red", 18, k=2, crease=60)


def flash(m):
    """Lit lens of a beacon. The game shows it for a moment and takes it away again."""
    m.ball(0.200, (0, 0, 0), "led_red", 12)


def airship(m):
    """Blimp in ski goggles with a cabin that is open on both sides."""
    white, red, black = "prop_envelope_white", "prop_envelope_red", "prop_envelope_black"
    nu = (64, 40, 24)[m.lod]
    # Hull in coloured sections.
    for t0, t1, mat, n in ((0.0, 0.165, red, 12), (0.165, 0.190, black, 1), (0.190, 0.205, white, 1), (0.205, 0.765, white, 18), (0.765, 0.780, red, 1), (0.780, 0.795, white, 1), (0.795, 1.0, red, 8)):
        k = (lambda v, a=t0, b=t1: a + (b - a) * v) if t0 > 0 else (lambda v, b=t1: b * (1 - np.cos(v * np.pi / 2)))
        nv = n if m.lod == 0 else max(1, round(n * (0.6 if m.lod == 1 else 0.36)))
        q = m.surface(lambda u, v: hull(k(v), u * 2 * np.pi), nu, nv, mat, close_u=True, lod=False)
        q.uv01(52, (t1 - t0) * LENGTH)
    m.lathe([(0, 0.85), (0.10, 0.85, 0.04), (0.45, 0.34), (0.75, 0.30, 0.05), (0.75, 0)], hull(0.0, 0.0) + (0, 0, 0.30), FWD, "metal_black", 18, to=1)
    # Goggles: frame, mirrored visor and strap clips. (a, e) are directions seen from the middle of the nose section.
    c = vec(0, AXIS, (NOSE - 0.44) * LENGTH)

    def face(a, e, lift):
        d = np.stack([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)], -1)
        p = d * (RADIUS, RADIUS, NOSE * LENGTH)
        n = d / (RADIUS, RADIUS, NOSE * LENGTH)
        n = n / np.linalg.norm(n, axis=-1)[..., None]
        p = p + n * np.asarray(lift)[..., None]
        return c + p * (1, 1, -1)

    def visor(grow, lift, dome=0.0):
        def fn(u, v):
            s, t = 2 * u - 1, 2 * v - 1
            x, y = s * np.sqrt(1 - t * t * 0.32), t * np.sqrt(1 - s * s * 0.32)
            notch = 0.10 * np.exp(-(x / 0.16) ** 2) * np.clip(-y, 0, 1)
            e = np.clip(1 - np.maximum(np.abs(s), np.abs(t)) ** 6, 0, 1)
            return face(x * (0.86 + grow), 0.20 + (y + notch * 2.2) * (0.235 + grow), lift + dome * e)
        return fn
    if m.lod < 2:
        m.surface(visor(0.045, 0.05, 0.42), 26, 12, black)
        m.surface(visor(-0.002, 0.30, 0.30), 26, 12, "prop_visor")
        if m.lod == 0:
            u = np.linspace(0, 1, 27)[:-1]
            path = np.concatenate([np.stack([u, 0 * u], 1), np.stack([0 * u + 1, u], 1), np.stack([1 - u, 0 * u + 1], 1), np.stack([0 * u, 1 - u], 1)])
            m.sweep(visor(0.012, 0.42)(path[::2, 0], path[::2, 1]), 0.16, "metal_white", 6, closed=True)
    else:
        m.surface(visor(0.03, 0.12, 0.3), 26, 12, "prop_visor")
    # Tail fins, red with white tips.
    for i in range(4):
        a = math.radians(45 + 90 * i)
        d, z = vec(math.sin(a), -math.cos(a), 0), (0.86 - 0.44) * LENGTH
        base = vec(0, AXIS, 0)

        # The rudder is a part of its own. One looks between it and the fin onto the dark hinge spar.
        stations, hinge, w = ((2.6, 8.4, 0.95, 0.0), (7.4, 6.4, 0.62, 1.0), (8.6, 5.7, 0.50, 1.25)), 0.20, np.cross(d, BACK)
        side = lambda x: np.interp(x, (-0.50, -0.44, -0.25, 0.05, 0.50), (0, 0.36, 0.50, 0.44, 0.05))   # half the section, in chords and thicknesses

        def foil(part, o, ch, th, back):
            g, e = 0.045 / ch, 0.10 / ch            # e keeps the baked shade of the gap close to the gap
            xs, k = {"fin": ((-0.44, -0.25, 0.05, hinge - g - e, hinge - g), 1), "rudder": ((hinge + g, hinge + g + e, 0.50), 1), "spar": ((hinge - 1.5 * g, hinge + 1.5 * g), 0.55), "whole": ((-0.44, -0.25, 0.05, 0.50), 1)}[part]
            up = [(x * ch, side(x) * k * th) for x in xs]
            nose = [(-0.50 * ch, 0.0)] if xs[0] < -0.4 else []
            return nose + up + [(x, -y) for x, y in up[::-1]], base + d * o + BACK * (z + back), BACK, w
        for part in ("fin", "rudder", "spar") if m.lod < 2 else ("whole",):
            q = [foil(part, *st) for st in stations]
            if part == "spar":
                m.loft([q[0], foil(part, 8.4, 5.8, 0.52, 1.21)], black, cap=(0, 1), crease=60)
                continue
            m.loft(q[:2], red, cap=(0, 0), crease=60, smooth_ring=True), m.loft(q[1:], white, cap=(0, 1), crease=60, smooth_ring=True, b=(0, 0.14))
        for o in (4.3, 6.0, 7.9) if m.lod == 0 else ():
            ch, th, back = (np.interp(o, [q[0] for q in stations], [q[n] for q in stations]) for n in (1, 2, 3))
            for s in (1, -1):  # hinge straps
                p = lambda e: base + d * o + BACK * (z + back + hinge * ch + e) + w * s * (side(hinge + e / ch) * th - 0.004)
                m.loft([(rect(0.13, 0.030), p(e), d, w * s) for e in (-0.17, 0.17)], "metal_white", r=0.008, k=1, crease=60)
    # Name on both flanks, outlined in black.
    low, high = ((0.030, 0.065), (0.060, 0.120), (0.130, 0.240))[m.lod]  # above the coarser hull as well
    for s in (1, -1):
        lettering(m, "HUSKYFIGHT", s, 4.30, 0.485, low, 0.255, black), lettering(m, "HUSKYFIGHT", s, 4.30, 0.485, high, 0.165, red)
    back_of_hull(m, low, high)
    for name, at in PROPELLERS.items():
        m.socket(name, at, FWD)
    m.ball(0.13, (0, AXIS + 1.02, (1.0 - 0.44) * LENGTH - 1.1), "light_panel", 10, to=1)
    m.lathe([(-1.4, 0.3), (-1.4, 1.0), (0.5, 0.36, 0.1), (0.5, 0)], (0, AXIS, (1.0 - 0.44) * LENGTH), BACK, "metal_black", 16)
    cabin(m)


def back_of_hull(m, low, high):
    """What the camera sees from above: a snowflake between shoulder stripes, gas valves, a hatch, a beacon and handrails."""
    red, black = "prop_envelope_red", "prop_envelope_black"
    mid, r0 = 0.485, float(hull_r(np.array([0.485]))[0])
    place = lambda x, y: (mid + x / LENGTH, np.pi + y / r0)
    on_hull(m, snowflake(4.3), place, 0.42, low, black), on_hull(m, snowflake(4.3), place, 0.27, high, red)
    n = (18, 11, 6)[m.lod]
    for s in (1, -1):
        for a, w in ((0.98, 0.44), (0.905, 0.13)):
            m.surface(lambda u, v: hull(0.205 + 0.56 * v, np.pi + s * (a + (u - 0.5) * w / 8.1), low), 1, n, red, lod=False).props(occlude=False)
    if m.lod == 2:
        return
    top = lambda t: hull(t, np.pi)
    for t in (0.275, 0.690):
        m.lathe([(-0.12, 0.72), (0.07, 0.72, 0.03), (0.10, 0.60), (0.12, 0.52), (0.30, 0.46, 0.05), (0.42, 0.26, 0.05), (0.45, 0)], top(t), UP, "metal_white", 22, k=2)
        m.lathe([(0.02, 0.725), (0.02, 0.80, 0.02), (0.09, 0.80, 0.02), (0.09, 0.66)], top(t), UP, "metal_red", 22)
    p = top(0.325)
    m.box((1.30, 0.24, 1.70), p + (0, 0.02, 0), "metal_black", r=0.10, k=2, b=0.04, axis="y"), m.box((1.06, 0.10, 1.46), p + (0, 0.17, 0), "metal_white", r=0.08, k=2, b=0.03, axis="y")
    m.sweep(bend([p + (-0.18, 0.20, 0.45), p + (-0.18, 0.34, 0.45), p + (0.18, 0.34, 0.45), p + (0.18, 0.20, 0.45)], 0.05, 2), 0.028, "metal_red", 6, to=0)
    p = top(0.640)
    m.lathe([(-0.10, 0.26), (0.06, 0.26, 0.03), (0.10, 0.09, 0.03), (0.52, 0.07), (0.52, 0.17), (0.58, 0.17, 0.02), (0.58, 0)], p, UP, "metal_black", 14), m.ball(0.17, p + (0, 0.66, 0), "prop_beacon", 14)
    q = hull(0.300, 0.0)
    m.lathe([(-0.10, 0.26), (0.06, 0.26, 0.03), (0.10, 0.12, 0.03), (0.16, 0.12), (0.16, 0)], q, DOWN, "metal_black", 14), m.ball(0.17, q - (0, 0.22, 0), "prop_beacon", 14)
    m.socket("beacon_top", p + (0, 0.66, 0)), m.socket("beacon_belly", q - (0, 0.22, 0))
    for t0, t1 in ((0.232, 0.395), (0.578, 0.735)):
        for s in (1, -1):
            t = np.linspace(t0, t1, 6)
            foot = hull(t, np.pi + s * 0.135)
            m.sweep(np.concatenate([foot[:1], foot + (0, 0.62, 0), foot[-1:]]), 0.030, "metal_white", 6, to=0)
            for q in foot[1:-1]:
                m.rod(q - (0, 0.05, 0), q + (0, 0.62, 0), 0.030, "metal_white", 6, to=0)


def roof(m, W, L, y):
    """Upper side of the cabin roof: striped canvas between battens, a keel with a catwalk, and cables up to the hull."""
    hw, hl, r = W / 2, L / 2, 1.50
    half = lambda z: hw - r + np.sqrt(np.maximum(r * r - np.maximum(np.abs(z) - (hl - r), 0) ** 2, 0))
    rise = lambda x, z: 0.004 + 0.13 * (1 - (x / half(z)) ** 2) * np.sqrt(np.clip((hl - np.abs(z)) / 0.6, 0, 1))
    n = 9
    edge = np.linspace(-hl, hl, n + 1)
    for i in range(n):
        def bay(u, v):
            z = edge[i] + (edge[i + 1] - edge[i]) * v
            x = (2 * u - 1) * half(z)
            return np.stack([x, y + rise(x, z) - 0.030 * np.sin(np.pi * v) * (1 - (2 * u - 1) ** 4), z], -1)
        up_facing(m.surface(bay, 12, 4, "prop_canopy_red" if i % 2 == 0 else "prop_canopy_white", flip=False)).uv01(W, edge[1] - edge[0])
    for z in edge[1:-1]:
        x = np.linspace(-1, 1, 9 if m.lod == 0 else 5) * half(z)
        m.sweep(np.stack([x, y + rise(x, z) + 0.012, 0 * x + z], -1), 0.040, "metal_white", 6)
        for s in (1, -1):
            m.box((0.16, 0.05, 0.12), (s * (half(z) - 0.03), y + 0.022, z), "metal_black", r=0.01, to=0)
    # Keel: two flanged beams with bracing, planks to walk on, and what the crew keeps up here.
    k, ky = L - 2.3, y + 0.10
    for s in (1, -1):
        m.box((0.060, 0.460, k), (s * 0.640, ky + 0.23, 0), "metal_white", r=0.004, b=0)
        for q in (0.0, 0.460):
            m.box((0.220, 0.040, k), (s * 0.640, ky + q, 0), "metal_white", r=0.008, b=0.004, to=9 if q else 0)
    z = np.linspace(-k / 2 + 0.06, k / 2 - 0.06, 8)
    for i in range(8):
        m.rod((-0.62, ky + 0.42, z[i]), (0.62, ky + 0.42, z[i]), 0.034, "metal_white", 8)
        if i < 7 and i not in (1, 3, 6):
            m.rod((-0.62, ky + 0.42, z[i]), (0.62, ky + 0.42, z[i + 1]), 0.022, "metal_brushed", 6, to=1), m.rod((0.62, ky + 0.40, z[i]), (-0.62, ky + 0.40, z[i + 1]), 0.022, "metal_brushed", 6, to=1)
    for x in np.linspace(-0.46, 0.46, 5) if m.lod == 0 else (0.0,):
        m.box((0.215 if m.lod == 0 else 1.10, 0.040, k - 0.10), (x, ky + 0.10, 0), "wood_ply", r=0.006, b=0.004)
    m.box((0.86, 0.10, 0.86), (0, ky + 0.15, 0), "metal_red", r=0.06, k=2, b=0.02, axis="y"), m.box((0.24, 0.05, 0.05), (0, ky + 0.23, 0.26), "metal_black", r=0.01, to=0)
    for s in (1, -1):
        m.lathe([(-0.62, 0), (-0.62, 0.10, 0.04), (0.50, 0.13, 0.08), (0.62, 0.05, 0.02), (0.68, 0.05), (0.68, 0)], (s * 0.18, ky + 0.25, z[6] + 0.60), BACK, "prop_frost" if s > 0 else "metal_red", 14, k=2, to=1)
    if m.lod == 0:
        for j in range(3):
            m.sweep(ring3((0.05, ky + 0.17 + 0.075 * j, z[1] + 0.62), 0.31 - 0.03 * (j % 2), UP, 20), 0.040, "fabric_tan", 6, closed=True)
        for j, (x, q) in enumerate(((-0.24, 0.10), (0.22, 0.02), (-0.02, 0.44))):
            m.pillow(0.44, 0.30, 0.17, "fabric_tan", (x, ky + 0.12, z[3] - 1.10 + q), n=6, p=3.0, corner=0.3, low=0.0)
        o = outline([(-hw + 0.16, -hl + 0.16, r - 0.1), (hw - 0.16, -hl + 0.16, r - 0.1), (hw - 0.16, hl - 0.16, r - 0.1), (-hw + 0.16, hl - 0.16, r - 0.1)], 0, 5)
        P = np.stack([o.P[:-1, 0], np.full(len(o.P) - 1, y + 0.150), -o.P[:-1, 1]], -1)
        m.sweep(P, 0.020, "brass", 6, closed=True)
        for q in P[::3]:
            m.rod(q - (0, 0.15, 0), q, 0.014, "brass", 5)
    # Cables to load patches on the hull.
    for s in (1, -1):
        for z in (-4.3, -2.6, -0.9, 0.9, 2.6, 4.3):
            t, phi = 0.44 + z / LENGTH, s * 0.47
            m.surface(lambda u, v: hull(t + (v - 0.5) * 0.62 / LENGTH, phi + (u - 0.5) * 0.62 / 8.1, 0.03), 3, 3, "prop_envelope_red", lod=False).props(occlude=False)
            a, b = vec(s * (hw - 0.05), y + 0.02, z), hull(t, phi)
            m.rod(a, b, (0.024, 0.045, 0)[m.lod], "metal_black", 6)
            m.rod(a + (b - a) * 0.36, a + (b - a) * 0.60, 0.050, "metal_brushed", 8, 0.02, to=0)


def cabin(m):
    """Deck with railings, a roof on posts, warm bulbs and two engines on outriggers."""
    L, W, H = 11.4, 3.9, 2.62
    ends = lambda w, l, r: [(-w / 2, -l / 2, r), (w / 2, -l / 2, r), (w / 2, l / 2, r), (-w / 2, l / 2, r)]
    k = 6 if m.lod == 0 else 3
    m.extrude(ends(W, L, 1.5), -0.10, 0.0, "wood_ply", k=k, b=0, axis="y")
    m.extrude(ends(W + 0.16, L + 0.16, 1.58), -0.24, 0.035, "metal_red", k=k, b=0.03, axis="y", holes=[outline(ends(W, L, 1.5), 0, k).P[:-1]] if m.lod == 0 else (), cap=(1, 1 if m.lod == 0 else 0))
    # Belly under the deck, seen by everybody on the ground.
    m.loft([(ends(W + 0.05, L + 0.05, 1.5), (0, -0.22, 0), RIGHT, FWD), (ends(W * 0.92, L * 0.94, 1.45), (0, -0.48, 0), RIGHT, FWD), (ends(W * 0.66, L * 0.80, 1.1), (0, -0.72, 0), RIGHT, FWD), (ends(W * 0.30, L * 0.60, 0.5), (0, -0.84, 0), RIGHT, FWD)], "metal_white", k=k if m.lod < 2 else 2, cap=(0, 1), crease=75) if m.lod < 2 else m.box((W * 0.8, 0.5, L * 0.86), (0, -0.46, 0), "metal_white", r=0.3, axis="y")
    if m.lod < 2:
        m.box((0.30, 0.10, L * 0.66), (0, -0.87, 0), "metal_red", r=0.04, b=0.03, to=1)
    # Roof.
    m.extrude(ends(W + 0.30, L + 0.30, 1.65), H, H + 0.16, "metal_red", k=k, b=0.05, bk=2, axis="y")
    m.extrude(ends(W - 0.2, L - 0.4, 1.4), H - 0.02, H + 0.01, "metal_white", k=k, b=0, axis="y", cap=(1, 0), to=1)
    if m.lod < 2:
        roof(m, W + 0.14, L + 0.14, H + 0.16)
    # Posts and rails with a wide gap in the middle of each side.
    o = outline(ends(W - 0.10, L - 0.10, 1.45), 0, 6)
    u, P = o.U, np.stack([o.P[:, 0], np.zeros(len(o.P)), -o.P[:, 1]], 1)
    at = lambda s: np.stack([np.interp(s % u[-1], u, P[:, j]) for j in range(3)], -1)
    per = u[-1]
    s = np.linspace(0, per, 2001)                   # the middle of each side stays open
    g0, g1 = sorted(s[np.argmin(np.linalg.norm(at(s) - vec(sx * (W - 0.10) / 2, 0, 0), axis=1))] for sx in (1, -1))
    half = 0.95
    runs = [(g0 + half, g1 - half), (g1 + half, g0 + per - half)]
    for a, b in runs:
        n = (34, 14, 6)[m.lod]
        s = np.linspace(a, b, n)
        for y, r, mat, to in ((1.080, 0.034, "wood_oak", 9), (0.720, 0.016, "metal_white", 1), (0.400, 0.016, "metal_white", 1), (0.100, 0.016, "metal_white", 0)):
            m.sweep(at(s) + (0, y, 0), r, mat, 8, to=to)
        posts = np.linspace(a, b, 9 if m.lod == 0 else 5)
        for j, q in enumerate(posts):
            p = at(q)
            tall = j % 2 == 0
            m.rod(p + (0, -0.02, 0), p + (0, H if tall else 1.08, 0), 0.040 if tall else 0.022, "metal_white", 10 if tall else 6, to=9 if tall else 0)
        # Striped weather cloth between the rails, below eye level.
        if m.lod < 2:
            s = np.linspace(a + 0.12, b - 0.12, 41 if m.lod == 0 else 21)
            q = at(s)
            pw = np.stack([q + (0, 0.985, 0), q + (0, 0.16, 0)])
            nn = np.gradient(q, axis=0)
            nn = np.stack([nn[:, 2], 0 * nn[:, 0], -nn[:, 0]], 1)
            nn /= np.linalg.norm(nn, axis=1)[:, None]
            nn = nn if (nn * q).sum() > 0 else -nn
            uv = np.stack([np.stack([s, np.full(len(s), v)], 1) for v in (0, 0.8)])
            cloth = kit.grid(pw, np.stack([nn, nn]), uv, "prop_canopy_red")
            col = np.arange(len(cloth.T)) % (len(s) - 1)
            alt = cloth.copy()
            pick = (col // (2 if m.lod == 0 else 1)) % 2 == 1
            alt.mat, alt.T, cloth.T = "prop_canopy_white", alt.T[pick], cloth.T[~pick]
            m.add(cloth), m.add(alt)
    # Fairy lights under the edge of the roof.
    if m.lod < 2:
        s = np.linspace(0, per, 97 if m.lod == 0 else 33)
        q = at(s) + np.stack([0 * s, H - 0.10 - 0.09 * np.abs(np.sin(s / per * np.pi * 16)), 0 * s], 1)
        m.sweep(q, 0.010, "plastic_black", 3, cap=False, to=0)
        for p in q[::3 if m.lod == 0 else 2]:
            m.ball(0.052, p - (0, 0.055, 0), "prop_glow_warm", 8 if m.lod == 0 else 6, (1, 1.3, 1))
        for z in (-3.7, 0.0, 3.7):  # ceiling lamps
            m.lathe([(0, 0.30), (0.05, 0.30, 0.02), (0.07, 0.25, 0.01)], (0, H - 0.015, z), DOWN, "brass", 20, to=0)
            m.lathe([(0, 0.25), (0.055, 0.25, 0.02), (0.085, 0.16, 0.03), (0.09, 0)], (0, H - 0.015, z), DOWN, "light_warm", 20)
    # Helm and a bell in the bow.
    if m.lod == 0:
        m.box((0.70, 1.00, 0.50), (0, 0.50, -L / 2 + 0.90), "metal_black", r=0.10, k=2, b=0.03, axis="y")
        m.sweep(ring3((0, 1.18, -L / 2 + 1.22), 0.34, (0, 0.25, 1), 22), 0.026, "wood_oak", 7, closed=True)
        for i in range(8):
            a = math.pi * i / 4
            p = vec(math.cos(a), math.sin(a) * 0.97, -math.sin(a) * 0.24)
            c = vec(0, 1.18, -L / 2 + 1.22)
            m.rod(c + p * 0.03, c + p * 0.44, 0.014, "wood_oak", 6)
        m.gauge((-0.20, 1.005, -L / 2 + 0.93), UP, FWD, 0.09, 0.02), m.gauge((0.20, 1.005, -L / 2 + 0.93), UP, FWD, 0.09, 0.02, face="gauge_white")
        m.lathe([(0, 0.02), (0.03, 0.06, 0.02), (0.16, 0.085), (0.20, 0.13, 0.004), (0.20, 0.115), (0.05, 0.04)], (0.75, H - 0.12, -L / 2 + 1.0), DOWN, "brass", 18)
        for s in (1, -1):  # this way out
            for z in (-0.55, 0.0, 0.55):
                m.decal("i_chevrons", (s * (W / 2 - 0.62), 0.0, z), UP, FWD * s, 1.00, lift=0.004)
    # Engines on outriggers, with their propellers behind.
    for s in (1, -1):
        c = vec(s * 4.05, 1.70, 1.9)
        m.lathe([(-1.05, 0), (-1.05, 0.10), (-0.85, 0.36, 0.12), (0.10, 0.46, 0.4), (0.85, 0.34, 0.2), (1.02, 0.22), (1.02, 0)], c, BACK, "metal_red", 22, k=3, crease=50)
        m.lathe([(-0.50, 0.448), (-0.50, 0.468), (-0.34, 0.480), (-0.34, 0.455)], c, BACK, "metal_white", 22, to=1)
        for z, y0, y1 in ((-0.35, 0.10, 0.22), (0.45, 0.10, 0.22)):
            m.sweep([vec(s * (W / 2 + 0.02), H + 0.05, 1.9 + z * 1.5), c + (-s * 0.30, y1, z)], 0.065, "metal_white", 8)
            m.sweep([vec(s * (W / 2 + 0.02), -0.12, 1.9 + z * 1.5), c + (-s * 0.30, -y0 * 2, z)], 0.055, "metal_white", 8, to=1)
        for p, r in ((c + (s * 0.40, 0.20, -0.2), 0.085), (vec(s * 7.95, AXIS - 0.9, -3.6), 0.11)):  # red to port, green to starboard, on the engine and on the hull
            m.ball(r, p, "led_red" if s < 0 else "prop_led_green", 10, to=1)
    m.solid((0, -0.12, 0), (W, 0.24, L), 3)


MODELS = {
    "glider": (glider, dict(distances=(16, 60, 1e9), reach=0.25, grime=0.1)),
    "airship": (airship, dict(distances=(90, 350, 1e9), reach=1.6, rays=40, grime=0.12)),
    "airship_propeller": (lambda m: propeller(m, 1.35, 3), dict(distances=(90, 350, 1e9), reach=0.3, grime=0.05)),
    "airship_propeller_tail": (lambda m: propeller(m, 1.70, 4), dict(distances=(90, 350, 1e9), reach=0.3, grime=0.05)),
    "airship_flash": (flash, dict(distances=(1e9,), reach=0.1, grime=0, wear=0)),
}
