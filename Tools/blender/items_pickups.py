"""Throwables, healing items, armour, ammunition packs and projectiles.

Throwables and healing items are modelled around the right hand (origin at the grip, -Z forward). Armour and
ammunition stand on the floor with the origin under their centre. Projectiles are centred and fly towards -Z.
"""
import math

import numpy as np

import items_kit as kit
from items_kit import BACK, DOWN, FWD, LEFT, RIGHT, UP, bend, bez, circle, curve, noise3, outline, rect, ring3, unit, vec
from items_weapons import PUCK_H, PUCK_R, ice_lance, puck, shirt_roll, valve


def hoop(m, center, r, axis, w, t, mat, n=26, to=9, a0=0, a1=360, start=None):
    """Flat band bent into a ring, its width along the axis."""
    p = ring3(center, r, axis, n, a0, a1, start)
    return m.sweep(p, None, mat, closed=abs(a1 - a0) >= 360, prof=outline(rect(w, t)), up=(p - np.asarray(center, float)) / r, to=to)


def bow(m, at, normal, up, size, mat="prop_nylon_red", w=0.02, tails=True):
    """Ribbon bow: two loops, a knot and two tails."""
    n, u, at = unit(normal), unit(up), np.asarray(at, float)
    s = np.cross(u, n)
    t = 0.0012
    for q in (1, -1):
        d = s * q
        loop = curve([at + n * 0.004, at + d * size * 0.45 + u * size * 0.20 + n * size * 0.10, at + d * size * 0.95 + u * size * 0.24 + n * size * 0.24, at + d * size * 1.02 + u * size * 0.02 + n * size * 0.30, at + d * size * 0.62 - u * size * 0.05 + n * size * 0.22, at + n * 0.008], 4)
        up3 = np.gradient(loop, axis=0)
        across_ = np.array([unit(np.cross(unit(g), unit(u * 0.55 + n * 0.85))) for g in up3])
        side = np.array([unit(np.cross(a, unit(g))) for a, g in zip(across_, up3)])
        m.sweep(loop, None, mat, prof=outline(rect(w, t)), up=side, cap=False)
        if tails:
            tail = curve([at, at + d * size * 0.22 - u * size * 0.40 + n * 0.012, at + d * size * 0.42 - u * size * 0.75 + n * 0.004, at + d * size * 0.60 - u * size * 1.15 + n * 0.010], 4)
            m.sweep(tail, None, mat, prof=outline(rect(w * 0.85, t)), up=n, to=1)
    m.ball(w * 0.55, at + n * w * 0.35, mat, 10, (0.9, 0.85, 0.7) if abs(n[2]) > 0.5 else (0.9, 0.7, 0.85))


# ---------------------------------------------------------------- throwables

def slush_bomb(m):
    """A swing-top bottle blown into a ball: glowing slush in a printed cage, closed by a wire bail."""
    m.socket("grip", (0, 0, 0))
    R = 0.045
    if m.lod == 0:
        p = m.ball(R * 0.945, (0, 0, 0), "prop_frost", 28)
        level = 0.024
        p.warp(lambda P: np.where((P[:, 1] > level)[:, None], np.stack([P[:, 0], level + 0.0016 * np.sin(P[:, 0] * 210) * np.cos(P[:, 2] * 170), P[:, 2]], 1), P))
        p.uv01(2, 1)
        for i, (x, z) in enumerate(((0.012, 0.008), (-0.014, 0.004), (0.002, -0.016), (-0.004, 0.018), (0.019, -0.009))):
            m.box((0.012, 0.012, 0.012), (0, 0, 0), "prop_ice", r=0.0015, b=0.0015).rot("x", 25 + i * 40).rot("z", 30 + i * 57).move(x, level + 0.001, z)
        m.ball(R, (0, 0, 0), "prop_clear", 32)
    else:
        m.ball(R, (0, 0, 0), "prop_frost", 24).uv01(2, 1)
    # Cage of three hoops between a collar and a rubber foot.
    for a in (0, 60, 120):  # leaves the front and the back free for the name
        hoop(m, (0, 0, 0), R + 0.0012, vec(math.sin(math.radians(a)), 0, math.cos(math.radians(a))), 0.0075, 0.0044, "prop_print_red", 32, start=UP, to=9 if a == 0 else 1)
    m.lathe([(R - 0.010, 0.0300), (R - 0.008, 0.0310, 0.001), (R - 0.0035, 0.0245), (R + 0.002, 0.0180, 0.002), (R + 0.007, 0.0165, 0.001), (R + 0.007, 0.0120)], (0, 0, 0), UP, "prop_print_red", 20)
    m.lathe([(R - 0.012, 0.0285), (R - 0.006, 0.0262, 0.001), (R + 0.0045, 0.0220, 0.002), (R + 0.0045, 0)], (0, 0, 0), DOWN, "rubber_black", 20)
    for s in (FWD, BACK):
        m.decal_round("s_slush_k", (0, 0, 0), UP, R + 0.0002, -0.002, s, 0.0345, around=True, n=5, to=1)
    # Porcelain stopper with its gasket and the wire that holds it down.
    y = R + 0.007
    m.lathe([(y - 0.001, 0.0118), (y + 0.0045, 0.0118)], (0, 0, 0), UP, "prop_frost", 14, to=0).uv01(1, 0.2)
    m.lathe([(y + 0.0040, 0.0125), (y + 0.0040, 0.0142, 0.0012), (y + 0.0080, 0.0142, 0.0012), (y + 0.0080, 0.0120)], (0, 0, 0), UP, "plastic_red", 16, to=1)
    m.lathe([(y + (0.0078 if m.lod < 2 else -0.002), 0.0130, 0.001), (y + 0.0130, 0.0130, 0.0035), (y + 0.0185, 0.0075, 0.004), (y + 0.0200, 0)], (0, 0, 0), UP, "plastic_white", 16, k=2)
    w = lambda pts, r=0.0013, to=0: m.sweep(bend(pts, 0.004, 3), r, "metal_brushed", 5, to=to)
    w([(-0.0185, y - 0.004, 0), (-0.0175, y + 0.0105, 0), (-0.0075, y + 0.0185, 0), (0.0075, y + 0.0185, 0), (0.0175, y + 0.0105, 0), (0.0185, y - 0.004, 0)], to=1)
    w([(-0.0200, y - 0.0035, 0.0), (-0.0205, y + 0.0040, -0.012), (-0.0180, y - 0.0060, -0.0330), (0.0180, y - 0.0060, -0.0330), (0.0205, y + 0.0040, -0.012), (0.0200, y - 0.0035, 0.0)])
    for q in (1, -1):
        m.lathe([(0.0155, 0), (0.0155, 0.0038, 0.0006), (0.0212, 0.0038, 0.0006), (0.0212, 0)], (0, y - 0.0040, 0), RIGHT * q, "brass", 8, to=0)


def steam_can(m):
    """A can of tunnel steam: labelled body, vented shoulder and a red hand wheel."""
    m.socket("grip", (0, 0, 0))
    r = 0.033
    m.lathe([(-0.062, 0), (-0.062, 0.0285), (-0.0585, r - 0.0005, 0.002), (-0.047, r - 0.0005)], (0, 0, 0), UP, "metal_brushed", 24)
    m.lathe([(-0.0475, r), (0.0340, r)], (0, 0, 0), UP, "prop_items_gloss", 24, start=RIGHT).rect("label_steam", flip=True)
    m.lathe([(0.0335, r - 0.0005), (0.0385, r + 0.0014, 0.001), (0.0420, r + 0.0014, 0.001), (0.0435, r - 0.001), (0.0530, 0.0235, 0.006), (0.0565, 0.0120, 0.002), (0.0565, 0)], (0, 0, 0), UP, "metal_brushed", 24)
    for i in range(10 if m.lod == 0 else 0):
        a = math.radians(i * 36)
        d = unit((math.cos(a) * 0.62, 1, math.sin(a) * 0.62))
        c = vec(math.cos(a) * 0.0268, 0.0498, math.sin(a) * 0.0268)
        m.lathe([(0.0006, 0.0031), (0.0008, 0)], c, d, "rubber_black", 8)
    m.lathe([(0.0560, 0.0095), (0.0640, 0.0095, 0.001), (0.0640, 0.0060), (0.0720, 0.0050, 0.001), (0.0720, 0)], (0, 0, 0), UP, "brass", 6, crease=20)
    if m.lod == 0:
        valve(m, (0, 0.064, 0), UP, r=0.0185)
    else:
        m.lathe([(0.0710, 0), (0.0710, 0.0195), (0.0765, 0.0195), (0.0765, 0)], (0, 0, 0), UP, "plastic_red", 16)
    # Whistle bent over the shoulder.
    m.sweep(bend([(0, 0.0605, 0), (0.0205, 0.0605, 0), (0.0205, 0.0800, 0)], 0.007, 3), 0.0032, "prop_copper", 7, to=0)
    m.lathe([(0, 0.0032), (0.001, 0.0058, 0.0005), (0.013, 0.0058, 0.0005), (0.013, 0.0040), (0.004, 0.0038), (0.004, 0)], (0.0205, 0.0790, 0), UP, "brass", 10, to=0)


def squeaky_toy(m):
    """Vinyl lobster with googly eyes and rubber bands on its claws."""
    m.socket("grip", (0, 0, 0.004))
    red = "plastic_red"
    egg = lambda at, s, n=14, to=9: m.ball(1.0, (0, 0, 0), red, n, s, to=to).move(*at)
    egg((0, 0.002, -0.010), (0.0215, 0.0185, 0.0370), 18)
    m.lathe([(0, 0.0065), (0.010, 0.0035), (0.0165, 0.0012, 0.001), (0.017, 0)], (0, 0.0085, -0.038), (0, 0.45, -1), red, 8, to=0, crease=60)
    # Tail segments curl up towards the fan.
    for i in range(5):
        t = i / 4
        egg((0, 0.0005 + 0.006 * t * t, 0.026 + 0.0118 * i), (0.0185 - 0.0062 * t, 0.0150 - 0.0048 * t, 0.0098), 14).rot("x", -10 * t, (0, 0, 0.03))
    for a in (-58, -29, 0, 29, 58):
        egg((0, 0, 0.0145), (0.0078, 0.0032, 0.0165), 8, to=9 if abs(a) != 29 else 1).rot("y", a).rot("x", -14).move(0, 0.0065, 0.0755)
    for s in (1, -1):
        # Arm, claw with thumb, and the band that keeps it shut.
        m.sweep(curve([(s * 0.014, 0.002, -0.022), (s * 0.034, 0.004, -0.020), (s * 0.046, 0.002, -0.036), (s * 0.044, 0.001, -0.056)], 3), np.linspace(0.0052, 0.0060, 10 if m.lod == 0 else 7 if m.lod == 1 else 4), red, 8)
        g = m.mark()
        k = 1.12 if s > 0 else 0.94  # crusher and cutter claw
        egg((0, 0, -0.022), (0.0150 * k, 0.0098, 0.0260 * k), 14)
        egg((-s * 0.0125, 0, -0.030), (0.0062, 0.0066, 0.0185), 10).rot("y", s * 14, (-s * 0.0125, 0, -0.012))
        m.lathe([(-0.0035, 0.0165 * k), (-0.0030, 0.0177 * k, 0.001), (0.0030, 0.0177 * k, 0.001), (0.0035, 0.0165 * k)], (0, 0, 0), FWD, "plastic_blue", 18, to=1, closed=True).scale((1.10, 0.60, 1)).move(-s * 0.0030, 0, -0.020)
        m.group(g).rot("y", s * 12).move(s * 0.042, 0.002, -0.058)
        # Legs.
        for i, z in enumerate((-0.012, 0.002, 0.014)):
            m.sweep(curve([(s * 0.015, -0.006, z), (s * 0.030, 0.000, z + 0.002 + i * 0.004), (s * 0.038, -0.014, z + 0.004 + i * 0.006)], 3), np.linspace(0.0036, 0.0020, 7 if m.lod == 0 else 5 if m.lod == 1 else 3), red, 5, to=1)
        # Eyes look different ways.
        m.rod((s * 0.0085, 0.012, -0.036), (s * 0.0100, 0.0195, -0.0405), 0.0040, red, 7, to=0)
        m.ball(0.0088, (s * 0.0105, 0.0235, -0.0425), "plastic_white", 12, to=9)
        d = unit((s * 0.30, 0.55, -0.80) if s > 0 else (-0.55, -0.05, -0.85))
        m.ball(0.0046, vec(s * 0.0105, 0.0235, -0.0425) + d * 0.0052, "plastic_black", 10, to=1)
        m.sweep(curve([(s * 0.007, 0.010, -0.043), (s * 0.016, 0.022, -0.062), (s * 0.036, 0.034, -0.060), (s * 0.050, 0.036, -0.036)], 3), np.linspace(0.0017, 0.0009, 10 if m.lod == 0 else 7 if m.lod == 1 else 4), red, 4, to=1)
    m.sweep(curve([(-0.0085, 0.0040, -0.0432), (-0.004, 0.0002, -0.0462), (0.004, 0.0002, -0.0462), (0.0085, 0.0040, -0.0432)], 3), 0.0010, "plastic_black", 4, to=0)
    m.lathe([(0, 0.0080), (0.0022, 0.0075, 0.0008), (0.0022, 0.0030), (0.0010, 0.0026), (0.0010, 0)], (0, -0.0160, -0.006), DOWN, "plastic_white", 12, to=0)


# ---------------------------------------------------------------- healing

def iced_coffee(m):
    """Clear cup with a paper sleeve, ice and a red straw. The hand holds the sleeve."""
    m.socket("grip", (0, 0, 0))
    y0, y1, r0, r1 = -0.064, 0.062, 0.0310, 0.0435
    rad = lambda y: r0 + (r1 - r0) * (y - y0) / (y1 - y0)
    level = 0.046
    # Clear plastic against a liquid just looks like glossy liquid, so only the rest of the cup is glass.
    m.lathe([(y0, 0), (y0, r0 - 0.001, 0.002), (level, rad(level))], (0, 0, 0), UP, "prop_items_gloss", 28).rect("coffee", flip=True)
    if m.lod == 0:
        m.disc((0, level, 0), UP, rad(level) - 0.0006, "prop_items_gloss", "coffee_top", n=28)
        m.lathe([(level, rad(level)), (y1, r1)], (0, 0, 0), UP, "prop_clear", 28)
        for i, (x, z) in enumerate(((0.016, -0.012), (-0.017, -0.010), (0.004, 0.019), (-0.013, 0.016), (0.022, 0.010))):
            m.box((0.0165, 0.0165, 0.0165), (0, 0, 0), "prop_ice", r=0.0025, b=0.0025).rot("x", 18 + i * 31).rot("z", 12 + i * 47).move(x, level + 0.001 + 0.002 * (i % 2), z)
    else:
        m.lathe([(level, rad(level)), (y1, r1), (y1, 0)], (0, 0, 0), UP, "ice_frost", 24)
    # Sleeve.
    a, b = -0.036, 0.028
    m.lathe([(a, rad(a) + 0.0006), (b, rad(b) + 0.0006)], (0, 0, 0), UP, "prop_items", 28).rect("label_sleeve", flip=True)
    m.lathe([(b, rad(b) + 0.0010), (b, rad(b) - 0.0004)], (0, 0, 0), UP, "cardboard", 28, to=0), m.lathe([(a, rad(a) - 0.0004), (a, rad(a) + 0.0010)], (0, 0, 0), UP, "cardboard", 28, to=0)
    # Lid with a rolled rim, a raised ring and the straw through its slot.
    m.lathe([(y1 - 0.003, r1 + 0.0002), (y1 - 0.003, r1 + 0.0024, 0.0012), (y1 + 0.004, r1 + 0.0024, 0.0014), (y1 + 0.004, r1 - 0.0010)] + [(y1 - 0.003, r1 - 0.0010)] * (m.lod == 0), (0, 0, 0), UP, "plastic_white", 28)
    m.lathe([(y1 + 0.0035, r1 - 0.0005), (y1 + 0.0085, r1 - 0.0060, 0.002), (y1 + 0.0085, 0)], (0, 0, 0), UP, "prop_clear" if m.lod == 0 else "plastic_white", 28)
    p, q = vec(0.004, level - 0.030, 0.006), vec(-0.010, 0.128, -0.012)
    d = unit(q - p)
    m.lathe([(0, 0), (0, 0.0040), (np.linalg.norm(q - p), 0.0040), (np.linalg.norm(q - p), 0.0032), (np.linalg.norm(q - p) - 0.010, 0.0031), (np.linalg.norm(q - p) - 0.010, 0)], p, d, "plastic_red", 12)


def pizza_slice(m):
    """Pepperoni slice in a checked paper tray. The palm is under the tray and the tip points away."""
    m.socket("grip", (0, 0, 0)), m.socket("foregrip", (-0.085, 0.015, 0.02))
    # Tray: flared walls folded from one sheet.
    a, b, h, f = 0.074, 0.098, 0.030, 0.018
    lo = [vec(-a, 0, -b), vec(a, 0, -b), vec(a, 0, b), vec(-a, 0, b)]
    hi = [p + vec(math.copysign(f, p[0]), h, math.copysign(f, p[2])) for p in lo]
    m.card(lo[3], lo[2], lo[1], lo[0], name="paper_check", sv=1, both=True)
    for i in range(4):
        j = (i + 1) % 4
        L = np.linalg.norm(lo[i] - lo[j])
        m.card(hi[j], hi[i], lo[i], lo[j], name="paper_check", su=min(1, L / 0.196), sv=0.19, both=True)
    if m.lod == 0:
        m.sweep(bend(hi + [hi[0]], 0.006, 2)[:-1], 0.0011, "paper_white", 4, closed=True)
    # Slice: cheese top with a gentle sag, sides showing the layers, and a baked crust.
    L, W, z0, y0 = 0.172, 0.128, 0.078, 0.005
    k = 10 if m.lod == 0 else 5 if m.lod == 1 else 2
    n = 8 if m.lod == 0 else 4 if m.lod == 1 else 2
    half = lambda v: W / 2 * (1 - v) + 0.005 * np.sqrt(np.clip(1 - v, 0, 1))
    hump = lambda x, z: 0.0125 + 0.0016 * np.sin(x * 160 + 1) * np.cos(z * 130) + 0.0010 * np.sin(z * 260 + x * 90)
    sag = lambda v: 0.006 * np.sin(v * 3.1) + 0.005 * v

    def top(u, v):
        x = (2 * u - 1) * half(v)
        z = z0 - L * v
        e = np.clip((1 - np.abs(2 * u - 1)) * 6, 0, 1) ** 0.5
        return np.stack([x, y0 + sag(v) + hump(x, z) * (0.86 + 0.14 * e), z], -1)
    p = m.surface(top, n, k, "prop_items", lod=False, flip=False)
    if p.N[:, 1].sum() < 0:
        p.N = -p.N
        p.orient()
    p.S = np.stack([0.5 + p.P[:, 0] / W * 0.94, 0.04 + 0.92 * (z0 - p.P[:, 2]) / L], 1)
    p.rect("pizza_top")
    v = np.linspace(0, 1, k + 1)
    for s in (0.0, 1.0):  # sides
        T = top(np.full(k + 1, s), v)
        B = T.copy()
        B[:, 1] = y0 + sag(v)
        B[:, 0] *= 0.97
        P = np.stack([T, B])
        out = np.tile(unit((math.copysign(L, s - 0.5), 0, -W / 2)), (2, k + 1, 1))
        st = np.stack([np.stack([v, np.full(k + 1, q)], 1) for q in (0, 1)])
        m.add(kit.grid(P, out, st, "prop_items", None, st)).rect("pizza_side")
    c = curve([(-W * 0.53, 0.0115, z0 - 0.007), (-W * 0.30, 0.0130, z0 + 0.0025), (0, 0.0135, z0 + 0.0055), (W * 0.30, 0.0130, z0 + 0.0025), (W * 0.53, 0.0115, z0 - 0.007)], 5)
    q = m.sweep(c, 0.0108 * (1 + 0.10 * np.sin(np.arange(len(c)) * 1.9)), "prop_items", 12, up=UP)
    q.scale((1, 0.92, 1), (0, 0.012, 0)).move(0, y0 - 0.003, 0).rect("crust")
    if m.lod < 2:
        at = [(-0.026, 0.026, 0), (0.026, 0.038, 0), (0.004, -0.008, 0), (-0.013, -0.044, 0), (0.035, 0.004, 1), (-0.040, 0.054, 1)]
        for i, (x, z, cut) in enumerate(at if m.lod == 0 else at[:4]):
            vv = (z0 - z) / L
            y = y0 + float(sag(np.array(vv))) + 0.0135
            r = 0.0125 if not cut else 0.010
            m.lathe([(0, r), (0.0024, r * 0.97, 0.0008), (0.0024, r * 0.86)], (x, y, z), UP, "prop_items", 14, to=0).rect("swatch_red").props(var=0.0)
            m.disc((x, y + 0.0022, z), unit((0.05 * (-1) ** i, 1, 0.06)), r * 0.93, "prop_items_gloss", "pepperoni", n=14)
        for i, (x, z) in enumerate(((0.012, 0.016), (-0.006, 0.050), (-0.022, -0.012), (0.012, -0.030))) if m.lod == 0 else ():
            y = y0 + float(sag(np.array((z0 - z) / L))) + 0.0150
            m.lathe([(0, 0), (0.004, 0.0032), (0.009, 0.0030), (0.014, 0)], (0, 0, -0.007), BACK, "prop_items", 6, crease=70).scale((1, 0.24, 1)).rect("swatch_green").rot("y", i * 71 + 20).move(x, y, z)


def care_package(m):
    """Box from home: ribbon, bow, a knitted blanket and a mug wrapped for the trip. Held by its two short sides."""
    w, h, d, t = 0.290, 0.165, 0.200, 0.004
    cx = -w / 2 - 0.006
    m.socket("grip", (0, 0, 0)), m.socket("foregrip", (2 * cx, 0, 0))
    g = m.mark()
    y0 = -h / 2
    # Box with open flaps.
    ring = [(-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2)]
    m.box((w, 0.004, d), (0, y0 + 0.002, 0), "cardboard", r=0, b=0)
    for s in (1, -1):
        m.box((w, h, t), (0, 0, s * (d / 2 - t / 2)), "cardboard", r=0.0006, b=0.0006, axis="z")
        m.box((t, h, d), (s * (w / 2 - t / 2), 0, 0), "cardboard", r=0.0006, b=0.0006, axis="x")
        m.box((0.095, 0.0035, d - 0.004), (0.0475, 0, 0), "cardboard", r=0.0006, b=0.0006, axis="y").rot("z", -38 if s > 0 else -30).scale((s, 1, 1)).move(s * (w / 2 - 0.003), h / 2 - 0.001, 0)
    m.box((w - 0.004, 0.0035, 0.080), (0, 0, 0.040), "cardboard", r=0.0006, b=0.0006, axis="y").rot("x", -38).move(0, h / 2 - 0.001, d / 2 - 0.003)
    # Ribbon both ways and a bow on the front.
    for s in (1, -1):
        m.box((0.024, h + 0.001, 0.0012), (-0.050, 0, s * (d / 2 + 0.0004)), "prop_nylon_red", r=0, b=0)
        m.box((0.0012, 0.024, d + 0.001), (s * (w / 2 + 0.0004), 0.012, 0), "prop_nylon_red", r=0, b=0)
        m.box((w + 0.001, 0.024, 0.0012), (0, 0.012, s * (d / 2 + 0.0006)), "prop_nylon_red", r=0, b=0)
    bow(m, (-0.050, 0.012, -d / 2 - 0.002), FWD, UP, 0.062, w=0.022)
    m.decal("label_ship", (0.074, -0.041, -d / 2 - 0.0006), FWD, UP, 0.098, mat="prop_items", to=1)
    m.decal("i_arrow", (-0.108, -0.052, -d / 2 - 0.0004), FWD, UP, 0.036)
    m.decal("i_snowflake", (w / 2 + 0.0002, -0.040, 0.050), RIGHT, UP, 0.050), m.decal("i_snowflake", (-w / 2 - 0.0002, -0.040, -0.045), LEFT, UP, 0.050)
    # Tag on a string.
    m.sweep(curve([(-0.050, 0.010, -d / 2 - 0.010), (-0.026, -0.006, -d / 2 - 0.012), (-0.018, -0.020, -d / 2 - 0.006)], 3), 0.0008, "plastic_white", 3, cap=False, to=0)
    m.decal("label_love", (-0.014, -0.044, -d / 2 - 0.004), FWD, unit((0.16, 1, 0)), 0.060, mat="prop_items")
    # Blanket: folded inside and pulled over the front edge.
    y1 = h / 2
    rib = lambda x, z: 0.004 * np.sin(x * 55 + 0.6 * np.sin(z * 30)) + 0.003 * np.sin(z * 70 + x * 20)
    m.pillow(w - 0.018, d - 0.016, 0.040, "prop_knit_cream", (0, y1 - 0.016, 0), n=12, bump=rib, low=0)
    if m.lod < 2:
        m.pillow(0.150, 0.150, 0.034, "prop_knit_red", (0.044, y1 + 0.014, 0.010), n=10, bump=rib, low=0.010)
        path = curve([(0.030, y1 + 0.030), (-0.040, y1 + 0.036), (-0.092, y1 + 0.022), (-0.1075, y1 - 0.014), (-0.1085, y1 - 0.044), (-0.1050, y1 - 0.0480), (-0.1030, y1 - 0.040)], 4)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])

        def drape(u, v):
            q = v * s[-1]
            z, y = np.interp(q, s, path[:, 0]), np.interp(q, s, path[:, 1])
            wave = 0.0045 * np.sin(u * 19 + 1.2) * np.clip(q / 0.05, 0, 1) * np.clip((s[-1] - q) / 0.012, 0, 1)
            x = 0.080 + (u - 0.5) * 0.104 * (1 + 0.10 * v)
            return np.stack([x, y + np.where(z > -0.09, wave * 0.7, 0) - 0.004 * np.sin(u * 7) * v, z - np.where(z <= -0.09, np.abs(wave) + 0.001, 0)], -1)
        q = m.surface(drape, 14, 24, "prop_knit_red", flip=False)
        if (q.N @ vec(0, 1, -1)).sum() < 0:
            q.N = -q.N
            q.orient()
        q.uv01(0.11, s[-1])
        m.add(q.lining())
    # A thermos sticks out beside the blanket.
    m.lathe([(0, 0.0270), (0.070, 0.0270, 0.003), (0.074, 0.0230), (0.074, 0.0215)], (-0.092, y1 - 0.010, 0.040), (-0.18, 1, 0.10), "metal_brushed", 18, to=1)
    m.lathe([(0.072, 0.0235), (0.104, 0.0225, 0.003), (0.104, 0)], (-0.092, y1 - 0.010, 0.040), (-0.18, 1, 0.10), "plastic_red", 18, to=1)
    m.group(g).move(cx, 0, 0)


def hand_warmers(m):
    """Two puffy heat pouches fanned like cards, their seams glowing."""
    m.socket("grip", (0, 0, 0))
    for i, (x, z, a) in enumerate(((0.017, 0.0075, -13), (-0.015, -0.0075, 11))):
        g = m.mark()
        for s in (1, -1):  # front and back cushion
            top = m.pillow(0.0705, 0.0925, 0.0090, "prop_items", (0, 0, 0), n=10, p=3.0, corner=0.20, low=0, bump=lambda X, Z: 0.0009 * np.sin(X * 190 + i) * np.cos(Z * 150))
            q = m.parts[-1] if m.parts else None
            if q is not None:
                q.S = np.stack([0.5 - q.P[:, 0] / 0.0705, 0.5 - q.P[:, 2] / 0.0925], 1)
                q.rect("label_warmer")
                q.rot("z", 180) if s < 0 else None
        # Welded seam.
        r = outline(rect(0.074, 0.096), 0.007, 3 if m.lod == 0 else 2)
        m.extrude(rect(0.0745, 0.0965), -0.0008, 0.0008, "prop_glow_warm", r=0.007, k=4, b=0, axis="y")
        m.group(g).rot("x", -90).rot("z", a).move(x, 0.012, z)


# ---------------------------------------------------------------- armour

def folded(m, w, d, y, n, t, mat, r=0.040):
    """Stack of n folded cloth layers of thickness t, none of them quite straight."""
    for i in range(n if m.lod < 2 else 1):
        k = 0.004 * math.sin(i * 2.4 + 1)
        h = t * 1.12 if m.lod < 2 else t * n
        m.extrude(rect(w - 0.010 + 2 * k, d - 0.012 - 2 * k, 0.003 * math.sin(i * 1.9)), y + i * t, y + i * t + h, mat, r=r, k=4, b=h * 0.42, bk=2, axis="y")
    return y + n * t


def hood(m, y0, zc, mat, lining, outer=(0.112, 0.066, 0.108), rim=(0.062, 0.046, 0.066), height=0.050, low=0.014, edge=0.0065, trim=None, n=30):
    """Hood lying open on a folded garment: cloth rises from the body to the rim and falls into the lining.

    outer and rim are (half width, reach to the front, reach to the back) around zc."""
    def loop(q, u, k=1.0):
        a = 2 * np.pi * u
        c, s = np.cos(a), np.sin(a)
        return q[0] * k * s * (1 - 0.30 * np.maximum(c, 0) ** 2), zc - c * np.where(c > 0, q[1] * k, q[2] * k)
    top = lambda u: low + (height - low) * (0.5 - 0.5 * np.cos(2 * np.pi * u)) ** 0.75

    def outside(u, v):
        ox, oz = loop(outer, u)
        rx, rz = loop(rim, u)
        t = 1 - (1 - v) ** 1.35
        fold = np.sin(2 * np.pi * u * 7 + 1.2 + 2 * v) * np.sin(np.pi * v) * (0.3 + 0.7 * np.sin(np.pi * u))
        h = top(u) * np.sin(np.pi / 2 * v) ** 0.72 + 0.0042 * fold
        return np.stack([ox + (rx - ox) * t, y0 - 0.004 * (1 - v) + h, oz + (rz - oz) * t], -1)

    def inside(u, v):
        rx, rz = loop(rim, u)
        ix, iz = loop(rim, u, 0.55)
        fold = np.sin(2 * np.pi * u * 5 + 0.5) * np.sin(np.pi * v)
        return np.stack([rx + (ix - rx) * v, y0 + top(u) * (1 - v) ** 1.5 + 0.006 + 0.0030 * fold, rz + (iz - rz) * v], -1)
    size = 2 * math.pi * outer[0]
    m.surface(outside, n, 8, mat, close_u=True).uv01(round(size / 0.04) * 0.04, 0.11)
    q = m.surface(inside, n, 5, lining, close_u=True, flip=False).uv01(round(size * 0.55 / 0.04) * 0.04, 0.06)
    if q.N[:, 1].sum() < 0:
        q.N = -q.N
        q.orient()
    m.disc((0, y0 + 0.0075, zc + 0.006), UP, rim[0] * 0.62, lining, n=14).scale((0.95, 1, 1.1), (0, 0, zc + 0.006))
    u = np.linspace(0, 1, (n if m.lod == 0 else n // 2 if m.lod == 1 else 8) + 1)[:-1]
    x, z = loop(rim, u)
    path = np.stack([x, y0 + top(u), z], 1)
    f = m.sweep(path, edge if trim is None else edge * (0.80 + 0.20 * (0.5 - 0.5 * np.cos(2 * np.pi * u))), trim or mat, 8 if trim is None else 14, closed=True, to=1 if trim is None else 9)
    return lambda q: np.array([np.interp(q, u, x), y0 + top(q), np.interp(q, u, z)]), f


def sleeve(m, path, w, h, mat, cuff, ribs=0):
    """Flat sleeve folded onto the front, ending in a cuff."""
    c = curve(path, 6)
    q = np.linspace(0, 1, len(c))
    n = 14 if m.lod == 0 else 8 if m.lod == 1 else 6
    a = 2 * np.pi * np.arange(n + 1) / n
    nn = np.stack([np.cos(a) * h, np.sin(a) * w], 1)
    e = kit.Outline(np.stack([np.cos(a) * w / 2, np.sin(a) * h / 2], 1), nn / np.linalg.norm(nn, axis=1)[:, None], np.zeros(n + 1), None, True)
    k = 1 - 0.16 * q + (0.10 * np.abs(np.sin(np.pi * ribs * q)) - 0.05 if ribs and m.lod == 0 else 0.02 * np.sin(q * 21))
    m.sweep(c, k, mat, prof=e, up=UP)
    if m.lod < 2:
        d = unit(c[-1] - c[-2])
        p = np.array([c[-1] - d * 0.004, c[-1] + d * 0.002, c[-1] + d * 0.026, c[-1] + d * 0.032])
        m.sweep(p, np.array([0.66, 0.72, 0.70, 0.60]), cuff, prof=e, up=UP)


def hoodie(m):
    """Folded red hoodie: sleeves tucked in at the sides, a clear chest with the lettering, the hood open behind it."""
    w, d = 0.340, 0.310
    y = folded(m, w, d, 0.0, 3, 0.017, "prop_cotton_red")
    wr = lambda x, z: (0.0018 * np.sin(x * 31 + 2.0 * np.sin(z * 17)) + 0.0014 * np.sin(z * 43 + x * 13)) * np.clip((z + 0.06) * 14, 0, 1)
    top = m.pillow(w, d, 0.018, "prop_cotton_red", (0, y, 0), n=14, p=7, bump=wr, low=0)
    for s in (1, -1):
        sleeve(m, [(s * 0.136, y + 0.012, 0.125), (s * 0.142, y + 0.024, 0.060), (s * 0.140, y + 0.025, -0.020), (s * 0.136, y + 0.023, -0.100)], 0.056, 0.020, "prop_cotton_red", "prop_knit_red")
    at, _ = hood(m, y + 0.014, 0.072, "prop_cotton_red", "prop_cotton_grey")
    for s in (1, -1):  # short cords that stop above the lettering
        a = at(0.075 if s > 0 else 0.925)
        g = lambda x, z: (x, float(top(x, z)) + 0.0030, z)
        c = curve([a + (0, 0, 0.002), a + (s * 0.003, -0.004, -0.012), g(s * 0.034, -0.012), g(s * 0.040, -0.040)], 4)
        m.sweep(c, 0.0028, "plastic_white", 6, to=1)
        m.lathe([(0, 0), (0, 0.0038, 0.0006), (0.012, 0.0034, 0.0006), (0.012, 0)], c[-1], c[-1] - c[-2], "metal_brushed", 8, to=0)
        m.lathe([(-0.001, 0.0040), (-0.001, 0.0070), (0.0018, 0.0066), (0.0018, 0.0040)], a + (0, 0.001, -0.004), (0, 0.4, -1), "metal_brushed", 10, to=0)
    m.print_on("s_northeastern", top, 0, -0.096, 0.204, to=1, n=(10, 2))


def parka(m):
    """Folded black down parka with a fur-trimmed hood, a red lining and a round patch."""
    w, d = 0.385, 0.340
    y = folded(m, w, d, 0.0, 2, 0.040, "prop_nylon_black", r=0.05)
    baffle = lambda x, z: 0.010 * np.abs(np.cos(np.pi * (z + 0.01) / 0.056)) ** 0.7 - 0.005 + 0.0014 * np.sin(x * 95 + z * 40)
    top = m.pillow(w, d, 0.034, "prop_nylon_black", (0, y, 0), n=22, p=6, bump=baffle, low=0)
    for s in (1, -1):
        sleeve(m, [(s * 0.142, y + 0.020, 0.135), (s * 0.152, y + 0.042, 0.060), (s * 0.150, y + 0.044, -0.030), (s * 0.140, y + 0.040, -0.115)], 0.086, 0.040, "prop_nylon_black", "prop_knit_grey", ribs=5)
    # Zip down the middle between red tapes.
    if m.lod < 2:
        zs = np.linspace(-0.162, -0.006, 11)
        P = np.stack([[(sx * 0.0065, float(top(0, z)) + 0.0045, z) for z in zs] for sx in (1, -1)])
        N = np.zeros_like(P)
        N[..., 1] = 1
        st = np.stack([np.stack([np.linspace(0, 1, 11), np.full(11, v)], 1) for v in (0, 1)])
        m.add(kit.grid(P, N, st * (0.15, 0.013), "metal_brushed", None, st), 1)
        for sx in (1, -1):
            m.sweep([(sx * 0.0100, float(top(0, z)) + 0.0025, z) for z in zs], 0.0042, "prop_nylon_red", 6, to=0)
        yz = float(top(0, -0.112))
        m.box((0.009, 0.004, 0.026), (0.001, yz + 0.0070, -0.100), "plastic_red", r=0.0015, to=0)
    at, f = hood(m, y + 0.028, 0.080, "prop_nylon_black", "prop_nylon_red", (0.126, 0.076, 0.112), (0.070, 0.052, 0.070), 0.058, 0.020, 0.024, trim="prop_fur", n=36)
    if m.lod == 0:
        f.P = f.P + f.N * (0.011 * (noise3(f.P, 150) - 0.35) + 0.007 * (noise3(f.P + 5, 330) - 0.5))[:, None]
    m.print_on("sticker_man", top, 0.058, -0.092, 0.060, to=1, lift=0.0030, n=(4, 4))


def goalie_pads(m):
    """Pair of leg pads leaning on each other, white with red and black panels."""
    for s in (1, -1):
        g = m.mark()
        W = 0.262
        # Boot, bent forward over the skate.
        k = m.mark()
        m.extrude([(-W / 2 + 0.030, 0.0), (W / 2 - 0.030, 0.0), (W / 2 - 0.002, 0.060), (W / 2, 0.190), (-W / 2, 0.190), (-W / 2 + 0.002, 0.060)], 0.0, 0.072, "plastic_white", r=0.022, k=3, b=0.018, bk=3, axis="z")
        m.extrude([(-0.070, 0.026), (0.070, 0.026), (0.086, 0.150), (-0.086, 0.150)], 0.066, 0.0795, "metal_red", r=0.014, k=2, b=0.006, bk=2, axis="z", to=1)
        m.extrude([(-W / 2 + 0.034, -0.004), (W / 2 - 0.034, -0.004), (W / 2 - 0.030, 0.014), (-W / 2 + 0.030, 0.014)], 0.010, 0.0765, "rubber_black", r=0.006, k=1, b=0.004, axis="z", to=1)
        m.group(k).rot("x", -15, (0, 0.180, 0)).move(0, 0.006, 0)
        # Shin and thigh panels.
        m.extrude([(-W / 2, 0.165), (W / 2, 0.165), (W / 2, 0.470), (-W / 2, 0.470)], 0.0, 0.080, "plastic_white", r=0.016, k=2, b=0.020, bk=3, axis="z")
        m.extrude([(-W / 2, 0.560), (W / 2, 0.560), (W / 2 - 0.004, 0.735, 0.050), (-W / 2 + 0.004, 0.735, 0.050)], 0.0, 0.074, "plastic_white", r=0.016, k=4, b=0.022, bk=3, axis="z")
        # Knee rolls.
        for i, (y, mat) in enumerate(((0.4870, "leather_black"), (0.5150, "metal_red"), (0.5430, "leather_black"))):
            m.extrude([(-W / 2 + 0.002, y - 0.0165), (W / 2 - 0.002, y - 0.0165), (W / 2 - 0.002, y + 0.0165), (-W / 2 + 0.002, y + 0.0165)], 0.0, 0.086, mat, r=0.013, k=2, b=0.015, bk=3, axis="z")
        # Outer roll along the whole pad.
        m.sweep([(s * (W / 2 + 0.004), y, -0.050) for y in (0.150, 0.160, 0.32, 0.48, 0.60, 0.700, 0.712)], [0.012, 0.024, 0.026, 0.026, 0.026, 0.024, 0.012], "metal_red", 14)
        # Graphics: a slanted red panel with a black edge.
        for pts, z, mat in (([(-0.098, 0.205), (0.098, 0.290), (0.098, 0.390), (-0.098, 0.305)], 0.0845, "metal_red"), ([(-0.098, 0.318), (0.098, 0.403), (0.098, 0.428), (-0.098, 0.343)], 0.0840, "leather_black"), ([(-0.098, 0.585), (0.098, 0.585), (0.098, 0.612), (-0.098, 0.612)], 0.0780, "metal_red")):
            m.extrude([(x * s, y) for x, y in pts], 0.060, z, mat, r=0.008, k=2, b=0.004, bk=2, axis="z", to=1 if mat != "metal_red" else 9)
        m.decal("s_26r", (0, 0.665, -0.0740), FWD, UP, 0.088, to=1)
        m.decal("s_topdog", (0, 0.2975, -0.0845), FWD, unit((-0.434 * s, 1, 0)), 0.150, to=1)
        # Back: leg channel and buckled straps.
        m.extrude([(-0.100, 0.120), (0.100, 0.120), (0.104, 0.690), (-0.104, 0.690)], -0.012, 0.004, "leather_black", r=0.02, k=2, b=0.005, axis="z", to=9)
        for x in (-0.088, 0.088):
            m.extrude([(x - 0.016, 0.170), (x + 0.016, 0.170), (x + 0.016, 0.640), (x - 0.016, 0.640)], -0.050, -0.006, "leather_black", r=0.012, k=1, b=0.008, bk=2, axis="z", to=1)
        for i, y in enumerate((0.225, 0.370, 0.600)):
            c = bend([(-0.106, y, 0.004), (-0.110, y, 0.055), (0.110, y, 0.055), (0.106, y, 0.004)], 0.025, 3)
            m.sweep(c, None, "prop_nylon_black", prof=outline(rect(0.026, 0.0024)), up=np.array([unit(p - vec(0, y, 0.0)) for p in c]), to=1)
            m.box((0.030, 0.034, 0.007), (0.030, y, 0.0585), "plastic_red", r=0.003, to=0)
        # Turned out a little, tops leaning in.
        m.group(g).rot("x", 7).rot("y", -s * 9).rot("z", s * 5.0).move(s * 0.170, 0.012, 0.010)


# ---------------------------------------------------------------- ammunition

def pellets(m):
    """Clear jar of snow pellets with a red screw lid."""
    r, h = 0.052, 0.128
    if m.lod == 0:
        at = []
        for j, (y, n) in enumerate(((0.0125, 12), (0.0315, 12), (0.1010, 12), (0.1195, 12))):
            for i in range(n):
                a = 2 * math.pi * (i + 0.5 * (j % 2)) / n
                at.append(((r - 0.0135) * math.cos(a), y + 0.0016 * math.sin(i * 3.1 + j), (r - 0.0135) * math.sin(a)))
        t = np.radians(np.linspace(-20, 90, 5))
        for c in at:  # only the outer halves, the rest is hidden behind them
            q = m.lathe(np.stack([0.0114 * np.sin(t), 0.0114 * np.cos(t)], 1), c, (c[0], 0, c[2]), "snow", 12, crease=80)
            q.N = (q.P - c) / 0.0114
        m.lathe([(0.001, 0), (0.001, r - 0.018), (h - 0.004, r - 0.018), (h - 0.002, 0)], (0, 0, 0), UP, "snow", 16)
        m.lathe([(0, 0), (0, r - 0.001, 0.005), (h - 0.002, r - 0.001, 0.010), (h + 0.004, r - 0.012)], (0, 0, 0), UP, "prop_clear", 28, k=2)
    else:
        for a0, a1 in ((30, 330), (330, 390)):  # split like the label, so that their facets line up
            m.lathe([(0, 0), (0, r - 0.001), (h, r - 0.001), (h + 0.002, r - 0.010)], (0, 0, 0), UP, "snow", 28, a0=a0, a1=a1)
    m.lathe([(0.0380, r + 0.0002), (0.0940, r + 0.0002)], (0, 0, 0), UP, "prop_items", 28, a0=30, a1=330).rect("label_pellets", flip=True)
    m.lathe([(0.0380, r + 0.0001), (0.0940, r + 0.0001)], (0, 0, 0), UP, "paper_white", 28, a0=330, a1=390, to=0)
    # Lid with grip ribs.
    m.lathe([(h - 0.004, r - 0.006), (h - 0.004, r - 0.0005, 0.001), (h + 0.022, r - 0.0015, 0.003), (h + 0.022, r - 0.010, 0.001), (h + 0.0205, r - 0.012), (h + 0.0205, 0)], (0, 0, 0), UP, "plastic_red", 28)
    for i in range(20 if m.lod == 0 else 0):
        a = math.radians(i * 18)
        m.box((0.0030, 0.019, 0.0030), ((r - 0.0008) * math.cos(a), h + 0.009, (r - 0.0008) * math.sin(a)), "plastic_red", r=0.0008, b=0, k=1)
    m.decal("i_snowflake", (0, h + 0.0205, 0), UP, FWD, 0.050)


def slush(m):
    """Gable-top carton of slush."""
    w, h, g = 0.094, 0.150, 0.052
    a = w / 2
    f = lambda n, u, name, at: m.card(*[vec(*at) + np.asarray(u, float) * sx * a + UP * sy for sx, sy in ((-1, h), (1, h), (1, 0), (-1, 0))], name=name)
    f(FWD, LEFT, "carton_front", (0, 0, -a)), f(BACK, RIGHT, "carton_front", (0, 0, a))
    f(RIGHT, FWD, "carton_side", (a, 0, 0)), f(LEFT, BACK, "carton_side", (-a, 0, 0))
    m.box((w - 0.002, 0.001, w - 0.002), (0, 0.0005, 0), "paper_white", r=0, b=0)
    # Roof: two printed slopes and two folded-in gables.
    top, k = h + g, 0.004
    for s in (1, -1):
        m.card((-s * a, top, s * k), (s * a, top, s * k), (s * a, h, s * a), (-s * a, h, s * a), name="carton_roof" if s > 0 else "swatch_red")
        e = vec(s * (a - 0.026), top - 0.006, 0)
        c0, c1, t0, t1 = vec(s * a, h, a), vec(s * a, h, -a), vec(s * a, top, k), vec(s * a, top, -k)
        for p, q, r_ in ((c0, c1, e), (t0, c0, e), (c1, t1, e)):
            n = unit(np.cross(q - p, r_ - p))
            n = n if n[0] * s > 0 else -n
            m.add(kit.Part([p, q, r_], [n] * 3, [(0, 0), (0.05, 0), (0.02, 0.03)], [(0, 1, 2)], "prop_items", None, [(0, 0), (1, 0), (0.5, 1)]).orient()).rect("swatch_red")
    m.extrude(rect(w, 0.026, 0, top + 0.011), -0.0032, 0.0032, "prop_items", r=0, b=0.0008, axis="z").rect("swatch_red")
    m.box((w - 0.004, 0.003, 0.0074), (0, top + 0.004, 0), "paper_white", r=0, b=0, to=0)
    # Spout on the front slope.
    n = unit((0, a - k, -g))
    c = vec(0.0, h + g * 0.46, -(a + k) / 2 - 0.0005)
    m.lathe([(0, 0.0185), (0.003, 0.0185, 0.001), (0.004, 0.0145), (0.016, 0.0140, 0.002), (0.016, 0)], c, n, "plastic_white", 20)
    for i in range(12 if m.lod == 0 else 0):
        q = math.radians(i * 30)
        d = RIGHT * math.cos(q) + np.cross(n, RIGHT) * math.sin(q)
        m.rod(c + n * 0.0050 + d * 0.0143, c + n * 0.0140 + d * 0.0139, 0.0010, "plastic_white", 5)
    # Frost creeping up from the bottom edge.
    if m.lod == 0:
        for i, (x, z, r) in enumerate(((-0.040, -a, 0.016), (-0.020, -a, 0.010), (0.044, -a, 0.013), (a, -0.030, 0.015), (a, 0.018, 0.010), (-a, 0.030, 0.015), (-a, -0.020, 0.009))):
            m.ball(r, (x, 0.0, z), "snow", 14, (1.2, 0.45, 0.60) if abs(z) == a else (0.60, 0.45, 1.2), half=True)


def pucks(m):
    """Five pucks held by a red strap with a carrying loop."""
    p = PUCK_H + 0.0008
    for i in range(5):
        puck(m, (0, PUCK_H / 2 + i * p, 0), n=28, k=2 if i in (0, 4) else 1, caps=i in (0, 4))
    top = 5 * p
    for x, z in ((0, -0.0235), (0, 0.0235), (0.0235, 0), (-0.0235, 0)):
        m.decal("i_snowflake", (x, top - 0.0008, z), UP, FWD, 0.020)
    r = PUCK_R + 0.0012
    for a in (0, 90):
        c = bend([(-0.030, -0.0002, 0), (-r, -0.0002, 0), (-r, top + 0.0006, 0), (r, top + 0.0006, 0), (r, -0.0002, 0), (0.030, -0.0002, 0)], 0.004, 2)
        ctr = vec(0, top / 2, 0)
        m.sweep(c, None, "prop_tape_red", prof=outline(rect(0.013, 0.0014)), up=np.array([unit(q - ctr) for q in c]), cap=False).rot("y", a + 45)
    c = curve([(-0.026, top + 0.0015, 0), (-0.024, top + 0.022, 0), (0, top + 0.036, 0), (0.024, top + 0.022, 0), (0.026, top + 0.0015, 0)], 4)
    m.sweep(c, None, "prop_tape_red", prof=outline(rect(0.013, 0.0024)), up=np.array([unit(q - vec(0, top, 0)) for q in c]), cap=False).rot("y", 45)
    m.box((0.024, 0.0050, 0.018), (0, 0, 0), "plastic_black", r=0.0015, to=1).rot("x", 90).move(0, top * 0.55, -r - 0.0015).rot("y", 45)


def icicles(m):
    """Bundle of icicles in two straps, lying on the ground."""
    rows = [(-0.030, 0.0155, 1, 0.300), (0.000, 0.0150, -1, 0.280), (0.030, 0.0155, 1, 0.310), (-0.015, 0.0415, -1, 0.290), (0.015, 0.0410, 1, 0.270), (0.000, 0.0660, 1, 0.320)]
    for i, (z, y, s, L) in enumerate(rows if m.lod < 2 else rows[:3] + rows[5:]):
        g = m.mark()
        ice_lance(m, -L * 0.36, L * 0.64, 0.0150, 0, 0, n=12, seed=i * 1.7)
        m.lathe([(-L * 0.36 - 0.006, 0), (-L * 0.36 - 0.006, 0.0100, 0.003), (-L * 0.36 + 0.004, 0.0150)], (0, 0, 0), FWD, "snow", 10, to=1)
        m.group(g).rot("y", -90 * s).rot("y", (i % 3 - 1) * 2.5).move(0, y, z)
    for x in (-0.050, 0.050):
        m.strap([(z, y, 0.0150 * (1 - max(0.0, (x * s + 0.36 * L) / L) ** 1.7) + 0.0018) for z, y, s, L in rows], x, 0.016, 0.0020)
        m.box((0.022, 0.020, 0.006), (x, 0.044, -0.0365), "plastic_black", r=0.002, to=1).rot("x", -29, (x, 0.044, -0.0365))


def shirts(m):
    """Pyramid of three rolled shirts tied together."""
    r, L = 0.047, 0.200
    rolls = ((-r - 0.0005, r, "red", "plastic_white"), (r + 0.0005, r, "grey", "plastic_red"), (0, r * 2.735, "white", "plastic_red"))
    for z, y, color, band in rolls:
        g = m.mark()
        shirt_roll(m, -L / 2, L / 2, r, color=color, band=band, n=32)
        m.group(g).rot("y", 90 if color != "white" else 87).move(0, y, z)
    m.strap([(z, y, r) for z, y, _, _ in rolls], 0, 0.024, n=32)
    c = vec(0, r * 2.37, -r * 1.366) + unit((0, 0.5, -0.866)) * 0.004  # on the straight stretch between two rolls
    m.box((0.032, 0.026, 0.007), c, "plastic_black", r=0.002, to=1).rot("x", 30, c)


# ---------------------------------------------------------------- projectiles

def fly_puck(m):
    puck(m, (0, 0, 0), n=28)
    for s in (UP, DOWN):
        m.decal("i_snowflake", s * PUCK_H / 2, s, FWD, 0.050)


def icicle_shard(m):
    """Lance of ice, 0.42 m, with an iron tail."""
    ice_lance(m, -0.150, 0.270, 0.0165, n=12)
    m.lathe([(-0.168, 0), (-0.168, 0.0120, 0.002), (-0.142, 0.0198, 0.002), (-0.126, 0.0198, 0.001), (-0.124, 0.0140)], (0, 0, 0), FWD, "metal_brushed", 12)


def shirt_ball(m):
    """Balled-up shirt with two rubber bands and a flapping sleeve."""
    R = 0.058
    p = m.ball(R, (0, 0, 0), "prop_cotton_red", 24)
    fold = lambda P: P * (1 + 0.075 * np.sin(P[:, 0] * 74 + 2.4 * np.sin(P[:, 1] * 50)) * np.cos(P[:, 2] * 48) + 0.050 * np.sin(P[:, 1] * 96 + P[:, 2] * 41))[:, None]
    p.warp(fold)
    for ax in ((0.3, 1, 0.1), (1, 0.15, 0.4)):
        m.sweep(fold(ring3((0, 0, 0), R, ax, 32)) * 1.012, 0.0024, "plastic_white", 5, closed=True, to=1)
    fn = lambda u, v: np.stack([0.026 + (u - 0.5) * 0.040 * (1 + v * 0.7), 0.020 + 0.010 * np.sin(v * 7 + u * 2) + 0.012 * v, 0.040 + 0.062 * v], -1)
    if m.lod < 2:
        for s in (1, -1):
            q = m.surface(fn, 5, 7, "prop_cotton_red" if s > 0 else "prop_cotton_grey", flip=False)
            if q.N[:, 1].sum() * s < 0:
                q.N = -q.N
                q.orient()
            q.uv01(0.05, 0.07)


def slush_ball(m):
    """Glob of slush with a ragged tail."""
    R = 0.055
    p = m.ball(R, (0, 0, 0), "prop_frost", 20)

    def drag(P):
        t = np.clip(P[:, 2] / R, 0, 1)
        q = 1 + 0.10 * np.sin(P[:, 0] * 88 + 1) * np.cos(P[:, 1] * 76) + 0.06 * np.sin(P[:, 2] * 130 + P[:, 0] * 40)
        return P * np.stack([q * (1 - 0.35 * t), q * (1 - 0.35 * t), q * (1 + 0.75 * t ** 2)], 1)
    p.warp(drag).uv01(2, 1)
    for i, (x, y, z, r) in enumerate(((0.024, 0.020, 0.058, 0.011), (-0.020, -0.012, 0.072, 0.009), (0.004, 0.030, 0.088, 0.006), (-0.026, 0.024, 0.046, 0.008))) if m.lod < 2 else ():
        m.ball(r, (x, y, z), "prop_frost", 8, (1, 1, 1.4))


def fly_pellet(m):
    m.ball(0.0085, (0, 0, 0), "prop_glow_ice", 10)


SMALL = dict(distances=(8, 24, 110), reach=0.05)
FLOOR = dict(distances=(9, 28, 130), reach=0.08, floor=0.0)
FLY = dict(distances=(8, 30, 260), reach=0.03, grime=0.1)
MODELS = {
    "slushBomb": (slush_bomb, SMALL), "steamCan": (steam_can, SMALL), "squeakyToy": (squeaky_toy, SMALL),
    "icedCoffee": (iced_coffee, SMALL), "pizzaSlice": (pizza_slice, SMALL), "carePackage": (care_package, dict(SMALL, reach=0.09)), "handWarmers": (hand_warmers, dict(SMALL, reach=0.03)),
    "hoodie": (hoodie, FLOOR), "parka": (parka, FLOOR), "goaliePads": (goalie_pads, dict(FLOOR, distances=(12, 36, 160), reach=0.12)),
    "pellets": (pellets, FLOOR), "slush": (slush, FLOOR), "pucks": (pucks, FLOOR), "icicles": (icicles, FLOOR), "shirts": (shirts, FLOOR),
    "puck": (fly_puck, FLY), "icicle_shard": (icicle_shard, FLY), "shirt_ball": (shirt_ball, FLY), "slush_ball": (slush_ball, FLY), "pellet": (fly_pellet, dict(FLY, distances=(10, 200))),
}
