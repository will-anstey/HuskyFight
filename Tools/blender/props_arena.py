"""Hockey arena: seating, goal, scoreboard, ice resurfacer, benches, boards details, concession stand, trophies.

Things that hang have their pivot at the top centre and everything else below y = 0. Things that stand against a wall have
their back at +Z. Company names on the boards are inventions of this game.
"""
import math

import numpy as np

from props_furniture import mug
from props_lib import arc, fillet, prop, rrect, spline, unit, variant, vec

SEVEN = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abfgcd"}


def digits(p, s, h, c, mat, gap=0.30, face="-z"):
    """Seven-segment numbers as flat pictures, h high, centred on c, seen from -Z."""
    w, t = h * 0.52, h * 0.13
    wide = sum((w + gap * h * 0.6) if ch != ":" else h * 0.30 for ch in s) - gap * h * 0.6
    x = c[0] + wide / 2
    for ch in s:
        if ch == ":":
            for y in (-0.18, 0.18):
                p.card((x - t * 0.6, c[1] + y * h, c[2]), t, t, mat=mat)
            x -= h * 0.30
            continue
        m = x - w / 2
        seg = dict(a=(0, 0.5, w, t), g=(0, 0, w, t), d=(0, -0.5, w, t), b=(-1, 0.25, t, h * 0.5), c=(-1, -0.25, t, h * 0.5), f=(1, 0.25, t, h * 0.5), e=(1, -0.25, t, h * 0.5))
        for k in SEVEN.get(ch, ""):
            dx, dy, a, b = seg[k]
            up = k in "agd"
            p.card((m + dx * (w - t) / 2, c[1] + dy * (h - t), c[2]), a - (t * 0.25 if up else 0), b - (0 if up else t * 1.2), mat=mat)
        x -= w + gap * h * 0.6


# ---------------------------------------------------------------- seats

def _seats(p, n):
    """Fold-up seats on cast standards, all seats up."""
    W = 0.5 * n
    lod = p.lod
    if lod == 3:
        # Thousands of these are in view from the ice: ten triangles for the whole row.
        p.box((0, 0.63, 0.135), (W - 0.03, 0.42, 0.05), mat="plastic_red", b=0, rx=10, skip="-y-x+x")
        p.box((0, 0.53, 0.02), (W - 0.03, 0.44, 0.07), mat="plastic_red", b=0, rx=6, skip="+z-y-x+x")
        return
    if lod == 2:
        p.box((0, 0.66, 0.135), (W - 0.03, 0.36, 0.05), mat="plastic_red", b=0, rx=10, skip="-y")
        p.box((0, 0.58, 0.02), (W - 0.03, 0.34, 0.07), mat="plastic_red", b=0, rx=6, skip="+z-y")
        for s in (-1, 1):
            p.box((s * (W / 2 - 0.02), 0.30, 0.06), (0.03, 0.60, 0.26), mat="metal_black", b=0, skip="-y")
        return
    for i in range(n):
        x = (i - (n - 1) / 2) * 0.5
        with p.at((x, 0, 0)):
            if lod == 0:
                back = lambda u, v: vec((u - 0.5) * 0.445, 0.455 + v * 0.40, 0.085 + 0.095 * v + 0.030 * (2 * u - 1) ** 2 * -1 + 0.012 * math.cos(math.pi * v))  # noqa: E731
                p.shell(back, 4, 3, 0.016, mat="plastic_red", smooth=60, flip=True)
                pan = lambda u, v: vec((u - 0.5) * (0.43 - 0.03 * v), 0.415 + v * 0.385, 0.012 + 0.055 * v - 0.022 * math.sin(math.pi * u) * (1 - 0.4 * v))  # noqa: E731
                p.shell(pan, 4, 3, 0.018, mat="plastic_red", smooth=60, flip=True)
                for s in (-1, 1):
                    p.box((s * 0.205, 0.44, 0.045), (0.02, 0.05, 0.09), mat="metal_black", b=0, skip="-z+z")
            else:
                p.box((0, 0.655, 0.135), (0.445, 0.40, 0.022), mat="plastic_red", b=0, rx=12, skip="-y")
                p.box((0, 0.605, 0.030), (0.425, 0.385, 0.026), mat="plastic_red", b=0, rx=8, skip="-y")
    side = [(-0.02, 0.60), (0.0, 0.40), (0.05, 0.10), (0.02, 0.0), (0.19, 0.0), (0.16, 0.10), (0.135, 0.42), (0.19, 0.68), (0.165, 0.70), (0.10, 0.62)]
    for i in range(n + 1):
        end = i in (0, n)
        x = (i - n / 2) * 0.5 + (0.018 if i == 0 else -0.018 if i == n else 0)
        if lod == 0:
            p.extrude(side, x - 0.013, x + 0.013, axis="x", bevel=0.003 if end else 0, mat="metal_black", caps=(True, True))
            p.box((x, 0.012, 0.105), (0.034 if end else 0.07, 0.024, 0.20), mat="metal_black", b=0.004, skip="-y")
            p.rbox((x, 0.635, -0.045), (0.034, 0.026, 0.27), 0.010, mat="wood_dark")
        else:
            p.box((x, 0.31, 0.09), (0.024, 0.62, 0.15), mat="metal_black", b=0, skip="-y+y")
            p.box((x, 0.635, -0.03), (0.034, 0.024, 0.25), mat="wood_dark", b=0, skip="+z")
    p.col((0, 0.41, 0.10), (W - 0.02, 0.82, 0.16), "plastic")


for _n in (1, 4):
    _name = "seat_arena" if _n == 1 else "seats_arena_4"
    prop(_name, lods=(7, 20, 42, 170), ao=0.35, note=("one fold-up arena seat" if _n == 1 else "row of four fold-up arena seats") + ", repeats every %.2f m" % (0.5 * _n))(lambda p, n=_n: _seats(p, n))
    variant(_name + "_black", _name, {"plastic_red": "plastic_black"})
    variant(_name + "_wood", _name, {"plastic_red": "wood_oak"})


# ---------------------------------------------------------------- on the ice

@prop("goal_hockey", lods=(12, 42, 160), ao=0.2, dirt=0.05, note="opening towards -Z, goal line at z = 0")
def goal_hockey(p):
    r, H, X = 0.030, 1.25, 0.945
    k = (0, 1, 2)[p.lod]
    seg = (10, 6, 4)[k]
    front = fillet([(-X, 0.0, 0), (-X, H, 0), (X, H, 0), (X, 0.0, 0)], 0.05, 3 if not k else 1)
    p.tube(front, r, seg, mat="metal_red", caps=False)
    half = lambda y, x1, z1, x2, z2: [(X, y, 0.0), (x1, y, z1), (x2, y, z2), (-x2, y, z2), (-x1, y, z1), (-X, y, 0.0)]  # noqa: E731
    base = fillet(half(0.03, 0.99, 0.62, 0.52, 1.10), 0.22, 4 if not k else 2)
    top = fillet(half(H, 0.90, 0.30, 0.52, 0.56), 0.12, 3 if not k else 1)
    p.tube(base, 0.024, seg - 2, mat="metal_white", caps=False)
    p.tube(top, 0.020, seg - 2, mat="metal_white", caps=False)
    p.tube(spline([(0, H, 0.56), (0, 0.98, 0.78), (0, 0.60, 0.86), (0, 0.25, 0.98), (0, 0.04, 1.10)], 2 if k else 3), 0.020, seg - 2, mat="metal_white", caps=False)
    # Netting: strands get fewer and wider with distance, so they never fall below half a pixel.
    cell, wide = ((0.062, 0.0045), (0.12, 0.012), (0.30, 0.034))[k]

    def walk(path, n):
        P = np.array(path, float)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        return np.stack([np.interp(np.linspace(0, s[-1], n), s, P[:, i]) for i in range(3)], 1), s[-1]

    n = int(round(walk(base, 2)[1] / cell))
    B, T = walk(base, n + 1)[0], walk(top, n + 1)[0]
    rows = int(round(1.3 / cell))
    mid = vec(0, 0, 0.35)

    def sheet(i, v):
        q = T[i] * (1 - v) + B[i] * v
        inn = unit(vec(mid[0] - q[0], 0, mid[2] - q[2]))
        return q + inn * 0.085 * math.sin(math.pi * v)

    steps = (0, 0.33, 0.67, 1) if not k else (0, 0.5, 1)
    for i in range(1, n):
        out = unit(vec(B[i][0], 0, B[i][2] - 0.35))
        p.ribbon([sheet(i, v) for v in steps], wide, normal=out, mat="prop_net")
    hop = max(1, n // (18 if not k else 8))
    at = sorted(set(list(range(0, n + 1, hop)) + [n]))
    for j in range(1, rows):
        v = j / rows
        P = [sheet(i, v) for i in at]
        N = [unit(vec(q[0], 0, q[2] - 0.35)) for q in P]
        v_, f_ = [], []
        for q in P:
            v_ += [q + vec(0, wide / 2, 0), q - vec(0, wide / 2, 0)]
        f_ = [(2 * a + 1, 2 * a, 2 * a + 2, 2 * a + 3) for a in range(len(P) - 1)]
        g = np.cross(v_[f_[0][1]] - v_[f_[0][0]], v_[f_[0][2]] - v_[f_[0][0]])
        if g @ N[0] < 0:
            f_ = [t[::-1] for t in f_]
        p.add(np.array(v_), f_, mat="prop_net", smooth=70)
    m = int(round(2 * X / cell))
    for i in range(1, m):
        x = X - 2 * X * i / m
        q = min(range(len(T)), key=lambda a: abs(T[a][0] - x) - T[a][2] * 0.2)
        p.ribbon([(x, H + 0.004, 0.0), T[q] + vec(0, 0.004, 0)], wide, normal=(0, 1, 0), mat="prop_net")
    for j in range(1, max(2, int(0.5 / cell))):
        z = 0.5 * j / max(2, int(0.5 / cell))
        w = X - 0.10 * z / 0.30 if z < 0.30 else 0.90 - (z - 0.30) * 1.45
        p.ribbon([(w, H + 0.003, z), (-w, H + 0.003, z)], wide, normal=(0, 1, 0), mat="prop_net")
    with p.fine():
        p.rbox((0, 0.10, 1.02), (0.90, 0.16, 0.05), 0.02, mat="plastic_white")
        for s in (-1, 1):
            p.cyl((s * X, 0.0, 0), (s * X, 0.05, 0), 0.036, seg=10, mat="plastic_black", caps=(False, True))
    for s in (-1, 1):
        p.col((s * 0.945, 0.62, 0.32), (0.05, 1.24, 0.68), "metal")
        p.col((s * 0.72, 0.62, 0.80), (0.40, 1.16, 0.05), "fabric", yaw=-s * 40)
    p.col((0, 0.60, 0.90), (1.05, 1.12, 0.05), "fabric")
    p.col((0, 1.245, 0.0), (1.90, 0.05, 0.05), "metal")


@prop("puck", lods=(12, 30), ao=0.05, dirt=0.05)
def puck(p):
    p.cyl((0, 0, 0), (0, 0.0254, 0), 0.0381, seg=16 if not p.lod else 6, bevel=0.003 if not p.lod else 0, mat="rubber_black", caps=(False, True))


@prop("bucket_pucks", lods=(9, 40), ao=0.15, note="bucket full of practice pucks")
def bucket_pucks(p):
    n = 16 if not p.lod else 7
    p.lathe([(0.125, 0.0), (0.150, 0.30), (0.158, 0.305), (0.158, 0.325), (0.146, 0.325), (0.140, 0.25)], n, mat="plastic_white")
    if p.lod:
        p.cyl((0, 0.27, 0), (0, 0.29, 0), 0.141, seg=7, mat="rubber_black", caps=(False, True))
    else:
        rng = np.random.default_rng(4)
        p.cyl((0, 0.24, 0), (0, 0.25, 0), 0.139, seg=12, mat="rubber_black", caps=(False, True))
        for i in range(13):
            a, d = i * 2.4, 0.030 * math.sqrt(i)
            with p.at((math.cos(a) * d, 0.262 + 0.022 * (i % 3 == 0) + 0.02 * (i < 4), math.sin(a) * d), rx=float(rng.uniform(-35, 35)), rz=float(rng.uniform(-35, 35))):
                p.cyl((0, -0.0127, 0), (0, 0.0127, 0), 0.0381, seg=10, mat="rubber_black")
        p.tube([(-0.158, 0.31, 0)] + [(-0.158 * math.cos(t), 0.31 - 0.10 * math.sin(t), -0.165 * math.sin(t)) for t in np.linspace(0.3, math.pi - 0.3, 7)] + [(0.158, 0.31, 0)], 0.003, 4, mat="chrome", caps=False)
    p.col((0, 0.16, 0), (0.26, 0.32, 0.26), "plastic")


# ---------------------------------------------------------------- scoreboard

@prop("scoreboard_arena", lods=(28, 90, 300), ao=0.5, ground=False, dirt=0.05, note="four-sided, hangs from its top frame at y = 0")
def scoreboard_arena(p):
    W, top, bot = 4.0, -0.45, -2.55
    H, cy = top - bot, (top + bot) / 2
    lod = p.lod
    p.box((0, cy, 0), (W, H, W), b=0.10 if lod < 2 else 0, mat="metal_black")
    p.box((0, top + 0.03, 0), (W + 0.12, 0.10, W + 0.12), b=0.02 if not lod else 0, mat="metal_red")
    p.box((0, bot - 0.02, 0), (W + 0.12, 0.10, W + 0.12), b=0.02 if not lod else 0, mat="metal_red")
    # Lifting frame.
    for s in (-1, 1):
        for a, b in (((s * 1.55, -0.04, -1.55), (s * 1.55, -0.04, 1.55)), ((-1.55, -0.04, s * 1.55), (1.55, -0.04, s * 1.55))):
            p.tube([a, b], 0.045, 6 if not lod else 4, mat="metal_grey")
        for t in (-1, 1):
            p.tube([(s * 1.55, -0.04, t * 1.55), (s * 1.55, top, t * 1.55)], 0.03, 5 if not lod else 3, mat="metal_grey", caps=False)
            with p.fine():
                p.tube([(s * 1.55, -0.04, t * 1.55), (s * 0.78, top, t * 1.55)], 0.018, 4, mat="metal_grey", caps=False)
    for q in range(4):
        with p.at(ry=90 * q):
            z = -W / 2 - 0.004
            if lod == 2:
                p.card((0, cy + 0.05, z), 3.0, 1.1, mat="prop_glass_dark")
                digits(p, "20:00", 0.52, (0, cy + 0.30, z - 0.01), "prop_led_amber")
                continue
            # Panels with a thin light frame.
            for x, y, w, h in ((0, cy + 0.34, 1.60, 0.72), (1.36, cy + 0.30, 0.86, 0.80), (-1.36, cy + 0.30, 0.86, 0.80), (0, cy - 0.42, 0.86, 0.46), (1.24, cy - 0.44, 1.10, 0.50), (-1.24, cy - 0.44, 1.10, 0.50)):
                p.box((x, y, z + 0.004), (w, h, 0.03), b=0.008 if not lod else 0, mat="prop_glass_dark", skip="+z")
            f = z - 0.013
            digits(p, "12:47", 0.46, (0, cy + 0.34, f - 0.002), "prop_led_amber")
            digits(p, "3", 0.46, (1.36, cy + 0.22, f - 0.002), "led_red")
            digits(p, "2", 0.46, (-1.36, cy + 0.22, f - 0.002), "led_red")
            digits(p, "3", 0.26, (0, cy - 0.47, f - 0.002), "prop_led_green")
            for s, a, b in ((1, "27", "14"), (-1, "08", "22")):
                digits(p, a, 0.17, (s * 1.24 + 0.27, cy - 0.50, f - 0.002), "prop_led_amber")
                digits(p, b, 0.17, (s * 1.24 - 0.27, cy - 0.50, f - 0.002), "prop_led_amber")
            r = 1 if lod else 2
            p.text("MATTHEWS ARENA", 0.155, (0, top - 0.135, z - 0.004), mat="prop_sign_white", res=r, spacing=1.15)
            p.text("HUSKIES", 0.095, (1.36, cy + 0.585, f - 0.003), mat="prop_sign_white", res=1)
            p.text("GUESTS", 0.095, (-1.36, cy + 0.585, f - 0.003), mat="prop_sign_white", res=1)
            with p.fine():
                p.text("PERIOD", 0.055, (0, cy - 0.255, f - 0.003), mat="prop_sign_white", res=1)
                p.text("PLAYER   PENALTY", 0.050, (1.24, cy - 0.265, f - 0.003), mat="prop_sign_white", res=1)
                p.text("PLAYER   PENALTY", 0.050, (-1.24, cy - 0.265, f - 0.003), mat="prop_sign_white", res=1)
                p.text("LET'S GO HUSKIES", 0.075, (0, bot + 0.115, z - 0.004), mat="led_red", res=1, spacing=1.2)
    with p.fine():
        p.lathe([(0.0, bot - 0.32), (0.30, bot - 0.30), (0.34, bot - 0.20), (0.34, bot - 0.07)], 16, mat="metal_black", c=(0, 0, 0))
    p.col((0, (bot - 0.05) / 2, 0), (W - 0.1, -bot, W - 0.1), "metal")


@prop("cable_steel", lods=(20, 120), ao=0.05, ground=False, dirt=0.05, note="1 m of cable from y = 0 up; scale in Y")
def cable_steel(p):
    p.tube([(0, 0, 0), (0, 1, 0)], 0.010 if not p.lod else 0.014, 5 if not p.lod else 3, mat="metal_grey", caps=False)


@prop("banner_rafters", lods=(18, 60, 200), ao=0.12, ground=False, dirt=0.05, note="hangs from y = 0, readable from both sides")
def banner_rafters(p, head="CHAMPIONS", year="1988", red=True):
    W, H = 1.2, 1.9
    cloth, ink, trim = ("prop_banner_red", "prop_sign_white", "prop_banner_black") if red else ("prop_sign_white", "prop_banner_red", "prop_banner_black")
    p.tube([(-W / 2 - 0.05, -0.03, 0), (W / 2 + 0.05, -0.03, 0)], 0.018, 6 if not p.lod else 4, mat="metal_grey")
    outline = [(-W / 2, -0.03), (-W / 2, -H + 0.22), (0, -H), (W / 2, -H + 0.22), (W / 2, -0.03)]
    p.extrude(outline, -0.004, 0.004, axis="z", mat=cloth)
    for t in (0, 180):
        with p.at(ry=t):
            z = -0.0065
            for y, h in ((-0.16, 0.035), (-1.50, 0.035)):
                p.card((0, y, z), W - 0.12, h, mat=trim)
            p.text(year, 0.36, (0, -1.02, z), mat=ink, res=2 if not p.lod else 1, width=W - 0.24)
            if p.lod < 2:
                p.text("HUSKIES", 0.155, (0, -0.36, z), mat=ink, res=1 if p.lod else 2, width=W - 0.22)
                p.text(head, 0.105, (0, -0.62, z), mat=ink, res=1, width=W - 0.22)
            with p.fine():
                p.text("HOCKEY", 0.085, (0, -1.40, z), mat=ink, res=1, width=W - 0.4)


prop("banner_rafters_b", lods=(18, 60, 200), ao=0.12, ground=False, dirt=0.05)(lambda p: banner_rafters(p, "FINALISTS", "2005", False))
prop("banner_rafters_c", lods=(18, 60, 200), ao=0.12, ground=False, dirt=0.05)(lambda p: banner_rafters(p, "LEAGUE TITLE", "2016", True))


# ---------------------------------------------------------------- ice resurfacer

@prop("ice_resurfacer", lods=(16, 60, 220), ao=0.6, note="the driver sits at the back and looks to -Z")
def ice_resurfacer(p):
    lod = p.lod
    seg = (18, 10, 6)[lod]
    W = 2.0
    # Wheels with studded tyres.
    for x in (-1, 1):
        for z in (-1.05, 0.75):
            a, b = x * (W / 2 - 0.30), x * (W / 2 - 0.02)
            p.cyl((a, 0.42, z), (b, 0.42, z), 0.42, seg=seg, bevel=0.03 if not lod else 0, mat="prop_tire", caps=(x < 0, True) if x < 0 else (False, True))
            if lod < 2:
                p.cyl((b, 0.42, z), (b + x * 0.012, 0.42, z), 0.22, seg=seg - 4, mat="metal_white", caps=(False, True))
            with p.fine():
                for i in range(6):
                    t = i / 6 * 2 * math.pi
                    p.cyl((b + x * 0.010, 0.42 + 0.13 * math.sin(t), z + 0.13 * math.cos(t)), (b + x * 0.022, 0.42 + 0.13 * math.sin(t), z + 0.13 * math.cos(t)), 0.016, seg=5, mat="metal_grey", caps=(False, True))
    p.box((0, 0.52, -0.15), (1.36, 0.36, 3.5), b=0, mat="metal_black", skip="+y")
    # Snow tank in front: slopes up from the nose, flat top with two hatches.
    side = [(-2.02, 0.42), (-1.62, 0.42), (-1.52, 0.80), (-1.36, 0.90), (-0.74, 0.90), (-0.58, 0.80), (-0.48, 0.55), (0.18, 0.55), (0.30, 0.90), (0.44, 0.95), (0.44, 1.52), (0.10, 1.96), (-0.20, 2.02), (-1.45, 1.86), (-1.88, 1.50), (-2.04, 1.00)]
    p.extrude(side, -W / 2, W / 2, axis="x", bevel=0.035 if not lod else 0.0, mat="metal_white", smooth=30, tol=(0, 0.02, 0.06)[lod])
    for s in (-1, 1):
        x = s * (W / 2 + 0.004)
        q = [(-1.97, 1.02), (-1.97, 1.24), (0.44, 1.24), (0.44, 1.02)]
        v = [vec(x, y, z) for z, y in q]
        p.add(np.array(v), [(0, 1, 2, 3) if s > 0 else (3, 2, 1, 0)], mat="metal_red")
        if lod < 2:
            with p.at((x + s * 0.003, 1.52, -0.72), ry=-90 * s):
                p.text("ICE CREW", 0.21, (0, 0, 0), ry=180, mat="metal_red", res=1 if lod else 2)
    p.box((0, 1.13, -2.045), (W - 0.30, 0.20, 0.02), b=0, mat="metal_red", rx=0, skip="+z")
    with p.fine():
        for x in (-0.45, 0.45):
            p.box((x, 1.965, -0.78), (0.78, 0.03, 0.95), b=0.008, mat="metal_grey", rx=-7.3)
            p.box((x, 1.99, -0.38), (0.16, 0.02, 0.05), b=0.004, mat="chrome", rx=-7.3)
        for s in (-1, 1):
            p.cyl((s * 0.72, 1.36, -1.985), (s * 0.72, 1.36, -2.01), 0.085, seg=14, mat="chrome", caps=(False, True))
            p.cyl((s * 0.72, 1.36, -2.009), (s * 0.72, 1.36, -2.014), 0.070, seg=14, mat="prop_headlight", caps=(False, True))
    if lod == 1:
        for s in (-1, 1):
            p.card((s * 0.72, 1.36, -2.0), 0.15, 0.15, mat="prop_headlight")
    # Driver's place behind the tank.
    p.box((0, 0.84, 1.02), (1.55, 0.30, 1.15), b=0.03 if not lod else 0, mat="metal_white")
    p.box((0, 1.005, 0.86), (1.50, 0.03, 0.80), b=0, mat="rubber_black", skip="-y")
    p.rbox((0, 1.21, 1.28), (0.50, 0.12, 0.46), 0.04, mat="leather_black") if not lod else p.box((0, 1.21, 1.28), (0.50, 0.12, 0.46), b=0, mat="leather_black")
    p.rbox((0, 1.50, 1.52), (0.48, 0.52, 0.10), 0.04, mat="leather_black", rx=8) if not lod else p.box((0, 1.50, 1.52), (0.48, 0.52, 0.10), b=0, mat="leather_black", rx=8)
    p.box((0, 1.07, 1.30), (0.34, 0.16, 0.34), b=0, mat="metal_black", skip="-y+y")
    with p.fine():
        with p.at((0, 1.52, 0.80), rx=-32):
            p.tube([(0.19 * math.cos(t), 0, 0.19 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 17)[:-1]], 0.014, 5, mat="plastic_black", closed=True)
            p.box((0, -0.01, 0), (0.36, 0.014, 0.045), b=0.004, mat="metal_grey")
            p.cyl((0, -0.32, 0), (0, 0.0, 0), 0.022, seg=6, mat="metal_black", caps=(False, True))
        for i, x in enumerate((0.36, 0.46, 0.56)):
            p.tube([(x, 1.02, 0.78), (x, 1.40 + 0.03 * i, 0.72)], 0.010, 5, mat="chrome")
            p.sphere((x, 1.42 + 0.03 * i, 0.717), 0.024, 8, 5, mat=("plastic_red", "plastic_black", "prop_paint_yellow")[i])
    rail = [(-0.74, 0.98, 1.50), (-0.74, 1.62, 1.56), (0.74, 1.62, 1.56), (0.74, 0.98, 1.50)]
    p.tube(rail, 0.022, 6 if not lod else 4, bend=0.10 if not lod else 0, mat="metal_black")
    # Conditioner: the sled that shaves and floods the ice.
    p.box((0, 0.26, 1.66), (2.14, 0.40, 0.66), b=0.03 if not lod else 0, mat="metal_red")
    p.box((0, 0.045, 1.70), (2.16, 0.07, 0.72), b=0, mat="metal_brushed", skip="+y")
    p.box((0, 0.09, 2.06), (2.10, 0.16, 0.03), b=0, mat="prop_tarp" if lod < 2 else "metal_black", rx=-14)
    with p.fine():
        for s in (-1, 1):
            p.tube([(s * 0.55, 0.92, 1.42), (s * 0.55, 0.62, 1.72), (s * 0.55, 0.46, 1.74)], 0.026, 6, mat="chrome")
            p.box((s * 1.0, 0.72, -1.05), (0.012, 0.05, 0.9), b=0, mat="metal_black", skip="-x" if s > 0 else "+x")
        p.box((0, 0.34, -2.04), (1.5, 0.12, 0.05), b=0.012, mat="rubber_black")
        p.text("CAUTION  WIDE LOAD OF COLD", 0.050, (0, 0.30, 1.995), ry=0, mat="prop_sign_white", res=1)
    p.col((0, 1.0, -0.78), (W - 0.04, 2.0, 2.44), "metal")
    p.col((0, 0.50, 1.22), (2.0, 1.0, 1.58), "metal")
    p.col((0, 1.30, 1.42), (0.55, 0.70, 0.40), "fabric")
    p.socket("seat", (0, 1.27, 1.22))


# ---------------------------------------------------------------- benches and officials

def bottle(p, x, y, z, mat="plastic_red"):
    p.lathe([(0.0, y), (0.034, y), (0.036, y + 0.12), (0.034, y + 0.15), (0.022, y + 0.17), (0.022, y + 0.19), (0.008, y + 0.20), (0.008, y + 0.225), (0.0, y + 0.226)], 8, mat=mat, c=(x, 0, z))


def _bench(p, W, back=True):
    """Wooden bench with a white back panel and a shelf for bottles."""
    for i in range(3):
        p.box((0, 0.455, -0.10 + i * 0.115), (W, 0.035, 0.105), b=0.006 if not p.lod else 0, mat="wood_oak", grain=0, skip="" if not p.lod else "-y+z")
    n = max(2, int(round(W / 0.9)) + 1)
    for i in range(n):
        x = -W / 2 + 0.12 + (W - 0.24) * i / (n - 1)
        p.box((x, 0.22, 0.015), (0.05, 0.435, 0.30), b=0.004 if not p.lod else 0, mat="metal_grey", skip="-y+y")
    p.box((0, 0.46, 0.265), (W, 0.92, 0.03), b=0.004 if not p.lod else 0, mat="plastic_white", skip="-y")
    p.box((0, 0.93, 0.22), (W, 0.025, 0.20), b=0.006 if not p.lod else 0, mat="metal_red")
    p.box((0, 0.10, 0.247), (W, 0.18, 0.008), b=0, mat="prop_paint_yellow", skip="+z-y")
    p.col((0, 0.235, 0.01), (W, 0.47, 0.34), "wood")
    p.col((0, 0.47, 0.25), (W, 0.94, 0.10), "plastic")


@prop("bench_players", lods=(11, 60), ao=0.5, note="players' bench, repeats every 2.40 m, bottles on the shelf")
def bench_players(p):
    _bench(p, 2.4)
    with p.fine():
        for i, x in enumerate((-0.95, -0.86, -0.30, 0.38, 0.47, 0.98)):
            bottle(p, x, 0.9425, 0.21 + 0.02 * (i % 2), ("plastic_red", "prop_sign_white", "plastic_red", "prop_sign_white", "plastic_red", "plastic_black")[i])
        p.rbox((0.72, 0.482, 0.0), (0.34, 0.022, 0.22), 0.008, mat="prop_sign_white", ry=12)
        for s, x in ((1, -0.62), (0, -0.55)):
            p.cyl((x, 0.4725, -0.02 + 0.03 * s), (x, 0.497, -0.02 + 0.03 * s), 0.045 - 0.012 * s, seg=12, mat=("prop_sign_white", "plastic_black")[s], caps=(False, True))


@prop("bench_penalty", lods=(11, 60), ao=0.5, note="penalty box bench")
def bench_penalty(p):
    _bench(p, 1.6)
    with p.fine():
        p.text("THINK ABOUT IT", 0.085, (0, 0.72, 0.248), mat="prop_banner_red")
        bottle(p, 0.55, 0.9425, 0.21)


@prop("desk_timekeeper", lods=(11, 60), ao=0.5, note="scorer's table between the penalty boxes; people sit at +Z")
def desk_timekeeper(p):
    W, D, H = 1.8, 0.62, 0.92
    p.box((0, H - 0.02, 0), (W, 0.04, D), b=0.006 if not p.lod else 0, mat="prop_laminate_grey")
    p.box((0, H / 2 - 0.02, -D / 2 + 0.02), (W, H - 0.04, 0.03), b=0, mat="plastic_white", skip="-y+y")
    for s in (-1, 1):
        p.box((s * (W / 2 - 0.02), H / 2 - 0.02, 0.0), (0.04, H - 0.04, D - 0.02), b=0, mat="plastic_white", skip="-y+y")
    p.box((0, H + 0.115, -D / 2 + 0.03), (W, 0.23, 0.02), b=0.004 if not p.lod else 0, mat="metal_red", skip="-y")
    p.box((0, 0.10, -D / 2 - 0.001), (W, 0.18, 0.012), b=0, mat="prop_paint_yellow", skip="+z-y")
    with p.at((-0.35, H, 0.05), rx=0):
        p.box((0, 0.035, 0), (0.42, 0.07, 0.26), b=0.01 if not p.lod else 0, mat="metal_black", rx=8, skip="-y")
        with p.fine():
            for i in range(3):
                for j in range(5):
                    p.box((-0.14 + j * 0.055, 0.078 - 0.0075 * (i - 1), -0.03 + i * 0.05), (0.038, 0.012, 0.034), b=0.003, mat="plastic_grey" if (i + j) % 4 else "plastic_red", rx=8, skip="-y")
            p.box((0.165, 0.080, 0.0), (0.055, 0.02, 0.055), b=0.008, mat="plastic_red", rx=8, skip="-y")
            with p.at((0, 0.10, -0.085), rx=-25, ry=180):
                p.card((0, 0, -0.002), 0.34, 0.05, mat="prop_glass_dark")
                digits(p, "12:47", 0.036, (0, 0, -0.004), "prop_led_amber")
    with p.at((0.40, H, 0.0), ry=180):
        p.box((0, 0.010, 0.0), (0.34, 0.02, 0.24), b=0.004 if not p.lod else 0, mat="metal_grey", skip="-y")
        with p.at((0, 0.02, 0.118), rx=-16):
            p.box((0, 0.11, 0.004), (0.34, 0.22, 0.008), b=0, mat="metal_grey", skip="-y")
            p.card((0, 0.115, -0.0015), 0.315, 0.19, mat="screen_on")
        with p.fine():
            p.box((0, 0.0205, -0.02), (0.29, 0.002, 0.11), b=0, mat="plastic_black", skip="-y")
    with p.fine():
        p.tube([(0.02, H, 0.02), (0.02, H + 0.08, 0.0), (0.02, H + 0.24, 0.10), (0.02, H + 0.27, 0.16)], 0.006, 5, bend=0.05, mat="metal_black", caps=False)
        p.cyl((0.02, H + 0.268, 0.155), (0.02, H + 0.282, 0.205), 0.016, seg=8, mat="metal_black")
        p.cyl((0.02, H, 0.02), (0.02, H + 0.015, 0.02), 0.05, seg=12, mat="metal_black", caps=(False, True))
        p.box((0.75, H + 0.006, 0.10), (0.22, 0.012, 0.31), b=0, mat="cardboard", ry=8, skip="-y")
        p.box((0.75, H + 0.013, 0.10), (0.20, 0.002, 0.28), b=0, mat="paper_white", ry=8, skip="-y")
        mug(p, (-0.72, H, 0.05))
        p.text("OFF ICE OFFICIALS", 0.075, (0, 0.55, -D / 2 + 0.003), mat="prop_banner_red", res=1)
    p.col((0, 0.56, -0.02), (W, 1.12, D - 0.06), "plastic")


# ---------------------------------------------------------------- boards

@prop("boards_gate", lods=(12, 60, 140), ao=0.3, note="door in the boards, ice side -Z")
def boards_gate(p):
    W, H = 0.90, 1.07
    b = 0.006 if not p.lod else 0
    p.box((0, H / 2, 0), (W - 0.012, H - 0.02, 0.07), b=b, mat="plastic_white", skip="-y" if p.lod else "")
    p.box((0, 0.105, -0.0385), (W - 0.03, 0.19, 0.008), b=0, mat="prop_paint_yellow", skip="+z")
    p.box((0, H + 0.015, 0), (W - 0.004, 0.045, 0.10), b=b * 1.5, mat="plastic_red")
    if p.lod < 2:
        for s in (-1, 1):
            p.box((s * (W / 2 - 0.022), H / 2 + 0.02, 0.036), (0.035, H - 0.08, 0.012), b=0, mat="metal_grey", skip="-z")
        for y in (0.30, 0.84):
            p.box((W / 2 - 0.05, y, 0.045), (0.12, 0.06, 0.02), b=b / 2, mat="metal_grey")
    with p.fine():
        for y in (0.30, 0.84):
            p.cyl((W / 2 - 0.004, y - 0.045, 0.048), (W / 2 - 0.004, y + 0.045, 0.048), 0.014, seg=8, mat="chrome")
        p.box((-W / 2 + 0.09, 0.80, 0.050), (0.17, 0.05, 0.022), b=0.006, mat="metal_grey")
        p.tube([(-W / 2 + 0.03, 0.80, 0.075), (-W / 2 + 0.17, 0.80, 0.075)], 0.012, 6, mat="chrome")
        p.rbox((-W / 2 + 0.19, 0.86, 0.078), (0.028, 0.15, 0.028), 0.01, mat="plastic_red")
        p.text("WATCH YOUR STEP", 0.042, (0, 0.93, 0.0365), ry=0, mat="prop_banner_red", res=1)
    p.col((0, 0.545, 0), (W - 0.02, 1.09, 0.07), "plastic")


def _ad(p, lines, field, ink, extra=None):
    """An advert for the boards: a thin sheet with big lettering, readable from across the ice."""
    W, H = 2.40, 0.78
    p.box((0, 0, -0.003), (W, H, 0.006), b=0, mat=field, skip="+z")
    z = -0.0085
    if p.lod < 2:
        for y in (-1, 1):
            p.card((0, y * (H / 2 - 0.035), z), W - 0.08, 0.022, mat=ink)
    r = (2, 1, 1)[p.lod]
    big, small = lines[0], lines[1]
    shift = 0.0 if not extra else -0.32
    p.text(big, 0.235, (shift, 0.075, z), mat=ink, res=r, width=W - 0.24 - (0.62 if extra else 0))
    if p.lod < 2:
        p.text(small, 0.095, (shift, -0.185, z), mat=ink, res=1, width=W - 0.30 - (0.62 if extra else 0))
    if extra:
        with p.at((0.88, 0, z)):
            extra(p, ink, field)


def _steam_cup(p, ink, field):
    n = 1 if p.lod else 2
    p.quad((0.17, 0.10, 0), (0.12, -0.22, 0), (-0.12, -0.22, 0), (-0.17, 0.10, 0), mat=ink)
    p.quad((0.155, 0.03, -0.002), (0.135, -0.10, -0.002), (-0.135, -0.10, -0.002), (-0.155, 0.03, -0.002), mat=field)
    for x in (-0.07, 0.0, 0.07):
        p.ribbon(spline([(x, 0.13, 0), (x + 0.02, 0.18, 0), (x - 0.02, 0.23, 0), (x, 0.28, 0)], n), 0.018, mat=ink)


def _paw_slice(p, ink, field):
    p.quad((0.22, 0.20, 0), (0.0, -0.26, 0), (0.0, -0.26, 0), (-0.22, 0.20, 0), mat=ink)
    for x, y in ((0.08, 0.10), (-0.07, 0.08), (0.0, -0.06)):
        p.add(np.array([(x - 0.038 * math.cos(t), y + 0.038 * math.sin(t), -0.002) for t in np.linspace(0, 2 * math.pi, 8 if p.lod else 13)[:-1]]), [tuple(range(7 if p.lod else 12))], mat=field)


def _wrench(p, ink, field):
    p.ribbon([(0.14, -0.20, 0), (-0.10, 0.12, 0)], 0.075, mat=ink)
    a = np.linspace(math.radians(-20), math.radians(250), 7 if p.lod else 12)
    p.ribbon([(-0.14 - 0.095 * math.cos(t), 0.175 + 0.095 * math.sin(t), -0.001) for t in a], 0.060, mat=ink)


ADS = dict(
    a=(("WICKED GOOD CHOWDA", "served hot, spilled daily"), "prop_banner_red", "prop_sign_white", None),
    b=(("COLD PUCK COFFEE", "iced in every weather"), "prop_sign_white", "prop_banner_black", _steam_cup),
    c=(("SLAPSHOT PIZZA", "eight slices, five for fighting"), "prop_paint_yellow", "prop_banner_red", _paw_slice),
    d=(("GREEN LINE TOWING", "faster than the train"), "prop_sign_green", "prop_sign_white", _wrench),
    e=(("TRIPLE DECKER REALTY", "cozy means small"), "plastic_blue", "prop_sign_white", None),
    f=(("NOR'EASTER HEATING", "we also do igloos"), "prop_banner_black", "prop_paint_yellow", None),
)
for _k, (_lines, _field, _ink, _extra) in ADS.items():
    prop("boards_ad_" + _k, lods=(12, 45, 140), ao=0.05, ground=False, wall=0.001, dirt=0.05, note="advert sheet for the boards, back at z = 0, pivot at its centre: " + _lines[0].title())(
        lambda p, a=_lines, b=_field, c=_ink, d=_extra: _ad(p, a, b, c, d))


# ---------------------------------------------------------------- concourse

@prop("stand_concession", lods=(14, 60, 160), ao=0.6, note="counter with popcorn, hot dogs and drinks; back to the wall, guests at -Z")
def stand_concession(p):
    W, zc = 3.6, -0.26
    lod = p.lod
    b = 0.006 if not lod else 0
    # Front counter.
    p.box((0, 0.06, zc + 0.03), (W - 0.06, 0.12, 0.60), b=0, mat="plastic_black", skip="-y+y")
    p.box((0, 0.55, zc), (W, 0.88, 0.62), b=b, mat="metal_red", skip="+y-y")
    p.box((0, 1.01, zc - 0.02), (W + 0.04, 0.045, 0.72), b=b, mat="metal_brushed")
    if lod < 2:
        for i in range(6):
            p.box((-W / 2 + 0.3 + i * 0.6, 0.55, zc - 0.314), (0.54, 0.76, 0.012), b=b / 2, mat="prop_sign_white" if i % 2 else "metal_red", skip="+z")
    # Back wall with cabinets and a lit menu.
    zb = 0.60
    p.box((0, 1.35, zb), (W, 2.70, 0.05), b=0, mat="metal_white", skip="+z-y")
    p.box((0, 0.45, zb - 0.22), (W - 0.02, 0.90, 0.40), b=b, mat="metal_grey", skip="+z-y")
    p.box((0, 0.915, zb - 0.225), (W, 0.03, 0.43), b=b, mat="metal_brushed", skip="+z")
    p.box((0, 2.38, zb - 0.10), (W, 0.62, 0.16), b=b * 2, mat="metal_black", skip="+z")
    for i in range(3):
        x = 1.17 - i * 1.17
        p.card((x, 2.36, zb - 0.183), 1.10, 0.50, mat="prop_glass_dark")
        if lod == 2:
            p.card((x, 2.36, zb - 0.186), 0.9, 0.34, mat="screen_on")
    if lod < 2:
        menu = (("HOT", "HOT DOG|5", "PRETZEL|4", "CHOWDA|6"), ("SNACKS", "POPCORN|4", "NACHOS|6", "PEANUTS|3"), ("COLD", "SODA|3", "ICE TEA|3", "SLUSH|4"))
        for i, col in enumerate(menu):
            x = 1.17 - i * 1.17
            p.text(col[0], 0.075, (x, 2.525, zb - 0.187), mat="prop_led_amber", res=1)
            with p.fine():
                for j, row in enumerate(col[1:]):
                    a, c = row.split("|")
                    p.text(a, 0.052, (x + 0.42, 2.42 - j * 0.095, zb - 0.187), mat="prop_sign_white", res=1, align="LEFT")
                    p.text(c, 0.052, (x - 0.42, 2.42 - j * 0.095, zb - 0.187), mat="prop_led_amber", res=1, align="RIGHT")
    # Sign on a beam over the counter.
    for s in (-1, 1):
        p.box((s * (W / 2 - 0.05), 1.86, zc - 0.05), (0.07, 1.66, 0.07), b=b, mat="metal_black", skip="-y+y")
        p.box((s * (W / 2 - 0.05), 2.66, 0.15), (0.07, 0.07, 0.86), b=0, mat="metal_black", skip="-z+z")
    p.box((0, 2.55, zc - 0.07), (W, 0.30, 0.10), b=b * 2, mat="metal_red")
    p.text("THE FACE OFF GRILL", 0.17, (0, 2.55, zc - 0.124), mat="prop_sign_white", res=1 if lod else 2)
    p.box((0, 2.385, zc + 0.02), (W - 0.3, 0.03, 0.05), b=0, mat="light_warm", skip="+y")
    # Popcorn machine.
    with p.at((1.25, 1.03, zc + 0.06)):
        p.box((0, 0.05, 0), (0.56, 0.10, 0.42), b=b, mat="metal_red", skip="-y")
        p.box((0, 0.66, 0), (0.58, 0.13, 0.44), b=b, mat="metal_red")
        for sx in (-1, 1):
            for sz in (-1, 1):
                p.box((sx * 0.265, 0.35, sz * 0.195), (0.02, 0.50, 0.02), b=0, mat="chrome", skip="-y+y")
        p.box((0, 0.35, 0), (0.53, 0.50, 0.39), b=0, mat="glass_clear", skip="-y+y+z")
        p.box((0, 0.588, 0), (0.40, 0.012, 0.26), b=0, mat="light_warm", skip="+y")
        if lod == 0:
            heap = lambda u, v: vec((u - 0.5) * 0.50, 0.10 + 0.17 * (math.sin(math.pi * u) * math.sin(math.pi * v)) ** 0.7 + 0.012 * math.sin(u * 37 + v * 23) * math.sin(math.pi * u) * math.sin(math.pi * v), (v - 0.5) * 0.36)  # noqa: E731
            p.shell(heap, 9, 7, mat="prop_paint_cream", smooth=20, flip=True)
            p.cyl((0.06, 0.44, 0), (0.06, 0.55, 0), 0.085, seg=12, mat="chrome")
        else:
            p.box((0, 0.17, 0), (0.48, 0.14, 0.34), b=0, mat="prop_paint_cream", skip="-y")
        if lod < 2:
            p.text("POPCORN", 0.075, (0, 0.662, -0.223), mat="prop_paint_yellow", res=1)
    # Hot dog roller, till, cups.
    with p.at((0.30, 1.03, zc + 0.04)):
        p.box((0, 0.07, 0), (0.62, 0.14, 0.40), b=b, mat="metal_brushed", skip="-y")
        with p.fine():
            for i in range(6):
                p.cyl((-0.27, 0.15, -0.14 + i * 0.056), (0.27, 0.15, -0.14 + i * 0.056), 0.014, seg=6, mat="chrome", caps=(False, False))
            for i in range(5):
                for x in (-0.13, 0.12):
                    if (i, x) != (3, 0.12):
                        p.tube([(x - 0.085, 0.172, -0.112 + i * 0.056), (x + 0.085, 0.172, -0.112 + i * 0.056)], 0.014, 6, mat="prop_fabric_rust")
        for s in (-1, 1):
            p.box((s * 0.30, 0.26, 0.0), (0.012, 0.24, 0.36), b=0, mat="chrome", skip="-y")
        p.quad((0.295, 0.375, -0.10), (0.295, 0.20, -0.19), (-0.295, 0.20, -0.19), (-0.295, 0.375, -0.10), mat="glass_clear")
        p.box((0, 0.38, 0.03), (0.61, 0.012, 0.27), b=0, mat="metal_brushed")
    with p.at((-0.62, 1.03, zc + 0.06), ry=180):
        p.box((0, 0.02, 0.05), (0.22, 0.04, 0.22), b=b, mat="plastic_black", skip="-y")
        with p.at((0, 0.20, 0.02), rx=-15):
            p.box((0, 0, 0.012), (0.36, 0.25, 0.03), b=b, mat="plastic_black")
            p.card((0, 0, -0.0045), 0.33, 0.21, mat="screen_on")
    with p.fine():
        for i in range(3):
            p.lathe([(0.030, 1.03), (0.045, 1.03 + 0.24 + i * 0.05), (0.047, 1.035 + 0.24 + i * 0.05), (0.040, 1.03 + 0.235 + i * 0.05)], 10, mat=("prop_sign_white", "plastic_red", "prop_sign_white")[i], c=(-1.10 - i * 0.105, 0, zc + 0.12))
        p.box((-1.52, 1.12, zc - 0.10), (0.20, 0.16, 0.15), b=0.008, mat="metal_brushed", skip="-y")
        p.box((-1.52, 1.205, zc - 0.10), (0.15, 0.02, 0.09), b=0, mat="paper_white", skip="-y")
    # Soda fountain and shelves at the back.
    with p.at((-1.15, 0.93, zb - 0.24)):
        p.box((0, 0.36, 0.04), (0.80, 0.72, 0.30), b=b * 2, mat="metal_black", skip="-y")
        p.box((0, 0.03, -0.09), (0.78, 0.05, 0.20), b=b, mat="metal_brushed", skip="-y")
        for i in range(5):
            x = 0.29 - i * 0.145
            p.card((x, 0.56, -0.1125), 0.12, 0.20, mat=("plastic_red", "prop_paint_lime", "prop_paint_orange", "plastic_blue", "prop_sign_white")[i])
            with p.fine():
                p.box((x, 0.38, -0.135), (0.05, 0.10, 0.06), b=0.008, mat="plastic_grey")
                p.cyl((x, 0.30, -0.14), (x, 0.34, -0.14), 0.012, seg=6, mat="chrome")
    if lod < 2:
        p.box((0.55, 1.45, zb - 0.14), (1.9, 0.025, 0.24), b=0, mat="metal_brushed", skip="+z")
        rng = np.random.default_rng(2)
        for i in range(11 if not lod else 5):
            q = 1.36 - i * (0.165 if not lod else 0.36)
            p.box((q, 1.4625 + 0.11, zb - 0.14), (0.11, 0.22, 0.10), b=0, mat=("cardboard", "metal_red", "prop_paint_yellow", "prop_sign_white")[int(rng.integers(4))], skip="-y+z")
    p.col((0, 0.515, zc), (W, 1.03, 0.66), "metal")
    p.col((0, 1.35, zb - 0.02), (W, 2.70, 0.10), "metal")
    p.col((0, 0.46, zb - 0.22), (W - 0.02, 0.92, 0.40), "metal")
    p.col((0, 2.55, zc - 0.07), (W, 0.30, 0.10), "metal")
    p.socket("light", (0, 2.33, zc + 0.02), down=True)


def cup_trophy(p, x, y, z, h, mat="brass"):
    """Two-handled cup on a dark base, h high."""
    n = 10 if not p.lod else 6
    s = h / 0.40
    p.box((x, y + 0.03 * s, z), (0.13 * s, 0.06 * s, 0.13 * s), b=0.004 if not p.lod else 0, mat="wood_dark", skip="-y")
    prof = [(0.045, 0.06), (0.040, 0.075), (0.014, 0.10), (0.012, 0.14), (0.022, 0.155), (0.060, 0.20), (0.082, 0.28), (0.092, 0.38), (0.096, 0.385), (0.092, 0.39), (0.080, 0.37), (0.0, 0.24)]
    p.lathe([(a * s, y + b * s) for a, b in (prof if not p.lod else prof[::2] + prof[-1:])], n, mat=mat, c=(x, 0, z))
    with p.fine():
        for d in (-1, 1):
            p.tube(spline([(x + d * 0.088 * s, y + 0.35 * s, z), (x + d * 0.145 * s, y + 0.345 * s, z), (x + d * 0.135 * s, y + 0.26 * s, z), (x + d * 0.072 * s, y + 0.225 * s, z)], 2), 0.0065 * s, 4, mat=mat, caps=False)


@prop("trophy_case", lods=(12, 60), ao=0.6, note="oak and glass, back to the wall")
def trophy_case(p):
    W, H, D = 2.4, 2.1, 0.46
    b = 0.006 if not p.lod else 0
    p.box((0, 0.20, 0.0), (W, 0.40, D), b=b, mat="wood_dark", skip="-y", grain=0)
    p.box((0, H - 0.06, 0.0), (W, 0.12, D), b=b, mat="wood_dark", grain=0)
    p.box((0, (0.40 + H - 0.12) / 2, D / 2 - 0.015), (W - 0.04, H - 0.52, 0.02), b=0, mat="prop_banner_red", skip="+z-y+y")
    for s in (-1, 0, 1):
        for z in ((-D / 2 + 0.02, D / 2 - 0.02) if s else (-D / 2 + 0.02,)):
            p.box((s * (W / 2 - 0.02), (0.40 + H - 0.12) / 2, z), (0.04, H - 0.52, 0.04), b=0.003 if not p.lod else 0, mat="wood_dark", skip="-y+y", grain=1)
    p.card((0, (0.40 + H - 0.12) / 2, -D / 2 + 0.012), W - 0.08, H - 0.52, mat="glass_clear")
    for s, f in ((-1, "-x"), (1, "+x")):
        p.card((s * (W / 2 - 0.012), (0.40 + H - 0.12) / 2, 0), D - 0.08, H - 0.52, mat="glass_clear", face=f)
    for y in (0.93, 1.46):
        p.box((0, y, 0.01), (W - 0.08, 0.012, D - 0.10), b=0, mat="glass_clear")
    p.box((0, H - 0.128, -0.05), (W - 0.2, 0.014, 0.08), b=0, mat="light_panel", skip="+y")
    # First shelf: a framed jersey and pucks, then cups.
    cups = ((0.95, 0.406, 0.44, "brass"), (0.45, 0.406, 0.34, "chrome"), (-0.42, 0.406, 0.40, "brass"), (0.98, 0.936, 0.30, "chrome"), (0.62, 0.936, 0.40, "brass"), (-0.55, 0.936, 0.34, "brass"), (-0.98, 0.936, 0.42, "chrome"), (0.80, 1.466, 0.36, "brass"), (-0.30, 1.466, 0.30, "chrome"), (-0.90, 1.466, 0.40, "brass"))
    for x, y, h, m in cups:
        cup_trophy(p, x, y, 0.03, h, m)
    with p.at((0.03, 1.17, 0.19)):
        p.box((0, 0, 0), (0.62, 0.42, 0.02), b=0, mat="wood_oak", skip="+z")
        p.quad((0.20, 0.17, -0.012), (0.13, -0.17, -0.012), (-0.13, -0.17, -0.012), (-0.20, 0.17, -0.012), mat="prop_sign_white")
        p.quad((0.27, 0.15, -0.0125), (0.24, 0.03, -0.0125), (0.165, 0.05, -0.0125), (0.19, 0.17, -0.0125), mat="prop_sign_white")
        p.quad((-0.19, 0.17, -0.0125), (-0.165, 0.05, -0.0125), (-0.24, 0.03, -0.0125), (-0.27, 0.15, -0.0125), mat="prop_sign_white")
        p.card((0, -0.105, -0.0145), 0.27, 0.035, mat="prop_banner_red")
        p.text("19", 0.13, (0, 0.03, -0.0145), mat="prop_banner_red", res=1)
    with p.fine():
        for i, x in enumerate((-0.05, 0.05, 0.15)):
            with p.at((x, 1.466 + 0.043, 0.05), rx=80):
                p.cyl((0, -0.0127, 0), (0, 0.0127, 0), 0.0381, seg=12, mat="rubber_black")
            p.box((x, 1.472, 0.055), (0.05, 0.012, 0.04), b=0, mat="wood_oak", skip="-y")
        for i, x in enumerate((-0.10, 0.10)):
            p.box((-0.92 + 0.0 + i * 0.26, 0.50, 0.14), (0.20, 0.16, 0.012), b=0, mat="wood_oak", rx=-14)
            with p.at((-0.92 + i * 0.26, 0.50, 0.132), rx=-14):
                p.card((0, 0, -0.0035), 0.17, 0.13, mat="paper_white")
                p.card((0, 0.0, -0.0045), 0.13, 0.07, mat=("metal_grey", "prop_bronze_dark")[i])
        p.text("HUSKY HOCKEY SINCE 1929", 0.055, (0, H - 0.06, -D / 2 - 0.0015), mat="brass", res=1)
    p.col((0, H / 2, 0), (W, H, D - 0.02), "glass")
    p.socket("light", (0, H - 0.17, -0.05), down=True)


def stick(p, L=1.50, mat="wood_oak", tape="plastic_black", curve=1):
    """Hockey stick: butt end at the origin, shaft up along +Y, blade at the top pointing to +X."""
    p.box((0, L / 2, 0), (0.020, L, 0.030), b=0.004 if not p.lod else 0, mat=mat, skip="" if not p.lod else "-y")
    with p.fine():
        p.box((0, 0.06, 0), (0.023, 0.13, 0.033), b=0.005, mat=tape, skip="+y")
    n = 5 if not p.lod else 2
    rows = []
    for i in range(n):
        t = i / (n - 1)
        x, y, z = 0.31 * t - 0.01, L - 0.01 + 0.105 * t ** 0.6 * 0.55 + 0.02 * t, curve * 0.035 * t * t
        h = 0.040 - 0.010 * (1 - t) if i < n - 1 or p.lod else 0.024
        rows.append([(x, y - h, z - 0.006), (x, y + h, z - 0.006), (x, y + h, z + 0.006), (x, y - h, z + 0.006)])
    p.loft(rows, mat=tape, smooth=40)


@prop("rack_sticks", lods=(12, 60), ao=0.4, note="wall rack with nine hockey sticks, blades up; back to the wall")
def rack_sticks(p):
    W = 1.6
    b = 0.006 if not p.lod else 0
    p.box((0, 0.10, 0.0), (W, 0.20, 0.42), b=b, mat="wood_ply", skip="-y+y")
    p.box((0, 0.06, 0.0), (W - 0.03, 0.02, 0.39), b=0, mat="rubber_black", skip="-y")
    p.box((0, 0.55, 0.20), (W, 1.10, 0.02), b=0, mat="wood_ply", skip="+z-y")
    p.box((0, 1.05, 0.12), (W, 0.05, 0.16), b=b, mat="metal_red", skip="+z")
    wood = ("wood_oak", "plastic_black", "plastic_red", "wood_oak", "metal_white", "plastic_black", "wood_oak", "plastic_red", "metal_white")
    for i in range(9):
        x = -0.70 + i * 0.165
        if p.lod and i % 2:
            continue
        with p.at((x, 0.07, -0.06), rx=6.5, rz=(-2, 1, 2, -1, 0, 2, -2, 1, 0)[i]):
            stick(p, 1.42 + 0.03 * (i % 3), wood[i], "plastic_black" if i % 3 else "prop_sign_white", 1 if i % 2 else -1)
        with p.fine():
            for s in (-1, 1):
                p.box((x + s * 0.028, 1.05, 0.02), (0.010, 0.04, 0.07), b=0, mat="metal_red", skip="+z")
    p.col((0, 0.80, 0.08), (W, 1.60, 0.28), "wood")
