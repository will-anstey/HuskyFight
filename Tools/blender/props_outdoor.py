"""Street and campus furniture: lamps, benches, lawn chairs, racks, signs, phones, fences, bins and the bus shelter.

Shapes and colours follow photographs of the campus (Centennial Common, Krentzman Quadrangle, Huntington Avenue).
"""
import json
import math
import os

import numpy as np

from props_lib import arc, bezier, circle, fillet, poly_area, prop, rrect, spline, unit, variant, vec


def bolts(p, r, n, y, size=0.012, mat="metal_galvanized"):
    with p.fine():
        for i in range(n):
            a = 2 * math.pi * (i + 0.5) / n
            p.cyl((r * math.cos(a), y, r * math.sin(a)), (r * math.cos(a), y + 0.022, r * math.sin(a)), size, seg=6, mat=mat)


# ---------------------------------------------------------------- lamps

@prop("lamp_campus", lods=(18, 70, 320), dirt=0.25, note="walkway lamp, black pole with a frosted lens under a flat hat")
def lamp_campus(p):
    with p.use("metal_black"):
        p.cyl((0, 0, 0), (0, 0.022, 0), 0.165, seg=16, bevel=0.005)
        bolts(p, 0.135, 4, 0.02)
        with p.fine(2):
            p.lathe([(0.108, 0.02), (0.108, 0.10), (0.088, 0.15), (0.074, 0.34), (0.078, 0.36), (0.07, 0.38)], seg=14, rm=0.1)
        p.cyl((0, 0.02, 0), (0, 4.06, 0), 0.066, 0.046, seg=12, caps=(False, False))
        p.lathe([(0.046, 4.00), (0.066, 4.03), (0.066, 4.07), (0.118, 4.10), (0.118, 4.125), (0, 4.125)], seg=16, rm=0.1)
        with p.fine():
            for i in range(4):
                a = math.radians(45 + 90 * i)
                p.tube([(0.112 * math.cos(a), 4.11, 0.112 * math.sin(a)), (0.13 * math.cos(a), 4.41, 0.13 * math.sin(a))], 0.007, seg=5, caps=False)
            p.box((0, 0.62, -0.062), (0.075, 0.13, 0.012), b=0.003)
        p.lathe([(0.0, 4.402), (0.27, 4.402), (0.285, 4.412), (0.285, 4.428), (0.20, 4.468), (0.09, 4.492), (0.045, 4.50), (0.03, 4.535), (0, 4.545)],
                seg=24, rm=0.3, tol=0.02)
    p.lathe([(0.082, 4.126), (0.104, 4.25), (0.108, 4.401)], seg=16, rm=0.1, mat="light_warm")
    p.socket("light", (0, 4.27, 0), down=True)
    p.col((0, 2.0, 0), (0.14, 4.0, 0.14), "metal")


def bell(p, c, k=1.0, drop=0.0, mat="metal_black", lens="light_warm"):
    """Bell-shaped pendant luminaire hanging from c."""
    with p.at(c, s=k):
        p.lathe([(0.0, 0.0), (0.05, -0.005), (0.062, -0.05), (0.085, -0.075), (0.085, -0.10), (0.075, -0.115), (0.11, -0.17), (0.165, -0.24),
                 (0.20, -0.33), (0.235, -0.40), (0.265, -0.43), (0.265, -0.455), (0.245, -0.455)][::-1], seg=18, rm=0.2, mat=mat, tol=0.03)
        # Shallow frosted bowl under the bell.
        p.lathe([(0.0, -0.545), (0.10, -0.53), (0.175, -0.495), (0.215, -0.452)], seg=16, rm=0.2, mat=lens, tol=0.03)


@prop("lamp_street", lods=(25, 90, 420), dirt=0.3, note="Huntington Avenue lamp: cabinet base, fluted shaft, gooseneck towards the road at -Z")
def lamp_street(p):
    with p.use("metal_black"):
        p.box((0, 0.045, 0), (0.50, 0.09, 0.50), b=0.012, skip="-y")
        p.box((0, 0.60, 0), (0.41, 1.02, 0.41), b=0.014, skip="-y+y")
        p.box((0, 1.14, 0), (0.46, 0.07, 0.46), b=0.014)
        with p.fine():
            for s in (-1, 1):
                p.box((0, 0.60, s * 0.21), (0.31, 0.86, 0.012), b=0.004)
                p.box((s * 0.21, 0.60, 0), (0.012, 0.86, 0.31), b=0.004)
            p.cyl((0.11, 0.62, -0.216), (0.11, 0.62, -0.23), 0.016, seg=8)
        p.lathe([(0.19, 1.175), (0.19, 1.21), (0.15, 1.25), (0.165, 1.31), (0.13, 1.36), (0.115, 1.48), (0.125, 1.52), (0.098, 1.56), (0.070, 1.57)], seg=16, rm=0.19, tol=0.03)
        # Fluted shaft: twelve ridges at LOD0, a plain cone further away.
        if p.lod == 0:
            n, ring = 12, []
            for i in range(n):
                a0 = 2 * math.pi * i / n
                ring += [(math.cos(a0 - 0.13), math.sin(a0 - 0.13)), (math.cos(a0 + 0.13), math.sin(a0 + 0.13)), (0.84 * math.cos(a0 + math.pi / n), 0.84 * math.sin(a0 + math.pi / n))]
            p.sweep([(0, 1.55, 0), (0, 7.45, 0)], [(-x, y) for x, y in ring][::-1], up=(0, 0, 1), scale=[0.098, 0.066], caps=False, smooth=25)
        else:
            p.cyl((0, 1.5, 0), (0, 7.45, 0), 0.094, 0.063, seg=12, caps=(False, False))
        p.lathe([(0.066, 7.40), (0.088, 7.44), (0.088, 7.50), (0.07, 7.53), (0.055, 7.58), (0.052, 7.62)], seg=12, rm=0.1, tol=0.02)
        neck = bezier((0, 7.55, 0), (0, 8.75, 0.02), (0, 8.95, -1.38), (0, 8.36, -1.42), 14 if p.lod == 0 else 6 if p.lod == 1 else 3)
        p.sweep(neck, circle(0.034, p.sides(0.04, 8)), scale=np.linspace(1.3, 0.8, len(neck)), smooth=60, up=(1, 0, 0), spin="transport")
        with p.fine():
            scroll = [(0, 7.72, -0.05)] + [(0, 8.0 + 0.16 * math.sin(math.radians(a)) * (1 - a / 900), -0.26 + 0.17 * math.cos(math.radians(a)) * (1 - a / 900)) for a in range(-60, 420, 40)]
            p.tube(scroll, 0.013, seg=6)
            k = max(range(len(neck)), key=lambda i: neck[i][1])
            p.sphere(neck[k] + vec(0, 0.055, 0), 0.03, seg=8, rings=5)
    bell(p, (0, 8.40, -1.42), 1.05)
    p.socket("light", (0, 7.80, -1.42), down=True)
    p.col((0, 0.60, 0), (0.42, 1.2, 0.42), "metal")
    p.col((0, 4.4, 0), (0.18, 6.4, 0.18), "metal")


@prop("lamp_street_banner", lods=(25, 90, 420), dirt=0.3, note="lamp_street with a pair of banners on the shaft")
def lamp_street_banner(p):
    lamp_street(p)
    _banners(p, 4.35, 1.35, 0.52, "HUSKIES", "BOSTON", gap=0.12)


# ---------------------------------------------------------------- seats

@prop("bench_campus", lods=(14, 130), note="1.8 m bench of black steel slats, sitter faces -Z")
def bench_campus(p):
    _bench(p, "metal_black", (0.052, 0.014))


@prop("bench_campus_wood", lods=(14, 130), note="the same bench with oak slats")
def bench_campus_wood(p):
    _bench(p, "wood_oak", (0.062, 0.026))


def _bench(p, slat, size):
    w, t = size
    # Seat and back profile (z, y) that the slats follow, from the front edge to the top.
    seat = [(-0.285, 0.415), (-0.235, 0.442), (-0.165, 0.440), (-0.095, 0.432), (-0.025, 0.424), (0.045, 0.420)]
    back = [(0.150, 0.520), (0.172, 0.595), (0.196, 0.670), (0.222, 0.745), (0.250, 0.820)]
    ang = [-38, -4, 5, 7, 6, 3]
    if p.lod == 0:
        for (z, y), a in zip(seat, ang):
            p.box((0, y, z), (1.74, t, w), b=0.004, mat=slat, rx=-a, var=0.35 + 0.3 * p.rng.random())
        for (z, y) in back:
            p.box((0, y, z), (1.74, w, t), b=0.004, mat=slat, rx=17, var=0.35 + 0.3 * p.rng.random())
    else:
        for z, y in ((-0.20, 0.44), (-0.01, 0.424)):
            p.box((0, y, z), (1.74, t, 0.15), mat=slat)
        for z, y in ((0.172, 0.595), (0.238, 0.785)):
            p.box((0, y, z), (1.74, 0.13, t), mat=slat, rx=17)
    with p.use("metal_black"):
        for x in (-0.84, 0.0, 0.84):
            if x == 0 and p.lod:
                continue
            leg = [(-0.27, 0.0), (-0.235, 0.0), (-0.225, 0.36), (0.075, 0.375), (0.10, 0.36), (0.20, 0.0), (0.245, 0.0), (0.135, 0.42), (0.275, 0.845),
                   (0.235, 0.855), (0.095, 0.44), (0.05, 0.405), (-0.24, 0.42), (-0.275, 0.40)]
            if p.lod:
                p.box((x, 0.205, -0.25), (0.04, 0.41, 0.035), skip="-y")
                p.box((x, 0.205, 0.17), (0.04, 0.42, 0.035), skip="-y", rx=-13)
                p.box((x, 0.64, 0.185), (0.04, 0.44, 0.03), rx=17)
            else:
                p.extrude(leg, x - 0.021, x + 0.021, "x", bevel=0.004)
            if x:
                arm = [(x, 0.40, -0.262), (x, 0.635, -0.285), (x, 0.66, -0.25), (x, 0.655, 0.0), (x, 0.60, 0.17)]
                p.tube(arm, 0.017, seg=7, bend=0.03, n=2)
            with p.fine():
                for z in (-0.253, 0.222):
                    p.box((x, 0.008, z), (0.075, 0.016, 0.075), b=0.003, skip="-y")
    p.col((0, 0.21, -0.07), (1.74, 0.42, 0.42), "metal" if slat == "metal_black" else "wood")
    p.col((0, 0.62, 0.20), (1.74, 0.44, 0.10), "metal" if slat == "metal_black" else "wood")


@prop("bench_stone", lods=(14, 150), note="granite block bench")
def bench_stone(p):
    p.box((0, 0.375, 0), (1.80, 0.15, 0.50), b=0.012, mat="granite_grey")
    for x in (-0.62, 0.62):
        p.box((x, 0.15, 0), (0.26, 0.30, 0.38), b=0.010, mat="granite_grey", skip="-y+y", var=0.4 if x < 0 else 0.6)
    p.col((0, 0.225, 0), (1.74, 0.44, 0.44), "concrete")


@prop("table_picnic", lods=(14, 130), note="picnic table with attached benches on a steel frame")
def table_picnic(p):
    _picnic(p, "wood_oak", "metal_black")


@prop("table_picnic_red", lods=(14, 130), note="picnic table, red coated steel")
def table_picnic_red(p):
    _picnic(p, "metal_red", "metal_black")


def _picnic(p, top, leg):
    if p.lod == 0:
        for i in range(5):
            z = (i - 2) * 0.146
            p.box((0, 0.742, z), (1.80, 0.036, 0.138), b=0.005, mat=top, var=0.3 + 0.4 * p.rng.random())
        for s in (-1, 1):
            for k in (0, 1):
                p.box((0, 0.437, s * (0.565 + 0.146 * k)), (1.80, 0.036, 0.138), b=0.005, mat=top, var=0.3 + 0.4 * p.rng.random())
    else:
        p.box((0, 0.742, 0), (1.80, 0.036, 0.72), mat=top)
        for s in (-1, 1):
            p.box((0, 0.437, s * 0.638), (1.80, 0.036, 0.284), mat=top)
    with p.use(leg):
        for x in (-0.62, 0.62):
            for s in (-1, 1):
                p.tube([(x, 0.025, s * 0.70), (x, 0.41, s * 0.40), (x, 0.70, s * 0.22)], 0.024, seg=8, caps=False)
                with p.fine():
                    p.cyl((x, 0, s * 0.715), (x, 0.012, s * 0.715), 0.045, seg=8)
            p.box((x, 0.712, 0), (0.045, 0.028, 0.66), b=0.003)
            p.box((x, 0.407, 0), (0.045, 0.028, 1.38), b=0.003)
        with p.fine():
            p.tube([(-0.62, 0.50, 0), (0.62, 0.50, 0)], 0.016, seg=6, caps=False)
            for x in (-0.62, 0.62):
                p.tube([(x, 0.70, 0), (x, 0.415, 0)], 0.016, seg=6, caps=False)
    s = "wood" if top == "wood_oak" else "metal"
    p.col((0, 0.60, 0), (1.76, 0.31, 0.68), s)
    for k in (-1, 1):
        p.col((0, 0.22, k * 0.638), (1.76, 0.43, 0.26), s)


def _adirondack(p, m):
    v = lambda: 0.3 + 0.4 * p.rng.random()  # noqa: E731
    with p.use(m):
        # Side stringers double as the back legs and run out far behind the chair.
        side = [(-0.345, 0.375), (-0.345, 0.270), (0.36, 0.0), (0.52, 0.0), (0.525, 0.028), (0.18, 0.232), (-0.02, 0.268), (-0.31, 0.378)]
        for s in (-1, 1):
            p.extrude(side, s * 0.247 - 0.013, s * 0.247 + 0.013, "x", bevel=0.004, tol=-1, var=v())
            p.box((s * 0.275, 0.275, -0.285), (0.026, 0.55, 0.10), b=0.004, skip="-y", var=v())
            arm = [(s * 0.232, -0.36), (s * 0.236, 0.10), (s * 0.285, 0.345), (s * 0.345, 0.345), (s * 0.385, 0.05), (s * 0.395, -0.30)]
            arm += [(s * (0.313 + 0.082 * math.cos(math.radians(a))), -0.33 - 0.075 * math.sin(math.radians(a))) for a in ((25, 90, 155) if p.lod == 0 else (90,))]
            p.extrude(arm, 0.552, 0.576, "y", bevel=0.005, tol=-1, var=v())
            with p.fine():
                p.box((s * 0.318, 0.49, -0.285), (0.06, 0.122, 0.024), b=0.003, var=v())
        # Seat slats follow the hollow of the stringers.
        line = [(-0.335, 0.372), (-0.245, 0.366), (-0.155, 0.332), (-0.065, 0.299), (0.025, 0.274), (0.112, 0.256)]
        tilt = [8, -16, -20, -18, -14, -11]
        if p.lod == 0:
            for (z, y), a in zip(line, tilt):
                p.box((0, y + 0.012, z), (0.552, 0.021, 0.082), b=0.004, rx=-a, var=v())
        else:
            p.quad((0.27, 0.262, 0.15), (0.27, 0.385, -0.37), (-0.27, 0.385, -0.37), (-0.27, 0.262, 0.15), uv=(0, 0, 0.5, 0.5))
            p.quad((-0.27, 0.385, -0.37), (0.27, 0.385, -0.37), (0.27, 0.355, -0.37), (-0.27, 0.355, -0.37), uv=(0, 0, 0.5, 0.03))
        # Fan back: seven slats, wider towards the top, their ends on an arc.
        with p.at((0, 0.245, 0.155), rx=26):
            n = 7
            if p.lod == 0:
                for i in range(n):
                    k = i - 3
                    xb, xt = k * 0.0665, k * 0.0985
                    h = 0.80 - 0.0155 * k * k
                    wb, wt = 0.030, 0.045
                    lean = 0.0125 * k
                    o = [(xb - wb, 0.0), (xb + wb, 0.0), (xt + wt, h - 0.022 - lean), (xt + wt * 0.55, h - lean * 0.4), (xt - wt * 0.55, h + lean * 0.4), (xt - wt, h - 0.022 + lean)]
                    p.extrude(o, 0.0, 0.020, "z", bevel=0.004, var=v(), tol=-1)
                p.box((0, 0.10, 0.034), (0.47, 0.07, 0.024), b=0.004)
                p.box((0, 0.345, 0.034), (0.60, 0.07, 0.024), b=0.004)
            else:
                o = [(-0.23, 0.0), (0.23, 0.0), (0.335, 0.62), (0.25, 0.725), (0.0, 0.80), (-0.25, 0.725), (-0.335, 0.62)]
                p.extrude(o, 0.0, 0.020, "z", tol=-1)
    p.col((0, 0.18, -0.10), (0.60, 0.36, 0.50), "wood")
    p.col((0, 0.60, 0.30), (0.56, 0.62, 0.14), "wood")


@prop("chair_adirondack", lods=(12, 130), note="lawn chair, orange")
def chair_adirondack(p):
    _adirondack(p, "prop_paint_orange")


for _n, _m in (("green", "prop_paint_lime"), ("blue", "prop_paint_sky"), ("red", "prop_paint_crimson"), ("cream", "prop_paint_cream")):
    variant("chair_adirondack_" + _n, "chair_adirondack", {"prop_paint_orange": _m})


# ---------------------------------------------------------------- bicycles

@prop("bike_rack", lods=(12, 110), note="three loops 0.75 m apart; bicycles stand along Z beside a loop; players fit between them")
def bike_rack(p):
    for x in (-0.75, 0.0, 0.75):
        p.tube([(x, 0.0, -0.31), (x, 0.86, -0.31), (x, 0.86, 0.31), (x, 0.0, 0.31)], 0.024, seg=9, bend=0.20, n=5, mat="metal_black", caps=False)
        with p.fine():
            for z in (-0.31, 0.31):
                p.cyl((x, 0.0, z), (x, 0.012, z), 0.062, seg=12, bevel=0.003, mat="metal_black")
        p.col((x, 0.42, 0), (0.05, 0.84, 0.64), "metal")
    for z in (-0.31, 0.31):
        p.box((0, 0.006, z), (1.78, 0.012, 0.06), b=0.002, mat="metal_black", skip="-y")


def _wheel(p, c, r, rim="metal_black"):
    """Wheel in the YZ plane."""
    x, y, z = c
    seg = (20, 8, 6)[p.lod]
    ring = [(x, y + r * math.sin(2 * math.pi * i / seg), z + r * math.cos(2 * math.pi * i / seg)) for i in range(seg)]
    if p.lod == 0:
        p.sweep(ring, circle(0.019, 5), closed=True, up=(1, 0, 0), mat="rubber_black", smooth=80)
        inner = [(x, y + (q[1] - y) * 0.925, z + (q[2] - z) * 0.925) for q in ring]
        p.sweep(inner, rrect(0.020, 0.018, 0), closed=True, up=(1, 0, 0), mat=rim, smooth=30)
        n = 14
        for i in range(n):
            a = 2 * math.pi * i / n
            s = 0.014 if i % 2 else -0.014
            q = (x, y + 0.90 * r * math.sin(a), z + 0.90 * r * math.cos(a))
            b = a + (0.5 if i % 4 < 2 else -0.5)
            h = (x + s, y + 0.02 * math.sin(b), z + 0.02 * math.cos(b))
            p.tube([h, q], 0.0016, seg=3, mat="metal_galvanized", caps=False)
        p.cyl((x - 0.03, y, z), (x + 0.03, y, z), 0.021, seg=8, mat="metal_brushed")
    else:
        # A flat ring seen from both sides.
        for s in (-1, 1):
            v = [(x + s * 0.016, y + k * r * math.sin(2 * math.pi * i / seg), z + k * r * math.cos(2 * math.pi * i / seg)) for k in (1.05, 0.90) for i in range(seg)]
            f = [(i, (i + 1) % seg, seg + (i + 1) % seg, seg + i) for i in range(seg)]
            p.add(v, f if s < 0 else [q[::-1] for q in f], mat="rubber_black", smooth=20)


def _bike(p, paint):
    r, zf, zr = 0.335, -0.52, 0.51
    with p.at((0, 0, 0), rz=0):
        _wheel(p, (0, r + 0.019, zf), r)
        _wheel(p, (0, r + 0.019, zr), r)
        bb, seat, head_t, head_b = (0, 0.29, 0.09), (0, 0.80, 0.235), (0, 0.855, -0.335), (0, 0.70, -0.375)
        hub_r, hub_f = (0, r + 0.019, zr), (0, r + 0.019, zf)
        with p.use(paint):
            p.tube([bb, seat], 0.0155, seg=7, caps=False)
            p.tube([vec(seat) - vec(0, 0.035, 0.01), head_t], 0.0145, seg=7, caps=False)
            p.tube([bb, head_b], 0.0185, seg=7, caps=False)
            p.tube([vec(head_b) + vec(0, -0.02, -0.005), vec(head_t) + vec(0, 0.03, 0.008)], 0.0195, seg=8)
            for s in ((-1, 1) if p.lod == 0 else (0,)):
                if p.lod == 2:
                    p.tube([bb, hub_r, (0, seat[1] - 0.06, seat[2])], 0.010, seg=3, caps=False)
                    p.tube([head_b, hub_f], 0.011, seg=3, caps=False)
                    break
                o = s * 0.055
                p.tube([(s * 0.02, bb[1], bb[2] + 0.02), (o, hub_r[1], hub_r[2])], 0.009, seg=5, caps=False)
                p.tube([(s * 0.015, seat[1] - 0.06, seat[2]), (o, hub_r[1], hub_r[2])], 0.008, seg=5, caps=False)
                p.tube([(s * 0.03, head_b[1] - 0.03, head_b[2]), (s * 0.052, 0.60, -0.415), (s * 0.052, hub_f[1], hub_f[2])], 0.0105, seg=6, bend=0.05, n=2, caps=False)
        with p.use("plastic_black"):
            p.tube([seat, (0, 0.915, 0.268)], 0.0135, seg=7, mat="metal_brushed", caps=False)
            sad = [[(-0.068, 0.93, 0.375), (0.068, 0.93, 0.375)], [(-0.075, 0.955, 0.33), (0.075, 0.955, 0.33)], [(-0.045, 0.958, 0.24), (0.045, 0.958, 0.24)], [(-0.017, 0.945, 0.115), (0.017, 0.945, 0.115)]]
            v = [q for row in sad for q in row] + [(q[0] * 0.8, q[1] - 0.045, q[2]) for row in sad for q in row]
            f = [(0, 1, 3, 2), (2, 3, 5, 4), (4, 5, 7, 6), (8, 10, 11, 9), (10, 12, 13, 11), (12, 14, 15, 13), (0, 2, 10, 8), (2, 4, 12, 10), (4, 6, 14, 12),
                 (1, 9, 11, 3), (3, 11, 13, 5), (5, 13, 15, 7), (0, 8, 9, 1), (6, 7, 15, 14)]
            if p.lod < 2:
                p.add(v, f, smooth=60, closed=True)
            else:
                p.box((0, 0.94, 0.25), (0.10, 0.045, 0.25))
            stem = (0, 0.955, -0.365)
            with p.fine(2):
                p.tube([vec(head_t) + vec(0, 0.02, 0.006), vec(0, 0.955, -0.31), stem], 0.013, seg=6, mat="metal_brushed", caps=False)
            p.tube([(-0.30, 0.985, -0.29), (-0.12, 0.985, -0.345), (0, 0.955, -0.368), (0.12, 0.985, -0.345), (0.30, 0.985, -0.29)], 0.0115, seg=6, bend=0.05, n=2)
            with p.fine():
                for s in (-1, 1):
                    p.tube([(s * 0.20, 0.985, -0.32), (s * 0.315, 0.985, -0.285)], 0.0165, seg=7)
                    p.tube([(s * 0.185, 0.98, -0.345), (s * 0.25, 0.955, -0.375)], 0.005, seg=4)
                    p.box((s * 0.13, 0.29 - s * 0.155, 0.09 - s * 0.06), (0.085, 0.022, 0.075), b=0.004)
                    p.tube([(s * 0.05, 0.29, 0.09), (s * 0.072, 0.29 - s * 0.155, 0.09 - s * 0.06)], 0.009, seg=5, mat="metal_brushed")
                p.cyl((0.04, 0.29, 0.09), (0.046, 0.29, 0.09), 0.088, seg=16, mat="metal_brushed")
                p.cyl((-0.05, 0.29, 0.09), (0.05, 0.29, 0.09), 0.021, seg=8, mat="metal_brushed")
                p.cyl((0.036, r + 0.019, zr), (0.044, r + 0.019, zr), 0.045, seg=10, mat="metal_brushed")
                for s in (-1, 1):        # chain runs
                    p.tube([(0.041, 0.29 + s * 0.086, 0.09), (0.041, r + 0.019 + s * 0.043, zr)], 0.004, seg=3, caps=False)
                p.box((0, 0.862, 0.274), (0.05, 0.035, 0.02), b=0.004, mat="plastic_red")
                p.tube([(-0.03, 0.29, 0.14), (-0.10, 0.012, 0.22)], 0.008, seg=5, mat="metal_brushed")
    p.col((0, 0.45, 0), (0.10, 0.86, 1.50), "metal")


@prop("bike", lods=(10, 40, 110), ao=0.25, note="city bicycle, upright, front wheel at -Z; stand it beside a rack loop")
def bike(p):
    _bike(p, "prop_paint_blue")


for _n, _m in (("red", "metal_red"), ("green", "prop_paint_green"), ("silver", "metal_galvanized"), ("yellow", "prop_paint_yellow")):
    variant("bike_" + _n, "bike", {"prop_paint_blue": _m})


# ---------------------------------------------------------------- kerb side

@prop("bollard", lods=(12, 120), note="black steel bollard")
def bollard(p):
    p.lathe([(0.105, 0.0), (0.105, 0.05), (0.085, 0.07), (0.076, 0.09), (0.076, 0.78), (0.088, 0.80), (0.088, 0.83), (0.076, 0.85), (0.076, 0.92),
             (0.062, 0.97), (0.032, 0.995), (0, 1.0)], seg=16, rm=0.1, mat="metal_black", tol=0.007)
    k = 0.0775 if p.lod == 0 else 0.081
    p.lathe([(k, 0.70), (k, 0.76)], seg=16, rm=0.1, mat="prop_reflective")
    p.col((0, 0.49, 0), (0.15, 0.98, 0.15), "metal")


@prop("bollard_granite", lods=(12, 120), note="granite post")
def bollard_granite(p):
    p.box((0, 0.42, 0), (0.26, 0.84, 0.26), b=0.016, mat="granite_grey", skip="-y", top=(0.92, 0.92))
    p.col((0, 0.42, 0), (0.24, 0.84, 0.24), "concrete")


@prop("hydrant", lods=(12, 120), note="black barrel with a silver bonnet")
def hydrant(p):
    with p.use("metal_black"):
        p.lathe([(0.0, 0.0), (0.155, 0.0), (0.155, 0.035), (0.105, 0.045), (0.098, 0.09), (0.098, 0.50), (0.112, 0.52), (0.135, 0.525), (0.135, 0.56), (0, 0.56)], seg=14, rm=0.13, tol=0.02)
        bolts(p, 0.13, 8, 0.03, 0.010, "metal_black")
        for s in (-1, 1):
            p.cyl((s * 0.09, 0.41, 0), (s * 0.15, 0.41, 0), 0.046, seg=10)
    with p.use("metal_white"):
        p.lathe([(0.128, 0.562), (0.128, 0.585), (0.112, 0.60), (0.106, 0.655), (0.082, 0.705), (0.045, 0.735), (0.035, 0.74), (0.035, 0.755), (0.0, 0.755)], seg=14, rm=0.13, tol=0.02)
        for s in (-1, 1):
            p.cyl((s * 0.145, 0.41, 0), (s * 0.185, 0.41, 0), 0.056, seg=10, bevel=0.007)
            with p.fine():
                p.cyl((s * 0.185, 0.41, 0), (s * 0.21, 0.41, 0), 0.020, seg=5)
        p.cyl((0, 0.36, -0.12), (0, 0.36, -0.185), 0.082, seg=12, bevel=0.008)
        p.cyl((0, 0.755, 0), (0, 0.80, 0), 0.022, 0.018, seg=5)
        with p.fine():
            p.cyl((0, 0.36, -0.185), (0, 0.36, -0.212), 0.022, seg=5)
    p.cyl((0, 0.36, -0.08), (0, 0.36, -0.125), 0.070, seg=12, mat="metal_black", caps=(False, False))
    with p.fine():
        bolts(p, 0.122, 6, 0.555, 0.009, "metal_black")
        p.tube([(0.185, 0.36, -0.02), (0.205, 0.30, -0.06), (0.16, 0.25, -0.12), (0.06, 0.27, -0.17)], 0.005, seg=4, bend=0.03, mat="metal_galvanized", caps=False)
    p.col((0, 0.38, 0), (0.24, 0.76, 0.24), "metal")


@prop("manhole_cover", lods=(12, 70), ao=0.02, ao_min=0.9, ground=False, dirt=0.3, note="cast-iron cover in its frame, flush with the road, 0.8 m across")
def manhole_cover(p):
    with p.use("metal_panel_dark"):
        if p.lod:
            p.lathe([(0.40, 0.0), (0.396, 0.007), (0, 0.007)], seg=(24, 24))
            return
        p.lathe([(0.402, 0.0), (0.398, 0.008), (0.354, 0.008), (0.351, 0.002)], seg=(40, 24), smooth=20)
        p.lathe([(0.343, 0.002), (0.340, 0.006), (0, 0.006)], seg=(40, 24), smooth=20)
        # rings and ribs, so that tyres and shoes grip
        for r in (0.312, 0.232):
            p.lathe([(r + 0.012, 0.006), (r + 0.008, 0.0105), (r - 0.008, 0.0105), (r - 0.012, 0.006)], seg=(40, 24), smooth=20)
        for i in range(20):
            a = 2 * math.pi * (i + 0.5) / 20
            with p.at((0.272 * math.cos(a), 0.0078, -0.272 * math.sin(a)), ry=math.degrees(a)):
                p.box((0, 0, 0), (0.044, 0.005, 0.017), b=0, skip="-y")
        for s in (1, -1):
            for x in (-0.12, -0.06, 0, 0.06, 0.12):
                p.box((x, 0.0078, s * 0.125), (0.026, 0.005, 0.085 if abs(x) < 0.1 else 0.05), b=0, skip="-y")
        p.text("SEWER", 0.072, (0, 0.0104, 0), rx=-90, ry=0, res=1, depth=0.004, width=0.34)
    p.lathe([(0.351, 0.0022), (0.343, 0.0022)], seg=(40, 24), mat="rubber_black")
    for s in (1, -1):
        p.cyl((s * 0.196, 0.0058, 0), (s * 0.196, 0.0064, 0), 0.014, seg=10, mat="rubber_black", caps=(False, True))


@prop("gully_grate", lods=(12, 70), ao=0.02, ao_min=0.9, ground=False, dirt=0.35, note="iron grate over a gully at the kerb, 0.66 m along X, 0.46 m deep")
def gully_grate(p):
    if p.lod:
        # Single bars would flicker from here on: one dark plate in its frame looks the same.
        p.box((0, 0.003, 0), (0.66, 0.006, 0.46), b=0, mat="metal_panel_dark", skip="-y")
        p.box((0, 0.0065, 0), (0.56, 0.001, 0.36), b=0, mat="rubber_black", skip="-y")
        return
    p.box((0, 0.0012, 0), (0.60, 0.0012, 0.40), b=0, mat="rubber_black", skip="-y-x+x-z+z")
    with p.use("metal_panel_dark"):
        for s in (1, -1):
            p.box((0, 0.004, s * 0.206), (0.66, 0.008, 0.048), b=0.002, skip="-y")
            p.box((s * 0.306, 0.004, 0), (0.048, 0.008, 0.364), b=0.002, skip="-y")
        for i in range(12):
            p.box(((i - 5.5) * 0.0465, 0.0042, 0), (0.021, 0.0076, 0.364), b=0.002, skip="-y-z+z")
        p.box((0, 0.0036, 0), (0.564, 0.0072, 0.022), b=0, skip="-y-x+x")


@prop("mailbox", lods=(14, 150), note="blue collection box, slot at -Z")
def mailbox(p):
    side = [(-0.27, 0.16), (0.27, 0.16), (0.27, 0.93)] + arc(0.0, 0.93, 0.27, 0, 180, 10 if p.lod == 0 else 4)[1:]
    with p.use("prop_paint_blue"):
        p.extrude([(-z, y) for z, y in side], -0.265, 0.265, "x", bevel=0.010, smooth=40, tol=-1)
        with p.fine():
            for s in (-1, 1):      # raised rim on both flanks
                p.extrude([(-z * 0.93, 0.62 + (y - 0.62) * 0.94) for z, y in side], s * 0.265, s * 0.273, "x", bevel=0.003, smooth=40)
        for x in (-0.22, 0.22):
            for z in (-0.22, 0.22):
                p.box((x, 0.08, z), (0.07, 0.16, 0.07), b=0.005, skip="-y+y")
        with p.fine():
            for x in (-0.22, 0.22):
                for z in (-0.22, 0.22):
                    p.box((x, 0.006, z), (0.115, 0.012, 0.115), b=0.003, skip="-y")
        with p.at((0, 0.93, 0), rx=52):
            p.box((0, 0.0, -0.283), (0.42, 0.20, 0.03), b=0.008, skip="+z")
            with p.fine():
                p.tube([(-0.15, 0.055, -0.295), (-0.15, 0.055, -0.33), (0.15, 0.055, -0.33), (0.15, 0.055, -0.295)], 0.008, seg=6, bend=0.015)
    with p.fine(2):
        p.card((0, 0.74, -0.2735), 0.34, 0.12, mat="prop_sign_white")
    with p.fine():
        p.text("MAIL", 0.07, (0, 0.74, -0.2745), mat="prop_paint_blue")
        p.card((0, 0.52, -0.2735), 0.20, 0.14, mat="paper_white")
        for k in range(5):
            p.card((0, 0.565 - 0.022 * k, -0.2745), 0.15 - 0.02 * (k % 2), 0.006, mat="plastic_black")
        p.box((0, 0.33, -0.272), (0.36, 0.20, 0.008), b=0.003, mat="prop_paint_blue", skip="+z")
        p.cyl((0.13, 0.33, -0.275), (0.13, 0.33, -0.282), 0.012, seg=8, mat="chrome")
    p.col((0, 0.60, 0), (0.52, 1.18, 0.52), "metal")


# ---------------------------------------------------------------- traffic signals and signs

def signal_head(p, c, ry=0, lit="red", backplate=True):
    """Three-lens head facing -Z in its own frame, centred on c."""
    with p.at(c, ry=ry):
        p.box((0, 0, 0.0), (0.30, 0.98, 0.17), b=0.012, mat="metal_black")
        if backplate:
            p.box((0, 0, -0.045), (0.50, 1.20, 0.008), b=0, mat="metal_black", skip="" if p.lod == 0 else "-x+x-y+y")
        for i, name in enumerate(("red", "amber", "green")):
            y = 0.32 - 0.32 * i
            m = f"prop_lens_{name}" + "_on" * (name == lit)
            if p.lod >= 2 and name != lit:
                continue
            seg = 14 if p.lod == 0 else 6
            pts = [(0.113 * math.cos(2 * math.pi * k / seg), y + 0.113 * math.sin(2 * math.pi * k / seg), -0.0875) for k in range(seg)]
            p.add(pts, [tuple(range(seg))[::-1]], mat=m)
            # Tunnel visor, open below.
            n = 8
            if p.lod >= 1:
                continue
            a = [math.radians(-35 + 250 * k / n) for k in range(n + 1)]
            v = [(0.128 * math.cos(t), y + 0.128 * math.sin(t), z) for t in a for z in (-0.085, -0.085 - 0.10 - 0.09 * max(0, math.sin(t)))]
            f = [(2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2) for k in range(n)]
            p.add(v, f, mat="metal_black", smooth=60)
            p.add([(q[0] * 0.97, y + (q[1] - y) * 0.97, q[2]) for q in v], [q[::-1] for q in f], mat="metal_black", smooth=60)


def ped_head(p, c, ry=0, walk=False):
    with p.at(c, ry=ry):
        p.box((0, 0, 0), (0.42, 0.44, 0.17), b=0.010, mat="metal_black")
        p.card((0, 0, -0.0855), 0.35, 0.37, mat="plastic_black")
        # A raised hand from five bars, or a walking figure.
        if walk:
            with p.use("prop_sign_white"):
                p.add([(0.02 + 0.026 * math.cos(k * math.pi / 3), 0.125 + 0.026 * math.sin(k * math.pi / 3), -0.0865) for k in range(6)], [tuple(range(6))[::-1]])
                p.ribbon([(0.015, 0.09, -0.0865), (0.0, -0.02, -0.0865), (0.055, -0.13, -0.0865)], 0.035)
                p.ribbon([(0.0, -0.02, -0.0865), (-0.05, -0.13, -0.0865)], 0.03)
                p.ribbon([(0.07, 0.0, -0.0865), (0.015, 0.075, -0.0865), (-0.055, 0.02, -0.0865)], 0.022)
        else:
            with p.use("prop_led_amber"):
                p.card((0, -0.055, -0.0865), 0.13, 0.12)
                with p.fine(2):
                    for k in range(4):
                        p.card((0.049 - 0.033 * k, 0.055 + 0.012 * (k in (1, 2)), -0.0865), 0.024, 0.12)
                    p.ribbon([(-0.065, -0.06, -0.0865), (-0.105, 0.02, -0.0865)], 0.024)


def signal_pole(p, h, r=0.057):
    with p.use("metal_black"):
        p.lathe([(0.0, 0.0), (0.19, 0.0), (0.19, 0.03), (0.15, 0.06), (0.14, 0.20), (0.115, 0.38), (0.075, 0.44), (r, 0.46)], seg=14, rm=0.16, tol=0.02)
        p.cyl((0, 0.45, 0), (0, h, 0), r, seg=12, caps=(False, True))
        with p.fine():
            p.sphere((0, h + 0.02, 0), r * 1.25, seg=10, rings=6)
    with p.fine():
        p.box((0, 1.07, -0.085), (0.13, 0.20, 0.06), b=0.008, mat="prop_paint_yellow")
        p.cyl((0, 1.05, -0.115), (0, 1.05, -0.13), 0.028, seg=10, bevel=0.004, mat="metal_brushed")
        p.box((0, 1.30, -0.066), (0.20, 0.23, 0.006), b=0, mat="prop_sign_white", skip="+z")
        p.box((0, 1.355, -0.070), (0.15, 0.07, 0.002), b=0, mat="plastic_black", skip="+z")


@prop("traffic_light", lods=(20, 80, 330), dirt=0.25, note="post-mounted signal: red towards -Z, green towards +X, walk signal and button")
def traffic_light(p):
    signal_pole(p, 4.55)
    signal_head(p, (0, 3.92, -0.23), 0, "red")
    signal_head(p, (0.23, 3.92, 0), -90, "green")
    with p.fine(2):
        for y in (3.55, 4.29):
            p.box((0, y, -0.10), (0.05, 0.03, 0.16), mat="metal_black", b=0.003)
            p.box((0.10, y, 0), (0.16, 0.03, 0.05), mat="metal_black", b=0.003)
        ped_head(p, (0, 2.68, -0.17), 0)
        p.box((0, 2.68, -0.07), (0.06, 0.08, 0.06), mat="metal_black", b=0.004)
    p.col((0, 2.2, 0), (0.15, 4.4, 0.15), "metal")


@prop("traffic_light_arm", lods=(25, 90, 380), dirt=0.25, note="signal on a mast arm that reaches 5.4 m over the road towards +X, facing -Z")
def traffic_light_arm(p):
    signal_pole(p, 6.05, 0.095)
    with p.use("metal_black"):
        arm = bezier((0, 5.55, 0), (1.0, 5.95, 0), (3.0, 6.05, 0), (5.4, 6.05, 0), 6 if p.lod == 0 else 2)
        p.sweep(arm, circle(1.0, p.sides(0.06, 10)), scale=np.linspace(0.075, 0.042, len(arm)), smooth=60, up=(0, 0, 1))
        with p.fine(2):
            p.cyl((0, 5.40, 0), (0, 5.72, 0), 0.115, seg=12)
    signal_head(p, (2.9, 5.72, -0.13), 0, "red")
    signal_head(p, (5.05, 5.78, -0.13), 0, "red")
    signal_head(p, (0, 3.72, -0.27), 0, "red")
    with p.fine(2):
        p.box((0, 3.72, -0.14), (0.05, 0.60, 0.12), mat="metal_black", b=0.003)
        ped_head(p, (0.31, 2.60, 0), -90, True)
        p.box((0.13, 2.60, 0), (0.12, 0.08, 0.06), mat="metal_black", b=0.004)
    p.col((0, 3.0, 0), (0.20, 6.0, 0.20), "metal")


def post(p, h, sq=0.05, mat="metal_galvanized"):
    p.box((0, h / 2, 0), (sq, h, sq), b=0.004, mat=mat, skip="-y")
    with p.fine():
        for k in range(8):       # punched holes
            p.card((0, h - 0.10 - 0.075 * k, -sq / 2 - 0.0008), 0.012, 0.012, mat="plastic_black")
        p.box((0, 0.02, 0), (sq + 0.03, 0.04, sq + 0.03), b=0.004, mat=mat, skip="-y")


def blade(p, s, y, along, width=None):
    """Two-sided street name blade."""
    L = width or 0.13 + 0.074 * len(s)
    with p.at((0, y, 0), ry=0 if along == "x" else 90):
        p.box((0, 0, 0), (L, 0.20, 0.006), b=0, mat="prop_sign_green")
        for ry in (0, 180):
            with p.at((0, 0, 0), ry=ry):
                if p.lod < 2:
                    a, b = L / 2 - 0.010, 0.088
                    p.ribbon([(-a, -b, -0.0038), (a, -b, -0.0038), (a, b, -0.0038), (-a, b, -0.0038)], 0.007, mat="prop_sign_white", closed=True)
                if p.lod == 0:
                    p.text(s, 0.098, (0, 0, -0.0040), mat="prop_sign_white", res=1, width=L - 0.08)
                elif p.lod == 1:
                    n = max(2, len(s) // 3)
                    for k in range(n):
                        p.card(((k - (n - 1) / 2) * (L - 0.10) / n, 0, -0.0040), (L - 0.10) / n * 0.72, 0.075, mat="prop_sign_white")


def _street(a, b):
    def fn(p):
        post(p, 2.68)
        blade(p, a, 2.80, "x")
        blade(p, b, 3.04, "z")
        with p.fine():
            for y, h in ((2.685, 0.05), (2.92, 0.075)):
                p.box((0, y, 0), (0.058, h, 0.058), b=0.004, mat="metal_galvanized")
        p.col((0, 1.25, 0), (0.07, 2.5, 0.07), "metal")
    return fn


STREETS = (("sign_street", "HUNTINGTON AVE", "FORSYTH ST"), ("sign_street_opera", "HUNTINGTON AVE", "OPERA PL"), ("sign_street_ruggles", "HUNTINGTON AVE", "RUGGLES ST"),
           ("sign_street_columbus", "COLUMBUS AVE", "RUGGLES ST"), ("sign_street_camden", "COLUMBUS AVE", "CAMDEN ST"), ("sign_street_tremont", "TREMONT ST", "RUGGLES ST"),
           ("sign_street_leon", "LEON ST", "FORSYTH ST"), ("sign_street_greenleaf", "LEON ST", "GREENLEAF ST"), ("sign_street_gainsborough", "HUNTINGTON AVE", "GAINSBOROUGH ST"),
           ("sign_street_hemenway", "HEMENWAY ST", "FORSYTH ST"), ("sign_street_ststephen", "ST STEPHEN ST", "GAINSBOROUGH ST"), ("sign_street_parker", "HUNTINGTON AVE", "PARKER ST"))
for _n, _a, _b in STREETS:
    prop(_n, lods=(14, 60, 170), ao=0.15, dirt=0.2, note=f"{_a} along X, {_b} along Z")(_street(_a, _b))


@prop("sign_stop", lods=(16, 60, 200), ao=0.15, dirt=0.25, note="stop sign facing -Z")
def sign_stop(p):
    post(p, 2.90)
    r = 0.381 / math.cos(math.pi / 8)
    out = [(r * math.cos(math.pi / 8 + k * math.pi / 4), 2.50 + r * math.sin(math.pi / 8 + k * math.pi / 4)) for k in range(8)]
    p.extrude(out, -0.031, -0.028, "z", mat="metal_galvanized", tol=-1)
    p.add([(x, y, -0.0318) for x, y in out], [tuple(range(8))[::-1]], mat="prop_sign_white")
    k = 0.945
    p.add([(x * k, 2.5 + (y - 2.5) * k, -0.0326) for x, y in out], [tuple(range(8))[::-1]], mat="prop_sign_red")
    if p.lod == 0:
        p.text("STOP", 0.254, (0, 2.50, -0.0334), mat="prop_sign_white", res=2, width=0.60)
        for y in (2.30, 2.70):
            p.cyl((0, y, -0.033), (0, y, -0.038), 0.010, seg=6, mat="metal_galvanized")
    elif p.lod == 1:
        p.text("STOP", 0.254, (0, 2.50, -0.0334), mat="prop_sign_white", res=2, width=0.60)
    p.col((0, 1.45, 0), (0.07, 2.9, 0.07), "metal")


def clock_face(p, c, size, hour=10, minute=9):
    """Square clock with bars for the hours, facing -Z."""
    x, y, z = c
    p.card((x, y, z), size, size, mat="prop_sign_white")
    with p.fine(2):
        k = size / 2
        hand = lambda a, r, w: p.ribbon([(x, y, z - 0.004), (x - math.sin(a) * r, y + math.cos(a) * r, z - 0.004)], w, mat="plastic_black")  # noqa: E731
        hand(2 * math.pi * (hour + minute / 60) / 12, 0.50 * k, 0.09 * k)
        hand(2 * math.pi * minute / 60, 0.76 * k, 0.06 * k)
    with p.fine():
        for i in range(12):
            a = 2 * math.pi * i / 12
            r0, r1 = (0.72, 0.92) if i % 3 == 0 else (0.80, 0.90)
            p.ribbon([(x - math.sin(a) * r0 * k, y + math.cos(a) * r0 * k, z - 0.002), (x - math.sin(a) * r1 * k, y + math.cos(a) * r1 * k, z - 0.002)],
                     0.075 * k if i % 3 == 0 else 0.04 * k, mat="plastic_black")


def _map_data(cache={}):
    """Outlines of the real campus from props_map.json, which props_map_data.py makes."""
    if not cache:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "props_map.json")) as f:
            cache.update(json.load(f))
    return cache


def campus_map(p, c, w, h, here=None):
    """Printed campus plan of flat shapes, facing -Z, north up. here: campus position (x, z) of the reader."""
    x, y, z = c
    p.card((x, y, z), w, h, mat="prop_map_ground")
    p.card((x, y + h * 0.5 - 0.0387, z - 0.001), w, 0.0774, mat="prop_sign_red")
    d = _map_data()
    x0, z0, x1, z1 = d["rect"]
    k = min(w * 0.97 / (x1 - x0), (h - 0.0774) * 0.98 / (z1 - z0))
    top = y + h / 2 - 0.0774 - ((h - 0.0774) - k * (z1 - z0)) * (0.5 if h < 1.3 * w else 0.06)
    P = lambda q, dz=0.0: (x - (q[0] - (x0 + x1) / 2) * k, top - (q[1] - z0) * k, z - dz)  # noqa: E731

    def shapes(rings, dz, mat):
        v, faces = [], []
        for q in rings:
            t = [P(a, dz) for a in q]
            if poly_area([(a[0], a[1]) for a in t]) > 0:
                t = t[::-1]
            faces.append(tuple(range(len(v), len(v) + len(t))))
            v += t
        p.add(v, faces, mat=mat)
    if p.lod == 0:
        for t, q in d["streets"]:
            p.ribbon([P(a, 0.0012) for a in q], max(0.004, t * k * 1.15), mat="prop_map_street")
        shapes(d["lawns"], 0.0016, "prop_map_lawn")
        shapes(d["buildings"].values(), 0.0020, "prop_map_building")
        if here:
            a = P(here, 0.0028)
            for q, m in ((0.017, "prop_sign_white"), (0.0125, "prop_sign_red"), (0.0045, "prop_sign_white")):
                p.cyl((a[0], a[1], a[2] + 0.001), a, q, seg=12, mat=m, caps=(False, True))
                a = (a[0], a[1], a[2] - 0.0006)
            v = (x + w / 2 - 0.035, top - k * (z1 - z0) + 0.022, z - 0.0028)
            p.cyl((v[0], v[1], v[2] + 0.001), v, 0.010, seg=12, mat="prop_sign_red", caps=(False, True))
            p.text("You are here", 0.018, (v[0] - 0.022, v[1], v[2]), mat="plastic_black", res=1, align="LEFT")
        if h > 1.3 * w:      # a list of names below, too small to read
            y0 = top - k * (z1 - z0) - 0.06
            for i in range(3):
                for j in range(int((y0 - (y - h / 2) - 0.03) / 0.034)):
                    p.card((x + w * (0.32 - 0.32 * i), y0 - 0.034 * j, z - 0.0012), w * (0.27 - 0.05 * ((j * 3 + i) % 3)), 0.011, mat="metal_grey")
    elif p.lod == 1:
        shapes(d["blocks"], 0.0025, "prop_map_building")


def _sign_campus(p, lines, here=None):
    """Black pylon with a clock, two lines for the university, up to two for the place, and the map."""
    for ry in (0, 180):
        with p.at((0, 0, 0), ry=ry):
            clock_face(p, (0.50, 2.52, -0.292), 0.44)
            with p.fine():
                rows = [("Northeastern", 0.092, 2.66), ("University", 0.092, 2.54)] + [(s, 0.062, 2.40 - 0.08 * i) for i, s in enumerate(lines)]
                for s, h, y in rows:
                    p.text(s, h, (0.18, y - (0.03 if len(lines) < 2 and h < 0.09 else 0), -0.2925), mat="prop_sign_white", align="LEFT", res=3)
            with p.only(1):
                p.card((-0.20, 2.60, -0.2925), 0.70, 0.15, mat="metal_grey")
                p.card((-0.06, 2.36, -0.2925), 0.42, 0.09, mat="metal_grey")
            campus_map(p, (0, 1.32, -0.196), 0.80, 0.86, here)
            with p.fine():
                for col in range(3):
                    for k in range(7):
                        p.card((0.27 - 0.27 * col, 0.78 - 0.045 * k, -0.1945), 0.20 - 0.05 * ((k * 3 + col) % 3), 0.012, mat="prop_sign_white")
                p.text("CAMPUS MAP", 0.045, (0, 1.32 + 0.43 - 0.0387, -0.1985), mat="prop_sign_white", res=2)
    with p.use("metal_black"):
        p.box((0, 1.10, 0), (0.94, 2.06, 0.38), b=0.012, skip="-y+y")
        p.box((0, 0.05, 0), (0.74, 0.10, 0.30), b=0.006, skip="-y+y", mat="plastic_black")
        if p.lod == 0:
            p.extrude(rrect(1.62, 0.58, 0.10, 4), 2.12, 2.92, "y", bevel=0.012)
        else:
            p.extrude(rrect(1.62, 0.58, 0.10, 1), 2.12, 2.92, "y", tol=-1)
    p.box((0, 0.02, 0), (1.10, 0.05, 0.56), b=0.008, mat="granite_grey", skip="-y")
    p.col((0, 1.05, 0), (0.90, 2.1, 0.36), "metal")
    p.col((0, 2.52, 0), (1.56, 0.78, 0.54), "metal")


# name: (lines for the place, where it stands). The plain one says nothing about the place and can stand anywhere.
PYLONS = {"sign_campus": (("Boston Campus",), None), "sign_campus_centennial": (("Centennial", "Common"), (-112.5, 164.0)), "sign_campus_isec": (("ISEC", "Plaza"), (128.0, 183.0)),
          "sign_campus_west": (("West", "Village"), (-219.0, 95.0)), "sign_campus_krentzman": (("Krentzman", "Quadrangle"), (-38.0, 2.0))}
for _k, (_l, _h) in PYLONS.items():
    prop(_k, lods=(26, 80, 260), dirt=0.2, note="black pylon with a clock and a map of the campus, made for " + (" ".join(_l) + f" at x {_h[0]:.0f}, z {_h[1]:.0f}" if _h else "any place"))(
        lambda p, l=_l, h=_h: _sign_campus(p, l, h))


@prop("sign_campus_wall", lods=(28, 100, 420), ao=0.6, note="low brick wall with a granite cap and bronze letters, 7.2 m")
def sign_campus_wall(p):
    p.box((0, 0.62, 0), (7.0, 1.24, 0.55), b=0, mat="brick_red", skip="-y+y")
    p.box((0, 0.06, 0), (7.16, 0.12, 0.72), b=0.012, mat="granite_grey", skip="-y")
    for i in range(3 if p.lod == 0 else 1):
        n = 3 if p.lod == 0 else 1
        w = 7.24 / n
        p.box(((i - (n - 1) / 2) * w, 1.33, 0), (w - 0.008, 0.20, 0.74), b=0.014, mat="granite_grey", var=0.35 + 0.15 * i)
    if p.lod < 2:
        for s, x in (("NORTHEASTERN", 1.62), ("UNIVERSITY", -1.80)):
            p.text(s, 0.30, (x, 0.76, -0.279), mat="prop_bronze_dark", res=2, depth=0.022 if p.lod == 0 else 0, spacing=1.08)
    p.col((0, 0.70, 0), (7.10, 1.40, 0.62), "brick")


def _flag(p, w, h, z, mat, seed, x):
    """Banner cloth hung by its top and bottom edges, slightly bellied."""
    nu, nv = (6, 5) if p.lod == 0 else (3, 3)

    def f(u, v):
        belly = math.sin(math.pi * v) * (0.030 * math.sin(math.pi * u) + 0.010 * math.sin(6.3 * u + seed))
        return (x + w * (0.5 - u), h * (0.5 - v), z + belly)
    if p.lod >= 2:
        p.card((x, 0, z - 0.002), w, h, mat=mat)
        p.card((x, 0, z + 0.002), w, h, mat=mat, face="+z")
        return f
    p.shell(f, nu, nv, 0.0, mat=mat, flip=True)
    return f


def _banners(p, cy, h, w, left, right, gap=0.05):
    with p.at((0, cy, 0)):
        for s, m, t in ((1, "prop_banner_red", left), (-1, "prop_banner_red" if gap < 0.1 else "prop_banner_black", right)):
            x = s * (gap + w / 2)
            f = _flag(p, w, h, 0.0, m, 1.3 + s, x)
            for y in (-h / 2 - 0.012, h / 2 + 0.012):
                p.tube([(s * 0.03, y, 0), (s * (gap + w + 0.015), y, 0)], 0.012, seg=6, mat="metal_black", caps=False)
                with p.fine():
                    p.sphere((s * (gap + w + 0.02), y, 0), 0.018, seg=7, rings=4, mat="metal_black")
            if p.lod == 0:
                # Lettering reads upwards, laid on the cloth on both sides.
                for side in (-1, 1):
                    with p.at((x, 0, 0), ry=0 if side < 0 else 180):
                        v, fc = _word(t, 0.14 if len(t) < 10 else 0.098)
                        q = []
                        for a, b, _ in v:
                            a += 0.09
                            u, vv = 0.5 - b / w, 0.5 - a / h          # a quarter turn, so that it reads upwards
                            pt = f(u, vv) if side < 0 else f(1 - u, vv)
                            q.append((b, a, (pt[2] if side < 0 else -pt[2]) - 0.004))
                        p.add(q, fc, mat="prop_sign_white", smooth=60)
                        us = [i / 6 for i in range(7)]
                        q = [(w * (0.5 - u), h * (0.5 - vv), (f(u, vv)[2] if side < 0 else -f(1 - u, vv)[2]) - 0.003) for u in us for vv in (0.86, 0.90)]
                        p.add(q, [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(6)], mat="prop_sign_white", smooth=60)
            elif p.lod == 1:
                for side in (-1, 1):
                    p.card((x + 0.02, 0.04, side * 0.036), 0.085, h * 0.62, mat="prop_sign_white", face="-z" if side < 0 else "+z")


def _word(s, height):
    """Letter mesh whose reading direction is +a and whose up direction is +b, wound to face -Z after the turn."""
    from props_lib import _glyphs
    v, f = _glyphs(s, height, 0, "CENTER", 2, 1.05)
    return v, f


@prop("banner_pole", lods=(18, 80, 280), dirt=0.2, note="slim black pole with two red banners")
def banner_pole(p):
    with p.use("metal_black"):
        p.cyl((0, 0, 0), (0, 0.02, 0), 0.12, seg=14, bevel=0.004)
        bolts(p, 0.095, 4, 0.018, 0.009)
        p.cyl((0, 0.02, 0), (0, 4.62, 0), 0.040, 0.034, seg=10, caps=(False, True))
        p.sphere((0, 4.66, 0), 0.05, seg=12, rings=8)
    _banners(p, 3.85, 1.25, 0.62, "NORTHEASTERN", "HUSKIES")
    p.col((0, 2.2, 0), (0.10, 4.4, 0.10), "metal")


# ---------------------------------------------------------------- blue-light phone

def _beacon(p, y, z=0.0):
    """Caged blue light on a grey housing, standing on y."""
    p.rbox((0, y + 0.075, z), (0.21, 0.15, 0.16), 0.018, mat="metal_grey") if p.lod == 0 else p.box((0, y + 0.075, z), (0.21, 0.15, 0.16), mat="metal_grey")
    p.cyl((0, y + 0.15, z), (0, y + 0.185, z), 0.062, seg=12, mat="metal_galvanized", bevel=0.004)
    p.lathe([(0.052, y + 0.185), (0.055, y + 0.30), (0.045, y + 0.35), (0.022, y + 0.375), (0, y + 0.38)], seg=12, rm=0.1, mat="led_blue", c=(0, 0, z), tol=0.02)
    with p.fine():
        with p.use("metal_galvanized"):
            for i in range(2):
                a = math.radians(45 + 90 * i)
                c, s = math.cos(a) * 0.072, math.sin(a) * 0.072
                p.tube([(c, y + 0.18, z + s), (c, y + 0.36, z + s), (c * 0.4, y + 0.405, z + s * 0.4), (-c * 0.4, y + 0.405, z - s * 0.4), (-c, y + 0.36, z - s), (-c, y + 0.18, z - s)], 0.0042, seg=4, bend=0.03, n=2, caps=False)
            ring = [(0.072 * math.cos(2 * math.pi * k / 12), y + 0.27, z + 0.072 * math.sin(2 * math.pi * k / 12)) for k in range(12)]
            p.tube(ring, 0.0038, seg=4, closed=True)


def _phonebox(p, y, z):
    """Red assistance phone, centred at height y, back at z."""
    with p.use("prop_sign_red"):
        if p.lod == 0:
            p.rbox((0, y, z - 0.065), (0.27, 0.42, 0.13), 0.022, mat="prop_sign_red")
        else:
            p.box((0, y, z - 0.065), (0.27, 0.42, 0.13))
    f = z - 0.1312
    with p.fine():
        p.box((0, y + 0.135, f), (0.225, 0.075, 0.003), b=0, mat="plastic_black", skip="+z")
        p.text("ASSISTANCE", 0.034, (0, y + 0.135, f - 0.0022), mat="prop_sign_white", res=1, width=0.205)
        p.text("CAMPUS", 0.018, (-0.035, y + 0.040, f), mat="prop_sign_white", res=1)
        p.text("PHONE", 0.018, (-0.035, y + 0.012, f), mat="prop_sign_white", res=1)
        p.box((0.075, y - 0.005, f - 0.004), (0.026, 0.12, 0.012), b=0.004, mat="chrome")
        for k in range(3):
            p.card((-0.035, y - 0.045 - 0.022 * k, f - 0.0005), 0.10 - 0.02 * (k % 2), 0.006, mat="prop_sign_white")
        p.cyl((0, y - 0.15, f), (0, y - 0.15, f - 0.008), 0.024, seg=10, bevel=0.003, mat="metal_brushed")
    with p.only(1):
        p.card((0, y + 0.135, f), 0.225, 0.075, mat="plastic_black")


@prop("phone_blue_light", lods=(16, 70, 300), dirt=0.2, note="emergency phone on a post with a blue beacon at 2.8 m")
def phone_blue_light(p):
    with p.use("metal_black"):
        p.box((0, 0.015, 0), (0.34, 0.03, 0.34), b=0.005, skip="-y")
        p.box((0, 1.27, 0.02), (0.15, 2.48, 0.15), b=0.010, skip="-y+y")
        p.box((0, 2.53, 0.02), (0.20, 0.03, 0.20), b=0.006)
        for x in ((-0.055, 0.055) if p.lod == 0 else ()):
            p.box((x, 1.90, -0.06), (0.012, 0.50, 0.012), b=0.002)
    bolts(p, 0.19, 4, 0.028, 0.010)
    _phonebox(p, 1.32, -0.055)
    with p.fine(2):
        # Vertical wording above the box.
        p.box((0, 1.95, -0.058), (0.13, 0.62, 0.008), b=0, mat="prop_paint_blue", skip="+z")
    with p.fine():
        p.text("EMERGENCY", 0.062, (0, 1.95, -0.0635), rz=90, mat="prop_sign_white", res=1, width=0.55)
    _beacon(p, 2.545, 0.02)
    p.socket("light", (0, 2.82, 0.02))
    p.col((0, 1.27, -0.02), (0.22, 2.5, 0.22), "metal")


@prop("phone_blue_light_wall", lods=(16, 70, 300), dirt=0.2, ground=False, wall=0.001, note="the same phone on a wall, back at z = 0, beacon at 2.5 m")
def phone_blue_light_wall(p):
    _phonebox(p, 1.32, 0.0)
    _beacon(p, 2.20, -0.085)
    p.box((0, 1.87, -0.012), (0.025, 0.68, 0.022), b=0.003, mat="metal_grey", skip="+z")
    p.socket("light", (0, 2.48, -0.09))


# ---------------------------------------------------------------- planters, bins, works

@prop("planter", lods=(14, 60, 160), ao=0.5, note="concrete planter dressed for winter with evergreen boughs and red twigs")
def planter(p):
    if p.lod == 0:
        rings = [(0.0, 0.94), (0.05, 0.94), (0.06, 0.98), (0.60, 1.14), (0.62, 1.20), (0.70, 1.20)]
        p.loft([[(x, y, -z) for x, z in rrect(w, w, 0.05, 2)] for y, w in rings], mat="concrete_smooth", caps=(False, False), smooth=30)
        a, b = rrect(1.20, 1.20, 0.05, 2), rrect(1.06, 1.06, 0.04, 2)
        p.loft([[(x, 0.70, -z) for x, z in a], [(x, 0.70, -z) for x, z in b], [(x, 0.62, -z) for x, z in b]], mat="concrete_smooth", caps=(False, False), smooth=20)
    else:
        p.box((0, 0.35, 0), (0.95, 0.70, 0.95), mat="concrete_smooth", top=(1.26, 1.26), skip="-y")
    p.quad((-0.53, 0.64 if p.lod == 0 else 0.703, -0.53), (-0.53, 0.64 if p.lod == 0 else 0.703, 0.53), (0.53, 0.64 if p.lod == 0 else 0.703, 0.53), (0.53, 0.64 if p.lod == 0 else 0.703, -0.53), uv=(0, 0, 1.06, 1.06), mat="prop_soil")
    r = p.rng
    n = (26, 11, 6)[p.lod]
    for i in range(n):
        a = 2.399963 * i
        d = 0.44 * math.sqrt((i + 0.5) / n)
        out = d / 0.44
        L = 0.42 + 0.10 * r.random()
        _bough(p, (d * math.cos(a), 0.62, d * math.sin(a)), a, 22 + 60 * (1 - out), L * (1.0, 1.15, 1.25)[p.lod], (0.30, 0.50, 0.75)[p.lod])
    with p.fine(2):
        for i in range(16 if p.lod == 0 else 5):
            a, d = 2.399963 * i, 0.03 + 0.018 * (i % 8)
            t = 0.12 + 0.02 * (i % 8)
            q = (d * math.cos(a), 0.62, d * math.sin(a))
            h = 0.62 + 0.30 * r.random()
            p.tube([q, (q[0] + t * 0.45 * math.cos(a), 0.62 + h * 0.55, q[2] + t * 0.45 * math.sin(a)), (q[0] + t * math.cos(a + 0.3), 0.62 + h, q[2] + t * math.sin(a + 0.3))],
                   0.006 if p.lod == 0 else 0.010, seg=4, mat="prop_twig_red", caps=False)
    p.col((0, 0.345, 0), (1.10, 0.69, 1.10), "concrete")


def _bough(p, base, heading, pitch, length, width):
    """Evergreen branch: two crossed cards of needles. The texture's stem runs up the image from the bottom centre."""
    c, s = math.cos(heading), math.sin(heading)
    e = math.radians(pitch)
    d = vec(c * math.cos(e), math.sin(e), s * math.cos(e))
    side = unit(np.cross(d, (0, 1, 0)))
    up = np.cross(side, d)
    b = vec(base)
    var = p.rng.random()
    for k, w in ((side, width), (up, width * 0.8)):
        if p.lod and k is up:
            continue
        v = [b + k * w / 2, b - k * w / 2, b + d * length - k * w / 2, b + d * length + k * w / 2]
        n = unit(up + vec(0, 0.7, 0) + d * 0.3)
        # The front of a card is the side that its bent normal looks out of.
        g = unit(np.cross(v[1] - v[0], v[3] - v[0]))
        g = g if float(g @ n) > -1e-6 else -g
        f = (0, 1, 2, 3) if float(np.cross(v[1] - v[0], v[3] - v[0]) @ g) > 0 else (3, 2, 1, 0)
        n = unit(n + g * 0.35)
        uv = [(0, 1), (1, 1), (1, 0), (0, 0)]
        p.add(v, [f], uv=[uv[i] for i in f], mat="needles_pine", normals=[n] * 4, var=var, wind=[0.05, 0.05, 0.3, 0.3])


@prop("dumpster", lods=(14, 60, 180), dirt=0.8, note="two-yard steel bin with plastic lids, front at -Z")
def dumpster(p):
    W = 1.83
    side = [(-0.55, 0.14), (0.52, 0.14), (0.52, 1.32), (-0.40, 1.10), (-0.55, 1.02)]
    with p.use("prop_paint_green"):
        p.extrude(side, -W / 2, W / 2, "x", bevel=0.010, tol=-1)
        with p.fine(2):
            for s in (-1, 1):          # sleeves for the forks
                p.box((s * (W / 2 + 0.045), 0.62, 0.02), (0.09, 0.15, 0.84), b=0.006, skip="-z+z")
            p.box((0, 0.985, -0.565), (W + 0.02, 0.05, 0.04), b=0.006)
        with p.fine():
            for x in (-0.6, 0.0, 0.6):
                p.box((x, 0.56, -0.565), (0.07, 0.78, 0.035), b=0.006, skip="+z")
            for s in (-1, 1):
                for z in (-0.25, 0.25):
                    p.box((s * (W / 2 + 0.012), 0.36, z), (0.03, 0.38, 0.06), b=0.005)
            for s in (-1, 1):
                p.box((s * (W / 2 + 0.045), 0.62, 0.02), (0.075, 0.135, 0.85), b=0, mat="plastic_black", skip="")
    with p.use("plastic_black"):
        for s in (-1, 1):
            c = (s * W * 0.25, 1.232, 0.06)
            p.box(c, (W / 2 - 0.02, 0.028, 0.98), b=0.006, rx=-13.4)
            with p.fine():
                for k in (-0.28, 0, 0.28):
                    p.box((c[0] + k, c[1] + 0.018, c[2]), (0.09, 0.02, 0.90), b=0.005, rx=-13.4)
        with p.fine():
            p.tube([(-W / 2, 1.345, 0.535), (W / 2, 1.345, 0.535)], 0.014, seg=6, mat="metal_galvanized")
    for x in (-0.75, 0.75):
        for z in (-0.42, 0.40):
            with p.fine(2):
                p.cyl((x - 0.025, 0.065, z), (x + 0.025, 0.065, z), 0.065, seg=10, mat="rubber_black")
            with p.fine():
                p.box((x, 0.115, z), (0.075, 0.05, 0.09), b=0.004, mat="metal_galvanized")
    with p.fine():
        p.card((0.62, 0.80, -0.5835), 0.26, 0.16, mat="prop_sign_white")
        p.text("NO PARKING", 0.026, (0.62, 0.83, -0.5845), mat="prop_sign_red", res=1)
        p.text("TRASH ONLY", 0.026, (0.62, 0.77, -0.5845), mat="plastic_black", res=1)
    p.col((0, 0.58, 0), (W, 1.10, 1.02), "metal")
    p.col((0, 1.18, 0.20), (W, 0.16, 0.60), "plastic")


@prop("cone", lods=(10, 90), dirt=0.6, note="0.71 m traffic cone")
def cone(p):
    p.box((0, 0.016, 0), (0.36, 0.032, 0.36), b=0.006, mat="rubber_black", skip="-y")
    r = lambda y: 0.140 - (y - 0.03) * 0.168  # noqa: E731
    cuts = (0.032, 0.34, 0.44, 0.50, 0.60, 0.71)
    for i in range(5):
        p.lathe([(r(cuts[i]), cuts[i]), (r(cuts[i + 1]), cuts[i + 1])], seg=16, rm=0.13, mat="prop_reflective" if i in (1, 3) else "prop_orange_plastic", smooth=60)
    p.lathe([(r(0.71), 0.71), (0.018, 0.712), (0.016, 0.66)], seg=10, rm=0.06, mat="prop_orange_plastic")
    p.col((0, 0.30, 0), (0.18, 0.60, 0.18), "plastic")


@prop("barrier", lods=(12, 200), dirt=0.8, note="concrete traffic barrier, 2.4 m along X")
def barrier(p):
    half = [(0.30, 0.0), (0.30, 0.075), (0.175, 0.33), (0.085, 0.81)]
    pts = half + [(-z, y) for z, y in half[::-1]]
    p.extrude(pts, -1.2, 1.2, "x", bevel=0.014, mat="concrete_smooth", tol=-1)
    with p.fine():
        for x in (-0.65, 0.65):      # drainage slots
            for s in (-1, 1):
                p.box((x, 0.04, s * 0.297), (0.36, 0.075, 0.012), b=0, mat="plastic_black", skip="-y")
        for s in (-1, 1):
            for x in (-0.9, 0.0, 0.9):
                p.card((x, 0.70, s * 0.105), 0.09, 0.05, mat="prop_reflective", face="-z" if s < 0 else "+z")
        for y in (0.25, 0.55):
            p.tube([(1.19, y, -0.03), (1.235, y, 0.0), (1.19, y, 0.03)], 0.009, seg=5, mat="prop_steel_rust")
    p.col((0, 0.16, 0), (2.38, 0.32, 0.46), "concrete")
    p.col((0, 0.56, 0), (2.38, 0.50, 0.22), "concrete")


@prop("barrier_steel", lods=(12, 50, 140), dirt=0.4, note="interlocking crowd barrier, 2.2 m along X")
def barrier_steel(p):
    with p.use("metal_galvanized"):
        p.tube([(-1.08, 0.12, 0), (-1.08, 1.08, 0), (1.08, 1.08, 0), (1.08, 0.12, 0)], 0.019, seg=8, bend=0.10, n=3, closed=True)
        n = 17 if p.lod == 0 else 9 if p.lod == 1 else 5
        for i in range(n):
            x = -1.08 + 2.16 * (i + 1) / (n + 1)
            p.tube([(x, 0.13, 0), (x, 1.07, 0)], 0.0065 * (1 if p.lod == 0 else 1.5), seg=5 if p.lod == 0 else 3, caps=False)
        for x in (-0.82, 0.82):
            p.tube([(x, 0.02, -0.27), (x, 0.13, 0), (x, 0.02, 0.27)], 0.014, seg=6, bend=0.05)
    p.col((0, 0.56, 0), (2.16, 1.06, 0.06), "metal")


# ---------------------------------------------------------------- fences

@prop("fence_iron", lods=(12, 45, 240), ao=0.2, dirt=0.3, note="black picket fence, 2.4 m along X; the post is at the -X end, so finish a run with fence_iron_post")
def fence_iron(p):
    with p.use("metal_black"):
        n = {0: 20, 1: 20, 2: 10}[p.lod]
        for y in (0.16, 1.00):
            p.box((0, y, 0), (2.40, 0.034, 0.030), b=0.003, skip="-x+x")
        step = 2.4 / n
        for i in range(n):
            x = -1.2 + step * (i + (1 if n == 20 else 0.75))
            if i == n - 1 and n == 20:
                continue
            w = 0.017 if p.lod == 0 else 0.019 if p.lod == 1 else 0.034
            if p.lod == 0:
                p.box((x, 0.59, 0), (w, 1.10, w), b=0, skip="-y+y")
                c = w / 2
                p.add([(x - c, 1.14, -c), (x + c, 1.14, -c), (x + c, 1.14, c), (x - c, 1.14, c), (x, 1.185, 0)], [(0, 4, 1), (1, 4, 2), (2, 4, 3), (3, 4, 0)], smooth=10)
            else:
                p.box((x, 0.61, 0), (w, 1.14, w * 0.6), b=0, skip="-y+y-x+x")
    _fence_post(p, -1.2)
    p.col((0, 0.58, 0), (2.40, 1.16, 0.06), "metal")


def _fence_post(p, x):
    with p.use("metal_black"):
        p.box((x, 0.61, 0), (0.055, 1.22, 0.055), b=0.004, skip="-y")
        with p.fine(2):
            p.box((x, 1.235, 0), (0.075, 0.03, 0.075), b=0.004)
        with p.fine():
            p.sphere((x, 1.283, 0), 0.036, seg=9, rings=6)
            p.box((x, 0.01, 0), (0.12, 0.02, 0.12), b=0.003, skip="-y")


@prop("fence_iron_post", lods=(12, 45, 240), ao=0.2, dirt=0.3, note="closing post for a run of fence_iron")
def fence_iron_post(p):
    _fence_post(p, 0.0)
    p.col((0, 0.60, 0), (0.06, 1.20, 0.06), "metal")


@prop("fence_chain", lods=(10, 35, 240), ao=0.15, dirt=0.5, note="chain-link fence, 3.0 m along X, 2.4 m high; post at the -X end, finish with fence_chain_post")
def fence_chain(p):
    W, y0, y1 = 3.0, 0.05, 2.36
    pitch, w = {0: (0.075, 0.0042), 1: (0.15, 0.0080), 2: (0.40, 0.020)}[p.lod]
    v, f = [], []
    H = y1 - y0
    step = pitch * math.sqrt(2)
    h = w * math.sqrt(2) / 2
    for sgn in (1, -1):
        k = int(math.ceil((W + H) / step))
        for i in range(k + 1):
            c = -H + step * (i + 0.5)
            # The strip x - y = c, cut to the panel.
            a, b = max(0.0, c), min(W, c + H)
            if b - a < 0.03:
                continue
            pts = []
            for x, d in ((a, h), (a, -h), (b, -h), (b, h)):
                pts.append((min(max(x + (d if x in (a, b) else 0), 0), W), min(max(x - c, 0), H)))
            z = 0.002 * sgn
            s = len(v)
            for x, y in pts:
                v.append(((x - W / 2) * sgn, y0 + y, z))
            f.append((s, s + 1, s + 2, s + 3))
    p.add(v, f, uv=[(q[0], q[1]) for q in v], mat="prop_wire", smooth=5)
    with p.use("metal_galvanized"):
        p.tube([(-W / 2, 2.38, 0), (W / 2, 2.38, 0)], 0.021, seg=8, caps=False)
        with p.fine(2):
            p.tube([(-W / 2, 0.06, 0), (W / 2, 0.06, 0)], 0.004, seg=4, caps=False)
    _chain_post(p, -W / 2)
    p.col((0, 1.20, 0), (W, 2.38, 0.06), "metal")


def _chain_post(p, x):
    with p.use("metal_galvanized"):
        p.cyl((x, 0, 0), (x, 2.42, 0), 0.030, seg=10)
        with p.fine():
            p.sphere((x, 2.42, 0), 0.034, seg=8, rings=5)
            for y in (0.45, 1.2, 1.95):
                p.cyl((x, y, 0), (x, y + 0.022, 0), 0.033, seg=10)


@prop("fence_chain_post", lods=(10, 35, 240), ao=0.15, dirt=0.5, note="closing post for a run of fence_chain")
def fence_chain_post(p):
    _chain_post(p, 0.0)
    p.col((0, 1.20, 0), (0.06, 2.40, 0.06), "metal")


# ---------------------------------------------------------------- bus shelter

@prop("bus_shelter", lods=(18, 70, 300), ao=0.7, dirt=0.35, note="glass shelter, open towards the road at -Z, bench and map inside, light under the roof")
def bus_shelter(p):
    W, D = 3.7, 1.45
    with p.use("metal_black"):
        for x in (-W / 2 + 0.05, 0.0, W / 2 - 0.05):
            p.box((x, 1.20, D / 2 - 0.10), (0.075, 2.40, 0.075), b=0.006, skip="-y+y")
        for x in (-W / 2 + 0.05, W / 2 - 0.05):
            p.box((x, 1.20, -D / 2 + 0.24), (0.075, 2.40, 0.075), b=0.006, skip="-y+y")
        # Roof with a shallow curve towards the road.
        out = [(0.80, 2.42), (0.80, 2.50), (0.30, 2.575), (-0.30, 2.60), (-0.88, 2.565), (-0.88, 2.50), (-0.30, 2.46), (0.30, 2.42)]
        p.extrude(out, -W / 2 - 0.08, W / 2 + 0.08, "x", bevel=0.008, tol=-1)
        with p.fine(2):
            for y in (0.30, 2.30):
                p.box((0, y, D / 2 - 0.10), (W - 0.1, 0.05, 0.045), b=0.004, skip="-x+x")
                p.box((-W / 2 + 0.05, y, 0.07), (0.045, 0.05, D - 0.34), b=0.004, skip="-z+z")
        with p.fine():
            for x in (-W / 2 + 0.05, 0.0, W / 2 - 0.05):
                p.box((x, 0.012, D / 2 - 0.10), (0.15, 0.024, 0.15), b=0.004, skip="-y")
    # Glass, both faces.
    for x in (-W / 4, W / 4):
        p.box((x, 1.30, D / 2 - 0.10), (W / 2 - 0.12, 1.94, 0.012), b=0, mat="glass_clear", skip="-x+x-y+y")
    p.box((-W / 2 + 0.05, 1.30, 0.07), (0.012, 1.94, D - 0.42), b=0, mat="glass_clear", skip="-y+y-z+z")
    # Map case at the +X end.
    with p.at((W / 2 - 0.05, 0, 0.07)):
        p.box((0, 1.24, 0), (0.13, 1.92, D - 0.36), b=0.010, mat="metal_black")
        for ry in (-90, 90):
            with p.at((0, 0, 0), ry=ry):
                if ry == 90:
                    campus_map(p, (0, 1.26, -0.0665), 0.94, 1.62)
                else:
                    p.card((0, 1.365, -0.0665), 0.94, 1.41, uv=(0.5, 0.25, 0.75, 0.5), mat="prop_posters")
                    p.card((0, 0.555, -0.0665), 0.94, 0.21, mat="prop_sign_red")
                    with p.fine():
                        p.text("MATTHEWS ARENA", 0.062, (0, 0.555, -0.0675), mat="prop_sign_white", res=2)
    # Bench of slats.
    with p.use("metal_brushed"):
        for k in range(4 if p.lod == 0 else 1):
            if p.lod == 0:
                p.box((-0.35, 0.445, 0.235 + 0.095 * k), (2.3, 0.022, 0.082), b=0.004)
            else:
                p.box((-0.35, 0.445, 0.377), (2.3, 0.022, 0.37))
        with p.fine(2):
            for x in (-1.35, -0.35, 0.65):
                with p.fine():
                    p.box((x, 0.415, 0.38), (0.045, 0.036, 0.40), b=0.003, mat="metal_black")
                p.box((x, 0.20, 0.40), (0.045, 0.40, 0.06), b=0.003, mat="metal_black", skip="-y")
    p.box((0, 2.425, 0.02), (W - 0.7, 0.05, 0.14), b=0.004, mat="metal_white")
    p.quad((-W / 2 + 0.37, 2.399, 0.075), (-W / 2 + 0.37, 2.399, -0.035), (W / 2 - 0.37, 2.399, -0.035), (W / 2 - 0.37, 2.399, 0.075), mat="light_panel")
    with p.fine():
        p.box((-W / 2 + 0.05, 2.02, -D / 2 + 0.02), (0.03, 0.46, 0.34), b=0.004, mat="prop_sign_white")
        for ry, dx in ((90, 0.0162), (-90, -0.0162)):
            p.text("BUS", 0.12, (-W / 2 + 0.05 + dx, 2.09, -D / 2 + 0.02), ry=ry, mat="prop_paint_blue", res=1)
            p.text("39", 0.10, (-W / 2 + 0.05 + dx, 1.92, -D / 2 + 0.02), ry=ry, mat="plastic_black", res=1)
    p.socket("light", (0, 2.38, 0.02), down=True)
    p.col((0, 1.20, D / 2 - 0.10), (W - 0.1, 2.4, 0.07), "glass")
    p.col((-W / 2 + 0.05, 1.20, 0.07), (0.07, 2.4, D - 0.36), "glass")
    p.col((W / 2 - 0.05, 1.20, 0.07), (0.13, 2.4, D - 0.36), "metal")
    p.col((-0.35, 0.21, 0.38), (2.3, 0.42, 0.36), "metal")
    p.col((0, 2.51, -0.03), (W + 0.12, 0.16, 1.62), "metal")
