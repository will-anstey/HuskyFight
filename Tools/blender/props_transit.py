"""City bus, food truck, light rail car and commuter coach. Generic designs: proportions and colours only, no operator marks.

Each body is a half cross-section swept along Z (see props_vehicles.section), closed at both ends by end_cap.
+X is the kerb side. Rail cars stand with the rail heads at y = 0.
"""
import math

import numpy as np

from props_lib import prop, unit, vec
from props_vehicles import (Skin, bogie, ceiling, coupler, curve, frame, glazing, lamps, led_text, plate, reveal, roof, section, sheet, sides, wall, wheel)


def end_cap(p, sec, z, zf, corner, paint, sgn=-1, nx=4, k=3, bulge=0.0, angle=34):
    """End of a body. zf(y) is how far the face lies beyond z, corner = (width, depth) of its rounded edge.

    paint(y, u) names the material; u is 0 on the centre line and 1 at the start of the rounded edge.
    """
    half = sec["side"] + sec["roof"][1:]
    s = Skin(angle)
    across = [("c", i / k) for i in range(k + 1)] + [("f", 1 - i / nx) for i in range(1, nx)]
    G, U = [], []
    for kind, t in [("s", 0)] + across + [("f", 0.0)]:
        row = []
        for x, y in half:
            cx, d = min(corner[0], x * 0.45), zf(y)
            cz = min(corner[1], max(0.0, d))
            if kind == "s":
                q = (x, z)
            elif kind == "c":
                a = t * math.pi / 2
                q = (x - cx * (1 - math.cos(a)), z + sgn * (d - cz * (1 - math.sin(a))))
            else:
                q = ((x - cx) * t, z + sgn * (d + bulge * (1 - t * t) * min(1, x / half[0][0])))
            row.append((q[0], y, q[1]))
        G.append(row)
        U.append(1.0 if kind != "f" else t)
    s.grid(G, lambda i, j: paint((half[j][1] + half[j + 1][1]) / 2, (U[i] + U[i + 1]) / 2), flip=sgn > 0)
    s.emit(p)


def skirt(p, sec, z0, z1, ys, mats, arches, seg=9, zs=()):
    """Lower side wall with round wheel openings (z, y, r). ys are row heights, mats one material per row."""
    X, cols = sec["X"], {z0, z1, *zs}
    for zc, yc, r in arches:
        if z0 < zc < z1:
            cols |= {zc - r * math.cos(math.pi * i / seg) for i in range(seg + 1)} | {zc - r - 0.001, zc + r + 0.001}
    cols = sorted(cols)

    def low(z):
        return max([ys[0]] + [yc + math.sqrt(max(0, r * r - (z - zc) ** 2)) for zc, yc, r in arches if abs(z - zc) <= r + 1e-6])
    s = Skin(35)
    G = [[(X(max(y, low(z))), max(y, low(z)), z) for y in ys] for z in cols]
    s.grid(G, lambda i, j: mats[j], flip=True, both=False)
    s.emit(p)


def arch_lining(p, sec, zc, yc, r, inner, seg=8, lo=0.3):
    X = sec["X"]
    a = [(zc - r * math.cos(math.pi * i / seg), yc + r * math.sin(math.pi * i / seg)) for i in range(seg + 1)]
    a = [(a[0][0], lo)] + a + [(a[-1][0], lo)]
    s = Skin(60)
    s.grid([[(X(y) - 0.003, y, z), (inner, y, z)] for z, y in a], "plastic_black", both=False)
    s.face([(inner, y, z) for z, y in a], "plastic_black", both=False)
    s.emit(p)


# ---------------------------------------------------------------- bus

BUS = section([(1.262, 0.32), (1.288, 0.62), (1.295, 1.04), (1.295, 1.17), (1.290, 2.44), (1.272, 2.70)],
              [(1.272, 2.70), (1.225, 2.87), (1.09, 2.99), (0.72, 3.055), (0, 3.07)])


@prop("bus", lods=(28, 110, 600), ao=0.5, rays=32, dirt=0.5, note="12 m low-floor city bus, doors on +X, opaque glass")
def bus(p):
    n, S, X = p.lod, BUS, BUS["X"]
    Z0, Z1, R, AR = -5.84, 5.98, 0.485, 0.60
    axles = (-3.42, 3.70)
    arches = [(z, R, AR) for z in axles]
    front_door, mid_door = (-5.52, -4.36), (0.42, 1.72)
    seg = (10, 5, 3)[n]
    for side in sides(p):
        doors = [front_door, mid_door] if side > 0 else []
        cuts = [Z0] + [z for d in doors for z in d] + [Z1]
        for a, b in zip(cuts[::2], cuts[1::2]):
            skirt(p, S, a, b, (0.32, 0.62, 0.88, 1.17), ("car_white", "car_white", "prop_paint_yellow"), arches if n < 2 else (), seg)
        wall(p, S, Z0, Z1, [(a, b, 0.36, 2.50) for a, b in doors] if n < 2 else [], lambda z, y: "plastic_black" if y < 2.44 else "car_white", lo=1.17)
        for zc in axles:
            if n < 2:
                arch_lining(p, S, zc, R, AR, 0.72, (8, 4)[n])
            wheel(p, (1.262 - (0.15 if n < 2 else 0.11), R, zc), R, 0.29, 1, "metal_white" if n == 0 else "metal_galvanized", 10, 0.60)
        # Windows: panes between slim posts in the black band.
        if side > 0:
            panes = [(-4.24, -2.86), (-2.80, -1.42), (-1.36, 0.30), (1.86, 3.24), (3.30, 4.68), (4.74, 5.70)]
        else:
            panes = [(-5.56, -4.36), (-4.24, -2.86), (-2.80, -1.42), (-1.36, 0.02), (0.08, 1.46), (1.52, 2.90), (2.96, 4.34), (4.40, 5.70)]
        for a, b in panes if n < 2 else [(panes[0][0], panes[-1][1])]:
            glazing(p, S, (a, b, 1.25, 2.38), -0.006, "prop_glass_dark")
            with p.fine():
                glazing(p, S, (a + 0.05, b - 0.05, 1.98, 1.995), -0.009, "plastic_black")
        for a, b in doors:
            h = (a, b, 0.36, 2.50)
            with p.fine():
                reveal(p, S, h, 0.06, "plastic_black")
            in_ = 0.055 if n == 0 else -0.010
            glazing(p, S, h, in_, "plastic_black")
            m = (a + b) / 2
            for u, v in ((a + 0.05, m - 0.03), (m + 0.03, b - 0.05)):
                glazing(p, S, (u, v, 0.52, 2.36), in_ - 0.005, "prop_glass_dark")
            with p.fine():
                p.box((X(0.36) - 0.02, 0.345, m), (0.07, 0.03, b - a), b=0, mat="prop_paint_yellow", skip="-y")
                for e in (-1, 1):
                    p.tube([(X(1.0) - 0.028, 0.95, m + e * 0.11), (X(1.7) - 0.028, 1.75, m + e * 0.11)], 0.014, seg=5, mat="prop_paint_yellow", caps=False)
        with p.fine():
            for z in (-5.62, -1.9, 1.95, 5.78):
                p.box((X(0.8) + 0.004, 0.80, z), (0.012, 0.045, 0.12), b=0, mat="prop_lens_amber" if z < 5 else "prop_lens_red", skip="-x")
            # Panel seams.
            for z in (-2.55, -0.35, 2.75, 4.75):
                glazing(p, S, (z - 0.003, z + 0.003, 0.34, 0.88), -0.0015, "plastic_black")
            if side > 0:
                p.box((X(2.6) + 0.01, 2.58, -4.05), (0.04, 0.24, 1.10), b=0.006, mat="plastic_black", skip="-x")
                p.text("39 FOREST HILLS", 0.10, (X(2.6) + 0.032, 2.58, -4.05), ry=90, mat="prop_led_amber", res=1, width=0.98)
    roof(p, S, Z0, Z1, "car_white")
    for k in (-1, 1):
        p.text("2614", 0.10, (k * (X(2.6) + 0.004), 2.58, 5.2), ry=90 * k, mat="prop_sign_red", res=1) if n == 0 else None

    def paint(y, u):
        if y < 0.62:
            return "plastic_black" if y < 0.4 else "car_white"
        if y < 1.04:
            return "car_white"
        if y < 1.17:
            return "plastic_black"
        if y < 2.44:
            return "prop_glass_dark" if u < 0.95 else "plastic_black"
        return "plastic_black" if y < 2.95 else "car_white"
    rake = curve([(0.32, 0.23), (0.62, 0.25), (1.17, 0.25), (2.44, 0.16), (2.70, 0.13), (2.87, 0.085), (2.99, 0.045), (3.055, 0.015), (3.07, 0)])
    end_cap(p, S, Z0, rake, (0.20, 0.20), paint, -1, (4, 2, 2)[n], (4, 2, 1)[n], 0.025)
    tail = curve([(0.32, 0.10), (0.62, 0.11), (2.44, 0.11), (2.70, 0.10), (2.87, 0.07), (2.99, 0.035), (3.055, 0.01), (3.07, 0)])
    end_cap(p, S, Z1, tail, (0.09, 0.09), lambda y, u: "prop_paint_yellow" if 0.95 < y < 1.17 else "plastic_black" if y < 0.6 or 2.44 < y < 2.75 else "car_white", 1, 2, (3, 1, 1)[n])
    zf, zr = Z0 - 0.25 - 0.028, Z1 + 0.115
    # Front: sign, lights, bumper, wipers and the folded bicycle rack.
    led_z = Z0 - 0.165
    p.box((0, 2.575, led_z - 0.01), (1.90, 0.26, 0.03), b=0, mat="plastic_black", skip="+z") if n < 2 else None
    with p.fine():
        p.text("39 FOREST HILLS", 0.165, (0, 2.575, led_z - 0.027), mat="prop_led_amber", res=1, width=1.70)
    with p.only(1):
        p.card((0, 2.575, led_z - 0.027), 1.55, 0.11, mat="prop_led_amber")
    lamps(p, [(0.98, 0.76), (0.78, 0.76)], 0.075, "prop_headlight", zf + 0.02)
    with p.fine(2):
        p.box((0, 0.42, zf + 0.06), (2.36, 0.22, 0.20), b=0.05, mat="plastic_black", skip="+z")
        for k in (-1, 1):
            p.card((k * 1.09, 0.93, zf + 0.055), 0.12, 0.08, mat="prop_lens_amber")
            # Mirrors hang from arms at the corners.
            p.tube([(k * 1.16, 2.52, Z0 - 0.10), (k * 1.34, 2.50, Z0 - 0.26), (k * 1.36, 2.36, Z0 - 0.28)], 0.018, seg=5, mat="plastic_black", caps=False)
            p.box((k * 1.37, 2.14, Z0 - 0.28), (0.20, 0.42, 0.10), b=0.03, mat="plastic_black")
            p.card((k * 1.37, 2.14, Z0 - 0.228), 0.16, 0.37, mat="mirror", face="+z")
    with p.fine():
        for k in (-1, 1):
            p.tube([(k * 0.10, 1.13, zf + 0.0), (k * 0.52, 1.22, zf + 0.018), (k * 0.86, 1.98, zf + 0.055)], 0.009, seg=4, mat="plastic_black", caps=False)
        for x in (-0.24, 0, 0.24):
            p.box((x, 2.80, Z0 - 0.115), (0.09, 0.03, 0.03), b=0, mat="prop_lens_amber", skip="+z")
        zb = zf - 0.10
        for k in (-1, 1):
            p.tube([(k * 0.42, 0.44, zf + 0.02), (k * 0.42, 0.44, zb - 0.02), (k * 0.42, 1.12, zb - 0.04)], 0.018, seg=5, mat="metal_black", bend=0.05, n=2, caps=False)
            for d in (0.0, 0.09):
                p.tube([(k * 0.12 - 0.30, 0.52, zb - d), (k * 0.12 - 0.30, 1.06, zb - d), (k * 0.12 + 0.30, 1.06, zb - d), (k * 0.12 + 0.30, 0.52, zb - d)], 0.012, seg=5, mat="metal_black", bend=0.12, n=2, caps=False)
        for y in (0.56, 0.98):
            p.tube([(-0.62, y, zb - 0.045), (0.62, y, zb - 0.045)], 0.016, seg=5, mat="metal_black")
        plate(p, (0, 0.36, zf - 0.045), 0)
    # Rear: engine door, lights, route number.
    with p.fine(2):
        p.card((0, 0.80, zr + 0.003), 1.90, 0.42, mat="plastic_black", face="+z")
        p.card((0, 1.75, zr + 0.003), 1.70, 0.95, mat="metal_grey", face="+z")
        for k in (-1, 1):
            for y, m in ((1.55, "prop_lens_red"), (1.36, "prop_lens_red"), (1.74, "prop_lens_amber"), (2.58, "prop_lens_red")):
                p.box((k * 1.06, y, zr + 0.01), (0.13, 0.13, 0.03), b=0, mat=m, skip="-z")
        p.box((0, 0.44, zr + 0.04), (2.34, 0.22, 0.16), b=0.04, mat="plastic_black", skip="-z")
    with p.fine():
        for i in range(6):
            p.box((0, 0.64 + 0.065 * i, zr + 0.010), (1.78, 0.018, 0.02), b=0, mat="metal_grey", skip="-z", rx=20)
        for i in range(7):
            p.box((0, 1.42 + 0.10 * i, zr + 0.010), (1.52, 0.03, 0.02), b=0, mat="plastic_black", skip="-z")
        p.text("39", 0.17, (-0.62, 2.58, zr + 0.006), ry=0, mat="prop_led_amber", res=1)
        plate(p, (0.70, 1.08, zr + 0.012), 180)
    # Roof equipment.
    with p.fine(2):
        p.box((0, 3.12, 4.05), (1.86, 0.24, 2.90), b=0.05, mat="car_white", top=(0.90, 0.95), skip="-y")
        p.box((0, 3.11, -2.60), (1.74, 0.19, 2.30), b=0.05, mat="car_white", top=(0.90, 0.95), skip="-y")
        for z in (0.0, 2.05):
            p.box((0, 3.085, z), (0.66, 0.07, 0.62), b=0.015, mat="metal_white", skip="-y")
        with p.fine():
            for z in (3.3, 4.1, 4.9):
                p.cyl((0, 3.235, z), (0, 3.255, z), 0.30, seg=14, mat="plastic_black", bevel=0.01)
    # Underneath: dark boxes that stop short of the wheels.
    for a, b in ((Z0 + 0.05, axles[0] - AR), (axles[0] + AR, axles[1] - AR), (axles[1] + AR, Z1 - 0.02)):
        p.box((0, 0.42, (a + b) / 2), (2.46, 0.26, b - a), b=0, mat="plastic_black", skip="+y")
    with p.fine(2):
        for zc in axles:
            p.box((0, 0.46, zc), (1.42, 0.24, 2 * AR), b=0, mat="plastic_black", skip="-z+z")
    p.col((0, 1.52, 0.05), (2.50, 3.04, 12.05), "metal")


# ---------------------------------------------------------------- food truck

TRUCK = section([(1.105, 0.52), (1.130, 0.60), (1.135, 0.86), (1.135, 1.10), (1.135, 1.28), (1.135, 2.44), (1.120, 2.60)],
                [(1.120, 2.60), (1.065, 2.73), (0.92, 2.80), (0.50, 2.835), (0, 2.84)])


@prop("truck_food", lods=(26, 100, 450), ao=0.5, rays=40, dirt=0.4, note="step van with a serving hatch and awning on +X, front at -Z")
def truck_food(p):
    n, S, X = p.lod, TRUCK, TRUCK["X"]
    Z0, Z1, R, AR = -1.95, 3.18, 0.37, 0.46
    axles = (-2.42, 1.95)
    hatch = (-1.42, 1.40, 1.24, 2.16)
    seg = (9, 4, 3)[n]
    body = lambda z, y: "car_red" if y < 1.10 else "car_white" if y > 1.28 else "prop_paint_cream"  # noqa: E731
    for side in sides(p):
        skirt(p, S, Z0, Z1, (0.52, 0.60, 0.86, 1.10), ("metal_black", "car_red", "car_red"), [(axles[1], R, AR)] if n < 2 else (), seg)
        wall(p, S, Z0, Z1, [hatch] if side > 0 and n < 2 else [], body, lo=1.10)
        if n < 2:
            arch_lining(p, S, axles[1], R, AR, 0.72, (7, 4)[n], 0.5)
        for zc in axles:
            wheel(p, (1.135 - 0.105, R, zc), R, 0.24, 1, "metal_white", 8, 0.62)
        with p.fine():
            for y in (0.60, 1.10, 1.28, 2.60):
                p.box((X(y) + 0.004, y, (Z0 + Z1) / 2), (0.018, 0.022, Z1 - Z0), b=0, mat="metal_brushed", skip="-x-z+z")
        with p.fine(2):
            glazing(p, S, (-2.52, -2.02, 1.40, 2.30), -0.006, "prop_glass_dark")
            if side < 0:
                with p.only(1):
                    glazing(p, S, (-0.85, 1.95, 2.00, 2.22), -0.006, "prop_sign_red")
                    glazing(p, S, (-0.60, 1.70, 1.46, 1.76), -0.006, "prop_sign_red")
    roof(p, S, Z0, Z1, "car_white")
    with p.fine():
        p.text("WICKED GOOD", 0.30, (-X(1.9) - 0.004, 2.12, 0.55), ry=-90, mat="prop_sign_red", res=2, width=2.9)
        p.text("CHOWDA", 0.42, (-X(1.6) - 0.004, 1.62, 0.55), ry=-90, mat="prop_sign_red", res=2, width=2.4)
    # Cab: a snub bonnet, then a tall upright screen.
    zf = curve([(0.52, 1.30), (0.60, 1.36), (0.86, 1.36), (1.10, 1.30), (1.28, 0.98), (2.44, 0.62), (2.60, 0.50), (2.73, 0.36), (2.80, 0.22), (2.835, 0.05), (2.84, 0)])

    def cab(y, u):
        if y < 0.60:
            return "metal_black"
        if y < 1.10:
            return "car_red"
        if y < 1.28:
            return "car_red"
        if y < 2.44:
            return "prop_glass_dark" if u < 0.97 else "car_white"
        return "car_white"
    end_cap(p, S, Z0, zf, (0.13, 0.13), cab, -1, (4, 2, 2)[n], (3, 1, 1)[n], 0.02)
    end_cap(p, S, Z1, curve([(0.52, 0.06), (2.60, 0.06), (2.73, 0.045), (2.80, 0.02), (2.84, 0)]), (0.05, 0.05), lambda y, u: "metal_black" if y < 0.6 else body(0, y), 1, 2, (2, 1, 1)[n])
    zn = Z0 - 1.36
    with p.fine(2):
        # Front wheel openings are dark cut-outs in the short nose.
        for k in (-1, 1):
            a = [(-axles[0] - AR * math.cos(math.pi * i / seg), R + AR * math.sin(math.pi * i / seg)) for i in range(seg + 1)]
            q = [(k * 1.141, max(y, 0.42), -z) for z, y in a]
            p.add(q, [tuple(range(len(q)))[::-1] if k > 0 else tuple(range(len(q)))], mat="plastic_black")
            with p.fine():
                p.ribbon([(k * 1.143, max(y, 0.46), -z) for z, y in a], 0.05, normal=(k, 0, 0), mat="metal_black")
        p.box((0, 0.50, zn + 0.04), (2.16, 0.17, 0.14), b=0.03, mat="metal_brushed", skip="+z")
        p.box((0, 0.84, zn + 0.012), (1.02, 0.30, 0.05), b=0.012, mat="plastic_black", skip="+z")
        for k in (-1, 1):
            p.tube([(k * 1.10, 2.10, Z0 - 0.60), (k * 1.36, 2.08, Z0 - 0.72), (k * 1.36, 1.72, Z0 - 0.74)], 0.014, seg=5, mat="metal_brushed", caps=False)
            p.box((k * 1.36, 1.86, Z0 - 0.74), (0.18, 0.32, 0.07), b=0.02, mat="metal_brushed")
    lamps(p, [(0.80, 0.80)], 0.095, "prop_headlight", zn - 0.012, bezel="chrome")
    with p.fine():
        for i in range(5):
            p.box((0, 0.74 + 0.05 * i, zn - 0.016), (0.94, 0.016, 0.02), b=0, mat="chrome", skip="+z")
        p.box((0, 1.86, Z0 - 0.80), (0.05, 1.16, 0.04), b=0, mat="car_white", rx=17, skip="+z")
        for k in (-1, 1):
            p.box((k * 0.80, 0.655, zn - 0.008), (0.16, 0.05, 0.03), b=0.006, mat="prop_lens_amber", skip="+z")
            p.tube([(k * 0.14, 1.30, Z0 - 1.02), (k * 0.70, 1.52, Z0 - 0.93)], 0.008, seg=4, mat="plastic_black", caps=False)
        for x in (-0.6, -0.3, 0, 0.3, 0.6):
            p.box((x, 2.70, Z0 - 0.42), (0.10, 0.035, 0.04), b=0, mat="prop_lens_amber", skip="-y+z")
        plate(p, (0, 0.50, zn - 0.04), 0)
    # Back: double doors, lamps, bumper, gas bottle.
    ze = Z1 + 0.06
    with p.fine(2):
        p.box((0, 0.50, ze + 0.06), (2.10, 0.12, 0.16), b=0.02, mat="metal_brushed")
        for k in (-1, 1):
            p.box((k * 0.98, 0.98, ze + 0.012), (0.12, 0.26, 0.03), b=0, mat="prop_lens_red", skip="-z")
            p.card((k * 0.40, 2.02, ze + 0.003), 0.52, 0.46, mat="prop_glass_dark", face="+z")
    with p.fine():
        p.box((0, 1.62, ze + 0.001), (0.012, 1.90, 0.004), b=0, mat="plastic_black", skip="-z")
        for k in (-1, 1):
            p.tube([(k * 0.10, 1.30, ze), (k * 0.10, 1.30, ze + 0.05), (k * 0.10, 1.56, ze + 0.05), (k * 0.10, 1.56, ze)], 0.010, seg=5, mat="metal_brushed", caps=False)
            for y in (0.95, 1.7, 2.4):
                p.box((k * 0.82, y, ze + 0.01), (0.05, 0.12, 0.02), b=0, mat="metal_brushed", skip="-z")
        p.cyl((-0.62, 0.58, ze + 0.17), (-0.62, 1.02, ze + 0.17), 0.13, seg=14, mat="metal_white", bevel=0.05)
        p.cyl((-0.62, 1.02, ze + 0.17), (-0.62, 1.12, ze + 0.17), 0.05, seg=8, mat="brass")
        plate(p, (0.55, 0.72, ze + 0.012), 180)
    # Roof: extractor and vent.
    with p.fine(2):
        p.box((-0.35, 2.94, 0.2), (0.62, 0.22, 0.62), b=0.03, mat="metal_brushed", skip="-y")
        p.box((0.30, 2.90, 2.1), (0.70, 0.14, 0.70), b=0.03, mat="metal_white", skip="-y")
        with p.fine():
            p.cyl((-0.35, 3.04, 0.2), (-0.35, 3.12, 0.2), 0.20, 0.26, seg=14, mat="metal_brushed")
    # The kitchen behind the hatch.
    z0, z1, y0, y1 = hatch
    with p.fine():
        reveal(p, S, hatch, 0.07, "metal_brushed")
        wall(p, S, z0 - 0.5, z1 + 0.5, [hatch], "metal_brushed", inset=0.07, inner=True, lo=0.80, hi=2.50)
        a, b = z0 - 0.5, z1 + 0.5
        p.quad((-0.62, 2.50, b), (-0.62, 0.80, b), (-0.62, 0.80, a), (-0.62, 2.50, a), mat="metal_brushed")
        p.quad((-0.62, 0.80, a), (-0.62, 0.80, b), (1.06, 0.80, b), (1.06, 0.80, a), mat="rubber_floor")
        p.quad((-0.62, 2.50, b), (-0.62, 2.50, a), (1.06, 2.50, a), (1.06, 2.50, b), mat="metal_white")
        for z, d in ((a, 1), (b, -1)):
            q = [(-0.62, 0.80, z), (1.06, 0.80, z), (1.06, 2.50, z), (-0.62, 2.50, z)]
            p.add(q, [(0, 1, 2, 3) if d > 0 else (3, 2, 1, 0)], mat="metal_white")
        p.box((-0.36, 0.98, 0.0), (0.50, 0.92, 3.2), b=0, mat="metal_brushed", skip="-y-x")
        p.box((-0.34, 2.22, -0.55), (0.54, 0.34, 1.20), b=0, mat="metal_brushed", top=(0.6, 0.8), skip="-x")
        for y in (1.80, 2.12):
            p.box((-0.50, y, 0.95), (0.24, 0.025, 1.40), b=0, mat="metal_brushed", skip="-x")
        for i in range(8):
            y = 1.8125 if i < 4 else 2.1325
            z = 0.42 + 0.34 * (i % 4)
            m = ("prop_paint_cream", "plastic_red", "cardboard", "metal_white")[i * 3 % 4]
            if i % 3:
                p.cyl((-0.49, y, z), (-0.49, y + 0.16, z), 0.055, seg=8, mat=m, caps=(False, True))
            else:
                p.box((-0.49, y + 0.075, z), (0.18, 0.15, 0.24), b=0, mat=m, skip="-y-x")
        for z in (-0.85, -0.35):
            p.cyl((-0.36, 1.44, z), (-0.36, 1.68, z), 0.15, seg=14, mat="metal_brushed", bevel=0.01)
        for z in (-0.75, 0.75):
            p.box((0.35, 2.485, z), (0.12, 0.03, 0.90), b=0, mat="light_warm", skip="+y")
        # Counter outside, with sauces and a till roll of napkins.
        p.box((X(1.2) + 0.17, 1.205, -0.01), (0.36, 0.035, 2.70), b=0.006, mat="metal_brushed")
        for z in (-1.0, 0.98):
            p.box((X(1.0) + 0.10, 1.09, z), (0.20, 0.20, 0.03), b=0, mat="metal_brushed", top=(1, 1))
        for i, m in enumerate(("plastic_red", "prop_paint_yellow", "prop_paint_cream")):
            z = 0.72 + 0.09 * i
            p.cyl((X(1.2) + 0.20, 1.223, z), (X(1.2) + 0.20, 1.36, z), 0.030, seg=8, mat=m, caps=(False, True))
            p.cyl((X(1.2) + 0.20, 1.36, z), (X(1.2) + 0.20, 1.41, z), 0.012, 0.004, seg=6, mat=m, caps=(False, False))
        p.box((X(1.2) + 0.20, 1.28, -0.86), (0.12, 0.12, 0.16), b=0.008, mat="chrome")
    with p.only(1):
        p.quad((0.75, y1, z1), (0.75, y0, z1), (0.75, y0, z0), (0.75, y1, z0), mat="prop_paint_cream")
        p.box((0.80, 2.10, 0.0), (0.10, 0.03, 2.2), mat="light_warm")
        reveal(p, S, hatch, 0.40, "metal_brushed")
        p.box((X(1.2) + 0.17, 1.205, -0.01), (0.36, 0.035, 2.70), mat="metal_brushed")
    # Striped awning.
    ax, ay, bx, by = X(2.2) + 0.01, 2.36, X(2.2) + 0.98, 2.22
    m = 9
    w = (z1 - z0 + 0.24) / m
    if n < 2:
        for i in range(m):
            a, b = z0 - 0.12 + w * i, z0 - 0.12 + w * (i + 1)
            c = "prop_banner_red" if i % 2 == 0 else "prop_paint_cream"
            top = [(ax, ay, a), (ax, ay, b), (bx, by, b), (bx, by, a)]
            p.add(top, [(0, 1, 2, 3)], mat=c)
            p.add([(x, y - 0.006, z) for x, y, z in top], [(3, 2, 1, 0)], mat=c)
            # Scalloped edge.
            k = 5 if n == 0 else 2
            e = [(bx, by - 0.16 - 0.05 * math.sin(math.pi * j / k), a + (b - a) * j / k) for j in range(k + 1)]
            q = [(bx, by, a), (bx, by, b)] + e[::-1]
            f = tuple(range(len(q)))
            p.add(q, [f[::-1]], mat=c)
            p.add([(x - 0.004, y, z) for x, y, z in q], [f], mat=c)
        for z in (z0 - 0.06, z1 + 0.06):
            p.tube([(X(1.5) + 0.01, 1.62, z), (bx - 0.02, by - 0.02, z)], 0.012, seg=5, mat="metal_brushed", caps=False)
    else:
        p.add([(ax, ay, z0), (ax, ay, z1), (bx, by, z1), (bx, by, z0)], [(0, 1, 2, 3), (3, 2, 1, 0)], mat="prop_banner_red")
    with p.fine():
        p.text("WICKED GOOD CHOWDA", 0.20, (X(2.5) + 0.006, 2.50, 0.0), ry=90, mat="prop_sign_red", res=1, width=2.75)
        # Menu board beside the hatch.
        p.box((X(1.7) + 0.012, 1.72, 2.25), (0.03, 0.90, 0.62), b=0.006, mat="plastic_black", skip="-x")
        p.text("MENU", 0.085, (X(1.7) + 0.029, 2.07, 2.25), ry=90, mat="prop_sign_white", res=1)
        for i in range(6):
            u = 0.30 - 0.05 * (i * 7 % 3)
            p.card((X(1.7) + 0.029, 1.93 - 0.10 * i, 2.49 - u / 2), u, 0.022, mat="prop_sign_white", face="+x")
            p.card((X(1.7) + 0.029, 1.93 - 0.10 * i, 2.04), 0.06, 0.022, mat="prop_paint_yellow", face="+x")
    # Underneath.
    p.box((0, 0.46, 0.55), (2.10, 0.14, 5.1), b=0, mat="plastic_black", skip="+y")
    p.box((0, 0.46, axles[0]), (1.40, 0.22, 1.7), b=0, mat="plastic_black", skip="+y")
    p.socket("light", (0.35, 2.40, 0.0), down=True)
    p.col((0, 1.45, -0.02), (2.20, 2.76, 6.45), "metal")
    p.col((1.30, 1.18, 0.0), (0.30, 0.10, 2.66), "metal")


# ---------------------------------------------------------------- light rail

GREEN = section([(1.22, 0.32), (1.285, 0.50), (1.315, 0.95), (1.320, 1.30), (1.315, 2.35), (1.285, 2.85), (1.235, 3.05)],
                [(1.235, 3.05), (1.12, 3.20), (0.92, 3.28), (0.45, 3.31), (0, 3.32)])


def pantograph(p, z, y, up=0.55):
    """Single-arm current collector, raised to meet the wire."""
    with p.fine():
        for x in (-0.42, 0.42):
            for d in (-0.45, 0.45):
                p.cyl((x, y, z + d), (x, y + 0.16, z + d), 0.05, 0.035, seg=8, mat="prop_paint_crimson")
        p.box((0, y + 0.18, z), (1.0, 0.05, 1.1), b=0.01, mat="metal_grey")
        knee, top = (0, y + 0.22 + up * 0.55, z + 0.85), (0, y + 0.22 + up, z - 0.25)
        p.tube([(0, y + 0.22, z - 0.35), knee], 0.035, seg=6, mat="metal_grey", caps=False)
        for s in (-1, 1):
            p.tube([(s * 0.05, knee[1], knee[2]), (s * 0.32, top[1], top[2])], 0.020, seg=5, mat="metal_grey", caps=False)
        for d in (-0.13, 0.13):
            p.tube([(-0.80, top[1] - 0.10, top[2] + d), (-0.55, top[1] + 0.03, top[2] + d), (0.55, top[1] + 0.03, top[2] + d), (0.80, top[1] - 0.10, top[2] + d)], 0.016, seg=5, mat="metal_black")
    with p.only(1):
        p.box((0, y + 0.15, z), (0.9, 0.2, 1.1), mat="metal_grey")
        p.tube([(0, y + 0.2, z - 0.35), (0, y + 0.22 + up * 0.55, z + 0.85), (0, y + 0.22 + up, z - 0.25)], 0.05, seg=3, mat="metal_grey", caps=False)
        p.box((0, y + 0.24 + up, z - 0.25), (1.5, 0.05, 0.3), mat="metal_black")


def seat(p, x0, x1, z, d, floor, mat="train_in_seat", top=0.92):
    """A seat from x0 to x1 across the car. d is the way it faces along Z, top the height of its back."""
    w, c, h, b = x1 - x0, (x0 + x1) / 2, top - 0.44, 0.022 if p.lod == 0 else 0
    p.box((c, floor + 0.42, z), (w, 0.07, 0.42), b=b, mat=mat, skip="" if p.lod == 0 else "-y")
    p.box((c, floor + 0.44 + h / 2, z - d * 0.21), (w, h, 0.055), b=b, mat=mat, rx=-d * 8, skip="" if p.lod == 0 else "-y")
    with p.fine():
        p.box((c, floor + 0.2, z - d * 0.04), (w * 0.6, 0.40, 0.26), b=0, mat="train_in_dark", skip="-y+y")


def _green_inside(p, S, J, clear, dbl, sgl, panes):
    """Saloon of the light rail car. Its floor lies above the trucks; nobody gets in."""
    F, H, C, ze, near = 0.78, 2.70, 2.93, 9.28, p.lod == 0
    both = lambda a, b: [tuple(sorted((e * a, e * b))) for e in (-1, 1)]  # noqa: E731
    doors = both(*dbl) + both(*sgl)
    holes = [q + clear for a in panes for q in both(*a)] + [(-J + 0.42, J - 0.42, *clear)] + [(a, b, F, 2.62) for a, b in doors]
    joint = lambda z: J - 0.30 < abs(z) < J + 0.30  # noqa: E731
    bends = (-J - 0.30, -J + 0.30, J - 0.30, J + 0.30)
    for k in sides(p):
        wall(p, S, -ze, ze, holes, lambda z, y: "train_in_dark" if joint(z) else "train_in_wall", zs=bends, ys=(F + 0.35,), inset=0.08, inner=True, lo=F, hi=H)
        w = S["X"](H) - 0.08
        s = Skin(20)
        s.grid([[(w, H, z), (0.98, C, z)] for z in (-ze, *bends, ze)], lambda i, j: "train_in_dark" if i in (1, 3) else "train_in_wall", both=False)
        s.emit(p)
        for e in (-1, 1):
            # Two seats side by side on the right, single ones on the left. Rows face each other in pairs.
            for i, z in enumerate((2.40, 3.40, 6.00, 6.80, 7.75)):
                seat(p, 0.36 if k > 0 else 0.76, 1.20, e * z, e * (1 if i in (0, 2, 3) else -1), F, "train_in_seat" if i % 3 else "train_in_seat_grey")
            with p.fine():
                for z in (dbl[0] - 0.05, dbl[1] + 0.05, sgl[0] - 0.05):
                    p.tube([(0.98, F, e * z), (0.98, C, e * z)], 0.018, seg=6, mat="train_in_yellow", caps=False)
                    p.tube([(0.98, F + 0.95, e * z), (1.22, F + 0.95, e * z)], 0.015, seg=5, mat="train_in_yellow", caps=False)
        p.box((1.03, F + 0.42, 0), (0.42, 0.07, 1.90), b=0, mat="train_in_seat", skip="+x")
        p.box((1.20, F + 0.72, 0), (0.05, 0.50, 1.90), b=0, mat="train_in_seat", rz=-6, skip="+x")
        with p.fine():
            p.box((1.08, F + 0.2, 0), (0.30, 0.40, 1.80), b=0, mat="train_in_dark", skip="-y+y+x")
            p.tube([(0.62, 2.50, -9.1), (0.62, 2.50, 9.1)], 0.016, seg=5, mat="train_in_yellow", caps=False)
            for z in (-8.6, -6.2, -3.0, -0.6, 0.6, 3.0, 6.2, 8.6):
                p.tube([(0.62, 2.50, z), (0.62, C, z)], 0.012, seg=4, mat="train_in_yellow", caps=False)
    sheet(p, (-1.24, F, -ze), (-1.24, F, ze), (1.24, F, -ze), 30 if near else 12, 7 if near else 4, "train_in_floor")
    ceiling(p, 0.98, C, -ze, ze, [(x - 0.09, x + 0.09, a, b) for x in (-0.42, 0.42) for a, b in ((-9.1, -J - 0.4), (-J + 0.4, J - 0.4), (J + 0.4, 9.1))])
    for e in (-1, 1):
        z, w = e * ze, S["X"](H) - 0.08
        q = [(-1.24, F, z), (1.24, F, z), (w, H, z), (0.98, C, z), (-0.98, C, z), (-w, H, z)]
        p.add(q, [tuple(range(6)) if e < 0 else tuple(range(6))[::-1]], mat="train_in_wall")
        with p.fine(), p.at((0, 0, z - e * 0.004), ry=180 if e < 0 else 0):
            p.card((-0.55, F + 0.95, 0), 0.80, 1.86, mat="train_in_seat_grey")
            p.card((-0.55, F + 1.30, -0.003), 0.50, 0.62, mat="prop_glass_dark")
            p.card((0.55, F + 1.30, -0.003), 0.55, 0.42, uv=(0.25, 0.25, 0.5, 0.25 + 0.25 * 0.509), mat="prop_posters")


@prop("train_green_car", lods=(28, 110, 600), ao=0.5, rays=32, dirt=0.4, note="low-floor articulated light rail car, two cabs, doors on both sides, floor at 0.36 m; pantograph raised to 4.05 m")
def train_green_car(p):
    n, S, X = p.lod, GREEN, GREEN["X"]
    E, J = 10.05, 1.55                      # straight body to +-E, articulations at +-J
    FL = 0.36
    # Per half: the cab is at the outer end. (from, to) along Z on the outer sections.
    dbl, sgl = (4.05, 5.45), (8.35, 9.15)
    panes = [(1.95, 3.85), (5.65, 6.95), (7.02, 8.20)]
    CLEAR = (1.22, 2.42)

    def paint(z, y):
        if y < 0.50:
            return "metal_black"
        if y < 0.95:
            return "train_green"
        if y < 1.08:
            return "car_white"
        if 1.12 < y < 2.62:
            return "plastic_black"
        return "car_white" if y < 2.85 else "train_green"
    for side in sides(p):
        for e in (-1, 1):
            doors = [tuple(sorted((e * a, e * b))) for a, b in (dbl, sgl)]
            z0, z1 = sorted((e * (J + 0.30), e * E))
            clear = [tuple(sorted((e * a, e * b))) + CLEAR for a, b in panes]
            wall(p, S, z0, z1, [(a, b, FL, 2.62) for a, b in doors] + clear if n < 2 else [], paint, ys=(1.08, 1.12, 2.62))
            for h in clear if n < 2 else []:
                reveal(p, S, h, 0.08, "plastic_black")
                glazing(p, S, h, 0.012, "glass_train", both=True, flat=True)
                with p.fine():
                    glazing(p, S, (h[0] + 0.02, h[1] - 0.02, 2.02, 2.04), 0.004, "plastic_black", flat=True)
            for a, b in doors if n < 2 else []:
                reveal(p, S, (a, b, FL, 2.62), 0.08, "plastic_black")
                with p.fine():
                    p.box((X(0.36) - 0.01, FL - 0.02, (a + b) / 2), (0.10, 0.03, b - a), b=0, mat="prop_paint_yellow", skip="-y")
                    p.box((X(2.7) + 0.004, 2.69, (a + b) / 2), (0.03, 0.035, 0.22), b=0, mat="prop_lens_green", skip="-x")
                k = 2 if b - a > 1 else 1
                leaf = [(a + (b - a) * i / k, a + (b - a) * (i + 1) / k) for i in range(k)]
                glass = [(u + 0.08, v - 0.08, 0.62, 2.48) for u, v in leaf]
                wall(p, S, a, b, glass, "car_white", inset=0.045, lo=FL, hi=2.62)
                wall(p, S, a, b, glass, "train_in_wall", inset=0.075, lo=FL, hi=2.62, inner=True)
                for h in glass:
                    reveal(p, S, h, 0.03, "rubber_black", inset=0.045)
                    glazing(p, S, h, 0.055, "glass_train", both=True, flat=True)
                    with p.fine():
                        frame(p, S, h, 0.02, -0.041, "rubber_black")
                if k == 2:
                    with p.fine():
                        glazing(p, S, ((a + b) / 2 - 0.012, (a + b) / 2 + 0.012, FL, 2.62), 0.039, "rubber_black")
            for h in [tuple(sorted((e * panes[0][0], e * panes[0][1]))) + CLEAR, tuple(sorted((e * panes[1][0], e * panes[2][1]))) + CLEAR] + [(a + 0.1, b - 0.1, 0.62, 2.48) for a, b in doors] if n == 2 else []:
                glazing(p, S, h, -0.008, "train_window_far")
            with p.fine():
                glazing(p, S, tuple(sorted((e * 9.32, e * 9.86))) + CLEAR, -0.006, "prop_glass_dark")
                p.box((X(0.75) + 0.004, 0.76, e * 9.6), (0.014, 0.05, 0.14), b=0, mat="prop_lens_amber", skip="-x")
                p.box((X(2.72) + 0.004, 2.72, e * 6.9), (0.03, 0.16, 0.90), b=0, mat="plastic_black", skip="-x")
        # The short middle section rides on its own truck.
        h = (-J + 0.42, J - 0.42, *CLEAR)
        wall(p, S, -J + 0.30, J - 0.30, [h] if n < 2 else [], paint, ys=(1.08, 1.12, 2.62))
        if n < 2:
            reveal(p, S, h, 0.08, "plastic_black")
            glazing(p, S, h, 0.012, "glass_train", both=True, flat=True)
        else:
            glazing(p, S, h, -0.008, "train_window_far")
    if n < 2:
        _green_inside(p, S, J, CLEAR, dbl, sgl, panes)
    for a, b in ((-E, -J - 0.30), (-J + 0.30, J - 0.30), (J + 0.30, E)):
        roof(p, S, a, b, "metal_grey")
    if n == 0:
        for e in (-1, 1):
            for k in (-1, 1):
                p.text("HEATH STREET", 0.085, (k * (X(2.72) + 0.022), 2.72, e * 6.9), ry=90 * k, mat="prop_led_amber", res=1, width=0.80)
    # Folding bellows between the sections. They are a little smaller than the car: a ring closes the step at either end.
    half = S["side"][1:] + S["roof"][1:]
    w, h = 1.32, 3.32
    inset = lambda z, d: [(x * (1 - d / w), y - d * (y / h), z) for x, y in half]  # noqa: E731
    for e in (-1, 1):
        for d in (-1, 1):
            a, b, s = inset(e * J + d * 0.30, 0.0), inset(e * J + d * 0.30, 0.12), Skin(20)
            for i in range(len(half) - 1):
                s.face([a[i], a[i + 1], b[i + 1], b[i]][::-d], "metal_black")
            s.emit(p)
        folds = (7, 1, 1)[n]
        for i in range(folds):
            a = e * J - 0.30 + 0.60 * i / folds
            b = a + 0.60 / folds
            prof = [(a, 0.10), ((a + b) / 2, 0.03), (b, 0.10)] if n == 0 else [(a, 0.06), (b, 0.06)]
            s = Skin(20)
            s.grid([inset(z, d) for z, d in prof], "rubber_black", flip=True)
            s.emit(p)
    # Ends: raked black masks on tapering noses.
    zf = curve([(0.32, 0.86), (0.50, 0.98), (0.95, 1.04), (1.30, 1.00), (2.35, 0.62), (2.85, 0.42), (3.05, 0.32), (3.20, 0.20), (3.28, 0.10), (3.31, 0.03), (3.32, 0)])

    def cab(y, u):
        if y < 0.50:
            return "metal_black"
        if y < 0.95:
            return "train_green"
        if y < 1.30:
            return "plastic_black" if u < 0.9 else "car_white"
        if y < 2.35:
            return "prop_glass_dark" if u < 1.0 else "plastic_black"
        return "plastic_black" if y < 2.85 else "train_green"
    for e in (-1, 1):
        end_cap(p, S, e * E, zf, (0.34, 0.80), cab, e, (4, 2, 2)[n], (4, 2, 1)[n], 0.05)
        zn = e * (E + 1.04)
        at = lambda y, off=0.0: e * (E + zf(y) + 0.05 + off)  # noqa: E731
        with p.fine(2):
            for k in (-1, 1):
                p.box((k * 0.72, 1.12, at(1.12, -0.03)), (0.24, 0.085, 0.06), b=0, mat="prop_headlight", skip="+z" if e < 0 else "-z")
                p.box((k * 0.72, 0.86, at(0.90, -0.035)), (0.20, 0.045, 0.06), b=0, mat="led_red", skip="+z" if e < 0 else "-z")
            p.box((0, 0.50, at(0.55, -0.10)), (1.50, 0.22, 0.30), b=0.05, mat="metal_black", skip="+z" if e < 0 else "-z")
            p.box((0, 2.60, at(2.60, 0.005)), (1.30, 0.22, 0.04), b=0, mat="plastic_black", skip="+z" if e < 0 else "-z")
        with p.only(1):
            p.card((0, 2.60, at(2.60, 0.028)), 0.95, 0.10, mat="prop_led_amber", face="-z" if e < 0 else "+z")
        with p.fine():
            p.text("HEATH STREET", 0.135, (0, 2.60, at(2.60, 0.028)), ry=180 if e < 0 else 0, mat="prop_led_amber", res=1, width=1.16)
            p.text("3907", 0.10, (0, 1.12, at(1.12, 0.004)), ry=180 if e < 0 else 0, mat="prop_sign_white", res=1)
            p.tube([(0.10, 1.30, at(1.30, 0.01)), (0.16, 1.34, at(1.34, 0.02)), (0.62, 1.98, at(1.98, 0.0))], 0.010, seg=4, mat="plastic_black", caps=False)
            for k in (-1, 1):
                p.tube([(k * 1.24, 2.50, e * (E + 0.20)), (k * 1.44, 2.46, e * (E + 0.34))], 0.016, seg=5, mat="plastic_black", caps=False)
                p.box((k * 1.45, 2.26, e * (E + 0.34)), (0.10, 0.36, 0.16), b=0.02, mat="plastic_black")
        coupler(p, 0.40, e * (E + 1.10), e) if n == 0 else None
    # Trucks half hidden behind the skirts, roof equipment, pantograph.
    for z in (-7.55, 0.0, 7.55):
        bogie(p, z, 0.33, 1.90, 0.95, 0.74, hidden=True)
    p.box((0, 0.62, 0), (2.36, 0.30, 2 * E), b=0, mat="metal_black", skip="+y")
    with p.fine(2):
        for z, w, l, h, m in ((-7.6, 1.70, 2.6, 0.30, "metal_white"), (-4.2, 1.55, 2.2, 0.24, "metal_grey"), (7.6, 1.70, 2.6, 0.30, "metal_white"), (4.9, 1.55, 1.8, 0.24, "metal_grey")):
            p.box((0, 3.30 + h / 2, z), (w, h, l), b=0.04, mat=m, top=(0.92, 0.96), skip="-y")
            with p.fine():
                for d in (-0.55, 0.55):
                    if l > 2.5:
                        p.cyl((0, 3.30 + h, z + d), (0, 3.32 + h, z + d), 0.34, seg=14, mat="plastic_black", bevel=0.01)
        pantograph(p, -2.75, 3.34, 0.50)
    p.col((0, 1.70, 0), (2.56, 3.20, 21.4), "metal")


# ---------------------------------------------------------------- commuter coach

COACH = section([(1.40, 0.62), (1.470, 0.78), (1.500, 1.20), (1.505, 1.62), (1.505, 2.12), (1.505, 2.95), (1.500, 3.90), (1.450, 4.12)],
                [(1.450, 4.12), (1.30, 4.36), (1.02, 4.54), (0.55, 4.65), (0, 4.68)])


def _coach_inside(p, S, A0, A1, clear, ends):
    """Both decks of the coach. The upper one reaches over the trucks at either end, the vestibules stay dark."""
    X, near = S["X"], p.lod == 0
    for lo, hi, a, b, holes in ((0.74, 2.34, A0 + 0.04, A1 - 0.04, [h for h in clear if h[3] < 2.4]), (2.50, 4.24, -10.3, 10.45, [h for h in clear if h[3] > 2.4] + ends)):
        for k in sides(p):
            wall(p, S, a, b, holes, "train_in_wall", inset=0.08, inner=True, lo=lo, hi=min(hi, 4.10), ys=(lo + 0.4,))
            if hi > 4.1:
                w = X(4.10) - 0.08
                p.quad((w, 4.10, a), (w, 4.10, b), (1.12, hi, b), (1.12, hi, a), mat="train_in_wall")
            m = int((b - a - 0.6) / 0.81)
            for i in range(m) if near else range(0, m, 2):
                seat(p, 0.30, 1.38, (a + b) / 2 + 0.81 * (i - (m - 1) / 2), -1 if i < m / 2 else 1, lo, top=1.08)
        w = 1.42
        sheet(p, (-w, lo, a), (-w, lo, b), (w, lo, a), 20 if near else 10, 6 if near else 4, "train_in_floor")
        ceiling(p, 1.12 if hi > 4.1 else w, hi, a, b, [(x - 0.1, x + 0.1, a + 0.3, b - 0.3) for x in (-0.62, 0.62)])
        for z, d in ((a, 1), (b, -1)):
            top = min(hi, 4.10)
            q = [(-w, lo, z), (w, lo, z), (w, top, z), (1.12, hi, z), (-1.12, hi, z), (-w, top, z)]
            p.add(q, [tuple(range(6)) if d > 0 else tuple(range(6))[::-1]], mat="train_in_wall")
            with p.fine(), p.at((0, 0, z + d * 0.004), ry=180 if d > 0 else 0):
                p.card((0, lo + 0.80, 0), 0.72, 1.56, mat="train_in_seat_grey")


@prop("train_commuter_car", lods=(32, 130, 700), ao=0.5, rays=32, dirt=0.6, note="bilevel coach with a cab at -Z, end doors at 1.30 m above the rail")
def train_commuter_car(p):
    n, S, X = p.lod, COACH, COACH["X"]
    Z0, Z1 = -12.80, 12.86
    A0, A1 = -8.35, 8.45                   # the two-level middle part hangs between the trucks
    doors = [(-11.75, -10.60), (10.65, 11.80)]
    DB, DT = 1.30, 3.36

    def paint(z, y):
        if 2.12 < y < 2.95:
            return "train_purple"
        return "metal_brushed"
    # Two rows of windows, one at each end on the middle level.
    pitch, m = 1.62, 10
    low, high = (1.16, 1.86), (3.06, 3.78)
    zs = [(A0 + A1) / 2 + pitch * (i - (m - 1) / 2) for i in range(m)]
    clear = [(z - 0.70, z + 0.70, *r) for r in (low, high) for z in zs]
    ends = [(z - 0.72, z + 0.72, 3.04, 3.66) for z in (-9.30, 9.45)]
    if n < 2:
        _coach_inside(p, S, A0, A1, clear, ends)
    for side in sides(p):
        wall(p, S, A0, A1, clear if n < 2 else [], paint)
        for a, b, d, h in ((Z0, A0, doors[0], ends[0]), (A1, Z1, doors[1], ends[1])):
            wall(p, S, a, b, [(*d, DB, DT), h] if n < 2 else [], paint, lo=1.12, ys=(DB, DT))
        # Yellow pinstripes edge the purple band.
        with p.fine(2):
            for y in (2.085, 2.985):
                glazing(p, S, (Z0, Z1, y - 0.022, y + 0.022), -0.004, "prop_paint_yellow", flat=True)
        for h in clear + ends if n < 2 else []:
            reveal(p, S, h, 0.08)
            glazing(p, S, h, 0.012, "glass_train", both=True, flat=True)
            with p.fine():
                frame(p, S, h, 0.035, 0.009, "rubber_black")
        for h in [(A0 + 0.2, A1 - 0.2, *low), (A0 + 0.2, A1 - 0.2, *high)] + ends if n == 2 else []:
            glazing(p, S, h, -0.010, "train_window_far", flat=True)
        for a, b in doors:
            h, in_ = (a, b, DB, DT), 0.07 if n == 0 else -0.008
            with p.fine():
                reveal(p, S, h, 0.075, "metal_grey")
            if n == 2:
                continue
            glazing(p, S, h, in_, "metal_brushed", flat=True)
            c = (a + b) / 2
            for u, v in ((a + 0.09, c - 0.07), (c + 0.07, b - 0.09)):
                glazing(p, S, (u, v, 2.02, 3.14), in_ - 0.005, "prop_glass_dark", flat=True)
            with p.fine():
                glazing(p, S, (c - 0.012, c + 0.012, DB, DT), in_ - 0.006, "rubber_black", flat=True)
                p.box((X(1.3) + 0.01, DB - 0.02, c), (0.12, 0.035, b - a), b=0, mat="prop_paint_yellow", skip="-y")
                for z in (a - 0.09, b + 0.09):
                    p.tube([(X(1.6), 1.45, z), (X(1.6) + 0.05, 1.50, z), (X(2.6) + 0.05, 2.70, z), (X(2.6), 2.75, z)], 0.016, seg=5, mat="metal_brushed", caps=False)
                # Steps for low platforms hang under the doorway.
                for i, y in enumerate((0.44, 0.74, 1.02)):
                    p.box((1.30 - 0.10 * i, y, c), (0.26, 0.03, 1.02), b=0, mat="metal_galvanized")
                for z in (c - 0.52, c + 0.52):
                    p.box((1.20, 0.75, z), (0.42, 0.66, 0.02), b=0, mat="metal_black")
        with p.fine():
            # Fluted steel below the lower windows and above the upper ones.
            for y in (0.86, 0.93, 1.00, 1.07, 3.90, 3.97, 4.04):
                p.box((X(y) + 0.003, y, (A0 + A1) / 2), (0.012, 0.022, A1 - A0 - 0.1), b=0, mat="metal_brushed", skip="-x-z+z")
            for y in (2.02,):
                p.box((X(y) + 0.003, y, (Z0 + Z1) / 2), (0.012, 0.022, Z1 - Z0 - 0.1), b=0, mat="metal_brushed", skip="-x-z+z")
            for z in (-6.5, 0.0, 6.5):
                p.box((X(2.6) + 0.004, 2.55, z), (0.02, 0.05, 0.10), b=0, mat="prop_lens_amber", skip="-x")
        # Shoulders where the body steps up over the trucks.
        for z, d in ((A0, -1), (A1, 1)):
            q = [(0, 0.62, z), (1.40, 0.62, z), (1.470, 0.78, z), (X(1.12), 1.12, z), (0, 1.12, z)]
            p.add(q, [(0, 1, 2, 3, 4) if d > 0 else (4, 3, 2, 1, 0)], mat="metal_black")
    roof(p, S, Z0, Z1, "metal_grey")
    # Ends. The section starts higher there.
    ends = dict(side=[(X(1.12), 1.12)] + [q for q in S["side"] if q[1] > 1.13], roof=S["roof"], X=X)
    flat = curve([(1.12, 0.16), (3.90, 0.16), (4.12, 0.15), (4.36, 0.11), (4.54, 0.07), (4.65, 0.02), (4.68, 0)])

    def front(y, u):
        if 2.12 < y < 2.95:
            return "train_purple"
        return "prop_paint_yellow" if y < 1.21 else "metal_brushed"
    end_cap(p, ends, Z0, flat, (0.16, 0.16), front, -1, 2, (3, 1, 1)[n])
    end_cap(p, ends, Z1, curve([(1.12, 0.05), (4.12, 0.05), (4.36, 0.04), (4.65, 0.01), (4.68, 0)]), (0.05, 0.05), lambda y, u: "metal_brushed", 1, 2, 1)
    zf, zr = Z0 - 0.162, Z1 + 0.052
    with p.fine(2):
        # Cab end: two screens, a centre door with its own window, lights and a plough.
        for k in (-1, 1):
            p.box((k * 0.92, 3.36, zf - 0.004), (0.74, 0.78, 0.03), b=0.008, mat="rubber_black", skip="+z")
            p.card((k * 0.92, 3.36, zf - 0.021), 0.66, 0.70, mat="prop_glass_dark")
            p.box((k * 0.94, 1.66, zf - 0.02), (0.42, 0.24, 0.05), b=0.02, mat="metal_black", skip="+z")
            p.box((k * 0.52, 2.35, zf - 0.07), (0.10, 2.30, 0.14), b=0.015, mat="rubber_black", skip="+z")
        p.card((0, 2.30, zf - 0.004), 0.86, 2.20, mat="metal_grey")
        p.card((0, 2.92, zf - 0.008), 0.56, 0.72, mat="prop_glass_dark")
        p.box((0, 0.66, zf - 0.10), (2.30, 0.62, 0.10), b=0.02, mat="prop_paint_yellow", rx=-14)
        p.card((0, 2.24, zr + 0.004), 0.86, 2.10, mat="metal_grey", face="+z")
        p.card((0, 2.74, zr + 0.008), 0.56, 0.72, mat="prop_glass_dark", face="+z")
        for k in (-1, 1):
            p.box((k * 0.52, 2.30, zr + 0.06), (0.10, 2.20, 0.12), b=0.015, mat="rubber_black", skip="-z")
            p.box((k * 1.22, 3.72, zr + 0.01), (0.10, 0.10, 0.03), b=0, mat="led_red", skip="-z")
    lamps(p, [(1.04, 1.66), (0.84, 1.66)], 0.075, "prop_headlight", zf - 0.048, bezel="chrome")
    lamps(p, [(0.13, 4.10)], 0.075, "prop_headlight", zf - 0.005, bezel="metal_black")
    with p.fine():
        for i in range(5):
            p.box((-0.92 + 0.46 * i, 0.66, zf - 0.155), (0.13, 0.60, 0.012), b=0, mat="metal_black", rx=-14, rz=24, skip="+z")
        p.text("1806", 0.13, (0.92, 2.52, zf - 0.006), mat="prop_sign_white", res=1)
        for k in (-1, 1):
            p.tube([(k * 0.60, 3.05, zf - 0.03), (k * 1.05, 3.42, zf - 0.035)], 0.008, seg=4, mat="plastic_black", caps=False)
            p.tube([(k * 1.36, 1.5, zf), (k * 1.36, 1.5, zf - 0.06), (k * 1.36, 2.05, zf - 0.06), (k * 1.36, 2.05, zf)], 0.012, seg=5, mat="metal_brushed", caps=False)
        for k in (-1, 1):
            p.text("1806", 0.14, (k * (X(2.5) + 0.004), 2.54, -9.4), ry=90 * k, mat="prop_sign_white", res=1)
            p.text("1806", 0.14, (k * (X(2.5) + 0.004), 2.54, 9.5), ry=90 * k, mat="prop_sign_white", res=1)
        for z in (-9.6, -4.6, 4.6, 9.6):
            p.box((0, 4.70, z), (0.90, 0.09, 1.50), b=0.02, mat="metal_grey", top=(0.85, 0.95), skip="-y")
    # Underneath.
    p.box((0, 0.60, (A0 + A1) / 2), (2.76, 0.10, A1 - A0), b=0, mat="metal_black", skip="+y")
    for a, b in ((Z0, A0), (A1, Z1)):
        p.box((0, 1.05, (a + b) / 2), (2.80, 0.16, b - a), b=0, mat="metal_black", skip="+y")
    for z in (-9.55, 9.65):
        bogie(p, z, 0.44, 2.30, 1.02, 1.00)
    for z, s in ((Z0 - 0.16, -1), (Z1, 1)):
        with p.fine(2):
            coupler(p, 0.80, z, s)
    p.col((0, 2.56, 0.0), (2.92, 4.06, 25.6), "metal")
