"""Dining halls and cafes: pizza oven, drink and coffee machines, serving counters, salad bar, tray return, booths, chairs, boards.

Guests stand at -Z. Words on machines and boards are plain and our own, there are no brands.
"""
import math

import numpy as np

from props_fixtures import till
from props_furniture import moulded
from props_gym import beam, far
from props_lib import arc, circle, prop, rrect, variant

BREAD, SAUCE, CHEESE, GREEN, RICE, BROWN, CARROT = ("prop_food_" + k for k in ("bread", "sauce", "cheese", "green", "rice", "brown", "carrot"))


def arch(w, top, spring, y0=0.0, n=8):
    """Outline of an opening from its left foot to its right one: straight sides up to spring, elliptic up to top."""
    return [(-w / 2, y0)] + [(-w / 2 * math.cos(math.pi * i / n), spring + (top - spring) * math.sin(math.pi * i / n)) for i in range(n + 1)] + [(w / 2, y0)]


def _ring(w, top, spring, wi, topi, springi, y0, n=8):
    """Arched frame as one outline: outer edge (square with round corners when spring is None), then back along the opening."""
    if spring is None:
        r = 0.05
        out = [(-w / 2, y0)] + [(-w / 2 + r - r * math.cos(a), top - r + r * math.sin(a)) for a in (0, 0.785, 1.571)] + [(w / 2 - r + r * math.sin(a), top - r + r * math.cos(a)) for a in (0, 0.785, 1.571)] + [(w / 2, y0)]
    else:
        out = arch(w, top, spring, y0, n)
    return out + arch(wi, topi, springi, y0, n)[::-1]


def dish(p, c, r=0.13, mat="prop_porcelain", h=0.022, seg=14):
    """Plate or, with a larger h, bowl."""
    p.lathe([(0, 0), (r * 0.62, 0), (r, h), (r * 0.985, h + 0.004), (r * 0.62, 0.007), (0, 0.007)] if p.lod == 0 else [(r * 0.62, 0), (r, h), (0, h)], seg=seg, mat=mat, c=c)


def plates(p, c, n, r=0.134, seg=(18, 12, 6)):
    """Pile of n clean plates."""
    x, y, z = c
    if p.lod:
        prof = [(r * 0.7, y), (r * 0.97, y + 0.02), (r * 0.97, y + 0.020 + (n - 1) * 0.024), (0, y + 0.020 + (n - 1) * 0.024)]
    else:
        prof = [(r * 0.6, y)] + [q for i in range(n) for q in ((r, y + 0.020 + i * 0.024), (r * 0.925, y + 0.024 + i * 0.024))] + [(r * 0.6, y + 0.020 + (n - 1) * 0.024), (0, y + 0.020 + (n - 1) * 0.024)]
    p.lathe(prof, seg=seg, mat="prop_porcelain", smooth=30, c=(x, 0, z), tol=0.001)


def cup(p, c, r=0.036, h=0.10, mat="prop_porcelain", seg=8):
    p.lathe([(r * 0.75, 0), (r, h), (r * 0.9, h), (r * 0.7, 0.03), (0, 0.03)] if p.lod == 0 else [(r * 0.75, 0), (r, h), (0, h)], seg=seg, mat=mat, c=c)


def pizza(p, c, r=0.16, cut=False):
    x, y, z = c
    p.cyl((x, y, z), (x, y + 0.014, z), r, seg=18, bevel=0.005 if p.lod == 0 else 0, mat=BREAD, caps=(False, True))
    p.cyl((x, y + 0.013, z), (x, y + 0.0165, z), r * 0.88, seg=16, mat=SAUCE, caps=(False, True))
    with p.fine():
        p.cyl((x, y + 0.016, z), (x, y + 0.019, z), r * 0.80, r * 0.76, seg=9, mat=CHEESE, caps=(False, True))
        for i in range(6):
            a = i * 1.05 + 0.3
            q = r * (0.52 if i % 2 else 0.34)
            p.cyl((x + q * math.cos(a), y + 0.018, z + q * math.sin(a)), (x + q * math.cos(a), y + 0.022, z + q * math.sin(a)), r * 0.13, seg=7, mat=SAUCE if i % 3 else GREEN, caps=(False, True))


# ---------------------------------------------------------------- kitchen

@prop("oven_pizza", lods=(12, 32, 90), dirt=0.45, note="round stone oven with a fire, mouth at -Z; socket light in the mouth")
def oven_pizza(p):
    T = "prop_tile_red"
    if p.lod == 2:
        p.cyl((0, 0, 0), (0, 1.0, 0), 0.75, seg=10, mat="metal_black", caps=(False, True))
        p.lathe([(0.74, 1.0), (0.72, 1.40), (0.46, 1.72), (0, 1.80)], seg=10, mat=T)
        p.cyl((0, 1.6, -0.26), (0, 2.10, -0.26), 0.09, seg=6, mat="metal_brushed")
        p.box((0, 1.22, -0.72), (0.84, 0.44, 0.28), b=0, mat="metal_brushed")
        return p.card((0, 1.19, -0.865), 0.58, 0.34, mat="prop_ember")
    A, ROUND, OPEN = dict(a0=120, a1=420), (36, 12), (30, 10)       # both have steps of 10 and 30 degrees
    # Drum with a store for the logs.
    p.lathe([(0.70, 0.0), (0.70, 0.09)], seg=ROUND, mat="plastic_black")
    p.lathe([(0.735, 0.09), (0.74, 0.10), (0.74, 0.94)], seg=ROUND, mat="metal_panel_dark")
    p.extrude(_ring(0.66, 0.80, 0.52, 0.54, 0.74, 0.50, 0.16), -0.80, -0.64, axis="z", mat="metal_brushed", bevel=0.004, tol=-1)
    p.extrude(arch(0.60, 0.77, 0.51, 0.15), -0.745, -0.70, axis="z", mat="prop_soil", caps=(True, False), tol=-1)
    with p.fine():
        rng = np.random.default_rng(4)
        for j, n in enumerate((4, 5, 4, 3)):
            for i in range(n):
                x, y, r = (i - (n - 1) / 2) * 0.118 + rng.uniform(-0.01, 0.01), 0.225 + j * 0.103, rng.uniform(0.046, 0.057)
                p.cyl((x, y, -0.70), (x, y, -0.775 + rng.uniform(-0.012, 0.012)), r, seg=7, mat="bark_brown", caps=(False, False))
                z = -0.773
                p.cyl((x, y, z + 0.01), (x, y, z - 0.004), r * 0.97, seg=7, mat="wood_oak", caps=(False, True))
    # Hearth.
    p.lathe([(0, 0.94), (0.79, 0.94), (0.80, 0.95), (0.80, 1.0), (0.79, 1.01), (0, 1.01)], seg=ROUND, mat="marble_light", tol=0.004)
    p.box((0, 0.975, -0.80), (0.98, 0.07, 0.26), b=0.008 if p.lod == 0 else 0, mat="marble_light")
    # Dome in two parts: the lower one leaves the mouth open.
    p.lathe([(0.735, 1.01), (0.74, 1.20), (0.725, 1.34), (0.70, 1.43)], seg=OPEN, mat=T, tol=0.02, **A)
    p.lathe([(0.70, 1.43), (0.63, 1.565), (0.52, 1.675), (0.36, 1.755), (0.18, 1.795), (0, 1.805)], seg=ROUND, mat=T, smooth=60, tol=0.02)
    p.lathe([(0.705, 1.415), (0.722, 1.418), (0.717, 1.447), (0.695, 1.450)], seg=ROUND, mat="metal_brushed", tol=0.001)
    p.extrude(_ring(0.86, 1.455, None, 0.60, 1.37, 1.14, 1.01), -0.87, -0.57, axis="z", mat="metal_brushed", bevel=0.008, tol=-1)
    # Inside.
    p.lathe([(0.67, 1.013), (0, 1.013)], seg=16, mat="brick_dark")
    p.box((0, 1.0135, -0.70), (0.60, 0.004, 0.36), b=0, mat="brick_dark", skip="-y")
    p.lathe([(0.655, 1.44), (0.66, 1.013)], seg=OPEN, mat="brick_dark", **A)
    p.lathe([(0, 1.70), (0.40, 1.63), (0.655, 1.40)], seg=16, mat="brick_dark")
    with p.at((-0.10, 0, 0.16)):
        p.sphere((0, 1.02, 0), 0.22, 10, 6, mat="prop_ember", squash=(1.2, 0.28, 1.0))
        for a, b in (((-0.26, 1.07, -0.10), (0.22, 1.09, 0.10)), ((-0.24, 1.08, 0.14), (0.26, 1.10, -0.08)), ((-0.06, 1.15, -0.17), (0.03, 1.13, 0.20))):
            p.cyl(a, b, 0.042, 0.036, seg=7, mat="bark_brown")
        for x, z, k in ((-0.02, 0.05, 1.15), (-0.14, 0.02, 0.80), (0.12, 0.02, 0.88), (0.04, -0.09, 0.55), (-0.08, -0.08, 0.50)):
            p.lathe([(0.03 * k, 1.08), (0.066 * k, 1.08 + 0.08 * k), (0.045 * k, 1.08 + 0.17 * k), (0, 1.08 + 0.34 * k)], seg=6, mat="prop_ember", c=(x, 0, z))
    pizza(p, (0.12, 1.016, -0.36), 0.15)
    with p.fine():
        pizza(p, (0.26, 1.010, -0.805), 0.105)
        for s in (-1, 1):
            p.cyl((s * 0.365, 1.36, -0.868), (s * 0.365, 1.36, -0.878), 0.014, seg=6, mat="chrome", caps=(False, True))
            p.cyl((s * 0.365, 1.08, -0.868), (s * 0.365, 1.08, -0.878), 0.014, seg=6, mat="chrome", caps=(False, True))
        p.cyl((0, 1.415, -0.868), (0, 1.415, -0.884), 0.026, seg=10, mat="paper_white", caps=(False, True))
    # Flue.
    p.cyl((0, 1.72, -0.26), (0, 2.10, -0.26), 0.085, seg=14, mat="metal_brushed", caps=(False, True))
    p.lathe([(0.15, 1.725), (0.15, 1.765), (0.095, 1.80)], seg=14, mat="metal_brushed", c=(0, 0, -0.26))
    p.col((0, 0.505, 0), (1.42, 1.01, 1.42), "concrete")
    p.col((0, 0.505, -0.79), (0.98, 1.01, 0.28), "concrete")
    p.col((0, 1.40, 0.02), (1.24, 0.80, 1.24), "concrete")
    p.col((0, 1.40, -0.72), (0.86, 0.12, 0.30), "metal")
    p.socket("light", (0, 1.22, -0.55))


DRINKS = ("prop_food_brown", "prop_paint_orange", "prop_paint_lime", None, "prop_vinyl_red", "prop_paint_yellow", "prop_paint_sky")


@prop("machine_drink", lods=(10, 28, 80), note="fountain with six drinks and an ice chute on its own cabinet")
def machine_drink(p):
    W, D = 0.80, 0.72
    if p.lod == 2:
        return far(p, ((0, 0.44, 0), (W, 0.88, D), "metal_brushed"), ((0, 1.25, 0.16), (0.76, 0.74, 0.40), "plastic_black"), ((0, 1.47, -0.10), (0.76, 0.32, 0.24), "plastic_red"))
    p.box((0, 0.05, 0.03), (W - 0.05, 0.10, D - 0.10), b=0, mat="plastic_black", skip="-y+y")
    p.box((0, 0.475, 0), (W, 0.75, D), b=0.005 if p.lod == 0 else 0, mat="metal_brushed", skip="-y")
    with p.fine():
        for s in (-1, 1):
            p.box((s * 0.196, 0.475, -D / 2 - 0.007), (0.375, 0.69, 0.014), b=0.003, mat="metal_brushed", skip="+z")
            p.box((s * 0.045, 0.64, -D / 2 - 0.024), (0.014, 0.20, 0.018), b=0.004, mat="plastic_black")
    p.box((0, 0.868, 0), (W + 0.02, 0.036, D + 0.02), b=0.006 if p.lod == 0 else 0, mat="granite_dark")
    p.box((0, 1.25, 0.16), (0.76, 0.73, 0.40), b=0.008 if p.lod == 0 else 0, mat="plastic_black", skip="-y")
    p.rbox((0, 1.475, -0.10), (0.76, 0.32, 0.26), 0.03, mat="plastic_black", skip="+z") if p.lod == 0 else p.box((0, 1.475, -0.10), (0.76, 0.32, 0.26), b=0, mat="plastic_black", skip="+z")
    p.card((0, 1.578, -0.2325), 0.68, 0.085, mat="metal_red")
    p.text("COLD DRINKS", 0.044, c=(0, 1.578, -0.2345), mat="plastic_white", res=1) if p.lod == 0 else None
    # Drip tray.
    p.box((0, 0.905, -0.20), (0.72, 0.04, 0.27), b=0.006 if p.lod == 0 else 0, mat="chrome", skip="-y")
    with p.fine():
        for i in range(17):
            p.box((-0.336 + i * 0.042, 0.927, -0.20), (0.022, 0.006, 0.235), b=0, mat="plastic_black", skip="-y")
    for i, m in enumerate(DRINKS):
        x = (i - 3) * 0.101
        if m is None:
            p.box((x, 1.285, -0.115), (0.085, 0.09, 0.13), b=0.01 if p.lod == 0 else 0, mat="chrome", skip="+y")
            p.card((x, 1.425, -0.2325), 0.085, 0.165, mat="screen_on")
            continue
        p.card((x, 1.425, -0.2325), 0.085, 0.165, mat=m)
        with p.fine():
            p.cyl((x, 1.445, -0.2325), (x, 1.445, -0.236), 0.026, seg=10, mat="plastic_white", caps=(False, True))
            p.cyl((x, 1.32, -0.155), (x, 1.265, -0.155), 0.017, 0.011, seg=8, mat="plastic_grey", caps=(False, True))
        p.box((x, 1.265, -0.115), (0.045, 0.09, 0.012), b=0.003 if p.lod == 0 else 0, mat="plastic_grey", rx=-12)
    for x, z in ((-0.26, 0.12), (-0.15, 0.18), (0.24, 0.14)):
        p.lathe([(0.033, 1.612), (0.045, 1.74), (0.047, 1.75), (0.040, 1.75), (0.036, 1.66), (0, 1.66)] if p.lod == 0 else [(0.033, 1.612), (0.046, 1.75), (0, 1.75)], seg=10, mat="paper_white", c=(x, 0, z))
    p.col((0, 0.445, 0), (W, 0.89, D), "metal")
    p.col((0, 1.26, 0.07), (0.76, 0.74, 0.60), "plastic")
    p.socket("light", (0, 1.30, -0.30), down=True)


@prop("coffee_machine_big", lods=(8, 24, 70), ground=True, note="two-group espresso machine for a counter, the barista at -Z; pivot at its feet")
def coffee_machine_big(p):
    W = 0.74
    if p.lod == 2:
        return far(p, ((0, 0.10, 0), (W, 0.10, 0.54), "chrome"), ((0, 0.36, 0.14), (W, 0.44, 0.27), "metal_red"), ((0, 0.52, -0.05), (W, 0.18, 0.46), "chrome"), ((0, 0.65, 0.05), (0.62, 0.07, 0.32), "prop_porcelain"))
    b = 0 if p.lod else 0.006
    with p.fine():
        for x in (-0.31, 0.31):
            for z in (-0.20, 0.20):
                p.cyl((x, 0, z), (x, 0.055, z), 0.022, 0.016, seg=8, mat="plastic_black", caps=(False, False))
    p.box((0, 0.095, 0), (W - 0.03, 0.09, 0.54), b=b, mat="chrome")
    p.box((0, 0.142, -0.135), (W - 0.09, 0.006, 0.235), b=0, mat="plastic_black", skip="-y")
    with p.fine():
        for i in range(15):
            p.box((-0.301 + i * 0.043, 0.1465, -0.135), (0.012, 0.005, 0.232), b=0, mat="chrome", skip="-y")
    p.box((0, 0.36, 0.145), (W - 0.03, 0.45, 0.25), b=b, mat="metal_brushed")
    side = [(0.285, 0.05), (0.285, 0.60), (0.24, 0.645), (-0.25, 0.645), (-0.295, 0.60), (-0.285, 0.475), (-0.02, 0.41), (0.02, 0.36), (0.03, 0.20), (-0.02, 0.145), (-0.285, 0.135), (-0.285, 0.05)]
    for s in (-1, 1):
        p.extrude(side, s * W / 2 - 0.012, s * W / 2 + 0.012, axis="x", mat="metal_red", bevel=0.004, tol=-1)
    p.box((0, 0.535, -0.02), (W - 0.03, 0.17, 0.51), b=b, mat="chrome")
    p.card((0, 0.545, -0.2765), 0.42, 0.075, mat="plastic_black")
    for s in (-1, 1):
        x = s * 0.155
        p.cyl((x, 0.455, -0.14), (x, 0.375, -0.14), 0.042, 0.038, seg=12, mat="chrome", caps=(False, True))
        p.cyl((x, 0.372, -0.14), (x, 0.335, -0.14), 0.036, 0.026, seg=10, mat="metal_brushed", caps=(False, True))
        p.tube([(x, 0.356, -0.17), (x, 0.345, -0.335)], 0.014, 7, mat="plastic_black")
        with p.fine():
            for i in range(3):
                p.cyl((x - 0.03 + 0.03 * i, 0.545, -0.2765), (x - 0.03 + 0.03 * i, 0.545, -0.281), 0.010, seg=8, mat=("prop_led_green", "plastic_white", "plastic_white")[i], caps=(False, True))
            p.tube([(s * 0.315, 0.52, -0.255), (s * 0.315, 0.47, -0.30), (s * 0.312, 0.20, -0.275)], 0.006, 5, bend=0.03, n=2, mat="chrome")
            p.cyl((s * 0.295, 0.555, -0.275), (s * 0.295, 0.555, -0.315), 0.022, seg=9, mat="plastic_black", caps=(False, True))
    with p.fine():
        for x, r in ((0.0, 0.030),):
            p.cyl((x, 0.545, -0.276), (x, 0.545, -0.288), r, seg=14, mat="chrome", caps=(False, True))
            p.cyl((x, 0.545, -0.287), (x, 0.545, -0.289), r * 0.82, seg=14, mat="paper_white", caps=(False, True))
            p.box((x + 0.006, 0.552, -0.2895), (0.022, 0.003, 0.002), b=0, mat="plastic_red", rz=40)
        cup(p, (0.155, 0.148, -0.14), 0.034, 0.065)
    # Warm cups on top inside a rail.
    rail = [(-0.33, 0.70, -0.23), (-0.33, 0.70, 0.24), (0.33, 0.70, 0.24), (0.33, 0.70, -0.23)]
    p.tube(rail, 0.006, 5, bend=0.03, n=2, mat="chrome", closed=True) if p.lod == 0 else None
    with p.fine():
        for x, y, z in rail:
            p.cyl((x * 0.985, 0.62, z * 0.98), (x * 0.985, 0.70, z * 0.98), 0.005, seg=5, mat="chrome", caps=(False, False))
        for i in range(6):
            for j in range(3):
                if (i * 5 + j * 3) % 7:
                    cup(p, (-0.265 + i * 0.106, 0.622, -0.14 + j * 0.135), 0.042, 0.062, seg=7)
                    if (i + j) % 3 == 0:
                        cup(p, (-0.265 + i * 0.106, 0.672, -0.14 + j * 0.135), 0.042, 0.062, seg=7)
    if p.lod == 1:
        for i in range(9):
            x, z = -0.265 + (i % 5) * 0.133 + (i // 5) * 0.06, -0.10 + (i // 5) * 0.20
            p.cyl((x, 0.622, z), (x, 0.69, z), 0.036, 0.046, seg=6, mat="prop_porcelain", caps=(False, True))
    p.col((0, 0.34, 0), (W, 0.68, 0.54), "metal")


@prop("tray_return", lods=(12, 34, 90), note="window with a moving belt for used trays, back to a wall; socket light above the belt")
def tray_return(p):
    W, H, D, F = 2.40, 2.20, 0.90, -0.45
    if p.lod == 2:
        return far(p, ((0, 0.45, 0), (W, 0.90, D), "metal_brushed"), ((0, 1.81, 0), (W, 0.78, D), "metal_white"), ((0, 1.16, 0.38), (W, 0.52, 0.12), "plastic_black"),
                   ((-1.14, 1.16, 0), (0.12, 0.52, D), "metal_brushed"), ((1.14, 1.16, 0), (0.12, 0.52, D), "metal_brushed"), ((0, 1.81, F - 0.004), (W - 0.2, 0.30, 0.01), "metal_red"))
    b = 0 if p.lod else 0.005
    p.box((0, 0.06, 0.03), (W - 0.04, 0.12, D - 0.06), b=0, mat="plastic_black", skip="-y+y+z")
    p.box((0, 0.505, 0), (W, 0.77, D), b=b, mat="metal_brushed", skip="-y+z")
    with p.fine():
        for i in range(4):
            p.box(((i - 1.5) * 0.595, 0.47, F - 0.006), (0.58, 0.62, 0.012), b=0.003, mat="metal_brushed", skip="+z")
    for s in (-1, 1):
        p.box((s * 1.13, 1.16, 0), (0.14, 0.54, D), b=b, mat="metal_brushed", skip="-y+y+z")
    p.box((0, 1.81, 0), (W, 0.78, D), b=b, mat="metal_white", skip="+z")
    p.card((0, 1.80, F - 0.004), W - 0.16, 0.34, mat="metal_red")
    if p.lod == 0:
        p.text("TRAY RETURN", 0.15, c=(0, 1.835, F - 0.007), mat="plastic_white", res=1)
        p.text("PLATES   CUPS   CUTLERY", 0.045, c=(0, 1.70, F - 0.007), mat="plastic_white", res=1)
    else:
        p.card((0, 1.835, F - 0.007), 1.15, 0.05, mat="plastic_white")
    # Belt and what lies on it.
    p.box((0, 0.902, 0.0), (2.12, 0.022, 0.62), b=b, mat="rubber_black", skip="-y")
    for z in (-0.335, 0.335):
        p.box((0, 0.905, z), (2.12, 0.04, 0.035), b=b, mat="chrome", skip="-y")
    p.card((0, 1.16, 0.40), 2.12, 0.54, mat="plastic_black")
    p.box((0, 1.418, -0.05), (1.7, 0.012, 0.10), b=0, mat="light_panel", skip="+y")
    with p.fine():
        for s in (-1, 1):
            for i in range(5):
                p.box((s * 1.045, 1.18, -0.24 + i * 0.12), (0.006, 0.48, 0.112), b=0, mat="prop_net_dark", rz=s * 3)
    p.tube([(-1.10, 0.86, F - 0.055), (1.10, 0.86, F - 0.055)], 0.016, 8, mat="chrome")
    for x, ry, k in ((-0.74, 4, 0), (-0.04, -7, 1), (0.68, 3, 2)):
        with p.at((x, 0.914, -0.02), ry=ry):
            tray(p, k)
    p.col((0, 0.455, 0), (W, 0.91, D), "metal")
    p.col((0, 1.81, 0), (W, 0.78, D), "metal")
    p.col((0, 1.16, 0.36), (W, 0.54, 0.18), "metal")
    for s in (-1, 1):
        p.col((s * 1.13, 1.16, 0), (0.14, 0.54, D), "metal")
    p.socket("light", (0, 1.39, -0.10), down=True)


def tray(p, k=0, mat="plastic_red"):
    """Tray with used dishes in three arrangements, 0.44 x 0.34 m, its underside at y = 0."""
    if p.lod == 0:
        p.rbox((0, 0.009, 0), (0.44, 0.018, 0.34), 0.008, mat=mat, skip="-y")
        p.box((0, 0.0185, 0), (0.40, 0.002, 0.30), b=0, mat="prop_paint_crimson", skip="-y")
    else:
        p.box((0, 0.009, 0), (0.44, 0.018, 0.34), b=0, mat=mat, skip="-y")
    dish(p, (-0.06 if k != 1 else 0.07, 0.019, 0.02), 0.125)
    if k != 2:
        cup(p, (0.16 if k == 0 else -0.15, 0.019, 0.09), 0.038, 0.11, mat="prop_paint_sky" if k == 0 else "paper_white")
    with p.fine():
        if k == 0:
            p.rbox((-0.04, 0.034, 0.03), (0.07, 0.022, 0.05), 0.010, mat=BREAD, ry=30)
        elif k == 1:
            dish(p, (-0.13, 0.019, -0.07), 0.075, h=0.05)
        else:
            dish(p, (-0.05, 0.026, 0.02), 0.12)
            cup(p, (0.155, 0.019, -0.06), 0.038, 0.11, mat="plastic_red")
        for i in range(2):
            p.box((0.15 + 0.02 * i, 0.0215, -0.02 if k == 0 else 0.06), (0.010, 0.003, 0.17), b=0, mat="chrome", ry=8 * i + 4, skip="-y")
        p.box((0.05, 0.024, -0.115), (0.11, 0.008, 0.07), b=0, mat="paper_white", ry=20, skip="-y")


# ---------------------------------------------------------------- seats and tables

@prop("chair_shell", lods=(8, 26, 70), note="wide moulded bucket seat on chromed legs")
def chair_shell(p):
    prof = [(-0.245, 0.425), (-0.18, 0.452), (-0.02, 0.430), (0.10, 0.432), (0.175, 0.485), (0.215, 0.60), (0.262, 0.80)]
    if p.lod == 2:
        p.box((0, 0.44, -0.03), (0.44, 0.03, 0.40), b=0, mat="plastic_red")
        p.box((0, 0.62, 0.215), (0.42, 0.34, 0.03), b=0, mat="plastic_red", rx=12)
        for s in (-1, 1):
            p.quad((s * 0.14, 0.43, 0.02), (s * 0.23, 0, -0.22), (s * 0.23, 0, -0.20), (s * 0.14, 0.43, 0.04), mat="metal_grey")
            p.quad((s * 0.14, 0.43, 0.04), (s * 0.23, 0, 0.20), (s * 0.23, 0, 0.22), (s * 0.14, 0.43, 0.06), mat="metal_grey")
        return
    moulded(p, prof, lambda t: 0.45 + 0.07 * math.sin(math.pi * min(1, t * 1.15)) - 0.02 * t, dish=0.030, nu=8 if p.lod == 0 else 12, nv=14 if p.lod == 0 else 18, mat="plastic_red", ends=0.16,
            curl=lambda t: 0.055 * min(1, max(0, (1.0 - t) / 0.35)) ** 0.7)
    for s in (-1, 1):
        p.tube([(s * 0.225, 0.0, -0.225), (s * 0.15, 0.405, -0.13), (s * 0.15, 0.405, 0.10), (s * 0.225, 0.0, 0.235)], 0.0095, 6, bend=0.05, n=2, mat="chrome")
        with p.fine():
            p.tube([(s * 0.195, 0.165, -0.187), (0, 0.27, 0.0), (-s * 0.195, 0.165, 0.187)], 0.005, 4, mat="chrome", caps=False)
            for z in (-0.225, 0.235):
                p.cyl((s * 0.225, 0, z), (s * 0.225, 0.016, z), 0.014, seg=6, mat="plastic_black", caps=(False, True))
    p.col((0, 0.22, 0.0), (0.38, 0.44, 0.36), "plastic")
    p.col((0, 0.62, 0.215), (0.38, 0.36, 0.06), "plastic")


for _k, _m in (("white", "plastic_white"), ("yellow", "prop_paint_yellow"), ("orange", "prop_orange_plastic"), ("green", "prop_paint_lime"), ("black", "plastic_black")):
    variant("chair_shell_" + _k, "chair_shell", {"plastic_red": _m})
variant("stool_bar_red", "stool_bar", {"wood_oak": "prop_vinyl_red"})


@prop("table_high", lods=(10, 30, 80), note="round table to stand at")
def table_high(p):
    H, seg = 1.07, 28 if p.lod == 0 else 14 if p.lod == 1 else 8
    p.cyl((0, H - 0.032, 0), (0, H, 0), 0.375, seg=seg, bevel=0.005 if p.lod == 0 else 0, mat="prop_laminate_white", caps=(p.lod < 2, True))
    if p.lod == 0:
        p.lathe([(0.352, H - 0.034), (0.376, H - 0.030), (0.3775, H - 0.016), (0.376, H - 0.004)], seg=seg, mat="plastic_black")
        p.lathe([(0.225, 0), (0.225, 0.010), (0.21, 0.018), (0.06, 0.032), (0.038, 0.06), (0.034, 0.10), (0.034, H - 0.05), (0.12, H - 0.034)], seg=18, mat="metal_black")
    else:
        p.lathe([(0.225, 0), (0.225, 0.015), (0.036, 0.04), (0.034, H - 0.034)], seg=8 if p.lod == 1 else 5, mat="metal_black", tol=0.002)
    p.col((0, H - 0.02, 0), (0.62, 0.04, 0.62), "wood")
    p.col((0, 0.52, 0), (0.10, 1.0, 0.10), "metal")


@prop("register_top", lods=(9, 30, 70), note="till with a card reader and a receipt printer for a counter that is there already; pivot at the counter top")
def register_top(p):
    if p.lod == 2:
        return far(p, ((-0.05, 0.19, 0.04), (0.37, 0.30, 0.08), "plastic_black"), ((-0.27, 0.055, 0.12), (0.13, 0.11, 0.16), "plastic_white"))
    till(p, 0.0)
    p.col((-0.05, 0.18, 0.05), (0.40, 0.36, 0.16), "plastic")


# ---------------------------------------------------------------- food counters

def heap(p, c, w, d, h, mat, seed, bits=None, n=9, size=0.032):
    """Food in a pan: an uneven pile, with pieces of a second kind on it."""
    rng = np.random.default_rng(seed)
    nu, nv = (6, 5) if p.lod == 0 else (3, 3)
    R = rng.uniform(0.35, 1.0, (7, 7))
    x, y, z = c

    def f(u, v):
        e = min(u, 1 - u, v, 1 - v)
        return (x + (u - 0.5) * w, y + h * (0.25 if e < 1e-6 else R[int(round(u * 6)), int(round(v * 5))]), z + (0.5 - v) * d)
    if p.lod == 0:
        p.shell(f, nu, nv, 0, mat=mat, smooth=80)
        for i in range(n if bits else 0):
            q = (x + rng.uniform(-0.38, 0.38) * w, y + h * 0.80, z + rng.uniform(-0.38, 0.38) * d)
            p.box(q, (size * rng.uniform(0.8, 1.3), size * 0.5, size * rng.uniform(0.6, 1.1)), b=0, mat=bits, ry=rng.uniform(0, 180), rx=rng.uniform(-25, 25), skip="-y")
    else:
        p.box((x, y + h * 0.3, z), (w, h * 0.6, d), b=0, mat=mat, skip="-y")


def pan(p, x, z, w, d, y, *food):
    """Steel pan let into a counter whose top is at y, filled with food."""
    with p.fine():
        for s in (-1, 1):
            p.box((x + s * (w / 2 - 0.008), y + 0.006, z), (0.016, 0.012, d), b=0, mat="chrome", skip="-y")
            p.box((x, y + 0.006, z + s * (d / 2 - 0.008)), (w - 0.032, 0.012, 0.016), b=0, mat="chrome", skip="-y")
    heap(p, (x, y + 0.001, z), w - 0.03, d - 0.03, 0.045, *food)


def rails(p, w, y, z, n=3, step=0.065, s=-1):
    """Tubes along a counter on which guests push their trays."""
    for i in range(n):
        p.tube([(-w / 2 + 0.03, y, z + s * step * i), (w / 2 - 0.03, y, z + s * step * i)], 0.011, 6, mat="chrome", caps=p.lod == 0)
    with p.fine():
        for x in (-w * 0.36, 0, w * 0.36):
            p.box((x, y - 0.024, z + s * step * (n - 1) / 2), (0.022, 0.028, step * n + 0.03), b=0.004, mat="metal_brushed")


def pane(p, tl, bl, br, tr):
    """Glass seen from both sides."""
    p.quad(tl, bl, br, tr, mat="glass_clear")
    k = [(q[0], q[1], q[2] + 0.003) for q in (tr, br, bl, tl)]
    p.quad(*k, mat="glass_clear")


@prop("counter_serving", lods=(11, 32, 90), note="hot counter with four pans, heat lamps and a tray rail, repeats every 2.40 m; guests at -Z")
def counter_serving(p):
    W, H, zf, zb = 2.40, 0.92, -0.29, 0.475
    D, zc = zb - zf, (zb + zf) / 2
    food = ((BREAD, 3, SAUCE, 7, 0.05), (GREEN, 5, CHEESE, 6), (RICE, 8, CARROT, 12, 0.022), (SAUCE, 11, RICE, 6, 0.045))
    if p.lod == 2:
        far(p, ((0, H / 2, zc), (W, H, D), "tile_subway"), ((0, H + 0.02, 0.10), (W - 0.2, 0.03, 0.50), BREAD), ((0, 0.86, -0.38), (W, 0.03, 0.17), "chrome"))
        return p.box((0, 1.27, -0.10), (W, 0.34, 0.02), b=0, mat="glass_clear", rx=-14)
    b = 0 if p.lod else 0.005
    p.box((0, 0.05, zc + 0.03), (W, 0.10, D - 0.06), b=0, mat="plastic_black", skip="-y+y+x-x")
    p.box((0, 0.485, zc), (W, 0.77, D), b=0, mat="tile_subway", skip="+y-y")
    p.box((0, 0.895, zc - 0.01), (W, 0.05, D + 0.04), b=b, mat="granite_dark")
    p.box((0, 0.905, zf - 0.034), (W, 0.022, 0.012), b=0, mat="metal_brushed", skip="+z")
    rails(p, W, 0.86, zf - 0.055)
    for i, f in enumerate(food):
        pan(p, (i - 1.5) * 0.57, 0.12, 0.50, 0.46, H, *f)
    # Guard: posts, a shelf on top and a sloping pane towards the guests.
    for x in (-1.17, 0, 1.17):
        p.tube([(x, H, 0.16), (x, 1.435, 0.16), (x, 1.435, -0.13)], 0.013, 6, bend=0.05, n=2, mat="chrome")
    p.box((0, 1.445, 0.03), (W - 0.02, 0.010, 0.36), b=0, mat="glass_clear")
    pane(p, (W / 2 - 0.01, 1.437, -0.145), (W / 2 - 0.01, 1.12, -0.235), (-W / 2 + 0.01, 1.12, -0.235), (-W / 2 + 0.01, 1.437, -0.145))
    p.box((0, 1.405, 0.13), (W - 0.06, 0.05, 0.075), b=b, mat="metal_brushed")
    p.box((0, 1.378, 0.13), (W - 0.20, 0.008, 0.045), b=0, mat="light_warm", skip="+y")
    with p.fine():
        for i in range(4):
            x = (i - 1.5) * 0.57
            p.lathe([(0.075, 1.255), (0.068, 1.29), (0.028, 1.325), (0.016, 1.38)], seg=12, mat="brass", c=(x, 0, 0.13))
            p.cyl((x, 1.262, 0.13), (x, 1.258, 0.13), 0.066, seg=10, mat="light_warm", caps=(False, True))
            p.box((x, 1.155, -0.236), (0.12, 0.055, 0.003), b=0, mat="paper_white", rx=-16)
            p.box((x, 1.160, -0.239), (0.08, 0.010, 0.002), b=0, mat="plastic_black", rx=-16)
            p.box((x + 0.17, 0.985, 0.18), (0.014, 0.006, 0.26), b=0, mat="chrome", rx=24, ry=12)
    p.col((0, H / 2, zc), (W, H, D), "tile")
    p.col((0, 0.86, -0.41), (W, 0.05, 0.18), "metal")
    p.col((0, 1.27, 0.0), (W, 0.36, 0.30), "glass")
    p.socket("light", (0, 1.24, 0.10), down=True)


@prop("bar_salad", lods=(11, 32, 90), note="island with ten cold pans, guests on both long sides")
def bar_salad(p):
    W, D, H = 2.60, 0.80, 0.90
    food = ((GREEN, 21, None), (CARROT, 22, None), (SAUCE, 23, GREEN, 5, 0.03), (CHEESE, 24, None), (GREEN, 25, "prop_porcelain", 12, 0.02),
            (RICE, 26, CARROT, 10, 0.02), (GREEN, 27, SAUCE, 9, 0.034), (BREAD, 28, BREAD, 12, 0.03), (BROWN, 29, RICE, 8, 0.02), (CHEESE, 30, GREEN, 8, 0.02))
    if p.lod == 2:
        far(p, ((0, H / 2, 0), (W, H, D), "wood_oak"), ((0, H + 0.02, 0), (W - 0.3, 0.03, 0.62), GREEN), ((0, 0.84, 0), (W, 0.03, 1.33), "chrome"), ((0, 1.42, 0), (W - 0.1, 0.05, 0.30), "metal_brushed"))
        return
    b = 0 if p.lod else 0.005
    p.box((0, 0.05, 0), (W - 0.12, 0.10, D - 0.12), b=0, mat="plastic_black", skip="-y+y")
    p.box((0, 0.47, 0), (W - 0.02, 0.75, D - 0.02), b=b, mat="wood_oak", skip="+y", grain=0)
    with p.fine():
        for s in (-1, 1):
            for i in range(3):
                p.box(((i - 1) * 0.85, 0.47, s * (D / 2 - 0.006)), (0.82, 0.66, 0.014), b=0.003, mat="prop_paint_lime", skip="+z" if s < 0 else "-z")
    if p.lod == 1:
        for s, f in ((-1, "-z"), (1, "+z")):
            p.card((0, 0.47, s * (D / 2 - 0.006)), 2.5, 0.66, mat="prop_paint_lime", face=f)
    p.box((0, 0.87, 0), (W, 0.055, D + 0.04), b=b, mat="metal_brushed")
    p.box((0, 0.899, 0), (W - 0.12, 0.006, D - 0.10), b=0, mat="ice_frost", skip="-y")
    for i, f in enumerate(food):
        pan(p, (i % 5 - 2) * 0.485, -0.165 if i < 5 else 0.165, 0.45, 0.31, 0.902, *f)
    for s in (-1, 1):
        rails(p, W, 0.84, s * (D / 2 + 0.075), s=s, step=0.075)
    # Guard on both sides under a lit canopy.
    for x in (-1.24, 1.24):
        p.tube([(x, 0.89, 0), (x, 1.40, 0)], 0.018, 8, mat="chrome", caps=False)
        with p.fine():
            p.tube([(x, 1.12, -0.36), (x, 1.40, -0.13), (x, 1.40, 0.13), (x, 1.12, 0.36)], 0.009, 5, bend=0.03, n=2, mat="chrome")
    p.box((0, 1.42, 0), (W - 0.04, 0.05, 0.28), b=b, mat="metal_brushed")
    p.box((0, 1.394, 0), (W - 0.30, 0.008, 0.12), b=0, mat="light_panel", skip="+y")
    x = W / 2 - 0.05
    pane(p, (x, 1.40, -0.145), (x, 1.12, -0.375), (-x, 1.12, -0.375), (-x, 1.40, -0.145))
    pane(p, (x, 1.40, 0.142), (x, 1.12, 0.372), (-x, 1.12, 0.372), (-x, 1.40, 0.142))
    with p.fine():
        for x in (-1.16, 1.16):
            plates(p, (x, 1.446, 0), 7, 0.115, 14)
    p.col((0, 0.45, 0), (W, 0.90, D + 0.02), "wood")
    for s in (-1, 1):
        p.col((0, 0.84, s * 0.55), (W, 0.05, 0.22), "metal")
        p.col((0, 1.26, s * 0.24), (W - 0.06, 0.30, 0.20), "glass")
    p.col((0, 1.42, 0), (W - 0.04, 0.06, 0.28), "metal")
    p.socket("light", (0, 1.36, 0), down=True)


@prop("soup_wells", lods=(9, 28, 70), note="three soup kettles in a steel block for a counter that is there already; pivot at the counter top")
def soup_wells(p):
    b = 0 if p.lod else 0.006
    p.box((0, 0.10, 0), (0.96, 0.20, 0.38), b=b, mat="metal_brushed", skip="-y")
    for i, m in enumerate((SAUCE, CARROT, GREEN)):
        x = (i - 1) * 0.31
        if p.lod == 2:
            p.box((x, 0.225, 0), (0.24, 0.05, 0.24), b=0, mat="metal_black", skip="-y")
            continue
        p.lathe([(0.138, 0.20), (0.140, 0.215), (0.122, 0.217), (0.120, 0.19)], seg=18, mat="chrome", c=(x, 0, 0), tol=0.004)
        p.cyl((x, 0.195, 0), (x, 0.200, 0), 0.121, seg=14, mat=m, caps=(False, True))
        # Half of each lid is folded back.
        with p.at((x, 0.218, 0.02), rx=0):
            p.lathe([(0.132, 0), (0.10, 0.03), (0, 0.042)], seg=14, mat="metal_black", a0=180, a1=360)
        with p.fine():
            p.tube([(x + 0.03, 0.205, -0.03), (x + 0.05, 0.33, -0.12), (x + 0.05, 0.31, -0.15)], 0.006, 5, bend=0.02, n=2, mat="chrome")
            p.card((x, 0.105, -0.192), 0.17, 0.06, mat="paper_white")
            p.box((x - 0.02, 0.115, -0.1935), (0.09, 0.010, 0.002), b=0, mat="plastic_black", skip="+z")
    p.col((0, 0.12, 0), (0.96, 0.24, 0.38), "metal")


# ---------------------------------------------------------------- booth, boards, screens

@prop("booth", lods=(11, 32, 90), note="two padded benches along X that face each other over a table, repeats every 1.25 m in X")
def booth(p):
    W, M = 1.25, "prop_vinyl_red"
    if p.lod == 2:
        for s in (-1, 1):
            far(p, ((0, 0.235, s * 0.67), (W, 0.47, 0.50), M), ((0, 0.80, s * 0.89), (W, 0.68, 0.12), M))
        return far(p, ((0, 0.725, 0), (1.14, 0.04, 0.62), "wood_oak"), ((0, 0.35, 0), (0.08, 0.70, 0.08), "metal_black"))
    for s in (-1, 1):
        p.box((0, 0.17, s * 0.68), (W, 0.34, 0.44), b=0, mat="wood_dark", skip="-y+y")
        p.box((0, 0.60, s * 0.915), (W, 1.08, 0.07), b=0, mat="wood_panel_walnut", skip="-y+y")
        p.box((0, 1.135, s * 0.895), (W, 0.03, 0.115), b=0.006 if p.lod == 0 else 0, mat="wood_dark")
        n = 5 if p.lod == 0 else 1
        if p.lod == 0:
            p.rbox((0, 0.405, s * 0.66), (W - 0.004, 0.13, 0.50), 0.04, n=1, crown=0.012, sub=(1, 0, 1), mat=M)
        else:
            p.box((0, 0.405, s * 0.66), (W - 0.004, 0.13, 0.50), b=0, mat=M)
        for i in range(n):
            w = W / n
            c = (-W / 2 + w * (i + 0.5), 0.79, s * 0.872)
            if p.lod == 0:
                p.rbox(c, (w - 0.003, 0.66, 0.10), 0.028, n=1, mat=M, rx=-s * 5, skip="+z" if s > 0 else "-z")
            else:
                p.box(c, (w, 0.66, 0.10), b=0, mat=M, rx=-s * 5, skip="+z" if s > 0 else "-z")
    p.box((0, 0.728, 0), (1.14, 0.034, 0.62), b=0.005 if p.lod == 0 else 0, mat="wood_oak", grain=0)
    p.cyl((0, 0.02, 0), (0, 0.712, 0), 0.038, seg=12, mat="metal_black", caps=(False, False))
    p.box((0, 0.012, 0), (0.62, 0.024, 0.40), b=0.006 if p.lod == 0 else 0, mat="metal_black", skip="-y")
    with p.fine():
        p.box((0, 0.700, 0), (0.62, 0.022, 0.40), b=0.004, mat="metal_black", skip="+y")
        p.box((0.45, 0.805, 0), (0.09, 0.12, 0.13), b=0.008, mat="chrome", skip="-y")
        p.box((0.45, 0.868, 0), (0.05, 0.02, 0.11), b=0, mat="paper_white", skip="-y")
        for z, m in ((-0.10, "paper_white"), (0.10, "plastic_black")):
            p.lathe([(0.018, 0.745), (0.021, 0.80), (0.017, 0.812)], seg=8, mat=m, c=(0.46, 0, z))
            p.lathe([(0.018, 0.812), (0.017, 0.828), (0, 0.834)], seg=8, mat="chrome", c=(0.46, 0, z))
    for s in (-1, 1):
        p.col((0, 0.235, s * 0.68), (W, 0.47, 0.50), "fabric")
        p.col((0, 0.80, s * 0.90), (W, 0.68, 0.10), "fabric")
    p.col((0, 0.725, 0), (1.14, 0.04, 0.62), "wood")
    p.col((0, 0.36, 0), (0.12, 0.68, 0.12), "metal")


MENU = (("GRILL", (("Burger", "7.50"), ("Veggie melt", "6.75"), ("Hot dog", "4.25"))),
        ("PASTA", (("Tomato basil", "8.00"), ("Mac and cheese", "7.25"), ("Pesto", "8.25"))),
        ("SWEETS", (("Waffle", "4.50"), ("Apple pie", "3.75"), ("Cookie", "1.95"))))


@prop("menu_board", lods=(9, 26, 80), ao=0.1, ground=False, dirt=0.05, note="hangs from y = 0, readable from -Z")
def menu_board(p):
    W, H, T = 1.80, 0.55, 0.05
    p.box((0, -H / 2, 0), (W, H, T), b=0.006 if p.lod == 0 else 0, mat="metal_black")
    if p.lod == 2:
        return p.card((0, -0.10, -T / 2 - 0.003), W - 0.12, 0.09, mat="metal_red")
    for i, (t, rows) in enumerate(MENU):
        x = (1 - i) * 0.585
        p.card((x, -H / 2, -T / 2 - 0.002), 0.565, H - 0.05, mat="prop_banner_black")
        p.card((x, -0.095, -T / 2 - 0.003), 0.565, 0.10, mat="metal_red")
        if p.lod == 0:
            p.text(t, 0.062, c=(x, -0.095, -T / 2 - 0.005), mat="plastic_white", res=1)
        for j, (a, b) in enumerate(rows):
            y = -0.215 - j * 0.105
            if p.lod == 0:
                p.text(a, 0.042, c=(x + 0.255, y, -T / 2 - 0.004), mat="plastic_white", res=1, align="LEFT")
                p.text(b, 0.042, c=(x - 0.255, y, -T / 2 - 0.004), mat=CHEESE, res=1, align="RIGHT")
            else:
                p.card((x + 0.12, y, -T / 2 - 0.004), 0.26, 0.020, mat="plastic_white")
                p.card((x - 0.21, y, -T / 2 - 0.004), 0.08, 0.020, mat=CHEESE)
    p.col((0, -H / 2, 0), (W, H, T), "metal")


@prop("hood_steel", lods=(12, 34, 90), ground=False, ao=0.5, dirt=0.25, note="kitchen hood under a ceiling at y = 0, 0.75 m deep; socket light down")
def hood_steel(p):
    W = 2.40
    out = [(-0.60, -0.75), (-0.60, -0.60), (-0.18, 0.0), (0.60, 0.0), (0.60, -0.75)]
    if p.lod == 2:
        return p.extrude(out, -W / 2, W / 2, axis="x", mat="metal_brushed", tol=-1)
    ring = out + [(0.575, -0.75), (0.575, -0.06), (-0.165, -0.06), (-0.575, -0.615), (-0.575, -0.75)]
    p.extrude(ring, -W / 2 + 0.02, W / 2 - 0.02, axis="x", mat="metal_brushed", caps=(False, False), tol=-1)
    for s in (-1, 1):
        p.extrude(out, s * (W / 2 - 0.01) - 0.01, s * (W / 2 - 0.01) + 0.01, axis="x", mat="metal_brushed", bevel=0.003, tol=-1)
    n = 5
    for i in range(n if p.lod == 0 else 1):
        w = (W - 0.10) / (n if p.lod == 0 else 1)
        with p.at((-(W - 0.10) / 2 + w * (i + 0.5), -0.40, 0.20), rx=-38):
            p.box((0, 0, 0), (w - 0.01, 0.02, 0.62), b=0.003 if p.lod == 0 else 0, mat="metal_galvanized")
            with p.fine():
                for k in range(7):
                    p.box((-w / 2 + 0.06 + k * (w - 0.12) / 6, -0.014, 0), (0.025, 0.010, 0.56), b=0, mat="metal_grey", skip="+y")
    p.box((0, -0.60, -0.40), (W - 0.06, 0.02, 0.32), b=0, mat="metal_brushed")
    for x in (-0.7, 0.0, 0.7):
        p.box((x, -0.614, -0.40), (0.34, 0.012, 0.12), b=0, mat="light_warm", skip="+y")
    with p.fine():
        for s in (-1, 1):
            p.box((s * 0.10, -0.675, -0.606), (0.04, 0.04, 0.012), b=0.004, mat=("plastic_red", "plastic_black")[s > 0], skip="+z")
        p.tube([(-W / 2 + 0.05, -0.735, -0.565), (W / 2 - 0.05, -0.735, -0.565)], 0.010, 6, mat="chrome")
    p.col((0, -0.42, 0.10), (W, 0.66, 1.0), "metal")
    p.socket("light", (0, -0.66, -0.38), down=True)


for _k, _w in (("", "GRILL"), ("_b", "SWEETS"), ("_c", "BOWLS"), ("_d", "GREENS")):
    def _banner(p, w=_w):
        T = 0.016
        p.box((0, 1.70, -T / 2), (0.55, 1.90, T), b=0.003 if p.lod == 0 else 0, mat="metal_black", skip="+z")
        p.card((0, 2.555, -T - 0.002), 0.43, 0.022, mat="metal_red")
        p.card((0, 0.845, -T - 0.002), 0.43, 0.022, mat="metal_red")
        h = min(0.30, 1.52 / (len(w) * 0.80))
        if p.lod == 0:
            p.text(w, h, c=(0, 1.70, -T - 0.003), rz=90, mat="plastic_white", res=4)
        elif p.lod == 1:
            p.text(w, h, c=(0, 1.70, -T - 0.003), rz=90, mat="plastic_white", res=1)
        else:
            p.card((0, 1.70, -T - 0.003), h * 0.8, 1.35, mat="plastic_grey")
    prop("banner_column" + _k, lods=(14, 40, 90), ground=False, wall=0.001, ao=0.1, dirt=0.05, note="flat board on a column or wall, 0.75 m to 2.65 m, wall at z = 0: " + _w)(_banner)


@prop("totem_screen", lods=(12, 36, 90), dirt=0.1, note="standing screen with moving-picture colours of our own")
def totem_screen(p):
    W, H, T = 0.75, 2.10, 0.12
    p.rbox((0, H / 2, 0), (W, H, T), 0.03, mat="prop_piano_black", skip="-y") if p.lod == 0 else p.box((0, H / 2, 0), (W, H, T), b=0, mat="prop_piano_black", skip="-y")
    p.box((0, 0.012, 0), (0.86, 0.024, 0.42), b=0.006 if p.lod == 0 else 0, mat="metal_black", skip="-y")
    z = -T / 2 - 0.002
    w, y0, y1 = 0.67, 0.32, 2.03
    p.card((0, (y0 + y1) / 2, z), w, y1 - y0, mat="prop_screen_crimson")
    if p.lod < 2:
        for a, b, m in ((0.40, 0.66, "prop_screen_pink"), (0.78, 0.92, "prop_screen_cream"), (1.04, 1.40, "prop_screen_pink")):        # slanted bands
            k = 0.26
            p.quad((w / 2, b, z - 0.002), (w / 2, a, z - 0.002), (-w / 2, a + k, z - 0.002), (-w / 2, b + k, z - 0.002), mat=m)
        p.text("EAT", 0.20, c=(0, 1.87, z - 0.003), mat="prop_screen_cream", res=2) if p.lod == 0 else p.card((0, 1.87, z - 0.003), 0.45, 0.10, mat="prop_screen_cream")
        with p.fine():
            p.text("WELL", 0.12, c=(0, 1.685, z - 0.003), mat="prop_screen_cream", res=1)
    p.col((0, H / 2, 0), (W, H, 0.14), "plastic")
    p.socket("light", (0, 1.3, -0.5))


@prop("touch_kiosk_screen", lods=(12, 36, 90), ground=False, wall=0.001, dirt=0.1, ao=0.2, note="wall screen to order at, centre at 1.45 m, wall at z = 0")
def touch_kiosk_screen(p):
    y, W, H, T = 1.45, 1.20, 0.70, 0.06
    p.rbox((0, y, -T / 2 - 0.01), (W, H, T), 0.018, mat="plastic_black", skip="+z") if p.lod == 0 else p.box((0, y, -T / 2 - 0.005), (W, H, T + 0.01), b=0, mat="plastic_black", skip="+z")
    z = -T - 0.0115
    p.card((0, y, z), W - 0.06, H - 0.06, mat="prop_screen_cream")
    p.card((0, y + 0.265, z - 0.002), W - 0.06, 0.11, mat="prop_screen_crimson")
    if p.lod == 0:
        p.text("ORDER HERE", 0.060, c=(0, y + 0.265, z - 0.004), mat="prop_screen_cream", res=3)
    if p.lod < 2:
        for i in range(8):
            x, yy = (1.5 - i % 4) * 0.275, y + 0.09 - (i // 4) * 0.225
            p.card((x, yy, z - 0.002), 0.245, 0.195, mat="plastic_white")
            p.card((x, yy + 0.022, z - 0.003), 0.17, 0.105, mat=(BREAD, SAUCE, CHEESE, GREEN, CARROT, BROWN, RICE, "prop_paint_sky")[i])
            with p.fine():
                p.card((x + 0.03, yy - 0.062, z - 0.003), 0.12, 0.018, mat="plastic_grey")
    p.col((0, y, -0.035), (W, H, 0.07), "plastic")


# ---------------------------------------------------------------- small things for counters; pivot at the counter top

@prop("plate_stack", lods=(6, 20, 50), note="clean plates for a counter; pivot at the counter top")
def plate_stack(p):
    plates(p, (0, 0, 0), 13)


@prop("cereal_dispenser", lods=(8, 26, 60), note="four clear hoppers on a steel stand for a counter; pivot at the counter top")
def cereal_dispenser(p):
    b = 0 if p.lod else 0.005
    p.box((0, 0.012, 0), (0.90, 0.024, 0.34), b=b, mat="metal_brushed", skip="-y")
    p.box((0, 0.21, 0.135), (0.86, 0.38, 0.03), b=b, mat="metal_brushed", skip="-y")
    p.box((0, 0.335, 0.02), (0.88, 0.03, 0.24), b=b, mat="metal_brushed")
    for i, m in enumerate(("oats", "loops", "cocoa", "corn")):
        x, m = (i - 1.5) * 0.215, "prop_liquid_" + m
        if p.lod == 2:
            p.box((x, 0.50, 0.02), (0.15, 0.32, 0.15), b=0, mat=m, skip="-y")
            continue
        p.cyl((x, 0.352, 0.02), (x, 0.352 + (0.24, 0.19, 0.26, 0.15)[i], 0.02), 0.078, seg=12, mat=m, caps=(False, True))
        p.cyl((x, 0.350, 0.02), (x, 0.655, 0.02), 0.084, seg=14, mat="glass_clear", caps=(False, False))
        p.cyl((x, 0.655, 0.02), (x, 0.695, 0.02), 0.090, seg=14, bevel=0.008 if p.lod == 0 else 0, mat="prop_liquid_lid")
        p.cyl((x, 0.320, 0.02), (x, 0.215, 0.0), 0.055, 0.030, seg=10, mat="plastic_black", caps=(False, True))
        with p.fine():
            p.cyl((x, 0.275, -0.03), (x, 0.275, -0.085), 0.026, seg=10, bevel=0.005, mat="plastic_grey", caps=(False, True))
            p.box((x, 0.275, -0.093), (0.060, 0.013, 0.016), b=0.003, mat="plastic_grey")
            cup(p, (x + 0.01, 0.024, -0.02), 0.055, 0.055, seg=10)
    p.col((0, 0.35, 0.03), (0.90, 0.70, 0.26), "plastic")


@prop("fruit_bowl_stand", lods=(7, 24, 60), note="two bowls of fruit on a steel stem for a counter; pivot at the counter top")
def fruit_bowl_stand(p):
    A, O, L = "prop_vinyl_red", CARROT, "prop_paint_lime"
    if p.lod == 2:
        return far(p, ((0, 0.09, 0), (0.34, 0.12, 0.34), O), ((0, 0.33, 0), (0.22, 0.12, 0.22), A))
    p.cyl((0, 0, 0), (0, 0.45, 0), 0.008, seg=6, mat="chrome", caps=(False, True))
    p.lathe([(0.11, 0), (0.11, 0.008), (0.02, 0.018)], seg=16, mat="chrome")
    for y, r in ((0.035, 0.205), (0.270, 0.140)):
        p.lathe([(0.02, y), (r * 0.6, y + 0.006), (r, y + 0.065), (r * 0.975, y + 0.067), (r * 0.58, y + 0.012), (0.02, y + 0.008)], seg=20, mat="metal_black", tol=0.004)
    rng = np.random.default_rng(6)
    for y, r, n in ((0.085, 0.135, 8), (0.125, 0.06, 3), (0.318, 0.075, 5)):
        for i in range(n):
            a = 2 * math.pi * (i + 0.5 * (n == 3)) / n + rng.uniform(-0.1, 0.1)
            p.sphere((r * math.cos(a), y, r * math.sin(a)), 0.038 + 0.004 * (i % 3), 9 if p.lod == 0 else 5, 6 if p.lod == 0 else 3, mat=(A, O, L)[(i + n) % 3], squash=(1, 0.93, 1))
    with p.fine():
        for i in range(3):
            q = 0.4 + 0.16 * i
            p.tube([(-0.02 + 0.02 * i, 0.355, -0.10), (0.03 + 0.015 * i, 0.395, -0.03), (0.07 + 0.01 * i, 0.375, 0.07)], 0.016, 6, bend=0.05, n=3, mat="prop_paint_yellow")
    p.col((0, 0.20, 0), (0.30, 0.40, 0.30), "plastic")


# ---------------------------------------------------------------- food pans for counters that are there already

def _scatter(rng, w, d, n, gap):
    """Up to n places in a w x d rectangle, at least gap apart."""
    P = []
    for _ in range(n * 30):
        q = (rng.uniform(-w / 2, w / 2), rng.uniform(-d / 2, d / 2))
        if all((q[0] - a) ** 2 + (q[1] - b) ** 2 > gap * gap for a, b in P):
            P.append(q)
            if len(P) == n:
                break
    return P


def _sticks(p, rng, w, d, n, size, mat, y=0.03):
    """Cut vegetables, fries, pasta: thin pieces lying across each other."""
    for x, z in _scatter(rng, w, d, n, size[2] * 0.22):
        p.box((x, y + rng.uniform(-0.006, 0.010), z), size, b=0, mat=mat, ry=rng.uniform(0, 180), rx=rng.uniform(-14, 14), skip="-y")


def _balls(p, rng, w, d, n, r, mat, y=0.022, squash=(1, 0.9, 1), seg=6, rings=3):
    for i, (x, z) in enumerate(_scatter(rng, w, d, n, r * 1.7)):
        c, q, m = (x, y + rng.uniform(0, r * 0.5), z), r * rng.uniform(0.88, 1.12), mat if isinstance(mat, str) else mat[i % len(mat)]
        if p.lod:
            p.box(c, [1.7 * q * k for k in squash], b=0, mat=m, ry=37 * i, skip="-y", top=(0.6, 0.6))
        else:
            p.sphere(c, q, seg, rings, mat=m, squash=squash)


def _discs(p, rng, w, d, n, r, mat, top=None, y=0.030, h=0.008, seg=8):
    for i, (x, z) in enumerate(_scatter(rng, w, d, n, r * 1.35)):
        with p.at((x, y + 0.004 * (i % 4), z), rx=rng.uniform(-16, 16), rz=rng.uniform(-16, 16), ry=rng.uniform(0, 90)):
            if p.lod:
                p.box((0, h / 2, 0), (1.75 * r, h, 1.75 * r), b=0, mat=top or mat, skip="-y")
                continue
            p.cyl((0, 0, 0), (0, h, 0), r, seg=seg, mat=mat, caps=(False, not top))
            if top:
                p.cyl((0, h - 0.0005, 0), (0, h + 0.0005, 0), r * 0.999, r * 0.86, seg=seg, mat=top, caps=(False, True))


def _leaves(p, rng, w, d, n, r, mats, y=0.030):
    """Salad leaves: bent rags seen from both sides."""
    for i, (x, z) in enumerate(_scatter(rng, w, d, n, r * 0.7)):
        with p.at((x, y + rng.uniform(0, 0.012), z), ry=rng.uniform(0, 360), rx=rng.uniform(-22, 22), rz=rng.uniform(-22, 22)):
            k = [(-r, 0, -r * 0.5), (0, r * 0.35, -r * 0.7), (r, 0, -r * 0.4), (r * 0.9, r * 0.1, r * 0.5), (0, -r * 0.1, r * 0.8), (-r * 0.8, r * 0.2, r * 0.6)]
            p.add(k, [(0, 5, 4, 1), (1, 4, 3, 2)], mat=mats[i % len(mats)], smooth=60)


def _slices(p, w, d, mat, crust, topping=None):
    """Square-cut or whole pizza that fills the pan."""
    p.box((0, 0.020, 0), (w, 0.018, d), b=0.004, mat=crust, skip="-y")
    p.box((0, 0.0305, 0), (w - 0.05, 0.004, d - 0.05), b=0, mat=mat, skip="-y")
    for i in range(1, 3):
        for a in (0, 1):
            t = (i / 3 - 0.5)
            p.box((t * w if a else 0, 0.0335, 0 if a else t * d), (0.004, 0.003, d) if a else (w, 0.003, 0.004), b=0, mat=crust, skip="-y")


def _eggs(p, rng, w, d):
    for x, z in _scatter(rng, w, d, 16, 0.058):
        a = rng.uniform(0, 180)
        if p.lod:
            p.box((x, 0.030, z), (0.046, 0.022, 0.036), b=0, mat="prop_porcelain", ry=a, skip="-y", top=(0.6, 0.6))
            continue
        p.sphere((x, 0.030, z), 0.022, 8, 4, mat="prop_porcelain", squash=(1.25, 0.55, 0.95))
        p.cyl((x, 0.0405, z), (x, 0.0435, z), 0.0105, seg=7, mat=CHEESE, caps=(False, True))


def _bananas(p, rng, w, d):
    for i in range(5):
        x = (i - 2) * w / 5.4
        p.tube([(x - 0.01, 0.026, -d * 0.36), (x + 0.022, 0.036, -d * 0.12), (x + 0.022, 0.036, d * 0.12), (x - 0.01, 0.026, d * 0.36)], 0.017, 6, bend=0.05, n=2, mat="prop_paint_yellow")


# name: (width, depth, material of the bed, height of the bed, what lies on it)
BED = 0.022
PANS = {
    "pan_salad_a": (0.36, 0.50, GREEN, BED, lambda p, r, w, d: _leaves(p, r, w, d, 34, 0.042, (GREEN, "prop_paint_lime", GREEN, "prop_leaf_indoor"))),
    "pan_salad_b": (0.36, 0.50, SAUCE, 0.016, lambda p, r, w, d: _balls(p, r, w, d, 38, 0.019, "prop_vinyl_red")),
    "pan_salad_c": (0.36, 0.50, CHEESE, BED + 0.012, lambda p, r, w, d: _sticks(p, r, w, d, 34, (0.006, 0.005, 0.034), CHEESE, 0.046)),
    "pan_salad_d": (0.36, 0.50, GREEN, 0.014, lambda p, r, w, d: _discs(p, r, w, d, 30, 0.026, "prop_leaf_indoor", RICE, 0.018)),
    "pan_salad_e": (0.36, 0.50, CARROT, BED + 0.008, lambda p, r, w, d: _sticks(p, r, w, d, 38, (0.007, 0.006, 0.045), CARROT, 0.040)),
    "pan_salad_f": (0.36, 0.50, "prop_food_beet", BED, lambda p, r, w, d: _sticks(p, r, w, d, 30, (0.022, 0.018, 0.022), "prop_food_beet", 0.034)),
    "pan_salad_g": (0.36, 0.50, "prop_paint_lime", 0.012, lambda p, r, w, d: _eggs(p, r, w, d)),
    "pan_hot_a": (0.36, 0.50, CHEESE, BED + 0.006, lambda p, r, w, d: _sticks(p, r, w, d, 40, (0.012, 0.012, 0.026), CHEESE, 0.038)),
    "pan_hot_b": (0.36, 0.50, RICE, BED + 0.020, lambda p, r, w, d: _sticks(p, r, w, d, 20, (0.010, 0.008, 0.010), GREEN, 0.052)),
    "pan_hot_c": (0.36, 0.50, SAUCE, 0.020, lambda p, r, w, d: _balls(p, r, w, d, 20, 0.026, BROWN, 0.026)),
    "pan_hot_d": (0.36, 0.50, GREEN, BED, lambda p, r, w, d: _sticks(p, r, w, d, 38, (0.009, 0.009, 0.075), GREEN, 0.034)),
    "pan_hot_e": (0.36, 0.50, CARROT, BED, lambda p, r, w, d: _sticks(p, r, w, d, 32, (0.026, 0.022, 0.028), CARROT, 0.034)),
    "pan_hot_f": (0.36, 0.50, BROWN, 0.014, lambda p, r, w, d: _balls(p, r, w, d, 14, 0.036, (BREAD, "prop_steel_rust"), 0.026, (1.35, 0.62, 0.95), 7, 4)),
    "pan_bread_a": (0.36, 0.50, "paper_white", 0.012, lambda p, r, w, d: _balls(p, r, w, d, 16, 0.038, BREAD, 0.026, (1, 0.72, 1), 8, 4)),
    "pan_bread_b": (0.36, 0.50, "paper_white", 0.012, lambda p, r, w, d: _discs(p, r, w, d, 24, 0.036, BREAD, RICE, 0.018, 0.014)),
    "pan_bread_c": (0.36, 0.50, "paper_white", 0.012, lambda p, r, w, d: (_discs(p, r, w, d, 22, 0.036, BREAD, None, 0.016, 0.009), _sticks(p, r, w, d, 26, (0.010, 0.006, 0.010), BROWN, 0.034))),
    "pan_bread_d": (0.36, 0.50, "paper_white", 0.012, lambda p, r, w, d: _balls(p, r, w, d, 15, 0.036, (BROWN, CHEESE, BREAD), 0.030, (1, 0.85, 1), 8, 4)),
    "pan_pizza_a": (0.56, 0.56, "metal_black", 0.008, lambda p, r, w, d: (_slices(p, w, d, CHEESE, BREAD), _discs(p, r, w - 0.08, d - 0.08, 26, 0.019, SAUCE, None, 0.0325, 0.003))),
    "pan_pizza_b": (0.56, 0.56, "metal_black", 0.008, lambda p, r, w, d: (_slices(p, w, d, CHEESE, BREAD), _sticks(p, r, w - 0.08, d - 0.08, 22, (0.030, 0.002, 0.022), SAUCE, 0.034))),
    "pan_pizza_c": (0.56, 0.56, "metal_black", 0.008, lambda p, r, w, d: (_slices(p, w, d, SAUCE, BREAD), _discs(p, r, w - 0.08, d - 0.08, 12, 0.026, RICE, None, 0.0325, 0.004), _sticks(p, r, w - 0.08, d - 0.08, 18, (0.032, 0.002, 0.016), GREEN, 0.036))),
    "pan_fruit_a": (0.30, 0.30, GREEN, 0.010, lambda p, r, w, d: _balls(p, r, w, d, 10, 0.036, "prop_vinyl_red", 0.034, (1, 0.93, 1), 8, 5)),
    "pan_fruit_b": (0.30, 0.30, GREEN, 0.010, lambda p, r, w, d: _balls(p, r, w, d, 10, 0.036, CARROT, 0.034, (1, 0.96, 1), 8, 5)),
    "pan_fruit_c": (0.30, 0.30, "paper_white", 0.010, _bananas),
    "pan_fruit_d": (0.30, 0.30, GREEN, 0.010, lambda p, r, w, d: _balls(p, r, w, d, 10, 0.034, "prop_paint_lime", 0.034, (0.95, 1.1, 0.95), 8, 5)),
    "pan_fruit_e": (0.30, 0.30, GREEN, 0.012, lambda p, r, w, d: _balls(p, r, w, d, 34, 0.015, "prop_food_beet", 0.022)),
}
# What the food looks like from further away: (colour, height), or the bed.
FAR = {"pan_salad_b": "prop_vinyl_red", "pan_salad_g": "prop_porcelain", "pan_hot_c": BROWN, "pan_hot_f": BREAD, "pan_bread_a": BREAD, "pan_bread_b": RICE, "pan_bread_c": BREAD, "pan_bread_d": BREAD,
       "pan_pizza_a": CHEESE, "pan_pizza_b": CHEESE, "pan_pizza_c": SAUCE, "pan_fruit_a": "prop_vinyl_red", "pan_fruit_b": CARROT, "pan_fruit_c": "prop_paint_yellow", "pan_fruit_d": "prop_paint_lime", "pan_fruit_e": "prop_food_beet"}


def _pan(p, name, seed):
    w, d, bed, h, food = PANS[name]
    t = 0.014
    if p.lod == 2:
        p.box((0, 0.006, 0), (w, 0.012, d), b=0, mat="chrome", skip="-y")
        return p.box((0, 0.020, 0), (w - 2 * t, 0.024, d - 2 * t), b=0, mat=FAR.get(name, bed), skip="-y")
    for s in (-1, 1):
        p.box((s * (w - t) / 2, 0.006, 0), (t, 0.014, d), b=0, mat="chrome", skip="-y")
        p.box((0, 0.006, s * (d - t) / 2), (w - 2 * t, 0.014, t), b=0, mat="chrome", skip="-y-x+x")
    W, D = w - 2 * t, d - 2 * t
    rng = np.random.default_rng(seed)
    R, n = rng.uniform(0.75, 1.0, (8, 8)), 5
    if p.lod == 0:
        p.shell(lambda u, v: ((u - 0.5) * W, 0.001 + h * (0.35 if min(u, 1 - u, v, 1 - v) < 1e-6 else R[int(round(u * n)), int(round(v * n))]), (0.5 - v) * D), n, n, 0, mat=bed, smooth=80)
    else:
        p.box((0, h * 0.45, 0), (W, h * 0.9, D), b=0, mat=bed, skip="-y")
    food(p, rng, W - 0.05, D - 0.05)


for _i, _n in enumerate(PANS):
    prop(_n, lods=(6, 17, 45), ao=0.06, ground=False, dirt=0.0, note="food pan %.2f x %.2f m for a counter, pivot at the counter top; may be stretched to fit" % PANS[_n][:2])(lambda p, n=_n, s=40 + _i: _pan(p, n, s))


# ---------------------------------------------------------------- behind a bar

# radius, height, where the shoulder starts and ends, neck: wine, spirits, syrup
SHAPES = {"wine": (0.037, 0.300, 0.60, 0.74, 0.37), "tall": (0.034, 0.290, 0.68, 0.80, 0.42), "stout": (0.043, 0.235, 0.58, 0.70, 0.36), "flat": (0.040, 0.255, 0.66, 0.74, 0.44)}
BOTTLES = {
    "bottles_bar_a": (("wine", "green", "cap"), ("stout", "amber", "corn"), ("tall", "pale", "red"), ("wine", "green", "corn"), ("flat", "blue", "cap"), ("tall", "red", "cap")),
    "bottles_bar_b": (("flat", "amber", "cap"), ("tall", "lid", "corn"), ("wine", "red", "cap"), ("stout", "pale", "blue"), ("tall", "amber", "red"), ("wine", "green", "cap")),
}


def _bottles(p, name):
    r = p.rng
    for i, (shape, glass, label) in enumerate(BOTTLES[name]):
        w, h, a, b, neck = SHAPES[shape]
        with p.at(((i - 2.5) * 0.112 + r.uniform(-0.008, 0.008), 0, r.uniform(-0.012, 0.012))):
            p.lathe([(w * 0.93, 0), (w, 0.012), (w, h * a), (w * (neck + 1) / 2 * 1.08, h * (a + b) / 2), (w * neck, h * b), (w * neck, h * 0.94)], seg=(10, 5), mat="prop_liquid_" + glass, smooth=50)
            p.lathe([(w * neck * 1.16, h * 0.90), (w * neck * 1.16, h), (0, h)], seg=(8, 4), mat="prop_liquid_" + ("lid" if label == "cap" else label))
            p.lathe([(w * 1.02, h * 0.15), (w * 1.02, h * (a - 0.12))], seg=(10, 5), mat="prop_liquid_" + label, smooth=50)


for _n in BOTTLES:
    prop(_n, lods=(7, 32), ao=0.10, ground=False, dirt=0.0, note="six bottles for the shelf behind a bar, 0.65 m wide, up to 0.30 m high, pivot at the shelf")(lambda p, n=_n: _bottles(p, n))
