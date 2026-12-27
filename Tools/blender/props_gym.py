"""Fitness floor and courts of the Marino Center: cardio, weight machines, racks, mats, nets, climbing.

The person using a machine is at the middle of it. Machines with a weight stack have the tower at +Z. Everything has a third,
very plain LOD, because forty machines are in view at once.
"""
import math

import numpy as np

from props_furniture import keyboard, monitor
from props_fixtures import dumbbell, frame
from props_lib import prop, rrect, unit, variant, vec


def beam(p, pts, w=0.06, h=0.10, mat="metal_white", up=None, r=0.012, caps=True):
    """Rectangular steel tube, w across and h high (or deep, for uprights)."""
    d = unit(vec(*pts[-1]) - vec(*pts[0]))
    up = up or ((0, 0, 1) if abs(d[1]) > 0.8 else (0, 1, 0))
    p.sweep(pts, rrect(w, h, r if p.lod == 0 else 0, 1), mat=mat, up=up, caps=caps)


def pad(p, c, s, rx=0, ry=0, rz=0, mat="leather_black"):
    if p.lod == 0:
        p.rbox(c, s, min(s) * 0.38, mat=mat, rx=rx, ry=ry, rz=rz)
    else:
        p.box(c, s, b=0, mat=mat, rx=rx, ry=ry, rz=rz)


def far(p, *parts):
    """The plainest LOD: (centre, size, material) boxes without undersides."""
    for c, s, m in parts:
        p.box(c, s, b=0, mat=m, skip="-y")


def tower(p, x, z, h=1.60, w=0.34, d=0.22, ry=0, n=13, at=5):
    """Weight stack in a white housing, open towards -Z. at: which plate the pin sits in."""
    with p.at((x, 0, z), ry=ry):
        if p.lod:
            p.box((0, h / 2, 0), (w, h, d), b=0, mat="metal_white", skip="-y")
            p.card((0, 0.36, -d / 2 - 0.003), w - 0.09, 0.50, mat="metal_black")
            return
        for s in (-1, 1):
            p.box((s * (w / 2 - 0.02), h / 2, 0), (0.04, h, d), b=0.008, mat="metal_white", skip="-y")
        p.box((0, h - 0.035, 0), (w, 0.07, d), b=0.012, mat="metal_white")
        p.box((0, 0.05, 0), (w - 0.08, 0.10, d), b=0, mat="metal_white", skip="-y-x+x")
        p.box((0, h / 2, d / 2 - 0.008), (w - 0.07, h - 0.16, 0.012), b=0, mat="metal_grey", skip="-y+y-x+x")
        for i in range(n):
            p.box((0, 0.118 + i * 0.036, -0.012), (w - 0.10, 0.031, d - 0.075), b=0, mat="metal_black", skip="+z-y" if i < n - 1 else "+z")
        for s in (-1, 1):
            p.tube([(s * 0.07, 0.10 + n * 0.036, -0.012), (s * 0.07, h - 0.06, -0.012)], 0.009, 5, mat="chrome", caps=False)
        p.tube([(0, 0.10 + n * 0.036, -0.012), (0, h - 0.06, -0.012)], 0.005, 4, mat="metal_black", caps=False)
        p.cyl((0, 0.118 + at * 0.036, -0.07), (0, 0.118 + at * 0.036, -d / 2 - 0.02), 0.010, seg=6, mat="plastic_red", caps=(False, True))


def grip(p, pts, r=0.017):
    p.tube(pts, r, 7, mat="rubber_black")


def console(p, c, rx, w=0.44, h=0.30):
    """Screen that looks to +Z, at the person on the machine."""
    with p.at(c, rx=rx):
        p.box((0, 0, 0), (w, h, 0.05), b=0.014 if not p.lod else 0, mat="plastic_black")
        p.card((0, 0.02, 0.0262), w - 0.08, h - 0.10, mat="screen_on", face="+z")
        with p.fine():
            p.cyl((0, -h / 2 + 0.035, 0.024), (0, -h / 2 + 0.035, 0.034), 0.014, seg=8, mat="plastic_red", caps=(False, True))


def plate(p, x, y, z, r=0.225, t=0.045, mat="rubber_black", axis="x", rim=None):
    """Bumper plate standing on its edge, with its axis along x or z."""
    a, b = ((x - t / 2, y, z), (x + t / 2, y, z)) if axis == "x" else ((x, y, z - t / 2), (x, y, z + t / 2))
    p.cyl(a, b, r, seg=16, bevel=0.008 if p.lod == 0 else 0, mat=mat)
    with p.fine():
        e = 0.004
        a, b = ((x - t / 2 - e, y, z), (x + t / 2 + e, y, z)) if axis == "x" else ((x, y, z - t / 2 - e), (x, y, z + t / 2 + e))
        p.cyl(a, b, r * 0.30, seg=10, mat=rim or "metal_grey")


def barbell(p, y, z, load=((0.225, 0.045, "rubber_black"), (0.225, 0.045, "prop_vinyl_red"))):
    """Loaded Olympic bar along x, 2.2 m."""
    p.tube([(-0.66, y, z), (0.66, y, z)], 0.014, 6, mat="chrome", caps=False)
    for s in (-1, 1):
        p.cyl((s * 0.655, y, z), (s * 1.10, y, z), 0.025, seg=8, mat="metal_grey")
        x = 0.67
        for r, t, m in load:
            plate(p, s * (x + t / 2), y, z, r, t, m)
            x += t + 0.004
        with p.fine():
            p.cyl((s * x, y, z), (s * (x + 0.03), y, z), 0.036, seg=10, mat="plastic_black")


# ---------------------------------------------------------------- cardio

@prop("elliptical", lods=(10, 26, 70), note="the person faces -Z")
def elliptical(p):
    if p.lod == 2:
        return far(p, ((0, 0.40, -0.42), (0.26, 0.70, 0.66), "plastic_white"), ((0, 0.12, 0.30), (0.40, 0.14, 1.1), "metal_black"), ((0, 1.20, -0.58), (0.44, 0.80, 0.08), "plastic_black"))
    for z, w in ((-0.88, 0.62), (0.88, 0.56)):
        p.tube([(-w / 2, 0.035, z), (w / 2, 0.035, z)], 0.035, 8, mat="metal_black")
    beam(p, [(0, 0.09, -0.88), (0, 0.09, 0.88)], 0.12, 0.08, "metal_grey")
    p.cyl((-0.12, 0.44, -0.44), (0.12, 0.44, -0.44), 0.36, seg=26, bevel=0.04 if p.lod == 0 else 0, mat="plastic_white")
    with p.fine():
        for s in (-1, 1):
            p.cyl((s * 0.119, 0.44, -0.44), (s * 0.135, 0.44, -0.44), 0.24, seg=20, bevel=0.006, mat="plastic_black", caps=(s < 0, s > 0) if s > 0 else (False, True))
    beam(p, [(0, 0.74, -0.55), (0, 1.38, -0.66)], 0.11, 0.08, "metal_white")
    console(p, (0, 1.47, -0.64), -20)
    for s in (-1, 1):
        cy, cz = 0.44 + s * 0.13, -0.44 + s * 0.12
        a, b = vec(s * 0.185, cy, cz), vec(s * 0.185, 0.19, 0.80)
        beam(p, [a, b], 0.045, 0.06, "metal_grey")
        q = a * 0.40 + b * 0.60
        with p.at(q + vec(0, 0.05, 0), rx=math.degrees(math.atan2(a[1] - b[1], b[2] - a[2]))):
            p.box((s * 0.03, 0, 0), (0.17, 0.025, 0.40), b=0.008 if p.lod == 0 else 0, mat="rubber_black")
            with p.fine():
                p.box((s * 0.03, 0.03, -0.195), (0.17, 0.06, 0.02), b=0.006, mat="plastic_black")
        zt = -0.40 + s * 0.12
        p.tube([a * 0.75 + b * 0.25 + vec(s * 0.05, 0.02, 0), (s * 0.275, 0.88, -0.56), (s * 0.29, 1.28, (zt - 0.56) / 2), (s * 0.25, 1.52, zt)], 0.019, 7, bend=0.10, n=2, mat="metal_white")
        grip(p, [(s * 0.25, 1.50, zt - 0.005), (s * 0.235, 1.64, zt + 0.03)], 0.021)
    with p.fine():
        for s in (-1, 1):
            p.cyl((s * 0.12, 0.88, -0.56), (s * 0.29, 0.88, -0.56), 0.028, seg=8, mat="metal_grey", caps=(False, True))
            p.cyl((s * 0.165, 0.10, 0.80), (s * 0.205, 0.10, 0.80), 0.055, seg=12, mat="plastic_black")
        p.tube([(-0.20, 1.16, -0.38), (-0.20, 1.12, -0.60), (0.20, 1.12, -0.60), (0.20, 1.16, -0.38)], 0.015, 6, bend=0.05, n=2, mat="rubber_black")
        p.lathe([(0.0, 1.02), (0.042, 1.02), (0.045, 1.12), (0.040, 1.12), (0.038, 1.04), (0.0, 1.04)], 10, mat="plastic_grey", c=(0, 0, -0.52))
    p.col((0, 0.42, -0.44), (0.28, 0.84, 0.74), "plastic")
    p.col((0, 1.15, -0.60), (0.40, 0.70, 0.14), "plastic")
    p.col((0, 0.15, 0.35), (0.44, 0.30, 0.90), "metal")


@prop("stair_climber", lods=(10, 26, 70), note="revolving stairs; the person faces -Z")
def stair_climber(p):
    side = [(0.74, 0.02), (0.76, 0.30), (0.30, 0.86), (0.05, 1.22), (-0.30, 1.30), (-0.62, 1.28), (-0.72, 1.05), (-0.74, 0.02)]
    if p.lod == 2:
        p.extrude(side, -0.40, 0.40, axis="x", mat="plastic_white", caps=(True, True))
        return far(p, ((0, 1.72, -0.58), (0.50, 0.66, 0.10), "plastic_black"))
    for s in (-1, 1):
        a, b = sorted((s * 0.42, s * 0.33))
        p.extrude(side, a, b, axis="x", bevel=0.02 if p.lod == 0 else 0, mat="plastic_white", smooth=30)
        with p.fine():
            q = [(0.62, 0.10), (0.62, 0.26), (0.20, 0.78), (-0.02, 1.08), (-0.55, 1.08), (-0.55, 0.10)]
            a, b = sorted((s * 0.421, s * 0.428))
            p.extrude(q, a, b, axis="x", bevel=0.003, mat="plastic_grey")
    for i in range(5):
        y, z = 0.24 + i * 0.205, 0.60 - i * 0.205
        p.box((0, y - 0.012, z), (0.655, 0.025, 0.25), b=0.005 if p.lod == 0 else 0, mat="rubber_black", skip="-x+x")
        p.box((0, y - 0.115, z + 0.115), (0.655, 0.19, 0.012), b=0, mat="metal_black", skip="-x+x-z")
        with p.fine():
            p.card((0, y - 0.022, z + 0.1262), 0.62, 0.012, mat="prop_paint_yellow", face="+z")
    p.box((0, 0.62, -0.60), (0.66, 1.20, 0.20), b=0, mat="plastic_black", skip="-y-x+x")
    beam(p, [(0, 1.22, -0.62), (0, 1.80, -0.68)], 0.16, 0.09, "metal_white")
    console(p, (0, 1.93, -0.66), -16, 0.50, 0.34)
    for s in (-1, 1):
        p.tube([(s * 0.375, 0.80, 0.35), (s * 0.375, 1.30, 0.22), (s * 0.375, 1.62, -0.36), (s * 0.24, 1.70, -0.60)], 0.021, 8, bend=0.14, n=3, mat="metal_white")
        with p.fine():
            grip(p, [(s * 0.375, 1.372, 0.09), (s * 0.375, 1.565, -0.26)], 0.024)
    with p.fine():
        p.tube([(-0.24, 1.70, -0.60), (0.24, 1.70, -0.60)], 0.019, 6, mat="rubber_black", caps=False)
    p.col((0, 0.62, -0.32), (0.84, 1.24, 0.82), "plastic")
    p.col((0, 0.28, 0.40), (0.84, 0.56, 0.62), "plastic")
    p.col((0, 1.65, -0.62), (0.50, 0.80, 0.16), "plastic")


@prop("rower", lods=(10, 26, 70), note="the rower looks to -Z, towards the flywheel")
def rower(p):
    if p.lod == 2:
        return far(p, ((0, 0.40, -0.92), (0.20, 0.60, 0.52), "plastic_black"), ((0, 0.36, 0.25), (0.08, 0.09, 1.9), "metal_grey"), ((0, 0.45, 0.30), (0.30, 0.07, 0.22), "plastic_black"))
    p.cyl((-0.085, 0.42, -0.92), (0.085, 0.42, -0.92), 0.27, seg=24, bevel=0.02 if p.lod == 0 else 0, mat="plastic_black")
    with p.fine():
        for s in (-1, 1):
            for r in (0.10, 0.17, 0.235):
                q = [(s * 0.089, 0.42 + r * math.sin(t), -0.92 + r * math.cos(t)) for t in np.linspace(0, 2 * math.pi, 19)[:-1]]
                p.ribbon(q, 0.022, normal=(s, 0, 0), mat="metal_grey", closed=True)
    beam(p, [(0, 0.34, -0.72), (0, 0.38, 1.16)], 0.065, 0.10, "metal_grey")
    p.box((0, 0.395, 0.24), (0.045, 0.012, 1.80), b=0, mat="chrome", rx=-1.2, skip="-y")
    for z, y in ((-0.98, 0.30), (1.10, 0.36)):
        beam(p, [(0, y, z), (0, 0.06, z + 0.03)], 0.06, 0.05, "metal_black")
        p.tube([(-0.29 if z < 0 else -0.20, 0.03, z + 0.03), (0.29 if z < 0 else 0.20, 0.03, z + 0.03)], 0.028, 8, mat="metal_black")
    p.rbox((0, 0.475, 0.32), (0.30, 0.05, 0.24), 0.02, crown=-0.008, mat="plastic_black") if p.lod == 0 else p.box((0, 0.475, 0.32), (0.30, 0.05, 0.24), b=0, mat="plastic_black")
    p.box((0, 0.435, 0.32), (0.12, 0.04, 0.20), b=0, mat="metal_black", skip="+y")
    for s in (-1, 1):
        with p.at((s * 0.12, 0.38, -0.50), rx=-46):
            p.box((0, 0, 0), (0.13, 0.025, 0.31), b=0.008 if p.lod == 0 else 0, mat="plastic_grey")
            with p.fine():
                p.box((0, 0.045, -0.02), (0.135, 0.008, 0.045), b=0, mat="rubber_black")
                p.box((0, 0.030, 0.145), (0.12, 0.06, 0.02), b=0.006, mat="plastic_black")
    p.tube([(-0.22, 0.56, -0.60), (-0.08, 0.545, -0.64), (0.08, 0.545, -0.64), (0.22, 0.56, -0.60)], 0.016, 7, bend=0.05, n=2, mat="rubber_black")
    with p.fine():
        p.tube([(0, 0.545, -0.645), (0, 0.50, -0.72)], 0.006, 4, mat="chrome", caps=False)
    p.tube([(0, 0.62, -1.02), (0, 0.98, -0.86), (0, 0.94, -0.72)], 0.014, 6, bend=0.05, n=2, mat="metal_black")
    with p.at((0, 0.95, -0.69), rx=-12):
        p.box((0, 0, 0), (0.20, 0.17, 0.04), b=0.010 if p.lod == 0 else 0, mat="plastic_grey")
        p.card((0, 0.01, 0.0212), 0.15, 0.10, mat="screen_on", face="+z")
    p.col((0, 0.38, -0.88), (0.24, 0.70, 0.56), "plastic")
    p.col((0, 0.26, 0.30), (0.26, 0.48, 1.70), "metal")


@prop("bike_recumbent", lods=(10, 26, 70), note="seat with a backrest; the person faces -Z")
def bike_recumbent(p):
    if p.lod == 2:
        return far(p, ((0, 0.36, -0.42), (0.24, 0.60, 0.64), "plastic_white"), ((0, 0.75, 0.46), (0.42, 0.70, 0.20), "leather_black"), ((0, 1.10, -0.50), (0.42, 0.40, 0.08), "plastic_black"))
    for z, w in ((-0.72, 0.56), (0.74, 0.52)):
        p.tube([(-w / 2, 0.035, z), (w / 2, 0.035, z)], 0.035, 8, mat="metal_black")
    beam(p, [(0, 0.12, -0.72), (0, 0.12, 0.74)], 0.10, 0.10, "metal_grey")
    p.cyl((-0.11, 0.42, -0.44), (0.11, 0.42, -0.44), 0.29, seg=24, bevel=0.035 if p.lod == 0 else 0, mat="plastic_white")
    p.box((0, 0.24, -0.20), (0.18, 0.26, 0.42), b=0.02 if p.lod == 0 else 0, mat="plastic_white")
    beam(p, [(0, 0.66, -0.50), (0, 1.10, -0.56)], 0.10, 0.07, "metal_white")
    console(p, (0, 1.18, -0.54), -22, 0.42, 0.28)
    for s in (-1, 1):
        y, z = 0.36 + s * 0.12, -0.40 + s * 0.12
        with p.fine():
            p.tube([(s * 0.12, 0.36, -0.40), (s * 0.135, y, z)], 0.013, 5, mat="metal_grey")
            p.tube([(s * 0.10, 0.92, -0.50), (s * 0.24, 0.96, -0.42), (s * 0.24, 0.99, -0.28)], 0.015, 6, bend=0.05, n=2, mat="rubber_black")
        p.box((s * 0.19, y, z), (0.10, 0.03, 0.10), b=0.006 if p.lod == 0 else 0, mat="plastic_black")
        p.tube([(s * 0.22, 0.46, 0.42), (s * 0.29, 0.50, 0.36), (s * 0.29, 0.66, 0.22), (s * 0.29, 0.66, 0.08)], 0.015, 6, bend=0.06, n=2, mat="metal_black")
    beam(p, [(0, 0.16, 0.40), (0, 0.40, 0.42)], 0.12, 0.09, "metal_white")
    pad(p, (0, 0.46, 0.34), (0.42, 0.09, 0.40), rx=-6)
    pad(p, (0, 0.86, 0.60), (0.40, 0.56, 0.08), rx=-14)
    p.box((0, 0.62, 0.62), (0.08, 0.50, 0.04), b=0, mat="metal_black", rx=-10)
    p.col((0, 0.38, -0.40), (0.26, 0.74, 0.66), "plastic")
    p.col((0, 0.24, 0.34), (0.40, 0.48, 0.42), "fabric")
    p.col((0, 0.80, 0.60), (0.40, 0.66, 0.12), "fabric")


@prop("bike_spin", lods=(10, 26, 70), note="studio bike; the rider faces -Z")
def bike_spin(p):
    if p.lod == 2:
        return far(p, ((0, 0.34, -0.36), (0.06, 0.46, 0.46), "metal_grey"), ((0, 0.62, 0.05), (0.07, 0.40, 0.70), "metal_black"), ((0, 1.02, -0.36), (0.42, 0.07, 0.24), "rubber_black"), ((0, 1.00, 0.26), (0.18, 0.08, 0.26), "leather_black"))
    for z, w in ((-0.54, 0.52), (0.50, 0.52)):
        p.tube([(-w / 2, 0.035, z), (w / 2, 0.035, z)], 0.032, 8, mat="metal_black")
    p.cyl((-0.022, 0.34, -0.36), (0.022, 0.34, -0.36), 0.235, seg=26, bevel=0.008 if p.lod == 0 else 0, mat="chrome")
    with p.fine():
        p.cyl((-0.028, 0.34, -0.36), (0.028, 0.34, -0.36), 0.13, seg=18, mat="plastic_red")
    for s in (-1, 1):
        beam(p, [(s * 0.055, 0.05, -0.54), (s * 0.055, 0.34, -0.36), (s * 0.055, 0.66, -0.30)], 0.03, 0.06, "metal_black", up=(1, 0, 0))
    beam(p, [(0, 0.05, 0.50), (0, 0.36, 0.06), (0, 0.72, -0.30)], 0.06, 0.09, "metal_black", up=(1, 0, 0))
    beam(p, [(0, 0.36, 0.06), (0, 0.70, 0.18)], 0.06, 0.07, "metal_black", up=(1, 0, 0))
    p.tube([(0, 0.60, 0.145), (0, 0.93, 0.26)], 0.020, 8, mat="chrome")
    p.tube([(0, 0.66, -0.29), (0, 1.05, -0.393)], 0.020, 8, mat="chrome")
    p.box((0, 1.055, -0.395), (0.30, 0.035, 0.05), b=0.008 if p.lod == 0 else 0, mat="metal_black")
    p.rbox((0, 0.98, 0.27), (0.17, 0.07, 0.28), 0.03, mat="leather_black", top=(0.75, 0.92)) if p.lod == 0 else p.box((0, 0.98, 0.27), (0.17, 0.07, 0.28), b=0, mat="leather_black")
    p.tube([(-0.09, 1.10, -0.60), (-0.09, 1.05, -0.40), (-0.22, 1.05, -0.36), (-0.22, 1.09, -0.52)], 0.015, 6, bend=0.04, n=2, mat="rubber_black")
    p.tube([(0.09, 1.10, -0.60), (0.09, 1.05, -0.40), (0.22, 1.05, -0.36), (0.22, 1.09, -0.52)], 0.015, 6, bend=0.04, n=2, mat="rubber_black")
    p.cyl((-0.05, 0.36, 0.05), (0.05, 0.36, 0.05), 0.10, seg=14, mat="plastic_black")
    for s in (-1, 1):
        y, z = 0.36 + s * 0.13, 0.05 - s * 0.10
        with p.fine():
            p.tube([(s * 0.055, 0.36, 0.05), (s * 0.075, y, z)], 0.012, 5, mat="chrome")
        p.box((s * 0.125, y, z), (0.09, 0.025, 0.10), b=0.005 if p.lod == 0 else 0, mat="plastic_black")
    p.col((0, 0.50, -0.02), (0.22, 1.00, 0.84), "metal")


# ---------------------------------------------------------------- machines with a weight stack

def _seat(p, x=0.0, y=0.46, z=-0.10, back=0.70, rx=-8):
    """Seat and backrest; the person looks to -Z."""
    beam(p, [(x, 0.06, z + 0.02), (x, y - 0.04, z + 0.02)], 0.09, 0.09, "metal_white")
    pad(p, (x, y, z - 0.03), (0.38, 0.08, 0.40), rx=-3)
    if back:
        pad(p, (x, y + 0.10 + back / 2, z + 0.24), (0.36, back, 0.08), rx=rx)
        beam(p, [(x, y, z + 0.29), (x, y + back * 0.85, z + 0.38)], 0.07, 0.05, "metal_white")


def _feet(p, w, z0, z1, x=0.0):
    """H-shaped floor frame."""
    beam(p, [(x, 0.045, z0), (x, 0.045, z1)], 0.09, 0.08, "metal_white")
    for z in (z0 + 0.05, z1 - 0.05):
        beam(p, [(x - w / 2, 0.045, z), (x + w / 2, 0.045, z)], 0.08, 0.08, "metal_white")


@prop("machine_chest_press", lods=(10, 26, 70), note="the person faces -Z")
def machine_chest_press(p):
    if p.lod == 2:
        return far(p, ((0, 0.86, 0.62), (0.40, 1.72, 0.30), "metal_white"), ((0, 0.75, 0.12), (0.38, 0.80, 0.12), "leather_black"), ((0, 0.46, -0.12), (0.38, 0.10, 0.40), "leather_black"), ((0, 1.62, 0.20), (1.10, 0.10, 0.10), "metal_white"))
    _feet(p, 0.90, -0.62, 0.60)
    tower(p, 0, 0.66, h=1.74)
    _seat(p)
    beam(p, [(0, 1.66, 0.58), (0, 1.66, 0.14)], 0.10, 0.10, "metal_white")
    beam(p, [(-0.52, 1.66, 0.16), (0.52, 1.66, 0.16)], 0.08, 0.10, "metal_white")
    for s in (-1, 1):
        beam(p, [(s * 0.48, 1.66, 0.16), (s * 0.48, 1.12, -0.12), (s * 0.44, 0.92, -0.14)], 0.05, 0.07, "metal_white")
        grip(p, [(s * 0.46, 1.10, -0.15), (s * 0.24, 1.08, -0.20)], 0.019)
        grip(p, [(s * 0.445, 1.10, -0.16), (s * 0.445, 0.90, -0.18)], 0.019)
        with p.fine():
            p.cyl((s * 0.53, 1.66, 0.16), (s * 0.55, 1.66, 0.16), 0.045, seg=12, mat="plastic_red", caps=(s < 0, True) if s > 0 else (False, True))
    p.col((0, 0.87, 0.64), (0.40, 1.74, 0.28), "metal")
    p.col((0, 0.45, 0.0), (0.42, 0.90, 0.56), "fabric")
    p.col((0, 1.66, 0.16), (1.06, 0.12, 0.12), "metal")


@prop("machine_leg_press", lods=(10, 26, 70), note="seat at +Z, foot plate at -Z")
def machine_leg_press(p):
    if p.lod == 2:
        return far(p, ((-0.34, 0.80, 0.10), (0.30, 1.60, 0.36), "metal_white"), ((0.12, 0.70, 0.56), (0.42, 0.90, 0.16), "leather_black"), ((0.12, 0.40, 0.26), (0.42, 0.12, 0.40), "leather_black"), ((0.12, 0.80, -0.82), (0.62, 0.60, 0.10), "metal_black"))
    _feet(p, 0.80, -0.96, 0.92, 0.12)
    tower(p, -0.37, 0.10, h=1.62, ry=90, w=0.36)
    with p.at((0.12, 0, 0.34)):
        beam(p, [(0, 0.06, 0.05), (0, 0.38, 0.02)], 0.10, 0.12, "metal_white")
        pad(p, (0, 0.42, -0.06), (0.42, 0.09, 0.42), rx=-10)
        pad(p, (0, 0.82, 0.28), (0.40, 0.76, 0.09), rx=-28)
        beam(p, [(0, 0.42, 0.20), (0, 1.06, 0.50)], 0.08, 0.06, "metal_white")
        for s in (-1, 1):
            grip(p, [(s * 0.25, 0.40, 0.06), (s * 0.27, 0.50, -0.08)], 0.018)
    beam(p, [(0.12, 0.10, -0.80), (0.12, 0.86, -0.90)], 0.10, 0.10, "metal_white")
    with p.at((0.12, 0.84, -0.80), rx=-14):
        p.box((0, 0, 0), (0.62, 0.62, 0.03), b=0.01 if p.lod == 0 else 0, mat="metal_black")
        with p.fine():
            for i in range(5):
                p.box((0, -0.22 + i * 0.11, 0.0175), (0.54, 0.03, 0.006), b=0, mat="rubber_black", skip="-z")
    beam(p, [(-0.26, 0.86, 0.02), (-0.26, 0.86, -0.80), (0.06, 0.86, -0.88)], 0.06, 0.08, "metal_white", up=(0, 1, 0))
    p.col((-0.37, 0.81, 0.10), (0.24, 1.62, 0.36), "metal")
    p.col((0.12, 0.60, 0.50), (0.42, 1.10, 0.56), "fabric")
    p.col((0.12, 0.70, -0.84), (0.62, 0.90, 0.16), "metal")


@prop("machine_lat_pulldown", lods=(10, 26, 70), note="the person faces +Z, towards the weight stack")
def machine_lat_pulldown(p):
    if p.lod == 2:
        return far(p, ((0, 1.06, 0.58), (0.38, 2.12, 0.26), "metal_white"), ((0, 2.18, 0.12), (0.10, 0.10, 1.0), "metal_white"), ((0, 1.86, -0.30), (1.12, 0.05, 0.05), "metal_black"), ((0, 0.48, -0.26), (0.38, 0.12, 0.32), "leather_black"))
    _feet(p, 0.84, -0.58, 0.66)
    tower(p, 0, 0.62, h=2.08)
    beam(p, [(0, 2.04, 0.60), (0, 2.19, 0.46), (0, 2.19, -0.36)], 0.08, 0.10, "metal_white", up=(1, 0, 0))
    for z in (-0.33, 0.40):
        p.cyl((-0.025, 2.11, z), (0.025, 2.11, z), 0.055, seg=14, mat="plastic_black")
    with p.fine():
        p.tube([(0, 2.06, -0.345), (0, 1.90, -0.345)], 0.005, 4, mat="metal_black", caps=False)
        p.tube([(0, 2.165, -0.33), (0, 2.165, 0.40)], 0.005, 4, mat="metal_black", caps=False)
    p.tube([(-0.55, 1.78, -0.345), (-0.36, 1.88, -0.345), (0.36, 1.88, -0.345), (0.55, 1.78, -0.345)], 0.015, 7, bend=0.05, n=2, mat="chrome")
    for s in (-1, 1):
        grip(p, [(s * 0.40, 1.862, -0.345), (s * 0.545, 1.785, -0.345)], 0.019)
    beam(p, [(0, 0.06, -0.24), (0, 0.44, -0.24)], 0.09, 0.09, "metal_white")
    pad(p, (0, 0.48, -0.26), (0.40, 0.09, 0.32))
    beam(p, [(0, 0.08, 0.10), (0, 0.72, 0.06)], 0.08, 0.08, "metal_white")
    for s in (-1, 1):
        p.cyl((s * 0.05, 0.70, 0.02), (s * 0.30, 0.70, 0.02), 0.065, seg=14, bevel=0.01 if p.lod == 0 else 0, mat="leather_black")
    p.col((0, 1.04, 0.60), (0.38, 2.08, 0.26), "metal")
    p.col((0, 0.40, -0.10), (0.42, 0.80, 0.50), "fabric")


@prop("machine_leg_extension", lods=(10, 26, 70), note="the person faces -Z")
def machine_leg_extension(p):
    if p.lod == 2:
        return far(p, ((-0.34, 0.80, 0.30), (0.30, 1.60, 0.36), "metal_white"), ((0.12, 0.86, 0.34), (0.42, 0.72, 0.12), "leather_black"), ((0.12, 0.54, 0.02), (0.44, 0.12, 0.48), "leather_black"), ((0.12, 0.26, -0.46), (0.40, 0.14, 0.14), "leather_black"))
    _feet(p, 0.80, -0.56, 0.68, 0.12)
    tower(p, -0.36, 0.30, h=1.62, ry=90, w=0.36)
    with p.at((0.12, 0, 0.08)):
        beam(p, [(0, 0.06, 0.05), (0, 0.48, 0.05)], 0.10, 0.12, "metal_white")
        pad(p, (0, 0.54, -0.06), (0.44, 0.10, 0.48), rx=-6)
        pad(p, (0, 0.92, 0.26), (0.42, 0.66, 0.09), rx=-12)
        beam(p, [(0, 0.54, 0.22), (0, 1.10, 0.36)], 0.08, 0.06, "metal_white")
        for s in (-1, 1):
            grip(p, [(s * 0.27, 0.54, 0.12), (s * 0.27, 0.66, 0.02)], 0.018)
        beam(p, [(-0.26, 0.52, -0.28), (-0.26, 0.22, -0.50)], 0.05, 0.08, "metal_white", up=(1, 0, 0))
        p.cyl((-0.26, 0.20, -0.52), (0.20, 0.20, -0.52), 0.065, seg=14, bevel=0.012 if p.lod == 0 else 0, mat="leather_black")
        with p.fine():
            p.cyl((-0.33, 0.52, -0.28), (-0.22, 0.52, -0.28), 0.075, seg=16, mat="plastic_red")
    p.col((-0.36, 0.81, 0.30), (0.24, 1.62, 0.36), "metal")
    p.col((0.12, 0.58, 0.18), (0.44, 1.16, 0.62), "fabric")


@prop("machine_cable", lods=(10, 28, 80), ao=0.5, note="two adjustable pulleys, back to the wall")
def machine_cable(p):
    if p.lod == 2:
        return far(p, ((0, 0.95, 0.38), (1.10, 1.90, 0.24), "metal_white"), ((-0.68, 1.15, -0.10), (0.10, 2.30, 0.10), "metal_black"), ((0.68, 1.15, -0.10), (0.10, 2.30, 0.10), "metal_black"), ((0, 2.24, -0.10), (1.40, 0.08, 0.10), "metal_white"))
    for s in (-1, 1):
        tower(p, s * 0.24, 0.40, h=1.86, w=0.36, at=4 + s)
        # Upright with a scale of holes, and the carriage that runs on it.
        beam(p, [(s * 0.68, 0.06, -0.10), (s * 0.68, 2.26, -0.10)], 0.09, 0.09, "metal_black")
        with p.fine():
            for i in range(16):
                p.card((s * 0.68, 0.38 + i * 0.105, -0.1462), 0.018, 0.018, mat="metal_grey")
        y = 1.62 if s > 0 else 0.62
        p.box((s * 0.68, y, -0.11), (0.13, 0.20, 0.14), b=0.012 if p.lod == 0 else 0, mat="metal_red")
        beam(p, [(s * 0.68, y, -0.17), (s * 0.60, y, -0.34)], 0.06, 0.09, "metal_white")
        p.cyl((s * 0.60 - 0.022, y - 0.01, -0.36), (s * 0.60 + 0.022, y - 0.01, -0.36), 0.055, seg=14, mat="plastic_black")
        with p.fine():
            p.tube([(s * 0.60, y - 0.06, -0.385), (s * 0.60, y - 0.20, -0.40)], 0.005, 4, mat="metal_black", caps=False)
            p.tube([(s * 0.60 - 0.06, y - 0.29, -0.40), (s * 0.60, y - 0.20, -0.40), (s * 0.60 + 0.06, y - 0.29, -0.40)], 0.006, 5, mat="chrome", caps=False)
            grip(p, [(s * 0.60 - 0.065, y - 0.295, -0.40), (s * 0.60 + 0.065, y - 0.295, -0.40)], 0.017)
        beam(p, [(s * 0.68, 0.045, -0.46), (s * 0.68, 0.045, 0.46)], 0.09, 0.08, "metal_white")
        beam(p, [(s * 0.68, 2.21, -0.10), (s * 0.34, 1.90, 0.36)], 0.06, 0.06, "metal_white")
    beam(p, [(-0.72, 2.25, -0.10), (0.72, 2.25, -0.10)], 0.09, 0.09, "metal_white")
    beam(p, [(-0.68, 0.045, 0.40), (0.68, 0.045, 0.40)], 0.09, 0.08, "metal_white")
    for s in (-1, 1):
        grip(p, [(s * 0.16, 2.20, -0.10), (s * 0.40, 2.20, -0.13), (s * 0.56, 2.13, -0.20)], 0.018)
    p.col((0, 0.94, 0.40), (0.86, 1.88, 0.24), "metal")
    for s in (-1, 1):
        p.col((s * 0.68, 1.15, -0.10), (0.12, 2.30, 0.12), "metal")


# ---------------------------------------------------------------- free weights

@prop("rack_squat", lods=(11, 30, 80), ao=0.5, note="power rack with a loaded bar at -Z")
def rack_squat(p):
    X, zf, zb = 0.60, -0.52, 0.62
    if p.lod == 2:
        far(p, *(((s * X, 1.18, z), (0.08, 2.36, 0.08), "metal_black") for s in (-1, 1) for z in (zf, zb)))
        return far(p, ((0, 2.34, 0.05), (1.28, 0.08, 1.2), "metal_black"), ((0, 1.36, zf - 0.10), (2.0, 0.04, 0.04), "chrome"), ((-0.74, 1.36, zf - 0.10), (0.10, 0.44, 0.44), "rubber_black"), ((0.74, 1.36, zf - 0.10), (0.10, 0.44, 0.44), "rubber_black"))
    for s in (-1, 1):
        for z in (zf, zb):
            beam(p, [(s * X, 0.03, z), (s * X, 2.38, z)], 0.075, 0.075, "metal_black")
            with p.fine():
                for i in range(18):
                    p.card((s * X, 0.44 + i * 0.10, z - 0.0385), 0.022, 0.022, mat="metal_grey")
        beam(p, [(s * X, 0.05, zf - 0.20), (s * X, 0.05, zb + 0.10)], 0.09, 0.08, "metal_black")
        beam(p, [(s * X, 2.35, zf), (s * X, 2.35, zb)], 0.075, 0.075, "metal_black")
        beam(p, [(s * X, 0.72, zf), (s * X, 0.72, zb)], 0.06, 0.08, "metal_red")
        # Hooks for the bar.
        p.box((s * X, 1.33, zf - 0.075), (0.06, 0.12, 0.075), b=0.006 if p.lod == 0 else 0, mat="metal_red")
        with p.fine():
            p.box((s * X, 1.38, zf - 0.135), (0.06, 0.13, 0.02), b=0.004, mat="metal_red")
        for y in (0.30, 0.62):
            p.cyl((s * (X + 0.03), y, zb), (s * (X + 0.30), y, zb), 0.024, seg=8, mat="metal_grey", caps=(False, True))
            for j, r in enumerate((0.225, 0.225, 0.16) if y < 0.5 else (0.16, 0.12)):
                plate(p, s * (X + 0.075 + j * 0.052), y, zb, r, 0.045, "rubber_black" if j % 2 == 0 else "metal_grey")
    beam(p, [(-X, 2.35, zb), (X, 2.35, zb)], 0.075, 0.075, "metal_black")
    beam(p, [(-X, 0.05, zb), (X, 0.05, zb)], 0.075, 0.075, "metal_black")
    p.tube([(-X, 2.35, zf), (X, 2.35, zf)], 0.017, 8, mat="chrome", caps=False)
    with p.at((0, 2.12, zb - 0.0385)):
        p.box((0, 0, 0), (2 * X - 0.08, 0.16, 0.012), b=0, mat="metal_red", skip="+z" if p.lod else "")
        with p.fine():
            p.text("LIFT LIKE A HUSKY", 0.075, (0, 0, -0.0085), mat="prop_sign_white", res=1)
    barbell(p, 1.36 + 0.014, zf - 0.10)
    for s in (-1, 1):
        for z in (zf, zb):
            p.col((s * X, 1.18, z), (0.09, 2.36, 0.09), "metal")
        p.col((s * 0.72, 1.36, zf - 0.10), (0.16, 0.44, 0.44), "plastic")
        p.col((s * (X + 0.13), 0.45, zb), (0.22, 0.72, 0.42), "plastic")
    p.col((0, 1.37, zf - 0.10), (1.40, 0.06, 0.06), "metal")


@prop("rack_plates", lods=(10, 26, 60), note="tree with weight plates, pegs on both sides")
def rack_plates(p):
    if p.lod == 2:
        return far(p, ((0, 0.60, 0), (0.08, 1.16, 0.08), "metal_black"), ((0, 0.33, 0), (0.46, 0.44, 0.40), "rubber_black"), ((0, 0.80, 0), (0.40, 0.30, 0.28), "metal_grey"))
    beam(p, [(0, 0.05, 0), (0, 1.18, 0)], 0.08, 0.08, "metal_black")
    for z in (-0.24, 0.24):
        beam(p, [(-0.26, 0.035, z), (0.26, 0.035, z)], 0.06, 0.06, "metal_black")
    beam(p, [(0, 0.035, -0.24), (0, 0.035, 0.24)], 0.06, 0.06, "metal_black")
    rows = ((0.32, ((0.225, 0.05, "rubber_black"), (0.225, 0.05, "prop_vinyl_red"), (0.225, 0.05, "rubber_black"))), (0.74, ((0.17, 0.04, "metal_grey"), (0.17, 0.04, "metal_grey"))), (1.04, ((0.11, 0.03, "metal_grey"), (0.09, 0.03, "rubber_black"))))
    for s in (-1, 1):
        for y, load in rows:
            p.cyl((s * 0.04, y, 0), (s * 0.29, y, 0), 0.022, seg=8, mat="chrome", caps=(False, True))
            x = 0.055
            for r, t, m in load[: 3 if s > 0 else 2]:
                plate(p, s * (x + t / 2), y, 0, r, t, m)
                x += t + 0.006
    p.col((0, 0.58, 0), (0.40, 1.16, 0.40), "metal")


@prop("platform_lifting", lods=(16, 70), ao=0.1, dirt=0.15, note="wooden middle between rubber sides, 5 cm high")
def platform_lifting(p):
    b = 0.006 if p.lod == 0 else 0
    p.box((0, 0.025, 0), (2.60, 0.050, 2.50), b=b, mat="metal_black", skip="-y")
    p.box((0, 0.051, 0), (1.22, 0.006, 2.42), b=0, mat="wood_floor_maple", skip="-y", grain=2)
    for s in (-1, 1):
        p.box((s * 0.935, 0.052, 0), (0.63, 0.009, 2.42), b=0, mat="rubber_floor", skip="-y")
    with p.fine():
        p.text("HUSKIES", 0.17, (0, 0.0548, 0), rx=-90, ry=180, mat="prop_banner_red")
    p.col((0, 0.027, 0), (2.60, 0.054, 2.50), "wood")


def kettlebell(p, c, s, band="prop_vinyl_red"):
    """s: 0 small to 1 large."""
    r = 0.062 + 0.042 * s
    x, y, z = c
    p.sphere((x, y + r * 0.92, z), r, 10, 6, mat="metal_black", squash=(1, 0.95, 1))
    h = r * 0.95
    p.tube([(x - r * 0.55, y + r * 1.55, z), (x - r * 0.62, y + r * 1.55 + h * 0.75, z), (x + r * 0.62, y + r * 1.55 + h * 0.75, z), (x + r * 0.55, y + r * 1.55, z)], 0.013 + 0.004 * s, 5, bend=h * 0.4, n=1, mat="metal_black")
    with p.fine():
        p.card((x, y + r * 0.95, z - r * 0.985), r * 0.8, r * 0.42, mat=band)


@prop("rack_kettlebell", lods=(10, 26, 60), note="two shelves of kettlebells, use from -Z")
def rack_kettlebell(p):
    W = 1.8
    if p.lod == 2:
        return far(p, ((0, 0.42, 0.02), (W, 0.20, 0.34), "metal_black"), ((0, 0.86, 0.10), (W, 0.18, 0.30), "metal_black"), ((-0.86, 0.45, 0.05), (0.06, 0.90, 0.44), "metal_grey"), ((0.86, 0.45, 0.05), (0.06, 0.90, 0.44), "metal_grey"))
    for s in (-1, 1):
        beam(p, [(s * 0.86, 0.03, 0.12), (s * 0.86, 0.86, 0.12)], 0.06, 0.08, "metal_black")
        beam(p, [(s * 0.86, 0.035, -0.24), (s * 0.86, 0.035, 0.24)], 0.07, 0.06, "metal_black")
    for j, (y, z, n) in enumerate(((0.28, -0.02, 6), (0.72, 0.08, 8))):
        p.box((0, y, z), (W - 0.12, 0.03, 0.34), b=0.006 if p.lod == 0 else 0, mat="metal_red", rx=-6)
        for i in range(n):
            if p.lod and i % 2:
                continue
            t = i / (n - 1)
            kettlebell(p, (-0.74 + 1.48 * t, y + 0.014, z - 0.01), (0.55 + 0.45 * t) if j == 0 else 0.5 * t, ("prop_paint_yellow", "plastic_blue", "prop_vinyl_red", "prop_paint_green")[i % 4])
    p.col((0, 0.46, 0.05), (W - 0.02, 0.92, 0.38), "metal")


@prop("plyo_box", lods=(10, 45), note="plywood jump box")
def plyo_box(p):
    W, H, D = 0.76, 0.61, 0.51
    p.box((0, H / 2, 0), (W, H, D), b=0.006 if p.lod == 0 else 0, mat="wood_ply", skip="-y", grain=0)
    with p.fine():
        for s in (-1, 1):
            with p.at((0, 0.44, s * (D / 2 + 0.0012)), ry=0 if s < 0 else 180):
                q = [(0.055 * math.cos(t) + (0.03 if math.cos(t) > 0 else -0.03), 0.022 * math.sin(t), 0) for t in np.linspace(0, 2 * math.pi, 13)[:-1]]
                p.add(np.array(q)[::-1], [tuple(range(12))], mat="metal_black")
                p.text("24", 0.09, (0.26, -0.27, 0), mat="metal_black", res=1)
                p.text("30", 0.09, (-0.26, -0.27, 0), mat="metal_black", res=1)
    p.col((0, H / 2, 0), (W, H, D), "wood")


# ---------------------------------------------------------------- floor work

@prop("mat_exercise", lods=(14, 45), ao=0.05, dirt=0.1, note="1.83 m gym mat, 12 mm thick")
def mat_exercise(p):
    p.extrude(rrect(0.61, 1.83, 0.025, 2 if p.lod == 0 else 0), 0, 0.012, axis="y", bevel=0.004 if p.lod == 0 else 0, mat="rubber_black")


variant("mat_exercise_blue", "mat_exercise", {"rubber_black": "plastic_blue"})
variant("mat_exercise_red", "mat_exercise", {"rubber_black": "prop_vinyl_red"})


@prop("mats_rolled", lods=(10, 26, 60), note="stand with rolled mats")
def mats_rolled(p):
    W = 1.2
    if p.lod == 2:
        return far(p, ((0, 0.55, 0.02), (W, 1.10, 0.38), "metal_black"))
    for s in (-1, 1):
        for z in (-0.17, 0.17):
            beam(p, [(s * (W / 2 - 0.02), 0.0, z), (s * (W / 2 - 0.02), 1.10, z)], 0.035, 0.035, "metal_black")
        beam(p, [(s * (W / 2 - 0.02), 1.09, -0.17), (s * (W / 2 - 0.02), 1.09, 0.17)], 0.035, 0.035, "metal_black")
    cols = ("plastic_blue", "prop_vinyl_red", "rubber_black", "plastic_grey")
    for j in range(3):
        y = 0.14 + j * 0.34
        p.box((0, y, 0), (W - 0.06, 0.02, 0.36), b=0, mat="metal_grey")
        for i in range(8 if p.lod == 0 else 4):
            r = 0.062 if p.lod == 0 else 0.085
            x = -W / 2 + 0.10 + i * (W - 0.20) / (7 if p.lod == 0 else 3)
            p.cyl((x, y + 0.01 + r, -0.20), (x, y + 0.01 + r, 0.20), r, seg=12, mat=cols[(i * 3 + j) % 4])
            with p.fine():
                p.ribbon([(x + (0.010 + 0.0052 * k) * math.cos(k * 0.95), y + 0.01 + r + (0.010 + 0.0052 * k) * math.sin(k * 0.95), -0.2008) for k in range(9)], 0.004, mat="metal_black")
    p.col((0, 0.55, 0), (W, 1.10, 0.40), "metal")


@prop("stability_ball", lods=(12, 50), ao=0.4, note="exercise ball")
def stability_ball(p):
    p.sphere((0, 0.325, 0), 0.325, 20, 14, mat="plastic_blue")
    p.col((0, 0.325, 0), (0.46, 0.65, 0.46), "plastic")


@prop("medicine_ball_rack", lods=(10, 26, 60), note="five balls one above the other")
def medicine_ball_rack(p):
    if p.lod == 2:
        return far(p, ((0, 0.75, 0.02), (0.26, 1.46, 0.26), "rubber_black"))
    for x, z in ((-0.17, 0.12), (0.17, 0.12), (0, -0.16)):
        p.tube([(x, 0.03, z), (x * 0.9, 1.48, z * 0.9)], 0.014, 7, mat="metal_black")
    p.lathe([(0.0, 0.0), (0.26, 0.0), (0.26, 0.02), (0.03, 0.045), (0, 0.045)], 18, mat="metal_black", c=(0, 0, 0.02))
    for i in range(5):
        r = 0.135 - i * 0.008
        y = 0.19 + i * 0.285
        p.sphere((0, y, 0.02), r, 14, 9, mat=("rubber_black", "prop_vinyl_red", "plastic_blue", "prop_paint_yellow", "prop_paint_green")[i])
        with p.fine():
            q = [(0.0 + r * 1.02 * math.cos(t), y - r * 0.55, 0.02 + r * 1.02 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 15)[:-1]]
            p.tube(q, 0.006, 4, mat="chrome", closed=True)
    p.col((0, 0.75, 0.02), (0.30, 1.50, 0.30), "metal")


# ---------------------------------------------------------------- courts

def ball(p, c, r=0.121, mat="prop_orange_plastic"):
    p.sphere(c, r, 10, 7, mat=mat)
    with p.fine():
        x, y, z = c
        q = [(x + (r + 0.001) * math.cos(t), y + (r + 0.001) * math.sin(t), z) for t in np.linspace(0, 2 * math.pi, 13)[:-1]]
        p.ribbon(q, 0.005, normal=(0, 0, -1), mat="metal_black", closed=True)


@prop("ball_cage", lods=(11, 28, 70), note="cart full of basketballs")
def ball_cage(p):
    W, D, y0, y1 = 1.10, 0.65, 0.28, 1.15
    if p.lod == 2:
        return far(p, ((0, 0.58, 0), (W - 0.06, 0.60, D - 0.06), "prop_orange_plastic"), ((0, 1.15, 0), (W, 0.03, D), "metal_grey"))
    for sx in (-1, 1):
        for sz in (-1, 1):
            beam(p, [(sx * (W / 2 - 0.02), 0.10, sz * (D / 2 - 0.02)), (sx * (W / 2 - 0.02), y1, sz * (D / 2 - 0.02))], 0.03, 0.03, "metal_grey")
            with p.fine():
                p.cyl((sx * (W / 2 - 0.035), 0.05, sz * (D / 2 - 0.02)), (sx * (W / 2 - 0.005), 0.05, sz * (D / 2 - 0.02)), 0.05, seg=10, mat="rubber_black")
    for y in (y0, y1):
        for s in (-1, 1):
            beam(p, [(-W / 2 + 0.02, y, s * (D / 2 - 0.02)), (W / 2 - 0.02, y, s * (D / 2 - 0.02))], 0.03, 0.03, "metal_grey")
            beam(p, [(s * (W / 2 - 0.02), y, -D / 2 + 0.02), (s * (W / 2 - 0.02), y, D / 2 - 0.02)], 0.03, 0.03, "metal_grey")
    p.box((0, y0 - 0.005, 0), (W - 0.05, 0.012, D - 0.05), b=0, mat="metal_grey")
    k = 9 if p.lod == 0 else 5
    for s in (-1, 1):
        for i in range(1, k):
            x = -W / 2 + W * i / k
            p.ribbon([(x, y1, s * (D / 2 - 0.02)), (x, y0, s * (D / 2 - 0.02))], 0.007 if p.lod == 0 else 0.014, normal=(0, 0, s), mat="prop_wire")
        for i in range(1, 6 if p.lod == 0 else 3):
            z = -D / 2 + D * i / (6 if p.lod == 0 else 3)
            p.ribbon([(s * (W / 2 - 0.02), y1, z), (s * (W / 2 - 0.02), y0, z)], 0.007 if p.lod == 0 else 0.014, normal=(s, 0, 0), mat="prop_wire")
        with p.fine():
            for y in (0.50, 0.72, 0.94):
                p.ribbon([(-W / 2, y, s * (D / 2 - 0.021)), (W / 2, y, s * (D / 2 - 0.021))], 0.007, normal=(0, 0, s), mat="prop_wire")
    rng = np.random.default_rng(7)
    for j in range(3):
        for i in range(4 if j < 2 else 3):
            for z in (-0.145, 0.145):
                if p.lod and (i + j) % 2:
                    continue
                if j == 2 and z > 0 and i == 1:
                    continue
                ball(p, (-0.375 + i * 0.25 + (0.10 if j == 2 else 0) + float(rng.uniform(-0.01, 0.01)), y0 + 0.125 + j * 0.222, z + float(rng.uniform(-0.01, 0.01))))
    p.col((0, 0.62, 0), (W, 1.10, D), "metal")


@prop("net_volleyball", lods=(12, 35, 110), ao=0.2, note="two padded posts 9.5 m apart, top of the net at 2.43 m")
def net_volleyball(p):
    X, top, bot = 4.70, 2.43, 1.43
    for s in (-1, 1):
        p.tube([(s * X, 0.0, 0), (s * X, 2.50, 0)], 0.045, 10, mat="metal_grey")
        p.cyl((s * X, 0.10, 0), (s * X, 1.90, 0), 0.10, seg=14, bevel=0.02 if p.lod == 0 else 0, mat="prop_vinyl_red")
        with p.fine():
            p.cyl((s * X, 0.0, 0), (s * X, 0.03, 0), 0.15, seg=14, mat="metal_black", caps=(False, True))
            p.box((s * (X - 0.05), 1.20, -0.12), (0.07, 0.16, 0.06), b=0.008, mat="metal_black")
            for y in (top - 0.03, bot + 0.02):
                p.tube([(s * (X - 0.04), y, 0), (s * 4.45, y, 0)], 0.004, 4, mat="metal_black", caps=False)
    W = 8.90
    for y, h in ((top - 0.035, 0.07), (bot + 0.025, 0.05)):
        for f in ("-z", "+z"):
            p.card((0, y, -0.003 if f == "-z" else 0.003), W, h, mat="prop_sign_white", face=f)
    # Strands get wider and fewer with distance so that they never get thinner than half a pixel.
    cell, w = ((0.10, 0.004), (0.20, 0.013), (0.50, 0.045))[p.lod]
    for i in range(int(W / cell) + 1):
        x = -W / 2 + i * cell
        p.ribbon([(x, top - 0.07, 0), (x, bot + 0.05, 0)], w, mat="prop_net_dark")
    k = int(round(0.88 / cell))
    for i in range(1, k):
        y = bot + 0.05 + 0.88 * i / k
        p.ribbon([(-W / 2, y, 0.0005), (W / 2, y, 0.0005)], w, mat="prop_net_dark")
    for s in (-1, 1):
        p.box((s * 4.35, 1.93, 0), (0.05, 1.0, 0.012), b=0, mat="prop_sign_white")
        with p.fine():
            p.tube([(s * 4.35, 1.43, -0.012), (s * 4.35, 3.20, -0.012)], 0.006, 5, mat="prop_vinyl_red")
        p.col((s * X, 1.25, 0), (0.18, 2.50, 0.18), "fabric")


@prop("hoop_wall", lods=(22, 60, 150), ao=0.3, ground=False, wall=0.001, note="backboard on a wall bracket: wall at z = 0, ring at 3.05 m, 1.8 m out")
def hoop_wall(p):
    zb = -1.18                                                   # front of the board
    W, H, y = 1.83, 1.07, 2.90 + 0.535
    p.box((0, y, zb + 0.02), (W - 0.06, H - 0.06, 0.014), mat="glass_clear", b=0)
    for s in (-1, 1):
        p.card((s * (W / 2 - 0.055), y, zb + 0.012), 0.05, H - 0.06, mat="paper_white")
        p.card((0, y + s * (H / 2 - 0.055), zb + 0.012), W - 0.16, 0.05, mat="paper_white")
        p.card((s * 0.28, 3.28, zb + 0.0115), 0.05, 0.45, mat="paper_white")
        p.card((0, 3.28 + s * 0.20, zb + 0.0115), 0.51, 0.05, mat="paper_white")
    frame(p, W - 0.06, H - 0.06, y, zb + 0.04, 0.03, 0.04, "metal_grey")
    p.box((0, 2.895, zb + 0.02), (W, 0.06, 0.07), mat="prop_vinyl_red", b=0.014 if p.lod == 0 else 0)
    zr = zb - 0.15 - 0.225
    p.box((0, 3.03, zb - 0.07), (0.16, 0.10, 0.14), mat="metal_red", b=0.010 if p.lod == 0 else 0)
    n = (20, 10, 6)[p.lod]
    p.tube([(0.234 * math.cos(2 * math.pi * i / n), 3.05, zr + 0.234 * math.sin(2 * math.pi * i / n)) for i in range(n)], 0.009 if p.lod < 2 else 0.016, 6, closed=True, mat="metal_red")
    k = (12, 6, 4)[p.lod]
    rows = [(0.228, 3.045), (0.185, 2.94), (0.155, 2.84), (0.135, 2.74), (0.145, 2.62)] if p.lod == 0 else [(0.228, 3.045), (0.14, 2.62)]
    for j in range(len(rows) - 1):
        for i in range(k):
            for d in (-0.5, 0.5):
                a0, a1 = 2 * math.pi * (i + 0.5 * (j % 2)) / k, 2 * math.pi * (i + 0.5 * (j % 2) + d) / k
                q0 = vec(rows[j][0] * math.cos(a0), rows[j][1], zr + rows[j][0] * math.sin(a0))
                q1 = vec(rows[j + 1][0] * math.cos(a1), rows[j + 1][1], zr + rows[j + 1][0] * math.sin(a1))
                p.ribbon([q0, q1], (0.009, 0.022, 0.045)[p.lod], normal=vec(math.cos((a0 + a1) / 2), 0.2, math.sin((a0 + a1) / 2)), mat="prop_net")
    for s in (-1, 1):
        for y0, y1 in ((3.05, 2.95), (3.85, 3.55)):
            p.tube([(s * 0.45, y0, 0), (s * 0.36, y1 if y0 < 3.5 else 3.70, zb + 0.04)], 0.030, 6, mat="metal_black", caps=False)
        p.tube([(s * 0.45, 3.85, 0), (s * 0.36, 3.02, zb + 0.05)], 0.022, 6, mat="metal_black", caps=False)
        p.box((s * 0.45, 3.45, -0.015), (0.10, 1.0, 0.03), b=0, mat="metal_black", skip="+z")
        with p.fine():
            p.rbox((s * (W / 2 - 0.02), 3.05, zb + 0.02), (0.05, 0.36, 0.08), 0.02, mat="prop_vinyl_red")
    p.col((0, 3.435, zb + 0.02), (W, H, 0.05), "glass")


# ---------------------------------------------------------------- climbing

HOLDS = ("prop_paint_yellow", "prop_vinyl_red", "plastic_blue", "prop_paint_lime", "prop_paint_orange", "prop_paint_sky", "prop_sign_white")


def hold(p, x, y, r, mat, seed, z=0.0):
    """One moulded grip on a wall in the plane z, sticking out to -Z."""
    rng = np.random.default_rng(seed)
    nu, nv = (9, 4) if p.lod == 0 else (5, 1)
    a0, sq, tilt = rng.uniform(0, 6.28), rng.uniform(0.55, 1.0), rng.uniform(-0.5, 0.5)
    deep, lip = rng.uniform(0.55, 0.95) * r, rng.uniform(0.0, 0.35)
    rings = []
    for j in range(nv + 1):
        t = j / nv
        q = []
        for i in range(nu):
            a = -2 * math.pi * i / nu
            k = r * (1 + 0.13 * math.sin(2 * a + a0) + 0.08 * math.sin(3 * a + a0 * 2)) * math.cos(t * 1.45) ** 0.75
            u, v = k * math.cos(a), k * math.sin(a) * sq
            up = lip * r * t
            q.append((x + u * math.cos(tilt) - v * math.sin(tilt), y + u * math.sin(tilt) + v * math.cos(tilt) + up, z - deep * math.sin(t * math.pi / 2)))
        rings.append(q)
    p.loft(rings, mat=mat, caps=(False, True), smooth=65)
    with p.fine():
        p.cyl((x, y + lip * r, z - deep * 0.985), (x, y + lip * r, z - deep * 1.02), 0.009, seg=6, mat="metal_black", caps=(False, True))


def _holds(p, seed, n=15):
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < n:
        q = rng.uniform(-0.9, 0.9, 2)
        if all(np.hypot(*(q - o)) > 0.30 for o in pts):
            pts.append(q)
    for i, (x, y) in enumerate(pts):
        r = float(rng.choice((0.05, 0.065, 0.08, 0.11, 0.15), p=(0.25, 0.25, 0.25, 0.17, 0.08)))
        if p.lod == 2 and r < 0.07:
            continue
        m = HOLDS[(int(seed) + (i * 5) // 6) % len(HOLDS)]
        if p.lod == 2:
            p.box((x, y, -r * 0.32), (r * 1.7, r * 1.4, r * 0.64), b=0, mat=m, skip="+z")
        else:
            hold(p, float(x), float(y), r, m, int(seed * 100 + i))


for _i, _k in enumerate(("", "_b", "_c")):
    prop("holds_climbing" + _k, lods=(11, 30, 90), ao=0.15, ground=False, wall=0.001, dirt=0.1, note="2 x 2 m of climbing holds, pivot in the middle, wall at z = 0")(lambda p, s=3 + _i * 4: _holds(p, s))


@prop("climb_machine", lods=(11, 30, 90), ao=0.5, note="revolving climbing wall; the climber is at -Z")
def climb_machine(p):
    W, H = 1.70, 3.10
    if p.lod == 2:
        return far(p, ((0, 1.62, 0.20), (1.40, 2.80, 0.30), "metal_grey"), ((-0.78, 1.55, 0.22), (0.12, 3.08, 0.46), "metal_black"), ((0.78, 1.55, 0.22), (0.12, 3.08, 0.46), "metal_black"))
    for s in (-1, 1):
        p.box((s * 0.79, 1.56, 0.22), (0.11, 3.06, 0.46), b=0.015 if p.lod == 0 else 0, mat="metal_black", rx=4)
        beam(p, [(s * 0.79, 0.045, -0.72), (s * 0.79, 0.045, 0.78)], 0.10, 0.09, "metal_black")
        beam(p, [(s * 0.79, 0.08, 0.72), (s * 0.79, 1.70, 0.40)], 0.07, 0.07, "metal_black")
    with p.at((0, 1.56, 0.17), rx=4):
        n = 9 if p.lod == 0 else 5
        for i in range(n):
            y = -1.32 + 2.64 * (i + 0.5) / n
            p.box((0, y, 0), (1.44, 2.64 / n - 0.012, 0.05), b=0.004 if p.lod == 0 else 0, mat="plastic_grey", skip="+z" if p.lod else "")
        rng = np.random.default_rng(12)
        for i in range(24):
            hold(p, -0.56 + 0.225 * (i % 6) + float(rng.uniform(-0.05, 0.05)), -1.15 + 2.3 * ((i * 7) % 24) / 24 + float(rng.uniform(-0.04, 0.04)), 0.052 if i % 5 else 0.085, HOLDS[i % 6], i, z=-0.025)
        p.box((0, 1.42, 0.02), (1.46, 0.18, 0.34), b=0.02 if p.lod == 0 else 0, mat="metal_red")
        p.text("KEEP CLIMBING", 0.095, (0, 1.42, -0.1525), mat="prop_sign_white", res=1) if p.lod == 0 else None
        p.box((0, -1.40, 0.02), (1.46, 0.14, 0.34), b=0, mat="metal_black")
    p.box((0.88, 1.35, -0.02), (0.07, 0.24, 0.18), b=0.01 if p.lod == 0 else 0, mat="plastic_black")
    p.card((0.88, 1.38, -0.112), 0.05, 0.12, mat="screen_on")
    p.rbox((0, 0.06, -0.42), (1.46, 0.12, 0.62), 0.03, mat="prop_vinyl_red") if p.lod == 0 else p.box((0, 0.06, -0.42), (1.46, 0.12, 0.62), b=0, mat="prop_vinyl_red")
    p.col((0, 1.55, 0.22), (1.68, 3.08, 0.40), "metal")
    p.col((0, 0.06, -0.42), (1.46, 0.12, 0.60), "fabric")


# ---------------------------------------------------------------- entrance

@prop("turnstile", lods=(11, 30, 70), ao=0.4, note="slim gate body with a glass wing to +X; people walk along Z; one lane is 0.62 m wide")
def turnstile(p):
    W, H, D = 0.18, 1.02, 1.25
    b = 0.012 if p.lod == 0 else 0
    p.extrude(rrect(W, D, 0.085, 4 if p.lod == 0 else (2 if p.lod == 1 else 0)), 0.0, H - 0.03, axis="y", mat="metal_grey", smooth=50, caps=(False, False))
    p.extrude(rrect(W + 0.02, D + 0.02, 0.09, 4 if p.lod == 0 else (2 if p.lod == 1 else 0)), H - 0.03, H, axis="y", bevel=b * 0.5, mat="metal_black", smooth=50)
    p.box((W / 2 + 0.16, 0.62, 0), (0.30, 0.72, 0.014), b=0, mat="glass_clear")
    if p.lod < 2:
        for s in (-1, 1):
            p.box((s * W / 2, 0.50, 0), (0.012, 0.80, 0.50), b=0.003 if p.lod == 0 else 0, mat="plastic_black", skip="+x" if s < 0 else "-x")
        p.box((W / 2 + 0.012, 0.62, 0), (0.03, 0.78, 0.045), b=0, mat="metal_black", skip="-x")
    with p.fine():
        for s, f in ((-1, "-z"), (1, "+z")):
            p.card((0, 0.80, s * (D / 2 + 0.0015)), 0.05, 0.22, mat="prop_led_green" if s < 0 else "led_red", face=f)
        p.box((0, H + 0.006, -0.42), (0.11, 0.014, 0.15), b=0.004, mat="plastic_black", skip="-y")
        p.card((0, H + 0.0135, -0.42), 0.07, 0.10, mat="led_blue", face="+y")
    p.col((0, H / 2, 0), (W + 0.02, H, D), "metal")
    p.col((W / 2 + 0.16, 0.62, 0), (0.30, 0.72, 0.03), "glass")


@prop("desk_front", lods=(13, 40, 90), ao=0.6, note="reception desk 3.6 m wide; staff at +Z")
def desk_front(p):
    W, H, D = 3.6, 1.10, 0.90
    b = 0.006 if p.lod == 0 else 0
    zf = -D / 2 + 0.06
    p.box((0, 0.05, 0.02), (W - 0.10, 0.10, D - 0.16), b=0, mat="plastic_black", skip="-y+y")
    p.box((0, 0.58, zf + 0.03), (W, 0.98, 0.06), b=b, mat="metal_red", skip="-y+y")
    p.box((0, H - 0.02, zf + 0.10), (W + 0.04, 0.04, 0.38), b=b, mat="wood_oak", grain=0)
    for s in (-1, 1):
        p.box((s * (W / 2 - 0.02), 0.44, 0.10), (0.04, 0.80 - 0.06, D - 0.24), b=0, mat="wood_oak", skip="-y")
    p.box((0, 0.74, 0.12), (W - 0.08, 0.035, D - 0.26), b=b, mat="prop_laminate_grey")
    if p.lod < 2:
        for i in range(9):
            p.box((-W / 2 + 0.2 + i * 0.4, 0.58, zf - 0.006), (0.38, 0.94, 0.014), b=b * 0.6, mat="wood_oak" if i < 2 or i > 6 else "metal_red", skip="+z", grain=1)
        p.box((0, 0.115, zf - 0.005), (W, 0.03, 0.012), b=0, mat="metal_brushed", skip="+z")
        p.text("FRONT DESK", 0.20, (0, 0.62, zf - 0.0145), mat="prop_sign_white", res=1 if p.lod else 2)
        for x in (0.95, -0.75):
            monitor(p, (x, 0.758, 0.16), ry=180)
    with p.fine():
        for x in (0.95, -0.75):
            keyboard(p, (x, 0.758, 0.36), ry=180)
        for i in range(3):
            p.box((0.10, 0.775 + i * 0.026, 0.24), (0.30, 0.024, 0.36 - 0.03 * i), b=0.004, mat="prop_sign_white", skip="-y")
        p.box((-1.45, 0.80, 0.18), (0.24, 0.10, 0.20), b=0.008, mat="plastic_black", skip="-y")
        p.box((0.05, H + 0.045, zf + 0.12), (0.24, 0.09, 0.14), b=0, mat="cardboard", skip="-y+y")
        for i in range(5):
            p.box((0.13 - i * 0.04, H + 0.075, zf + 0.12), (0.006, 0.15, 0.10), b=0, mat="paper_white", rz=-4 + 2 * i)
        p.cyl((-0.62, H, zf + 0.10), (-0.62, H + 0.02, zf + 0.10), 0.035, seg=10, mat="chrome", caps=(False, True))
        p.sphere((-0.62, H + 0.022, zf + 0.10), 0.034, 10, 6, mat="chrome", squash=(1, 0.8, 1))
    p.col((0, H / 2, zf + 0.09), (W, H, 0.30), "wood")
    p.col((0, 0.38, 0.12), (W - 0.04, 0.76, D - 0.28), "wood")
