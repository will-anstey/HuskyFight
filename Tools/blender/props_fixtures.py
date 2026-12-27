"""Room fittings: boards and screens, labs, food service, washrooms, lights, signs, gym, music and makerspace.

Wall-mounted things have their back at z = 0 and hang at their real height above y = 0. Ceiling fixtures hang below y = 0.
"""
import math
import random

import numpy as np

from props_furniture import drawers, keyboard, monitor, mug, tabletop
from props_lib import arc, bezier, circle, prop, rrect, spline, unit, variant, vec


def frame(p, w, h, cy, z, t, d, mat, b=0.003):
    """Four mitre-less bars around a w by h opening centred at height cy, front face at z - d."""
    for s in (-1, 1):
        p.box((0, cy + s * (h / 2 + t / 2), z - d / 2), (w + 2 * t, t, d), mat=mat, b=b, skip="+z")
        p.box((s * (w / 2 + t / 2), cy, z - d / 2), (t, h, d), mat=mat, b=b, skip="+z")


# ---------------------------------------------------------------- boards and screens

def _whiteboard(p):
    W, H, cy = 2.4, 1.2, 1.45
    p.box((0, cy, -0.008), (W - 0.02, H - 0.02, 0.016), mat="metal_grey", b=0, skip="+z-z")
    p.card((0, cy, -0.016), W - 0.03, H - 0.03, mat="whiteboard")
    frame(p, W - 0.05, H - 0.05, cy, 0, 0.025, 0.026, "metal_brushed")
    p.box((0, 0.862, -0.05), (1.5, 0.012, 0.075), mat="metal_brushed", b=0.003)
    p.box((0, 0.872, -0.085), (1.5, 0.018, 0.006), mat="metal_brushed", b=0.002)
    with p.fine():
        for x, m in ((-0.35, "plastic_red"), (-0.18, "plastic_blue"), (0.02, "plastic_black")):
            p.cyl((x, 0.877, -0.045), (x + 0.12, 0.877, -0.052), 0.0085, seg=7, mat="plastic_white")
            p.cyl((x + 0.12, 0.877, -0.052), (x + 0.155, 0.877, -0.054), 0.0095, seg=7, mat=m)
        p.box((0.42, 0.888, -0.045), (0.13, 0.04, 0.05), mat="fabric_grey", b=0.004)


@prop("whiteboard_wall", lods=(12, 60), ground=False, wall=0.001, dirt=0.15)
def whiteboard_wall(p):
    _whiteboard(p)


@prop("whiteboard_wall_notes", lods=(14, 60), ground=False, wall=0.001, dirt=0.15, note="whiteboard with a graph and formulas on it")
def whiteboard_wall_notes(p):
    _whiteboard(p)
    z = -0.0172
    ink = lambda pts, m: p.ribbon([(-x, y, z) for x, y in pts], 0.008, mat=m)  # noqa: E731  (x runs left to right for the reader)
    with p.fine(2):
        ink([(-0.98, 1.92), (-0.98, 1.10), (-0.10, 1.10)], "plastic_black")
    with p.fine():
        ink([(-0.96, 1.14), (-0.80, 1.17), (-0.62, 1.27), (-0.48, 1.50), (-0.38, 1.72), (-0.26, 1.80), (-0.12, 1.82)], "plastic_red")
        ink([(-0.96, 1.78), (-0.78, 1.60), (-0.56, 1.42), (-0.30, 1.28), (-0.12, 1.22)], "plastic_blue")
        ink([(-0.565, 1.10), (-0.565, 1.40)], "plastic_black")
        for s, h, x, y, m in (("P(win) = 1/40", 0.075, 0.52, 1.84, "plastic_black"), ("F = ma", 0.075, 0.33, 1.66, "plastic_blue"),
                              ("dT/dt = -kT", 0.065, 0.44, 1.49, "plastic_black"), ("Quiz FRIDAY", 0.070, 0.46, 1.27, "plastic_red")):
            p.text(s, h, (-x, y, z), mat=m)
        ink([(0.18, 1.205), (0.75, 1.215)], "plastic_red")


@prop("screen_projector", lods=(12, 70), ground=False, wall=0.001, dirt=0.1, note="pull-down screen, lowered")
def screen_projector(p):
    p.rbox((0, 2.665, -0.06), (2.60, 0.11, 0.105), 0.025, mat="metal_white")
    p.box((0, 1.755, -0.055), (2.40, 1.71, 0.004), mat="plastic_black", b=0)
    p.card((0, 1.78, -0.0575), 2.30, 1.60, mat="paper_white")
    p.cyl((-1.21, 0.90, -0.055), (1.21, 0.90, -0.055), 0.014, seg=8, mat="metal_white")
    with p.fine():
        p.tube([(-0.05, 0.89, -0.055), (0, 0.84, -0.055), (0.05, 0.89, -0.055)], 0.004, 4, mat="plastic_black", caps=False)


@prop("screen_projector_on", lods=(12, 70), ground=False, wall=0.001, dirt=0.1, note="pull-down screen showing slides")
def screen_projector_on(p):
    screen_projector(p)
    p.card((0, 1.78, -0.0585), 2.26, 1.42, mat="screen_on")


def _tv(p, face):
    p.box((0, 1.5, -0.012), (0.50, 0.40, 0.024), mat="plastic_black", b=0.004, skip="+z")
    p.box((0, 1.5, -0.045), (1.45, 0.85, 0.045), mat="plastic_black", b=0.007)
    p.card((0, 1.504, -0.0682), 1.41, 0.80, mat=face)
    with p.fine():
        p.card((0, 1.089, -0.0682), 0.05, 0.007, mat="plastic_grey")


@prop("screen_tv", lods=(12, 70), ground=False, wall=0.001, dirt=0.05)
def screen_tv(p):
    _tv(p, "screen_storm")


@prop("screen_tv_off", lods=(12, 70), ground=False, wall=0.001, dirt=0.05)
def screen_tv_off(p):
    _tv(p, "screen_off")


@prop("podium", lods=(12, 60), note="lectern; the speaker stands at +Z")
def podium(p):
    W, D = 0.66, 0.52
    p.box((0, 0.03, -0.01), (W - 0.06, 0.06, D - 0.08), mat="plastic_black", b=0.004, skip="-y")
    p.box((0, 0.572, -D / 2 + 0.02), (W, 1.024, 0.03), mat="wood_panel_walnut", b=0.005, grain=1)
    for s in (-1, 1):
        # Side cheeks follow the slope of the desk.
        o = [(-D / 2 + 0.035, 0.06), (D / 2, 0.06), (D / 2, 0.93), (-D / 2 + 0.035, 1.07)]
        p.extrude(o, s * (W / 2 - 0.025), s * W / 2, axis="x", bevel=0.004, mat="wood_panel_walnut", grain=1)
    p.box((0, 0.50, 0.03), (W - 0.05, 0.02, D - 0.10), mat="wood_panel_walnut", b=0.002)
    p.box((0, 1.022, 0.0), (W + 0.05, 0.026, D + 0.06), mat="wood_panel_walnut", b=0.007, rx=15, grain=0)
    p.box((0, 0.972, D / 2 + 0.028), (W, 0.022, 0.018), mat="wood_panel_walnut", b=0.004, rx=15, grain=0)
    with p.fine():
        p.box((0.0, 0.8, -D / 2 + 0.002), (W - 0.12, 0.10, 0.008), mat="metal_black", b=0.002, skip="+z")
        p.text("NORTHEASTERN", 0.036, (0, 0.8, -D / 2 - 0.0035), mat="paper_white")
        with p.at((0, 1.037, 0.0), rx=15):
            p.box((-0.06, 0.004, 0.02), (0.30, 0.006, 0.21), mat="paper_white", b=0, skip="-y", ry=2)
    p.tube([(0.22, 1.09, -0.20), (0.22, 1.24, -0.20), (0.16, 1.33, -0.08)], 0.006, 5, bend=0.09, n=3, mat="metal_black")
    with p.fine():
        p.cyl((0.165, 1.322, -0.09), (0.135, 1.352, -0.03), 0.014, seg=8, bevel=0.004, mat="metal_black")
    p.col((0, 0.52, 0), (W - 0.04, 1.02, D - 0.06), "wood")


# ---------------------------------------------------------------- laboratories

def bottle(p, c, r, h, mat, seg=8):
    cap = "prop_liquid_cap" if mat.startswith("prop_liquid") else "plastic_white"
    with p.at(c):
        p.lathe([(r, 0), (r, h * 0.62), (r * 0.40, h * 0.82), (r * 0.40, h * 0.88)], seg=seg, mat=mat, smooth=62)
        p.lathe([(r * 0.46, h * 0.86), (r * 0.46, h), (0, h)], seg=5, mat=cap)


def flask(p, c, r, h, liquid):
    """Conical flask with some liquid in it."""
    with p.at(c):
        p.lathe([(0, 0.002), (r, 0.002), (r * 0.62, h * 0.38), (0, h * 0.38)], seg=9, mat=liquid)
        with p.fine():
            p.lathe([(r * 1.04, 0), (r * 0.26, h * 0.72), (r * 0.26, h * 0.95), (r * 0.32, h)], seg=9, mat="glass_clear")


@prop("lab_bench", lods=(13, 60), note="island with black resin tops, casework on both long sides, a sink and a reagent shelf")
def lab_bench(p):
    W, D, H = 3.0, 1.5, 0.92
    p.box((0, H - 0.016, 0), (W, 0.032, D), mat="prop_epoxy_black", b=0.004)
    p.box((0, 0.05, 0), (W - 0.12, 0.10, D - 0.20), mat="plastic_black", b=0, skip="-y+y")
    # Casework: two cabinets a side with knee space between them.
    for f in (-1, 1):
        for x, kind in ((-0.98, 4), (0.98, 0)):
            z = f * (D / 4 - 0.035)
            w = 0.92
            p.box((x, 0.10 + 0.392, z), (w, 0.784, D / 2 - 0.09), mat="metal_white", b=0.003, skip="+y-y" + ("+z" if f < 0 else "-z"))
            zf = z + f * (D / 4 - 0.045 + 0.009)
            if kind:
                for i in range(4):
                    y = 0.115 + 0.196 * i
                    with p.fine():
                        p.box((x, y + 0.093, zf), (w - 0.02, 0.186, 0.018), mat="metal_white", b=0.003, skip="-z" if f > 0 else "+z")
                    with p.fine():
                        p.box((x, y + 0.13, zf + f * 0.024), (0.18, 0.011, 0.022), mat="metal_brushed", b=0.003)
            else:
                with p.fine():
                    for s in (-1, 1):
                        p.box((x + s * w / 4, 0.385, zf), (w / 2 - 0.012, 0.54, 0.018), mat="metal_white", b=0.003, skip="-z" if f > 0 else "+z")
                    p.box((x, 0.772, zf), (w - 0.02, 0.20, 0.018), mat="metal_white", b=0.003, skip="-z" if f > 0 else "+z")
                with p.fine():
                    p.box((x, 0.80, zf + f * 0.024), (0.18, 0.011, 0.022), mat="metal_brushed", b=0.003)
                    for s in (-1, 1):
                        p.box((x + s * 0.05, 0.56, zf + f * 0.024), (0.011, 0.14, 0.022), mat="metal_brushed", b=0.003)
    p.box((0, 0.49, 0), (1.06, 0.76, 0.05), mat="metal_white", b=0, skip="-y+y")
    # Service spine and reagent shelf.
    p.box((0, H + 0.045, 0), (2.1, 0.09, 0.12), mat="metal_white", b=0.006, skip="-y")
    for x in (-1.0, 0.0, 1.0) if p.lod == 0 else (-1.0, 1.0):
        p.box((x, H + 0.32, 0), (0.035, 0.50, 0.05), mat="metal_brushed", b=0.004, skip="-y")
    for y in (H + 0.30, H + 0.56):
        p.box((0, y, 0), (2.1, 0.022, 0.30), mat="prop_epoxy_black", b=0.003)
        with p.fine():
            for f in (-1, 1):
                p.tube([(-1.04, y + 0.05, f * 0.145), (1.04, y + 0.05, f * 0.145)], 0.004, 3, mat="chrome", caps=False)
    r = p.rng
    mats = ("prop_liquid_amber", "plastic_white", "prop_liquid_blue", "plastic_white", "plastic_red", "prop_liquid_amber")
    with p.fine():
        for y in (H + 0.311, H + 0.571):
            x = -0.98
            while x < 0.98:
                rr = r.uniform(0.032, 0.052)
                bottle(p, (x + rr, y, r.uniform(-0.07, 0.07)), rr, r.uniform(0.13, 0.20), r.choice(mats), seg=6)
                x += 2 * rr + r.uniform(0.05, 0.26)
        for f in (-1, 1):
            for x in (-0.7, -0.25, 0.25, 0.7):
                p.card((x, H + 0.05, f * 0.0612), 0.075, 0.045, mat="plastic_grey", face="-z" if f < 0 else "+z")
            p.cyl((0.48, H + 0.0, f * 0.24), (0.48, H + 0.10, f * 0.24), 0.018, seg=8, mat="chrome")
            p.box((0.48, H + 0.105, f * 0.24), (0.075, 0.018, 0.014), mat="prop_paint_yellow", b=0.003)
        flask(p, (-0.95, H, -0.42), 0.055, 0.15, "prop_liquid_blue")
        flask(p, (-0.78, H, -0.36), 0.042, 0.12, "prop_liquid_amber")
        flask(p, (0.30, H, 0.44), 0.055, 0.15, "prop_liquid_red")
        p.box((-0.35, H + 0.05, 0.46), (0.24, 0.07, 0.10), mat="plastic_blue", b=0.004, skip="-y", ry=12)
        p.box((0.95, H + 0.008, -0.45), (0.22, 0.014, 0.28), mat="paper_white", b=0, skip="-y", ry=-9)
    with p.only(1):
        for y in (H + 0.311, H + 0.571):
            p.box((0, y + 0.06, 0), (1.9, 0.12, 0.08), mat="plastic_white", skip="-y")
    # Sink at the +X end.
    p.box((W / 2 - 0.26, H + 0.0012, 0), (0.36, 0.002, 0.46), mat="metal_brushed", b=0, skip="-y")
    with p.fine():
        p.box((W / 2 - 0.26, H + 0.0022, 0), (0.31, 0.002, 0.41), mat="metal_black", b=0, skip="-y")
    p.tube([(W / 2 - 0.05, H, 0), (W / 2 - 0.05, H + 0.32, 0), (W / 2 - 0.22, H + 0.32, 0), (W / 2 - 0.22, H + 0.22, 0)], 0.011, 6, bend=0.08, n=4, mat="chrome")
    p.col((0, H / 2, 0), (W - 0.06, H, D - 0.08), "metal")
    p.col((0, H + 0.33, 0), (2.1, 0.60, 0.22), "metal")


@prop("fume_hood", lods=(13, 60), ao=0.6, note="sash half open, lit inside")
def fume_hood(p):
    W, D, H = 1.5, 0.85, 2.3
    zf, zb = -D / 2, D / 2
    p.box((0, 0.05, 0.03), (W - 0.06, 0.10, D - 0.14), mat="plastic_black", b=0, skip="-y+y")
    p.box((0, 0.48, 0.02), (W, 0.76, D - 0.10), mat="metal_white", b=0.004, skip="+y")
    for i, s in enumerate((-1.5, -0.5, 0.5, 1.5)):
        x = s * W / 4
        with p.fine():
            p.box((x, 0.48, zf + 0.062), (W / 4 - 0.012, 0.73, 0.02), mat="metal_white" if i < 2 else "prop_paint_yellow", b=0.004, skip="+z")
        p.box((x + (0.13 if i % 2 == 0 else -0.13), 0.70, zf + 0.040), (0.012, 0.14, 0.022), mat="metal_brushed", b=0.003)
    p.box((0, 0.885, -0.005), (W, 0.05, D), mat="prop_epoxy_black", b=0.005)
    p.box((0, 0.922, zf + 0.03), (W - 0.24, 0.018, 0.075), mat="metal_brushed", b=0.006, rx=-8)
    for s in (-1, 1):
        p.box((s * (W / 2 - 0.06), 1.46, 0.0), (0.12, 1.10, D), mat="metal_white", b=0.006, skip="-y+y")
        with p.fine():
            for j, m in enumerate(("prop_paint_yellow", "prop_paint_blue", "plastic_red")):
                p.cyl((s * (W / 2 - 0.06), 1.12 + 0.11 * j, zf), (s * (W / 2 - 0.06), 1.12 + 0.11 * j, zf - 0.035), 0.021, seg=8, bevel=0.004, mat=m, caps=(False, True))
    p.box((0, 2.15, 0.0), (W, 0.30, D), mat="metal_white", b=0.008)
    # Lined chamber with slotted baffle and a tube light.
    p.box((0, 1.46, zb - 0.03), (W - 0.24, 1.10, 0.02), mat="metal_grey", b=0, skip="+z")
    with p.fine():
        for y in (1.02, 1.45, 1.86):
            p.card((0, y, zb - 0.0412), W - 0.30, 0.022, mat="plastic_black")
    p.quad((0.45, 1.997, -0.12), (0.45, 1.997, 0.02), (-0.45, 1.997, 0.02), (-0.45, 1.997, -0.12), mat="light_panel")
    p.socket("light", (0, 1.98, -0.05), down=True)
    # Sash.
    p.box((0, 1.655, zf + 0.055), (W - 0.26, 0.66, 0.006), mat="glass_clear", b=0)
    p.box((0, 1.315, zf + 0.052), (W - 0.24, 0.035, 0.030), mat="metal_brushed", b=0.006)
    with p.fine():
        flask(p, (-0.32, 0.912, 0.10), 0.06, 0.17, "prop_liquid_blue")
        flask(p, (-0.10, 0.912, 0.16), 0.05, 0.14, "prop_liquid_amber")
        p.cyl((0.28, 0.912, 0.14), (0.28, 0.926, 0.14), 0.07, seg=10, mat="metal_grey")
        p.cyl((0.28, 0.92, 0.14), (0.28, 1.48, 0.14), 0.006, seg=5, mat="chrome", caps=(False, True))
        bottle(p, (0.42, 0.912, 0.02), 0.045, 0.21, "prop_liquid_amber")
        p.card((W / 2 - 0.06, 1.62, zf - 0.0012), 0.07, 0.10, mat="plastic_black")
        p.card((W / 2 - 0.06, 1.64, zf - 0.0022), 0.05, 0.022, mat="prop_led_green")
    p.col((0, 0.455, 0), (W - 0.02, 0.91, D - 0.04), "metal")
    p.col((0, 1.60, 0.16), (W - 0.02, 1.38, D - 0.36), "metal")


@prop("lab_equipment", lods=(11, 50), note="cart with a centrifuge, a microscope and a power supply")
def lab_equipment(p):
    W, D = 0.95, 0.55
    for sx in (-1, 1):
        foot = 0.08 if p.lod == 0 else 0.0
        p.tube([(sx * (W / 2 - 0.02), foot, -D / 2 + 0.03), (sx * (W / 2 - 0.02), 0.94, -D / 2 + 0.03), (sx * (W / 2 - 0.02), 0.94, D / 2 - 0.03), (sx * (W / 2 - 0.02), foot, D / 2 - 0.03)],
               0.013, 6, bend=0.06 if p.lod == 0 else 0, n=2, mat="metal_brushed")
        with p.fine():
            for sz in (-1, 1):
                x, z = sx * (W / 2 - 0.02), sz * (D / 2 - 0.03)
                p.cyl((x - 0.012, 0.04, z), (x + 0.012, 0.04, z), 0.04, seg=10, mat="rubber_black", bevel=0.004)
    for y in (0.24, 0.80):
        p.box((0, y, 0), (W - 0.05, 0.025, D - 0.05), mat="metal_brushed", b=0.005)
    # Centrifuge.
    with p.at((-0.24, 0.8125, 0.0)):
        p.rbox((0, 0.13, 0.0), (0.38, 0.26, 0.44), 0.035, mat="plastic_white", skip="-y")
        p.lathe([(0.15, 0.0), (0.145, 0.03), (0.11, 0.055), (0, 0.065)], seg=14, mat="plastic_grey", c=(0, 0.255, 0.04), tol=0.03)
        with p.fine():
            p.box((0, 0.11, -0.222), (0.26, 0.09, 0.008), mat="plastic_black", b=0.002, skip="+z", rx=0)
            p.card((-0.05, 0.12, -0.2275), 0.10, 0.045, mat="prop_led_green")
            p.cyl((0.08, 0.115, -0.22), (0.08, 0.115, -0.245), 0.018, seg=8, bevel=0.003, mat="plastic_grey", caps=(False, True))
    # Microscope: the eyepieces face the user at -Z.
    with p.at((0.25, 0.8125, 0.02)):
        p.box((0, 0.025, 0.0), (0.17, 0.05, 0.26), mat="plastic_white", b=0.010, skip="-y")
        p.box((0, 0.19, 0.095), (0.075, 0.30, 0.06), mat="plastic_white", b=0.010, skip="-y")
        p.box((0, 0.34, 0.02), (0.085, 0.07, 0.20), mat="plastic_white", b=0.012)
        p.box((0, 0.165, -0.015), (0.15, 0.014, 0.14), mat="plastic_black", b=0.003)
        with p.fine():
            p.cyl((0, 0.305, -0.015), (0, 0.275, -0.015), 0.034, seg=10, mat="plastic_black")
            for a in (-0.5, 0.5):
                p.cyl((0.014 * a * 2, 0.28, -0.02), (0.022 * a * 2, 0.215, -0.018), 0.010, seg=7, mat="chrome")
            for s in (-1, 1):
                p.cyl((s * 0.028, 0.345, -0.06), (s * 0.028, 0.405, -0.155), 0.014, seg=8, mat="plastic_black")
                p.cyl((s * 0.04, 0.12, 0.095), (s * 0.062, 0.12, 0.095), 0.024, seg=10, bevel=0.004, mat="plastic_black")
    # Bench supply and a carboy below.
    p.box((-0.18, 0.34, 0.0), (0.42, 0.17, 0.36), mat="metal_grey", b=0.006, skip="-y")
    with p.fine():
        p.card((-0.24, 0.355, -0.1812), 0.14, 0.05, mat="prop_led_amber")
        for i in range(3):
            p.cyl((-0.08 + 0.05 * i, 0.32, -0.18), (-0.08 + 0.05 * i, 0.32, -0.20), 0.013, seg=7, mat=("plastic_red", "plastic_black", "plastic_blue")[i], caps=(False, True))
    with p.only(1):
        p.box((0.24, 0.38, 0), (0.2, 0.26, 0.2), mat="plastic_white", skip="-y")
    with p.fine():
        p.lathe([(0, 0), (0.105, 0), (0.115, 0.02), (0.115, 0.20), (0.07, 0.265), (0.03, 0.285), (0.03, 0.315), (0, 0.315)], seg=12, mat="plastic_white", c=(0.24, 0.2525, 0.0))
    p.col((0, 0.41, 0), (W - 0.06, 0.82, D - 0.06), "metal")
    p.col((-0.24, 0.96, 0), (0.36, 0.30, 0.40), "plastic")


# ---------------------------------------------------------------- food service and appliances

@prop("counter_food", lods=(12, 60), note="servery with pans, tray rail and sneeze guard; customers at -Z")
def counter_food(p):
    W, D = 1.8, 0.80
    zf = -D / 2 + 0.14
    p.box((0, 0.05, 0.05), (W - 0.04, 0.10, D - 0.24), mat="plastic_black", b=0, skip="-y+y")
    p.box((0, 0.49, 0.07), (W, 0.78, D - 0.14), mat="wood_panel_oak", b=0.004, skip="+y", grain=1)
    with p.fine():
        for i in range(3):
            p.box(((i - 1) * 0.595, 0.49, zf - 0.006), (0.575, 0.70, 0.014), mat="metal_red", b=0.004, skip="+z")
    with p.only(1):
        p.card((0, 0.49, zf - 0.013), W - 0.03, 0.70, mat="metal_red")
    p.box((0, 0.905, 0.05), (W, 0.05, D - 0.08), mat="metal_brushed", b=0.006)
    for i in range(3):
        p.tube([(-W / 2 + 0.03, 0.86, zf - 0.05 - 0.07 * i), (W / 2 - 0.03, 0.86, zf - 0.05 - 0.07 * i)], 0.011, 6, mat="chrome", caps=p.lod == 0)
    with p.fine():
        for x in (-0.7, 0, 0.7):
            p.box((x, 0.835, zf - 0.10), (0.025, 0.03, 0.22), mat="metal_brushed", b=0.004)
    # Pans with food.
    food = ("prop_fabric_gold", "prop_paint_lime", "prop_fabric_rust", "prop_paint_cream")
    for i in range(4):
        x = (i - 1.5) * 0.42
        p.box((x, 0.9315, 0.08), (0.37, 0.004, 0.46), mat="metal_black", b=0, skip="-y")
        with p.fine():
            for s in (-1, 1):
                p.box((x + s * 0.178, 0.936, 0.08), (0.014, 0.012, 0.46), mat="chrome", b=0.003, skip="-y")
                p.box((x, 0.936, 0.08 + s * 0.223), (0.342, 0.012, 0.014), mat="chrome", b=0.003, skip="-y")
            p.rbox((x, 0.936, 0.08), (0.335, 0.03, 0.42), 0.012, crown=0.012, sub=(1, 0, 1), mat=food[i], skip="-y")
    # Sneeze guard.
    for s in (-1, 1):
        x = s * (W / 2 - 0.05)
        p.tube([(x, 0.93, 0.20), (x, 1.44, 0.20), (x, 1.44, -0.10)], 0.013, 6, bend=0.05, n=2, mat="chrome")
    p.box((0, 1.455, 0.05), (W - 0.04, 0.010, 0.34), mat="glass_clear", b=0)
    p.quad((W / 2 - 0.05, 1.45, -0.115), (W / 2 - 0.05, 1.10, -0.215), (-W / 2 + 0.05, 1.10, -0.215), (-W / 2 + 0.05, 1.45, -0.115), mat="glass_clear")
    p.quad((-W / 2 + 0.05, 1.45, -0.112), (-W / 2 + 0.05, 1.10, -0.212), (W / 2 - 0.05, 1.10, -0.212), (W / 2 - 0.05, 1.45, -0.112), mat="glass_clear")
    p.col((0, 0.465, 0.03), (W, 0.93, D - 0.14), "metal")
    p.col((0, 1.28, 0.02), (W - 0.06, 0.34, 0.28), "glass")


def till(p, H):
    """Touch screen, card reader and receipt printer on a counter top at height H."""
    with p.at((-0.05, H, 0.05)):
        p.box((0, 0.012, 0.03), (0.20, 0.024, 0.20), mat="plastic_black", b=0.006, skip="-y")
        p.box((0, 0.10, 0.05), (0.05, 0.18, 0.035), mat="plastic_black", b=0.006)
        with p.at((0, 0.22, 0.02), rx=-14):
            p.box((0, 0, 0.012), (0.37, 0.26, 0.030), mat="plastic_black", b=0.007)
            p.card((0, 0.002, -0.0035), 0.335, 0.222, mat="screen_on")
    with p.at((0.24, H, -0.10), rx=0, ry=-10):
        p.box((0, 0.045, 0), (0.075, 0.05, 0.16), mat="plastic_black", b=0.010, rx=-20)
        with p.fine():
            p.box((0, 0.012, 0.0), (0.09, 0.024, 0.11), mat="plastic_grey", b=0.005, skip="-y")
            with p.at((0, 0.045, 0), rx=-20):
                p.box((0, 0.0268, -0.040), (0.055, 0.002, 0.045), mat="screen_on", b=0, skip="-y")
    with p.fine():
        p.box((-0.27, H + 0.055, 0.12), (0.13, 0.11, 0.16), mat="plastic_white", b=0.010, skip="-y")
        p.box((-0.27, H + 0.112, 0.06), (0.08, 0.05, 0.002), mat="paper_white", b=0, rx=20)


@prop("register", lods=(10, 50), note="checkout stand with a touch screen and card reader")
def register(p):
    W, D, H = 0.70, 0.55, 0.92
    p.box((0, 0.045, 0.02), (W - 0.06, 0.09, D - 0.08), mat="plastic_black", b=0, skip="-y+y")
    p.box((0, 0.49, 0), (W, 0.80, D - 0.03), mat="wood_panel_oak", b=0.005, skip="+y", grain=1)
    p.box((0, H - 0.018, 0), (W + 0.04, 0.036, D + 0.02), mat="prop_laminate_grey", b=0.006)
    with p.fine():
        p.box((0, 0.76, -D / 2 + 0.008), (W - 0.10, 0.12, 0.016), mat="metal_black", b=0.003, skip="+z")
    till(p, H)
    p.col((0, H / 2, 0), (W, H, D - 0.02), "wood")


@prop("kiosk_info", lods=(12, 80), note="free-standing board with the campus map")
def kiosk_info(p):
    from props_outdoor import campus_map      # that module needs this one while it loads
    p.box((0, 0.012, 0), (0.70, 0.024, 0.40), mat="metal_black", b=0.006, skip="-y")
    p.box((0, 0.82, 0.02), (0.66, 1.56, 0.11), mat="metal_black", b=0.012, skip="-y")
    campus_map(p, (0, 0.99, -0.0365), 0.56, 1.14)
    with p.fine():
        p.text("CAMPUS MAP", 0.042, (0, 1.521, -0.0395), mat="paper_white")
        p.box((0, 0.27, -0.038), (0.56, 0.24, 0.006), mat="metal_brushed", b=0.002, skip="+z")
    p.col((0, 0.80, 0.02), (0.64, 1.60, 0.12), "metal")


@prop("printer", lods=(11, 50), note="office multifunction copier")
def printer(p):
    W, D, H = 0.62, 0.66, 1.02
    p.box((0, 0.035, 0), (W - 0.06, 0.07, D - 0.08), mat="plastic_black", b=0, skip="-y+y")
    p.box((0, 0.36, 0.0), (W, 0.60, D), mat="plastic_grey", b=0.010)
    with p.fine():
        for i in range(3):
            y = 0.17 + 0.185 * i
            p.box((0, y, -D / 2 - 0.004), (W - 0.03, 0.170, 0.022), mat="plastic_white", b=0.005, skip="+z")
            p.box((0, y + 0.045, -D / 2 - 0.016), (0.16, 0.022, 0.010), mat="plastic_black", b=0.003, skip="+z")
    with p.only(1):
        p.card((0, 0.355, -D / 2 - 0.004), W - 0.03, 0.55, mat="plastic_white")
    p.box((0.05, 0.725, 0.04), (W - 0.10, 0.14, D - 0.08), mat="plastic_black", b=0.004, skip="-y+y")
    p.box((0, 0.86, 0.0), (W, 0.13, D), mat="plastic_white", b=0.010)
    p.box((0.02, 0.98, 0.05), (W - 0.06, 0.12, D - 0.12), mat="plastic_grey", b=0.018, skip="-y")
    p.box((0.12, 1.055, 0.06), (0.30, 0.020, 0.36), mat="plastic_white", b=0.004, rz=-10)
    with p.fine():
        p.box((0.05, 0.672, -0.05), (0.30, 0.018, 0.30), mat="paper_white", b=0, skip="-y")
        p.box((-W / 2 + 0.14, 0.935, -D / 2 + 0.02), (0.26, 0.022, 0.18), mat="plastic_black", b=0.006, rx=-22)
    with p.at((-W / 2 + 0.14, 0.948, -D / 2 + 0.015), rx=-22):
        p.box((0, 0.001, 0), (0.17, 0.003, 0.11), mat="screen_on", b=0, skip="-y")
    p.col((0, H / 2, 0), (W, H, D - 0.02), "plastic")


@prop("fridge", lods=(11, 60), note="top-freezer kitchen refrigerator")
def fridge(p):
    W, D, H = 0.76, 0.72, 1.75
    p.box((0, 0.04, 0.03), (W - 0.04, 0.08, D - 0.10), mat="plastic_black", b=0, skip="-y+y")
    p.box((0, 0.08 + (H - 0.08) / 2, 0.035), (W, H - 0.08, D - 0.09), mat="metal_white", b=0.006)
    for y, h in ((0.66, 1.13), (1.49, 0.49)):
        p.rbox((0, y, -D / 2 + 0.036), (W - 0.004, h, 0.065), 0.016, mat="metal_white")
    for y0, y1 in ((0.80, 1.18), (1.30, 1.52)):
        p.tube([(0.32, y0, -D / 2 + 0.01), (0.32, y0, -D / 2 - 0.035), (0.32, y1, -D / 2 - 0.035), (0.32, y1, -D / 2 + 0.01)], 0.011, 6, bend=0.02, n=2, mat="metal_brushed", caps=False)
    with p.fine():
        # Magnets and a note.
        for i, (x, y, m) in enumerate(((-0.14, 1.52, "plastic_red"), (0.02, 1.43, "plastic_blue"), (-0.2, 1.02, "prop_paint_yellow"))):
            p.cyl((x, y, -D / 2 + 0.004), (x, y, -D / 2 - 0.004), 0.014, seg=8, mat=m, caps=(False, True))
        p.card((-0.2, 0.93, -D / 2 + 0.0022), 0.14, 0.20, mat="paper_white")
    p.col((0, H / 2, 0), (W - 0.02, H, D - 0.03), "metal")


@prop("washer", lods=(11, 50), note="front-loading washer")
def washer(p):
    W, D, H = 0.69, 0.74, 0.98
    p.box((0, H / 2 + 0.01, 0.0), (W, H - 0.02, D), mat="metal_white", b=0.010, skip="-y")
    p.box((0, H - 0.075, -D / 2 - 0.004), (W - 0.02, 0.13, 0.012), mat="plastic_grey", b=0.004, skip="+z")
    y, z = 0.50, -D / 2
    with p.at((0, y, z), rx=-90):
        p.lathe([(0.165, 0.0), (0.225, 0.0), (0.225, 0.022), (0.205, 0.040), (0.170, 0.036), (0.155, 0.012)], seg=20, mat="chrome")
        p.lathe([(0.158, 0.012), (0.10, 0.034), (0, 0.044)], seg=16, mat="prop_glass_dark")
    p.box((-0.235, y, z - 0.032), (0.022, 0.10, 0.030), mat="plastic_grey", b=0.005)
    with p.fine():
        p.cyl((0.18, H - 0.075, z - 0.008), (0.18, H - 0.075, z - 0.040), 0.032, seg=12, bevel=0.005, mat="plastic_white", caps=(False, True))
        p.card((0.02, H - 0.072, z - 0.0106), 0.11, 0.045, mat="prop_led_amber")
        p.box((-0.215, H - 0.078, z - 0.012), (0.18, 0.085, 0.010), mat="plastic_white", b=0.003, skip="+z")
        p.box((0, 0.085, z - 0.003), (W - 0.04, 0.12, 0.010), mat="plastic_grey", b=0.003, skip="+z")
    p.col((0, H / 2, 0), (W - 0.02, H, D - 0.02), "metal")


# ---------------------------------------------------------------- washrooms

def _basin(p, x, z, y):
    """Under-counter bowl: a dark rim line and a dished porcelain oval."""
    n = 18 if p.lod == 0 else 8
    rings = []
    for rx, rz, dy in ((0.215, 0.155, 0.002), (0.20, 0.14, 0.0025), (0.17, 0.115, -0.055), (0.09, 0.06, -0.10)):
        rings.append([(x + rx * math.cos(a), y + dy, z - rz * math.sin(a)) for a in (2 * math.pi * i / n for i in range(n))])
    p.loft(rings[:2], mat="chrome", caps=(False, False))
    p.loft(rings[1:], mat="prop_porcelain", caps=(False, True), smooth=60)
    with p.fine():
        p.cyl((x, y - 0.099, z), (x, y - 0.094, z), 0.018, seg=8, mat="chrome", caps=(False, True))


@prop("sink_counter", lods=(11, 50), note="two basins in a stone counter; back to the wall")
def sink_counter(p):
    W, D, y = 1.5, 0.55, 0.86
    # The top is pieced around the basins so that they can sink into it.
    ys = y - 0.02
    x0 = (-0.375, 0.375)
    if p.lod:
        p.box((0, ys, 0), (W, 0.04, D), mat="granite_dark")
        for x in x0:
            p.box((x, y + 0.001, -0.04), (0.40, 0.003, 0.28), mat="prop_porcelain", skip="-y")
    else:
        n = 18
        for sx in x0:
            outer = [(sx - 0.375, -D / 2), (sx + 0.375, -D / 2), (sx + 0.375, D / 2), (sx - 0.375, D / 2)]
            ring, sq = [], []
            for i in range(n):
                a = 2 * math.pi * i / n
                c, s = math.cos(a), math.sin(a)
                ring.append((sx + 0.215 * c, y, -0.04 - 0.155 * s))
                k = min(0.375 / max(abs(c), 1e-6), ((D / 2 + 0.04) if s < 0 else (D / 2 - 0.04)) / max(abs(s), 1e-6))
                sq.append((sx + k * c, y, -0.04 - k * s))
            v = sq + ring + [(q[0], y, q[1]) for q in outer]
            f = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
            # Corner fillers.
            for q in range(4):
                cx, cz = outer[q]
                best = sorted(range(n), key=lambda i: math.hypot(sq[i][0] - cx, sq[i][2] - cz))[:2]
                a, b = sorted(best)
                if b - a > 1:
                    a, b = b, a
                f.append((a, 2 * n + q, b))
            fixed = []
            for t in f:
                q = np.array([v[i] for i in t])
                fixed.append(t if np.cross(q[1] - q[0], q[2] - q[0])[1] > 0 else t[::-1])
            p.add(np.array(v), fixed, mat="granite_dark")
        p.box((0, ys, 0), (W, 0.04, D), mat="granite_dark", b=0.004, skip="+y")
        for x in x0:
            _basin(p, x, -0.04, y)
    p.box((0, y + 0.05, D / 2 - 0.01), (W, 0.10, 0.02), mat="granite_dark", b=0.003, skip="-y+z")
    p.box((0, y - 0.13, -D / 2 + 0.02), (W, 0.18, 0.02), mat="granite_dark", b=0.003)
    for s in (-1, 1):
        p.box((s * (W / 2 - 0.02), 0.42, 0.02), (0.03, 0.84, D - 0.06), mat="metal_grey", b=0.003, skip="+y")
    for x in x0:
        p.tube([(x, y, 0.17), (x, y + 0.13, 0.17), (x, y + 0.13, 0.03), (x, y + 0.09, 0.02)], 0.012, 6, bend=0.05, n=3, mat="chrome")
        with p.fine():
            p.cyl((x, y, 0.17), (x, y + 0.012, 0.17), 0.026, seg=10, mat="chrome", caps=(False, True))
            p.cyl((x, 0.62, 0.0), (x, 0.76, 0.0), 0.02, seg=8, mat="chrome", caps=(False, False))
            p.tube([(x, 0.62, 0.0), (x, 0.56, 0.0), (x, 0.56, 0.26)], 0.018, 6, bend=0.04, n=2, mat="chrome", caps=False)
    with p.fine():
        p.cyl((0, y, 0.12), (0, y + 0.13, 0.12), 0.032, seg=10, bevel=0.008, mat="plastic_white", caps=(False, True))
        p.tube([(0, y + 0.13, 0.12), (0, y + 0.165, 0.12), (0, y + 0.165, 0.07)], 0.006, 5, mat="chrome")
    p.col((0, 0.72, 0), (W, 0.30, D - 0.02), "tile")
    for s in (-1, 1):
        p.col((s * (W / 2 - 0.02), 0.30, 0), (0.05, 0.60, D - 0.06), "metal")


@prop("toilet", lods=(10, 40), note="floor-mounted bowl with a flush valve; back to the wall")
def toilet(p):
    n = 16 if p.lod == 0 else 8

    def ring(y, cz, rx, zf, zb):
        """Egg-shaped section reaching zf in front of cz and zb behind it."""
        out = []
        for i in range(n):
            a = 2 * math.pi * i / n
            c, s = math.cos(a), math.sin(a)
            out.append((rx * c, y, cz - s * (zf if s > 0 else zb)))
        return out
    body = [ring(0, 0.06, 0.115, 0.21, 0.24), ring(0.03, 0.06, 0.110, 0.205, 0.235), ring(0.17, 0.05, 0.105, 0.20, 0.24), ring(0.27, 0.0, 0.150, 0.27, 0.27),
            ring(0.35, -0.02, 0.180, 0.315, 0.28), ring(0.395, -0.02, 0.185, 0.325, 0.28)]
    if p.lod:
        body = [body[0], body[2], body[5]]
    p.loft(body, mat="prop_porcelain", caps=(False, False), smooth=60)
    rim = [ring(0.395, -0.02, 0.185, 0.325, 0.28), ring(0.397, -0.03, 0.128, 0.245, 0.17), ring(0.30, -0.04, 0.105, 0.19, 0.13), ring(0.20, -0.03, 0.05, 0.08, 0.07)]
    p.loft(rim, mat="prop_porcelain", caps=(False, True), smooth=50)
    # Open-front seat.
    a0 = [math.radians(a) for a in ((112, 135, 160, 185, 210, 240, 270, 300, 330, 355, 380, 405, 428) if p.lod == 0 else (112, 185, 270, 355, 428))]
    path = [(0.156 * math.cos(a), 0.412, -0.025 - math.sin(a) * (0.285 if math.sin(a) > 0 else 0.20)) for a in a0]
    p.sweep(path, [(-0.030, -0.011), (0.030, -0.011), (0.024, 0.012), (-0.024, 0.012)], mat="plastic_black", smooth=50, caps=p.lod == 0)
    p.box((0, 0.415, 0.215), (0.20, 0.03, 0.05), mat="plastic_black", b=0.008)
    # Flush valve.
    p.cyl((0, 0.40, 0.285), (0, 0.80, 0.285), 0.017, seg=8, mat="chrome", caps=(False, False))
    p.cyl((0, 0.74, 0.285), (0, 0.855, 0.285), 0.034, seg=10, bevel=0.010, mat="chrome")
    with p.fine():
        p.tube([(0, 0.79, 0.29), (0.12, 0.79, 0.29), (0.12, 0.79, 0.375)], 0.014, 6, bend=0.03, n=2, mat="chrome", caps=False)
        p.cyl((0, 0.785, 0.255), (0, 0.76, 0.17), 0.007, seg=5, mat="chrome")
    with p.fine():
        p.cyl((0, 0.40, 0.285), (0, 0.38, 0.255), 0.024, seg=8, mat="chrome")
    p.col((0, 0.20, -0.02), (0.30, 0.40, 0.58), "tile")
    p.col((0, 0.62, 0.29), (0.10, 0.46, 0.08), "metal")


@prop("stall", lods=(12, 50), note="partition with the door standing open; collision leaves a 0.81 m way in")
def stall(p):
    W, D, y0, y1 = 0.95, 1.5, 0.30, 1.85
    m = "metal_grey"
    for s in (-1, 1):
        p.box((s * W / 2, (y0 + y1) / 2, 0.012), (0.025, y1 - y0, D - 0.03), mat=m, b=0.004)
        # Pilasters stand on shoes.
        x = s * (W / 2 - 0.035)
        p.box((x, (0.0 + y1 + 0.08) / 2, -D / 2 + 0.015), (0.07, y1 + 0.08, 0.030), mat=m, b=0.004, skip="-y")
        with p.fine():
            p.box((x, 0.05, -D / 2 + 0.015), (0.078, 0.10, 0.040), mat="metal_brushed", b=0.004, skip="-y")
    p.box((0, y1 + 0.075, -D / 2 + 0.015), (W, 0.035, 0.040), mat="metal_brushed", b=0.005)
    # Door, hinged at -X and swung inwards.
    with p.at((-W / 2 + 0.075, 0, -D / 2 + 0.015), ry=-78):
        w = 0.79
        p.box((w / 2, (y0 + y1) / 2, 0), (w, y1 - y0, 0.022), mat=m, b=0.004)
        with p.fine():
            for y in (0.42, 1.72):
                p.box((0.0, y, 0), (0.03, 0.08, 0.034), mat="metal_brushed", b=0.004)
            p.box((w - 0.06, 1.05, 0.018), (0.09, 0.05, 0.020), mat="metal_brushed", b=0.004)
            p.box((w - 0.06, 1.05, -0.018), (0.05, 0.05, 0.020), mat="metal_brushed", b=0.004)
            p.tube([(w * 0.5, 1.72, 0.012), (w * 0.5, 1.72, 0.05), (w * 0.5, 1.75, 0.06)], 0.006, 5, mat="chrome")
    with p.fine():
        x = W / 2 - 0.0135
        p.box((x - 0.05, 0.72, 0.30), (0.10, 0.26, 0.28), mat="metal_brushed", b=0.014)
        p.cyl((x - 0.10, 0.62, 0.22), (x - 0.10, 0.62, 0.36), 0.045, seg=10, mat="paper_white")
    for s in (-1, 1):
        p.col((s * W / 2, (y0 + y1) / 2, 0.012), (0.05, y1 - y0, D - 0.04), "metal")
        p.col((s * (W / 2 - 0.035), 0.95, -D / 2 + 0.015), (0.07, 1.90, 0.04), "metal")


@prop("mirror_wall", lods=(12, 50), ground=False, wall=0.001, dirt=0.05)
def mirror_wall(p):
    p.box((0, 1.5, -0.006), (1.38, 0.90, 0.010), mat="metal_grey", b=0, skip="+z-z")
    p.card((0, 1.5, -0.0112), 1.37, 0.89, mat="mirror")
    frame(p, 1.36, 0.88, 1.5, 0, 0.018, 0.020, "metal_brushed")


@prop("trash_bin", lods=(10, 60), note="square indoor bin with a push flap")
def trash_bin(p):
    s, H = 0.42, 0.92
    p.box((0, 0.36, 0), (s, 0.70, s), mat="metal_black", b=0.016, skip="-y", top=(1.0, 1.0))
    p.box((0, 0.825, 0), (s + 0.012, 0.23, s + 0.012), mat="metal_brushed", b=0.018, top=(0.93, 0.93))
    for f in (-1, 1):
        p.box((0, 0.815, f * (s / 2 - 0.0005)), (0.29, 0.145, 0.012), mat="metal_black", b=0.004, rx=-f * 3.4)
    with p.fine():
        p.text("LANDFILL", 0.036, (0, 0.62, -s / 2 - 0.0015), mat="paper_white")
    p.col((0, 0.45, 0), (s - 0.02, 0.90, s - 0.02), "metal")


@prop("recycling_bin", lods=(10, 60), note="blue bin with round openings")
def recycling_bin(p):
    s = 0.42
    p.box((0, 0.36, 0), (s, 0.70, s), mat="plastic_blue", b=0.016, skip="-y")
    p.box((0, 0.80, 0), (s + 0.012, 0.18, s + 0.012), mat="plastic_blue", b=0.018, top=(0.96, 0.96))
    p.cyl((0, 0.888, 0), (0, 0.893, 0), 0.085, seg=16, mat="plastic_black", caps=(False, True))
    with p.fine():
        p.tube([(x, 0.892, z) for x, z in circle(0.088, 16)], 0.007, 5, closed=True, mat="plastic_blue")
        p.card((0, 0.56, -s / 2 - 0.0012), 0.30, 0.22, mat="plastic_white")
        p.text("RECYCLE", 0.042, (0, 0.50, -s / 2 - 0.0024), mat="plastic_blue")
        for a in (0, 120, 240):
            c, k = math.radians(a + 90), 0.045
            pts = [(k * math.cos(c + d) * 1.0, 0.60 + k * math.sin(c + d) * 0.9, -s / 2 - 0.0024) for d in (-0.75, -0.2, 0.35, 0.75)]
            p.ribbon(pts, [0.016, 0.016, 0.026, 0.003], mat="plastic_blue")
    p.col((0, 0.44, 0), (s - 0.02, 0.88, s - 0.02), "plastic")


# ---------------------------------------------------------------- plants, water, safety

def leaf(p, base, heading, pitch, length, width, droop, mat, n=3):
    """Arching strap leaf with a folded midrib. heading and pitch in degrees, droop bends the tip down."""
    if p.lod:
        n = 2
    a, b = math.radians(heading), math.radians(pitch)
    pos, d = vec(base), b
    side = vec(-math.sin(a), 0, math.cos(a))
    v = []
    for i in range(n + 1):
        t = i / n
        w = width * (math.sin(math.pi * (0.12 + 0.88 * t)) ** 0.8 if i < n else 0.02) * 0.5
        fwd = vec(math.cos(a) * math.cos(d), math.sin(d), math.sin(a) * math.cos(d))
        up = np.cross(side, fwd)
        up = up if up[1] > 0 else -up
        v += [pos + side * w + up * w * 0.35, pos, pos - side * w + up * w * 0.35]
        pos = pos + fwd * length / n
        d -= math.radians(droop) / n
    f = []
    for i in range(n):
        for k in (0, 1):
            f.append((3 * i + k, 3 * i + k + 1, 3 * i + k + 4, 3 * i + k + 3))
    q = [np.asarray(v[j]) for j in f[0]]
    if np.cross(q[1] - q[0], q[2] - q[0])[1] < 0:
        f = [t[::-1] for t in f]
    p.add(np.array(v), f, mat=mat, smooth=50, var=p.rng.uniform(0.2, 0.9))


@prop("plant_pot", lods=(11, 60), ao=0.35, note="corn plant in a round planter")
def plant_pot(p):
    p.lathe([(0, 0.0), (0.17, 0.0), (0.185, 0.012), (0.225, 0.40), (0.235, 0.41), (0.235, 0.43), (0.208, 0.43), (0.200, 0.36)], seg=20, mat="plastic_black")
    p.cyl((0, 0.355, 0), (0, 0.365, 0), 0.203, seg=14, mat="prop_soil", caps=(False, True))
    r = p.rng
    for x, z, h in ((-0.05, 0.02, 1.02), (0.06, -0.04, 0.74), (0.02, 0.07, 0.52)):
        p.tube([(x, 0.35, z), (x * 1.2, h * 0.7, z * 1.4), (x * 1.6, h, z * 1.6)], 0.016, 6, mat="bark_brown", caps=False)
        k = 17 if p.lod == 0 else 6
        for i in range(k):
            t = i / k
            leaf(p, (x * 1.6, h - 0.17 * (1 - t), z * 1.6), i * 137.5 + r.uniform(-12, 12), 18 + 58 * t + r.uniform(-8, 8), r.uniform(0.38, 0.52) * (1 - 0.25 * t),
                 (0.075 if p.lod == 0 else 0.15), r.uniform(70, 115), "prop_leaf_indoor" if i % 3 else "prop_leaf_dark")
    p.col((0, 0.22, 0), (0.38, 0.44, 0.38), "plastic")


@prop("water_fountain", lods=(11, 60), ground=False, wall=0.001, note="drinking fountain with a bottle filler")
def water_fountain(p):
    p.rbox((0, 0.76, -0.225), (0.46, 0.38, 0.45), 0.03, mat="metal_brushed", skip="+z")
    p.box((0, 0.956, -0.235), (0.42, 0.02, 0.38), mat="metal_grey", b=0.006)
    with p.fine():
        p.cyl((0, 0.966, -0.25), (0, 0.968, -0.25), 0.10, seg=14, mat="metal_black", caps=(False, True))
    p.tube([(0.14, 0.955, -0.12), (0.14, 1.03, -0.13), (0.10, 1.045, -0.18)], 0.009, 6, bend=0.03, n=2, mat="chrome")
    p.box((0, 0.76, -0.452), (0.20, 0.05, 0.012), mat="chrome", b=0.004, skip="+z")
    # Filler panel with a dark alcove.
    p.box((0, 1.22, -0.045), (0.46, 0.52, 0.09), mat="metal_brushed", b=0.010, skip="+z")
    p.box((0, 1.17, -0.0905), (0.24, 0.30, 0.003), mat="plastic_black", b=0, skip="+z")
    with p.fine():
        p.box((0, 1.31, -0.105), (0.07, 0.03, 0.04), mat="chrome", b=0.006)
        p.card((0.15, 1.42, -0.0912), 0.09, 0.03, mat="prop_led_green")
        p.card((-0.13, 1.42, -0.0912), 0.10, 0.045, mat="plastic_blue")
    p.col((0, 0.80, -0.22), (0.42, 0.44, 0.42), "metal")


@prop("extinguisher", lods=(9, 40), ground=False, wall=0.001, note="wall bracket and sign")
def extinguisher(p):
    p.box((0, 1.10, -0.008), (0.09, 0.30, 0.016), mat="metal_black", b=0.003, skip="+z")
    with p.at((0, 0.86, -0.095)):
        p.lathe([(0, 0), (0.066, 0), (0.074, 0.010), (0.074, 0.36), (0.060, 0.405), (0.026, 0.430), (0.026, 0.455), (0, 0.455)], seg=14, mat="prop_sign_red")
        with p.fine():
            p.card((0, 0.20, -0.0752), 0.085, 0.13, mat="paper_white")
            p.lathe([(0.0755, 0.115), (0.0755, 0.130)], seg=14, mat="metal_black")
        p.box((0, 0.475, 0), (0.042, 0.045, 0.045), mat="chrome", b=0.005)
        p.box((0, 0.515, -0.035), (0.022, 0.012, 0.13), mat="metal_black", b=0.003, rx=8)
        p.box((0, 0.488, -0.045), (0.022, 0.010, 0.11), mat="metal_black", b=0.003, rx=-8)
        with p.fine():
            p.cyl((0, 0.475, -0.022), (0, 0.475, -0.032), 0.015, seg=8, mat="paper_white", caps=(False, True))
            p.tube([(0.02, 0.47, 0), (0.095, 0.46, 0), (0.098, 0.30, 0), (0.088, 0.13, -0.01)], 0.009, 6, bend=0.04, n=3, mat="rubber_black")
            p.cyl((0.088, 0.13, -0.01), (0.086, 0.05, -0.012), 0.010, 0.018, seg=8, mat="plastic_black")
    p.box((0, 1.72, -0.004), (0.13, 0.30, 0.006), mat="prop_sign_red", b=0.001, skip="+z")
    with p.fine():
        for i, w in enumerate("FIRE"):
            p.text(w, 0.030, (0, 1.835 - 0.036 * i, -0.0076), mat="paper_white", res=1)
        p.quad((0.028, 1.655, -0.0076), (0, 1.60, -0.0076), (0, 1.60, -0.0076), (-0.028, 1.655, -0.0076), mat="paper_white")
        p.card((0, 1.67, -0.0076), 0.018, 0.035, mat="paper_white")


@prop("sign_exit_wall", lods=(14, 80), ground=False, wall=0.001, dirt=0.05, note="lit exit sign, centre at 2.45 m")
def sign_exit_wall(p):
    p.box((0, 2.45, -0.028), (0.34, 0.22, 0.056), mat="plastic_white", b=0.006, skip="+z")
    p.text("EXIT", 0.13, (0, 2.45, -0.0575), mat="sign_exit", res=1, spacing=1.05, width=0.27)
    p.socket("light", (0, 2.45, -0.08))


# ---------------------------------------------------------------- lights

@prop("light_panel", lods=(14, 80), ground=False, ceiling=0.001, dirt=0.05, ao=0.2, note="0.6 x 1.2 m LED troffer")
def light_panel(p):
    W, L, t = 0.60, 1.20, 0.022
    for s in (-1, 1):
        p.box((s * (W / 2 - t / 2), -0.015, 0), (t, 0.030, L), mat="metal_white", b=0.003, skip="+y")
        p.box((0, -0.015, s * (L / 2 - t / 2)), (W - 2 * t, 0.030, t), mat="metal_white", b=0.003, skip="+y")
    a, b, y = W / 2 - t, L / 2 - t, -0.024
    p.quad((-a, y, b), (-a, y, -b), (a, y, -b), (a, y, b), mat="light_panel")
    p.socket("light", (0, -0.04, 0), down=True)


@prop("light_strip", lods=(14, 80), ground=False, ceiling=0.001, dirt=0.1, ao=0.2, note="surface-mounted strip")
def light_strip(p):
    L = 1.5
    p.box((0, -0.022, 0), (L, 0.044, 0.09), mat="metal_white", b=0.004, skip="+y")
    n = 5 if p.lod == 0 else 2
    sec = [(0.055 * math.cos(math.radians(a)), -0.036 - 0.034 * math.sin(math.radians(a))) for a in [180 * i / n for i in range(n + 1)]]
    v = [(x, y, z) for x in (-L / 2 + 0.01, L / 2 - 0.01) for z, y in sec]
    k = n + 1
    f = [(i, i + 1, k + i + 1, k + i) for i in range(n)]
    p.add(v, [f_[::-1] for f_ in f] if np.cross(vec(v[f[0][1]]) - vec(v[f[0][0]]), vec(v[f[0][2]]) - vec(v[f[0][0]]))[1] > 0 else f, mat="light_panel", smooth=70)
    for s in (-1, 1):
        o = [(z, y) for z, y in sec]
        p.extrude(o, s * (L / 2 - 0.012), s * L / 2, axis="x", bevel=0.002, mat="metal_white", tol=-1)
    p.socket("light", (0, -0.09, 0), down=True)


@prop("light_pendant", lods=(14, 80), ground=False, dirt=0.1, ao=0.25, note="metal dome on a 0.9 m cable")
def light_pendant(p):
    p.cyl((0, 0, 0), (0, -0.025, 0), 0.055, seg=12, bevel=0.004, mat="metal_black", caps=(False, True))
    p.cyl((0, -0.02, 0), (0, -0.70, 0), 0.0035, seg=4, mat="plastic_black", caps=(False, False))
    p.lathe([(0.205, -0.905), (0.210, -0.900), (0.185, -0.820), (0.125, -0.755), (0.050, -0.725), (0.030, -0.700), (0.030, -0.660), (0, -0.655)], seg=20, mat="metal_black")
    with p.fine():
        p.lathe([(0.0, -0.760), (0.115, -0.770), (0.172, -0.830), (0.198, -0.898), (0.205, -0.905)], seg=20, mat="metal_white")
    n = 14 if p.lod == 0 else 8
    q, y = (0.16, -0.862) if p.lod == 0 else (0.20, -0.897)
    c = [(q * math.cos(2 * math.pi * i / n), y, q * math.sin(2 * math.pi * i / n)) for i in range(n)]
    p.add(c, [tuple(range(n))], mat="light_warm")
    p.socket("light", (0, -0.90, 0), down=True)


@prop("light_globe", lods=(14, 80), ground=False, dirt=0.05, ao=0.2, note="opal globe on a short stem")
def light_globe(p):
    p.cyl((0, 0, 0), (0, -0.022, 0), 0.060, seg=12, bevel=0.004, mat="metal_black", caps=(False, True))
    p.cyl((0, -0.02, 0), (0, -0.30, 0), 0.007, seg=6, mat="metal_black", caps=(False, False))
    p.cyl((0, -0.29, 0), (0, -0.325, 0), 0.045, seg=12, mat="metal_black", caps=(True, False))
    p.sphere((0, -0.455, 0), 0.15, 16, 10, mat="light_warm")
    p.socket("light", (0, -0.455, 0), down=True)


# ---------------------------------------------------------------- building parts

@prop("column_round", lods=(20, 90), note="3.0 m; scale in Y")
def column_round(p):
    seg = 22 if p.lod == 0 else 12
    p.lathe([(0.30, 0.0), (0.30, 1.0), (0.30, 2.0), (0.30, 3.0)] if p.lod == 0 else [(0.30, 0), (0.30, 3.0)], seg=seg, mat="concrete_smooth", smooth=60) if p.lod == 0 else \
        p.extrude(circle(0.30, seg), 0, 3.0, axis="y", mat="concrete_smooth", smooth=60, caps=(False, False), tol=-1)
    if p.lod == 0:
        p.lathe([(0.308, 0.0), (0.308, 0.095), (0.300, 0.10)], seg=seg, mat="plastic_black")
    p.col((0, 1.5, 0), (0.50, 3.0, 0.50), "concrete")
    p.col((0, 1.5, 0), (0.42, 3.0, 0.42), "concrete", yaw=45)


@prop("elevator_doors", lods=(15, 80), ground=True, wall=0.001, dirt=0.2, note="closed doors, 1.1 m opening, call panel at +X")
def elevator_doors(p):
    W, H = 1.10, 2.10
    for s in (-1, 1):
        p.box((s * (W / 2 + 0.06), H / 2 + 0.07, -0.04), (0.12, H + 0.14, 0.08), mat="metal_brushed", b=0.006, skip="+z-y")
        p.box((s * W / 4, H / 2, -0.012), (W / 2 - 0.004, H, 0.024), mat="metal_brushed", b=0.003, skip="+z-y", grain=1)
    p.box((0, H + 0.07, -0.04), (W, 0.14, 0.08), mat="metal_brushed", b=0.006, skip="+z")
    p.box((0, 0.006, -0.055), (W, 0.012, 0.09), mat="metal_grey", b=0.002, skip="-y")
    # Floor indicator over the doors and the call panel beside them.
    p.box((0, H + 0.07, -0.082), (0.22, 0.085, 0.006), mat="plastic_black", b=0.002, skip="+z")
    with p.fine():
        p.text("1", 0.05, (0.035, H + 0.07, -0.0862), mat="led_red", res=1)
        p.quad((-0.02, H + 0.05, -0.0862), (-0.045, H + 0.092, -0.0862), (-0.045, H + 0.092, -0.0862), (-0.07, H + 0.05, -0.0862), mat="led_red")
    p.box((W / 2 + 0.30, 1.05, -0.008), (0.11, 0.24, 0.016), mat="metal_brushed", b=0.003, skip="+z")
    with p.fine():
        for y in (1.10, 1.00):
            with p.at((W / 2 + 0.30, y, -0.016), rx=-90):
                p.lathe([(0.026, 0), (0.026, 0.005), (0.019, 0.008)], seg=12, mat="chrome")
                p.cyl((0, 0.004, 0), (0, 0.0072, 0), 0.0185, seg=12, mat="light_warm" if y > 1.05 else "plastic_white", caps=(False, True))
    p.col((0, 1.1, -0.02), (W + 0.24, 2.2, 0.06), "metal")


def poster_cell(i):
    """Material and (left, top, right, bottom) of poster 0..31: two sheets of 4 x 4 cells, each cell 2 : 3."""
    c, r = i % 4, i % 16 // 4
    return ("prop_posters", "prop_posters_b")[i // 16], (c / 4, r / 4, (c + 1) / 4, (r + 1) / 4)


def _notices(p, seed):
    """Cork board; every board of a kind shows other notices."""
    W, H = 1.8, 1.1
    p.card((0, 1.5, -0.010), W - 0.04, H - 0.04, mat="cardboard")
    frame(p, W - 0.06, H - 0.06, 1.5, 0, 0.03, 0.022, "wood_oak")
    r = random.Random(seed)
    spots = [(-0.66, 1.66, 0.26, 0.36), (-0.34, 1.70, 0.22, 0.30), (-0.02, 1.62, 0.30, 0.42), (0.36, 1.72, 0.28, 0.24), (0.69, 1.60, 0.26, 0.38),
             (-0.60, 1.22, 0.30, 0.24), (-0.20, 1.20, 0.22, 0.28), (0.14, 1.19, 0.26, 0.24), (0.42, 1.30, 0.20, 0.30), (0.70, 1.20, 0.22, 0.24)]
    if seed % 2:
        spots = [(-x, y, w, h) for x, y, w, h in spots]
    cells = list(range(32))
    r.shuffle(cells)
    for i, (x, y, w, h) in enumerate(spots):
        a = r.uniform(-3, 3)
        with p.at((x, y, -0.0125 - 0.0006 * (i % 4)), rz=a):
            # Keep the picture's own proportions by cropping its cell.
            m, (u0, v0, u1, v1) = poster_cell(cells[i])
            k = min(1, (h / w) / 1.5)
            p.card((0, 0, 0), w, h, uv=(u0, v0, u1, v0 + (v1 - v0) * k), mat=m)
            with p.fine():
                p.sphere((0, h / 2 - 0.018, -0.004), 0.007, 5, 3, mat=r.choice(("plastic_red", "plastic_blue", "prop_paint_yellow")))


for _i, _k in enumerate(("", "_b", "_c")):
    prop("notice_board" + _k, lods=(11, 50), ground=False, wall=0.001, dirt=0.1, ao=0.1, note="cork board with pinned notices")(lambda p, s=_i + 4: _notices(p, s))


def _poster(cell):
    def fn(p):
        m, uv = poster_cell(cell)
        p.box((0, 1.5, -0.002), (0.61, 0.915, 0.004), mat="paper_white", b=0, skip="+z-z")
        p.card((0, 1.5, -0.004), 0.61, 0.915, uv=uv, mat=m)
    return fn


for _i in range(32):
    prop("poster" if _i == 0 else f"poster_{_i + 1:02d}", lods=(12, 45), ground=False, wall=0.001, dirt=0.05, ao=0.05,
         note="24 x 36 in, cell %d of %s" % (_i % 16, poster_cell(_i)[0]))(_poster(_i))


def cloth(p, w, y0, y1, z, mat, wave=0.02, face=-1, nu=6, nv=6, seed=0.0, x=0.0):
    """Hanging fabric with soft folds, seen from both sides."""
    def f(u, v):
        k = v ** 0.8
        return (x + (u - 0.5) * w, y1 + (y0 - y1) * v, z + face * wave * k * (math.sin(u * 7.3 + seed + 1.7 * v) * 0.7 + 0.3 * math.sin(u * 13 + seed * 2)))
    p.shell(f, nu, nv, 0.0, mat=mat, flip=True)
    return f


@prop("banner", lods=(14, 80), ground=False, wall=0.001, dirt=0.1, ao=0.2, note="indoor wall banner, 3.4 m to 1.0 m")
def banner(p):
    p.cyl((-0.50, 3.38, -0.05), (0.50, 3.38, -0.05), 0.014, seg=8, mat="metal_black")
    p.cyl((-0.47, 1.02, -0.05), (0.47, 1.02, -0.05), 0.010, seg=6, mat="metal_black")
    p.box((0, 2.20, -0.05), (0.90, 2.36, 0.004), mat="prop_banner_red", b=0)
    p.box((0, 1.30, -0.05), (0.90, 0.10, 0.006), mat="prop_banner_black", b=0)
    if p.lod == 0:
        p.text("NORTHEASTERN", 0.17, (0.12, 2.32, -0.0535), rz=90, ry=180, mat="paper_white", res=3, width=1.9)
        p.text("HUSKIES", 0.10, (-0.18, 2.32, -0.0535), rz=90, ry=180, mat="paper_white", spacing=1.6, width=1.9)
    else:
        # Dashes stand in for the letters.
        for i in range(12):
            p.card((0.12, 3.19 - 0.159 * i, -0.0535), 0.15, 0.075, mat="paper_white")
    with p.fine():
        for s in (-1, 1):
            p.box((s * 0.42, 3.38, -0.025), (0.02, 0.05, 0.05), mat="metal_black", b=0.003, skip="+z")


# ---------------------------------------------------------------- gym

@prop("treadmill", lods=(12, 60), note="the runner faces -Z")
def treadmill(p):
    p.box((0, 0.11, 0.10), (0.78, 0.12, 1.74), mat="plastic_black", b=0.012, skip="-y")
    p.box((0, 0.172, 0.16), (0.52, 0.010, 1.56), mat="rubber_black", b=0.002, skip="-y")
    for s in (-1, 1):
        p.box((s * 0.32, 0.178, 0.12), (0.10, 0.022, 1.62), mat="metal_grey", b=0.004, skip="-y")
        p.tube([(s * 0.35, 0.10, -0.62), (s * 0.35, 1.18, -0.74), (s * 0.34, 1.20, -0.30)], 0.026, 8, bend=0.08, n=3, mat="metal_grey")
        p.tube([(s * 0.34, 1.20, -0.52), (s * 0.34, 1.20, -0.24)], 0.030, 8, mat="rubber_black")
    p.rbox((0, 0.20, -0.72), (0.72, 0.22, 0.36), 0.05, mat="metal_grey", skip="-y")
    p.box((0, 1.24, -0.76), (0.76, 0.10, 0.20), mat="plastic_black", b=0.025, rx=-20)
    with p.at((0, 1.40, -0.80), rx=-14):
        p.box((0, 0, 0), (0.56, 0.34, 0.045), mat="plastic_black", b=0.012)
        p.card((0, 0.01, 0.0236), 0.48, 0.27, mat="screen_on", face="+z")
    with p.fine():
        p.cyl((0, 1.27, -0.655), (0, 1.262, -0.632), 0.022, seg=8, mat="plastic_red", caps=(False, True))
        for s in (-1, 1):
            p.cyl((s * 0.36, 0.05, 0.93), (s * 0.40, 0.05, 0.93), 0.05, seg=10, mat="plastic_black")
    p.col((0, 0.10, 0.06), (0.74, 0.18, 1.70), "plastic")
    p.col((0, 0.74, -0.70), (0.74, 1.30, 0.22), "metal")


@prop("bike_exercise", lods=(11, 50), note="the rider faces -Z")
def bike_exercise(p):
    for z, w in ((-0.48, 0.54), (0.46, 0.50)):
        p.tube([(-w / 2, 0.035, z), (w / 2, 0.035, z)], 0.032, 8, mat="metal_black")
    p.tube([(0, 0.05, 0.46), (0, 0.30, 0.10), (0, 0.42, -0.20), (0, 0.05, -0.48)], 0.035, 8, bend=0.06, n=2, mat="metal_black")
    p.tube([(0, 0.34, 0.06), (0, 0.80, 0.24)], 0.026, 8, mat="chrome")
    p.rbox((0, 0.86, 0.27), (0.22, 0.07, 0.27), 0.030, mat="leather_black", lean=(0, 0.0), top=(0.8, 0.9))
    p.tube([(0, 0.36, -0.22), (0, 1.02, -0.40)], 0.026, 8, mat="metal_red")
    p.tube([(-0.22, 1.10, -0.18), (-0.22, 1.05, -0.42), (0.22, 1.05, -0.42), (0.22, 1.10, -0.18)], 0.016, 7, bend=0.07 if p.lod == 0 else 0, n=3, mat="rubber_black", caps=p.lod == 0)
    with p.at((0, 1.13, -0.44), rx=-25):
        p.box((0, 0, 0), (0.24, 0.16, 0.035), mat="plastic_black", b=0.008)
        p.card((0, 0.005, 0.0186), 0.19, 0.11, mat="screen_on", face="+z")
    # Flywheel and cranks.
    p.cyl((-0.028, 0.32, -0.36), (0.028, 0.32, -0.36), 0.235, seg=22, bevel=0.010, mat="metal_brushed")
    with p.fine():
        p.cyl((-0.036, 0.32, -0.36), (0.036, 0.32, -0.36), 0.06, seg=12, mat="metal_black")
    p.cyl((-0.06, 0.36, -0.02), (0.06, 0.36, -0.02), 0.085, seg=14, bevel=0.006, mat="plastic_black")
    for s in (-1, 1):
        a = math.radians(40) if s > 0 else math.radians(220)
        y, z = 0.36 + 0.17 * math.sin(a), -0.02 - 0.17 * math.cos(a)
        with p.fine():
            p.tube([(s * 0.075, 0.36, -0.02), (s * 0.085, y, z)], 0.012, 5, mat="chrome")
        p.box((s * 0.135, y, z), (0.09, 0.022, 0.095), mat="plastic_black", b=0.004)
    p.col((0, 0.45, 0.0), (0.26, 0.90, 0.90), "metal")


def dumbbell(p, c, size, axis="z", hexed=True):
    """size runs from 0 to 1."""
    r, l, g = 0.035 + 0.045 * size, 0.045 + 0.045 * size, 0.065
    with p.at(c, ry=0 if axis == "z" else 90):
        n = 6 if p.lod == 0 else 4
        for s in (-1, 1):
            p.cyl((0, 0, s * g), (0, 0, s * (g + l)), r, seg=n, bevel=0.006 if size > 0.6 else 0, mat="rubber_black")
        with p.fine():
            p.cyl((0, 0, -g), (0, 0, g), 0.014, seg=6, mat="chrome", caps=(False, False))


@prop("rack_weights", lods=(11, 50), note="two-tier dumbbell rack")
def rack_weights(p):
    W = 1.8
    for s in (-1, 1):
        x = s * (W / 2 - 0.05)
        p.box((x, 0.03, 0), (0.07, 0.06, 0.56), mat="metal_black", b=0.006, skip="-y")
        p.box((x, 0.46, 0.13), (0.06, 0.84, 0.08), mat="metal_black", b=0.006, rx=8, skip="-y")
    for j, (y, z) in enumerate(((0.36, 0.0), (0.76, 0.10))):
        for dz in (-0.075, 0.075):
            p.box((0, y + dz * 0.32, z + dz), (W - 0.12, 0.04, 0.05), mat="metal_red", b=0.004, rx=-18)
        n = 7
        for i in range(n):
            size = (i + (0 if j else 7)) / 13
            r = 0.035 + 0.045 * size
            if p.lod:
                if i % 2 == 0:
                    p.box((-0.72 + 1.44 * i / (n - 1), y + 0.03 + r, z), (2 * r, 2 * r, 0.24), mat="rubber_black", rx=-18, skip="-y")
                continue
            with p.at((-0.72 + 1.44 * i / (n - 1), y + 0.028 + r * 0.92, z), rx=-18):
                dumbbell(p, (0, 0, 0), size)
    p.col((0, 0.45, 0.05), (W - 0.04, 0.90, 0.40), "metal")


@prop("bench_weights", lods=(11, 50), note="adjustable bench; head end at +Z")
def bench_weights(p):
    for z, w in ((-0.62, 0.42), (0.66, 0.70)):
        p.box((0, 0.03, z), (w, 0.06, 0.06), mat="metal_black", b=0.006, skip="-y")
    p.box((0, 0.13, 0.02), (0.07, 0.07, 1.26), mat="metal_black", b=0.006, rx=0)
    p.box((0, 0.27, -0.40), (0.06, 0.28, 0.06), mat="metal_black", b=0.006, skip="-y+y")
    p.box((0, 0.36, 0.40), (0.06, 0.48, 0.06), mat="metal_black", b=0.006, skip="-y+y", rx=10)
    p.rbox((0, 0.445, -0.46), (0.30, 0.075, 0.42), 0.026, mat="prop_vinyl_red", rx=8)
    with p.at((0, 0.43, -0.22), rx=-24):
        p.rbox((0, 0.012, 0.44), (0.30, 0.075, 0.86), 0.026, mat="prop_vinyl_red")
        p.box((0, -0.045, 0.42), (0.06, 0.04, 0.70), mat="metal_black", b=0.004)
    # Barbell on uprights at the head end.
    for s in (-1, 1):
        p.box((s * 0.34, 0.60, 0.70), (0.055, 1.14, 0.055), mat="metal_black", b=0.005)
        with p.fine():
            p.box((s * 0.34, 1.13, 0.645), (0.05, 0.03, 0.09), mat="metal_red", b=0.004)
            p.box((s * 0.34, 1.17, 0.60), (0.05, 0.07, 0.02), mat="metal_red", b=0.004)
    p.cyl((-0.86, 1.165, 0.645), (0.86, 1.165, 0.645), 0.014, seg=8, mat="chrome")
    for s in (-1, 1):
        for i, (r, t) in enumerate(((0.225, 0.05), (0.16, 0.035)) if p.lod == 0 else ((0.225, 0.08),)):
            x = s * (0.60 + 0.055 * i)
            p.cyl((x, 1.165, 0.645), (x + s * t, 1.165, 0.645), r, seg=18 if p.lod == 0 else 8, bevel=0.007, mat="rubber_black" if i == 0 else "metal_red")
    p.col((0, 0.24, -0.02), (0.30, 0.48, 1.20), "metal")
    p.col((0, 0.62, 0.68), (0.74, 1.24, 0.12), "metal")


@prop("hoop_basketball", lods=(25, 120), ao=0.4, note="floor stand at +Z, ring at 3.05 m towards -Z")
def hoop_basketball(p):
    # Backboard front face at z = -0.04, back face at z = 0.
    W, H, y = 1.83, 1.07, 2.90 + 0.535
    p.box((0, y, -0.02), (W - 0.06, H - 0.06, 0.014), mat="glass_clear", b=0)
    for f, z in (("-z", -0.028), ("+z", -0.012)) if p.lod == 0 else (("-z", -0.028),):
        for s in (-1, 1):
            p.card((s * (W / 2 - 0.055), y, z), 0.05, H - 0.06, mat="paper_white", face=f)
            p.card((0, y + s * (H / 2 - 0.055), z), W - 0.16, 0.05, mat="paper_white", face=f)
    frame(p, W - 0.06, H - 0.06, y, 0, 0.03, 0.04, "metal_grey")
    for s in (-1, 1):       # shooter's square
        p.card((s * 0.28, 3.28, -0.0285), 0.05, 0.45, mat="paper_white")
        p.card((0, 3.28 + s * 0.20, -0.0285), 0.51, 0.05, mat="paper_white")
    p.box((0, 2.895, -0.02), (W, 0.06, 0.07), mat="prop_vinyl_red", b=0.014)
    # Ring and net.
    zr = -0.04 - 0.15 - 0.225
    p.box((0, 3.03, -0.11), (0.16, 0.10, 0.14), mat="metal_red", b=0.010)
    n = 20 if p.lod == 0 else 8
    p.tube([(0.234 * math.cos(2 * math.pi * i / n), 3.05, zr + 0.234 * math.sin(2 * math.pi * i / n)) for i in range(n)], 0.009, 6, closed=True, mat="metal_red")
    k = 12 if p.lod == 0 else 5
    rows = [(0.228, 3.045), (0.185, 2.94), (0.155, 2.84), (0.135, 2.74), (0.145, 2.62)] if p.lod == 0 else [(0.228, 3.045), (0.14, 2.62)]
    for j in range(len(rows) - 1):
        for i in range(k):
            for d in (-0.5, 0.5):
                a0, a1 = 2 * math.pi * (i + 0.5 * (j % 2)) / k, 2 * math.pi * (i + 0.5 * (j % 2) + d) / k
                q0 = vec(rows[j][0] * math.cos(a0), rows[j][1], zr + rows[j][0] * math.sin(a0))
                q1 = vec(rows[j + 1][0] * math.cos(a1), rows[j + 1][1], zr + rows[j + 1][0] * math.sin(a1))
                nrm = vec(math.cos((a0 + a1) / 2), 0.2, math.sin((a0 + a1) / 2))
                p.ribbon([q0, q1], 0.009 if p.lod == 0 else 0.03, normal=nrm, mat="prop_net")
    # Stand.
    for s in (-1, 1):
        p.tube([(s * 0.30, 3.62, 0.0), (s * 0.22, 3.50, 0.55), (s * 0.14, 1.70, 1.25)], 0.028, 6, bend=0.2, n=2, mat="metal_black")
        p.tube([(s * 0.30, 3.05, 0.0), (s * 0.14, 1.45, 1.25)], 0.024, 6, mat="metal_black")
    p.box((0, 1.04, 1.30), (0.22, 1.60, 0.16), mat="metal_black", b=0.010)
    p.rbox((0, 1.10, 1.18), (0.44, 1.56, 0.12), 0.045, mat="prop_vinyl_red")
    p.rbox((0, 0.16, 1.45), (1.05, 0.32, 1.10), 0.05, mat="prop_vinyl_red", skip="-y")
    p.col((0, 3.435, -0.02), (W, H, 0.05), "glass")
    p.col((0, 0.16, 1.45), (1.00, 0.32, 1.05), "fabric")
    p.col((0, 1.05, 1.25), (0.40, 1.60, 0.26), "metal")


@prop("bleacher", lods=(16, 90), ao=0.6, note="four closed rows; every step is under 0.45 m so that players can climb it")
def bleacher(p):
    W, run, rise = 3.0, 0.60, 0.28
    z0 = -1.2
    for i in range(4):
        z, y = z0 + run * i, rise * i
        if i:
            p.box((0, y - 0.02, z + run / 2 - 0.14), (W - 0.045, 0.04, run + 0.02), mat="wood_floor_maple", b=0.004, grain=0)
        # Seat box with a moulded plastic top.
        p.box((0, y + 0.19, z + 0.17), (W - 0.045, 0.38, 0.22), mat="metal_grey", b=0, skip="-y+y")
        n = 6 if p.lod == 0 else 1
        for k in range(n):
            w = W / n
            p.box((-W / 2 + w * (k + 0.5), y + 0.40, z + 0.16), (w - 0.008, 0.045, 0.30), mat="plastic_red", b=0.012, skip="-y" if p.lod else "")
    for s in (-1, 1):
        o = [(z0 + 0.08, 0)]
        for i in range(4):
            o += [(z0 + run * i + 0.08, rise * i + 0.36), (z0 + run * (i + 1) + 0.06 if i < 3 else 1.2, rise * i + 0.36)]
        o += [(1.2, 0)]
        p.extrude(o, s * (W / 2 - 0.02), s * (W / 2 - 0.005), axis="x", mat="metal_grey", tol=-1)
    for i in range(4):
        z, y = z0 + run * i, rise * i
        p.col((0, (y + 0.42) / 2, z + 0.16), (W, y + 0.42, 0.28), "plastic")
        if i:
            p.col((0, y / 2, z), (W, y, 0.36), "wood")


@prop("ping_pong", lods=(13, 60))
def ping_pong(p):
    L, W, H = 2.74, 1.525, 0.76
    for s in (-1, 1):
        p.box((s * L / 4, H - 0.012, 0), (L / 2 - 0.004, 0.024, W), mat="prop_paint_blue", b=0.003)
        with p.fine():
            p.box((s * L / 4, H - 0.045, 0), (L / 2 - 0.10, 0.042, W - 0.12), mat="metal_black", b=0, skip="+y")
        for z in (-0.55, 0.55):
            for x in (0.24, 1.10) if p.lod == 0 else (0.67,):
                p.box((s * x, (H - 0.05) / 2, z), (0.045, H - 0.05, 0.045), mat="metal_black", b=0.004, skip="+y")
        with p.fine():
            p.box((s * 0.67, 0.10, 0.55), (0.88, 0.03, 0.03), mat="metal_black", b=0.003)
            p.box((s * 0.67, 0.10, -0.55), (0.88, 0.03, 0.03), mat="metal_black", b=0.003)
    y = H + 0.0008
    for s in (-1, 1):
        p.card((0, y, s * (W / 2 - 0.012)), L - 0.006, 0.02, mat="paper_white", face="+y")
        p.card((s * (L / 2 - 0.012), y, 0), 0.02, W - 0.05, mat="paper_white", face="+y")
    p.card((0, y, 0), L - 0.05, 0.004, mat="paper_white", face="+y")
    p.quad((0, H + 0.145, W / 2 + 0.12), (0, H + 0.004, W / 2 + 0.12), (0, H + 0.004, -W / 2 - 0.12), (0, H + 0.145, -W / 2 - 0.12), mat="prop_net_dark")
    p.box((0, H + 0.150, 0), (0.008, 0.014, W + 0.24), mat="paper_white", b=0.002)
    for s in (-1, 1):
        p.box((0, H + 0.07, s * (W / 2 + 0.12)), (0.018, 0.17, 0.018), mat="metal_black", b=0.003)
        p.box((0, H - 0.005, s * (W / 2 + 0.06)), (0.05, 0.03, 0.13), mat="metal_black", b=0.004)
    with p.fine():
        for x, z, m, a in ((0.95, -0.35, "plastic_red", 30), (-0.90, 0.40, "plastic_black", 200)):
            with p.at((x, H + 0.008, z), ry=a):
                p.extrude([(0.08 * math.cos(math.radians(t)), 0.085 * math.sin(math.radians(t))) for t in range(-60, 241, 30)], -0.004, 0.004, axis="y", bevel=0.001, mat=m)
                p.box((0, 0.001, -0.115), (0.028, 0.018, 0.10), mat="wood_oak", b=0.004)
        p.sphere((0.55, H + 0.02, 0.1), 0.02, 8, 6, mat="paper_white")
    p.col((0, H - 0.04, 0), (L - 0.05, 0.08, W - 0.05), "wood")
    for s in (-1, 1):
        for z in (-0.55, 0.55):
            p.col((s * 0.67, 0.34, z), (0.90, 0.68, 0.06), "metal")


# ---------------------------------------------------------------- music and art

@prop("piano", lods=(15, 70), ao=0.5, note="baby grand, lid up; keyboard at +Z, pianist looks to -Z")
def piano(p):
    # Plan outline: straight bass side at -X, bent side at +X, tail at -Z.
    k = p.lod == 0
    bent = spline([(0.735, 0.40), (0.735, 0.10), (0.60, -0.18), (0.36, -0.36), (0.22, -0.56), (0.02, -0.74), (-0.30, -0.80), (-0.58, -0.70), (-0.70, -0.52)], 3 if k else 1)
    plan = [(-0.735, 0.40)] + [(float(a), float(b)) for a, b in bent][::1]
    plan = [(0.735, 0.80)] + [(float(a), float(b)) for a, b in bent] + [(-0.735, -0.40), (-0.735, 0.80)]
    from props_lib import inset, poly_area
    if poly_area(plan) < 0:
        plan = plan[::-1]
    case = [q for q in plan if q[1] < 0.6]
    case = [(x, min(z, 0.40)) for x, z in plan]
    m = "prop_piano_black"
    # Rim: outer wall, inner wall and soundboard.
    rim = [(x, z if z < 0.79 else 0.46) for x, z in plan]
    p.extrude(rim, 0.60, 0.94, axis="y", bevel=0.006, mat=m, smooth=40, caps=(True, False), tol=0.02)
    inner = inset(rim, 0.035)
    n = len(rim)
    v = [(x, 0.934, z) for x, z in rim] + [(x, 0.934, z) for x, z in inner] + [(x, 0.80, z) for x, z in inner]
    f = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + [(n + i, n + (i + 1) % n, 2 * n + (i + 1) % n, 2 * n + i) for i in range(n)]
    f = [t[::-1] for t in f]
    q = np.array([v[i] for i in f[0]])
    if np.cross(q[1] - q[0], q[2] - q[0])[1] < 0:
        f = [t[::-1] for t in f]
    p.add(np.array(v), f, mat=m, smooth=40)
    plate = [tuple(2 * n + i for i in range(n))]
    q = np.array([v[i] for i in plate[0]])
    from props_lib import corner_normals
    if corner_normals(np.array(v), plate, 30)[5][0][1] < 0:
        plate = [plate[0][::-1]]
    p.add(np.array(v), plate, mat="brass")
    with p.fine():
        for i in range(12):
            x = -0.62 + 0.105 * i
            z1 = -0.62 + max(0, x + 0.2) * 0.75
            p.ribbon([(x, 0.815, 0.36), (x * 0.96, 0.815, min(z1, 0.1))], 0.006, normal=(0, 1, 0), mat="chrome")
        p.box((0, 0.835, 0.33), (1.36, 0.03, 0.06), mat="fabric_red", b=0.004)
    # Keyboard end: key bed, cheeks, keys, fallboard, music desk.
    p.box((0, 0.635, 0.63), (1.47, 0.07, 0.34), mat=m, b=0.006)
    for s in (-1, 1):
        p.box((s * 0.70, 0.735, 0.62), (0.07, 0.17, 0.33), mat=m, b=0.010)
    p.box((0, 0.690, 0.685), (1.23, 0.040, 0.15), mat="prop_ivory", b=0.003, skip="-y")
    p.box((0, 0.690, 0.79), (1.33, 0.06, 0.02), mat=m, b=0.004)
    with p.fine():
        for i in range(52):
            if i % 7 in (2, 6):
                continue
            x = -0.615 + 1.23 * (i + 1) / 52
            p.box((x, 0.716, 0.655), (0.0125, 0.016, 0.092), mat="plastic_black", b=0, skip="-y")
        for i in range(1, 52, 1):
            x = -0.615 + 1.23 * i / 52
            p.ribbon([(x, 0.7102, 0.605), (x, 0.7102, 0.759)], 0.0014, normal=(0, 1, 0), mat="plastic_black")
    p.box((0, 0.80, 0.535), (1.33, 0.19, 0.022), mat=m, b=0.005, rx=-10)
    p.box((0, 0.95, 0.42), (1.47, 0.022, 0.13), mat=m, b=0.004)
    p.box((0, 1.05, 0.38), (0.70, 0.22, 0.016), mat=m, b=0.004, rx=-16)
    with p.fine():
        p.box((-0.10, 1.045, 0.392), (0.22, 0.17, 0.004), mat="paper_white", b=0, rx=-16)
        p.box((0.13, 1.045, 0.392), (0.22, 0.17, 0.004), mat="paper_white", b=0, rx=-16)
    # Lid, hinged on the bass side.
    lid = [(x, z) for x, z in rim if z <= 0.36] + []
    lid = [(x, min(z, 0.35)) for x, z in rim]
    with p.at((-0.735, 0.945, 0), rz=33):
        p.extrude([(x + 0.735, z) for x, z in lid], 0.0, 0.022, axis="y", bevel=0.005, mat=m, smooth=40, tol=0.02)
    p.tube([(0.44, 0.93, 0.05), (0.33, 1.64, 0.05)], 0.010, 6, mat=m)
    # Legs and pedals.
    for x, z in ((-0.62, 0.60), (0.62, 0.60), (-0.22, -0.52)):
        p.box((x, 0.34, z), (0.12, 0.52, 0.12), mat=m, b=0.010, skip="+y", top=(1.35, 1.35))
        with p.fine():
            p.cyl((x - 0.012, 0.035, z), (x + 0.012, 0.035, z), 0.035, seg=9, mat="brass", bevel=0.003)
        p.box((x, 0.07, z), (0.13, 0.05, 0.13), mat=m, b=0.008) if p.lod == 0 else None
    for s in (-1, 1):
        p.box((s * 0.07, 0.36, 0.30), (0.025, 0.48, 0.03), mat=m, b=0.003, skip="+y")
    p.box((0, 0.105, 0.30), (0.26, 0.05, 0.10), mat=m, b=0.006)
    with p.fine():
        for i in (-1, 0, 1):
            p.box((i * 0.06, 0.09, 0.39), (0.03, 0.012, 0.11), mat="brass", b=0.004)
    p.col((0, 0.78, 0.55), (1.44, 0.36, 0.44), "wood")
    p.col((-0.08, 0.78, -0.08), (1.24, 0.34, 0.86), "wood")
    p.col((-0.26, 0.78, -0.62), (0.70, 0.34, 0.26), "wood")
    for x, z in ((-0.62, 0.60), (0.62, 0.60), (-0.22, -0.52)):
        p.col((x, 0.30, z), (0.12, 0.60, 0.12), "wood")


@prop("piano_bench", lods=(9, 45))
def piano_bench(p):
    p.rbox((0, 0.475, 0), (0.76, 0.07, 0.35), 0.022, crown=0.012, sub=(1, 0, 1), mat="leather_black")
    p.box((0, 0.42, 0), (0.74, 0.05, 0.33), mat="prop_piano_black", b=0.005)
    for sx in (-1, 1):
        for sz in (-1, 1):
            p.box((sx * 0.33, 0.20, sz * 0.13), (0.05, 0.40, 0.05), mat="prop_piano_black", b=0.005, skip="+y", top=(1.3, 1.3))
    p.col((0, 0.22, 0), (0.70, 0.44, 0.30), "wood")


@prop("sculpture_plinth", lods=(14, 80), ao=0.5, note="bronze knot on a white plinth")
def sculpture_plinth(p):
    p.box((0, 0.025, 0), (0.50, 0.05, 0.50), mat="plastic_black", b=0, skip="-y+y")
    p.box((0, 0.525, 0), (0.56, 0.95, 0.56), mat="drywall_white", b=0.006)
    n = 60 if p.lod == 0 else 14
    pts = []
    for i in range(n):      # trefoil knot
        t = 2 * math.pi * i / n
        pts.append((0.098 * (math.sin(t) + 2 * math.sin(2 * t)), 1.36 + 0.098 * (math.cos(t) - 2 * math.cos(2 * t)), 0.098 * -math.sin(3 * t) * 1.2))
    s = [(0.036 * math.cos(a) * (1 + 0.25 * math.cos(2 * a)), 0.036 * math.sin(a)) for a in (2 * math.pi * i / (8 if p.lod == 0 else 3) for i in range(8 if p.lod == 0 else 3))]
    p.sweep(pts, s, closed=True, mat="prop_bronze", smooth=70, spin="transport", miter=False)
    p.cyl((0, 1.0, 0), (0, 1.09, 0), 0.05, 0.03, seg=10, mat="prop_bronze_dark")
    with p.fine():
        p.box((0, 0.82, -0.2812), (0.16, 0.07, 0.002), mat="brass", b=0, skip="+z")
    p.col((0, 0.50, 0), (0.54, 1.00, 0.54), "wood")
    p.col((0, 1.36, 0), (0.44, 0.66, 0.24), "metal")


# ---------------------------------------------------------------- makerspace and machine rooms

@prop("server_rack", lods=(11, 50), note="open-front rack; use from -Z")
def server_rack(p):
    W, D, H = 0.6, 1.0, 2.0
    zf = -D / 2
    for s in (-1, 1):
        p.box((s * (W / 2 - 0.012), H / 2, 0), (0.024, H - 0.01, D), mat="metal_black", b=0.004, skip="-y")
        p.box((s * (W / 2 - 0.045), H / 2, zf + 0.05), (0.045, H - 0.12, 0.03), mat="metal_black", b=0.003, skip="-y+y")
    p.box((0, H - 0.02, 0), (W, 0.04, D), mat="metal_black", b=0.004)
    p.box((0, 0.03, 0), (W, 0.06, D), mat="metal_black", b=0.004, skip="-y")
    p.box((0, H / 2, D / 2 - 0.02), (W - 0.05, H - 0.10, 0.012), mat="metal_black", b=0, skip="-z")
    r = p.rng
    y = 0.08
    i = 0
    while y < H - 0.12:
        u = r.choice((1, 1, 2, 2, 4)) if p.lod == 0 else 5
        h = 0.0445 * u * 1.35
        if y + h > H - 0.06:
            break
        if p.lod == 0 and r.random() < 0.10:
            y += h
            continue
        m = ("metal_grey", "metal_black", "plastic_black", "metal_brushed")[i % 4]
        p.box((0, y + h / 2, 0.0), (W - 0.13, h - 0.006, D - 0.14), mat=m, b=0.002, skip="-y+y+z" if h > 0.1 and p.lod else "+z")
        if p.lod == 0:
            for k in range(r.choice((2, 3, 5))):
                p.card((-W / 2 + 0.10 + 0.022 * k, y + h * 0.7, zf + 0.0688), 0.009, 0.006, mat=r.choice(("prop_led_green", "prop_led_green", "led_blue", "prop_led_amber")))
            if u >= 2:
                for k in range(6):
                    p.box((0.02 + 0.038 * k, y + h * 0.5, zf + 0.068), (0.032, h * 0.66, 0.006), mat="plastic_black", b=0, skip="+z")
        else:
            p.card((-0.15, y + h * 0.5, zf + 0.0688), 0.06, 0.02, mat="prop_led_green")
        y += h
        i += 1
    with p.fine():
        for k in range(5):
            a = 0.10 + 0.03 * k
            p.tube([(0.24, 1.9 - 0.18 * k, zf + 0.06), (0.262, 1.5 - 0.1 * k, zf + 0.01), (0.24, 0.9 - a, zf + 0.06)], 0.004, 4, bend=0.1, n=2, mat=("plastic_blue", "prop_paint_yellow", "plastic_red")[k % 3], caps=False)
    p.col((0, H / 2, 0), (W, H, D - 0.02), "metal")


@prop("printer_3d", lods=(11, 50), note="desktop printer on a cabinet, half-way through a red vase")
def printer_3d(p):
    p.box((0, 0.36, 0.0), (0.62, 0.68, 0.58), mat="metal_grey", b=0.006, skip="-y")
    p.box((0, 0.715, 0.0), (0.66, 0.03, 0.62), mat="prop_laminate_white", b=0.005)
    with p.fine():
        for s in (-1, 1):
            p.box((s * 0.152, 0.35, -0.292), (0.292, 0.62, 0.014), mat="metal_grey", b=0.004, skip="+z")
            p.box((s * 0.03, 0.42, -0.308), (0.012, 0.12, 0.020), mat="metal_brushed", b=0.003)
    y0 = 0.73
    S, H = 0.46, 0.56
    p.box((0, y0 + 0.04, 0), (S, 0.08, S), mat="plastic_black", b=0.008, skip="-y")
    for sx in (-1, 1):
        for sz in (-1, 1):
            p.box((sx * (S / 2 - 0.018), y0 + H / 2 + 0.03, sz * (S / 2 - 0.018)), (0.036, H - 0.10, 0.036), mat="prop_orange_plastic", b=0.004, skip="-y+y")
    frame_top(p, S, y0 + H)
    p.box((0, y0 + 0.13, 0), (0.33, 0.012, 0.33), mat="metal_brushed", b=0.003)
    p.box((0, y0 + 0.34, 0.02), (S - 0.05, 0.022, 0.022), mat="chrome", b=0.003)
    with p.fine():
        p.box((0.03, y0 + 0.335, 0.0), (0.07, 0.08, 0.07), mat="plastic_black", b=0.008)
        p.cyl((0.03, y0 + 0.298, 0.0), (0.03, y0 + 0.268, 0.0), 0.012, 0.003, seg=8, mat="brass")
        p.card((-0.13, y0 + 0.042, -S / 2 - 0.0012), 0.10, 0.045, mat="screen_on")
        p.cyl((0.10, y0 + 0.04, -S / 2), (0.10, y0 + 0.04, -S / 2 - 0.02), 0.018, seg=10, bevel=0.003, mat="plastic_grey", caps=(False, True))
        # Spool on the side.
        x = S / 2 + 0.035
        p.cyl((x - 0.028, y0 + 0.32, 0.06), (x - 0.022, y0 + 0.32, 0.06), 0.095, seg=16, mat="plastic_white")
        p.cyl((x - 0.022, y0 + 0.32, 0.06), (x + 0.022, y0 + 0.32, 0.06), 0.080, seg=16, mat="plastic_red", caps=(False, False))
        p.cyl((x + 0.022, y0 + 0.32, 0.06), (x + 0.028, y0 + 0.32, 0.06), 0.095, seg=16, mat="plastic_white")
    p.lathe([(0, 0), (0.045, 0), (0.060, 0.03), (0.066, 0.065), (0.050, 0.105), (0.040, 0.13), (0, 0.13)], seg=14, mat="plastic_red", c=(0.0, y0 + 0.136, 0.0), tol=0.02)
    p.col((0, 0.365, 0), (0.62, 0.73, 0.58), "metal")
    p.col((0, 1.02, 0), (0.44, 0.58, 0.44), "plastic")


def frame_top(p, S, y):
    for s in (-1, 1):
        p.box((s * (S / 2 - 0.025), y, 0), (0.05, 0.05, S), mat="prop_orange_plastic", b=0.005)
        p.box((0, y, s * (S / 2 - 0.025)), (S - 0.10, 0.05, 0.05), mat="prop_orange_plastic", b=0.005)


@prop("workbench", lods=(12, 60), note="maple top with a vise and tool chest")
def workbench(p):
    W, D, H = 1.8, 0.75, 0.90
    p.box((0, H - 0.0275, 0), (W, 0.055, D), mat="wood_floor_maple", b=0.006, grain=0)
    for sx in (-1, 1):
        for sz in (-1, 1):
            p.box((sx * (W / 2 - 0.10), (H - 0.055) / 2, sz * (D / 2 - 0.07)), (0.06, H - 0.055, 0.06), mat="metal_grey", b=0.004, skip="+y")
        with p.fine():
            p.box((sx * (W / 2 - 0.10), 0.16, 0), (0.04, 0.05, D - 0.20), mat="metal_grey", b=0.004)
    p.box((0, 0.20, 0.0), (W - 0.18, 0.025, D - 0.14), mat="metal_grey", b=0.004)
    drawers(p, (0.45, 0.42, 0.0), 0.62, 0.42, D - 0.16, 3, body="metal_red")
    # Vise.
    with p.at((-0.66, H, -D / 2 + 0.12)):
        p.box((0, 0.10, 0.055), (0.17, 0.13, 0.075), mat="prop_paint_blue", b=0.012)
        p.box((0, 0.10, -0.075), (0.17, 0.11, 0.06), mat="prop_paint_blue", b=0.012)
        with p.fine():
            p.box((0, 0.025, 0.04), (0.16, 0.05, 0.17), mat="prop_paint_blue", b=0.008, skip="-y")
            p.box((0, 0.075, -0.01), (0.07, 0.05, 0.12), mat="prop_paint_blue", b=0.006)
            p.cyl((0, 0.075, -0.10), (0, 0.075, -0.19), 0.013, seg=8, mat="chrome")
            p.cyl((-0.085, 0.075, -0.18), (0.085, 0.075, -0.18), 0.007, seg=6, mat="chrome")
            for z in (0.012, -0.040):
                p.box((0, 0.145, z), (0.15, 0.030, 0.012), mat="metal_brushed", b=0.002)
    # Tool chest, hammer, coil of cable.
    p.box((0.52, H + 0.095, 0.10), (0.46, 0.19, 0.24), mat="metal_red", b=0.010, skip="-y")
    with p.fine():
        p.box((0.52, H + 0.198, 0.10), (0.16, 0.022, 0.03), mat="metal_black", b=0.006)
        p.box((0.52, H + 0.115, -0.022), (0.40, 0.006, 0.004), mat="metal_black", b=0, skip="+z")
        p.box((0.52, H + 0.12, -0.026), (0.05, 0.04, 0.012), mat="chrome", b=0.003, skip="+z")
        with p.at((0.02, H, -0.08), ry=25):
            p.cyl((0, 0.018, -0.13), (0, 0.018, 0.13), 0.013, seg=7, mat="wood_oak")
            p.box((0, 0.022, 0.135), (0.11, 0.034, 0.034), mat="metal_brushed", b=0.005)
        p.tube([(-0.22 + x, H + 0.012, 0.16 + z) for x, z in circle(0.085, 14)], 0.011, 5, closed=True, mat="prop_orange_plastic")
        p.tube([(-0.215 + x, H + 0.032, 0.165 + z) for x, z in circle(0.082, 14)], 0.011, 5, closed=True, mat="prop_orange_plastic")
        p.box((-0.42, 0.31, 0.0), (0.42, 0.19, 0.36), mat="plastic_grey", b=0.008, skip="-y")
    p.col((0, H - 0.03, 0), (W - 0.03, 0.06, D - 0.03), "wood")
    p.col((0.45, 0.50, 0), (0.62, 0.76, D - 0.14), "metal")
    p.col((-0.45, 0.16, 0), (0.80, 0.12, D - 0.16), "metal")
    p.col((-(W / 2 - 0.10), 0.42, 0), (0.06, 0.82, D - 0.10), "metal")
