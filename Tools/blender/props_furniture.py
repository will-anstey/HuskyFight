"""Seating, tables, beds and storage. Sizes and pivots follow Tools/campus/interior.py: used from -Z, backs at +Z."""
import math

import numpy as np

from props_lib import circle, prop, rrect, spline, variant, vec


def moulded(p, prof, width, dish=0.02, nu=4, nv=10, thick=0.012, mat=None, back=None, ends=0.12, curl=0.0):
    """Seat shell. prof is a side view of (z, y) points from the front edge to the top of the back.

    width is a number or a function of 0..1 along the profile, dish hollows the middle, ends narrows the last bit,
    curl (a number or a function like width) turns the sides up.
    """
    P = np.array(spline(prof, 8))
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    d_len = d[-1]
    d /= d_len
    vs = [0, 0.05] + [0.05 + (0.95 - ends) * (j + 1) / (nv - 5) for j in range(nv - 5)] + [1 - ends * (1 - math.sin(math.radians(a))) for a in (38, 68, 90)]

    def f(u, t):
        z, y = np.interp(t, d, P[:, 0]), np.interp(t, d, P[:, 1])
        z2, y2 = np.interp(min(1, t + 0.02), d, P[:, 0]), np.interp(min(1, t + 0.02), d, P[:, 1])
        z1, y1 = np.interp(max(0, t - 0.02), d, P[:, 0]), np.interp(max(0, t - 0.02), d, P[:, 1])
        ln = math.hypot(z2 - z1, y2 - y1) or 1
        nz, ny = -(y2 - y1) / ln, (z2 - z1) / ln       # towards the sitter
        w = width(t) if callable(width) else width
        e = max(0, (t - (1 - ends)) / ends) if ends else 0
        w -= 2 * ends * d_len * (1 - math.sqrt(max(0, 1 - e * e))) * 0.8        # round the top corners
        e = max(0, 1 - t / 0.05)
        w -= 0.05 * (1 - math.sqrt(max(0, 1 - e * e)))
        k = 1 - (2 * u - 1) ** 2
        s = -dish * k + (curl(t) if callable(curl) else curl) * (2 * u - 1) ** 4
        return ((u - 0.5) * w, y + ny * s, z + nz * s)
    p.shell(f, nu, nv, thick, mat=mat, back=back, flip=True, vs=vs)


# ---------------------------------------------------------------- chairs

@prop("chair_cafe", lods=(8, 60), note="one-piece shell, tube legs")
def chair_cafe(p):
    moulded(p, [(-0.23, 0.425), (-0.17, 0.445), (0.0, 0.435), (0.13, 0.44), (0.195, 0.50), (0.215, 0.62), (0.245, 0.80)],
            lambda t: 0.43 - 0.03 * t + 0.02 * math.sin(math.pi * min(1, t * 1.6)), dish=0.018, nu=4, nv=12, mat="plastic_red", ends=0.10)
    for s in (-1, 1):
        p.tube([(s * 0.20, 0.0, -0.215), (s * 0.165, 0.408, -0.165), (s * 0.165, 0.408, 0.125), (s * 0.20, 0.0, 0.225)], 0.0105, 6, bend=0.05, n=2, mat="chrome")
        with p.fine():
            for z in (-0.215, 0.225):
                p.cyl((s * 0.20, 0, z), (s * 0.20, 0.018, z), 0.015, seg=6, mat="plastic_black", caps=(False, True))
    with p.fine():
        p.tube([(-0.17, 0.402, -0.10), (0.17, 0.402, -0.10)], 0.009, 5, mat="chrome", caps=False)
        p.tube([(-0.17, 0.402, 0.09), (0.17, 0.402, 0.09)], 0.009, 5, mat="chrome", caps=False)
    p.col((0, 0.21, 0.02), (0.34, 0.42, 0.32), "plastic")
    p.col((0, 0.61, 0.215), (0.34, 0.38, 0.06), "plastic")


variant("chair_cafe_black", "chair_cafe", {"plastic_red": "plastic_black"})
variant("chair_cafe_wood", "chair_cafe", {"plastic_red": "wood_ply"})
variant("chair_cafe_white", "chair_cafe", {"plastic_red": "plastic_white"})


@prop("chair_tablet", lods=(9, 60), note="shell chair with a writing tablet on the sitter's right and a book rack")
def chair_tablet(p):
    x0 = -0.075
    with p.at((x0, 0, 0.09)):
        moulded(p, [(-0.24, 0.425), (-0.17, 0.445), (0.0, 0.43), (0.12, 0.435), (0.185, 0.49), (0.21, 0.60), (0.255, 0.85)],
                lambda t: 0.45 - 0.04 * t, dish=0.022, nu=4, nv=12, mat="plastic_blue", ends=0.12)
        for s in (-1, 1):
            p.tube([(s * 0.215, 0.0, -0.225), (s * 0.18, 0.402, -0.17), (s * 0.18, 0.402, 0.13), (s * 0.215, 0.0, 0.235)], 0.011, 6, bend=0.05, n=2, mat="chrome")
        with p.fine():
            # Book rack under the seat.
            p.tube([(-0.18, 0.20, -0.17), (0.18, 0.20, -0.17), (0.18, 0.20, 0.16), (-0.18, 0.20, 0.16)], 0.006, 4, closed=True, mat="chrome")
            for i in range(5):
                p.tube([(-0.12 + 0.06 * i, 0.20, -0.17), (-0.12 + 0.06 * i, 0.20, 0.16), (-0.12 + 0.06 * i, 0.26, 0.17)], 0.0035, 3, mat="chrome", caps=False)
    # Tablet arm: post, support bar and a paddle that reaches across the lap.
    p.tube([(x0 + 0.20, 0.42, 0.20), (x0 + 0.29, 0.46, 0.17), (x0 + 0.29, 0.66, 0.15), (x0 + 0.27, 0.665, -0.22)], 0.012, 6, bend=0.05, n=2, mat="chrome")
    top = [(0.31, 0.20), (0.325, 0.02), (0.325, -0.27), (0.28, -0.355), (0.18, -0.375), (0.02, -0.375), (-0.02, -0.33), (0.0, -0.20), (0.09, -0.12),
           (0.17, -0.04), (0.20, 0.10), (0.21, 0.20), (0.24, 0.235), (0.285, 0.235)]
    p.extrude([(x, z) for x, z in top], 0.672, 0.690, axis="y", bevel=0.003, mat="wood_oak", smooth=45, tol=0.05)
    p.col((x0, 0.21, 0.14), (0.36, 0.42, 0.26), "plastic")
    p.col((x0, 0.63, 0.31), (0.34, 0.40, 0.06), "plastic")


variant("chair_tablet_grey", "chair_tablet", {"plastic_blue": "plastic_grey"})
variant("chair_tablet_red", "chair_tablet", {"plastic_blue": "plastic_red"})
variant("chair_tablet_wood", "chair_tablet", {"plastic_blue": "wood_ply"})


@prop("chair_lecture", lods=(9, 60), note="fixed auditorium seat, 0.52 m pitch; collision leaves the row passable at 0.92 m spacing")
def chair_lecture(p):
    # Pedestal, side standards with arm pads, upholstered seat and back in a plastic outer shell.
    p.box((0, 0.012, 0.09), (0.20, 0.024, 0.30), mat="metal_black", skip="-y")
    p.box((0, 0.20, 0.10), (0.07, 0.36, 0.13), mat="metal_black", skip="-y+y", b=0.006)
    p.box((0, 0.385, 0.05), (0.38, 0.03, 0.20), mat="metal_black")
    p.rbox((0, 0.43, -0.03), (0.45, 0.075, 0.44), 0.028, crown=0.012, sub=(1, 0, 1), mat="fabric_red", rx=-3)
    p.box((0, 0.390, -0.03), (0.42, 0.02, 0.40), mat="plastic_black", rx=-3, b=0.004)
    with p.at((0, 0.46, 0.205), rx=13):
        p.rbox((0, 0.185, -0.028), (0.45, 0.40, 0.055), 0.025, mat="fabric_red", sub=(1, 0, 0), skip="+z")
        p.box((0, 0.17, 0.012), (0.47, 0.43, 0.025), mat="plastic_black", b=0.008)
    for s in (-1, 1):
        x = s * 0.243
        p.box((x, 0.47, 0.13), (0.026, 0.25, 0.07), mat="metal_black", b=0.005, lean=(0, -0.05))
        p.box((x, 0.612, 0.02), (0.045, 0.028, 0.32), mat="wood_oak", b=0.008)
        with p.fine():
            p.tube([(x * 0.86, 0.40, 0.10), (x, 0.40, 0.12)], 0.016, 6, mat="metal_black", caps=False)
    p.col((0, 0.21, 0.13), (0.44, 0.42, 0.22), "fabric")
    p.col((0, 0.62, 0.235), (0.44, 0.42, 0.08), "fabric")


variant("chair_lecture_grey", "chair_lecture", {"fabric_red": "fabric_grey"})
variant("chair_lecture_navy", "chair_lecture", {"fabric_red": "fabric_navy"})


@prop("chair_task", lods=(9, 60), note="five-star base on castors, mesh back")
def chair_task(p):
    for i in range(5):
        a = math.radians(90 + 72 * i)
        c, s = math.cos(a), math.sin(a)
        p.sweep([(0.03 * c, 0.105, -0.03 * s), (0.285 * c, 0.068, -0.285 * s)], [(-0.022, -0.012), (0.022, -0.012), (0.016, 0.014), (-0.016, 0.014)],
                mat="plastic_black", scale=[1.25, 0.8] if p.lod == 0 else [1.3, 1.0], caps=p.lod == 0)
        with p.fine():
            t = vec(-s, 0, -c) * 0.022
            o = vec(0.275 * c, 0.028, -0.275 * s)
            p.cyl(o - t, o + t, 0.028, seg=9, mat="rubber_black", bevel=0.004)
    with p.fine():
        p.cyl((0, 0.08, 0), (0, 0.13, 0), 0.038, seg=10, bevel=0.006, mat="plastic_black")
    p.cyl((0, 0.10, 0), (0, 0.42, 0), 0.024, seg=10, mat="chrome", caps=(False, False))
    with p.fine():
        p.box((0, 0.405, 0.02), (0.22, 0.035, 0.26), mat="plastic_black")
    p.rbox((0, 0.458, -0.01), (0.49, 0.075, 0.47), 0.034, sub=(1, 0, 1), crown=0.010, mat="fabric_grey")
    # Back: a curved mesh panel in a slim frame, on a spine.
    P = [(0.215, 0.545), (0.205, 0.66), (0.225, 0.80), (0.265, 0.955)]
    moulded(p, P, lambda t: 0.44 + 0.03 * math.sin(math.pi * t) - 0.05 * t, dish=0.035, nu=4, nv=8, thick=0.014, mat="fabric_grey", ends=0.18)
    with p.fine():
        for x in (-1, 1):
            p.tube([(x * 0.215, 0.545, 0.215), (x * 0.232, 0.66, 0.205), (x * 0.228, 0.80, 0.225), (x * 0.175, 0.955, 0.265)], 0.011, 5, bend=0.1, n=2, mat="plastic_black")
        p.tube([(-0.175, 0.957, 0.265), (0, 0.955, 0.300), (0.175, 0.957, 0.265)], 0.010, 5, mat="plastic_black")
        p.tube([(-0.215, 0.543, 0.215), (0, 0.543, 0.252), (0.215, 0.543, 0.215)], 0.010, 5, mat="plastic_black")
    p.sweep([(0, 0.40, 0.10), (0, 0.41, 0.255), (0, 0.56, 0.282), (0, 0.76, 0.268)], [(-0.009, -0.03), (0.009, -0.03), (0.009, 0.03), (-0.009, 0.03)],
            mat="plastic_black", up=(1, 0, 0), caps=p.lod == 0)
    for x in (-1, 1):
        with p.fine():
            p.tube([(x * 0.12, 0.405, 0.03), (x * 0.265, 0.415, 0.03), (x * 0.285, 0.63, 0.03)], 0.014, 6, bend=0.05, n=2, mat="plastic_black")
        with p.only(1):
            p.tube([(x * 0.25, 0.41, 0.03), (x * 0.285, 0.63, 0.03)], 0.014, 3, mat="plastic_black")
        p.box((x * 0.285, 0.645, 0.0), (0.075, 0.026, 0.24), mat="plastic_black", b=0.009, skip="" if p.lod == 0 else "-y")
    p.col((0, 0.21, 0), (0.42, 0.42, 0.42), "fabric")
    p.col((0, 0.68, 0.24), (0.40, 0.50, 0.08), "fabric")


variant("chair_task_red", "chair_task", {"fabric_grey": "fabric_red"})
variant("chair_task_orange", "chair_task", {"fabric_grey": "prop_fabric_rust"})


def lounge(p, w, seats, mat, legs="metal_black"):
    """Boxy lounge seating with loose cushions."""
    d, arm = 0.80, 0.125
    inner = w - 2 * arm
    p.box((0, 0.253, 0.0), (inner + 0.02, 0.185, d - 0.05), b=0.015, mat=mat)
    p.rbox((0, 0.50, d / 2 - 0.085), (inner + 0.02, 0.56, 0.15), 0.035, mat=mat, lean=(0, 0.02), sub=(1 if seats > 1 else 0, 0, 0))
    sw = inner / seats
    for i in range(seats):
        x = -inner / 2 + sw * (i + 0.5)
        p.rbox((x, 0.40, -0.055), (sw - 0.008, 0.155, d - 0.19), 0.035, sub=(1, 0, 1), crown=0.018, mat=mat, skip="-y")
        p.rbox((x, 0.615, d / 2 - 0.215), (sw - 0.012, 0.34, 0.13), 0.045, sub=(1, 0, 0), mat=mat, rx=9, skip="-y")
    for s in (-1, 1):
        p.rbox((s * (w / 2 - arm / 2), 0.375, 0), (arm, 0.43, d), 0.035, mat=mat)
        for z in (-d / 2 + 0.07, d / 2 - 0.07):
            p.cyl((s * (w / 2 - 0.08), 0, z), (s * (w / 2 - 0.08), 0.165, z), 0.016, seg=8, mat=legs, caps=(False, False))
    p.col((0, 0.21, -0.03), (w - 0.06, 0.42, d - 0.10), "fabric")
    p.col((0, 0.60, d / 2 - 0.10), (w - 0.06, 0.36, 0.16), "fabric")
    for s in (-1, 1):
        p.col((s * (w / 2 - arm / 2), 0.49, -0.05), (arm - 0.03, 0.17, d - 0.16), "fabric")


@prop("armchair", lods=(10, 60), note="lounge chair")
def armchair(p):
    lounge(p, 0.80, 1, "fabric_red")


@prop("sofa", lods=(12, 70), note="three-seat lounge sofa")
def sofa(p):
    lounge(p, 1.90, 3, "fabric_red")


for _n in ("armchair", "sofa"):
    for _c, _m in (("grey", "fabric_grey"), ("black", "leather_black"), ("navy", "fabric_navy"), ("orange", "prop_fabric_rust"), ("yellow", "prop_fabric_gold"),
                   ("teal", "prop_fabric_teal")):
        variant(f"{_n}_{_c}", _n, {"fabric_red": _m})


@prop("stool_lab", lods=(8, 50), note="height-adjustable round stool with a foot ring")
def stool_lab(p):
    p.lathe([(0, 0.625), (0.155, 0.625), (0.172, 0.637), (0.176, 0.660), (0.166, 0.680), (0.12, 0.688), (0, 0.688)], seg=16, mat="leather_black")
    p.cyl((0, 0.59, 0), (0, 0.626, 0), 0.09, seg=10, bevel=0.006, mat="metal_black")
    p.cyl((0, 0.10, 0), (0, 0.60, 0), 0.019, seg=8, mat="chrome", caps=(False, False))
    for i in range(5):
        a = math.radians(90 + 72 * i)
        c, s = math.cos(a), math.sin(a)
        p.tube([(0.02 * c, 0.33, -0.02 * s), (0.10 * c, 0.30, -0.10 * s), (0.185 * c, 0.0, -0.185 * s)], 0.011, 6, bend=0.07 if p.lod == 0 else 0, n=2, mat="metal_black", caps=False)
    p.tube([(x, 0.22, z) for x, z in circle(0.135, 16 if p.lod == 0 else 6)], 0.009, 6, closed=True, mat="chrome")
    p.col((0, 0.34, 0), (0.28, 0.66, 0.28), "metal")


@prop("stool_bar", lods=(8, 50), note="counter stool with a low back")
def stool_bar(p):
    p.extrude(rrect(0.36, 0.34, 0.06, 3), 0.655, 0.685, axis="y", bevel=0.006, mat="wood_oak", smooth=50)
    for x in (-1, 1):
        p.tube([(x * 0.18, 0, -0.18), (x * 0.145, 0.652, -0.13)], 0.012, 6, mat="metal_black")
        p.tube([(x * 0.18, 0, 0.18), (x * 0.150, 0.66, 0.145), (x * 0.150, 0.845, 0.175)], 0.012, 6, bend=0.1, n=2, mat="metal_black")
        p.tube([(x * 0.166, 0.27, -0.158), (x * 0.166, 0.27, 0.164)], 0.009, 5, mat="metal_black", caps=False)
    p.tube([(-0.166, 0.22, -0.162), (0.166, 0.22, -0.162)], 0.010, 5, mat="metal_black", caps=False)
    p.shell(lambda u, v: ((u - 0.5) * 0.33, 0.785 + 0.085 * v, 0.172 + 0.012 * v + 0.03 * (1 - (2 * u - 1) ** 2)), 6, 2, 0.014, mat="wood_oak", flip=True)
    p.col((0, 0.34, 0), (0.30, 0.68, 0.30), "wood")


# ---------------------------------------------------------------- tables

def tabletop(p, outline, y, t, mat, edge="plastic_black", bevel=0.003):
    """Laminate top with a contrasting edge band."""
    if p.lod == 0 and edge:
        from props_lib import inset
        o = outline if sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(outline, outline[1:] + outline[:1])) > 0 else outline[::-1]
        p.extrude(o, y - t, y - 0.003, axis="y", bevel=0.002, mat=edge, smooth=45)
        p.extrude(inset(o, 0.0015), y - 0.004, y, axis="y", bevel=0.0012, mat=mat, smooth=45, caps=(False, True))
    else:
        p.extrude(outline, y - t, y, axis="y", bevel=bevel, mat=mat, smooth=45)


@prop("table_seminar", lods=(12, 60), note="folding seminar table on T legs with castors")
def table_seminar(p):
    tabletop(p, rrect(1.8, 0.9, 0.04, 2), 0.74, 0.028, "prop_laminate_white")
    for s in (-1, 1):
        x = s * 0.68
        with p.fine():
            p.box((x, 0.695, 0), (0.05, 0.03, 0.70), mat="metal_grey", b=0.004)
        p.sweep([(x, 0.09, 0), (x, 0.70, 0)], rrect(0.035, 0.085, 0.012, 2 if p.lod == 0 else 0), mat="metal_grey", up=(0, 0, 1), caps=False)
        p.box((x, 0.075 if p.lod == 0 else 0.046, 0), (0.045, 0.035 if p.lod == 0 else 0.092, 0.74), mat="metal_grey", b=0.006)
        for z in (-0.34, 0.34):
            with p.fine():
                p.cyl((x - 0.018, 0.029, z), (x + 0.018, 0.029, z), 0.029, seg=10, bevel=0.004, mat="rubber_black")
                p.box((x, 0.052, z), (0.03, 0.02, 0.05), mat="plastic_black", b=0.003)
        p.box((0, 0.66, 0), (1.32, 0.04, 0.03), mat="metal_grey", b=0.004)
    p.col((0, 0.715, 0), (1.74, 0.05, 0.84), "wood")
    for s in (-1, 1):
        p.col((s * 0.68, 0.35, 0), (0.06, 0.68, 0.60), "metal")


@prop("table_round", lods=(12, 60))
def table_round(p):
    tabletop(p, circle(0.60, 28), 0.74, 0.028, "wood_oak")
    p.cyl((0, 0.03, 0), (0, 0.70, 0), 0.045, seg=14, mat="metal_black", caps=(False, False))
    p.lathe([(0, 0.0), (0.33, 0.0), (0.335, 0.008), (0.30, 0.018), (0.07, 0.034), (0.05, 0.06)], seg=24, mat="metal_black")
    p.box((0, 0.70, 0), (0.60, 0.02, 0.06), mat="metal_black", b=0.003)
    p.box((0, 0.70, 0), (0.06, 0.02, 0.60), mat="metal_black", b=0.003)
    p.col((0, 0.715, 0), (0.98, 0.05, 0.98), "wood")
    p.col((0, 0.35, 0), (0.16, 0.68, 0.16), "metal")


@prop("table_cafe", lods=(10, 60))
def table_cafe(p):
    tabletop(p, circle(0.40, 24), 0.74, 0.026, "prop_laminate_grey")
    p.cyl((0, 0.05, 0), (0, 0.71, 0), 0.034, seg=12, mat="metal_black", caps=(False, False))
    for i in range(4):
        a = math.radians(45 + 90 * i)
        c, s = math.cos(a), math.sin(a)
        p.sweep([(0.02 * c, 0.055, 0.02 * s), (0.30 * c, 0.022, 0.30 * s)], [(-0.028, -0.014), (0.028, -0.014), (0.02, 0.016), (-0.02, 0.016)], mat="metal_black", scale=[1.2, 0.75])
        with p.fine():
            p.cyl((0.285 * c, 0, 0.285 * s), (0.285 * c, 0.012, 0.285 * s), 0.018, seg=8, mat="plastic_black")
    p.cyl((0, 0.695, 0), (0, 0.714, 0), 0.13, seg=10, mat="metal_black")
    p.col((0, 0.715, 0), (0.64, 0.05, 0.64), "wood")
    p.col((0, 0.35, 0), (0.14, 0.68, 0.14), "metal")


variant("table_cafe_wood", "table_cafe", {"prop_laminate_grey": "wood_oak"})


@prop("table_study", lods=(12, 60), note="library table with a power spine and two reading lamps")
def table_study(p):
    W, D = 1.8, 1.0
    p.box((0, 0.722, 0), (W, 0.036, D), mat="wood_oak", b=0.005, grain=0)
    p.box((0, 0.675, 0), (W - 0.16, 0.06, D - 0.16), mat="wood_oak", b=0.004, skip="+y", grain=0)
    for sx in (-1, 1):
        for sz in (-1, 1):
            p.box((sx * (W / 2 - 0.075), 0.352, sz * (D / 2 - 0.075)), (0.07, 0.704, 0.07), mat="wood_oak", b=0.006, skip="+y", grain=1)
        with p.fine():
            p.box((sx * (W / 2 - 0.075), 0.16, 0), (0.035, 0.05, D - 0.22), mat="wood_oak", b=0.005, grain=2)
    # Power spine with outlets on both sides.
    p.box((0, 0.765, 0), (0.62, 0.05, 0.085), mat="plastic_black", b=0.008, skip="-y")
    with p.fine():
        for x in (-0.2, 0.0, 0.2):
            for z, f in ((-0.0432, "-z"), (0.0432, "+z")):
                p.card((x, 0.767, z), 0.075, 0.030, mat="plastic_white", face=f)
                for k in (-0.018, 0.018):
                    p.card((x + k, 0.767, z * 1.012), 0.010, 0.014, mat="plastic_black", face=f)
    for s in (-1, 1):
        x = s * 0.55
        p.cyl((x, 0.74, 0), (x, 0.752, 0), 0.055, seg=12, bevel=0.003, mat="metal_black", caps=(False, True))
        p.cyl((x, 0.75, 0), (x, 1.10, 0), 0.007, seg=6, mat="metal_black", caps=(False, False))
        p.box((x, 1.112, 0), (0.44, 0.026, 0.085), mat="metal_black", b=0.005, skip="-y")
        p.quad((x + 0.21, 1.099, -0.036), (x + 0.21, 1.099, 0.036), (x - 0.21, 1.099, 0.036), (x - 0.21, 1.099, -0.036), mat="light_warm")
        p.socket("light_l" if s < 0 else "light_r", (x, 1.09, 0), down=True)
    p.col((0, 0.71, 0), (W - 0.06, 0.06, D - 0.06), "wood")
    for s in (-1, 1):
        p.col((s * (W / 2 - 0.075), 0.34, 0), (0.07, 0.66, D - 0.12), "wood")


def monitor(p, c, w=0.54, h=0.32, ry=0, on=True):
    """Desktop monitor whose screen faces -Z before the turn."""
    with p.at(c, ry=ry):
        p.box((0, 0.006, 0.02), (0.24, 0.012, 0.18), mat="plastic_black", b=0.004, skip="-y")
        p.box((0, 0.12, 0.055), (0.05, 0.24, 0.018), mat="plastic_black", b=0.004)
        with p.at((0, 0.10, 0), rx=-4):
            p.box((0, h / 2 + 0.02, 0.012), (w, h + 0.025, 0.028), mat="plastic_black", b=0.005)
            p.card((0, h / 2 + 0.022, -0.0032), w - 0.022, h - 0.008, mat="screen_on" if on else "screen_off")


def keyboard(p, c, ry=0):
    with p.at(c, ry=ry):
        p.box((0, 0.009, 0), (0.42, 0.018, 0.13), mat="plastic_black", b=0.004, skip="-y")
        with p.fine():
            for i in range(4):
                p.box((-0.045, 0.0205, -0.042 + 0.028 * i), (0.30, 0.005, 0.021), mat="plastic_grey", b=0.0015, skip="-y")
            p.box((0.155, 0.0205, 0), (0.075, 0.005, 0.105), mat="plastic_grey", b=0.0015, skip="-y")


def paper_stack(p, c, h=0.02, ry=0, mat="paper_white"):
    p.box((c[0], c[1] + h / 2, c[2]), (0.216, h, 0.279), mat=mat, ry=ry, b=0, skip="-y")


def mug(p, c, mat="plastic_red"):
    with p.at(c):
        p.lathe([(0, 0.001), (0.036, 0.001), (0.040, 0.006), (0.040, 0.095), (0.036, 0.095), (0.035, 0.03), (0, 0.03)], seg=10, mat=mat)
        with p.fine():
            p.tube([(0.038, 0.075, 0), (0.066, 0.070, 0), (0.066, 0.032, 0), (0.038, 0.027, 0)], 0.005, 5, bend=0.02, n=2, mat=mat, caps=False)


def drawers(p, c, w, h, d, n, body="metal_grey", front=None, handle="metal_brushed", face=-1):
    """Cabinet of n equal drawers whose fronts look to face * Z."""
    x, y, z = c
    p.box((x, y + h / 2, z), (w, h, d), mat=body, b=0.004)
    g = h / n
    zf = z + face * (d / 2 + 0.006)
    for i in range(n):
        yy = y + g * (i + 0.5)
        with p.fine():
            p.box((x, yy, zf), (w - 0.014, g - 0.012, 0.018), mat=front or body, b=0.003, skip="+z" if face < 0 else "-z")
        p.box((x, yy + g * 0.24, zf + face * 0.022), (min(0.14, w * 0.5), 0.012, 0.018), mat=handle, b=0.003)


@prop("desk_office", lods=(11, 60), note="desk with a drawer pedestal, monitor, papers, phone and lamp")
def desk_office(p):
    W, D = 1.6, 0.8
    p.box((0, 0.725, 0), (W, 0.030, D), mat="wood_oak", b=0.004, grain=0)
    p.box((-W / 2 + 0.02, 0.355, 0.0), (0.03, 0.71, D - 0.06), mat="wood_oak", b=0.003, skip="+y")
    p.box((0.02, 0.47, D / 2 - 0.06), (W - 0.12, 0.46, 0.02), mat="wood_oak", b=0.002, grain=0)
    drawers(p, (W / 2 - 0.23, 0.02, 0.0), 0.42, 0.69, D - 0.10, 3, body="metal_grey")
    monitor(p, (-0.10, 0.74, 0.16), ry=-6)
    keyboard(p, (-0.13, 0.74, -0.17), ry=-3)
    with p.fine():
        p.rbox((0.17, 0.753, -0.17), (0.062, 0.03, 0.105), 0.012, mat="plastic_black", skip="-y")
        paper_stack(p, (0.55, 0.74, -0.12), 0.026, 8)
        paper_stack(p, (0.545, 0.766, -0.11), 0.010, -11)
        p.box((0.55, 0.755, 0.20), (0.18, 0.03, 0.20), mat="plastic_black", b=0.006, rx=8, skip="-y")
        p.box((0.488, 0.782, 0.20), (0.05, 0.034, 0.21), mat="plastic_black", b=0.010, rx=8)
        mug(p, (-0.60, 0.74, 0.05))
    p.col((0, 0.72, 0), (W - 0.05, 0.05, D - 0.05), "wood")
    p.col((W / 2 - 0.23, 0.35, 0), (0.40, 0.68, D - 0.12), "metal")
    p.col((-W / 2 + 0.03, 0.35, 0), (0.05, 0.68, D - 0.10), "wood")
    p.col((-0.2, 0.47, D / 2 - 0.06), (W - 0.55, 0.44, 0.04), "wood")


@prop("desk_dorm", lods=(10, 50), note="oak student desk with a shelf, books and a lamp")
def desk_dorm(p):
    W, D = 1.1, 0.6
    p.box((0, 0.735, 0), (W, 0.028, D), mat="wood_oak", b=0.004, grain=0)
    for s in (-1, 1):
        p.box((s * (W / 2 - 0.02), 0.36, 0), (0.028, 0.72, D - 0.03), mat="wood_oak", b=0.003, skip="+y", grain=1)
    p.box((0, 0.50, D / 2 - 0.04), (W - 0.07, 0.42, 0.018), mat="wood_oak", b=0.002, grain=0)
    p.box((W / 2 - 0.24, 0.655, -0.02), (0.40, 0.12, D - 0.08), mat="wood_oak", b=0.002)
    p.box((W / 2 - 0.24, 0.655, -D / 2 + 0.028), (0.38, 0.10, 0.018), mat="wood_oak", b=0.003, grain=0)
    p.box((W / 2 - 0.24, 0.655, -D / 2 + 0.012), (0.10, 0.012, 0.016), mat="metal_black", b=0.003)
    # Shelf over the back edge, with books.
    for s in (-1, 1):
        p.box((s * (W / 2 - 0.02), 0.90, D / 2 - 0.11), (0.022, 0.30, 0.20), mat="wood_oak", b=0.002, skip="-y", grain=1)
    p.box((0, 1.045, D / 2 - 0.11), (W, 0.020, 0.21), mat="wood_oak", b=0.003, grain=0)
    p.box((0, 0.89, D / 2 - 0.016), (W - 0.05, 0.30, 0.010), mat="wood_oak", b=0, grain=0)
    books(p, -0.50, -0.12, 0.749, D / 2 - 0.20, 0.17, 0.25, -1)
    with p.fine():
        p.cyl((0.36, 0.749, 0.14), (0.36, 0.764, 0.14), 0.060, seg=12, bevel=0.004, mat="metal_black", caps=(False, True))
        p.tube([(0.36, 0.764, 0.14), (0.38, 0.96, 0.10), (0.22, 1.02, -0.06)], 0.007, 5, mat="metal_black")
        p.lathe([(0.018, 0.035), (0.055, -0.035), (0.050, -0.035), (0.012, 0.030)], seg=10, mat="metal_black", c=(0.21, 1.015, -0.07))
        p.box((-0.02, 0.755, -0.05), (0.32, 0.014, 0.22), mat="metal_grey", b=0.004, skip="-y")
        with p.at((-0.02, 0.762, 0.058), rx=-18):
            p.box((0, 0.105, 0.0), (0.32, 0.21, 0.008), mat="metal_grey", b=0.003)
            p.card((0, 0.107, -0.0046), 0.30, 0.185, mat="screen_on")
        p.box((-0.02, 0.7625, -0.075), (0.27, 0.002, 0.10), mat="plastic_black", b=0, skip="-y")
    p.col((0, 0.72, 0), (W - 0.05, 0.05, D - 0.05), "wood")
    for s in (-1, 1):
        p.col((s * (W / 2 - 0.03), 0.35, 0), (0.05, 0.68, D - 0.08), "wood")
    p.col((0, 0.90, D / 2 - 0.10), (W - 0.06, 0.28, 0.14), "wood")


@prop("desk_computer", lods=(11, 60), note="lab workstation with monitor, keyboard and tower")
def desk_computer(p):
    W, D = 1.4, 0.75
    tabletop(p, rrect(W, D, 0.02, 1), 0.74, 0.028, "prop_laminate_white")
    for s in (-1, 1):
        x = s * (W / 2 - 0.08)
        p.box((x, 0.36, 0.05), (0.045, 0.68, 0.07), mat="metal_grey", b=0.006, skip="-y+y")
        p.box((x, 0.02, 0), (0.05, 0.036, D - 0.10), mat="metal_grey", b=0.007)
        p.box((x, 0.697, 0), (0.045, 0.028, D - 0.14), mat="metal_grey", b=0.004)
    p.box((0, 0.52, D / 2 - 0.09), (W - 0.24, 0.34, 0.016), mat="metal_grey", b=0.002)
    monitor(p, (0.0, 0.74, 0.14), w=0.60, h=0.35)
    keyboard(p, (0.0, 0.74, -0.18))
    with p.fine():
        p.rbox((0.30, 0.753, -0.18), (0.062, 0.030, 0.105), 0.012, mat="plastic_black", skip="-y")
        p.box((0.30, 0.7415, -0.18), (0.22, 0.003, 0.19), mat="fabric_navy", b=0.001, skip="-y")
    p.box((0.50, 0.92, 0.10), (0.175, 0.36, 0.42), mat="plastic_black", b=0.006, skip="-y")
    with p.fine():
        p.box((0.50, 0.92, -0.114), (0.15, 0.33, 0.012), mat="metal_grey", b=0.003, skip="+z")
        p.card((0.545, 1.05, -0.1204), 0.012, 0.012, mat="led_blue")
        p.box((0.50, 1.02, -0.121), (0.13, 0.012, 0.004), mat="plastic_black", b=0.001, skip="+z")
    p.col((0, 0.72, 0), (W - 0.05, 0.05, D - 0.05), "wood")
    for s in (-1, 1):
        p.col((s * (W / 2 - 0.08), 0.35, 0), (0.06, 0.68, D - 0.12), "metal")
    p.col((0.50, 0.92, 0.10), (0.16, 0.34, 0.40), "metal")


# ---------------------------------------------------------------- dorm

@prop("bed_dorm", lods=(11, 50), note="extra-long twin in oak, headboard at +Z, made up with a red blanket")
def bed_dorm(p):
    W, D = 1.0, 2.05
    for s in (-1, 1):
        for z, h in ((-D / 2 + 0.035, 0.72), (D / 2 - 0.035, 0.90)):
            p.box((s * (W / 2 - 0.03), h / 2, z), (0.06, h, 0.06), mat="wood_oak", b=0.006, skip="-y", grain=1)
        p.box((s * (W / 2 - 0.022), 0.415, 0), (0.03, 0.15, D - 0.12), mat="wood_oak", b=0.005, grain=2)
    for z, h in ((-D / 2 + 0.035, 0.72), (D / 2 - 0.035, 0.90)):
        with p.fine():
            p.box((0, h - 0.055, z), (W - 0.12, 0.09, 0.032), mat="wood_oak", b=0.006, grain=0)
            p.box((0, 0.42, z), (W - 0.12, 0.09, 0.028), mat="wood_oak", b=0.005, grain=0)
            n = 6
            for i in range(n):
                p.box((-0.36 + 0.144 * i, (h - 0.10 + 0.465) / 2, z), (0.045, h - 0.10 - 0.465, 0.016), mat="wood_oak", b=0.003, skip="-y+y", grain=1)
        with p.only(1):
            p.box((0, (h + 0.36) / 2, z), (W - 0.12, h - 0.38, 0.030), mat="wood_oak", skip="-y")
    p.rbox((0, 0.565, 0.0), (0.92, 0.19, 1.93), 0.045, mat="prop_mattress", skip="-y")
    # Blanket over the lower two thirds, folded back, and a pillow.
    p.rbox((0, 0.585, -0.26), (0.955, 0.19, 1.42), 0.050, sub=(1, 0, 2), crown=0.02, mat="fabric_red", skip="-y")
    p.rbox((0, 0.678, 0.40), (0.95, 0.034, 0.24), 0.016, mat="paper_white", skip="-y")
    p.rbox((0.0, 0.705, 0.76), (0.62, 0.13, 0.36), 0.062, sub=(1, 0, 1), crown=0.02, mat="paper_white", rx=5)
    p.col((0, 0.33, 0), (W - 0.08, 0.64, D - 0.10), "fabric")
    p.col((0, 0.45, D / 2 - 0.035), (W - 0.06, 0.88, 0.06), "wood")


variant("bed_dorm_grey", "bed_dorm", {"fabric_red": "fabric_grey"})
variant("bed_dorm_navy", "bed_dorm", {"fabric_red": "fabric_navy"})


@prop("wardrobe", lods=(12, 60), note="two-door oak wardrobe over a drawer")
def wardrobe(p):
    W, D, H = 0.9, 0.6, 1.9
    p.box((0, 0.04, 0.02), (W - 0.04, 0.08, D - 0.06), mat="plastic_black", b=0.002, skip="-y")
    p.box((0, 0.08 + (H - 0.08) / 2, 0.01), (W, H - 0.08, D - 0.03), mat="wood_oak", b=0.004, grain=1)
    zf = -D / 2 + 0.011
    for s in (-1, 1):
        p.box((s * W / 4, 1.13, zf), (W / 2 - 0.008, 1.50, 0.022), mat="wood_oak", b=0.004, skip="+z", grain=1)
        p.box((s * 0.035, 1.08, zf - 0.024), (0.014, 0.16, 0.022), mat="metal_brushed", b=0.004)
        p.box((s * W / 4, 0.23, zf), (W / 2 - 0.008, 0.27, 0.022), mat="wood_oak", b=0.004, skip="+z", grain=0)
        p.box((s * W / 4, 0.30, zf - 0.020), (0.12, 0.012, 0.018), mat="metal_brushed", b=0.003)
    p.col((0, H / 2, 0), (W - 0.04, H, D - 0.05), "wood")


# ---------------------------------------------------------------- shelves

# Size of one repeat of the book_spines texture and its rows of books, top to bottom, as fractions (top, bottom).
SPINES = dict(width=1.0, rows=[(0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0)])


def books(p, x0, x1, y, z, depth, height, face, fill=1.0):
    """A row of books standing at height y between x0 and x1, spines at z looking to face * Z."""
    r = p.rng
    row = r.choice(SPINES["rows"])
    F = "-z" if face < 0 else "+z"

    def spines(a, b, h, zz):
        u = r.random()
        w = (b - a) / SPINES["width"]
        # Pictures run left to right for the viewer, whichever way the shelf looks.
        p.card(((a + b) / 2, y + h / 2, zz), b - a, h, uv=(u, row[0], u + w, row[1]), mat="book_spines", face=F)
    if p.lod:
        if fill > 0.4:
            spines(x0 + 0.01, x0 + (x1 - x0) * min(1, fill + 0.06) - 0.01, height * 0.88, z + face * -0.006)
        return
    x = x0 + 0.004
    end = x0 + (x1 - x0) * fill
    while x < end - 0.05:
        w = min(r.uniform(0.11, 0.30), end - x)
        if end - x - w < 0.06:
            w = end - x
        h = height * r.uniform(0.74, 0.98)
        dz = r.uniform(0.0, 0.022)
        zz = z - face * dz
        spines(x, x + w, h, zz)
        zb = z - face * depth
        t = (x, y + h, min(zz, zb)), (x, y + h, max(zz, zb)), (x + w, y + h, max(zz, zb)), (x + w, y + h, min(zz, zb))
        p.quad(*t, mat="paper_white")
        for xx, fc in ((x, "-x"), (x + w, "+x")):
            p.card((xx, y + h / 2, (zz + zb) / 2), depth - dz, h, mat="cardboard", face=fc, var=r.random())
        x += w + (0.0 if r.random() < 0.7 else r.uniform(0.004, 0.03))
        if r.random() < 0.16 and end - x > 0.12:
            # One book leaning on the group before it.
            with p.at((x + 0.030, y, z - face * depth / 2), rz=9):
                u = r.random()
                p.box((0.0, height * 0.41, 0), (0.030, height * 0.80, depth * 0.94), mat="cardboard", b=0, var=r.random(), skip="-y")
                p.card((0, height * 0.41, face * (depth * 0.47 + 0.001)), 0.030, height * 0.80, uv=(u, row[0], u + 0.03, row[1]), mat="book_spines", face=F)
            x += 0.085


@prop("shelf_books", lods=(12, 60), note="double-sided steel library stack; repeats every 0.9 m along X")
def shelf_books(p):
    W, D, H, n = 0.9, 0.6, 2.1, 6
    for s in (-1, 1):
        p.box((s * (W / 2 - 0.0125), H / 2, 0), (0.025, H, D - 0.03), mat="metal_grey", b=0.004, skip="-y")
    p.box((0, 0.045, 0), (W - 0.05, 0.09, D - 0.05), mat="metal_grey", b=0.004, skip="-y")
    p.box((0, H - 0.0125, 0), (W - 0.05, 0.022, D - 0.04), mat="metal_grey", b=0.003)
    p.box((0, H / 2, 0), (W - 0.05, H - 0.12, 0.006), mat="metal_grey", b=0)
    pitch = (H - 0.11) / n
    for i in range(n):
        y = 0.09 + pitch * i
        if i:
            p.box((0, y - 0.009, 0), (W - 0.052, 0.018, D - 0.045), mat="metal_grey", b=0.003)
        for f in (-1, 1):
            fill = 1.0 if p.lod else p.rng.choice((1, 1, 1, 0.9, 0.72, 0.5))
            books(p, -W / 2 + 0.03, W / 2 - 0.03, y, f * (D / 2 - 0.045), 0.215, pitch - 0.035, f, fill)
    with p.fine():
        for s in (-1, 1):
            p.card((s * (W / 2 + 0.0012), 1.62, 0), 0.20, 0.13, mat="paper_white", face="+x" if s > 0 else "-x")
    p.col((0, H / 2, 0), (W, H, D - 0.06), "metal")


@prop("shelf_low", lods=(10, 50), note="three-shelf oak bookcase, back to the wall")
def shelf_low(p):
    W, D, H = 0.9, 0.35, 1.1
    for s in (-1, 1):
        p.box((s * (W / 2 - 0.011), H / 2, 0), (0.022, H, D), mat="wood_oak", b=0.003, skip="-y", grain=1)
    p.box((0, H - 0.012, 0), (W, 0.026, D + 0.01), mat="wood_oak", b=0.004, grain=0)
    p.box((0, H / 2, D / 2 - 0.006), (W - 0.04, H - 0.03, 0.010), mat="wood_oak", b=0, grain=0)
    p.box((0, 0.035, -D / 2 + 0.03), (W - 0.044, 0.07, 0.016), mat="wood_oak", b=0.002, grain=0)
    ys = (0.08, 0.42, 0.755)
    for i, y in enumerate(ys):
        p.box((0, y - 0.011, 0.0), (W - 0.044, 0.022, D - 0.02), mat="wood_oak", b=0.003, grain=0)
        books(p, -W / 2 + 0.028, W / 2 - 0.028, y, -D / 2 + 0.06, 0.22, 0.29, -1, (1.0, 0.72, 0.9)[i])
    with p.fine():
        p.lathe([(0, 0), (0.05, 0), (0.075, 0.07), (0.05, 0.15), (0.032, 0.17), (0.038, 0.19), (0, 0.17)], seg=12, mat="prop_porcelain", c=(0.30, 0.42, -0.02))
    p.col((0, H / 2, 0), (W - 0.03, H, D - 0.04), "wood")


@prop("shelf_lab", lods=(12, 50), note="steel shelving with boxes, bottles and carboys")
def shelf_lab(p):
    W, D, H = 1.0, 0.45, 1.9
    for sx in (-1, 1):
        for sz in (-1, 1):
            p.box((sx * (W / 2 - 0.02), H / 2, sz * (D / 2 - 0.02)), (0.035, H, 0.035), mat="metal_grey", b=0.004, skip="-y+y")
    ys = (0.12, 0.56, 1.00, 1.44, 1.86)
    for y in ys:
        p.box((0, y, 0), (W - 0.04, 0.032, D - 0.02), mat="metal_grey", b=0.004)
    r = p.rng
    # Boxes on two shelves, glassware and carboys on the others.
    for y, items in ((0.136, 3), (1.016, 4)):
        x = -W / 2 + 0.06
        for i in range(items):
            w = (W - 0.16) / items - 0.02
            h = r.uniform(0.17, 0.32)
            p.box((x + w / 2, y + h / 2, 0.01), (w, h, 0.32), mat="cardboard" if i % 2 == 0 else "plastic_blue", b=0.003, ry=r.uniform(-5, 5), skip="-y")
            with p.fine():
                p.card((x + w / 2, y + h * 0.45, -0.158), w * 0.45, h * 0.32, mat="paper_white")
            x += w + 0.03
    for i in range(3):
        c = (-0.32 + 0.32 * i, 0.576, 0.0)
        with p.only(1):
            p.box((c[0], 0.70, 0), (0.2, 0.25, 0.2), mat=("plastic_white", "prop_liquid_blue", "prop_liquid_amber")[i], skip="-y")
        with p.fine():
            p.lathe([(0, 0), (0.105, 0), (0.115, 0.02), (0.115, 0.20), (0.07, 0.265), (0.03, 0.285), (0.03, 0.315), (0, 0.315)], seg=12, mat=("plastic_white", "prop_liquid_blue", "prop_liquid_amber")[i], c=c)
    with p.fine():
        for i in range(8):
            c = (-0.40 + 0.115 * i, 1.456, -0.06 + 0.10 * (i % 2))
            p.lathe([(0, 0), (0.036, 0), (0.038, 0.10), (0.014, 0.135), (0.014, 0.17), (0, 0.17)], seg=8,
                    mat=("prop_liquid_amber", "plastic_white", "prop_liquid_blue", "plastic_white")[i % 4], c=c)
    with p.only(1):
        p.box((0, 1.53, 0), (0.8, 0.15, 0.16), mat="plastic_white", skip="-y")
    p.col((0, H / 2, 0), (W - 0.03, H, D - 0.04), "metal")


@prop("cabinet_file", lods=(10, 50), note="four-drawer steel filing cabinet")
def cabinet_file(p):
    W, D, H = 0.46, 0.62, 1.32
    p.box((0, H / 2, 0.012), (W, H, D - 0.024), mat="metal_grey", b=0.006, skip="-y")
    g = (H - 0.07) / 4
    for i in range(4):
        y = 0.05 + g * (i + 0.5)
        p.box((0, y, -D / 2 + 0.013), (W - 0.03, g - 0.012, 0.022), mat="metal_grey", b=0.005, skip="+z")
        with p.fine():
            p.box((0, y + 0.055, -D / 2 - 0.004), (0.085, 0.045, 0.006), mat="chrome", b=0.001, skip="+z")
            p.card((0, y + 0.055, -D / 2 - 0.0074), 0.070, 0.030, mat="paper_white")
        p.box((0, y - 0.03, -D / 2 - 0.010), (0.12, 0.022, 0.026), mat="chrome", b=0.006)
    with p.fine():
        p.cyl((0.17, H - 0.055, -D / 2 - 0.006), (0.17, H - 0.055, -D / 2 + 0.006), 0.011, seg=8, mat="chrome", caps=(True, False))
    p.col((0, H / 2, 0), (W - 0.03, H, D - 0.05), "metal")
