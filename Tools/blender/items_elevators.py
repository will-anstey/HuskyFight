"""Elevator cab, its sliding doors, the frame around a landing and the digits of its displays.

Cab: the origin is the middle of the floor, the inside measures 1.90 x 1.60 x 2.40 m and the door side is -Z.
Door leaves: the origin is on the floor at the edge of the closed opening. The leaf runs from there towards +X to the
middle of the opening and is centred on z = 0. Both faces are equal, so the second leaf is the same mesh turned by 180
degrees on the other edge. To open, both leaves slide outwards by their own width.
Frame: the origin is on the floor in the middle of the opening, in the plane of the wall. The front is -Z.
"""
import numpy as np

import items_kit as kit
from items_kit import BACK, DOWN, FWD, LEFT, RIGHT, UP, bend, rect, vec

W, D, H = 1.90, 1.60, 2.40               # inside of the cab
DW, DH = 1.10, 2.10                      # clear opening of the doors
SHELL = 0.05                             # wall thickness of the cab
CAB_DOOR, LANDING_DOOR = 0.875, 0.930    # planes of the two pairs of doors in front of the middle of the cab
METAL, PLASTIC = 2, 14                   # HFCore.SurfaceTag
X, Z = W / 2, D / 2


def span(x0, x1, y0, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def arrow(m, at, tip, n, size, mat, to=0):
    """Flat triangle that points along tip."""
    c, side = np.asarray(at, float), np.cross(n, tip) * size
    m.add(kit.Part([c + tip * size, c - tip * size * 0.75 + side, c - tip * size * 0.75 - side], [n] * 3, [(0, 0), (1, 0), (0, 1)], [(0, 1, 2)], mat).orient().props(occlude=False, ao=0), to)


def button(m, x, y, z, label=None, mat="plastic_black", ink="plastic_white", d=BACK, r=0.0165):
    """Round push button in a polished ring."""
    m.lathe([(0, r + 0.0050), (0.0030, r + 0.0045, 0.001), (0.0030, r)], (x, y, z), d, "chrome", 18, to=1)
    m.lathe([(0.0008, r + 0.0004), (0.0042, r - 0.0006, 0.001), (0.0036, 0)], (x, y, z), d, mat, 18, to=1)
    if label:
        m.write(label, vec(x, y, z) + d * 0.0042, d, UP, 0.0165 if len(label) < 2 else 0.0125, ink, 0.19)


def elevator_cab(m):
    """Walnut panels between brushed steel, a mirror, a handrail all the way round and a ceiling of light."""
    fine = m.lod == 0
    m.socket("display", (0, 2.2475, -Z + 0.0125), BACK), m.socket("light", (0, H - 0.06, 0), DOWN, FWD)
    m.socket("door", (0, 0, -CAB_DOOR)), m.socket("landing", (0, 0, -LANDING_DOOR))
    # Shell. The panels stand 12 mm in front of it, which leaves dark joints between them.
    j, ox, oz = 0.012, X + SHELL, Z + SHELL
    m.box((2 * ox, 0.076, 2 * oz), (0, -0.042, 0), "metal_grey", r=0, b=0)
    m.extrude(rect(W, D), -0.004, 0, "rubber_floor", b=0, axis="y", cap=(0, 1))
    m.box((2 * ox, 0.060, 2 * oz), (0, H + 0.070, 0), "metal_grey", r=0, b=0)
    for s in (1, -1):
        m.box((SHELL - j, H + 0.04, 2 * oz), (s * (X + (SHELL + j) / 2), H / 2 + 0.02, 0), "metal_black", r=0, b=0)
    m.box((W + 2 * j, H + 0.04, SHELL - j), (0, H / 2 + 0.02, Z + (SHELL + j) / 2), "metal_black", r=0, b=0)
    # Side walls: kick plate, three tall panels, steel band under the ceiling.
    y0, y1 = 0.152, 2.262
    g = m.mark()
    for a, b in ((-0.795, -0.271), (-0.262, 0.262), (0.271, 0.795)) if m.lod < 2 else ((-0.795, 0.795),):
        m.extrude(span(a, b, y0, y1), X, X + j, "prop_lift_wood", b=0.0022, cap=(1, 0))
    m.extrude(span(-Z + 0.002, Z - 0.002, 0.004, y0 - 0.009), X, X + j, "prop_lift_steel", b=0.0015, cap=(1, 0))
    m.extrude(span(-Z + 0.002, Z - 0.002, y1 + 0.009, H), X, X + j, "prop_lift_steel", b=0.0015, cap=(1, 0))
    m.mirror(g)
    # Rear wall with the mirror over a low panel.
    back = lambda a, b, c, d, mat, bevel=0.0022: m.extrude(span(a, b, c, d), -Z - j, -Z, mat, b=bevel, axis="z", cap=(0, 1))
    back(-X + 0.005, -0.4765, y0, y1, "prop_lift_wood"), back(0.4765, X - 0.005, y0, y1, "prop_lift_wood")
    back(-0.4675, 0.4675, y0, 0.985, "prop_lift_wood")
    back(-0.4675, 0.4675, 0.994, y1, "prop_lift_steel", 0.004), m.extrude(span(-0.4100, 0.4100, 1.0115, y1 - 0.0175), -Z, -Z + 0.004, "prop_lift_mirror", b=0.0035, axis="z", cap=(0, 1))
    for x in (-0.4385, 0.4385):  # tubes of light on both sides of it
        m.extrude(rect(0.030, y1 - 1.060, x, (y1 + 1.0) / 2), -Z - 0.002, -Z + 0.007, "light_panel", r=0.012, k=2, b=0.004, axis="z", cap=(0, 1))
    back(-X + 0.002, X - 0.002, 0.004, y0 - 0.009, "prop_lift_steel", 0.0015), back(-X + 0.002, X - 0.002, y1 + 0.009, H, "prop_lift_steel", 0.0015)
    # Handrail.
    r, y, off = 0.0190, 0.900, 0.062
    ends = [(-X, y, -0.610), (-X + off, y, -0.610), (-X + off, y, Z - off), (X - off, y, Z - off), (X - off, y, -0.610), (X, y, -0.610)]
    m.sweep(bend(ends, 0.045, 5 if fine else 2), r, "prop_lift_steel", 12)
    for p, d in [((s * X, y, z), LEFT * s) for s in (1, -1) for z in (-0.120, 0.440)] + [((x, y, Z), FWD) for x in (-0.560, 0.0, 0.560)]:
        m.lathe([(-0.002, 0.024), (0.005, 0.024, 0.002), (0.005, 0.0075), (off - r * 0.7, 0.0075)], p, d, "prop_lift_steel", 14, to=1)
    # Front wall around the door, threshold with its two grooves.
    e = DW / 2
    m.extrude([(-ox, 0), (-e, 0), (-e, DH), (e, DH), (e, 0), (ox, 0), (ox, H + 0.04), (-ox, H + 0.04)], Z, Z + SHELL, "prop_lift_steel", b=0.003, axis="z").swap()
    m.extrude(span(Z - 0.002, LANDING_DOOR - 0.026, -0.020, 0.002), -e - 0.03, e + 0.03, "prop_lift_steel", b=0.0012)
    for f in (Z + 0.020, CAB_DOOR) if m.lod < 2 else ():
        m.card((-e, 0.0026, -f - 0.005), (e, 0.0026, -f - 0.005), (e, 0.0026, -f + 0.005), (-e, 0.0026, -f + 0.005), "rubber_black")
    # Ceiling: six fields of light in a white grid.
    fields = [(x, z) for x in (-0.600, 0, 0.600) for z in (-0.385, 0.385)]
    cell = lambda x, z, w=0.530, d=0.670: rect(w, d, x, -z)
    m.extrude(rect(W, D), H, H + 0.040, "metal_white", b=0, axis="y", holes=[cell(*c) for c in fields] if fine else (), cap=(1, 0))
    for c in fields:
        m.extrude(cell(*c, 0.532, 0.672) if fine else cell(*c), H + 0.022 if fine else H - 0.002, H + 0.024, "light_panel", b=0, axis="y", cap=(1, 0))
    # Display over the door. The game puts the digits of the floor between the arrows.
    m.box((0.340, 0.112, 0.014), (0, 2.2475, -Z + 0.005), "plastic_black", r=0.006, k=2, b=0.003, axis="z")
    for s, k in ((-1, 1), (1, -1)):
        arrow(m, (s * 0.128, 2.2475, -Z + 0.0126), UP * k, BACK, 0.0165, "led_red", 1)
    # Panel with its buttons on the right of the door as seen from inside.
    px, pz = 0.750, -Z + 0.008
    m.extrude(rect(0.216, 1.200, px, 1.460), Z - 0.008, Z + 0.001, "metal_black", r=0.012, k=3, b=0.0025, axis="z")
    if m.lod < 2:
        for i, t in enumerate(("B", "G", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10")):
            button(m, px + (-0.040, 0.040)[i % 2], 1.075 + 0.062 * (i // 2), pz, t)
        button(m, px, 0.925, pz, None, "plastic_red", r=0.021)
        for s in (-1, 1):  # close and open the door
            button(m, px + s * 0.040, 0.998, pz)
            for q in (-1, 1):
                arrow(m, (px + s * 0.040 + q * 0.0065, 0.998, pz + 0.0044), RIGHT * q * s, BACK, 0.0052, "plastic_white")
        m.extrude(rect(0.168, 0.210, px, 1.905), Z - 0.0092, Z - 0.007, "prop_lift_steel", r=0.006, k=2, b=0.0008, axis="z")
        z = pz + 0.0012
        for t, y, h in (("MAX. 16 HUSKIES", 1.965, 0.0125), ("1200 KG", 1.940, 0.0125), ("NO SLEDS", 1.880, 0.0170), ("NO SNOWBALLS", 1.850, 0.0125)):
            m.write(t, (px, y, z), BACK, UP, h, "plastic_black", 0.17)
        m.box((0.110, 0.0012, 0.0006), (px, 1.912, z), "plastic_black", r=0, b=0, to=0)
        for i in range(7 if fine else 0):  # loudspeaker
            m.box((0.070, 0.0032, 0.0010), (px, 1.540 + 0.0085 * i, pz), "rubber_black", r=0.0015, b=0)
        m.write("IN CASE OF BLIZZARD KEEP CALM", (px, 1.650, pz), BACK, UP, 0.0085, "plastic_white", 0.17)
    # Notice in a snap frame on the other side.
    m.extrude(rect(0.268, 0.362, -px, 1.560), Z - 0.010, Z + 0.001, "chrome", r=0.003, k=1, b=0.003, axis="z", holes=[rect(0.240, 0.334, -px, 1.560)] if fine else (), to=1)
    m.decal("poster", (-px, 1.560, -Z + (0.004 if fine else 0.0105)), BACK, UP, 0.240, 0.336, mat="prop_items_gloss", to=1)
    # Collision.
    m.solid((0, -0.040, 0), (2 * ox, 0.080, 2 * oz + 0.05), PLASTIC), m.solid((0, H + 0.050, 0), (2 * ox, 0.100, 2 * oz), METAL)
    for s in (1, -1):
        m.solid((s * (X + SHELL / 2), H / 2, 0), (SHELL, H, 2 * oz), METAL), m.solid((s * (e + ox) / 2, H / 2, -Z - SHELL / 2), (ox - e, H, SHELL), METAL)
    m.solid((0, H / 2, Z + SHELL / 2), (W, H, SHELL), METAL), m.solid((0, (DH + H) / 2, -Z - SHELL / 2), (DW, H - DH, SHELL), METAL)


def leaf(m, landing):
    """Brushed steel leaf with a rubber seal where the two leaves meet. It overlaps the frame by 15 mm at the side and at the top."""
    t, x0, x1, y0, y1 = 0.015, -0.015, DW / 2 - 0.0025, 0.005, DH + 0.015
    m.extrude(span(x0, x1, y0, y1), -t, t, "prop_lift_steel", b=0.0028, axis="z").swap()
    m.box((0.004, y1 - y0 - 0.004, 2 * t - 0.007), (DW / 2 - 0.002, (y0 + y1) / 2, 0), "rubber_black", r=0, b=0)
    if m.lod < 2:
        g = m.mark()
        if landing:  # kick plate and a folded edge
            m.extrude(span(x0 + 0.003, x1 - 0.003, 0.012, 0.300), t - 0.001, t + 0.0012, "prop_lift_steel", b=0.0009, axis="z", cap=(0, 1))
            m.extrude(span(x1 - 0.034, x1 - 0.003, 0.303, y1 - 0.004), t - 0.001, t + 0.0012, "prop_lift_steel", b=0.0009, axis="z", cap=(0, 1)).swap()
        else:  # a joint down the middle
            m.box((0.007, y1 - y0 - 0.010, 0.0012), (DW / 4, (y0 + y1) / 2, -t), "rubber_black", r=0, b=0)
        m.mirror(g, 2)
    m.solid((DW / 4, DH / 2, 0), (DW / 2, DH, 2 * t), METAL)


def elevator_frame(m):
    """Steel frame of a landing with a display over the opening and the call buttons on its right."""
    e, w, d = DW / 2, 0.120, 0.080
    m.socket("display", (0, DH + 0.074, -d - 0.0065), FWD), m.socket("call", (e + 0.300, 1.050, -0.02), FWD)
    m.extrude([(-e - w, 0), (-e, 0), (-e, DH), (e, DH), (e, 0), (e + w, 0), (e + w, DH + 0.150), (-e - w, DH + 0.150)], 0, d, "prop_lift_steel", b=0.005, axis="z", cap=(0, 1)).swap()
    # Lining of the wall opening, a little inside of it, and the threshold.
    k = 0.006
    for s in (1, -1):
        m.box((k, DH, 0.200), (s * (e - k / 2), DH / 2, 0.090), "prop_lift_steel", r=0, b=0).swap()
    m.box((DW, k, 0.200), (0, DH - k / 2, 0.090), "prop_lift_steel", r=0, b=0)
    m.extrude(span(-0.200, d + 0.020, -0.010, 0.004), -e, e, "prop_lift_steel", b=0.002)
    for z in (0.060, 0.100, 0.140) if m.lod == 0 else ():
        m.card((e - k, 0.0046, z + 0.004), (-e + k, 0.0046, z + 0.004), (-e + k, 0.0046, z - 0.004), (e - k, 0.0046, z - 0.004), "rubber_black")
    m.box((0.300, 0.098, 0.008), (0, DH + 0.074, -d - 0.002), "plastic_black", r=0.005, k=2, b=0.002, axis="z", to=1)
    for s, u in ((1, 1), (-1, -1)):
        arrow(m, (s * 0.110, DH + 0.074, -d - 0.0066), UP * u, FWD, 0.0155, "led_red", 1)
    x = e + 0.300
    m.extrude(rect(0.110, 0.250, x, 1.050), -0.001, 0.012, "prop_lift_steel", r=0.008, k=3, b=0.003, axis="z", to=1).swap()
    for y, u in ((1.090, 1), (1.010, -1)):
        button(m, x, y, -0.012, None, "plastic_white", d=FWD, r=0.020)
        arrow(m, (x, y, -0.0168), UP * u, FWD, 0.0095, "plastic_red")
    for s in (1, -1):
        m.solid((s * (e + w / 2), (DH + 0.15) / 2, -d / 2), (w, DH + 0.15, d), METAL)
    m.solid((0, DH + 0.075, -d / 2), (DW, 0.15, d), METAL)


DIGIT_HEIGHT, DIGIT_PITCH = 0.066, 0.050


def digit(text):
    """One red character, readable from -Z, centred on the origin. Neighbours stand DIGIT_PITCH apart."""
    return lambda m: m.write(text, (0, 0, 0), FWD, UP, DIGIT_HEIGHT, "led_red", 0.17, lift=0)


CAB = dict(distances=(9, 28, 150), reach=0.22, grime=0.12, wear=0.5)
MODELS = {
    "elevator_cab": (elevator_cab, CAB),
    "elevator_door_cab": (lambda m: leaf(m, False), dict(CAB, reach=0.03)), "elevator_door_landing": (lambda m: leaf(m, True), dict(CAB, reach=0.03)),
    "elevator_frame": (elevator_frame, dict(CAB, reach=0.06)),
    **{f"elevator_digit_{c}": (digit(c), dict(distances=(60,), reach=0.01, wear=0, grime=0)) for c in "0123456789BGLMR"},
}
