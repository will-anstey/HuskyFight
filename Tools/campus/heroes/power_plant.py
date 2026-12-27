"""Boiler house on Forsyth Street with its round brick chimney, 40 m tall."""

X, Z, TOP = -171.0, 111.2, 40.0


def build(b):
    b.generic()
    d = b.p.decks[0]
    key = b.cell_of(X, Z)
    for g, n in (("full", 28), ("mid", 14), ("far", 8)):
        m = b.mesh(key, g)
        rings = [(2.35, d.y - 0.1, 2.35, d.y + 2.6, "brick_red"), (2.05, d.y + 2.6, 1.35, TOP - 2.2, "brick_red"), (1.52, TOP - 2.2, 1.55, TOP - 0.45, "brick_red"), (1.66, TOP - 0.45, 1.66, TOP, "limestone")]
        for r0, y0, r1, y1, mat in rings:
            m.cylinder(mat, (X, Z), r0, y0, y1, n, top=g == "full" or y1 == TOP, r1=r1, cap_mat="limestone" if y1 < TOP else "bld_garage_dark")
        if g != "far":
            for y in (16.0, 24.0, 32.0):                                # iron bands
                r = 2.05 + (1.35 - 2.05) * (y - d.y - 2.6) / (TOP - 2.2 - d.y - 2.6)
                m.cylinder("metal_black", (X, Z), r + 0.03, y, y + 0.12, n, top=False)
    m = b.mesh(key, "full")
    for k in range(int((TOP - d.y - 6) / 0.45)):                        # rungs
        y = d.y + 3.0 + k * 0.45
        r = 2.05 + (1.35 - 2.05) * (y - d.y - 2.6) / (TOP - 2.2 - d.y - 2.6)
        if y < TOP - 2.4:
            m.box("metal_grey", (X, y, Z + r + 0.09), (0.2, 0.015, 0.09), 0.0, "tnsew")
    b.col.box((X, (d.y + TOP) / 2, Z), (1.5, (TOP - d.y) / 2, 1.5), 0.0, "brick")
