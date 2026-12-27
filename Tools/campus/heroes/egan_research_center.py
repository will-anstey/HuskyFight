"""Egan Research Center: generic walls, and the portal towards the Snell Engineering plaza with two round columns."""
from meshkit import DOWN

MAT = "concrete_smooth"


def build(b):
    b.generic()
    p, e = b.p, b.p.entrances[0]
    i, ln = e["edge"], b.p.edge_info[e["edge"]].length
    key = b.cell[i][:2]
    y1 = b.floor[2].y - 0.55
    for x in (1.05, ln - 1.05):
        c = b.fr.point(i, x, -0.62)
        for g, n in (("full", 20), ("mid", 8)):
            m = b.mesh(key, g)
            m.cylinder(MAT, (c[0], c[1]), 0.46, p.ground - 0.3, y1, n, top=False)
        m = b.mesh(key)
        m.cylinder(MAT, (c[0], c[1]), 0.60, p.ground - 0.02, p.ground + 0.22, 20)
        m.cylinder(MAT, (c[0], c[1]), 0.46, y1 - 0.42, y1 - 0.16, 20, r1=0.62, top=False)
        m.cylinder(MAT, (c[0], c[1]), 0.64, y1 - 0.16, y1, 20, bottom=True)
        b.col.box((c[0], (p.ground + y1) / 2, c[1]), (0.4, (y1 - p.ground) / 2, 0.4), 0.0, "concrete")
    for g in ("full", "mid"):
        b.faces.box((key, g), MAT, i, 0.02, ln - 0.02, y1, y1 + 0.95, -1.25, 0.0, sides="flrud")
        b.faces.box((key, g), MAT, i, -0.05, ln + 0.05, y1 + 0.95, y1 + 1.12, -1.36, 0.0, sides="flrud")
    b.col.frame_box(b.fr, i, 0.0, ln, y1, y1 + 1.1, -1.25, 0.0, "concrete")
    for x in (ln / 2 - 1.6, ln / 2 + 1.6):                      # lamps in the soffit, between the columns
        c = b.fr.point(i, x, -0.62)
        b.faces.add((key, "full"), "light_panel", i, DOWN, x - 0.16, x + 0.16, y1 - 0.006, y1 - 0.006, -0.78, -0.46)
        b.light(2, (c[0], y1 - 0.02, c[1]), 8.0, (1.0, 0.93, 0.82), 2.4, key, size=(0.32, 0.32))
