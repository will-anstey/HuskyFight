"""Curry Student Center: the West Addition, two storeys of glass behind round white columns under a deep concrete fascia with a
railing on top, and the entrance beside Blackman Auditorium under a grey and a red panel."""
CONCRETE, FASCIA = "concrete_smooth", "concrete_aggregate"
R, OUT, LOW, TOP = 0.33, 0.75, 2.55, 4.04                              # columns; fascia: depth, underside and top above the second floor


def build(b):
    b.generic()
    p, y2 = b.p, b.floor[2].y
    west = [i for i, e in enumerate(p.edge_info) if e.band == 1 and any(k and abs(k.y - b.floor[3].y) < 0.1 for _, _, k in b.tops[i])]
    for i in west:
        ln, key = p.edge_info[i].length, b.cell[i][:2]
        b.course(i, 0.0, ln, y2 - 0.46, y2 + 0.02, 0.24, CONCRETE, ("full", "mid"))                      # beam at the upper floor
        b.course(i, 0.0, ln, y2 + LOW, y2 + TOP, OUT, FASCIA, ("full", "mid"))
        b.col.frame_box(b.fr, i, 0.0, ln, y2 + LOW, y2 + TOP, -OUT, 0.0, "concrete")
        a, c = b.ext(i, 0.0, ln, -0.42)
        b.guard(b.fr.point(i, a, -0.42), b.fr.point(i, c, -0.42), y2 + TOP, h=0.42, mat="metal_grey", bars=2, post=1.5)
        if not 200 < p.edge_info[i].azimuth < 280:
            continue
        n = max(1, round((ln - 1.1) / 5.8))
        for k in range(n + 1):
            x = 0.55 + (ln - 1.1) * k / n
            q = b.fr.point(i, x, -(OUT - R - 0.02))
            for g, m in (("full", 20), ("mid", 8)):
                b.mesh(key, g).cylinder(CONCRETE, q, R, p.ground - 0.3, y2 + LOW, m, top=False)
            b.pillars.append((q[0], q[1], R))
            b.col.box((q[0], (p.ground + y2 + LOW) / 2, q[1]), (R * 0.86, (y2 + LOW - p.ground) / 2, R * 0.86), 0.0, "concrete")
    entrance(b, p.entrances[0])


def entrance(b, e):
    """The name on two panels in front of the concrete frame round the sliding doors."""
    i, key = e["edge"], b.cell[e["edge"]][:2]
    x0, x1, y, h, _ = b.lintels(e)[0]
    x0, x1, y = x0 - 0.12, x1 + 0.12, y + 0.16
    m = x0 + (x1 - x0) * 0.37
    for mat, a, c, u, v, d in (("bld_panel_grey", x0, m + 0.1, y, y + 0.84, 0.58), ("bld_sign_red", m, x1, y - 0.04, y + 0.98, 0.84)):
        for g in ("full", "mid"):
            b.faces.box((key, g), mat, i, a, c, u, v, -d, 0.0, sides="flrud")
        b.col.frame_box(b.fr, i, a, c, u, v, -d, 0.0, "metal")
    for t, a, c, d, k in (("CURRY", x0, m, 0.584, 0.34), ("STUDENT CENTER", m, x1, 0.844, 0.34)):
        k = min(k, k * (c - a - 0.3) / b.text_width(t, k, 0.06))
        b.letters(t, i, (a + c) / 2, y + 0.44 - k / 2, k, "bld_sign_white", depth=0.03, space=0.06, out=d)
