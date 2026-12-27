"""Parts of a glass curtain wall that the generic facade does not have: continuous mullions, thin rails, a glass crown."""
import numpy as np

from meshkit import BACK, FRONT


def joints(b, i):
    """Positions of the mullions on wall i: the middle between neighbouring panes of the storey with most of them."""
    p = b.p
    band, ln = p.bands[p.edge_info[i].band], p.edge_info[i].length
    rows = [sorted((o.x0, o.x1) for o in b.by_edge.get((i, l), []) if o.kind == "window") for l in range(band.l0, band.l1 + 1)]
    row = max(rows, key=len, default=[])
    if not row:
        return [0.03, ln - 0.03]
    return [max(0.03, row[0][0] - 0.02), *[(a[1] + c[0]) / 2 for a, c in zip(row, row[1:]) if c[0] - a[1] < 0.35], min(ln - 0.03, row[-1][1] + 0.02)]


def mullions(b, edges, y0, y1, mat, w=0.05, proud=0.06, back=0.0, groups=("full",), key=None, every=1):
    for i in edges:
        x = np.array(joints(b, i))[::every]
        n = len(x)
        for g in groups:
            b.faces.box(((key or b.cell[i][:2]), g), mat, np.full(n, i), x - w / 2, x + w / 2, np.full(n, y0), np.full(n, y1), np.full(n, -proud), np.full(n, back), sides="flr")


def rails(b, edges, heights, mat, t=0.045, proud=0.04, groups=("full",), key=None, over=False):
    """Thin horizontal bars over the whole length of the walls, mitred at the corners; with over they cross the windows too."""
    for i in edges:
        ln = b.p.edge_info[i].length
        for y in heights:
            for x0, x1 in [(0.0, ln)] if over else b.free(i, 0.0, ln, y, y + t):
                a0, a1 = b.ext(i, x0, x1, -proud)
                for g in groups:
                    b.faces.course(((key or b.cell[i][:2]), g), mat, i, a0, a1, x0, x1, y, y + t, -proud, 0.0, "fud")


def seams(b, edges, heights=(), pitch=None, mat="bld_seam", t=0.014, y=None):
    """Joints of flush panels: thin lines on the wall between the openings, at some heights and along the edges of the windows."""
    from meshkit import FRONT
    for i in edges:
        ln, band, key = b.p.edge_info[i].length, b.p.bands[b.p.edge_info[i].band], (b.cell[i][:2], "full")
        y0, y1 = y or (max(band.y0, b.base[i]), band.y1)
        rows = []
        for h in heights:
            if y0 + 0.05 < h < y1 - 0.05:
                rows += [(c, d, h - t / 2, h + t / 2) for c, d in b.free(i, 0.0, ln, h - t, h + t)]
        xs = sorted({round(q, 2) for h in b.holes[i] if y0 < h[2] < y1 for q in h[:2]}) if pitch is None else list(np.arange(pitch, ln - 0.3, pitch))
        for x in xs:
            if 0.15 < x < ln - 0.15:
                cut = sorted((h[2], h[3]) for h in b.holes[i] if h[0] < x + 0.03 and h[1] > x - 0.03)
                a = y0
                for c, d in [*cut, (y1, y1)]:
                    if min(c, y1) > a + 0.05:
                        rows.append((x - t / 2, x + t / 2, a, min(c, y1)))
                    a = max(a, d)
        if rows:
            r = np.array(rows, float)
            b.faces.add(key, mat, np.full(len(r), i), FRONT, r[:, 0], r[:, 1], r[:, 2], r[:, 3], np.full(len(r), -0.004))


def crown(b, edges, y0, y1, mat, glass="glass_tinted", far="bld_glass_pale", d=0.05, rail=0.10):
    """Glass that stands free above the roof, with a rail on top; visible from both sides."""
    key = ("crown",)
    b.section(key).lods = "roof"
    for i in edges:
        ln, x = b.p.edge_info[i].length, joints(b, i)
        x[0], x[-1] = 0.0, ln
        for a, c in zip(x, x[1:]):
            if c - a > 0.05:
                b.faces.add((key, "full"), glass, i, FRONT, a, c, y0, y1, d)
                b.faces.add((key, "full"), glass, i, BACK, a, c, y0, y1, d + 0.012)
        for side, k in ((FRONT, 0.0), (BACK, 0.012)):
            b.faces.add((key, "far"), far, i, side, 0.0, ln, y0, y1, d + k)
        a0, a1 = b.ext(i, 0.0, ln, -0.06)
        c0, c1 = b.ext(i, 0.0, ln, d + 0.06)
        for g in ("full", "far"):
            b.faces.course((key, g), mat, i, a0, a1, c0, c1, y1, y1 + rail, -0.06, d + 0.06, "fudb")
        b.col.frame_box(b.fr, i, 0.0, ln, y0, y1 + rail, d - 0.03, d + 0.04, "glass")
    mullions(b, edges, y0, y1, mat, back=0.12, key=key)
