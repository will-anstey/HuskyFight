"""A coat of sheet metal in front of the walls of a building, with rounded corners and openings of any shape. It is drawn unrolled:
x is the way along the coat, to the right for somebody who looks at the building, y the height. Everything stands `d` in front of it."""
import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, box
from shapely.geometry.polygon import orient

import screens

LONG = 0.9          # stretches of the line shorter than this belong to a rounded corner


def polygons(g):
    return [p for p in shapely.get_parts(shapely.make_valid(g)) if p.geom_type == "Polygon" and p.area > 1e-5]


def rounded(g, r):
    """Shape with all its corners rounded, those that point inwards too."""
    return g.buffer(-r, quad_segs=5).buffer(2 * r, quad_segs=5).buffer(-r, quad_segs=5)


class Coat:
    def __init__(self, line):
        self.line, c = line, np.asarray(line.coords, float)
        e = np.diff(c, axis=0)
        ln = np.hypot(*e.T)
        keep = ln > 1e-4
        c = np.vstack([c[:-1][keep], c[-1:]])
        e, ln = e[keep], ln[keep]
        self.c, self.t, self.len = c, e / ln[:, None], ln
        self.k = np.concatenate([[0], np.cumsum(ln)])
        self.n = np.column_stack([-self.t[:, 1], self.t[:, 0]])
        # Normals at both ends of every stretch: long ones stay flat, short ones lead from one to the next.
        a, m = self.n.copy(), self.n.copy()
        for i in range(len(ln) - 1):
            j = i + 1
            u = self.n[i] if ln[i] > LONG and ln[j] <= LONG else self.n[j] if ln[j] > LONG and ln[i] <= LONG else self.n[i] + self.n[j]
            if ln[i] <= LONG:
                m[i] = u / np.hypot(*u)
            if ln[j] <= LONG:
                a[j] = u / np.hypot(*u)
        self.n0, self.n1 = a, m

    def at(self, x, z):
        """Way along the coat at the point next to (x, z)."""
        return float(self.line.project(shapely.Point(x, z)))

    def place(self, i, q, d):
        """World points and normals of points q (n,2) on stretch i, d in front of the coat."""
        s = q[:, 0] - self.k[i]
        f = np.clip(s / self.len[i], 0, 1)[:, None]
        n = self.n0[i] * (1 - f) + self.n1[i] * f
        n /= np.hypot(*n.T)[:, None]
        p = self.c[i] + self.t[i] * s[:, None] + n * d
        return np.column_stack([p[:, 0], q[:, 1], p[:, 1]]), np.column_stack([n[:, 0], np.zeros(len(n)), n[:, 1]])

    def triangles(self, g):
        """(stretch, [T,3,2]) for the parts of a shape, counter-clockwise for somebody outside."""
        x0, _, x1, _ = g.bounds
        for i in range(len(self.len)):
            if self.k[i + 1] <= x0 + 1e-6 or self.k[i] >= x1 - 1e-6:
                continue
            ps = polygons(g.intersection(box(self.k[i], -100, self.k[i + 1], 200)))
            if not ps:
                continue
            t = [shapely.get_coordinates(q)[:3] for p in ps for q in shapely.get_parts(shapely.constrained_delaunay_triangles(p))]
            t = np.array(t)
            u, v = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
            cw = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0] < 0
            t[cw] = t[cw][:, ::-1]
            yield i, t

    def face(self, mesh, mat, g, d=0.0, back=False, col=(255, 0, 0, 128)):
        for i, t in self.triangles(g):
            q = t[:, ::-1].reshape(-1, 2) if back else t.reshape(-1, 2)
            p, n = self.place(i, q, d)
            mesh.add(mat, p, -n if back else n, np.column_stack([q[:, 0], -q[:, 1]]), np.arange(len(q)), np.tile(np.array(col, np.uint8), (len(q), 1)))

    def solid(self, col, g, d=0.0, tag="metal"):
        for i, t in self.triangles(g):
            col.tris(self.place(i, t.reshape(-1, 2), d)[0].reshape(-1, 9), tag)

    def lines(self, line):
        """Pieces of a line (n,2) cut where the coat bends: (stretch, a, b)."""
        for a, b in zip(line[:-1], line[1:]):
            if np.hypot(*(b - a)) < 1e-6:
                continue
            lo, hi = sorted((a[0], b[0]))
            cut = [s for s in self.k if lo + 1e-6 < s < hi - 1e-6]
            v = [a, *[a + (b - a) * (s - a[0]) / (b[0] - a[0]) for s in (cut if b[0] > a[0] else cut[::-1])], b]
            for p, q in zip(v, v[1:]):
                i = min(max(int(np.searchsorted(self.k, (p[0] + q[0]) / 2)) - 1, 0), len(self.len) - 1)
                yield i, p, q

    def edge(self, mesh, mat, line, d0, d1, side=1):
        """Surface across the coat along a line, from d0 to d1. It looks to the right of somebody who follows the line (side -1: to the left)."""
        for i, a, b in self.lines(np.asarray(line, float)):
            (p0, p1), (q0, q1) = self.place(i, np.array([a, b]), d0)[0], self.place(i, np.array([a, b]), d1)[0]
            v = (b - a) * side
            out = np.array([self.t[i][0] * v[1], -v[0], self.t[i][1] * v[1]])
            mesh.quads(mat, screens.towards(np.array([[p0, p1, q1, q0]]), out[None]))

    def rims(self, mesh, g, holes, mat, width, d, deep, inner, lip=0.12):
        """Flat bar round the openings of the coat: holes are the shapes that were cut out of it. The cut goes `deep` back to the wall, its
        first part has the colour of the bar."""
        for h in holes:
            for p in polygons(h):
                p = orient(p, 1.0)
                outline = LineString(p.exterior.coords)
                band = g.intersection(outline.buffer(width, quad_segs=4, join_style="mitre"))
                self.face(mesh, mat, band, d)
                for q in polygons(band):
                    q = orient(q, 1.0)
                    for r in (q.exterior, *q.interiors):
                        # The bar's own thickness, except where it ends at the opening: there the cut follows.
                        c = np.asarray(r.coords)
                        for a, b in zip(c, c[1:]):
                            if outline.distance(shapely.Point((a + b) / 2)) > 0.01:
                                self.edge(mesh, mat, [a, b], d, 0.0)
                rim = shapely.intersection(outline, g.buffer(0.004))
                for l in shapely.get_parts(rim):
                    if l.geom_type != "LineString":
                        continue
                    c = np.asarray(l.coords)
                    for a, b in zip(c, c[1:]):
                        ln = np.hypot(*(b - a))
                        if ln > 1e-4:
                            left = (a + b) / 2 + np.array([a[1] - b[1], b[0] - a[0]]) / ln * 0.02
                            side = -1 if p.contains(shapely.Point(left)) else 1                       # it is seen from inside the opening
                            self.edge(mesh, mat, [a, b], d, -lip, side)
                            self.edge(mesh, inner, [a, b], -lip, -deep, side)


def outline(poly, out, radius, start, segs=4):
    """Line of a coat round a building, see screens.ring."""
    return screens.ring(poly, out, radius, start, segs)


def ring_wall(b, key, poly, y0, y1, mat, inwards=False, groups=("full", "far"), tag="metal"):
    """Upright faces along the outlines of a polygon, seen from outside or from inside."""
    for r in (poly.exterior, *poly.interiors):
        c = np.asarray(orient(Polygon(r), 1.0).exterior.coords)
        a, e = c[:-1], c[1:]
        q = np.stack([np.column_stack([a[:, 0], np.full(len(a), y0), a[:, 1]]), np.column_stack([e[:, 0], np.full(len(a), y0), e[:, 1]]),
                      np.column_stack([e[:, 0], np.full(len(a), y1), e[:, 1]]), np.column_stack([a[:, 0], np.full(len(a), y1), a[:, 1]])], 1)
        t = e - a
        n = np.column_stack([t[:, 1], np.zeros(len(t)), -t[:, 0]])          # outwards for a ring that runs counter-clockwise in (x, z)
        q = screens.towards(q, -n if inwards else n)
        for g in groups:
            b.mesh(key, g).quads(mat, q)
        for v in q:
            b.col.quad(*[tuple(float(w) for w in u) for u in v], tag=tag)

