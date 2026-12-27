"""Metal screens in front of glass: rows of upright fins that follow a curve, and rounded tubes that run round a building."""
import numpy as np
from shapely.geometry import LineString, Point


def curve(points, step):
    """Smooth line through the points (Catmull-Rom), sampled at an even distance: points, outward normals, tangents, arc length.
    The points run to the right for somebody who looks at the building from outside."""
    p = np.asarray(points, float)
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    fine = []
    for k in range(1, len(q) - 2):
        t = np.linspace(0, 1, 24, endpoint=k == len(q) - 3)[:, None]
        a, b, c, d = q[k - 1], q[k], q[k + 1], q[k + 2]
        fine.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return along(np.vstack(fine), step)


def along(f, step):
    f = np.asarray(f, float)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(f, axis=0).T))])
    n = max(2, int(round(s[-1] / step)) + 1)
    a = np.linspace(0, s[-1], n)
    P = np.column_stack([np.interp(a, s, f[:, 0]), np.interp(a, s, f[:, 1])])
    T = np.gradient(P, axis=0)
    T /= np.hypot(*T.T)[:, None]
    return P, np.column_stack([-T[:, 1], T[:, 0]]), T, a


def towards(q, d):
    """Quads [n,4,3] turned so that they face the directions d [n,3]."""
    n = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
    back = np.einsum("ij,ij->i", n, np.broadcast_to(d, n.shape)) < 0
    q = q.copy()
    q[back] = q[back][:, ::-1]
    return q


def lift(v, y):
    """[..., 2] and heights to [..., 3]."""
    y = np.broadcast_to(y, v.shape[:-1])
    return np.stack([v[..., 0], y, v[..., 1]], -1)


def fins(mesh, mat, P, N, T, off, y, depth=0.28, thick=0.05, sides="flrb", lean=0.0):
    """Upright blades. P, N, T: [F,2] foot points, outward normals, tangents; off, y: [F,S] distance in front of P and height of
    the S stations of every blade. Where a blade is narrower than a pixel, its bright front between dark sides makes rings that
    flicker. For such distances leave out the front and let the normals of the sides `lean` outwards, by as much as the front would
    have added: sides="lr", lean=thick / (distance between blades)."""
    C = P[:, None] + N[:, None] * off[..., None]
    f, b = C + N[:, None] * depth / 2, C - N[:, None] * depth / 2
    h = T[:, None] * thick / 2
    c = {"fl": lift(f - h, y), "fr": lift(f + h, y), "bl": lift(b - h, y), "br": lift(b + h, y)}
    three = lambda v: np.repeat(np.column_stack([v[:, 0], np.zeros(len(v)), v[:, 1]])[:, None], y.shape[1] - 1, 1).reshape(-1, 3)
    for s, (u, v, d) in dict(f=("fl", "fr", N), b=("br", "bl", -N), l=("bl", "fl", -T), r=("fr", "br", T)).items():
        if s in sides:
            q = np.stack([c[u][:, :-1], c[v][:, :-1], c[v][:, 1:], c[u][:, 1:]], 2).reshape(-1, 4, 3)
            q = towards(q, three(d))
            n = np.repeat((three(d) + three(N) * lean)[:, None], 4, 1) / np.hypot(1, lean) if lean else None
            mesh.quads(mat, q, nrm=n)


def strip(mesh, mat, P, N, o0, y0, o1, y1, face, col=None):
    """Surface between two lines in front of a curve: (distance, height) per point; face: direction the front looks to ("up", "down", "out", "in")."""
    k = len(P)
    a, b = [lift(P + N * np.broadcast_to(o, k)[:, None], np.broadcast_to(y, k)) for o, y in ((o0, y0), (o1, y1))]
    q = np.stack([a[:-1], a[1:], b[1:], b[:-1]], 1)
    n = np.column_stack([N[:-1, 0], np.zeros(k - 1), N[:-1, 1]])
    d = {"up": np.array([0.0, 1, 0]), "down": np.array([0.0, -1, 0]), "out": n, "in": -n}[face]
    mesh.quads(mat, towards(q, d), col=col)


def ring(poly, out, radius, start, segs=3):
    """Line round a building at a distance, with rounded corners, from the point closest to `start`, running to the right for
    somebody outside."""
    g = poly.buffer(out - radius, join_style="mitre").buffer(radius, quad_segs=segs)
    c = np.array(g.exterior.coords)[:-1]
    e = np.roll(c, -1, 0) - c
    n = np.array([-e[0, 1], e[0, 0]])
    if g.contains(Point(c[0] + e[0] / 2 + n / np.hypot(*n) * 0.05)):
        c = c[::-1]
    line = LineString(np.vstack([c, c[:1]]))
    s = line.project(Point(start))
    k = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(np.asarray(line.coords), axis=0).T))])
    cut = np.searchsorted(k, s, side="right")
    p = np.array(line.interpolate(s).coords[0])
    return LineString(np.vstack([p, np.asarray(line.coords)[cut:-1], np.asarray(line.coords)[:cut], p]))


def corners(line, a, b, step):
    """Part of a line between two distances: its own corner points plus points in between, at most `step` apart."""
    c = np.asarray(line.coords)
    k = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))])
    v = [a, *[s for s in k if a + 0.05 < s < b - 0.05], b]
    w = [v[0]]
    for s, t in zip(v, v[1:]):
        n = max(1, int(np.ceil((t - s) / step)))
        w += list(np.linspace(s, t, n + 1)[1:])
    w = np.array(w)
    P = np.column_stack([np.interp(w, k, c[:, 0]), np.interp(w, k, c[:, 1])])
    e = np.diff(P, axis=0)
    e /= np.hypot(*e.T)[:, None]
    n = np.column_stack([-e[:, 1], e[:, 0]])
    m = np.vstack([n[:1], n[:-1] + n[1:], n[-1:]])
    m /= np.maximum(np.einsum("ij,ij->i", m, np.vstack([n[:1], n])), 0.5)[:, None] if len(n) else 1
    N = m / np.hypot(*m.T)[:, None]
    return P, m, N, w


def tubes(mesh, mat, P, M, N, Y, height=0.42, depth=0.30, facets=3, back=True):
    """Half-round bars. P [J,2]: line, M: mitre directions, N: unit normals, Y [K,J]: height of the middle of every bar."""
    a = np.radians(np.linspace(-82, 82, facets + 1))
    prof = [(np.cos(v) * depth, np.sin(v) * height / 2, v) for v in a]
    K, J = Y.shape
    for (o0, h0, v0), (o1, h1, v1) in zip(prof, prof[1:]):
        lo, hi = lift(np.broadcast_to(P + M * o0, (K, J, 2)), Y + h0), lift(np.broadcast_to(P + M * o1, (K, J, 2)), Y + h1)
        q = np.stack([lo[:, :-1], lo[:, 1:], hi[:, 1:], hi[:, :-1]], 2).reshape(-1, 4, 3)
        n0, n1 = [np.broadcast_to(np.column_stack([N[:, 0] * np.cos(v), np.full(J, np.sin(v)), N[:, 1] * np.cos(v)]), (K, J, 3)) for v in (v0, v1)]
        n = np.stack([n0[:, :-1], n0[:, 1:], n1[:, 1:], n1[:, :-1]], 2).reshape(-1, 4, 3)
        mesh.quads(mat, q, nrm=n)
    if back:
        o0, h0, _ = prof[0]
        lo, hi = lift(np.broadcast_to(P + M * o0, (K, J, 2)), Y - height / 2), lift(np.broadcast_to(P + M * o0, (K, J, 2)), Y + height / 2)
        q = np.stack([lo[:, 1:], lo[:, :-1], hi[:, :-1], hi[:, 1:]], 2).reshape(-1, 4, 3)
        mesh.quads(mat, q)
