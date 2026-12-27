"""Building blocks shared by the railway, the station and the bridges: stairs, railings, slabs, columns and trusses."""
import math

import numpy as np
import shapely
from shapely.geometry import Polygon

from outdoor_mesh import frame, triangulate


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def right(d):
    """Right-hand side of a walking direction in (x, z)."""
    return np.array([-d[1], d[0]])


def rect(c, u, a, b):
    """Rectangle around c: a metres along the unit vector u, b metres across."""
    v = right(u)
    return Polygon([tuple(np.asarray(c, float) + u * x + v * y) for x, y in ((-a / 2, -b / 2), (a / 2, -b / 2), (a / 2, b / 2), (-a / 2, b / 2))])


def stair(S, layer, mat, foot, d, width, rise, going=0.30, risers=None, sides="soffit", nosing=None, tag="concrete", side_mat=None, thick=0.28):
    """Straight flight. foot: (x, y, z) of the middle of the lowest riser, d: direction of climbing in (x, z). The upper floor
    starts at the returned point. Collides as a ramp. sides: "solid" (closed down to the foot), "soffit" (sloping underside)
    or None (between walls)."""
    n = risers or max(1, int(math.ceil(rise / 0.175 - 1e-6)))
    h, g, d = rise / n, going, unit(d)
    r = right(d)
    o = np.array([foot[0], foot[1], foot[2]], float)
    D, R = np.array([d[0], 0, d[1]]), np.array([r[0], 0, r[1]]) * width / 2
    at = lambda u, y, side: o + D * u + R * side + (0, y, 0)
    side_mat = side_mat or mat
    for k in range(n):
        u = k * g
        S.flat(layer, mat, [at(u, k * h, -1), at(u, k * h, 1), at(u, (k + 1) * h, 1), at(u, (k + 1) * h, -1)][::1])
        if k < n - 1:
            e = u + (0.05 if nosing else 0)
            if nosing:
                S.flat(layer, nosing, [at(u, (k + 1) * h, -1), at(u, (k + 1) * h, 1), at(e, (k + 1) * h, 1), at(e, (k + 1) * h, -1)])
            S.flat(layer, mat, [at(e, (k + 1) * h, -1), at(e, (k + 1) * h, 1), at(u + g, (k + 1) * h, 1), at(u + g, (k + 1) * h, -1)])
    run = (n - 1) * g
    if sides:
        low = (lambda u: 0.0) if sides == "solid" else (lambda u: max(u / g * h - thick, -thick if sides == "soffit" else 0))
        for sg in (-1, 1):
            for k in range(n - 1):
                a, b, y = k * g, (k + 1) * g, (k + 1) * h
                q = [at(a, max(low(a), 0), sg), at(b, max(low(b), 0), sg), at(b, y, sg), at(a, y, sg)]
                S.flat(layer, side_mat, q if sg > 0 else q[::-1])
        if sides == "soffit":
            u0 = min(thick * g / h, run)
            S.flat(layer, side_mat, [at(u0, 0, -1), at(run, low(run), -1), at(run, low(run), 1), at(u0, 0, 1)])
            S.flat(layer, side_mat, [at(run, low(run), -1), at(run, rise, -1), at(run, rise, 1), at(run, low(run), 1)])
    if tag:
        S.steps(layer[0], o, d, width / 2, h, g, n, tag, sunk=0.03)
        if sides:
            for sg in (-1, 1):
                S.ctri(layer[0], [at(0, 0, sg), at(run, low(run) if sides == "soffit" else 0, sg), at(run, rise, sg)], tag)
                if sides == "soffit":
                    S.ctri(layer[0], [at(0, 0, sg), at(min(thick * g / h, run), 0, sg), at(run, low(run), sg)], tag)
            if sides == "soffit":
                S.cquad(layer[0], at(u0, 0, -1), at(run, low(run), -1), at(run, low(run), 1), at(u0, 0, 1), tag)
            else:
                S.cquad(layer[0], at(run, 0, -1), at(run, 0, 1), at(run, rise, 1), at(run, rise, -1), tag)
    return at(run, rise, 0)


def stair_run(rise, going=0.30, risers=None):
    n = risers or max(1, int(math.ceil(rise / 0.175 - 1e-6)))
    return (n - 1) * going


def railing(S, layer, mat, pts, h=1.07, rails=(1.07, 0.75, 0.42, 0.12), post=1.6, r=0.021, sides=6, tag="metal", collide=True, balusters=None, base=0.0):
    """Handrail along a 3D polyline that lies on the walking surface. balusters: spacing of vertical bars."""
    p = np.asarray(pts, float)
    up = np.array([0, 1.0, 0])
    for y in rails:
        S.tube(layer, mat, p + up * y, r if y == rails[0] else r * 0.75, sides, caps=False)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n = max(1, int(math.ceil(s[-1] / post - 1e-6)))
    for q in np.linspace(0.03, s[-1] - 0.03, n + 1):
        c = np.array([np.interp(q, s, p[:, k]) for k in range(3)])
        S.box(layer, mat, c + up * (h - base) / 2 + up * base / 2, (r * 0.9, (h + base) / 2, r * 0.9), skip="-y+y")
    if balusters:
        for q in np.arange(balusters / 2, s[-1], balusters):
            c = np.array([np.interp(q, s, p[:, k]) for k in range(3)])
            S.box(layer, mat, c + up * (rails[0] + rails[-1]) / 2, (0.008, (rails[0] - rails[-1]) / 2, 0.008), skip="-y+y")
    if collide:
        for a, b in zip(p[:-1], p[1:]):
            l = np.linalg.norm(b - a)
            if l > 0.05:
                S.cbox(layer[0], (a + b) / 2 + up * h / 2, (l / 2, h / 2, 0.04), frame(b - a), tag)


def panel_line(S, layer, mat, pts, y0, y1, thick=0.0, tag="glass", double=True):
    """Upright sheet (glass, mesh) along a 3D polyline between two heights above it."""
    p = np.asarray(pts, float)
    up = np.array([0, 1.0, 0])
    S.strip(layer, mat, p + up * y0, p + up * y1)
    if double:
        S.strip(layer, mat, p + up * y0, p + up * y1, flip=True)
    if tag:
        for a, b in zip(p[:-1], p[1:]):
            l = np.linalg.norm(b - a)
            if l > 0.05:
                S.cbox(layer[0], (a + b) / 2 + up * (y0 + y1) / 2, (l / 2, (y1 - y0) / 2, max(thick / 2, 0.03)), frame(b - a), tag)


def slab(S, layer, poly, y, thick, top, side=None, under=None, tag="concrete", height=None, angle=0.0):
    """Horizontal plate with its walking surface at y, plus height(xz)."""
    S.prism(layer, top, poly, y - thick, y, side=side or top, slope=height, angle=angle, tag=tag)
    S.prism(layer, under or side or top, poly, y - thick, y, slope=height, angle=angle, top=False, bottom=True, walls=False, tag=tag)


def column(S, layer, mat, x, z, y0, y1, r, sides=12, tag="concrete", cap=None):
    """Round column with an optional wider head (radius, height)."""
    S.tube(layer, mat, [(x, y0, z), (x, y1, z)], r, sides, caps=False)
    if cap:
        S.tube(layer, mat, [(x, y1 - cap[1], z), (x, y1, z)], cap[0], sides)
    if tag:
        S.cbox(layer[0], (x, (y0 + y1) / 2, z), (r * 0.86, (y1 - y0) / 2, r * 0.86), 0.0, tag)


def truss(S, layer, mat, a, b, w, h, bay=1.2, chord=0.07, web=0.045):
    """Box truss from a to b: four chords and diagonals on all sides."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    F = frame(b - a)
    l = np.linalg.norm(b - a)
    n = max(1, int(round(l / bay)))
    P = lambda i, y, z: a + F @ np.array([l * i / n, y * h / 2, z * w / 2])
    for y in (-1, 1):
        for z in (-1, 1):
            S.beam(layer, mat, P(0, y, z), P(n, y, z), chord, chord)
    for i in range(n):
        s = 1 if i % 2 else -1
        for z in (-1, 1):
            S.beam(layer, mat, P(i, -s, z), P(i + 1, s, z), web, web, skip="-x+x")
        for y in (-1, 1):
            S.beam(layer, mat, P(i, y, -s), P(i + 1, y, s), web, web, skip="-x+x")


def hbeam(S, layer, mat, a, b, w=0.26, h=0.26, t=0.018, up=(0, 1, 0), tag=None):
    """Rolled steel section from a to b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    F = frame(b - a, up)
    for y in (-1, 1):
        o = F[:, 1] * y * (h / 2 - t / 2)
        S.beam(layer, mat, a + o, b + o, w, t, up=up)
    S.beam(layer, mat, a, b, t, h - 2 * t, up=up, skip="-y+y")
    if tag:
        S.cbox(layer[0], (a + b) / 2, (np.linalg.norm(b - a) / 2, h / 2, w / 2), F, tag)


# half of the cross-section of a rail: distance from its middle, depth below its top (the last one is replaced by the foot)
RAIL = ((0.035, 0.0), (0.036, 0.034), (0.010, 0.050))       # head and web: half width, depth below the running surface


def rail(S, layer, q, y, offset, foot):
    """One rail beside a centreline (x, z) with its top at y: bright running surface, rusty flanks and a flat foot, whose
    underside lies foot below the top: on the sleepers, not between them."""
    q, y = np.asarray(q, float), np.broadcast_to(np.asarray(y, float), len(q))
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    keep = [0]                                                    # straight parts need few points
    for i in range(1, len(q)):
        a, u, k = keep[-1], unit(q[i] - q[keep[-1]]), np.arange(keep[-1], i + 1)
        w = q[k] - q[a]
        bend = np.abs(w[:, 0] * u[1] - w[:, 1] * u[0]).max()
        rise = np.abs(y[k] - np.interp(s[k], (s[a], s[i]), (y[a], y[i]))).max()
        if i - 1 > a and (bend > 0.004 or rise > 0.003 or s[i] - s[a] > 24):
            keep.append(i - 1)
    keep.append(len(q) - 1)
    q, y = q[keep], y[keep]
    t = np.gradient(q, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    r = np.c_[-t[:, 1], t[:, 0]]
    P = lambda d, h: np.c_[q[:, 0] + r[:, 0] * d, y - h, q[:, 1] + r[:, 1] * d]
    S.strip(layer, "world_rail_head", P(offset - RAIL[0][0], 0), P(offset + RAIL[0][0], 0), flip=True)
    prof = [*RAIL, (0.010, foot - 0.028), (0.066, foot - 0.011), (0.066, foot)]
    for sg in (-1, 1):
        for (a, h), (b, k) in zip(prof[:-1], prof[1:]):
            S.strip(layer, "rail_steel", P(offset + sg * b, k), P(offset + sg * a, h), flip=sg < 0, C=(235, 60, 0, 128))


def slope_glass(S, layer, a, b, h, n):
    """Glass panels beside an escalator between two points on its slope."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    for k in range(n):
        q = np.array([a + (b - a) * (k + 0.012) / n, a + (b - a) * (k + 0.988) / n])
        S.strip(layer, "glass_clear", q, q + (0, h, 0), tag="glass")


def decal(S, layer, mat, geom, o, right_, lift=0.012, up=(0, 1, 0)):
    """Flat shapes (x to the right, y up as seen by the viewer) on an upright or sloping plane."""
    o, r, u = np.asarray(o, float), np.asarray(right_, float), np.asarray(up, float)
    n = np.cross(r, u)
    parts = [g for g in shapely.get_parts(geom) if g.geom_type == "Polygon" and g.area > 1e-6]
    if not parts:
        return
    t, _ = triangulate(parts)
    e, f = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    a = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0] < 0
    t[a] = t[a][:, ::-1]
    v = t.reshape(-1, 2)
    S.mesh(layer, mat, o + v[:, :1] * r + v[:, 1:] * u + n * lift, n, v, np.arange(len(v)).reshape(-1, 3))


def glass_rail(S, key, layer, P, h=1.08, step=1.6):
    """Glass between slim posts with a handrail, along points on the floor."""
    P = np.asarray(P, float)
    for j, (a, b) in enumerate(zip(P[:-1], P[1:])):
        l = np.linalg.norm(b - a)
        if l < 0.05:
            continue
        n, yaw = max(1, int(math.ceil(l / step))), math.atan2(b[0] - a[0], -(b[2] - a[2]))
        for k in range(1 if j else 0, n + 1):
            S.box(layer, "metal_brushed", a + (b - a) * k / n + (0, h / 2, 0), (0.025, h / 2, 0.025), yaw=yaw, skip="-y")
        for k in range(n):
            q = np.array([a + (b - a) * (k + 0.03) / n, a + (b - a) * (k + 0.97) / n])
            S.strip(layer, "glass_clear", q + (0, 0.08, 0), q + (0, h - 0.08, 0), tag="glass")
        S.beam(layer, "metal_brushed", a + (0, h, 0), b + (0, h, 0), 0.07, 0.05)
        S.cbox(key, (a + b) / 2 + (0, h / 2, 0), (0.05, h / 2, l / 2), yaw, "metal")


LIFT_HOLE = 1.32                                # half size of a shaft


def shaft(S, key, layer, name, c, u, stops):
    """Glass elevator shaft with openings for the landing doors; the game draws cab and doors. c: middle (x, z), u: direction
    that the doors face, stops: [(level, label, y)] from the bottom up. Labels: digits, B, G, L, M or R."""
    u = unit(u)
    v, h, yaw = np.array([-u[1], u[0]]), LIFT_HOLE, math.atan2(u[0], -u[1])
    y0, y1, r = stops[0][2] - 0.35, stops[-1][2] + 2.95, LIFT_HOLE - 0.09
    P = lambda a, b, y: np.array([c[0] + u[0] * a + v[0] * b, y, c[1] + u[1] * a + v[1] * b])
    for a, b in ((r, r), (r, -r), (-r, r), (-r, -r)):
        S.box(layer, "metal_brushed", P(a, b, (y0 + y1) / 2), (0.07, (y1 - y0) / 2, 0.07), yaw=yaw, tag="metal")
    ys = sorted({y0, y1} | {q for _, _, y in stops for q in (y - 0.02, y + 1.15, y + 2.35)})
    for a, b in (((-r, -r), (-r, r)), ((-r, r), (r, r)), ((r, -r), (-r, -r))):
        for lo, hi in zip(ys[:-1], ys[1:]):
            if hi - lo > 0.12:
                S.strip(layer, "glass_tinted", np.array([P(*a, lo + 0.03), P(*b, lo + 0.03)]), np.array([P(*a, hi - 0.03), P(*b, hi - 0.03)]), tag="glass")
            S.beam(layer, "metal_brushed", P(*a, lo), P(*b, lo), 0.08, 0.08)
    for (_, _, y), top in zip(stops, [q[2] - 0.6 for q in stops[1:]] + [y1]):
        for sg in (-1, 1):
            S.box(layer, "metal_brushed", P(r, sg * (0.56 + r) / 2, y + 1.1), ((r - 0.60) / 2, 1.1, 0.03), yaw=yaw, tag="metal")
        S.box(layer, "metal_brushed", P(r, 0, (y + 2.2 + top) / 2), (r - 0.02, (top - y - 2.2) / 2, 0.028), yaw=yaw, tag="metal")
        S.light(layer, P(r + 0.5, 0, y + 2.5), (1.0, 0.95, 0.88), 2.0, 5)
    q = h + 0.08
    slab(S, layer, Polygon([P(a, b, 0)[[0, 2]] for a, b in ((-q, -q), (q, -q), (q, q), (-q, q))]), y1 + 0.1, 0.12, "metal_panel_silver", tag="metal", angle=yaw)
    # the cab stands with its front wall 0.05 m behind the landing doors
    S.elevators[key].append(dict(id=0, name=name, position=[round(float(k), 3) for k in P(0.22, 0, stops[0][2])], yaw=round(yaw, 4), width=1.9, depth=1.6, height=2.4, doorWidth=1.1,
                                 stops=[dict(level=l, name=n, y=y) for l, n, y in stops]))
