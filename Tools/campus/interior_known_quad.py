"""Known rooms around Krentzman Quad, in the law school and in the small buildings of the humanities (table KNOWN, see `interior_known`).

Churchill (dining hall under a curved cherry fascia), Dodge (business lobby with the ticker), Dockser (courtroom, tiered classrooms), Ell (orientation, Frost Lounge,
Sacred Space, flexible classrooms), Richards (dean's office, robotics lab), Hayden (electrical engineering), Knowles (law library) and their small neighbours.
Coordinates are the plan axes of each building: metres from the north-west corner of its outline, x along the main wall. Names of shops, pictures and
all lettering that is not a room name are our own.
"""
import math

import numpy as np
import shapely
import shapely.affinity
from shapely.geometry import LineString, Point, Polygon

import interior_food as E
import interior_furnish as F
import interior_kit as K
import interior_programs as pr
import interior_sets as Z
import interior_text as text
from interior_geom import TAG, fwd, polygons, rect, right, shrink, tag_of, triangulate, yaw_of
from interior_layout import Spec as S
from interior_room import obb

V = lambda *p: np.array(p, float)
OAK, CHERRY, WHITE = "wood_oak", "int_wood_cherry", "plastic_white"
WARM = (1.0, 0.84, 0.64)


# ---------------------------------------------------------------- short hand

def name_on_wall(name, ink="int_text_dark", h=0.28, y=2.45, then=F.lobby, at=None):
    """Furnisher: the name of the house on the longest stretch of wall (or on the wall next to the plan point at, "long": on the coloured wall), then
    the usual furniture, which leaves the lettering free."""
    def furnish(R):
        nonlocal ink
        near = lambda e: at is None or LineString([e.p, e.q]).distance(Point(at)) < 0.4
        if at == "long":
            wall = max((e for e in R.E if e.kind == "wall" and not any(k[2] < 0.05 for k in e.holes)), key=lambda e: e.L, default=None)
            near = lambda e: wall is None or e is wall
            ink = "int_text_dark" if wall is None else ink
        best = max(((b - a, a, b, i) for i, e in enumerate(R.E) if e.kind == "wall" and e.L > 2 and near(e) for a, b in e.free(1.9, 2.85, 0.1)), default=None)
        if best and best[0] > 2:
            e, s, v = R.E[best[3]], (best[1] + best[2]) / 2, min(y, R.h - 0.3)
            k = min(h, (best[0] - 0.4) / text.width(name, 1))
            on_wall_text(R, e, name, v, k, ink, s)
            c, w = e.at(s, 0.1), text.width(name, k) / 2 + 0.15
            R.take((c[0], c[1], w, 0.09, math.cos(e.yaw), math.sin(e.yaw), v - k, v + k, math.hypot(w, 0.09)))
        then(R)
    return furnish


def letters(fl, signs):
    """A coloured wall with the name of the office behind the door. signs: {room: (lettering, wall colour)}."""
    for name, (words, colour) in signs.items():
        s = first(fl, name)
        if s is not None:
            s.accent, s.furnish = (colour, "long"), name_on_wall(words, "int_text_white", 0.24, 2.3, s.furnish if callable(s.furnish) else F.BY_TYPE[s.type], "long")


def toilets(x, z, area=42, **kw):
    return S("restrooms", area, 5.6, 8.0, at=(x, z), **kw)


def first(fl, name):
    """The largest space of this name or number."""
    return max(fl.find(name), key=lambda s: s.poly.area, default=None)


def halls(fl, types=("corridor", "vestibule"), **kw):
    """Finish of the corridors of a storey."""
    for s in fl.spaces:
        if s.type in types:
            for k, v in kw.items():
                setattr(s, k, v)


def dress(fl, name=None, **kw):
    """Name, finish and furniture of the lobby behind the main doors."""
    s = max((s for s in fl.spaces if s.type == "lobby" and s.opts.get("entry")), key=lambda s: s.poly.area, default=None)
    if s is not None:
        s.name = name or s.name
        for k, v in kw.items():
            if k == "opts":
                s.opts.update(v)
            else:
                setattr(s, k, v)
    return s


def renumber(fl, **nums):
    """Gives rooms their real numbers (name with _ for blanks = number); whoever had the number takes the old one."""
    for name, n in nums.items():
        s = first(fl, name.replace("_", " "))
        if s is None or s.num == n:
            continue
        was = s.num
        for a, b, who in ((n, was, [o for o in fl.find(n) if o is not s]), (was, n, [s])):
            for o in fl.spaces:
                if any(o.opts.get("of") is k for k in who) and o.num.startswith(a):
                    o.num = b + o.num[len(a):]
            for k in who:
                k.num = b


def way(fl, x, z):
    """The corridor or lobby at a plan point."""
    return next((s for s in reversed(fl.spaces) if s.group == "circ" and s.poly.buffer(0.02).covers(Point(x, z))), None)


def edge(R, n, kinds=("wall", "outer", "open"), at=None):
    """The longest stretch of wall that looks in direction n, or the one nearest to the point `at`."""
    n = np.asarray(n, float)
    far = (lambda e: -LineString([e.p, e.q]).distance(Point(at))) if at is not None else (lambda e: e.L)
    return max((e for e in R.E if e.kind in kinds and e.n @ n > 0.8), key=far, default=None)


def within(g, x0, z0, x1, z1):
    return shapely.intersection(g, rect(x0, z0, x1, z1), grid_size=1e-3)


# ---------------------------------------------------------------- building blocks

def upright(R, p, r, g, t=0.0, front=WHITE, side=None, back=None, y=0.0, col=()):
    """Board of any outline g (metres along r from p, metres above the floor) that stands upright. Its front looks to the side (-r[1], r[0]), t is its
    thickness (0 = only the front, for pictures). col: boxes (s0, s1, h0, h1) that stop people."""
    p, r = np.asarray(p, float), np.asarray(r, float)
    n, m, y = V(-r[1], r[0]), R.mesh, R.y + y
    P = lambda a, o: np.stack([p[0] + r[0] * a[:, 0] + n[0] * o, y + a[:, 1], p[1] + r[1] * a[:, 0] + n[1] * o], 1)
    for q in polygons(g):
        a = np.asarray(triangulate(q)).reshape(-1, 2)
        if not len(a):
            continue
        for mat, o, s in ((front, 0.0, 1), (back or front, -t, -1)) if t else ((front, 0.0, 1),):
            pos, nr = P(a, o), np.tile((n[0] * s, 0.0, n[1] * s), (len(a), 1))
            m.tris(mat, pos, nr, np.stack([a[:, 0] * s, -a[:, 1]], 1), m._wind(pos, nr, np.arange(len(a)).reshape(-1, 3)))
        for ln in ((q.exterior, *q.interiors) if t else ()):
            c = shapely.get_coordinates(shapely.orient_polygons(Polygon(ln)).exterior)
            hole = ln is not q.exterior
            u = 0.0
            for a, b in zip(c, c[1:]):
                d = b - a
                L = float(np.hypot(*d))
                if L < 1e-4:
                    continue
                o = V(d[1], -d[0]) / L * (-1 if hole else 1)
                k = np.array([a, b])
                pos = np.concatenate([P(k, 0.0), P(k[::-1], -t)])
                nr = np.tile((r[0] * o[0], o[1], r[1] * o[0]), (4, 1))
                m.tris(side or front, pos, nr, [(u, 0), (u + L, 0), (u + L, t), (u, t)], m._wind(pos, nr, np.array([(0, 1, 2), (0, 2, 3)])))
                u += L
    for s0, s1, h0, h1 in col:
        c = p + r * (s0 + s1) / 2 - n * t / 2
        R.B.col.box(c[0], c[1], y + h0, y + h1, s1 - s0, max(t, 0.05), math.atan2(r[1], r[0]), tag_of(side or front))
        R.take((c[0], c[1], (s1 - s0) / 2, max(t, 0.05) / 2, r[0], r[1], h0, h1, math.hypot((s1 - s0) / 2, t / 2)))


def dots(R, p, r, w, y0, y1, mat, pitch=0.2, size=lambda s, h: 0.07, n=8):
    """Field of round dots on a wall; size(share along, share up) gives the radius."""
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    g = []
    for i in range(int(w / pitch)):
        for j in range(int((y1 - y0) / pitch)):
            s, h = pitch * (i + 0.5), pitch * (j + 0.5)
            q = min(size(s / w, h / (y1 - y0)), pitch * 0.47)
            if q > 0.012:
                g.append(Polygon([(s + q * math.cos(k), y0 + h + q * math.sin(k)) for k in a]))
    for q in g:
        upright(R, p, r, q, 0.0, mat)


def facets(R, p, r, w, y0, y1, mats, cell=0.75, seed=5):
    """Picture of flat triangles in related colours."""
    q = np.random.default_rng(seed)
    nu, nv = max(2, round(w / cell)), max(2, round((y1 - y0) / cell))
    pts = [Point(w * min(max((i + (q.uniform(-0.38, 0.38) if 0 < i < nu else 0)) / nu, 0), 1), y0 + (y1 - y0) * (j + (q.uniform(-0.38, 0.38) if 0 < j < nv else 0)) / nv)
           for i in range(nu + 1) for j in range(nv + 1)]
    for t in polygons(shapely.delaunay_triangles(shapely.union_all(pts))):
        upright(R, p, r, t, 0.0, mats[int(q.integers(len(mats)))])


def arc_letters(R, s, c, rad, mid, y, h, mat="int_text_white", inside=False):
    """Lettering along a curved wall: circle around c, middle of the text at the angle mid (degrees)."""
    x = -text.width(s, h) / 2
    for k in s:
        w = text.width(k, h)
        a = math.radians(mid) + (x + w / 2) / rad * (1 if inside else -1)
        r = V(-math.sin(a), math.cos(a)) * (1 if inside else -1)
        if k != " ":
            text.write(R.mesh, mat, k, np.asarray(c, float) + V(math.cos(a), math.sin(a)) * rad - r * w / 2, r, R.y + y - h / 2, h)
        x += w


def on_wall_text(R, e, s, y, h, mat="int_text_dark", at=None, off=0.012):
    """Lettering on the wall e, read from inside the room."""
    r = V(e.n[1], -e.n[0])
    R.B.sign(R.mesh, s, e.at(e.L / 2 if at is None else at, off), r, R.y + y, h, mat)


def panel(R, e, s0, s1, y0, y1, mat, t=0.03, collide=False):
    """Board on the wall e."""
    c = e.at((s0 + s1) / 2, t / 2 + 0.001)
    R.solid_box(mat, c, y0, y1, s1 - s0, t, e.yaw, collide=collide, skip="" if y0 > 0.01 else "b", mark=False)


def cube(R, p, yaw, mat, s=0.44, h=0.43):
    if R.put_box(p, s, s, yaw, h):
        R.mesh.box(mat, p[0], p[1], R.y, R.y + h, s, s, yaw, "b")
        R.B.col.box(p[0], p[1], R.y, R.y + h, s, s, yaw, TAG["fabric"])


def waterfall(R, p, yaw, w, d, h, mat=WHITE, stool=None, step=0.68):
    """Table whose top runs down to the floor at both ends, stools on both long sides."""
    p = np.asarray(p, float)
    if not R.put_box(p, w, d, yaw, h):
        return
    m, y, r, f = R.mesh, R.y, right(yaw), fwd(yaw)
    m.box(mat, p[0], p[1], y + h - 0.07, y + h, w, d, yaw)
    for s in (-1, 1):
        q = p + r * s * (w / 2 - 0.035)
        m.box(mat, q[0], q[1], y, y + h - 0.07, 0.07, d, yaw, "tb")
    R.B.col.box(p[0], p[1], y, y + h, w, d, yaw, TAG["concrete"])
    if stool:
        k = int((w - 0.3) / step)
        for i in range(k):
            for s in (-1, 1):
                R.put(stool, p + r * (i - (k - 1) / 2) * step + f * s * (d / 2 + 0.21), R.rnd.uniform(0, 6), pad=-0.04)


def white_tables(R, w=1.2, d=0.75, pu=2.3, pv=2.1, chair="chair_shell_white", top=WHITE, sides="fb", per=2, skip=0.06, h=0.74, leg="metal_brushed", quarter=False, margin=0.25):
    """Rows of tables built on the spot."""
    a = math.atan2(R.d[1], R.d[0]) + (math.pi / 2 if quarter else 0)
    ch = chair if isinstance(chair, tuple) else (chair,)
    for p, i, j in Z.cells(R, pu, pv, margin):
        if R.rnd.random() > skip and K.table(R, p, a, w, d, h, top, leg, pad=0.02):
            F.chairs_at(R, ch[(i + j) % len(ch)], p, a, w, d, sides, per)


def long_table(R, p, yaw, w, d, h=0.76, top=OAK):
    """Long wooden table on black trestles. A plain table inside the top is what people bump into: a top built of boxes would count as floor that nobody reaches."""
    if not R.put_box(p, w, d, yaw, h, pad=0.02):
        return False
    m, r = R.mesh, right(yaw)
    m.box(top, p[0], p[1], R.y + h - 0.05, R.y + h, w, d, yaw)
    for s in (-1, 1):
        c = np.asarray(p) + r * s * (w / 2 - 0.12)
        m.box(top, c[0], c[1], R.y, R.y + h - 0.05, 0.06, d - 0.16, yaw, "t")
    R.B.prop("table_seminar", p[0], p[1], yaw, R.y + h - 0.762, R.key, sx=(w - 0.3) / 1.8, sz=(d - 0.1) / 0.9)
    return True


def bench(R, p, yaw, L, mat, leg=OAK, d=0.45, h=0.44):
    """Upholstered bench on a wooden plinth."""
    p = np.asarray(p, float)
    if R.put_box(p, L, d, yaw, h):
        R.mesh.box(leg, p[0], p[1], R.y, R.y + h - 0.12, L - 0.16, d - 0.12, yaw, "tb")
        R.mesh.box(mat, p[0], p[1], R.y + h - 0.12, R.y + h, L, d, yaw)
        R.B.col.box(p[0], p[1], R.y, R.y + h, L, d, yaw, TAG["fabric"])


def pew(R, p, yaw, L, wood=OAK, seat="int_fabric_burgundy"):
    """Wooden bench with a back; yaw = the way people look."""
    p, f = np.asarray(p, float), fwd(yaw)
    if not R.put_box(p, L, 0.56, yaw, 0.92):
        return
    m, y = R.mesh, R.y
    for o, w, d, a, b, k in ((0.02, L - 0.1, 0.42, 0.36, 0.42, wood), (0.03, L - 0.14, 0.38, 0.42, 0.47, seat), (-0.23, L - 0.1, 0.05, 0.36, 0.92, wood)):
        q = p + f * o
        m.box(k, q[0], q[1], y + a, y + b, w, d, yaw)
    for s in (-1, 1):
        q = p + right(yaw) * s * (L / 2 - 0.025)
        m.box(wood, q[0], q[1], y, y + 0.66, 0.05, 0.56, yaw, "b")
    R.B.col.box(p[0], p[1], y, y + 0.46, L, 0.5, yaw, TAG["wood"])
    q = p - f * 0.23
    R.B.col.box(q[0], q[1], y, y + 0.92, L, 0.08, yaw, TAG["wood"])


def square_ends(q, c, r0, r1):
    """A curved desk that a wall or the edge of the steps cuts askew ends at a right angle to its curve instead of in a long point."""
    t = np.unwrap([math.atan2(*(k - c)[::-1]) for k in shapely.get_coordinates(q.exterior)])
    ks, hull = np.linspace(min(t), max(t), 240), q.buffer(0.006)
    good = [hull.covers(LineString([c + V(math.cos(k), math.sin(k)) * (r0 + 0.01), c + V(math.cos(k), math.sin(k)) * (r1 - 0.01)])) for k in ks]
    best = max(((j - i, i, j) for i in range(240) if good[i] and (i == 0 or not good[i - 1]) for j in [next((n for n in range(i, 240) if not good[n]), 240) - 1]), default=None)
    if best is None or best[0] < 3:
        return Polygon()
    p = polygons(shapely.intersection(q, K.ring(*c, max(r0 - 0.3, 0.1), r1 + 0.3, math.degrees(ks[best[1]]), math.degrees(ks[best[2]]), 40), grid_size=1e-3))
    return max(p, key=lambda g: g.area) if p else Polygon()


def horseshoe(R, c, look, r0, rows, pitch=1.5, rise=0.16, half=80.0, aisles=(0.0,), aisle=1.3, side=0.95, zone=None, desk=OAK, board="wood_panel_oak", chair="chair_task", nose="rubber_black", seat=0.72):
    """Tiered classroom: curved desks on steps that rise away from the point c. look: angle in degrees from c to the middle of the rows; aisles: angles (from
    there) of the ways up between the desks; side: free floor beside the walls; zone: part of the room that the steps fill."""
    c, B, carpet = np.asarray(c, float), R.B, R.s.floor
    net = R.net if zone is None else multi_(shapely.intersection(R.net, zone, grid_size=1e-3))
    far = max(np.hypot(*(p - c)) for p in shapely.get_coordinates(net)) + 1
    a0, a1 = look - half - 25, look + half + 25
    room = multi_(shapely.intersection(shrink(R.net, side), net, grid_size=1e-3))
    rows = min(rows, int((far - 1 - r0 - 0.9) / pitch) + 1)
    for i in range(rows):
        r, y = r0 + i * pitch, rise * i
        if i:
            band = shapely.intersection(K.ring(*c, r, far if i == rows - 1 else r + pitch, a0, a1, 40), net, grid_size=1e-3)
            K.prism(B, R.key, multi_(band), R.y, R.y + y, nose, carpet, collide=False)
            K.prism_col(B, multi_(band), R.y + y - rise / 2, R.y + y, TAG["carpet"])   # no walls below the treads: the search for dead ends would see a pit there
        g = shapely.intersection(K.ring(*c, r + 0.08, r + 0.52, look - half, look + half, 40), room, grid_size=1e-3)
        for a in aisles:
            v = V(math.cos(math.radians(look + a)), math.sin(math.radians(look + a)))
            g = shapely.difference(g, LineString([c, c + v * far]).buffer(aisle / 2, cap_style="flat"), grid_size=1e-3)
        for q in polygons(g):
            q = square_ends(q, c, r + 0.08, r + 0.52)
            if q.area < 0.35:
                continue
            thin = shapely.intersection(q, K.ring(*c, r + 0.08, r + 0.115, look - half - 5, look + half + 5, 40), grid_size=1e-3)
            K.prism(B, R.key, q, R.y + y + 0.70, R.y + y + 0.745, desk, desk, desk, collide=False)
            K.prism(B, R.key, multi_(thin), R.y + y, R.y + y + 0.70, board, "", collide=False)
            t = [math.degrees(math.atan2(*(k - c)[::-1])) for k in shapely.get_coordinates(q)]
            t = [look + (k - look + 180) % 360 - 180 for k in t]
            rr = r + 0.52 + 0.27
            turn, mid, rm = math.radians(max(t) - min(t)), math.radians((max(t) + min(t)) / 2), r + 0.3
            inside = [k for k in np.linspace(mid - turn / 2, mid + turn / 2, 80) if q.buffer(-0.1).contains(Point(c + V(math.cos(k), math.sin(k)) * rm))]
            if len(inside) < 3:
                continue
            hold, mid = inside[-1] - inside[0], (inside[-1] + inside[0]) / 2      # walls may cut the ends askew
            m = max(1, math.ceil(hold * rm / 1.4))              # plain tables inside the curved top: what people bump into
            for j in range(m):
                k, l = mid + hold * ((j + 0.5) / m - 0.5), 2 * rm * math.sin(hold / m / 2) + 0.02
                v = V(math.cos(k), math.sin(k))
                p = c + v * (rm - l * l / rm / 16)
                B.prop("table_seminar", p[0], p[1], yaw_of(-v), R.y + y - 0.002, R.key, sx=l / 1.8, sz=0.4)
            n = int((turn * rr - 0.2) / seat)
            for j in range(n):
                k = mid + (j - (n - 1) / 2) * seat / rr
                p = c + V(math.cos(k), math.sin(k)) * rr
                R.put(chair, p, yaw_of(c - p) + R.rnd.uniform(-0.25, 0.25), y=y, pad=-0.04)
            R.take_poly(q, 0.75 + y, 0.4)                       # after the chairs, whose places the coarse blocks would take


SIDE = dict(n=(0, 1), s=(0, -1), w=(1, 0), e=(-1, 0))


def strip(g, side, a, b):
    """The part of a room between a and b metres from its side n, s, w or e."""
    x0, z0, x1, z1 = g.bounds
    return dict(n=rect(x0 - 1, z0 + a, x1 + 1, z0 + b), s=rect(x0 - 1, z1 - b, x1 + 1, z1 - a), w=rect(x0 + a, z0 - 1, x0 + b, z1 + 1), e=rect(x1 - b, z0 - 1, x1 - a, z1 + 1))[side]


def tiered(side, first=3.0, bend=4.5, flat=2.6, rows=9, beside=0.95, **kw):
    """Furnisher: tiered hall that looks at the wall on its side n, s, w or e. bend: radius of the first row, which stands `first` metres from that wall;
    flat: depth of the level floor in front, where the doors are; beside: free floor along the side walls."""
    def furnish(R):
        x0, z0, x1, z1 = R.net.bounds
        d = V(*SIDE[side])
        m = V(*dict(n=((x0 + x1) / 2, z0), s=((x0 + x1) / 2, z1), w=(x0, (z0 + z1) / 2), e=(x1, (z0 + z1) / 2))[side])
        front_wall(R, edge(R, d, ("wall", "outer")))
        horseshoe(R, m + d * (first - bend), math.degrees(math.atan2(d[1], d[0])), bend, rows, side=beside, zone=strip(R.net, side, flat, 99), **kw)
        (R.sub(strip(R.net, side, 0, flat - 0.15)) or R).on_wall("trash_bin", near=R.door_point())
    return furnish


def front_doors(s, side, depth=2.5):
    """The doors of a tiered hall lie in the level strip in front of the screen."""
    if s is not None:
        s.opts["door_zone"] = shapely.intersection(s.poly.buffer(0.3, join_style="mitre"), strip(s.poly, side, 0.1, depth))


def multi_(g):
    p = polygons(g)
    return p[0] if len(p) == 1 else shapely.MultiPolygon(p) if p else Polygon()


def front_wall(R, e, board="whiteboard_wall", mat=None):
    """Projection screen between two boards, a lectern: the wall that a hall looks at."""
    fr = max(e.free(0.85, 2.1, 0.15), key=lambda x: x[1] - x[0], default=None)
    if fr is None:
        return
    m, w = (fr[0] + fr[1]) / 2, fr[1] - fr[0]
    R.stand(e, "screen_projector_on", m)
    for s in (-1, 1):
        if w > 7.4:
            R.stand(e, board, m + s * 2.75)
    R.put("podium", e.at(m + min(w / 2 - 0.6, 2.2), 1.2), e.yaw)


def scales(R, p, r, y, k=1.0):
    """Round brass plate with a pair of scales, the only emblem in the courtroom."""
    g = [LineString([(0, -0.27), (0, 0.27)]).buffer(0.018), LineString([(-0.25, 0.2), (0.25, 0.2)]).buffer(0.015), rect(-0.12, -0.31, 0.12, -0.27), K.disc(0, 0.27, 0.035, 10)]
    for s in (-0.25, 0.25):
        g += [LineString([(s, 0.2), (s + o, -0.08)]).buffer(0.008) for o in (-0.09, 0.09)] + [within(K.disc(s, -0.08, 0.11, 16), s - 1, -1, s + 1, -0.08)]
    f = lambda q: shapely.affinity.translate(shapely.affinity.scale(q, k, k, origin=(0, 0)), 0, y)
    n = V(-r[1], r[0])
    upright(R, np.asarray(p) + n * 0.03, r, f(K.disc(0, 0, 0.46, 32)), 0.03, "brass")
    upright(R, np.asarray(p) + n * 0.036, r, f(shapely.union_all(g)), 0.0, "wood_dark")
    upright(R, np.asarray(p) + n * 0.036, r, f(K.ring(0, 0, 0.40, 0.425)), 0.0, "wood_dark")


def screen_on_desk(R, p, yaw, y=0.0):
    """Flat monitor that looks along yaw."""
    m, f = R.mesh, fwd(yaw)
    p = np.asarray(p, float)
    m.box("plastic_black", p[0], p[1], R.y + y, R.y + y + 0.015, 0.22, 0.16, yaw, "b")
    m.box("plastic_black", p[0], p[1], R.y + y + 0.1, R.y + y + 0.42, 0.52, 0.025, yaw)
    m.box("plastic_black", p[0], p[1], R.y + y + 0.015, R.y + y + 0.1, 0.05, 0.02, yaw, "tb")
    q = p + f * 0.0135
    m.vrect("screen_on", q + right(yaw) * 0.24, q - right(yaw) * 0.24, R.y + y + 0.12, R.y + y + 0.40)


def help_desk(title, front="wood_panel_oak", top="marble_light", ink="int_text_dark", colour="grey", L=3.4, end=None, desks=True):
    """Furnisher: office that people walk into. Counter opposite the door, its name on the wall behind, seats to wait on, desks at the back."""
    def furnish(R):
        p, n, w, e = R.doors[0] if R.doors else (R.uv(R.u0, (R.v0 + R.v1) / 2), R.d, 1.0, None)
        r = V(-n[1], n[0])
        c0 = V(*R.net.centroid.coords[0])
        deep = F.sight(R, p + n * 0.05, n)
        span = [float((k - p) @ r) for k in shapely.get_coordinates(R.net)]
        l = min(L, max(span) - min(span) - 2.2)
        u = float(np.clip((c0 - p) @ r, min(span) + l / 2 + 1.0, max(span) - l / 2 - 1.0))
        c = p + n * min(max(deep * 0.5, 2.6), 4.4) + r * u
        line = [c - r * l / 2, c + r * l / 2]
        if R.put_box(c, l, 0.72, math.atan2(r[1], r[0]), 1.06):
            K.counter(R.B, R.key, line, R.y, 0.66, 1.06, front, top)
            if end:
                R.solid_box(end, c + r * (l / 2 + 0.16), 0, 1.1, 0.3, 0.78, math.atan2(r[1], r[0]), mark=False)
            for s in ((-0.25, 0.25) if l > 2.4 else (0.0,)):
                screen_on_desk(R, c + r * l * s, yaw_of(n), 1.06)
                R.put("chair_task", c + r * l * s + n * 0.85, yaw_of(-n), pad=-0.04)
        b = edge(R, -n, ("wall", "outer"))
        if b is not None:
            fr = max(b.free(1.9, 2.5, 0.1), key=lambda x: x[1] - x[0], default=None)
            h = 0.2
            if fr and fr[1] - fr[0] > 1.4:
                h = min(h, h * (fr[1] - fr[0] - 0.3) / text.width(title, h))
                on_wall_text(R, b, title, 2.25, h, ink, (fr[0] + fr[1]) / 2)
        got = 0
        for x, a, b_ in sorted(R.spots(2.1, 0, 0.8, 0.2, R.walls(2.2), True), key=lambda k: float(np.hypot(*(k[0].at((k[1] + k[2]) / 2) - p)))):
            q = x.at((a + b_) / 2, 0.46)
            if got < 2 and (q - p) @ n < (c - p) @ n - 0.6:
                got += R.put("sofa_" + colour, q, x.yaw)
        if desks:
            for x, a, b_ in R.spots(1.7, 0, 0.8, 0.15, R.walls(1.8), True):
                for s in np.arange(a + 0.9, b_ - 0.8, 2.0):
                    q = x.at(s, 0.42)
                    if (q - p) @ n > (c - p) @ n + 1.2 and R.put("desk_office", q, x.yaw + math.pi):
                        R.put("chair_task", x.at(s, 1.15), x.yaw + math.pi + R.rnd.uniform(-0.3, 0.3), pad=-0.04)
        R.on_wall("shelf_low", n=1, near=p, low=True)
        R.on_wall("plant_pot", n=2, low=True)
        F.posters(R, 2)
        F.bins(R, p)
    return furnish


# ---------------------------------------------------------------- Churchill Hall

GREENS = ("GREENS AND GRAINS  9.45", "AUTUMN SQUASH BOWL  11.25", "LEMON CHICKEN BOWL  12.50", "ROASTED BEET SALAD  10.75", "TURKEY AND APPLE ON RYE  9.95", "SOUP OF THE DAY  5.50")
PIZZAS = ("TOMATO AND BASIL  10.50", "MUSHROOM AND THYME  11.50", "HOT HONEY  12.25", "FOUR CHEESES  11.75", "SLICE  4.25", "GARLIC BREAD  4.75")
COFFEES = ("DRIP  2.75", "FLAT WHITE  4.50", "MAPLE LATTE  5.25", "COLD BREW  4.25", "CHAI  4.75", "COCOA  3.95")


def churchill_dining(R):
    """Counters along the kitchen wall, white tables with shell chairs, high seats behind the wall to the corridor. Outside, the curved cherry fascia."""
    x0, z0, x1, z1 = R.net.bounds
    x = x0 + 2.5
    E.station(R, (x, z1 - 0.95), (x, z1 - 4.55), "BOWLS AND SALADS", front=CHERRY, sign=CHERRY, top="marble_light", kind="salad", menu=GREENS, titles=("BOWLS", "SALADS"), wall="tile_subway", back=2.4)
    E.station(R, (x, z1 - 4.95), (x, z0 + 1.35), "STONE OVEN PIZZA", front=CHERRY, sign=CHERRY, top="marble_light", kind="pizza", menu=PIZZAS, titles=("PIZZA", "BY THE SLICE"), back=2.4, oven_=True)
    e = edge(R, (1, 0))
    panel(R, e, 0.02, e.L - 0.02, 0.9, 2.2, "tile_subway", 0.02)
    a = R.sub(rect(x + 3.0, z1 - 2.6, x1 - 1.6, z1), 0)
    white_tables(a, 1.25, 0.75, 2.35, 2.3, per=2)
    a = R.sub(rect(x + 3.4, z0 + 3.3, x1 - 2.0, z1 - 2.9), 0)
    white_tables(a, 2.5, 0.85, 3.2, 2.3, per=3, chair=("chair_shell_white", "chair_shell_white", "chair_shell_black"), skip=0)
    # bench along the east wall with small tables in front of it
    e = edge(R, (-1, 0))
    for s in np.arange(1.3, e.L - 1.0, 1.75):
        bench(R, e.at(s, 0.3), e.yaw, 1.7, "int_fabric_charcoal", CHERRY, 0.52)
        if K.table(R, e.at(s, 1.0), e.yaw, 0.7, 0.7, 0.74, WHITE, "metal_brushed"):
            R.put("chair_shell_white", e.at(s, 1.62), e.yaw + math.pi, pad=-0.04)
    for q in (V(x + 1.6, z0 + 0.95), V(x + 1.6, z1 - 0.5)):
        R.put("tray_return" if q[1] > 14 else "bin_open", q, 0 if q[1] > 14 else math.pi)
    F.bins(R, V(x1 - 1.5, z0 + 0.4))
    R.on_wall("plant_pot", n=2, low=True)
    # the fascia hangs in the corridor, in front of the wall above the opening
    c0, w = V((x0 + x1) / 2 + 0.6, z0 - 0.145), 15.6
    sag = 0.8
    r = ((w / 2) ** 2 + sag ** 2) / 2 / sag
    c, k = c0 + (0, r - sag), math.degrees(math.asin(w / 2 / r))
    g = Polygon(K.arc(*c, r, -90 - k, -90 + k, 26))
    K.prism(R.B, R.key, g, R.y + 2.42, R.y + 3.0, CHERRY, "", CHERRY, collide=False)
    arc_letters(R, "GREENFORK MARKET", c, r + 0.006, -90, 2.72, 0.3)
    for s in np.linspace(-5.8, 5.8, 5):
        p = c0 + (s, -(math.sqrt(r * r - s * s) - r + sag) * 0.5)
        R.mesh.disc("int_glow_white", p[0], R.y + 2.417, p[1], 0.07, 10, False)
        R.B.light(p[0], R.y + 2.38, p[1], R.key, 1.6, 5.0, WARM, (0.12, 0.12))


def churchill_coffee(R):
    """Coffee counter along the east wall, high tables opposite, seats at the window."""
    x0, z0, x1, z1 = R.net.bounds
    x = x1 - 2.05
    E.station(R, (x, z0 + 2.0), (x, z1 - 2.5), "ESPRESSO", front=CHERRY, sign="int_wall_petrol", top="marble_light", kind="bread", menu=COFFEES, titles=("COFFEE", "TEA AND COCOA"), back=2.02, fascia_y=2.3, hoods=0,
              gear=("coffee", "drink", "coffee"), rail=False)
    F.bins(R, V(x0 + 0.4, z0 + 1.4))
    e = edge(R, (0, -1), ("outer",))
    if e is not None:
        Z.bar(R, (e.at(e.L - 0.5, 0.29), e.at(0.5, 0.29)), side=-1)
    for z in (z0 + 2.9, z0 + 4.8, z0 + 6.7):
        if K.table(R, V(x0 + 0.75, z), 0, 0.62, 0.62, 1.04, WHITE, "metal_brushed", round_=True):
            for s in (-0.56, 0.56):
                R.put("stool_bar", V(x0 + 0.75, z + s), 0, pad=-0.05)
    R.on_wall("plant_pot", n=1, low=True)
    p = V((x0 + x1) / 2, z0 - 0.145)
    R.mesh.box("int_wall_petrol", p[0], p[1] - 0.05, R.y + 2.46, R.y + 2.94, x1 - x0 - 0.3, 0.1, 0)
    R.B.sign(R.mesh, "NINE BELLS COFFEE", p - (0, 0.104), (-1, 0), R.y + 2.7, 0.24, "int_text_white")


def senate(R):
    """Meeting room of the Faculty Senate: tables in a ring, everybody sees everybody."""
    c = R.uv((R.u0 + R.u1) / 2, (R.v0 + R.v1) / 2)
    hollow_table(R, c, min(R.W - 3.6, 8.4), min(R.D - 3.4, 4.6), "wood_panel_walnut", ("chair_task",))
    e = F.board_wall(R)
    if e:
        w, s, half = e[0], (e[1] + e[2]) / 2, min(2.7, (e[2] - e[1]) / 2 - 0.05)
        panel(R, w, s - half, s + half, 1.02, 2.72, CHERRY, 0.04)
        R.stand(w, "screen_tv", s, 0.045)
        on_wall_text(R, w, "FACULTY SENATE", 2.45, 0.22, "int_text_white", s, 0.055)
    n = 0
    for x in R.walls(3.0):                                       # paintings of our own in cherry frames on the other walls
        for a, b in (x.free(1.0, 2.6, 0.3) if x.kind == "wall" and not (e and x is e[0]) else ()):
            k = int((b - a) / 2.8)
            for i in range(k):
                m = a + (b - a) * (i + 0.5) / k
                panel(R, x, m - 0.78, m + 0.78, 1.25, 2.4, CHERRY, 0.03)
                r = V(x.n[1], -x.n[0])
                facets(R, x.at(m, 0.036) - r * 0.7, r, 1.4, 1.33, 2.32, (("int_wall_navy", "int_wall_slate", "int_wall_sky", "int_wall_cream"), ("int_wall_red", "int_wall_coral", "int_wall_cream", "int_wall_plum"),
                                                                       ("int_wall_green", "int_wall_mint", "int_wall_petrol", "int_wall_cream"))[n % 3], 0.4, 11 + n)
                n += 1
    R.on_wall("shelf_low", n=2, low=True)
    R.on_wall("plant_pot", n=2, low=True)


def hollow_table(R, c, w, d, top, chairs, b=0.72, step=0.86, gap=1.05):
    """Tables in a ring w x d around c with chairs outside; at one corner a gap leads to the middle."""
    a = math.atan2(R.d[1], R.d[0])
    r, f = right(a), fwd(a)
    side = d - 2 * b
    for k, (o, L, q, n) in enumerate(((f * (d - b) / 2, w, a, f), (-f * (d - b) / 2, w, a, -f), (r * (w - b) / 2, side, a + math.pi / 2, r), (-r * (w - b) / 2 + f * gap / 2, side - gap, a + math.pi / 2, -r))):
        K.table(R, c + o, q, L - 0.01, b, 0.74, top, "metal_brushed")
        L_ = L if k < 2 else L + b
        m = int((L_ - 0.2) / step)
        for i in range(m):
            p = c + o + right(q) * (i - (m - 1) / 2) * step + n * (b / 2 + 0.3)
            R.put(chairs[(i + k) % len(chairs)], p, yaw_of(-n) + R.rnd.uniform(-0.2, 0.2), pad=-0.04)


def churchill(B, fl, L):
    halls(fl, **(dict(floor="int_carpet_charcoal", wall="drywall_grey", ceil_h=3.0) if fl.level == 1 else {}))
    if fl.level != 1:
        return
    d, c, k = (first(fl, n) for n in ("Churchill Dining", "Nine Bells Coffee", "Kitchen"))
    for s, w in ((d, 15.0), (c, 5.0)):
        x0, z0, x1, _ = s.poly.bounds
        fl.door(s, way(fl, (x0 + x1) / 2, 8.2), V((x0 + x1) / 2 + (0.6 if s is d else 0), z0), w=w, h=2.42, style="open")
    fl.door(k, d, V(k.poly.bounds[2], 10.3), leaf="door_metal")
    fl.door(k, way(fl, k.poly.centroid.x, 8.2), V(k.poly.centroid.x, 9.5), leaf="door_metal")
    dress(fl, "Churchill Hall Lobby", wall="drywall_white", accent=(CHERRY, "long"))


# ---------------------------------------------------------------- Dodge Hall

TICKER = ("HSKY 41.20 +0.85   QUAD 118.04 -1.12   ELMS 64.75 +2.30", "SNOW 9.98 +0.41   FENS 22.45 -0.18   COOP 73.10 +0.66")
AQUA = "int_wall_ice"


def dodge_lobby(R):
    """Teal hall with a ticker on an aqua screen opposite the doors, long white tables, a field of baffles in the ceiling and the portal to the lounge."""
    m, y, B = R.mesh, R.y, R.B
    field = rect(4.0, 26.2, 16.2, 32.2)
    K.prism(B, R.key, shapely.difference(shrink(R.net, 0.004), field, grid_size=1e-3), y + 3.0, y + 3.38, "drywall_white", "", "acoustic_tile", collide=False)
    K.baffles(R, shrink(field, 0.06), y + 3.03, 0.26, 0.5, 90, "drywall_white", 0.045)
    for z in (27.2, 29.2, 31.2):
        m.box("int_glow_white", 10.1, z, y + 3.36, y + 3.375, 11.6, 0.1, 0, "t")
    # screen with the ticker, seen from the doors
    a, b = 25.35, 33.05
    p, r = V(20.155, a), V(0, 1)
    upright(R, p, r, rect(0.25, 0.55, b - a - 0.25, 2.78), 0.04, AQUA, "metal_brushed", "metal_brushed")
    q = p - (0.006, 0)
    dots(R, q + r * 0.35, r, b - a - 0.7, 0.62, 2.7, "int_wall_teal", 0.17, lambda s, h: 0.075 * math.exp(-((s - 0.32) ** 2 / 0.05 + (h - 0.6) ** 2 / 0.18)) + 0.02)
    dots(R, q + r * 0.35, r, b - a - 0.7, 0.62, 2.7, "drywall_white", 0.17, lambda s, h: 0.07 * math.exp(-((s - 0.86) ** 2 / 0.02 + (h - 0.3) ** 2 / 0.12)) - 0.005)
    for i, t in enumerate(TICKER):
        c = p + r * (0.5 + 3.35 * (i + 0.5)) - (0.09, 0)
        m.box("plastic_black", c[0], c[1], y + 1.62, y + 2.08, 3.3, 0.16, math.pi / 2)
        h = min(0.17, 0.17 * 3.1 / text.width(t, 0.17))
        B.sign(m, t, c - (0.0815, 0), r, y + 1.85, h, "int_text_white")
        m.box("led_red", c[0] - 0.081, c[1], y + 1.655, y + 1.665, 3.2, 0.004, math.pi / 2)
    # name of the school on the north wall, dots and screens below it
    e = edge(R, (0, 1), ("wall",), V(5, 22.6))
    if e is not None:
        on_wall_text(R, e, "SCHOOL OF BUSINESS", 2.45, 0.27, "int_text_white", 4.5)
        dots(R, V(2.35, e.p[1] + 0.008), (1, 0), 5.3, 0.95, 2.05, AQUA, 0.155, lambda s, h: 0.07 * abs(math.sin(s * 5.2 + h * 1.4)) * (1 - abs(h - 0.5)))
        for x in (8.3, 9.5):
            R.put("totem_screen", V(x, e.p[1] + 0.3), math.pi)
    # furniture
    for x in (7.6, 10.5):
        waterfall(R, V(x, 31.3), 0, 2.85, 0.9, 1.06, WHITE, "stool_bar_red")
    for x, z in ((5.4, 27.1), (8.7, 27.1)):
        waterfall(R, V(x, z), 0, 1.7, 0.8, 0.46)
        for i in range(3):
            for s in (-1, 1):
                cube(R, V(x + (i - 1) * 0.62, z + s * 0.78), 0, ("int_wall_mustard", "int_wall_navy", "int_wall_mustard")[(i + (s > 0)) % 3])
    for x, z, k in ((2.0, 23.6, 0), (15.4, 24.0, 1), (18.2, 24.0, 2)):
        F.sofa_group(R, V(x, z), math.pi, ("teal", "navy", "grey")[k])
    for x, z in ((0.85, 23.2), (0.85, 35.2), (10.2, 35.3), (19.4, 23.2)):
        R.put("planter_tall_b", V(x, z), 0)
    R.on_wall("kiosk_info", near=V(1, 34))
    F.bins(R, V(10.0, 35.0))
    R.containers(3, 1, near=V(8, 35.5))
    portal(R)


def portal(R):
    """Navy gate with a rounded opening whose sill is a bench that runs down to the floor; walnut on the far side."""
    p, r, W, H = V(20.45, 35.9), V(-1, 0), 7.2, 3.02
    q = lambda cx, cy, a0, a1: [(cx + 0.6 * math.cos(math.radians(a)), cy + 0.6 * math.sin(math.radians(a))) for a in np.linspace(a0, a1, 7)]
    bench_ = [(3.1 + 1.0 * t, 0.45 * (1 - (3 * t * t - 2 * t ** 3))) for t in np.linspace(0, 1, 9)]
    hole = Polygon([(1.2, 0.45)] + bench_ + [(6.0, -0.01), (4.1, -0.01)][:1] + q(5.4, 1.95, 0, 90) + q(1.8, 1.95, 90, 180))
    g = shapely.difference(rect(0, 0, W, H), hole.buffer(0), grid_size=1e-3)
    upright(R, p, r, g, 0.85, "int_wall_navy", "int_wall_ice", "wood_panel_walnut", col=((0, 1.2, 0, H), (6.0, W, 0, H), (1.2, 6.0, 2.55, H), (1.2, 3.3, 0, 0.45), (3.3, 3.7, 0, 0.24)))
    R.B.sign(R.mesh, "CENTER FOR GLOBAL BUSINESS", p + r * 3.6 - (0, 0.008), r, R.y + 2.76, 0.19, "int_text_white")
    c = p + r * 3.6 + (0, 0.42)
    R.mesh.box("int_glow_white", c[0], c[1], R.y + 2.53, R.y + 2.545, 3.4, 0.05, 0, "t")
    for s in (-1.1, 1.1):
        R.B.light(c[0] + s, R.y + 2.5, c[1], R.key, 3.0, 6.0, (0.82, 0.92, 1.0), (1.2, 0.08))
    R.clear(p + r * 5.1 + (0, 0.4), 1.6, 2.6, 0)


def dodge_light(R):
    y = R.y + 3.0
    for x, z in [(x, z) for x in (2.2, 18.3) for z in (24.3, 27.6, 30.9, 34.2)] + [(x, z) for x in (5.6, 8.8, 12.0, 15.2) for z in (24.3, 34.2)]:
        R.fixture(V(x, z), "panel", math.pi / 2, 4.6, None, y)
    for i, x in enumerate((5.8, 8.7, 11.6, 14.5)):
        for z in (27.8, 30.6):
            R.B.light(x, y + 0.34, z, R.key, 5.2, 9.0, ((1.0, 0.97, 0.92), (0.78, 0.88, 1.0), (0.88, 0.8, 1.0), (1.0, 0.97, 0.92))[i], (2.0, 0.3))


def dodge_lounge(R):
    """Walnut lounge behind the portal: red and yellow armchairs round silver drums."""
    x0, z0, x1, z1 = R.net.bounds
    for i, (x, z) in enumerate(((x0 + 1.9, z1 - 2.6), (x1 - 1.8, z1 - 2.6), (x1 - 1.8, z1 - 5.0))):
        c = V(x, z)
        if R.put_box(c, 0.6, 0.6, 0, 0.45):
            R.mesh.cylinder("metal_brushed", *c, R.y, R.y + 0.45, 0.31, 18)
            R.mesh.disc("metal_brushed", c[0], R.y + 0.45, c[1], 0.31, 18)
            R.B.col.box(*c, R.y, R.y + 0.45, 0.52, 0.52, 0, TAG["metal"])
        for k, a in enumerate((20, 140, 260)):
            d = V(math.cos(math.radians(a)), math.sin(math.radians(a)))
            R.put(("armchair", "armchair_yellow", "armchair_grey")[(k + i) % 3], c + d * 1.02, yaw_of(-d), pad=-0.02)
    R.on_wall("screen_tv", n=1)
    R.on_wall("planter_tall_a", n=2)
    R.on_wall("shelf_low", n=1, low=True)
    F.posters(R, 2)


def dodge_conference(R):
    """White table with orange chairs in front of a wall of blue facets, a band of dots on the glass."""
    e = max((e for e in R.walls(2.0) if e.kind == "wall" and not e.door), key=lambda e: e.L, default=None)
    c = V(*R.net.centroid.coords[0])
    a = math.atan2(R.n[1], R.n[0]) if R.D > R.W else math.atan2(R.d[1], R.d[0])
    K.table(R, c, a, 4.2, 1.15, 0.74, WHITE, "metal_brushed")
    F.chairs_at(R, "chair_shell_orange", c, a, 4.2, 1.15, "fblr", 5)
    if e is not None:
        r = V(e.n[1], -e.n[0])
        s = e.at(e.L / 2, 0.008) - r * (e.L / 2 - 0.1)
        facets(R, s, r, e.L - 0.2, 0.12, 2.6, ("int_wall_navy", "int_wall_blue", "int_wall_sky", "int_wall_ice", "int_wall_petrol", "int_wall_slate"), 0.8, 11)
    R.on_wall("screen_tv", [x for x in R.walls(1.4) if x is not e])
    R.on_wall("planter_tall_a", n=1)


def walnut_hall(R):
    """Panelled corridor with small lamps on the walls."""
    F.corridor(R)
    n = 0
    for e, a, b in R.spots(1.2, 1.5, 2.2, 0.3, R.walls(1.6)):
        for s in np.arange(a + 0.6, b - 0.3, 3.4):
            c = e.at(s, 0.06)
            if n < 26 and not any(o[6] < 2.1 and o[7] > 1.6 and math.hypot(o[0] - c[0], o[1] - c[1]) < 0.55 for o in R.occ):
                R.mesh.box("int_glow_amber", c[0], c[1], R.y + 1.78, R.y + 2.02, 0.1, 0.09, e.yaw)
                R.mesh.box("brass", c[0], c[1], R.y + 1.74, R.y + 1.78, 0.13, 0.12, e.yaw)
                q = e.at(s, 0.2)
                R.B.light(q[0], R.y + 1.9, q[1], R.key, 0.8, 3.6, (1.0, 0.72, 0.42), (0.1, 0.1), kind=0)
                n += 1


def room450(R):
    """Event room under the roof: rows of chairs, a low stage with a screen, tables for the coffee."""
    e = F.board_wall(R) or (R.walls(4)[0], 0.5, 3.5, 9)
    e = e[0]
    m, w = e.L / 2, min(e.L - 1.6, 6.4)
    c = e.at(m, 1.05)
    R.solid_box("wood_panel_walnut", c, 0, 0.3, w, 2.1, e.yaw, skip="bt")
    R.mesh.flat("wood_floor_oak", Polygon([e.at(m - w / 2, 0), e.at(m + w / 2, 0), e.at(m + w / 2, 2.1), e.at(m - w / 2, 2.1)]), R.y + 0.3)
    R.stand(e, "screen_projector_on", m, y=0.3, check=False)
    R.put("podium", e.at(m + w / 2 - 0.7, 1.2), e.yaw, y=0.3)
    for s in (-1.3, -0.4):
        R.put("armchair_teal", e.at(m + s * 1.4, 1.1), e.yaw, y=0.3)
    F.seats(R, e, m, 3.6, "seat", "chair_cafe_black", 1.0, 0.62)
    rest = [x for x in R.walls(2.0) if x is not e]
    for x, a, b in R.spots(2.4, 0, 0.8, 0.3, rest, True)[:2]:
        p = x.at((a + b) / 2, 0.42)
        if K.table(R, p, x.yaw, 2.2, 0.75, 0.74, "int_felt_white", "metal_black"):
            for o in (-0.7, 0.0, 0.7):
                E.plates(R, x.at((a + b) / 2 + o, 0.42), 0.74)
    R.on_wall("plant_pot", n=3, low=True)
    R.on_wall("banner", n=2)


def trading(R):
    """Computer room with a ticker over the long wall."""
    F.complab(R)
    e = edge(R, (0, -1), ("wall",), V(19, 11.78))
    if e is None or e.L < 10.6:
        return
    r = V(e.n[1], -e.n[0])
    for i, t in enumerate(TICKER):
        s = e.L / 2 + (2.6 if i else -2.6) * float(r @ e.d)
        c, y = e.at(s, 0.06), R.y + 2.62
        R.mesh.box("plastic_black", c[0], c[1], y, y + 0.36, 5.1, 0.1, e.yaw)
        R.B.sign(R.mesh, t, e.at(s, 0.122), r, y + 0.19, 0.2 * min(1.0, 4.8 / text.width(t, 0.2)), "int_text_white")
        q = e.at(s, 0.112)
        R.mesh.box("led_red", q[0], q[1], y + 0.03, y + 0.042, 4.9, 0.004, e.yaw)


def dodge(B, fl, L):
    if fl.level == 1:
        lob, lou, con = (first(fl, n) for n in ("Business School Lobby", "Center for Global Business", "Global Conference Room"))
        for s in fl.spaces:
            if s.type == "corridor":
                s.wall, s.floor, s.furnish = "wood_panel_walnut", "int_carpet_taupe", walnut_hall
                fl.wall(lou, s)
        fl.door(lou, way(fl, 12.0, 39.5), V(13.2, 39.8), w=2.0)
        fl.door(lou, way(fl, 21.6, 39.5), V(20.5, 39.8))
        fl.door(con, lob, V(15.0, 22.6))
        fl.extra.append((V(20.28, 25.35), V(20.28, 33.05), 0.24, 3.38, "int_wall_petrol"))
        for z in (25.6, 32.8):
            fl.columns.append((rect(9.1, z - 0.3, 9.7, z + 0.3), "drywall_grey"))
        t = np.linspace(0, 1, 16)
        bend = lambda a, b, c: [tuple(a * (1 - k) ** 2 + 2 * b * k * (1 - k) + c * k * k) for k in t]
        path = LineString(bend(V(0.3, 29.2), V(8, 28.6), V(12.5, 30.4)) + bend(V(12.5, 30.4), V(15.6, 31.8), V(15.35, 35.9))[1:])
        fl.inlays.append((path.buffer(1.15, cap_style="flat"), "int_carpet_sand"))
        fl.inlays.append((LineString(bend(V(12.0, 30.1), V(15.6, 30.6), V(20.1, 29.2))).buffer(0.8, cap_style="flat"), "int_carpet_sand"))
    elif fl.level in (2, 3):
        halls(fl, floor="carpet_grey", accent=("int_wall_petrol", "long"))


# ---------------------------------------------------------------- Dockser Hall

BURGUNDY = "int_fabric_burgundy"


def courtroom(R):
    """Moot courtroom: raised bench for three judges in front of an oak wall, witness stand, jury box, two tables for counsel, the bar, four rows of pews."""
    x0, z0, x1, z1 = R.net.bounds
    W, D, m, y, B = x1 - x0, z1 - z0, R.mesh, R.y, R.B
    P = lambda u, v: V(x0 + u, z0 + v)
    mid = W / 2
    R.solid_box("wood_panel_oak", P(mid, 0.036), 0, 3.0, W - 0.02, 0.07, 0)
    for u in np.linspace(0.9, W - 0.9, 8):
        m.box(OAK, *P(u, 0.1), y, y + 3.0, 0.12, 0.06, 0, "tb")
    m.box(OAK, *P(mid, 0.1), y + 3.0, y + 3.12, W - 0.02, 0.2, 0)
    m.box("wood_panel_walnut", *P(mid, 0.1), y + 0.34, y + 2.9, 2.6, 0.075, 0)
    scales(R, P(mid, 0.14), (1, 0), 2.25, 1.15)
    # the bench
    K.prism(B, R.key, rect(*P(mid - 3.1, 0.07), *P(mid + 3.1, 2.55)), y, y + 0.34, "wood_panel_oak", "int_carpet_burgundy")
    line = [P(mid - 2.75, 1.45), P(mid - 2.0, 2.05), P(mid + 2.0, 2.05), P(mid + 2.75, 1.45)]
    K.counter(B, R.key, line, y + 0.34, 0.6, 1.02, "wood_panel_oak", OAK)
    R.take_poly(K.path(line, 0.7), 1.4, 0.35)
    for u in (-1.5, 0, 1.5):
        R.put("chair_task_red", P(mid + u, 1.2), math.pi, y=0.34, doors=False)
        m.box("plastic_black", *P(mid + u, 1.98), y + 1.36, y + 1.40, 0.62, 0.05, 0)
    for s, k in ((-1, "fabric_navy"), (1, "fabric_red")):
        c = P(mid + s * 3.55, 0.45)
        m.tube("brass", (c[0], y, c[1]), (c[0], y + 2.45, c[1]), 0.018, 8)
        m.cylinder("brass", *c, y, y + 0.05, 0.16, 14)
        m.disc("brass", c[0], y + 0.05, c[1], 0.16, 14)
        upright(R, c + (0.0, 0.02), (1, 0), Polygon([(0.02, 2.38), (0.34, 2.18), (0.42, 1.5), (0.3, 0.95), (0.16, 1.02), (0.02, 1.4)]), 0.04, k)
        R.reserve(c, 0.5, 0.4, 0)
    # witness stand
    c = P(mid + 4.35, 2.75)
    K.prism(B, R.key, rect(c[0] - 0.7, c[1] - 0.7, c[0] + 0.7, c[1] + 0.7), y, y + 0.17, "wood_panel_oak", "int_carpet_burgundy")
    for o, w, d in (((0, 0.66), 1.4, 0.07), ((-0.665, 0.1), 0.07, 1.04), ((0.665, 0.1), 0.07, 1.04)):
        q = c + o
        R.solid_box("wood_panel_oak", q, 0.0, 0.98, w, d, 0, skip="b")
        m.box(OAK, *q, y + 0.98, y + 1.02, w + 0.06, d + 0.06, 0)
    R.put("chair_task", c + (0, -0.05), math.pi, y=0.17, check=False)
    # jury box along the west wall
    K.prism(B, R.key, rect(*P(0, 3.3), *P(1.12, 7.75)), y, y + 0.2, OAK, "int_carpet_burgundy")
    for u, h in ((0.5, 0.2), (1.62, 0.0)):
        for i in range(6):
            R.put("chair_lecture", P(u, 3.72 + i * 0.7), math.pi / 2, y=h, pad=-0.02)
    R.solid_box("wood_panel_oak", P(2.55, 5.5), 0, 0.82, 0.08, 4.5, 0)
    m.box(OAK, *P(2.55, 5.5), y + 0.82, y + 0.86, 0.16, 4.56, 0)
    # floor of the court
    K.table(R, P(mid - 0.7, 3.55), 0, 1.5, 0.62, 0.74, OAK, "metal_black")
    R.put("chair_task", P(mid - 0.7, 2.95), math.pi, pad=-0.05)
    R.put("podium", P(mid + 0.75, 5.35), 0)
    for u in (4.6, 8.7):
        if K.table(R, P(u, 7.2), 0, 2.2, 0.85, 0.74, OAK, "metal_black"):
            for o in (-0.65, 0.15):
                R.put("chair_task", P(u + o, 7.95), R.rnd.uniform(-0.2, 0.2), pad=-0.04)
            m.box("paper_white", *P(u - 0.5, 7.2), y + 0.741, y + 0.746, 0.22, 0.3, 0.1, "b")
            m.box("wood_dark", *P(u + 0.6, 7.15), y + 0.741, y + 0.8, 0.24, 0.32, -0.12, "b")
    # the bar and the public behind it
    v = 9.0
    for a, b in ((0, mid - 0.8), (mid + 0.8, W)):
        R.solid_box("wood_panel_oak", P((a + b) / 2, v), 0, 0.84, b - a - 0.01, 0.08, 0)
        m.box(OAK, *P((a + b) / 2, v), y + 0.84, y + 0.89, b - a - 0.01, 0.16, 0)
    for u in (mid - 0.8, mid + 0.8):
        R.solid_box(OAK, P(u, v), 0, 1.0, 0.14, 0.14, 0, mark=False)
    v += 1.0
    while v < D - 1.5:
        for s in (-1, 1):
            pew(R, P(mid + s * (mid + 0.1) / 2, v), 0, mid - 1.6)
        v += 1.02
    for e in (edge(R, (-1, 0), ("wall",)), edge(R, (1, 0), ("wall",))):
        for s in (3.0, 6.0, 9.2):
            t = s + (z0 - min(e.p[1], e.q[1])) if e.d[1] > 0 else max(e.p[1], e.q[1]) - z0 - s
            if 0.4 < t < e.L - 0.4 and any(a < t - 0.2 and t + 0.2 < b for a, b in e.free(1.6, 2.3, 0.05)):
                c = e.at(t, 0.06)
                m.box("int_glow_amber", *c, y + 1.8, y + 2.1, 0.12, 0.1, e.yaw)
                R.take(obb(*c, 0.15, 0.1, e.yaw, 1.7, 2.2))
                B.light(c[0], y + 1.95, c[1], R.key, 0.8, 4.0, (1.0, 0.75, 0.45), (0.1, 0.1), kind=0)
    R.on_wall("screen_tv", [edge(R, (-1, 0), ("wall",))], near=P(W, 5.0), jitter=False)
    R.clear(P(mid, D - 0.8), 2.4, 1.5)


def dockser(B, fl, L):
    halls(fl, base=OAK)
    if fl.level == 1:
        renumber(fl, Legal_Clinics="140")
        letters(fl, {"Legal Clinics": ("LEGAL CLINICS", BURGUNDY)})
        dress(fl, "Dockser Hall Lobby", wall="drywall_white", accent=(BURGUNDY, yaw_of(V(0, -1))), base=OAK, furnish=name_on_wall("SCHOOL OF LAW", "int_text_white", 0.3, 2.55, at=(27.0, 29.8)))
        s = first(fl, "Moot Courtroom")
        fl.door(s, way(fl, 15.7, 31.0), V(15.7, 29.9), w=2.0)
        fl.door(s, way(fl, 22.5, 20.1), V(21.4, 20.1))                       # between the witness stand and the tables of counsel
        fl.door(s, way(fl, 9.0, 23.9), V(10.1, 23.9))                        # between the jury box and the bar
    if fl.level == 2:
        for n, k in (("220", "n"), ("230", "s"), ("250", "n"), ("240", "s")):
            front_doors(first(fl, n), k)
    if fl.level == 3:
        s = first(fl, "Center for Law, Equity and Race")
        if s is not None:
            s.accent, s.wall = (BURGUNDY, yaw_of(V(1, 0))), "drywall_white"
            s.furnish = name_on_wall("CENTER FOR LAW, EQUITY AND RACE", "int_text_white", 0.27, 2.25, F.reception, (7.83, 20.6))


def law_room(num, x, z, w, side, **kw):
    return S("lecture", 110, 8, 14, name="Tiered Classroom", num=num, at=(x, z), w=w, wall="drywall_white", accent=("wood_panel_oak", {"n": math.pi, "s": 0.0}[side]), ceil_h=3.45, base=OAK,
             furnish=tiered(side, **kw), loot=0.6)


# ---------------------------------------------------------------- Ell Hall

def orientation(R):
    """Reception of the orientation office under a wooden ceiling, the offices behind glass."""
    help_desk("WELCOME, NEW HUSKIES", "int_wood_birch", WHITE, "int_text_accent", "grey", 3.0, "drywall_red", False)(R)
    R.on_wall("screen_tv", n=1)
    R.on_wall("banner", n=2)


def frost(R):
    """Meeting lounge in the corner of the building: ring of white tables, red and light chairs, a ceiling of light wood slats."""
    c = V(*R.net.centroid.coords[0])
    K.baffles(R, shrink(R.net, 0.05), R.y + 2.86, 0.14, 0.2, 0 if R.W > R.D else math.degrees(math.atan2(R.d[1], R.d[0])), "int_wood_birch", 0.05)
    hollow_table(R, c, min(R.W, 9.0) - 3.4, min(R.D, 10.4) - 3.0, WHITE, ("chair_shell", "chair_cafe_wood", "chair_shell"), 0.75, 0.82)
    e = F.board_wall(R)
    if e:
        R.stand(e[0], "screen_tv", (e[1] + e[2]) / 2)
    R.on_wall("shelf_low", n=2, low=True)
    R.on_wall("planter_tall_a", n=2)
    F.bins(R, R.door_point())


def frost_light(R):
    for i in range(3):
        for j in range(4):
            p = R.uv(R.u0 + R.W * (i + 0.5) / 3, R.v0 + R.D * (j + 0.5) / 4) if R.W < R.D else R.uv(R.u0 + R.W * (j + 0.5) / 4, R.v0 + R.D * (i + 0.5) / 3)
            R.mesh.disc("int_glow_white", p[0], R.y + 2.855, p[1], 0.09, 12, False)
            R.B.light(p[0], R.y + 2.82, p[1], R.key, 3.4, 7.0, (1.0, 0.9, 0.78), (0.16, 0.16))


def foyer(R):
    """Foyer of the auditorium: oak walls, dark red carpet, name beside the doors, posters of our own productions, a ticket desk."""
    e = min((e for e in R.E if e.n @ V(0, -1) > 0.8), key=lambda e: -max(e.p[1], e.q[1]), default=None)
    if e is not None:
        r = V(e.n[1], -e.n[0])
        R.B.sign(R.mesh, "AUDITORIUM", V(18.1, e.p[1] - 0.012), r, R.y + 2.42, 0.26, "int_text_white")   # beside the doors: the exit sign hangs over them
    p = V(16.7, 17.6)
    if R.put_box(p, 1.9, 0.8, math.pi / 2, 1.05):
        K.counter(R.B, R.key, [p - (0, 0.9), p + (0, 0.9)], R.y, 0.6, 1.05, "wood_panel_walnut", "int_marble_black")
        R.B.sign(R.mesh, "TICKETS", p + (0.304, 0), (0, -1), R.y + 0.72, 0.13, "int_text_white")
        screen_on_desk(R, p, -math.pi / 2, 1.05)
        R.put("chair_task", p - (0.8, 0), math.pi / 2, pad=-0.05)
    n = 0
    for e in R.walls(2.6):
        for a, b in e.free(0, 0.7, 0.35, low=True):
            if b - a > 2.3 and n < 3:
                bench(R, e.at((a + b) / 2, 0.3), e.yaw, 2.0, "int_fabric_charcoal", "wood_panel_walnut")
                n += 1
    F.posters(R, 6)
    R.on_wall("plant_pot", n=2, low=True)
    F.bins(R)


GLASSY = ("int_wall_ice", "int_wall_mint", "int_wall_sky", "int_wall_ice", "int_wall_teal", "drywall_white")


def sacred(R):
    """The Sacred Space: hall without a view, walls of leaning glass in white, aqua and blue with light behind, three hanging domes, rugs and low benches."""
    x0, z0, x1, z1 = R.net.bounds
    m, y, B, cz = R.mesh, R.y, R.B, (z0 + z1) / 2
    lean = math.tan(math.radians(3)) * 2.6
    n = 0
    for e in R.walls(1.0):
        for a, b in ([(0.06, e.L - 0.06)] if e.kind == "outer" else e.free(0.2, 2.9, 0.12)):
            if b - a < 0.7:
                continue
            k = max(1, round((b - a) / 1.45))
            w = (b - a) / k
            low, top = 0.46, 0.46 - lean
            at = lambda s, o, h: (*[float(v) for v in e.at(s, o)][:1], y + h, float(e.at(s, o)[1]))
            r = V(e.n[1], -e.n[0])
            # plinth, the light behind the glass, the head
            c = e.at((a + b) / 2, 0.27)
            m.box("int_wood_birch", c[0], c[1], y, y + 0.3, b - a, 0.52, e.yaw, "b")
            c = e.at((a + b) / 2, 0.05)
            m.box("drywall_white", c[0], c[1], y + 0.3, y + 3.2, b - a, 0.06, e.yaw, "tb")
            c = e.at((a + b) / 2, 0.16)
            m.box("int_glow_white", c[0], c[1], y + 0.31, y + 0.325, b - a - 0.1, 0.05, e.yaw, "b")
            c = e.at((a + b) / 2, 0.21)
            m.box("int_wood_birch", c[0], c[1], y + 2.9, y + 3.2, b - a, 0.42, e.yaw)
            for i in range(k):
                s, j = a + w * i + 0.05, 0
                while s < a + w * (i + 1) - 0.06:
                    v = min(s + R.rnd.choice((0.16, 0.24, 0.32)), a + w * (i + 1) - 0.05)
                    q = [at(s, low, 0.3), at(v, low, 0.3), at(v, top, 2.9), at(s, top, 2.9)]
                    nr = (float(e.n[0]), math.sin(math.radians(3)), float(e.n[1]))
                    m.facing(GLASSY[(i * 2 + j) % len(GLASSY)] if (i + j) % 3 else "glass_frosted", *q, nr, ((0, 1), (v - s, 1), (v - s, 0), (0, 0)))
                    s, j = v, j + 1
                for h in (0.95, 1.6, 2.25):                 # joints of the layers
                    o = low + (top - low) * (h - 0.3) / 2.6 + 0.004
                    m.beam("metal_brushed", at(a + w * i + 0.05, o, h), at(a + w * (i + 1) - 0.05, o, h), 0.012, 0.02)
                if n % 2 == 0:
                    c = e.at(a + w * (i + 0.5), 1.0)
                    B.light(c[0], y + 0.5, c[1], R.key, 1.5, 5.0, (0.82, 0.95, 1.0), (0.9, 0.1), kind=0)
                n += 1
            for i in range(k + 1):
                s = a + w * i
                m.beam("int_wood_birch", at(s, low + 0.02, 0.3), at(s, top + 0.02, 2.9), 0.055, 0.2, "e")
            c = e.at((a + b) / 2, 0.25)
            B.col.box(c[0], c[1], y, y + 3.2, b - a, 0.5, e.yaw, TAG["glass"])
            R.take((c[0], c[1], (b - a) / 2, 0.26, math.cos(e.yaw), math.sin(e.yaw), 0, 3.2, math.hypot((b - a) / 2, 0.26)))
    for i, x in enumerate((x0 + 2.9, (x0 + x1) / 2, x1 - 2.9)):
        dome(R, (x, cz), 1.75, y + 2.72, 0.55)
    # altar, lectern and cabinet in birch
    R.solid_box("int_wood_birch", V(x0 + 1.75, cz), 0, 0.94, 0.62, 1.7, 0)
    m.box("int_wood_white", x0 + 1.75, cz, y + 0.94, y + 0.99, 0.72, 1.82, 0)
    R.solid_box("int_wood_birch", V(x0 + 2.6, cz + 2.0), 0, 1.08, 0.42, 0.5, 0)
    m.box("int_wood_white", x0 + 2.6, cz + 2.0, y + 1.08, y + 1.12, 0.52, 0.6, 0)
    R.solid_box("int_wood_birch", V(x1 - 1.15, cz), 0, 1.25, 0.5, 2.2, 0)
    for i in range(4):
        m.box("metal_brushed", x1 - 1.405, cz - 0.825 + i * 0.55, y + 0.85, y + 0.88, 0.02, 0.14, 0)
    for j, x in enumerate(np.arange(x0 + 4.4, x1 - 2.6, 1.25)):
        for s in (-1, 1):
            if (j + (s > 0)) % 3 != 2:
                bench(R, V(x, cz + s * 1.75), math.pi / 2, 1.7, "int_fabric_plum", "int_wood_birch", 0.44, 0.42)
    for i in range(16):
        p = V(R.rnd.uniform(x0 + 3.4, x1 - 2.0), cz + R.rnd.choice((-1, 1)) * R.rnd.uniform(0.1, 2.9))
        if R.put_box(p, 0.56, 0.56, 0, 0.15):
            k = ("int_fabric_plum", "int_fabric_teal", "int_fabric_lilac")[i % 3]
            K.prism(B, R.key, K.disc(p[0], p[1], 0.29, 14), y, y + 0.1, k, k, collide=False)


def dome(R, c, r, y, h, mat="metal_brushed", inside="brass", n=28, k=5):
    """Shallow shell of bent metal on thin rods."""
    m, top = R.mesh, R.s.top
    A = np.linspace(0, 2 * math.pi, n + 1)
    T = np.linspace(0, 1, k + 1)
    pt = lambda a, t, o=0.0: (c[0] + math.cos(a) * r * math.cos(t * math.pi / 2) ** 0.8, y + h * math.sin(t * math.pi / 2) + o, c[1] + math.sin(a) * r * math.cos(t * math.pi / 2) ** 0.8)
    for sg, o, mt in ((1, 0.02, mat), (-1, 0.0, inside)):
        pos, nr, idx = [], [], []
        for j in range(k + 1):
            for a in A:
                pos.append(pt(a, T[j] if j < k else 0.999, o))
                v = V(math.cos(a) * math.cos(T[j] * math.pi / 2) * h, r * math.sin(T[j] * math.pi / 2) + 0.02, math.sin(a) * math.cos(T[j] * math.pi / 2) * h)
                nr.append(v / np.linalg.norm(v) * sg)
        for j in range(k):
            for i in range(n):
                p = j * (n + 1) + i
                idx += [(p, p + 1, p + n + 2), (p, p + n + 2, p + n + 1)]
        m.tris(mt, pos, nr, [(i / n * 6, j / k * 1.5) for j in range(k + 1) for i in range(n + 1)], m._wind(pos, nr, idx))
    m.cylinder(mat, c[0], c[1], y - 0.03, y + 0.02, r, n)
    m.cylinder(mat, c[0], c[1], y - 0.03, y + 0.02, r - 0.03, n, inside=True)
    m.disc(mat, c[0], y - 0.03, c[1], r, n, False, r - 0.03)
    for a in (0.6, 2.7, 4.8):
        q = pt(a, 0.35)
        m.tube("metal_brushed", (q[0], q[1], q[2]), (q[0], top, q[2]), 0.007, 4)
    R.B.light(c[0], y - 0.05, c[1], R.key, 5.0, 8.0, (1.0, 0.88, 0.7), (1.6, 1.6))


def antechamber(R):
    """Quiet room before the hall: shelves for shoes, a bench."""
    e = max(R.walls(1.2), key=lambda e: max([b - a for a, b in e.free(0, 1.2, 0.1)] or [0]), default=None)
    if e is not None:
        a, b = max(e.free(0, 1.2, 0.1), key=lambda x: x[1] - x[0], default=(0, 0))
        if b - a > 1.6:
            bench(R, e.at((a + b) / 2, 0.3), e.yaw, min(b - a - 0.3, 2.4), "int_fabric_plum", "int_wood_birch", 0.42)
    R.on_wall("shelf_low", n=2)
    R.on_wall("planter_tall_a", n=1)
    F.posters(R, 1)


def cushions(mat, n=12, rows=True):
    """Furnisher: quiet room with carpets and round cushions, shelves with books."""
    def furnish(R):
        a = math.atan2(R.d[1], R.d[0])
        for p, i, j in Z.cells(R, 1.35, 1.35, 0.9):
            if R.put_box(p, 0.6, 0.6, 0, 0.14):
                K.prism(R.B, R.key, K.disc(p[0], p[1], 0.3, 14), R.y, R.y + 0.13, mat[(i + j) % len(mat)], mat[(i + j) % len(mat)])
        R.on_wall("shelf_low", n=2)
        R.on_wall("planter_tall_a", n=2)
        F.posters(R, 1)
    return furnish


def purple_lounge(R):
    """Lounge with purple sofas in front of a sage wall."""
    for p, i, j in Z.cells(R, 4.2, 3.6, 0.3):
        a = math.atan2(R.d[1], R.d[0]) + (math.pi if j % 2 else 0)
        f, r = fwd(a), right(a)
        q = p - f * 0.95
        if R.put_box(q, 1.95, 0.82, a, 0.78):
            for (o, w, d, h0, h1) in ((0.06, 1.95, 0.7, 0.1, 0.43), (-0.31, 1.95, 0.2, 0.43, 0.78)):
                k = q + f * o
                R.mesh.box("int_fabric_plum", k[0], k[1], R.y + h0, R.y + h1, w, d, a)
            for s in (-0.9, 0.9):
                k = q + r * s
                R.mesh.box("int_fabric_plum", k[0], k[1], R.y + 0.1, R.y + 0.58, 0.16, 0.8, a)
            R.B.col.box(q[0], q[1], R.y, R.y + 0.45, 1.95, 0.82, a, TAG["fabric"])
        for s in (-1, 1):
            R.put("armchair_grey", p + f * 0.95 + r * s * 0.6, a + math.pi, pad=-0.02)
        R.put("table_cafe_wood", p + r * 0.1, a)
    F.kitchenette(R, 1)
    R.on_wall("shelf_low", n=2, low=True)
    R.on_wall("plant_pot", n=3, low=True)
    F.posters(R, 2)
    F.bins(R, R.door_point())


def flex(R):
    """Classroom of the renovated fourth floor: fluted teal panels round the boards, two screens, light wood tables, black and grey chairs."""
    w = F.board_wall(R)
    if w is None:
        return F.classroom(R)
    e, a, b, depth = w
    n = int((b - a) / 0.09)
    for i in range(n):
        c = e.at(a + (b - a) * (i + 0.5) / n, 0.016)
        R.mesh.box("int_wall_teal" if i % 2 else "int_wall_petrol", c[0], c[1], R.y + 0.12, R.y + 2.75, (b - a) / n, 0.03 if i % 2 else 0.018, e.yaw, "b")
    m = (a + b) / 2
    for s, k in ((0, "whiteboard_wall"), (-min(2.7, (b - a) / 2 - 1.1), "screen_projector_on"), (min(2.7, (b - a) / 2 - 1.1), "screen_projector_on")):
        if abs(s) > 1.9 or not s:
            c = e.at(m + s, 0.034)
            R.B.prop(k, c[0], c[1], e.yaw, R.y, R.key)
    R.put("podium", e.at(m + 1.6, 1.3), e.yaw)
    look = e.yaw + math.pi
    U = [float((c - e.p) @ e.d) for c in shapely.get_coordinates(R.net)]
    lo, hi = min(U) + 0.8, max(U) - 0.8
    nu = max(1, int((hi - lo + 0.4) / 2.5))
    for j in range(int((depth - 3.6) / 1.9) + 1):
        for i in range(nu):
            p = e.at(lo + (hi - lo) * (i + 0.5) / nu, 3.0 + j * 1.9)
            if K.table(R, p, look, 1.8, 0.62, 0.74, "int_wood_birch", "metal_black", pad=0.02):
                for s in (-0.45, 0.45):
                    R.put("chair_cafe_black" if (i + j) % 2 else "chair_task", p + e.n * 0.62 + e.d * s, look + R.rnd.uniform(-0.2, 0.2), pad=-0.04)
    R.on_wall("whiteboard_wall", [x for x in R.walls(2) if x is not e])
    R.on_wall("trash_bin", near=R.door_point())


def carrel_room(R):
    """Study desks with screens in two blocks, a way between them."""
    long_u = R.W > R.D
    for a, b in ((0.0, 0.5), (0.5, 1.0)):
        k = [R.uv(R.u0 + R.W * u, R.v0 + R.D * v) for u, v in (((a, 0), (b, 0), (b, 1), (a, 1)) if long_u else ((0, a), (0, b), (1, b), (1, a)))]
        q = R.sub(shrink(Polygon(k), 0.35, join_style="mitre"), math.degrees(math.atan2(*(R.n if long_u else R.d)[::-1])))
        if q is not None:
            Z.carrels(q, 1.3, 3.5, 0.55)
    R.on_wall("plant_pot", n=2, low=True)
    R.on_wall("printer", n=1)
    F.bins(R, R.door_point())


def ell(B, fl, L):
    letters(fl, {"Student Employment": ("STUDENT EMPLOYMENT", "drywall_red"), "Student Conduct": ("STUDENT CONDUCT", "int_wall_navy"), "Research Office": ("RESEARCH OFFICE", "drywall_red")})
    if fl.level == 1:
        import interior_generic
        interior_generic.ell_lobby(B, fl, L)
        lob = max((s for s in fl.spaces if s.type == "lobby" and s.name == "Ell Hall Lobby" and s.poly.centroid.y < 12), key=lambda s: s.poly.area, default=None)
        for s in fl.spaces:
            if s.name == "Ell Hall Lobby" and s is not lob:
                s.name = "Auditorium Foyer"
        for s in fl.find("Auditorium Foyer"):
            s.floor, s.wall, s.base, s.ceil_h, s.furnish, s.accent = "int_carpet_burgundy", "wood_panel_oak", None, 3.1, foyer, None
            s.opts.pop("statue", None)
        o = first(fl, "Orientation Office")
        if o is not None:
            x0, z0, x1, z1 = o.poly.bounds
            k = (x0 + x1) / 2
            for a, b in ((x0, k), (k, x1)):
                fl.add(rect(a, z0 - 1, b, z0 + 3.6), "office", "", style="glass", opts={"of": o})
            if lob is not None:
                fl.door(o, lob, V(x0, 8.6))
    if fl.level == 2:
        s = first(fl, "Sacred Space")
        x0, z0, x1, z1 = s.poly.bounds
        k = (x0 + x1) / 2
        A = [fl.add(rect(a, z1 - 2.9, b, z1), "gallery", n, wall="drywall_white", floor="int_carpet_charcoal", ceil_h=2.7, furnish=antechamber, opts={"one_door": True})
             for a, b, n in ((x0, k, "Antechamber"), (k, x1, "Antechamber"))]
        s = first(fl, "Sacred Space")
        for q, x in zip(A, (x0 + 1.8, x1 - 1.8)):
            fl.door(q, way(fl, q.poly.centroid.x, 13.4), V(q.poly.centroid.x, z1))
            fl.door(s, q, V(x, z1 - 2.9), w=1.4)
        c = V(k, (z0 + z1 - 2.9) / 2)
        for cx in (c[0] - 2.6, c[0] + 2.6):
            for w, d, t in ((4.6, 5.0, "int_carpet_burgundy"), (4.1, 4.5, "int_carpet_mustard"), (3.8, 4.2, "int_carpet_navy"), (3.0, 3.4, "int_carpet_sand"), (2.7, 3.1, "int_carpet_burgundy"), (1.7, 2.1, "int_carpet_teal"), (1.3, 1.7, "int_carpet_plum")):
                fl.inlays.append((rect(cx - w / 2, c[1] - d / 2, cx + w / 2, c[1] + d / 2), t))
        o = first(fl, "Center for Spirituality and Dialogue")
        if o is not None:
            x0, z0, x1, z1 = o.poly.bounds
            for i, (a, b, n) in enumerate(((x0, x0 + 3.6, ""), (x0 + 3.6, x0 + 7.2, ""), (x1 - 4.6, x1, "Dialogue Room"))):
                fl.add(rect(a, z0 - 1, b, z0 + 3.8), "conference" if n else "office", n, "206B" if n else "", style="glass", opts={"of": o})
        renumber(fl, Student_Conduct="204")
    if fl.level == 3:
        renumber(fl, Research_Office="307")
        renumber(fl, **{"All-Gender_Restroom": "309"})
    if fl.level == 4:
        r = sorted(fl.find("Flexible Classroom"), key=lambda s: s.poly.centroid.x)
        for a, b in zip(r, r[1:]):
            fl.door(a, b, V(b.poly.bounds[0], 7.8), w=4.2, h=2.45, style="open")


# ---------------------------------------------------------------- Richards Hall, the link to Hayden Hall

def dean_light(R):
    """The usual panels, but none where the oval ceiling hangs."""
    for i in range(3):
        for j in range(7):
            p = R.uv(R.u0 + R.W * (i + 0.5) / 3, R.v0 + R.D * (j + 0.5) / 7) if R.W < R.D else R.uv(R.u0 + R.W * (j + 0.5) / 7, R.v0 + R.D * (i + 0.5) / 3)
            if R.net.buffer(-0.4).contains(Point(p)) and ((p[0] - 25.1) / 2.75) ** 2 + ((p[1] - 30.2) / 4.1) ** 2 > 1:
                R.fixture(p, "panel", 0.0, 4.8)


def dean(R):
    """Office of the Dean: birch counter with a red end under an oval ceiling, orange wall behind it, red shell chairs, a nook of wood slats."""
    x0, z0, x1, z1 = R.net.bounds
    m, y, B = R.mesh, R.y, R.B
    c = V(24.95, 30.2)
    K.counter(B, R.key, [c - (0, 1.7), c + (0, 1.7)], y, 0.72, 1.06, "int_wood_birch", "int_wood_white")
    R.put_box(c, 3.5, 0.75, math.pi / 2, 1.06)
    R.solid_box("drywall_red", c + (0, 1.92), 0, 1.12, 0.84, 0.4, 0, mark=True)
    for s in (-0.8, 0.8):
        screen_on_desk(R, c + (-0.05, s), -math.pi / 2, 1.06)
        R.put("chair_task", c + (-0.85, s), math.pi / 2, pad=-0.04)
    # the wall behind it, with the name
    w = V(23.12, 30.2)
    B.sign(m, "OFFICE OF THE DEAN", w + (0.09, 0), (0, -1), y + 2.05, 0.24, "int_text_white")
    B.sign(m, "COLLEGE OF SCIENCE", w + (0.09, 0), (0, -1), y + 1.68, 0.17, "int_text_white")
    t = np.linspace(0, 2 * math.pi, 41)[:-1]
    oval = Polygon([(25.1 + 1.95 * math.cos(a), 30.2 + 3.3 * math.sin(a)) for a in t])
    K.prism(B, R.key, oval, y + 2.62, R.s.top, "drywall_white", "", "drywall_white", collide=False)
    for a in np.linspace(0, 2 * math.pi, 9)[:-1]:
        p = V(25.1 + 1.45 * math.cos(a), 30.2 + 2.7 * math.sin(a))
        m.disc("int_glow_white", p[0], y + 2.617, p[1], 0.08, 12, False)
        B.light(p[0], y + 2.58, p[1], R.key, 2.0, 6.0, WARM, (0.14, 0.14))
    # nook of slats with a bench at the south end, guests' chairs at the north end
    p, q = V(x1 - 0.1, z1 - 3.4), V(x1 - 2.9, z1 - 3.4)
    K.slats(B, R.key, p, q, y, y + 2.5, 0.13, 0.05, 0.09, "int_wood_birch")
    B.col.wall(p, q, y, y + 2.5, 0.1, TAG["wood"])
    R.reserve((p + q) / 2, 2.8, 0.16, 0, 2.5)
    e = edge(R, (0, -1), ("wall",), (x1 - 1.5, z1))
    if e is not None:
        bench(R, V(x1 - 1.5, z1 - 0.32), 0, 2.5, "drywall_red", "int_wood_birch", 0.55)
    for x, z, k in ((x1 - 1.4, z0 + 1.5, 0), (x1 - 1.4, z0 + 4.2, 1)):
        d = V(x, z)
        if K.table(R, d, 0, 0.8, 0.8, 0.45, "wood_panel_walnut", "metal_black", round_=True):
            for a in (0, 120, 240):
                o = V(math.cos(math.radians(a + 30)), math.sin(math.radians(a + 30)))
                R.put("chair_shell", d + o * 0.8, yaw_of(-o), pad=-0.04)
    R.on_wall("plant_pot", n=3, low=True)
    R.on_wall("shelf_low", n=2, low=True)
    R.on_wall("screen_tv", n=1)
    F.posters(R, 2)
    F.bins(R, V(x1 - 0.4, 33.0))


def truss(R, p, q, y, s=0.3, mat="metal_brushed"):
    """Square aluminium truss under the ceiling, with a line of light along its lower side."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    L = float(np.hypot(*(q - p)))
    d = (q - p) / L
    n, m = V(-d[1], d[0]) * s / 2, R.mesh
    P = lambda t, o, h: (p[0] + d[0] * t + n[0] * o, R.y + y + h, p[1] + d[1] * t + n[1] * o)
    for o in (-1, 1):
        for h in (0, s):
            m.tube(mat, P(0, o, h), P(L, o, h), 0.024, 6, True)
    k = max(2, round(L / 0.6))
    for i in range(k):
        a, b = L * i / k, L * (i + 1) / k
        for o in (-1, 1):
            m.tube(mat, P(a, o, 0 if i % 2 else s), P(b, o, s if i % 2 else 0), 0.011, 4)
        m.tube(mat, P(a, -1 if i % 2 else 1, 0), P(b, 1 if i % 2 else -1, 0), 0.011, 4)
    for t in (0.12, 0.5, 0.88):
        m.tube("metal_black", P(L * t, 0, s), (P(L * t, 0, 0)[0], R.s.top, P(L * t, 0, 0)[2]), 0.008, 4)
    c = (p + q) / 2
    th = math.atan2(d[1], d[0])
    m.box("light_panel", c[0], c[1], R.y + y - 0.035, R.y + y - 0.024, L - 0.4, 0.05, th, "t")
    for t in np.arange(1.2, L - 0.4, 2.6):
        R.B.light(*P(t, 0, -0.06), R.key, 5.0, 8.0, (0.95, 0.98, 1.0), (1.8, 0.08), yaw=th)


def robot_arm(R, p, yaw, mat="int_metal_orange", h=0.7):
    """Six-axis arm on a pedestal."""
    if not R.put_box(p, 0.7, 0.7, yaw, 1.6):
        return
    m, y, f, r = R.mesh, R.y, fwd(yaw), right(yaw)
    m.box("metal_black", p[0], p[1], y, y + h, 0.5, 0.5, yaw, "b")
    m.cylinder(mat, p[0], p[1], y + h, y + h + 0.16, 0.16, 16)
    m.disc(mat, p[0], y + h + 0.16, p[1], 0.16, 16)
    a = V(p[0], y + h + 0.2, p[1])
    b = a + (f[0] * -0.12, 0.62, f[1] * -0.12)
    c = b + (f[0] * 0.6, 0.12, f[1] * 0.6)
    e = c + (f[0] * 0.12, -0.24, f[1] * 0.12)
    for u, v, k, w in ((a, b, mat, 0.075), (b, c, mat, 0.06), (c, e, "metal_brushed", 0.035)):
        m.tube(k, u, v, w, 10, True)
    for u, w in ((a, 0.11), (b, 0.1), (c, 0.075)):
        m.tube("plastic_black", u - (r[0] * w, 0, r[1] * w), u + (r[0] * w, 0, r[1] * w), w, 12, True)
    for s in (-0.04, 0.04):
        g = e + (r[0] * s, -0.05, r[1] * s)
        m.box("metal_brushed", g[0], g[2], g[1] - 0.06, g[1] + 0.06, 0.02, 0.05, yaw)
    R.B.col.box(p[0], p[1], y, y + h + 0.4, 0.5, 0.5, yaw, TAG["metal"])


def rover(R, p, yaw, mat="int_metal_yellow"):
    """Small robot on four wheels with a mast."""
    if not R.put_box(p, 0.62, 0.8, yaw, 0.7):
        return
    m, y, f, r = R.mesh, R.y, fwd(yaw), right(yaw)
    m.box(mat, p[0], p[1], y + 0.16, y + 0.36, 0.42, 0.68, yaw)
    m.box("plastic_black", p[0], p[1], y + 0.36, y + 0.42, 0.36, 0.5, yaw, "b")
    for a in (-1, 1):
        for b in (-1, 1):
            c = np.asarray(p) + f * b * 0.23 + r * a * 0.26
            m.tube("rubber_black", (c[0] - r[0] * 0.05, y + 0.13, c[1] - r[1] * 0.05), (c[0] + r[0] * 0.05, y + 0.13, c[1] + r[1] * 0.05), 0.13, 12, True)
    c = np.asarray(p) - f * 0.16
    m.tube("metal_brushed", (c[0], y + 0.42, c[1]), (c[0], y + 0.66, c[1]), 0.018, 6)
    m.box("plastic_black", c[0], c[1], y + 0.66, y + 0.74, 0.2, 0.08, yaw)
    R.B.col.box(p[0], p[1], y, y + 0.42, 0.6, 0.7, yaw, TAG["metal"])


def robotics(R):
    """Robotics lab: white waffle ceiling, aluminium trusses with light, red lamps over butcher-block benches, birch panels, a test field for robots."""
    x0, z0, x1, z1 = R.net.bounds
    B, y, m = R.B, R.y, R.mesh
    K.waffle(B, R.key, shrink(R.net, 0.02), R.s.top, 1.5, 0.3, 0.2, "drywall_white")
    for z in np.linspace(z0 + 1.6, z1 - 1.6, 5):
        truss(R, (x0 + 0.3, z), (x1 - 0.3, z), 2.72)
    e = edge(R, (0, 1), ("wall",))
    if e is not None:
        panel(R, e, 0.3, e.L - 0.3, 0.1, 2.5, "int_wood_birch", 0.03)
        on_wall_text(R, e, "ROBOTICS LAB", 2.1, 0.24, "int_text_dark", off=0.045)
    # test field at the north end
    c = V((x0 + x1) / 2, z0 + 3.4)
    for a, b, w, d in ((0, -2.0, 6.0, 0.1), (0, 2.0, 6.0, 0.1), (-2.95, 0, 0.1, 3.0), (2.95, 0, 0.1, 3.0)):
        R.solid_box("int_wood_birch", c + (a, b), 0, 0.26, w, d, 0, mark=False)
    for i, (a, b) in enumerate(((-1.9, -1.0), (0.4, 0.9), (1.9, -0.7))):
        rover(R, c + (a, b), 0.7 + i * 2.1, ("int_metal_yellow", "drywall_red", "int_metal_teal")[i])
    for a, b, w, d, h in ((-0.6, -0.9, 0.5, 0.5, 0.3), (1.0, 0.0, 0.35, 0.9, 0.45), (-2.2, 1.1, 0.4, 0.4, 0.4)):
        R.solid_box("plastic_white", c + (a, b), 0, h, w, d, 0.2)
    for x in (x0 + 2.4, (x0 + x1) / 2 + 0.6, x1 - 2.0):
        for z in np.arange(z0 + 7.6, z1 - 3.4, 3.1):
            if R.put("workbench", V(x, z), 0) and R.put("workbench", V(x, z + 0.84), math.pi):
                for s in (-0.4, 0.45):
                    R.put("stool_lab", V(x + s, z - 0.72), 0, pad=-0.05)
                    R.put("stool_lab", V(x - s, z + 1.56), 0, pad=-0.05)
                K.hang(B, R.key, x, z + 0.42, R.s.top, y + 2.05, 0.21, 0.2, 5.0, 6.0, "drywall_red", WARM)
    for i, x in enumerate((x0 + 1.6, x0 + 4.4, x1 - 2.4)):
        robot_arm(R, V(x, z1 - 1.35), (0.3, -0.5, 0.9)[i], ("int_metal_orange", "int_metal_yellow", "int_metal_orange")[i])
    w = R.walls(1.2)
    R.on_wall("shelf_lab", w, n=6)
    R.on_wall("printer_3d", w, n=3)
    R.on_wall("server_rack", w, n=1)
    R.on_wall("whiteboard_wall_notes", w, n=2)
    R.on_wall("extinguisher", w, near=R.door_point())
    F.bins(R, R.door_point())


def capstone(R):
    """Large workshop under a dark open ceiling: benches in rows, printers and shelves along the walls."""
    for p, i, j in Z.cells(R, 3.4, 3.0, 1.4):
        a = math.atan2(R.d[1], R.d[0])
        f = fwd(a)
        if R.put("workbench", p - f * 0.42, a, pad=0.02) and R.put("workbench", p + f * 0.42, a + math.pi):
            for s in (-0.42, 0.42):
                R.put("stool_lab", p + right(a) * s - f * 1.12, 0, pad=-0.05)
                R.put("stool_lab", p + right(a) * s + f * 1.12, 0, pad=-0.05)
    robot_arm(R, R.far_corner() * 0.0 + V(*R.net.centroid.coords[0]), 0.4)
    w = R.walls(1.2)
    for n, k in (("shelf_lab", 5), ("printer_3d", 3), ("shelf_low", 2), ("whiteboard_wall_notes", 3), ("extinguisher", 1)):
        R.on_wall(n, w, n=k, low=n == "shelf_low")
    F.bins(R, R.door_point())


def richards(B, fl, L):
    if fl.level == 1:
        s = dress(fl, "Richards Hall Lobby", floor="int_tile_cream", wall=CHERRY, base="int_marble_black", furnish=name_on_wall("RICHARDS HALL", "int_text_white"))
        if s is not None:
            x0, z0, x1, z1 = s.poly.bounds
            for x in (x0 + 0.9, x1 - 0.9):
                fl.inlays.append((rect(x - 0.15, z0, x + 0.15, z1), "int_marble_black"))
            for z in np.arange(z0 + 1.4, z1 - 0.5, 3.25):
                fl.inlays.append((rect(x0, z - 0.15, x1, z + 0.15), "int_marble_black"))
        d = first(fl, "Office of the Dean")
        d.opts["loop"] = False
        x0, z0, x1, z1 = shapely.intersection(d.poly, rect(17.0, 0, 21.0, 42.3)).bounds
        n = 5
        for i in range(n):
            a, b = z0 + (z1 - z0) * i / n, z0 + (z1 - z0) * (i + 1) / n
            fl.add(rect(x0 - 1, a, 21.7, b), "conference" if i == n - 1 else "office", "Dean's Conference Room" if i == n - 1 else "", style="glass", opts={"of": d})
        fl.door(d, way(fl, 29.3, 30.2), V(28.2, 30.2), w=2.0)
        fl.extra.append((V(23.12, 28.2), V(23.12, 32.2), 0.15, 2.55, "int_wall_orange"))
    if fl.level == 4:
        halls(fl, floor="concrete_polished")
        for i, z in enumerate(np.arange(20.4, 40.0, 1.3)):
            fl.inlays.append((Polygon([(28.75, z + 0.55), (29.3, z), (29.85, z + 0.55), (29.85, z + 0.85), (29.3, z + 0.3), (28.75, z + 0.85)]), "int_floor_yellow"))
        for x in (28.45, 30.1):
            fl.inlays.append((rect(x - 0.06, 20.0, x + 0.06, 40.4), "int_floor_grey"))


def link_cafe(R):
    """Coffee counter in the passage between the two halls, high seats at the glass, a few tables."""
    x0, z0, x1, z1 = R.net.bounds
    E.station(R, (31.6, z1 - 2.05), (26.0, z1 - 2.05), "SLIDE RULE COFFEE", front="int_wall_orange", sign="int_wall_charcoal", top="marble_light", kind="bread", menu=COFFEES, titles=("COFFEE", "COLD DRINKS", "TEA"), back=2.03,
              fascia_y=2.4, hoods=0, gear=("coffee", "drink", "coffee"), rail=False)
    e = edge(R, (-1, 0), ("outer",))
    if e is not None:
        for a, b in e.free(0, 0.9, 0.3, low=True):
            if b - a > 1.6:
                Z.bar(R, (e.at(b, 0.29), e.at(a, 0.29)), side=-1, stool="stool_bar")
    for x, z in ((27.2, 2.4), (29.6, 2.0), (28.4, 4.6)):
        F.round_table(R, V(x, z), "table_cafe", "chair_cafe_white", 3)
    R.on_wall("plant_pot", n=2, low=True)
    F.bins(R, V(26, 7))
    F.posters(R, 3)
    R.containers(3, 1)


def link_hall(R):
    """Passage with lockers, boards with student work and benches."""
    F.corridor(R)
    for x, a, b in R.spots(2.2, 0, 0.8, 0.3, R.walls(2.4), True)[:3]:
        bench(R, x.at((a + b) / 2, 0.27), x.yaw, 1.8, "int_fabric_orange", OAK)
    R.on_wall("whiteboard_wall_notes", n=1)


# ---------------------------------------------------------------- Hayden Hall

def slanted(mat):
    """Furnisher: classroom with a field of colour that runs slanting across the walls, light tables that fold, grey chairs."""
    def furnish(R):
        w = F.board_wall(R)
        if w is None:
            return F.classroom(R)
        e, a, b, depth = w
        for x in R.walls(2.0):
            h = min(R.h, 2.8)
            r = V(x.n[1], -x.n[0])
            s0 = x.at(x.L / 2, 0.006) - r * x.L / 2
            g = Polygon([(x.L * 0.12, 0.13), (x.L * 0.44, 0.13), (min(x.L * 0.44 + 1.5, x.L - 0.05), h - 0.03), (min(x.L * 0.12 + 1.5, x.L - 0.1), h - 0.03)])
            for q in x.holes:                                    # not across doors and windows
                k = (q[0], q[1]) if abs((x.at(0) - s0) @ r) < abs((x.at(x.L) - s0) @ r) else (x.L - q[1], x.L - q[0])
                g = shapely.difference(g, rect(k[0] - 0.12, q[2] - 0.12, k[1] + 0.12, q[3] + 0.12), grid_size=1e-3)
            upright(R, s0, r, g, 0.0, mat)
        m = F.front(R, e, a, b)
        look = e.yaw + math.pi
        U = [float((c - e.p) @ e.d) for c in shapely.get_coordinates(R.net)]
        lo, hi = min(U) + 1.0, max(U) - 1.0
        k = max(1, int((hi - lo + 1.2) / 4.5))                   # pairs of tables, ways between them
        cols = [lo + (hi - lo) * (g + 0.5) / k + o for g in range(k) for o in ((-0.82, 0.82) if hi - lo > 3.3 else (0.0,))]
        for j in range(int((depth - 3.7) / 1.7) + 1):
            for i, u in enumerate(cols):
                p = e.at(u, 2.9 + j * 1.7)
                if K.table(R, p, look, 1.6, 0.6, 0.74, "int_wood_birch", "metal_brushed", pad=0.02):
                    for s in (-0.4, 0.4):
                        R.put("chair_cafe_black" if (i + j) % 3 else "chair_shell_white", p + e.n * 0.6 + e.d * s, look + R.rnd.uniform(-0.2, 0.2), pad=-0.04)
        R.on_wall("trash_bin", near=R.door_point())
    return furnish


def electronics(R):
    """Electrical engineering lab behind glass: benches with instruments under trays of cable, exposed slab above."""
    a = math.atan2(R.d[1], R.d[0])
    f, r, m, y = fwd(a), right(a), R.mesh, R.y
    for p, i, j in Z.cells(R, 2.9, 3.0, 1.3):
        if not K.table(R, p, a, 2.5, 1.5, 0.92, "int_wood_white", "metal_black", pad=0.02):
            continue
        m.box("int_wall_blue", p[0], p[1], y + 0.92, y + 1.22, 2.3, 0.05, a, "b")
        for s in (-1, 1):
            for o in (-0.72, 0.62):
                q = p + f * s * 0.42 + r * o
                R.B.prop("lab_equipment", q[0] - f[0] * s * 0.12, q[1] - f[1] * s * 0.12, a + (0 if s > 0 else math.pi), y + 0.92 - 0.0, R.key, sx=0.55, sy=0.32, sz=0.55)
            screen_on_desk(R, p + f * s * 0.32 + r * 0.0, a + (0 if s > 0 else math.pi), 0.92)
            for o in (-0.6, 0.6):
                R.put("stool_lab", p + f * s * 1.08 + r * o, 0, pad=-0.05)
    L = R.W - 0.6
    for v in (R.v0 + R.D * 0.33, R.v0 + R.D * 0.67):
        c = R.uv((R.u0 + R.u1) / 2, v)
        for o in (-0.15, 0.15):
            k = c + R.n * o
            m.box("metal_galvanized", k[0], k[1], y + 2.95, y + 3.03, L, 0.02, a)
        m.box("metal_galvanized", c[0], c[1], y + 2.95, y + 2.965, L, 0.3, a)
        for k, mt in enumerate(("plastic_blue", "int_metal_orange", "plastic_black")):
            q = c + R.n * (k - 1) * 0.08
            m.tube(mt, (*(q - R.d * L / 2)[:1], y + 2.99, (q - R.d * L / 2)[1]), (*(q + R.d * L / 2)[:1], y + 2.99, (q + R.d * L / 2)[1]), 0.022, 5)
        for t in np.linspace(-0.45, 0.45, 5):
            q = c + R.d * L * t
            m.tube("metal_grey", (q[0], y + 3.0, q[1]), (q[0], R.s.top, q[1]), 0.008, 4)
    w = R.walls(1.2)
    for n, k in (("shelf_lab", 4), ("server_rack", 2), ("whiteboard_wall_notes", 3), ("printer_3d", 1), ("extinguisher", 1)):
        R.on_wall(n, w, n=k)
    F.bins(R, R.door_point())


def hayden_lobby(R):
    """Oak benches with plants between the ways from the doors to the corridor."""
    for z in (29.9, 33.65, 37.15, 41.2):
        bench(R, V(4.75, z), math.pi / 2, 1.9, "fabric_navy", OAK, 0.6)
    for z in (28.5, 42.6):
        R.put("plant_pot", V(4.75, z), 0.4)
    F.lobby(R)


def hayden(B, fl, L):
    if fl.level == 1:
        dress(fl, "Hayden Hall Lobby", accent=("int_wall_navy", yaw_of(V(0, -1))), light=dict(kind="globe", step=2.8, k=3.4, color=(1.0, 0.92, 0.8)),
              furnish=name_on_wall("HAYDEN HALL", "int_text_white", 0.34, 2.5, hayden_lobby, (4.4, 27.75)))
        for n, t in (("107", "int_carpet_green"), ("120", "int_carpet_mustard")):
            s = first(fl, n)
            if s is not None:
                x0, z0, x1, z1 = s.poly.bounds
                fl.inlays.append((Polygon([(x0, z0 + (z1 - z0) * 0.25), (x1, z0 + (z1 - z0) * 0.55), (x1, z0 + (z1 - z0) * 0.8), (x0, z0 + (z1 - z0) * 0.5)]), t))


# ---------------------------------------------------------------- law school: Knowles Center, Kariotis and Cargill

def book_walls(R, walls=None, shelf="shelf_books", w=0.9):
    """Shelves along every free stretch of wall."""
    for e in walls or R.walls(1.4):
        for a, b in e.free(0, 2.3, 0.15):
            n = int((b - a) / w)
            for i in range(n):
                R.stand(e, shelf, a + (b - a - n * w) / 2 + (i + 0.5) * w)


def reading_lamp(R, p, yaw, y=0.76):
    """Brass table lamp with a long green shade."""
    m, r, h = R.mesh, right(yaw), R.y + y
    m.cylinder("brass", p[0], p[1], h, h + 0.02, 0.075, 12)
    m.disc("brass", p[0], h + 0.02, p[1], 0.075, 12)
    m.tube("brass", (p[0], h + 0.02, p[1]), (p[0], h + 0.33, p[1]), 0.011, 6)
    a, b = np.asarray(p) - r * 0.17, np.asarray(p) + r * 0.17
    m.tube("int_wall_green", (a[0], h + 0.34, a[1]), (b[0], h + 0.34, b[1]), 0.06, 10, True)
    m.box("int_glow_amber", p[0], p[1], h + 0.272, h + 0.279, 0.3, 0.05, yaw)


def reading_room(R):
    """Reading room of the law library: walls of books, long oak tables with green lamps, wooden coffers above."""
    B, y = R.B, R.y
    K.waffle(B, R.key, shrink(R.net, 0.02), R.s.top, 2.6, 0.26, 0.14, OAK)
    a = math.atan2(R.d[1], R.d[0]) + (0 if R.W >= R.D else math.pi / 2)
    L, S_ = (R.W, R.D) if R.W >= R.D else (R.D, R.W)
    nu, nv = max(1, int((L - 1.6) / 5.6)), max(1, int((S_ - 1.9) / 2.45))
    for i in range(nu):
        for j in range(nv):
            u, v = 1.0 + (L - 2.0) * (i + 0.5) / nu, 1.1 + (S_ - 2.2) * (j + 0.5) / nv
            p = R.uv(R.u0 + u, R.v0 + v) if R.W >= R.D else R.uv(R.u0 + v, R.v0 + u)
            if not long_table(R, p, a, 4.2, 1.1):
                continue
            r, f = right(a), fwd(a)
            for t in (-1.55, -0.52, 0.52, 1.55):
                for s in (-1, 1):
                    R.put("chair_cafe_wood", p + r * t + f * s * 0.78, a + (math.pi if s > 0 else 0) + R.rnd.uniform(-0.15, 0.15), pad=-0.04)
            for t in (-1.04, 1.04):
                reading_lamp(R, p + r * t, a)
            B.light(p[0], y + 1.6, p[1], R.key, 1.6, 4.5, (1.0, 0.82, 0.55), (1.2, 0.1), yaw=a)
    book_walls(R)
    F.bins(R, R.door_point())


def reading_light(R):
    n, k = max(1, round(R.W / 2.6)), max(1, round(R.D / 2.6))
    for i in range(n):
        for j in range(k):
            if (i + j) % 2 == 0:
                p = R.uv(R.u0 + R.W * (i + 0.5) / n, R.v0 + R.D * (j + 0.5) / k)
                R.fixture(p, "globe", 0.0, 4.2, (1.0, 0.9, 0.74))


def library_strip(R):
    """Part of the law library along the windows: ranges in the middle, tables at the glass."""
    F.stacks(R)
    R.on_wall("printer", n=1)
    F.bins(R, R.door_point())


def knowles_lobby(R):
    """Entrance of the law school: name and scales on a dark red wall, a desk for visitors."""
    p = V(15.6, 24.4)
    if R.put_box(p, 2.8, 0.8, math.pi / 2, 1.06):
        K.counter(R.B, R.key, [p - (0, 1.35), p + (0, 1.35)], R.y, 0.7, 1.06, OAK, "int_marble_black")
        R.B.sign(R.mesh, "WELCOME", p - (0.354, 0), (0, 1), R.y + 0.72, 0.15, "int_text_dark")
        screen_on_desk(R, p + (0.05, 0.5), math.pi / 2, 1.06)
        R.put("chair_task", p + (0.85, 0.2), -math.pi / 2, pad=-0.05)
    name_on_wall("SCHOOL OF LAW", "int_text_white")(R)


def knowles(B, fl, L):
    halls(fl, base=OAK)
    if fl.level == 1:
        renumber(fl, Office_of_the_Dean="120")
        renumber(fl, **{"Co-op_and_Career_Development": "125"})
        dress(fl, "Knowles Center Lobby", accent=(BURGUNDY, "long"), base=OAK, furnish=knowles_lobby)
        fl.inlays += [(K.ring(11.6, 25.2, 1.75, 1.95), "int_marble_black"), (K.ring(11.6, 25.2, 1.62, 1.66), "brass")]
        letters(fl, {"Office of the Dean": ("OFFICE OF THE DEAN", BURGUNDY), "Co-op and Career Development": ("CO-OP AND CAREERS", BURGUNDY)})
    if fl.level == 2:
        letters(fl, {"Development and Alumni Relations": ("ALUMNI RELATIONS", BURGUNDY)})
        for s, n in zip(fl.find("All-Gender Restroom"), ("206A", "207A")):
            s.num = n
    if fl.level == 3:
        s = first(fl, "Law Library Reading Room")
        if s is not None:
            for w in (V(19.5, 21.6), V(19.5, 8.0)):
                fl.door(s, way(fl, *w), V(19.5, 19.4 if w[1] > 15 else 9.1), w=2.0)


def curved(R):
    """Classroom in the round corner of the house: desks on steps follow the curved outer wall, everybody looks at the inner corner."""
    c = V(14.8, 15.0)
    g = V(*R.net.centroid.coords[0]) - c
    r0 = float(R.net.distance(Point(c))) + 1.9
    look = math.degrees(math.atan2(g[1], g[0]))
    e = min((e for e in R.E if e.kind == "wall" and e.L > 1.6), key=lambda e: np.hypot(*(e.at(e.L / 2) - c)), default=None)
    if e is not None:
        f = max(e.free(0.8, 2.0, 0.15), key=lambda x: x[1] - x[0], default=None)
        if f and f[1] - f[0] > 1.5:
            s = f[0] + 0.85 if np.hypot(*(e.at(f[0]) - c)) < np.hypot(*(e.at(f[1]) - c)) else f[1] - 0.85
            R.stand(e, "screen_tv", s)
    k = g / np.hypot(*g)
    R.put("podium", c + k * (r0 - 0.95) + V(-k[1], k[0]) * 0.9, yaw_of(k), pad=0.0)
    horseshoe(R, c, look, r0, 5, pitch=1.3, rise=0.15, side=0.12, aisle=1.2, half=70.0)
    R.on_wall("trash_bin", near=R.door_point())


def kariotis(B, fl, L):
    halls(fl, floor="carpet_grey", base=OAK)
    if fl.level == 1:
        dress(fl, "Kariotis Hall Lobby", accent=("wood_panel_oak", "long"), base=OAK, furnish=name_on_wall("KARIOTIS HALL", "int_text_dark", 0.24))
    for s in fl.find("Tiered Classroom"):
        x0, z0, x1, z1 = s.poly.bounds
        s.opts["door_zone"] = rect(x1 - 2.4, z1 - 1.0, x1 + 1, z1 + 1) if x1 < 14 else rect(x0 - 1, z1 - 3.2, x0 + 3.0, z1 + 1)


def cargill_lobby(R):
    """Slate floor, doors of dark bronze, the way down to the law school's inner rooms."""
    name_on_wall("CARGILL HALL", "int_text_dark", 0.26)(R)
    for e in R.walls(3.0):
        for a, b in e.free(0, 0.6, 0.3, low=True)[:1]:
            if b - a > 2.2:
                bench(R, e.at((a + b) / 2, 0.28), e.yaw, 2.0, "int_fabric_burgundy", OAK)
    for p, n, w, e in R.doors:                                  # the ceiling hides a band of the facade and leaves no room for the sign over the door
        if e.kind == "outer":
            q = p + e.d * (w / 2 + 0.36) + n * 0.03
            R.B.prop("sign_exit_wall", q[0], q[1], e.yaw, R.y - 0.16, R.key)
            break


def locker_hall(R):
    F.corridor(R)
    Z.lockers(R, None, 10, 3)


def cargill(B, fl, L):
    halls(fl, base=OAK)
    for s in fl.spaces:
        if s.type == "corridor" and s.poly.area > 30:
            s.furnish = locker_hall
    dress(fl, "Cargill Hall Lobby", floor="int_slate_tile", wall="drywall_white", accent=("wood_panel_oak", "long"), base=OAK, ceil_h=2.55, furnish=cargill_lobby)
    front_doors(first(fl, "Tiered Law Classroom"), "n")
    s = first(fl, "Lounge")
    if s is not None:
        s.name, s.num = "Law Student Lounge", "088"


# ---------------------------------------------------------------- the small houses of the humanities, the life sciences and chemistry

def languages(R):
    """World Languages Center: greetings in many languages on coloured plates, round tables with bright chairs, a shelf of dictionaries."""
    words = (("HELLO", "int_wall_navy"), ("HOLA", "int_wall_orange"), ("BONJOUR", "int_wall_teal"), ("CIAO", "int_wall_green"), ("HALLO", "int_wall_purple"), ("NI HAO", "drywall_red"), ("SALAAM", "int_wall_petrol"),
             ("OLA", "int_wall_mustard"), ("MERHABA", "int_wall_blue"), ("ANNYEONG", "int_wall_coral"), ("SHALOM", "int_wall_slate"), ("KONNICHIWA", "int_wall_red"))
    n = 0
    for e in sorted((e for e in R.E if e.kind == "wall" and e.L > 2.5), key=lambda e: -e.L)[:3]:
        for a, b in e.free(1.5, 2.62, 0.15):
            for row, (y, h) in enumerate(((2.4, 0.17), (2.03, 0.14), (1.68, 0.16))):
                s = a + 0.1 + 0.3 * (row % 2)
                while n < 44:
                    t, mat = words[n % len(words)]
                    w = text.width(t, h) + 0.2
                    if s + w > b - 0.1:
                        break
                    panel(R, e, s, s + w, y - h * 0.95, y + h * 0.95, mat, 0.015)
                    on_wall_text(R, e, t, y, h, "int_text_white", s + w / 2, 0.026)
                    s, n = s + w + 0.12, n + 1
    chairs = ("chair_shell_orange", "chair_shell_green", "chair_shell_yellow", "chair_shell")
    nu, nv = max(1, int((R.W - 0.8) / 2.7)), max(1, int((R.D - 0.8) / 2.7))
    for i in range(nu):
        for j in range(nv):
            F.round_table(R, R.uv(R.u0 + 0.4 + (R.W - 0.8) * (i + 0.5) / nu, R.v0 + 0.4 + (R.D - 0.8) * (j + 0.5) / nv), "table_round", chairs[(i + j) % 4], 4)
    R.on_wall("shelf_books", n=2)
    R.on_wall("screen_tv", n=1)
    R.on_wall("plant_pot", n=1, low=True)
    F.bins(R, R.door_point())


def writing(R):
    """Writing Center: small tables for two, notes on the walls, a sofa and books."""
    e = max((e for e in R.E if e.kind == "wall"), key=lambda e: max([b - a for a, b in e.free(1.9, 2.6, 0.1)] or [0]), default=None)
    if e is not None and e.free(1.9, 2.6, 0.1):
        a, b = max(e.free(1.9, 2.6, 0.1), key=lambda x: x[1] - x[0])
        if b - a > 1.6:
            on_wall_text(R, e, "EVERY DRAFT COUNTS", 2.3, min(0.2, (b - a - 0.3) / text.width("EVERY DRAFT COUNTS", 1)), "int_text_dark", (a + b) / 2)
    nu, nv = max(1, int((R.W - 0.6) / 2.2)), max(1, int((R.D - 0.6) / 2.3))
    a = math.atan2(R.d[1], R.d[0])
    for i in range(nu):
        for j in range(nv):
            p = R.uv(R.u0 + 0.3 + (R.W - 0.6) * (i + 0.5) / nu, R.v0 + 0.3 + (R.D - 0.6) * (j + 0.5) / nv)
            if K.table(R, p, a, 1.2, 0.75, 0.74, OAK, "metal_black", pad=0.02):
                F.chairs_at(R, "chair_cafe_wood", p, a, 1.2, 0.75, "fb", 1)
    R.on_wall("whiteboard_wall_notes", n=1)
    R.on_wall("sofa_teal", n=1, low=True)
    R.on_wall("shelf_books", n=2)
    F.bins(R, R.door_point())


def game_screen(R, p, r, k):
    """Picture of one of our own exercise games: targets in the sky over green ground, a row of dots to follow, points at the top."""
    q = V(-r[1], r[0])
    upright(R, p, r, rect(0, 0.95, 1.8, 2.05), 0.0, "int_wall_navy")
    upright(R, p + q * 0.002, r, rect(0, 0.95, 1.8, 1.17), 0.0, "int_glow_green")
    for i in range(3):
        c = (0.35 + 0.55 * i, 1.55 + 0.16 * ((i + k) % 3))
        for j, mat in enumerate(("int_glow_white", "int_glow_red", "int_glow_white", "int_glow_pink") if (i + k) % 2 else ("int_glow_white", "int_glow_purple", "int_glow_white", "int_glow_amber")):
            upright(R, p + q * (0.003 + 0.001 * j), r, Point(c).buffer(0.17 - 0.042 * j, quad_segs=5), 0.0, mat)
    for i in range(12):
        upright(R, p + q * 0.004, r, Point(0.16 + i * 0.135, 1.27 + 0.07 * math.sin(i * 0.9 + k)).buffer(0.022, quad_segs=3), 0.0, "int_glow_amber")
    R.B.sign(R.mesh, ("REACH 24", "STEP 18", "BALANCE 31")[k % 3], p + r * 0.9 + q * 0.008, r, R.y + 1.06, 0.15, "int_text_dark")


def test_stations(R):
    """Psychology laboratory: places with a screen between low walls of blue cloth, a way through the middle."""
    B, m, y = R.B, R.mesh, R.y
    a = math.atan2(R.d[1], R.d[0]) + (0 if R.W < R.D else math.pi / 2)
    r, f = right(a), fwd(a)
    c = V(*R.net.centroid.coords[0])
    G = [((k - c) @ r, (k - c) @ f) for k in shapely.get_coordinates(R.net)]
    W, D = min(max(g[0] for g in G), -min(g[0] for g in G)), min(max(g[1] for g in G), -min(g[1] for g in G))
    k = max(1, int((W - 0.75 - 0.9) / 1.4))
    for j in range(int((2 * D - 2.0) / 2.5)):
        v = -D + 1.5 + j * 2.5
        for s in (-1, 1):
            for i in range(k):
                p = c + r * s * (0.75 + 0.7 + i * 1.4) + f * v
                if not R.put_box(p, 1.38, 0.84, a, 1.3):
                    continue
                m.box("int_wood_white", p[0], p[1], y + 0.7, y + 0.74, 1.3, 0.72, a)
                for o in (-0.67, 0.67):
                    q = p + r * o
                    m.box("fabric_navy", q[0], q[1], y, y + 1.3, 0.04, 0.8, a, "b")
                q = p + f * 0.4
                m.box("fabric_navy", q[0], q[1], y, y + 1.3, 1.3, 0.04, a, "b")
                B.prop("table_seminar", p[0], p[1], a, y - 0.022, R.key, sx=1.24 / 1.8, sz=0.66 / 0.9)
                B.col.box(q[0], q[1], y, y + 1.3, 1.38, 0.05, a, TAG["carpet"])
                screen_on_desk(R, p + f * 0.12, a + math.pi, 0.74)
                R.put("chair_task", p - f * 0.82, a + R.rnd.uniform(-0.3, 0.3), pad=-0.05)
    R.on_wall("whiteboard_wall_notes", n=1)
    R.on_wall("desk_computer", n=1, low=True)
    F.posters(R, 3)
    F.bins(R, R.door_point())


def rehab(R):
    """Rehabilitation games lab: people exercise in front of large screens on coloured fields."""
    B, m = R.B, R.mesh
    x0, z0, x1, z1 = R.net.bounds
    n = 0
    for e in (e for e in R.E if e.kind == "wall" and e.L > 3):
        for a, b in e.free(0.3, 2.4, 0.25):
            k = int((b - a) / 2.7)
            for i in range(k):
                s, r = a + (b - a) * (i + 0.5) / k, V(e.n[1], -e.n[0])
                panel(R, e, s - 0.95, s + 0.95, 0.9, 2.1, "plastic_black", 0.05)
                p = e.at(s, 0.056)
                game_screen(R, p - r * 0.9, r, n)
                c = e.at(s, 1.9)
                m.flat(("int_floor_blue", "int_floor_green", "int_floor_red")[n % 3], K.disc(c[0], c[1], 0.95, 24), R.y + 0.004, True)
                m.flat("int_floor_yellow", K.ring(c[0], c[1], 0.55, 0.62), R.y + 0.008, True)
                R.reserve(c, 2.0, 1.6, e.yaw, 1.9)
                n += 1
    c = V((x0 + x1) / 2, (z0 + z1) / 2)
    for i, n in enumerate(("treadmill", "bike_recumbent", "bike_exercise", "treadmill")):
        R.put(n, c + ((i - 1.5) * 1.6, 0.3), 0)
    for s in (-0.32, 0.32):                                      # bars to learn walking between
        a, b = c + (-1.6, 2.6 + s), c + (1.6, 2.6 + s)
        m.tube("metal_brushed", (a[0], R.y + 0.92, a[1]), (b[0], R.y + 0.92, b[1]), 0.022, 8, True)
        for t in (0.06, 0.5, 0.94):
            q = a + (b - a) * t
            m.tube("metal_grey", (q[0], R.y, q[1]), (q[0], R.y + 0.92, q[1]), 0.02, 6)
            B.col.box(q[0], q[1], R.y, R.y + 0.92, 0.05, 0.05, 0, TAG["metal"])
    R.reserve(c + (0, 2.6), 3.4, 0.9, 0, 1.0)
    R.on_wall("mat_exercise_blue", n=2, low=True)
    R.on_wall("stability_ball", n=3, low=True)
    R.on_wall("desk_computer", n=2, low=True)
    F.posters(R, 3)
    F.bins(R, R.door_point())


def lounge_kitchen(R):
    F.kitchenette(R)
    F.lounge(R)


def chemistry(R):
    """Chemistry lab: rows of benches, fume hoods side by side along the wall, white painted block, red stools."""
    w = R.walls(1.8)
    inner = sorted((e for e in w if e.kind == "wall"), key=lambda e: -e.L)
    for e in inner[:2]:
        for a, b in e.free(0, 2.5, 0.25):
            n = int((b - a) / 1.62)
            for i in range(n):
                R.stand(e, "fume_hood", a + (b - a - n * 1.62) / 2 + (i + 0.5) * 1.62)
    F.lab(R)


def tables_after(name=None, ink="int_text_dark", signs=None, **nums):
    """`after` for houses that only need the name in the lobby, the names in the offices and the right numbers."""
    def after(B, fl, L):
        if fl.level == 1 and name:
            dress(fl, name + " Lobby", furnish=name_on_wall(name.upper(), ink, 0.26))
        have = {k: v for k, v in nums.items() if first(fl, k.replace("_", " ")) is not None}
        renumber(fl, **have)
        letters(fl, signs or {})
    return after


def old_house(**kw):
    """Colours of the old houses at the north-west corner: worn wood floors, white painted masonry, wooden doors, pipes under the ceiling."""
    return dict(dict(floor_hall="wood_floor_oak", floor_lobby="wood_floor_oak", floor_class="wood_floor_oak", wall_hall="cmu_painted", wall_lobby="cmu_painted", ceil="ceiling_exposed", ceil_lobby="ceiling_exposed", accent="drywall_red",
                     frame=OAK), **kw)


KNOWN = {
    "churchill_hall": dict(
        palette=dict(floor_hall="carpet_grey", floor_lobby="terrazzo_light", wall_hall="drywall_white", accent="drywall_red", frame=CHERRY), after=churchill,
        must={1: [S("kitchen", 48, 4.5, 5.5, name="Kitchen", at=(10.0, 14.3), w=5.0),
                  S("dining", 195, 19, 22, name="Churchill Dining", at=(22.8, 14.3), w=20.4, floor="wood_floor_oak", wall="drywall_white", ceil="acoustic_tile", ceil_h=3.5, furnish=churchill_dining),
                  S("cafe", 58, 6, 7, name="Nine Bells Coffee", at=(36.3, 14.3), w=6.4, floor="wood_floor_oak", wall="drywall_white", ceil="acoustic_tile", ceil_h=3.1, furnish=churchill_coffee, opts={"one_door": True}),
                  toilets(11.0, 3.5)],
              2: [toilets(38.0, 3.5)],
              3: [S("conference", 105, 10, 13, name="Faculty Senate", at=(20.0, 14.3), furnish=senate, opts={"wainscot": (CHERRY, 1.0)}), toilets(38.0, 3.5)],
              4: [S("restroom", 20, 2.8, 4.0, name="All-Gender Restroom", num="442", at=(30.0, 3.5)), toilets(38.0, 3.5)]}),
    "dodge_hall": dict(
        palette=dict(floor_hall="carpet_grey", floor_lobby="terrazzo_light", floor_class="carpet_grey", wall_hall="drywall_white", accent="int_wall_petrol"), after=dodge,
        zones={1: [(rect(-1.0, 22.6, 20.5, 35.95), "lobby", "Business School Lobby", dict(opts={"entry": True}, floor="int_carpet_taupe", wall="int_wall_petrol", ceil="drywall_white", ceil_h=3.4, furnish=dodge_lobby,
                                                                                      light=dodge_light, loot=0.6)),
                   (rect(13.2, 35.95, 20.5, 42.9), "lounge", "Center for Global Business", dict(floor="int_carpet_charcoal", wall="wood_panel_walnut", ceil="acoustic_tile", ceil_h=3.0, furnish=dodge_lounge))]},
        must={1: [S("conference", 33, 4.4, 4.6, name="Global Conference Room", at=(16.9, 20.3), w=4.5, style="glass", wall="drywall_white", furnish=dodge_conference), toilets(5.5, 10.0), toilets(6.0, 52.0)],
              2: [toilets(5.5, 20.0), toilets(5.5, 50.0), S("classroom", 105, 8, 11, name="Technology Classroom", at=(21.0, 7.0), accent=("int_wall_petrol", "long")),
                  S("classroom", 105, 8, 11, name="Technology Classroom", at=(21.0, 54.0), accent=("int_wall_petrol", "long"))],
              3: [toilets(5.5, 20.0), S("complab", 110, 8, 11, name="Trading Lab", at=(21.0, 7.0), accent=("int_wall_navy", "long"), furnish=trading),
                  S("classroom", 105, 8, 11, name="Technology Classroom", at=(21.0, 54.0), accent=("int_wall_petrol", "long"))],
              4: [toilets(5.5, 20.0), S("conference", 172, 10, 12, name="Event Room", num="450", at=(21.0, 53.0), w=11.0, furnish=room450, wall="drywall_white", ceil_h=3.2, accent=("wood_panel_walnut", "long"))]}),
    "dockser_hall": dict(
        palette=dict(floor_hall="carpet_grey", floor_lobby="terrazzo_light", floor_class="carpet_grey", wall_hall="drywall_white", accent=BURGUNDY, frame=OAK), after=dockser,
        must={1: [S("suite", 72, 6, 7, name="Legal Clinics", at=(15.7, 12.3), w=6.4),
                  S("lecture", 163, 14, 15, name="Moot Courtroom", num="160", at=(15.7, 22.7), w=14.4, wall="drywall_white", floor="carpet_grey", base=OAK, ceil_h=3.5, furnish=courtroom, opts={"one_door": True}, loot=0.6),
                  S("reception", 66, 8, 10, name="Student Services", at=(27.4, 24.0), w=9.0, style="glass", furnish=help_desk("STUDENT SERVICES", "wood_panel_oak", "marble_light", "int_text_dark", "grey")),
                  S("complab", 70, 7, 11, name="Law Lab", num="102", at=(4.0, 34.6)), toilets(4.0, 25.0), S("suite", 80, 9, 12, name="Clinic Offices", at=(4.0, 5.0))],
              2: [law_room("220", 15.7, 24.7, 10.4, "n"), law_room("230", 15.7, 14.3, 10.4, "s"), law_room("250", 27.4, 23.0, 13.0, "n", bend=6.5, beside=0.03), law_room("240", 27.4, 10.6, 12.0, "s", bend=6.5, beside=0.03),
                  toilets(4.0, 25.0), S("lounge", 60, 7, 10, name="Student Lounge", at=(4.0, 14.0), style="glass"), S("seminar", 50, 6, 8, name="Seminar Room", at=(4.0, 35.0))],
              3: [S("suite", 125, 16, 19, name="Center for Law, Equity and Race", at=(4.0, 19.0), w=17.0), toilets(15.7, 12.0), S("conference", 90, 8, 10, name="Faculty Commons", at=(15.7, 25.0), w=8.0, accent=("wood_panel_oak", "long"))],
              4: [toilets(15.7, 12.0)]}),
    "ell_hall": dict(
        after=ell, zones={1: [(rect(15.4, 14.55, 23.75, 21.2), "lobby", "Auditorium Foyer", dict(wall="wood_panel_oak", floor="int_carpet_burgundy"))]},
        must={1: [S("reception", 76, 6, 7, name="Orientation Office", at=(34.8, 6.0), w=6.6, style="glass", ceil="int_wood_birch", floor="carpet_grey", wall="drywall_white", furnish=orientation),
                  S("lounge", 100, 8, 10, name="Frost Lounge", at=(42.4, 6.0), w=8.6, floor="int_carpet_charcoal", wall="drywall_white", ceil="int_wall_charcoal", ceil_h=3.2, furnish=frost, light=frost_light),
                  toilets(11.5, 6.0), S("suite", 80, 7, 9, name="Student Employment", at=(4.5, 6.0))],
              2: [S("chapel", 175, 14, 16, name="Sacred Space", num="200", at=(23.6, 6.0), w=15.0, floor=CHERRY, wall="drywall_white", ceil="drywall_white", ceil_h=3.45, base="", furnish=sacred, light=False,
                    opts={"one_door": True}, loot=0.5),
                  S("lounge", 150, 12, 14, name="Center for Spirituality and Dialogue", num="206", at=(38.0, 6.0), w=13.6, floor="int_carpet_taupe", wall="drywall_white", accent=("int_wall_mint", "long"), furnish=purple_lounge),
                  S("chapel", 40, 6, 7, name="Dharma Space", num="201", at=(33.5, 17.6), w=6.5, floor="int_carpet_sand", wall="int_wall_cream", ceil="drywall_white", ceil_h=2.8, furnish=cushions(("int_fabric_burgundy", "int_fabric_mustard"))),
                  S("suite", 70, 8, 10, name="Student Conduct", num="204", at=(9.0, 6.0)), toilets(11.0, 17.6)],
              3: [S("chapel", 45, 6, 7, name="Prayer Room", num="314", at=(33.5, 17.6), w=6.5, floor="int_carpet_green", wall="int_wall_mint", ceil="drywall_white", ceil_h=2.8, furnish=cushions(("int_carpet_burgundy", "int_carpet_navy"))),
                  S("suite", 110, 10, 12, name="Research Office", num="307", at=(38.0, 6.0)), S("restrooms", 42, 5.6, 8, at=(11.0, 17.6), all=True),
                  S("study", 100, 8, 10, name="Graduate Workspace", at=(24.0, 6.0), style="glass", furnish=carrel_room)],
              4: [S("classroom", 105, 9, 10, name="Flexible Classroom", at=(x, 6.0), w=9.3, floor="int_carpet_teal" if i == 1 else "int_carpet_charcoal", wall="drywall_white", ceil_h=2.9, furnish=flex,
                    accent=("int_wall_petrol", "outer")) for i, x in enumerate((13.0, 22.3, 31.6))] + [toilets(11.0, 17.6)]}),
    "richards_hall": dict(
        after=richards,
        must={1: [S("openoffice", 208, 18, 22, name="Office of the Dean", at=(23.0, 30.0), w=20.5, style="glass", floor="int_carpet_taupe", wall="drywall_white", ceil="acoustic_tile", ceil_h=3.1, furnish=dean, light=dean_light),
                  S("reception", 110, 11, 14, name="Student Financial Services", at=(12.0, 13.0), w=11.0, floor="carpet_grey", furnish=help_desk("STUDENT FINANCIAL SERVICES", "wood_panel_oak", "marble_light", "int_text_dark", "navy", 5.0)),
                  toilets(20.0, 4.0), S("restroom", 18, 2.6, 3.6, name="All-Gender Restroom", num="123", at=(8.0, 56.0)), toilets(16.0, 47.0)],
              2: [toilets(23.0, 21.0), toilets(12.0, 56.0)],
              3: [S("makerspace", 205, 18, 21, name="Engineering Capstone Lab", at=(23.0, 30.0), w=20.0, furnish=capstone, style="glass"), S("makerspace", 100, 10, 14, name="Makerspace", at=(11.0, 13.0), style="glass"),
                  toilets(20.0, 4.0), toilets(12.0, 56.0)],
              4: [S("makerspace", 205, 18, 21, name="Robotics Lab", at=(23.0, 30.0), w=20.2, style="glass", floor="concrete_polished", wall="drywall_white", ceil="drywall_white", ceil_h=0, accent=("int_wall_slate", "outer"),
                    furnish=robotics, light=False, opts={"no_ducts": True}),
                  S("makerspace", 95, 9, 12, name="Robotics Club Lab", at=(11.0, 13.0), style="glass"), S("makerspace", 80, 8, 10, name="Prototyping Room", at=(23.0, 47.0)), toilets(20.0, 4.0), toilets(12.0, 56.0)]}),
    "richards_hayden_link": dict(
        palette=dict(floor_hall="terrazzo_light", floor_lobby="terrazzo_light", wall_hall="cmu_painted", accent="int_wall_orange"), lines=[[(24.4, 4.2), (6.3, 4.2), (6.3, 8.3), (0.6, 8.3)]],
        zones={1: [(rect(24.1, 0.2, 33.6, 11.9), "cafe", "Slide Rule Coffee", dict(floor="terrazzo_light", wall="drywall_white", accent=("int_wall_orange", "long"), ceil="acoustic_tile", furnish=link_cafe)),
                   (rect(13.6, 0.2, 18.4, 11.9), "lobby", "Richards-Hayden Link", dict(furnish=link_hall)), (rect(18.4, 0.2, 24.1, 5.3), "corridor", "Richards-Hayden Link", dict(furnish=link_hall))]},
        must={1: [S("lounge", 40, 5, 9, name="Engineering Lounge", at=(9.8, 8.6), style="glass")]}),
    "hayden_hall": dict(
        after=hayden,
        must={1: [S("classroom", 80, 8, 11, num="107", at=(4.0, 6.0), w=10.5, floor="carpet_grey", furnish=slanted("int_wall_lime")), S("classroom", 80, 8, 10, num="120", at=(21.0, 45.0), w=9.5, floor="carpet_grey", furnish=slanted("int_wall_mustard")),
                  toilets(20.0, 14.0)],
              2: [S("classroom", 75, 7, 10, num="221", at=(23.5, 55.0)), S("classroom", 75, 7, 10, num="222", at=(23.5, 45.0)), toilets(4.0, 25.0)],
              3: [S("lab", 206, 18, 21, name="Electrical Engineering Lab", at=(14.3, 30.5), w=20.0, style="glass", floor="concrete_polished", wall="drywall_white", ceil="ceiling_exposed", ceil_h=0, furnish=electronics, opts={"no_ducts": True}),
                  S("lab", 125, 10, 12, name="Capstone Design Lab", at=(14.3, 14.0), style="glass", floor="concrete_polished", wall="drywall_white", ceil="ceiling_exposed", ceil_h=0, furnish=electronics, opts={"no_ducts": True}),
                  S("classroom", 75, 7, 10, num="309", at=(4.0, 25.0)), S("classroom", 75, 7, 10, num="321", at=(23.5, 55.0)), toilets(13.0, 45.0)],
              4: [S("classroom", 75, 7, 10, num="420", at=(23.5, 45.0)), S("classroom", 75, 7, 10, num="422", at=(31.0, 45.0)), toilets(4.0, 25.0)]}),
    "knowles_center": dict(
        palette=dict(floor_hall="carpet_grey", floor_lobby="terrazzo_light", wall_hall="drywall_white", accent=BURGUNDY, frame=OAK), after=knowles, fill={(3, 4): pr.library, None: pr.departments},
        must={1: [S("suite", 80, 11, 14, name="Office of the Dean", num="120", at=(25.5, 25.0), w=12.5),
                  S("reception", 90, 12, 14, name="Admissions and Financial Aid", num="101", at=(3.7, 14.0), w=12.6, style="glass", furnish=help_desk("LAW ADMISSIONS", "wood_panel_oak", "marble_light", "int_text_dark", "grey")),
                  S("lounge", 90, 8, 10, name="Law Student Lounge", at=(20.5, 14.0), w=9.0, style="glass"), S("suite", 90, 12, 15, name="Co-op and Career Development", num="125", at=(35.5, 15.0), w=13.5), toilets(12.0, 14.0)],
              2: [S("reception", 90, 12, 14, name="Academic and Student Affairs", num="202", at=(3.7, 14.0), w=12.6, style="glass", furnish=help_desk("STUDENT AFFAIRS", "wood_panel_oak", "marble_light", "int_text_dark", "grey")),
                  S("suite", 90, 12, 15, name="Development and Alumni Relations", at=(35.5, 15.0), w=13.5), S("stacks", 200, 26, 31, name="Law Library", at=(23.0, 25.0), w=30.0, style="glass", furnish=library_strip),
                  toilets(13.3, 14.7, all=True)],
              3: [S("study", 210, 19.5, 21, name="Law Library Reading Room", at=(19.5, 14.2), w=20.6, wall="drywall_white", floor="int_carpet_burgundy", ceil_h=0, ceil="drywall_white", base=OAK, furnish=reading_room, light=reading_light,
                    opts={"no_ducts": True}),
                  S("reception", 80, 10, 13, name="Law Library", num="300", at=(13.5, 25.0), w=11.6, style="glass", furnish=help_desk("LAW LIBRARY", "wood_panel_oak", "marble_light", "int_text_dark", "grey", 4.2)),
                  S("stacks", 110, 14, 17, name="Reserve and Reference", at=(28.0, 25.0), w=16.0, style="glass", furnish=library_strip), S("study", 90, 12, 15, name="Journals and Law Review", at=(35.5, 15.0), w=13.5), toilets(3.7, 11.0)],
              4: [S("stacks", 125, 11, 14, name="Law Library Stacks", at=(15.0, 14.0), w=12.4), S("conference", 40, 3.6, 5, name="Library Conference Room", at=(24.0, 14.0), style="glass"),
                  S("conference", 40, 3.6, 5, name="Library Conference Room", at=(28.0, 14.0), style="glass"), S("study", 120, 14, 18, name="Quiet Reading Room", at=(25.0, 25.0), w=17.0, furnish=carrel_room),
                  S("stacks", 90, 12, 15, name="Law Library Stacks", at=(35.5, 15.0), w=13.5, furnish=library_strip), toilets(3.7, 11.0)]}),
    "kariotis_hall": dict(
        palette=dict(floor_hall="carpet_grey", floor_lobby="terrazzo_light", floor_class="carpet_grey", wall_hall="drywall_white", accent=BURGUNDY, frame=OAK), after=kariotis,
        must={1: [S("lecture", 40, 7.4, 9.5, name="Tiered Classroom", num="102", at=(5.0, 5.0), w=8.6, wall="drywall_white", ceil_h=3.3, base=OAK, furnish=curved, opts={"one_door": True}), S("lounge", 14, 2.5, 5, name="Wellness Room", num="109", at=(26.0, 13.0)),
                  S("restroom", 14, 2.2, 3.2, name="All-Gender Restroom", at=(16.0, 12.5))],
              2: [S("lecture", 52, 8, 10, name="Tiered Classroom", num="210", at=(23.8, 5.0), w=9.4, wall="drywall_white", ceil_h=3.3, base=OAK, furnish=curved, opts={"one_door": True}),
                  S("lecture", 40, 7.4, 9.5, name="Tiered Classroom", num="202", at=(5.0, 5.0), w=8.6, wall="drywall_white", ceil_h=3.3, base=OAK, furnish=curved, opts={"one_door": True}),
                  S("restroom", 14, 2.2, 3.2, name="All-Gender Restroom", at=(14.0, 12.5))],
              3: [S("seminar", 45, 7, 9, name="Seminar Room", num="301", at=(5.0, 12.5)), S("restroom", 14, 2.2, 3.2, name="All-Gender Restroom", at=(14.0, 12.5))]}),
    "cargill_hall": dict(
        palette=dict(floor_hall="carpet_grey", floor_lobby="int_slate_tile", floor_class="carpet_grey", wall_hall="drywall_white", accent=BURGUNDY, frame="int_wood_cherry"), after=cargill,
        must={1: [S("lecture", 95, 11, 13, name="Tiered Law Classroom", num="97", at=(6.0, 16.0), w=12.6, wall="drywall_white", accent=("wood_panel_oak", math.pi), ceil_h=3.4, base=OAK, furnish=tiered("n", bend=5.0, beside=0.1, rows=6), loot=0.6),
                  S("reception", 45, 5.5, 8, name="LLM Program Office", num="51", at=(14.6, 14.0), style="glass"),
                  S("stacks", 40, 4.5, 7, name="Law Library Annex", at=(20.5, 14.0)), S("restroom", 16, 2.4, 3.4, name="All-Gender Restroom", at=(12.3, 18.5))]}),
    "lake_hall": dict(
        palette=old_house(), after=tables_after("Lake Hall", Department_of_Communication_Studies="204", Department_of_Economics="301", Department_of_English="405", Department_of_Mathematics="567",
                                                       signs={"Department of Communication Studies": ("COMMUNICATION STUDIES", "int_wall_teal"), "Department of Economics": ("ECONOMICS", "int_wall_navy"),
                                                              "Department of English": ("ENGLISH", BURGUNDY), "Department of Mathematics": ("MATHEMATICS", "int_wall_petrol")}),
        must={1: [S("reception", 95, 11, 14, name="School of Public Policy", at=(4.5, 27.0), w=12.5, style="glass", furnish=help_desk("PUBLIC POLICY", OAK, "marble_light", "int_text_dark", "navy")),
                  S("seminar", 55, 6, 8, name="Policy Seminar Room", at=(4.5, 38.0)), toilets(15.0, 36.0)],
              2: [S("suite", 95, 11, 14, name="Department of Communication Studies", at=(4.5, 28.0), w=12.5), S("seminar", 55, 6, 8, name="Seminar Room", at=(4.5, 42.0)), toilets(15.0, 36.0)],
              3: [S("suite", 95, 11, 14, name="Department of Economics", at=(4.5, 28.0), w=12.5), toilets(15.0, 36.0)],
              4: [S("suite", 95, 11, 14, name="Department of English", at=(4.5, 28.0), w=12.5), S("lounge", 50, 6, 8, name="English Common Room", at=(4.5, 14.0)), toilets(15.0, 36.0)],
              5: [S("suite", 95, 11, 14, name="Department of Mathematics", at=(4.5, 28.0), w=12.5), S("lounge", 50, 6, 8, name="Mathematics Common Room", at=(4.5, 14.0), style="glass"), toilets(15.0, 36.0)]}),
    "meserve_hall": dict(
        palette=old_house(), after=tables_after("Meserve Hall", Department_of_History="249", signs={"Department of History": ("HISTORY", BURGUNDY), "Faculty Offices": ("FACULTY OFFICES", "int_wall_slate")}),
        must={1: [S("reception", 62, 8.5, 11, name="Computing Advising", at=(11.8, 14.0), w=9.6, style="glass", furnish=help_desk("COMPUTING ADVISING", OAK, "marble_light", "int_text_dark", "navy", 3.0)), S("complab", 62, 8.5, 11, name="Computer Lab", at=(11.8, 26.0), w=9.6),
                  S("study", 56, 8, 11, name="World Languages Center", at=(3.4, 14.0), w=9.6, wall="drywall_white", floor="carpet_grey", furnish=languages), toilets(3.4, 23.0)],
              2: [S("suite", 66, 9, 12, name="Department of History", at=(11.8, 15.0), w=10.5), toilets(3.4, 23.0)], 3: [S("suite", 66, 9, 12, name="Faculty Offices", at=(11.8, 15.0), w=10.5), toilets(3.4, 23.0)],
              4: [S("lounge", 50, 6, 8, name="Faculty Commons", at=(11.8, 15.0)), toilets(3.4, 23.0)]}),
    "nightingale_hall": dict(
        palette=old_house(ceil="acoustic_tile", floor_class="vct_beige"), after=tables_after("Nightingale Hall", Department_of_Psychology="125", Mathematics_Tutoring_Center="540B", signs={"Department of Psychology": ("PSYCHOLOGY", "int_wall_teal")}),
        must={1: [S("suite", 105, 12, 15, name="Department of Psychology", at=(21.5, 34.0), w=13.5), S("reception", 95, 10, 14, name="College of Professional Studies", at=(20.0, 12.5), w=12.0, furnish=help_desk("PROFESSIONAL STUDIES", OAK, "marble_light", "int_text_dark", "grey")),
                  toilets(21.0, 45.0)],
              2: [S("restroom", 20, 2.8, 4, name="All-Gender Restroom", num="255A", at=(22.0, 51.0)), S("study", 80, 9, 12, name="Psychology Laboratory", at=(21.5, 34.0), w=10.5, furnish=test_stations), toilets(12.0, 13.0)],
              3: [S("study", 80, 9, 12, name="Psychology Laboratory", at=(21.5, 34.0), w=10.5, furnish=test_stations), toilets(12.0, 20.0)], 4: [toilets(12.0, 13.0)],
              5: [S("study", 80, 9, 12, name="Mathematics Tutoring Center", at=(21.5, 34.0), w=10.5, style="glass"), toilets(12.0, 13.0)]}),
    "holmes_hall": dict(
        palette=old_house(), after=tables_after("Holmes Hall", signs={"Philosophy and Religion": ("PHILOSOPHY AND RELIGION", "int_wall_navy"), "Sociology and Anthropology": ("SOCIOLOGY AND ANTHROPOLOGY", "int_wall_petrol")}),
        must={1: [S("restroom", 16, 2.4, 3.6, name="All-Gender Restroom", at=(12.4, 12.0))],
              2: [S("complab", 50, 6, 8.6, name="Media Lab", at=(3.6, 14.6), w=8.0), S("restroom", 16, 2.4, 3.6, name="All-Gender Restroom", at=(12.4, 12.0))],
              3: [S("suite", 50, 6, 8.6, name="Philosophy and Religion", at=(3.6, 14.6), w=8.0), S("restroom", 16, 2.4, 3.6, name="All-Gender Restroom", at=(12.4, 12.0))],
              4: [S("study", 50, 6, 8.6, name="Writing Center", num="412", at=(3.6, 14.6), w=8.0, style="glass", furnish=writing), S("restroom", 16, 2.4, 3.6, name="All-Gender Restroom", at=(12.4, 12.0))],
              5: [S("suite", 50, 6, 8.6, name="Sociology and Anthropology", at=(3.6, 14.6), w=8.0), S("restroom", 16, 2.4, 3.6, name="All-Gender Restroom", at=(12.4, 12.0))]}),
    "mugar_life_sciences": dict(
        after=tables_after("Mugar Life Sciences", Department_of_Biology="134", signs={"Department of Biology": ("BIOLOGY", "int_wall_teal")}),
        must={1: [S("suite", 105, 8, 11, name="Department of Biology", at=(6.5, 21.0), w=9.0), S("lab", 130, 10, 13, name="Biology Teaching Laboratory", at=(45.0, 42.0), w=12.0, style="glass"), toilets(18.0, 24.0)],
              2: [S("lab", 100, 8, 11, name="Pharmaceutics Laboratory", at=(56.5, 15.0), style="glass"), S("lab", 100, 8, 11, name="Microbiology Laboratory", at=(6.5, 24.0), style="glass"), toilets(18.0, 24.0)],
              3: [S("restroom", 20, 2.8, 4, name="All-Gender Restroom", num="300T1", at=(18.0, 17.0)), S("lounge", 24, 3, 5, name="Wellness Room", num="311", at=(18.0, 22.0)), S("lounge", 60, 6, 9, name="Lounge", num="322A", at=(56.5, 12.0), furnish=lounge_kitchen),
                  S("lab", 100, 8, 11, name="Cell Biology Laboratory", at=(6.5, 24.0), style="glass"), toilets(28.0, 31.0)],
              4: [S("lab", 100, 8, 11, name="Medicinal Chemistry Laboratory", at=(6.5, 24.0), style="glass"), S("lab", 100, 8, 11, name="Drug Discovery Laboratory", at=(56.5, 15.0), style="glass"), toilets(18.0, 24.0)]}),
    "robinson_hall": dict(
        after=tables_after("Robinson Hall", signs={"Engineering Offices": ("ENGINEERING OFFICES", "int_wall_navy")}),
        must={1: [S("fitness", 90, 9, 12, name="Rehabilitation Games Laboratory", at=(26.0, 15.7), w=10.5, ceil="acoustic_tile", floor="vct_grey", style="glass", furnish=rehab), toilets(37.0, 5.0)],
              2: [S("suite", 90, 10, 13, name="Engineering Offices", at=(26.0, 5.0), w=11.0), toilets(37.0, 5.0)], 3: [toilets(37.0, 5.0)], 4: [toilets(37.0, 5.0)]}),
    "hurtig_hall": dict(
        palette=dict(floor_hall="terrazzo_light", floor_lobby="terrazzo_light", wall_hall="cmu_painted", wall="cmu_painted", accent="drywall_red", frame="wood_dark", seat="chair_tablet_red"),
        after=tables_after("Hurtig Hall", Department_of_Chemistry="102", signs={"Department of Chemistry": ("CHEMISTRY", "int_wall_petrol")}),
        must={1: [S("suite", 90, 12, 15, name="Department of Chemistry", at=(7.0, 3.6), w=13.5), S("lab", 125, 10, 13, name="General Chemistry Laboratory", at=(24.0, 14.5), w=12.0, furnish=chemistry), toilets(41.0, 14.5)],
              2: [S("lab", 125, 10, 13, name="Organic Chemistry Laboratory", at=(20.0, 14.5), w=12.0, furnish=chemistry), toilets(41.0, 14.5)],
              3: [S("complab", 75, 8, 12, name="Brain Game Center", at=(20.0, 25.5), w=10.0, style="glass"), S("lab", 125, 10, 13, name="Analytical Chemistry Laboratory", at=(20.0, 14.5), w=12.0, furnish=chemistry), toilets(41.0, 14.5)],
              4: [S("lab", 125, 10, 13, name="Synthesis Laboratory", at=(20.0, 14.5), w=12.0, furnish=chemistry), toilets(41.0, 14.5)]}),
}
