"""Enclosed stairs that climb through all storeys to the roof, and lift shafts.

A shaft is described by a plan.Core: clear rectangle, yaw = the way you face when you walk in, door side near.
Coordinates here: a runs left to right, b from the near side to the far side, both in metres.
"""
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

from interior_geom import TAG, clean, fwd, multi, polygons, right

GAP = 0.16          # well between the flights
SHAFT = 0.2         # shaft wall
LIP = 0.006         # how far the top riser of a flight stands in front of the floor edge


class Shaft:
    def __init__(self, B, core):
        self.core = core
        cx, cz, self.w, self.d = core.rect
        self.c = B.frame.local((cx, cz))
        self.yaw = core.yaw - B.frame.theta
        self.r, self.f = right(self.yaw), fwd(self.yaw)

    def P(self, a, b):
        return self.c + self.r * a + self.f * (b - self.d / 2)

    def rect(self, a0, a1, b0, b1):
        return Polygon([self.P(a0, b0), self.P(a1, b0), self.P(a1, b1), self.P(a0, b1)])

    def gross(self, grow=SHAFT / 2):
        w = self.w / 2 + grow
        return self.rect(-w, w, -grow, self.d + grow)


def landings(B, sh, H):
    """(near landing depth, far landing depth, double flights per storey)"""
    near = 1.5 if sh.d >= 5.4 else max(1.15, sh.d * 0.27)
    far = max(1.15, min((sh.w - GAP) / 2, 1.5))
    run = sh.d - near - far
    k = 1
    while math.atan2(H / (2 * k), run) > math.radians(41.5) and H / (k + 1) > 2.25:
        k += 1
    return near, far, k


class Stair:
    """One stair shaft. levels: [(level, y, is_open)] from the bottom up."""

    def __init__(self, B, core, levels):
        self.B, self.sh, self.levels, self.core = B, Shaft(B, core), levels, core
        ys = [y for _, y, _ in levels]
        self.H = max(b - a for a, b in zip(ys, ys[1:])) if len(ys) > 1 else 4
        self.near, self.far, _ = landings(B, self.sh, self.H)

    def space(self, fl):
        """Adds the stair room to an open storey."""
        sh, lv = self.sh, fl.level
        idx = next((i for i, (l, _, _) in enumerate(self.levels) if l == lv), None)
        if idx is None:
            return None
        g = sh.gross()
        gap = shapely.distance(g, fl.outline.boundary)
        s = fl.add(g, "stair", "Stair " + self.B.stair_name(self.core), wall_t=SHAFT)
        if s is None:
            return None
        lo = idx == 0
        hi = idx == len(self.levels) - 1
        w = sh.w / 2
        if not lo:
            s.floor_poly = shapely.difference(sh.gross(0.6), sh.rect(-w, w, self.near, sh.d))
        if not hi:
            s.shaft = True
            s.top_y = self.levels[idx + 1][1]
        s.opts["door_zone"] = sh.rect(-w - 0.35, w + 0.35, -0.35, self.near - 0.05)
        s.opts["stair"] = self
        s.furnish = False
        s.light = False
        return s

    def build(self):
        B, sh = self.B, self.sh
        P = B.palette
        tread, plaster, metal = P["stair_tread"], P["plaster"], P["rail_metal"]
        w = sh.w / 2
        near, C = self.near, B.col
        ttag = TAG["concrete"]
        n_lv = len(self.levels)
        for i, (lv, y0, is_open) in enumerate(self.levels):
            key = lv if lv in B.floors else max([k for k in B.floors if k < lv], default=min(B.floors))
            m = B.mesh(key)
            if i > 0:
                # slab edge and underside of the storey landing above the flight below
                self.fascia(m, plaster, near, y0 - 0.25, y0)
                self.down(m, plaster, -w, w, 0, near, y0 - 0.25)
                if not is_open:                        # roof landing or a closed storey: no slab from the storey itself
                    self.up(m, P["stair_floor"], -w, w, -0.1, near, y0)
                    self.colflat(-w - 0.05, w + 0.05, -0.15, near, y0, ttag)
            if i == n_lv - 1:
                # nothing goes up from here: guard the well
                B.railing(None, sh.P(-w, near - 0.05), sh.P(-GAP / 2, near - 0.05), P.get("stair_rail", "rails"), m, y=y0)
                break
            y1 = self.levels[i + 1][1]
            H = y1 - y0
            _, far, k = landings(B, sh, H)
            rise = H / (2 * k)
            run0 = sh.d - near - far
            n = max(3, math.ceil(rise / 0.18))
            run = min(run0, (n - 1) * 0.30)
            far = sh.d - near - run
            hgt, td = rise / n, run / (n - 1)
            for j in range(2 * k):
                yb = y0 + j * rise
                up = j % 2 == 0
                a0, a1 = (-w, -GAP / 2) if up else (GAP / 2, w)
                self.flight(m, tread, plaster, a0, a1, near if up else sh.d - far, 1 if up else -1, yb, n, hgt, td, i == 0 and j == 0)
                # landing at the end of the flight
                yl = yb + rise
                if up:
                    self.up(m, P["stair_floor"], -w, w, sh.d - far, sh.d, yl)
                    self.down(m, plaster, -w, w, sh.d - far, sh.d, yl - 0.2)
                    self.fascia(m, plaster, sh.d - far, yl - 0.2, yl, -1)
                    self.colflat(-w - 0.05, w + 0.05, sh.d - far, sh.d + 0.05, yl, ttag)
                elif j < 2 * k - 1:
                    self.up(m, P["stair_floor"], -w, w, 0, near, yl)
                    self.down(m, plaster, -w, w, 0, near, yl - 0.2)
                    self.fascia(m, plaster, near, yl - 0.2, yl)
                    self.colflat(-w - 0.05, w + 0.05, -0.05, near, yl, ttag)
                else:
                    self.colflat(a0 - 0.05, a1 + 0.05, near - 0.05, near, yl, ttag)
                # rails on the well side and on the wall
                s = P.get("stair_rail", "rails")
                b0, b1 = (near, near + run) if up else (sh.d - far, near)
                a = -GAP / 2 - 0.035 if up else GAP / 2 + 0.035
                B.railing(None, sh.P(a, b0), sh.P(a, b1), s, m, y=yb + hgt * 0.6, y1=yb + rise + hgt * 0.4)
                aw = -w + 0.07 if up else w - 0.07
                p, q = sh.P(aw, b0), sh.P(aw, b1)
                m.tube(metal, (p[0], yb + hgt + 0.9, p[1]), (q[0], yb + rise + 0.9, q[1]), 0.02, 5, B.stair_grip)
                if B.stair_grip:                              # both ends turn to the wall, brackets between them where there is no window behind
                    glass = [(LineString([u, v]), fl.y + lo, fl.y + hi) for fl in B.floors.values() for u, v, lo, hi, _ in fl.windows]
                    for t in np.linspace(0, 1, max(2, round(run / 1.1)) + 1):
                        c, h, end = p + (q - p) * t, yb + hgt + 0.9 + (rise - hgt) * t, t in (0, 1)
                        g = c + sh.r * (-0.07 if up else 0.07)
                        if end or not any(lo < h < hi and ln.distance(Point(g)) < 0.1 for ln, lo, hi in glass):
                            m.tube(metal, (c[0], h, c[1]), (g[0], h, g[1]), 0.02 if end else 0.008, 5, end)
            # lamps under the landings
            zl = [(sh.P(0, sh.d - far / 2), min(y0 + rise * 2 * k + rise if k == 1 else y1, y1 + 9) - 0.25)]
            c = sh.P(0, near * 0.55)
            self.lamp(c, y1 - 0.25, key)
            if i < n_lv - 2:
                ff = landings(B, sh, self.levels[i + 2][1] - y1)
                c = sh.P(0, sh.d - 0.6)
                self.lamp(c, y1 + (self.levels[i + 2][1] - y1) / (2 * ff[2]) - 0.2, key)
            if i == 0:
                c = sh.P(-w / 2, sh.d - 0.6)
                self.lamp(sh.P(0, sh.d - far * 0.5), y0 + rise - 0.2, key, 1.5)
            self.number(m, lv, y0)
            if not is_open:                            # closed storey: walls of the shaft
                self.shell(m, y0, y1)
        lv, y, is_open = self.levels[-1]
        if is_open:
            fl = B.floors[lv]
            self.lamp(sh.P(0, sh.d * 0.5), fl.y + fl.H, lv)
            self.number(B.mesh(lv), lv, y)

    # -- parts --------------------------------------------------------------------------------------------------------
    def lamp(self, c, y, key, k=2.6):
        B = self.B
        B.prop("light_strip", c[0], c[1], self.sh.yaw, y, key)
        B.light(c[0], y - 0.08, c[1], key, k, 8.0, size=(1.4, 0.12), yaw=self.sh.yaw)

    def number(self, m, lv, y):
        sh, B = self.sh, self.B
        side = sh.P(sh.w / 2 - 0.006, self.near * 0.5)
        text = "B" if lv == 0 else "R" if self.core.roof and y > self.levels[-1][1] - 0.01 else str(lv)
        at = self.faced(lv) if B.stair_look is not None else None
        if at is None:
            B.sign(m, text, side, sh.f * -1, y + 1.75, 0.42, "int_text_accent")
            return
        B.sign(m, text, *at, y + 1.8, 0.42, B.stair_look.get(lv, "int_text_accent"))
        B.sign(m, "STAIR " + B.stair_name(self.core), *at, y + 1.45, 0.1, "int_text_dark")

    def faced(self, lv, need=0.5):
        """(point, direction of reading) in the middle of the widest free piece of the wall that one faces when coming up, or None."""
        from interior_room import Room
        fl, sh = self.B.floors.get(lv), self.sh
        s = next((s for s in fl.spaces if s.opts.get("stair") is self), None) if fl else None
        if s is None:
            return None
        R = Room(fl, s)
        near = [e for e in R.E if e.d @ sh.r < -0.95 and max((p - sh.c) @ sh.f for p in (e.p, e.q)) < 0.15 - sh.d / 2]
        e, a, b = max(R.spots(need, 1.3, 2.1, 0.1, near), key=lambda x: x[2] - x[1], default=(None, 0, 0))
        return (e.at((a + b) / 2, 0.004), e.d) if e else None

    def up(self, m, mat, a0, a1, b0, b1, y):
        q = [self.sh.P(a, b) for a, b in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))]
        m.quad(mat, *[(p[0], y, p[1]) for p in q], (0, 1, 0), ((a0, -b0), (a1, -b0), (a1, -b1), (a0, -b1)))

    def down(self, m, mat, a0, a1, b0, b1, y):
        q = [self.sh.P(a, b) for a, b in ((a0, b1), (a1, b1), (a1, b0), (a0, b0))]
        m.quad(mat, *[(p[0], y, p[1]) for p in q], (0, -1, 0), ((a0, -b1), (a1, -b1), (a1, -b0), (a0, -b0)))

    def fascia(self, m, mat, b, y0, y1, side=1):
        w = self.sh.w / 2
        p, q = self.sh.P(-w, b), self.sh.P(w, b)
        m.vrect(mat, *((q, p) if side > 0 else (p, q)), y0, y1)

    def colflat(self, a0, a1, b0, b1, y, tag):
        q = [self.sh.P(a, b) for a, b in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))]
        self.B.col.quad(*[(p[0], y, p[1]) for p in q], tag)

    def flight(self, m, tread, under, a0, a1, b0, s, y, n, h, td, lowest):
        """n risers from depth b0 in direction s (1 inwards, -1 outwards)."""
        sh = self.sh
        P3 = lambda a, b, yy: (*sh.P(a, b)[:1], yy, *sh.P(a, b)[1:])
        nr = -sh.f * s
        for i in range(n):
            b = b0 + s * i * td
            if i == n - 1:                             # the edge of the floor above lies in this plane: stand just in front of it
                self.up(m, tread, a0, a1, *sorted((b, b - s * LIP)), y + n * h)
                b -= s * LIP
            p, q = sh.P(a0, b), sh.P(a1, b)
            m.vrect(tread, *((p, q) if s > 0 else (q, p)), y + i * h, y + (i + 1) * h)
            if i < n - 1:
                self.up(m, tread, a0, a1, *sorted((b, b + s * td)), y + (i + 1) * h)
        b1, y1 = b0 + s * (n - 1) * td, y + n * h
        run, rise = (n - 1) * td, (n - 1) * h
        L = math.hypot(run, rise)
        # underside
        nn = np.array([sh.f[0] * s * rise, -run, sh.f[1] * s * rise]) / L
        lo, hi = y - 0.16, y1 - h - 0.16
        c = [P3(a0, b0, lo), P3(a1, b0, lo), P3(a1, b1, hi), P3(a0, b1, hi)]
        g = np.cross(np.subtract(c[1], c[0]), np.subtract(c[2], c[0]))
        uv = [(0, 0), (a1 - a0, 0), (a1 - a0, L), (0, L)]
        if g @ nn < 0:
            c, uv = c[::-1], uv[::-1]
        if not lowest:
            m.quad(under, *c, nn, uv)
        # stringer towards the well; on the lowest flight it closes the space underneath
        inner = a1 if s > 0 else a0
        side = sh.r * (1 if s > 0 else -1)
        lo2 = y if lowest else lo
        c = [P3(inner, b0, lo2), P3(inner, b1, y if lowest else hi), P3(inner, b1, y1 + 0.03), P3(inner, b0, y + h + 0.03)]
        uv = [(0, -lo2), (run, -lo2 if lowest else -hi), (run, -y1 - 0.03), (0, -y - h - 0.03)]
        g = np.cross(np.subtract(c[1], c[0]), np.subtract(c[2], c[0]))
        if g @ np.array([side[0], 0, side[1]]) < 0:
            c, uv = c[::-1], uv[::-1]
        m.quad(under, *c, (side[0], 0, side[1]), uv)
        C, t = self.B.col, TAG["concrete"]
        C.steps(P3((a0 + a1) / 2, b0, y), sh.f * s, (a1 - a0) / 2, h, td, n, t, 0.05)
        if lowest:
            C.quad(P3(inner, b0, y), P3(inner, b1, y), P3(inner, b1, y1), P3(inner, b0, y + h), t)
            C.quad(P3(a0, b1, y), P3(a1, b1, y), P3(a1, b1, y1 - 0.2), P3(a0, b1, y1 - 0.2), t)
            p, q = sh.P(a0, b1), sh.P(a1, b1)
            m.vrect(under, *((q, p) if s > 0 else (p, q)), y, y1 - 0.2)

    def shell(self, m, y0, y1):
        """Bare shaft walls where the storey around it is closed."""
        B, sh, w = self.B, self.sh, self.sh.w / 2
        c = [sh.P(-w, 0), sh.P(-w, sh.d), sh.P(w, sh.d), sh.P(w, 0)]
        for i in range(4):
            p, q = c[i], c[(i + 1) % 4]
            m.vrect(B.palette["stair_wall"], *((p, q) if (np.array([-(q - p)[1], (q - p)[0]]) @ (sh.c - p)) > 0 else (q, p)), y0, y1)
            o = (p + q) / 2 - sh.c
            o = o / np.hypot(*o) * 0.1
            B.col.wall(p + o, q + o, y0, y1, 0.2, 0, 0.1, 0.1)


# -- lifts ------------------------------------------------------------------------------------------------------------
# Measures of the cab and its doors: Tools/blender/items_elevators.py. The landing doors stand 0.93 m in front of the cab's middle.
CAB_W, CAB_D, CAB_H, LIFT_DOOR = 1.9, 1.6, 2.4, (1.1, 2.1)
LANDING, FRONT = 0.13, 0.02        # landing doors: from the cab's edge, and behind the inner face of the shaft wall
PIT = 0.14


def lift_stops(B, core):
    """Open storeys that a lift serves, or nothing when there is only one: such a lift stays shut."""
    st = [l for l in core.floors if l in B.floors]
    return st if len(st) > 1 else []


def lift_name(B, core):
    ls = [c for c in B.cores if c.kind == "elevator"]
    return chr(65 + next(i for i, c in enumerate(ls) if c is core))


def lifts(B, fl, cores):
    """Shafts of the lifts: open from the lowest to the highest stop. The game draws the cab and all doors, the frame is ours."""
    shut, wells = [], []
    for c in cores:
        if fl.level not in c.floors:
            continue
        sh, stops = Shaft(B, c), lift_stops(B, c)
        if not stops:
            shut.append(sh.gross())
            p = sh.P(0, -SHAFT - 0.001)
            fl.fittings.append(lambda f, p=p, y=sh.yaw: B.prop("elevator_doors", p[0], p[1], y + math.pi, f.y, f.level))
            continue
        if not stops[0] <= fl.level <= stops[-1]:
            shut.append(sh.gross())
            continue
        see = getattr(B, "glass_lifts", None)                   # storeys on which the shafts are glazed
        s = fl.add(sh.gross(), "elevator", "Elevator " + lift_name(B, c), void=True, shaft=fl.level != stops[-1], wall_t=SHAFT, ceil_h=0, furnish=False, light=False,
                   base="", wall="metal_white" if see else "cmu_painted", opts=dict(lift=(c, sh), glass_top=99, see=bool(see) and fl.level in see))
        if s is not None:
            wells.append(s)
    # close narrow gaps between the shafts and next to the outer wall
    all_ = shut + [s.poly for s in wells]
    if all_:
        u = shapely.union_all(all_)
        g = shapely.difference(u.buffer(0.16, join_style="mitre").buffer(-0.16, join_style="mitre"), u.buffer(0.002, join_style="mitre"))
        for p in shut + [q for q in getattr(g, "geoms", [g]) if q.geom_type == "Polygon" and q.area > 0.02]:
            fl.add(p, "solid", "Elevators", solid=True, wall_t=SHAFT)


def lift_landings(B, fl, depth=1.5):
    """The place before a lift door is one space. A room that reaches in front of the door gives that corner to the passage, and where a
    corridor and a lobby meet there, the lobby gets the whole width of the shaft."""
    from interior_model import CIRCULATION
    for s in [s for s in fl.spaces if "lift" in s.opts]:
        sh = s.opts["lift"][1]
        half, wide, front = LIFT_DOOR[0] / 2 + 0.12, sh.w / 2 + SHAFT / 2, -SHAFT / 2
        near = sh.rect(-half, half, front - 0.25, front)
        cand = [(o, shapely.intersection(o.poly, near).area / near.area) for o in fl.spaces
                if o is not s and not (o.solid or o.void or o.type in ("stair", "elevator")) and o.poly.intersects(near)]
        cand = [c for c in cand if c[1] > 0.02]
        if not cand or len(cand) == 1 and cand[0][1] > 0.9999:
            continue
        ways = [c for c in cand if c[0].type in CIRCULATION]
        host = max(ways or cand, key=lambda c: (bool(ways) and c[0].type != "corridor", c[1]))[0]
        strip = sh.rect(-wide, wide, front - 0.25, front)
        got = [multi(polygons(shapely.difference(strip, shapely.union_all([o.poly for o in fl.spaces]), grid_size=1e-3)))]      # a crack that no space has
        for o in [o for o in fl.spaces if o is not host and o is not s and not (o.solid or o.void or o.type in ("stair", "elevator"))]:
            way = o.type in CIRCULATION and host.type in CIRCULATION
            g = sh.rect(-wide, wide, front - 3.2, front) if way else sh.rect(-half, half, front - depth, front)
            g = multi(polygons(shapely.intersection(o.poly, g, grid_size=1e-3)))
            if g.area < 1e-3 or way and not any(o is c for c, _ in cand):
                continue
            rest = sorted(clean(shapely.difference(o.poly, g, grid_size=1e-3)), key=lambda r: -r.area)
            if rest and rest[0].area > 0.5 * o.poly.area:
                o.poly = rest[0]
                got += [g] + rest[1:]
        host.poly = max(clean(shapely.union_all([host.poly] + got, grid_size=1e-3)), key=lambda r: r.area)


def _front(fl, s, sh):
    """The wall that a landing door goes into and the place along it. Pieces in one line become one wall if the spaces before them are open to
    each other."""
    p, h = sh.P(0, -SHAFT / 2), LIFT_DOOR[0] / 2 + 0.02
    row = [w for w in fl.walls if w.a is not None and s in (w.a, w.b) and w.style in ("wall", "glass") and abs((p - w.p) @ w.n) <= 0.04 and abs(w.d @ sh.r) >= 0.99]
    for w in row:
        t = float((p - w.p) @ w.d)
        if h <= t <= w.L - h:
            return w, t
    far = lambda w: w.b if w.a is s else w.a
    span = lambda w: sorted((float((w.p - p) @ sh.r), float((w.q - p) @ sh.r)))
    row = sorted((w for w in row if span(w)[0] < h and span(w)[1] > -h and not (far(w).solid or far(w).void)), key=span)
    if not row or span(row[0])[0] > -h or span(row[-1])[1] < h:
        return None
    for v, w in zip(row, row[1:]):
        if span(w)[0] - span(v)[1] > 0.02 or far(v) is not far(w) and fl.relation(far(v), far(w)) != "open":
            return None
    k = max(row, key=lambda w: w.L)
    ends = sorted(((float((x - p) @ k.d), i, j) for j, w in enumerate(row) for i, x in enumerate((w.p, w.q))))
    (_, i0, j0), (_, i1, j1) = ends[0], ends[-1]
    new = type(k)((row[j0].p, row[j0].q)[i0], (row[j1].p, row[j1].q)[i1], k.a, k.b, max(w.t for w in row), k.style)
    new.ext, new.cut = [row[j0].ext[i0], row[j1].ext[i1]], [row[j0].cut[i0], row[j1].cut[i1]]
    fl.walls = [new if w is k else w for w in fl.walls if w is k or not any(w is v for v in row)]
    return new, float((p - new.p) @ new.d)


def lift_openings(B, fl):
    """Cuts the landing openings, once the walls are known."""
    for s in fl.spaces:
        if "lift" not in s.opts:
            continue
        core, sh = s.opts["lift"]
        best = _front(fl, s, sh)
        o = best and (best[0].b if best[0].a is s else best[0].a)
        if best is None or o.solid or o.void:
            fl.problems.append(f"{s.name} opens into {o if best else 'the end of a wall'}")
            continue
        w, t = best
        w.ops.append(type(w).Op(t - LIFT_DOOR[0] / 2, t + LIFT_DOOR[0] / 2, 0.0, LIFT_DOOR[1], "lift"))
        w.ops[-1].info = sh
        if s.opts.get("see"):                                   # every side but the door side is glass
            for v in fl.walls:
                if v is not w and v.a is not None and v.style == "wall" and s in (v.a, v.b) and not (v.a.solid or v.b.solid) and (v.a.void or v.b.void or v.a.group == v.b.group or "circ" in (v.a.group, v.b.group)):
                    v.style = "glass"
        B.lift_at.setdefault(id(core), {})[fl.level] = o
        B.lift_wells[id(core), fl.level] = s


def lift_shells(B):
    """Pit, the shaft through closed storeys, thresholds and the frames of the landings."""
    for c in B.cores:
        at = B.lift_at.get(id(c)) if c.kind == "elevator" else None
        if not at:
            continue
        sh, w, stops = Shaft(B, c), None, sorted(at)
        w, lv = sh.w / 2, lift_stops(B, c)
        ring = [sh.P(-w, 0), sh.P(-w, sh.d), sh.P(w, sh.d), sh.P(w, 0)]

        def walls(m, y0, y1, solid):
            for i in range(4):
                p, q = ring[i], ring[(i + 1) % 4]
                m.vrect("cmu_painted", *((p, q) if (np.array([-(q - p)[1], (q - p)[0]]) @ (sh.c - p)) > 0 else (q, p)), y0, y1)
                if solid:
                    o = (p + q) / 2 - sh.c
                    o = o / np.hypot(*o) * 0.1
                    B.col.wall(p + o, q + o, y0, y1, 0.2, 0, 0.1, 0.1)
        y0, m = B.floors[lv[0]].y, B.mesh(lv[0])
        well = B.lift_wells.get((id(c), lv[0]))                  # as wide as the shaft above it, whose walls may be thinner here and there
        g = well.net if well is not None and well.net is not None else sh.rect(-w, w, 0, sh.d)
        rim = np.array(shapely.geometry.polygon.orient(g, 1.0).exterior.coords)
        for p, q in zip(rim[:-1], rim[1:]):
            m.vrect("cmu_painted", *((p, q) if (np.array([-(q - p)[1], (q - p)[0]]) @ (sh.c - p)) > 0 else (q, p)), y0 - PIT, y0)
        m.flat("concrete_smooth", g, y0 - PIT, True)
        B.col.flat(g, y0 - PIT, TAG["concrete"])
        for l in range(lv[0] + 1, lv[-1]):
            f = B.closed.get(l)
            if f is not None:
                up = B.floors.get(l + 1) or B.closed.get(l + 1)
                walls(B.mesh(max(k for k in B.floors if k < l)), f.y, up.y, True)
        for l in stops:
            y = B.floors[l].y
            p = sh.P(0, -SHAFT)
            B.prop("elevator_frame", p[0], p[1], sh.yaw + math.pi, y, l)
            B.col.flat(sh.rect(-LIFT_DOOR[0] / 2, LIFT_DOOR[0] / 2, -0.12, 0.08), y, TAG["metal"])


def lift_defs(B):
    """ElevatorDef of every lift, in world coordinates."""
    out = []
    for c in B.cores:
        at = B.lift_at.get(id(c)) if c.kind == "elevator" else None
        if not at or len(at) < 2:
            continue
        sh = Shaft(B, c)
        k = min(1.0, (sh.w - 0.06) / (CAB_W + 0.1))
        depth = min(CAB_D, sh.d - 0.12)
        p = B.frame.world(sh.P(0, FRONT + LANDING + depth / 2))
        yaw = (sh.yaw + math.pi + B.frame.theta + math.pi) % (2 * math.pi) - math.pi
        lv = sorted(at)
        out.append(dict(id=len(out), name="Elevator " + lift_name(B, c), position=[round(float(p[0]), 4), round(B.floors[lv[0]].y, 4), round(float(p[1]), 4)],
                        yaw=round(float(yaw), 5), width=round(CAB_W * k, 3), depth=round(depth, 3), height=CAB_H, doorWidth=LIFT_DOOR[0],
                        stops=[dict(level=l, name=B.level_name(l), y=round(B.floors[l].y, 4)) for l in lv]))
    return out
