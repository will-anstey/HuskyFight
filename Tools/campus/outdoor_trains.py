"""Moving trains (docs/FEEDBACK.md, section 7): the light rail in Huntington Avenue with rails, sleepers and overhead line, and the
timetable of every track for campus.json."""
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point

import outdoor_frame as F
from outdoor_mesh import dir_yaw
from outdoor_osm import resample
from outdoor_parts import rail, unit
from outdoor_rail import TIE

L0, LD = ("tile", "rail"), ("tile", "rail detail")
WIRE = 4.14                      # contact wire above the rails; the current collector of train_green_car ends at 4.11 m
GAP = 0.05
# length over the couplers, half width, height
SIZE = {"train_green_car": (23.24, 1.50, 4.11), "train_orange_car": (20.73, 1.43, 3.70), "train_commuter_car": (26.76, 1.57, 4.74)}
WEST = -640.0                    # western edge of the ground tiles; the avenue continues in outdoor_far.py
CARS = {"orange1": 6, "orange2": 6, "rail1": 6, "rail2": 6, "rail3": 4}
PORTAL = 96.0                    # length of the path of the light rail behind the first point of its tracks in the tunnel


def hidden_steps(cars, mesh):
    """Metres behind the mouth of a tunnel at which the path of a train has points. The whole train sets off 30 m behind the wide part."""
    from outdoor_rail import CURTAIN
    return np.arange(6.0, CURTAIN + cars * (SIZE[mesh][0] + GAP) + 48, 6.0)


def even(v, n):
    """Moving average over n points that keeps the ends."""
    k = np.ones(2 * n + 1) / (2 * n + 1)
    return np.convolve(np.r_[np.repeat(v[:1], n), v, np.repeat(v[-1:], n)], k, "valid")


def to_west(p):
    """The part of a track on the ground tiles, ending exactly at their western edge."""
    k = np.flatnonzero(p[:, 0] > WEST)
    if k[-1] + 1 >= len(p):
        return p
    a, b = p[k[-1]], p[k[-1] + 1]
    return np.r_[p[k], [a + (b - a) * (a[0] - WEST) / (a[0] - b[0])]]


class Trains:
    def __init__(self, scene, layout, rail):
        self.S, self.l, self.rail = scene, layout, rail
        wn, en, ws, es, L = rail.portal_geo
        self.o, self.d, self.L = (wn + ws) / 2, unit((en + es) / 2 - (wn + ws) / 2), L
        layout.posts = []
        layout.train_zone = shapely.union_all([LineString(t).buffer(1.5 + 0.4) for t in layout.tram])

    def build(self):
        self.track()
        self.overhead()

    # ---- heights ---------------------------------------------------------------------------------------------------
    def ramp(self, p):
        """Metres into the tunnel ramp, negative in the street."""
        return (np.asarray(p) - self.o) @ self.d

    def y(self, p):
        """Top of the rails."""
        s = self.ramp(p)
        street = self.l.terrain.at(p[:, 0], p[:, 1]) + F.TRAM_RAIL
        return np.where(s > 0, self.rail.portal_y(np.minimum(s, self.L), p) + 0.16, street)

    # ---- rails -----------------------------------------------------------------------------------------------------
    def track(self):
        S, l = self.S, self.l
        bed = shapely.union_all([r.vis for r in l.ground.regions if r.name == "tram_bed"]).buffer(-0.12)
        shapely.prepare(bed)
        for name, t in l.tram_tracks.items():
            p = t if name == "store" else np.r_[[t[0] + self.d * 27], t]
            p = to_west(p)
            q = resample(p, 3.0)[0]
            y = self.y(q)
            for d in (-0.7525, 0.7525):
                rail(S, L0, q, y, d, 0.150)
            c, tan, _ = resample(p, 0.76)
            k = shapely.contains_xy(bed, c[:, 0], c[:, 1]) | (self.ramp(c) > 0.5)
            k &= c[:, 0] > WEST
            if name == "store":
                k &= shapely.distance(shapely.union_all([LineString(l.tram_tracks[n]) for n in ("west", "east")]), shapely.points(c)) > 2.7
            c, tan = c[k], tan[k]
            base = self.y(c) - 0.150 - (self.rail_floor() + TIE)      # flush with the ballast
            self.rail.ties(c, np.arctan2(tan[:, 0], -tan[:, 1]), base)

    @staticmethod
    def rail_floor():
        return F.BALLAST

    # ---- overhead line ---------------------------------------------------------------------------------------------
    def overhead(self):
        """Contact wires on cross spans between posts at both edges of the reservation."""
        S, l = self.S, self.l
        W, E = l.tram_tracks["west"], l.tram_tracks["east"]
        wires = {}
        for n, t in (("west", W), ("east", E)):
            p = np.r_[[t[0] + self.d * 26], t]
            q = resample(to_west(p), 8.0)[0]
            wires[n] = LineString(t)
            y = even(self.y(q), 1) + WIRE
            S.tube(LD, "metal_black", np.c_[q[:, 0], y, q[:, 1]], 0.012, 4, caps=False)
            k = self.ramp(q) < 4
            sag = 0.62 + 0.16 * np.cos(np.arange(len(q)) * 2 * math.pi / 4)
            S.tube(LD, "metal_black", np.c_[q[:, 0], y + sag, q[:, 1]][k], 0.010, 4, caps=False)
        isl = l.track_islands
        panels = shapely.union_all([r.vis for r in l.ground.regions if r.name in ("track_panel", "road", "ramp", "tactile", "crosswalk", "median_walk_cross")]).buffer(0.35)
        shapely.prepare(panels)
        cen = resample(W, 1.0)[0]
        cen = cen[(self.ramp(cen) < -3) & (cen[:, 0] > WEST + 4)]
        i, n = 0, len(cen)
        while i < n - 2:
            best = None
            for k in sorted(range(-9, 10), key=abs):
                j = i + k
                if not 1 <= j < n - 1:
                    continue
                a = cen[j]
                t = unit(cen[j + 1] - cen[j - 1])
                r = np.array([-t[1], t[0]])                     # outbound: right is north
                b = np.array(wires["east"].interpolate(wires["east"].project(Point(a))).coords[0])
                ends = []
                for c, sg in ((a, 1), (b, -1)):
                    v = r * sg
                    hit = LineString([c + v * 1.0, c + v * 9]).intersection(isl.boundary)
                    e = min((np.linalg.norm(np.array(g.coords[0]) - c) for g in shapely.get_parts(hit) if g.geom_type == "Point"), default=0.0)
                    o = min(max(2.05, e - 0.32), 3.6)
                    q = c + v * o
                    ok = e >= o + 0.2 and isl.contains(Point(q)) and not shapely.contains_xy(panels, *q)
                    ends.append(q if ok else None)
                score = sum(e is not None for e in ends)
                if score and (best is None or score > best[0]):
                    best = (score, j, a, b, t, r, ends)
                if score == 2:
                    break
            if best is None:
                i += 6
                continue
            _, j, a, b, t, r, ends = best
            self.span(a, b, t, r, ends)
            i = j + 30
        # in the ramp the wires hang from beams between the walls
        wn, en, ws, es, L = self.rail.portal_geo
        for s in (14, 34, 54, 74, 94):
            p, q = wn + (en - wn) * s / L, ws + (es - ws) * s / L
            y = float(self.rail.portal_y(s, (p + q) / 2)) + 0.16 + WIRE
            top = [float(max(l.terrain.at(*v), F.ROAD)) + 0.94 for v in (p, q)]
            h = max(y + 0.5, max(top) + 0.12)
            n = unit(q - p)
            S.beam(LD, "metal_galvanized", (p[0] - n[0] * 0.15, h, p[1] - n[1] * 0.15), (q[0] + n[0] * 0.15, h, q[1] + n[1] * 0.15), 0.14, 0.2)
            for v, g in ((p, top[0]), (q, top[1])):
                if h - g > 0.2:
                    S.box(LD, "metal_galvanized", (v[0], (h + g) / 2, v[1]), (0.07, (h - g) / 2, 0.07), yaw=dir_yaw(*self.d))
            for w in wires.values():
                c = np.array(w.interpolate(w.project(Point((p + q) / 2))).coords[0])
                S.box(LD, "metal_grey", (c[0], (h + y) / 2, c[1]), (0.018, (h - y) / 2, 0.018), skip="-y+y")

    def span(self, a, b, t, r, ends):
        S, l = self.S, self.l
        y = float(self.y(np.array([a]))[0])
        top = y + WIRE + 1.55
        have = [e for e in ends if e is not None]
        for e in have:
            g = float(l.terrain.at(*e))
            S.tube(L0, "metal_black", [(e[0], g - 0.3, e[1]), (e[0], top + 0.45, e[1])], 0.095, 10)
            S.tube(L0, "metal_black", [(e[0], g - 0.3, e[1]), (e[0], g + 0.55, e[1])], 0.15, 10, caps=False)
            S.cbox(L0[0], (e[0], (g + top) / 2, e[1]), (0.09, (top - g) / 2, 0.09), 0.0, "metal")
            l.posts.append((float(e[0]), float(e[1]), 0.45))
        if len(have) == 2:
            S.tube(LD, "metal_black", [(have[0][0], top, have[0][1]), (have[1][0], top, have[1][1])], 0.012, 4, caps=False)
            arm = top
        else:
            e = have[0]
            far = b if ends[0] is not None else a
            u = unit(far - e)
            S.tube(LD, "metal_black", [(e[0], top - 0.1, e[1]), (far[0] + u[0] * 0.5, top, far[1] + u[1] * 0.5)], 0.045, 8)
            S.tube(LD, "metal_black", [(e[0], top + 0.4, e[1]), (far[0], top, far[1])], 0.010, 4, caps=False)
            arm = top - 0.04
        for c in (a, b):
            S.box(LD, "metal_grey", (c[0], (arm + y + WIRE) / 2, c[1]), (0.016, (arm - y - WIRE) / 2, 0.016), yaw=dir_yaw(*t), skip="-y+y")

    # ---- timetable -------------------------------------------------------------------------------------------------
    def hidden(self, track, end, cars, mesh):
        """The path in a tunnel: long enough for a whole train out of sight, and falling so that no roof reaches the ground above."""
        from outdoor_rail import dive
        s = hidden_steps(cars, mesh)
        p = self.rail.tail(track, end)[(s / 2).astype(int)]
        return np.c_[p[:, 0], F.RAIL - dive(s), p[:, 1]]

    def lines(self):
        l = self.l
        out = []
        # railway cut
        for track, mesh, cars, line, name, sg, speed, headway, offset, stop in (
                ("orange1", "train_orange_car", 6, "orange", "Orange Line to Oak Grove", 1, 15.0, 45.0, 6.0, (92.6, 11.0)),
                ("orange2", "train_orange_car", 6, "orange", "Orange Line to Forest Hills", -1, 15.0, 45.0, 28.0, (-31.8, 11.0)),
                ("rail2", "train_commuter_car", 6, "commuter", "Commuter Rail to South Station", 1, 30.0, 100.0, 20.0, None),
                ("rail1", "train_commuter_car", 6, "commuter", "Commuter Rail to Providence", -1, 30.0, 100.0, 70.0, None),
                ("rail3", "train_commuter_car", 4, "commuter", "Commuter Rail to Needham Heights", -1, 19.0, 200.0, 120.0, (-30.5, 16.0))):
            p = l.tracks[track]
            p = np.r_[p[:1], p[3:-3:3], p[-1:]]
            a, b = self.hidden(track, 0, cars, mesh), self.hidden(track, -1, cars, mesh)
            q = np.r_[a[::-1], np.c_[p[:, 0], np.full(len(p), F.RAIL), p[:, 1]], b]
            q = q if sg > 0 else q[::-1]
            stops = [] if stop is None else [(self.along(q, F.st(stop[0], float(F.to_st(*np.array(F.st(stop[0], 0)))[1])), l.tracks[track]), stop[1])]
            out.append(self.entry(line, name, q, cars, mesh, speed, headway, offset, stops))
        # light rail
        d = self.d
        for track, name, plats, offset in (("west", "Green Line to Heath Street", (117737240, 534711751), 4.0), ("east", "Green Line to Medford/Tufts", (117737230, 534711754), 24.0)):
            t = l.tram_tracks[track]
            p = np.r_[t[::3], t[-1:]] if (len(t) - 1) % 3 else t[::3]
            s = np.arange(PORTAL, 0.0, -6.0)[:, None]
            p = np.r_[t[0] + d * s, p]
            y = even(self.y(p), 1)
            q = np.c_[p[:, 0], y, p[:, 1]]
            q = q if track == "west" else q[::-1]
            line = LineString(q[:, [0, 2]])
            stops = []
            for w, g in l.platforms:
                if w.id in plats:
                    v = [line.project(Point(c)) for c in np.array(g.exterior.coords)]
                    stops.append([w.id, min(v), max(v)])
            train = 2 * (SIZE["train_green_car"][0] + GAP)
            res = []
            for i, dwell in zip(plats, (12.0, 9.0)):
                v = [x for x in stops if x[0] == i]
                if v:
                    a, b = min(x[1] for x in v), max(x[2] for x in v)
                    res.append((min(b - 2.5, (a + b) / 2 + train / 2 + 14), dwell))
            out.append(self.entry("green", name, q, 2, "train_green_car", 11.0, 45.0, offset, sorted(res)))
        return out

    @staticmethod
    def along(q, p, track):
        """Metres along the path q beside the point p."""
        return LineString(q[:, [0, 2]]).project(Point(p))

    @staticmethod
    def entry(line, name, q, cars, mesh, speed, headway, offset, stops):
        # distances are measured in space, because the paths fall in the tunnels
        flat = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[:, [0, 2]], axis=0), axis=1))]
        full = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        return dict(line=line, name=name, path=[[round(float(v), 3) for v in p] for p in q], cars=cars, mesh=mesh, carLength=SIZE[mesh][0], gap=GAP, speed=speed,
                    headway=headway, offset=offset, stops=[dict(at=round(float(np.interp(s, flat, full)), 2), dwell=d) for s, d in stops])
