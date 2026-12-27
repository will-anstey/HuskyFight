"""Fills the ground partition: holes, markings, roads, kerbs, paving, lawns and beds, in order of priority."""
import math
from collections import defaultdict

import numpy as np
import shapely
from shapely import STRtree, affinity
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box

import outdoor_frame as F
import neighbours
import outdoor_bridge
import outdoor_court
import outdoor_matthews
import outdoor_places
import outdoor_play
import outdoor_roads as roads
import outdoor_ruggles
import outdoor_sites as S
from outdoor_ground import X0, X1, Z0, Z1, Ground, Terrain
from outdoor_osm import smooth
from outdoor_parts import unit
from outdoor_sites import ASPH, BRICK, CONC, HERR, DIRT, LAWN, MULCH, PAVER, SAND, STONE, TURF, WORN

WHITE, YELLOW, BUS_RED, BIKE_GREEN = "road_marking_white", "road_marking_yellow", "world_bus_lane_red", "world_bike_green"
ROAD = F.ROAD
UPPER_WAYS = {1487859665, 1487859666, 1486236698, 301733864, 301733868}
TAG = {HERR: "brick", BRICK: "brick", CONC: "concrete", PAVER: "concrete", ASPH: "asphalt", WORN: "asphalt", LAWN: "grass", MULCH: "dirt", DIRT: "dirt", TURF: "grass", STONE: "concrete",
       SAND: "dirt", "gravel_ballast": "dirt", "tactile_yellow": "plastic", "water": "water", "track_rubber": "plastic",
       "world_play_blue": "plastic", "world_play_green": "plastic", "world_play_sand": "plastic"}


NOT_BUILT = ("construction", "roof", "no", "service", "toilets", "outbuilding", "train_station")        # the last ones as in neighbours.py


def parts(g, area=0.0):
    return [p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and p.area > area]


def union(gs):
    return shapely.union_all([g if g.is_valid else g.buffer(0) for g in gs])


def closed(gs, gap=0.35):
    """Union of footprints without the slits between buildings that touch."""
    g = union(gs)
    return union([g, g.buffer(gap, join_style="mitre").buffer(-gap, join_style="mitre")])


def angle_of(line):
    """Pattern angle of a street or path: its main direction."""
    c = np.asarray(line.coords)
    d = c[-1] - c[0]
    if np.linalg.norm(d) < 0.3 * line.length:
        d = c[len(c) // 2] - c[0]
    a = math.atan2(d[1], d[0])
    return round(((a + math.pi / 2) % math.pi - math.pi / 2) / 0.05) * 0.05


class Layout:
    """All outdoor polygons that later stages (streets, furniture, map) need as well."""

    def __init__(self, osm, plans):
        self.osm, self.plans = osm, plans
        self.station = plans.get("ruggles_station")
        self._buildings()
        self._corridor()
        self._terrain()
        self._streets()

    # ---- solids ----------------------------------------------------------------------------------------------------
    def _buildings(self):
        plans = {k: p for k, p in self.plans.items() if k != "ruggles_station"}
        self.campus = closed([p.footprint for p in plans.values()])
        self.aprons = [(p, a) for p in plans.values() for a in p.aprons]
        for p in plans.values():                          # lanes through a ground floor: their mouths are kept free and paved like landings
            for g in p.spec.get("passages") or ():
                c = np.array(g.minimum_rotated_rectangle.exterior.coords)[:4]
                c = c if np.linalg.norm(c[1] - c[0]) < np.linalg.norm(c[2] - c[1]) else np.roll(c, -1, 0)
                u = (c[2] - c[1]) / np.linalg.norm(c[2] - c[1]) * 7.0
                self.aprons += [(p, q) for q in parts(Polygon([c[0] - u, c[1] - u, c[2] + u, c[3] + u]).difference(p.footprint.buffer(0.02)), 2.0)]
        campus_tree = self.campus.buffer(0.5)
        # exactly the volumes that neighbours.py builds; those far outside have no collision, so the ground goes on below them
        self.masses = neighbours.masses(self.plans)
        self.other_list = [m.poly for m in self.masses]
        self.others = closed(self.other_list).difference(campus_tree)
        # covered strips below an upper storey whose ground floor stands back: the outline goes along the storey above, but one walks there
        self.recess = []
        for p in plans.values():
            if p.bands and not p.spec.get("passages"):
                own = union(list(p.aprons))                                                  # a raised terrace has its own floor
                d = p.footprint.difference(p.bands[0].polygon.buffer(0.02, join_style="mitre")).buffer(-0.15, join_style="mitre").buffer(0.15, join_style="mitre")
                self.recess += [g for g in parts(d, 0.5) if own.is_empty or g.distance(own) > 0.5]
        self.footprints = union([p.footprint for p in plans.values()]).difference(union([g.buffer(0.03, join_style="mitre") for g in self.recess]))
        self.near_others = union([m.poly for m in self.masses if m.near])
        self.solid = union([self.campus, self.others])

    def _corridor(self):
        self.nw, self.se, self.cut = F.corridor(self.osm)
        self.tracks = F.tracks(self.osm)
        self.platform2 = np.array([F.st(92.6, 38.1)] + [tuple(p) for p in self.osm.way(1489633141).pts] + [(125.0, 84.2), (134.1, 74.0)])
        self.busway = F.Ribbon(F.UPPER, F.BUS_HALF + 0.35)
        # The strip between the busway and the tracks in front of the station is solid up to the busway, apart from the way in.
        block = F.srect(-3.0, 124.0, -19.0, -2.4)
        self.passage = union([F.srect(F.PASSAGE[0], F.PASSAGE[1], -21.0, -8.0), F.srect(*F.LOBBY)])
        # North-east of the station the bank reaches from the busway to the retaining wall of the tracks.
        w = self.nw
        i, j = int(np.argmin(np.hypot(*(w - (-56.3, 225.2)).T))), int(np.argmin(np.hypot(*(w - (-4.4, 173.2)).T)))
        c = self.busway.xz
        a, b = int(np.argmin(np.hypot(*(c - (-66.0, 218.3)).T))), int(np.argmin(np.hypot(*(c - (-15.0, 170.0)).T)))
        bank = Polygon(np.r_[w[i:j + 1], c[a:b + 1][::-1]])
        self.bank = bank if bank.is_valid else bank.buffer(0)
        self.bus_solid = union([self.busway.poly(), block, self.bank]).difference(self.passage).buffer(-0.12)
        # Green Line portal and the Huntington Avenue underpass
        self.portal = Polygon(F.PORTAL)
        self.underpass = Polygon([(204.6, -330.5), (271.4, -405.3), (276.4, -403.0), (282.3, -395.5), (210.4, -315.3)])

    def _terrain(self):
        fens = max((f.poly for f in self.osm.all if f["name"] == "Back Bay Fens"), key=lambda g: g.area)
        ruggles = Polygon([(-176, 332), (-140, 338), (-128, 352), (-104, 372), (-92, 392), (-112, 436), (-140, 470), (-190, 520), (-330, 620), (-330, 470), (-232, 372)])
        mass = Polygon([(330, -380), (365, -352), (398, -300), (384, -262), (418, -240), (452, -262), (520, -206), (536, -224), (470, -300), (420, -350), (372, -404), (346, -404)])
        cut = union([self.cut, self.portal.buffer(1), self.underpass.buffer(1)])
        flat = union([self.campus, self.station.footprint.buffer(-8) if self.station else Polygon()])
        self.fens = fens
        self.water = union([Polygon(smooth(np.r_[p, p[:1]], 2, 5.0)) for p in S.WATER])
        self.terrain = Terrain(flat, self.others, cut, raised=[ruggles, mass], sunken=[fens.buffer(-14)], level=[(self.water, -2.45)])

    # ---- streets ---------------------------------------------------------------------------------------------------
    def _streets(self):
        self.roads = [r for r in roads.load_roads(self.osm) if r.way.id not in UPPER_WAYS]
        self.asphalt, self.islands = roads.carriageways(self.roads)
        # the bus lane from Columbus Avenue ends at the side of the ramp, which is as low as the street there
        b = self.busway
        i, j = (int(np.argmin(np.hypot(*(b.xz - q).T))) for q in ((32.0, 200.6), (14.0, 231.0)))
        low = Polygon(np.r_[b.edge(-F.BUS_HALF)[i:j], b.edge(F.BUS_HALF)[i:j][::-1]])
        self.asphalt = self.asphalt.difference(low)
        self.bus_solid = union([self.bus_solid.difference(self.asphalt.buffer(0.02)), low])      # up to the edge there: no kerb between the two
        # both ends of the busway meet the streets
        b, k = self.busway, F.ROAD
        for i, reach in ((0, 46.0), (-1, 16.0)):
            t = np.clip(np.abs(b.s - b.s[i]) / reach, 0, 1)
            b.y = b.y + (float(self.terrain.at(*b.xz[i])) + k - b.y[i]) * (1 - t * t * (3 - 2 * t))
        t = np.clip((b.s - 334.0) / 9.0, 0, 1)                    # level with the street from the junction on
        b.y = b.y * (1 - t) + (self.terrain.at(b.xz[:, 0], b.xz[:, 1]) + k) * t
        self.junctions = self._junctions()
        self.crossings = self._crossings()
        self.exits = self._exits()

    def _exits(self):
        """Stairs out of the rail cut: pits beside the retaining walls on both sides, about every 90 m."""
        out = []
        ap = [a for _, a in self.aprons]
        hall = F.srect(-60, 126, -22, 80)
        bad = union([self.solid.buffer(1.5), self.asphalt.buffer(1.2), self.bus_solid.buffer(1.2), union(ap).buffer(0.6), self.underpass, F.srect(-56, 93, -22, 80)] + [
            LineString(p).buffer(2.4) for p in S.BRIDGES])
        for side, line, sg in (("nw", self.nw, -1), ("se", self.se, 1)):
            ls = LineString(line)
            for target in np.arange(40, ls.length - 25, 88):
                for off, flip in sorted(((o, f) for o in np.arange(-41, 42, 2.0) for f in (1, -1)), key=lambda v: abs(v[0]) + (v[1] < 0) * 0.5):
                    s0 = target + off
                    if not 12 < s0 < ls.length - 12:
                        continue
                    p, q = np.array(ls.interpolate(s0).coords[0]), np.array(ls.interpolate(s0 + flip * 9).coords[0])
                    t = (q - p) / np.linalg.norm(q - p)
                    part = shapely.ops.substring(ls, *sorted((s0 - flip * 1.5, s0 + flip * 9)))
                    if max(LineString([p - t * 3, q + t * 3]).distance(Point(c)) for c in part.coords) > 0.12:
                        continue
                    n = np.array([-t[1], t[0]]) * sg * flip              # away from the tracks
                    at = lambda u, v: tuple(p + t * u + n * v)
                    low = F.HIGH_PLATFORM if side == "se" and Point(p).distance(LineString(self.platform2)) < 6 else F.BALLAST
                    top = float(self.terrain.at(*at(7, 1)))
                    rise = top - low
                    k = max(2, math.ceil(rise / 0.18))
                    L = 1.6 + (k - 1) * 0.28
                    hole = Polygon([at(-0.3, -0.02), at(L, -0.02), at(L, 2.1), at(-0.3, 2.1)])
                    pad = Polygon([at(L - 0.02, -0.5), at(L + 2.2, -0.5), at(L + 2.2, 2.3), at(L - 0.02, 2.3)])
                    if hole.buffer(0.9).intersects(bad) or pad.buffer(0.3).intersects(bad) or hall.contains(Point(p)):
                        continue
                    if any(np.linalg.norm(p - e["p"]) < 45 for e in out if e["side"] == side):
                        continue
                    out.append(dict(side=side, p=p, t=t, n=n, L=L, risers=k, low=low, top=top, hole=hole, pad=pad, s=s0, flip=flip))
                    break
        return out

    def _junctions(self):
        """Where two different streets overlap: no lane markings there."""
        polys = [r.poly() for r in self.roads]
        tree = STRtree(polys)
        out = []
        for i, r in enumerate(self.roads):
            for j in tree.query(polys[i], predicate="intersects"):
                q = self.roads[j]
                if j > i and (q.name != r.name or not r.name):
                    g = polys[i].intersection(polys[j])
                    if g.area > 6:
                        out.append(g.convex_hull.buffer(1.6))
        return union(out) if out else Polygon()

    def _crossings(self):
        """Marked and unmarked pedestrian crossings: dict(line, dir, width, style, signal, ends)."""
        out = []
        edge = self.asphalt.boundary
        for w in self.osm.ways:
            if w["footway"] != "crossing" or w["tunnel"] == "yes" or (w["layer"] or "0") not in ("0", "1"):
                continue
            m = w["crossing:markings"]
            for seg in shapely.get_parts(w.line.intersection(self.asphalt)):
                if seg.geom_type != "LineString" or seg.length < 2.4:
                    continue
                a, b = np.array(seg.coords[0]), np.array(seg.coords[-1])
                l = np.linalg.norm(b - a)
                if l < 2.4 or l > 34:
                    continue
                d = (b - a) / l
                style = "none" if m in (None, "no") and w["crossing"] in (None, "unmarked") else "lines" if m == "lines" else "ladder"
                if style == "ladder" and math.hypot((a + b)[0] / 2 + 34, (a + b)[1] / 2 + 152) < 26:
                    style = "lines"                          # the stop in front of Krentzman Quadrangle
                sig = w["crossing"] == "traffic_signals" or w["crossing:signals"] == "yes"
                ends = []
                for p, out_dir in ((a, -d), (b, d)):
                    if edge.distance(Point(p)) < 0.06:
                        ends.append((p, out_dir))
                out.append(dict(a=a, b=b, dir=d, length=l, width=3.0 if style != "none" else 2.0, style=style, signal=sig, ends=ends, way=w))
        return out

    # ---- the partition ---------------------------------------------------------------------------------------------
    def build(self):
        g = self.ground = Ground(self.terrain)
        T = lambda m: TAG.get(m, "concrete")

        def add(name, poly, mat, lift=0.0, **k):
            k.setdefault("tag", T(mat))
            return g.add(name, poly, mat, lift, **k)

        # 1. holes
        g.add("building", self.footprints.buffer(-0.42, join_style="mitre"), None)          # the ground ends below the walls
        g.add("rail_cut", union([self.cut] + [e["hole"] for e in self.exits] + outdoor_ruggles.ground_holes()), None)
        g.add("busway_solid", self.bus_solid, None)
        add("bridge_solid", union(outdoor_bridge.feet(self.plans) + outdoor_court.feet(self.plans)), CONC, -0.045, tag="concrete")             # stairs and ramps stand on the ground
        g.add("portal", self.portal, None)
        g.add("underpass", self.underpass, None)
        self.void = union([r.poly for r in g.regions] + [self.footprints.buffer(-0.06), self.others.buffer(-0.3)])
        add("other_building", self.others.buffer(-0.3, join_style="mitre"), CONC, -0.045, tag="concrete")    # closed shells: the ground simply goes on
        add("under_wall", self.footprints.buffer(-0.06, join_style="mitre"), CONC, -0.045, tag="concrete")
        add("recess", union([g.buffer(0.08, join_style="mitre") for g in self.recess]), CONC, 0.0)

        # 2. everything painted or set into the carriageways
        import outdoor_streets
        self.streets = outdoor_streets.Streets(self)
        self.streets.regions(add)

        # 3. ramps at crossings, then the carriageways and their kerbs
        self._ramps(add)
        add("road", self.asphalt, ASPH, ROAD, dirt=40)
        kerb = self.asphalt.buffer(0.16, join_style="mitre", mitre_limit=2).difference(self.asphalt)
        add("kerb", kerb, "granite_curb", 0.0, tag="concrete")

        # 4. the light rail reservation in Huntington Avenue
        self._reservation(add)

        # 5. landings outside the doors
        add("apron", union([a.buffer(0.02) for _, a in self.aprons]), CONC, 0.0, angle=S.HUNT)
        self.gateways = [self._gateway(*q) for p in self.plans.values() for q in p.drives]
        add("drive", union(self.gateways).difference(self.solid.buffer(0.3)), ASPH, -0.02, dirt=50)

        outdoor_places.regions(self, add)

        # 6. lawns and beds that are drawn exactly
        self._gardens(add)

        # 7. paving patterns, plazas, sports ground, parking, paths
        for name, mat, ang, poly in S.patterns(self.plans):
            add(name, poly, mat, 0.0, angle=ang)
        self._sports(add)
        self.plazas = {}
        outdoor_matthews.regions(self, add, CONC, PAVER, BRICK, WORN, WHITE)
        for name, mat, ang, poly in S.PAVED:
            poly = poly if hasattr(poly, "geom_type") else Polygon(poly)
            self.plazas[name] = add(name, poly, "world_paver_light" if mat == "isec" else mat, 0.0, angle=ang)
        add("station_floor", self.passage, "world_brick_tile_dark", 0.0, tag="tile", angle=F.STATION_YAW)
        add("station_yard", outdoor_ruggles.yard(), DIRT, 0.0)
        self._paths(add)
        self._parking(add)
        self._service(add)
        self._street_trees(add)
        self._sidewalks(add)

        # 8. what is left over
        self._rest(add)
        return g

    def _ramps(self, add):
        """Lowered kerbs with tactile paving where crossings meet the pavement."""
        self.ramps = []
        ring = self.asphalt.boundary
        low, tact = [], []
        for c in self.crossings:
            for p, o in c["ends"]:
                s = ring.project(Point(p)) if ring.geom_type == "LineString" else None
                near = min(shapely.get_parts(ring), key=lambda r: r.distance(Point(p))) if s is None else ring
                s = near.project(Point(p))
                a, b = np.array(near.interpolate(max(s - 0.8, 0)).coords[0]), np.array(near.interpolate(min(s + 0.8, near.length)).coords[0])
                t = b - a
                if np.linalg.norm(t) < 0.5:
                    continue
                t /= np.linalg.norm(t)
                n = np.array([-t[1], t[0]])
                if n @ o < 0:
                    n = -n
                if n @ o < 0.45:
                    continue
                half, deep = min(c["width"], 2.6) / 2, 1.55
                q = lambda u, v: tuple(p + t * u + n * v)
                foot = Polygon([q(-half - 1.0, -0.05), q(half + 1.0, -0.05), q(half + 1.0, deep), q(-half - 1.0, deep)])
                if foot.intersects(self.void) or any(foot.intersects(f) for f, *_ in self.ramps):
                    continue
                if foot.intersection(self.asphalt).area > 0.35 * foot.area:
                    continue
                self.ramps.append((foot, p, t, n, half, c))
                k = -ROAD / deep
                # height above the terrain: -0.15 at the kerb line, 0 at the back
                pl = lambda gx, gz, at, h: (gx, gz, h - gx * at[0] - gz * at[1])
                main = pl(k * n[0], k * n[1], p, ROAD)
                add("tactile", [q(-half + 0.15, 0.2), q(half - 0.15, 0.2), q(half - 0.15, 0.8), q(-half + 0.15, 0.8)], "tactile_yellow", plane=main)
                add("ramp", [q(-half, -0.02), q(half, -0.02), q(half, deep), q(-half, deep)], CONC, plane=main, angle=math.atan2(t[1], t[0]))
                for sg in (-1, 1):
                    e, w = q(sg * half, 0), 0.9
                    m = -ROAD / w
                    gx, gz = m * sg * t[0], m * sg * t[1]
                    flare = [q(sg * half, -0.02), q(sg * (half + w), 0.0), q(sg * half, deep)]
                    # plane through (kerb corner, -0.15), (outer corner, 0) and (back corner, 0)
                    A = np.array([[*flare[0], 1], [*flare[1], 1], [*flare[2], 1]])
                    add("ramp_flare", flare, CONC, plane=tuple(np.linalg.solve(A, [ROAD, 0.0, 0.0])))

    def _reservation(self, add):
        osm = self.osm
        self.tram_tracks = F.tram(osm)
        self.tram = list(self.tram_tracks.values())
        hunt = [p for p in parts(self.islands) if p.intersects(union([LineString(t) for t in self.tram]))]
        isl = self.track_islands = union(hunt)
        plat = [(w, w.poly) for w in osm.ways if w["railway"] == "platform" and w.id in (117737230, 117737240, 534711751, 534711754)]
        beds = union([LineString(t).buffer(1.75) for t in self.tram]).buffer(0.9).buffer(-0.9)
        cross = union([LineString([c["a"] - c["dir"] * 14, c["b"] + c["dir"] * 14]).buffer(c["width"] / 2 + 0.2, cap_style="flat").intersection(
            LineString([c["a"] - c["dir"] * 14, c["b"] + c["dir"] * 14]).buffer(3)) for c in self.crossings if c["way"].line.distance(isl) < 1.0] or [Polygon()])
        ways = union([w.line.buffer(1.6, cap_style="flat") for w in osm.ways if w["footway"] == "crossing" and w.line.intersects(isl)] or [Polygon()])
        panel = ways.intersection(isl.buffer(0.2))
        self.platforms = []
        add("track_panel", panel, "rubber_black", ROAD, tag="asphalt")
        for w, p in plat:
            p = p.intersection(isl.buffer(-0.1)).difference(beds) if p.intersects(isl) else p.difference(beds)
            p = p.difference(panel.buffer(0.02))
            for q in parts(p, 6):
                near = min(self.tram, key=lambda t: LineString(t).distance(q))
                edge = q.intersection(LineString(near).buffer(LineString(near).distance(q) + 0.62))
                add("platform_edge", edge, "tactile_yellow", 0.06, riser="concrete_smooth")
                add("platform", q, PAVER, 0.06, angle=S.HUNT, riser="concrete_smooth")
                self.platforms.append((w, q))
        add("tram_bed", beds.intersection(isl), "gravel_ballast", -0.30, tag="dirt")
        rest = isl.difference(beds)
        add("median_walk", union([p.buffer(1.2) for _, p in self.platforms] or [Polygon()]).intersection(rest), CONC, 0.0, riser="granite_curb")
        add("median_green", rest, LAWN, 0.0, riser="granite_curb")
        other = self.islands.difference(isl)
        ways = union([w.line.buffer(1.5, cap_style="flat") for w in osm.ways if w["footway"] in ("crossing", "traffic_island") and w.line.intersects(other)] or [Polygon()])
        add("island_cut", ways.intersection(other), ASPH, ROAD)
        big = [p for p in parts(other) if p.buffer(-1.3).area > 8]
        add("island_green", union([p.buffer(-0.5) for p in big] or [Polygon()]), LAWN, 0.02, riser="granite_curb")
        add("island", other, CONC, 0.0, riser="granite_curb")
        add("circle_green", Point(*roads.CIRCLE[:2]).buffer(roads.CIRCLE[2] - 0.16, 24), LAWN, 0.05, riser="granite_curb")

    def _raised(self, add, name, polys, mat, lift, kerb="world_kerb_light", top=0.12, width=0.17):
        """Planting with a raised stone edge."""
        g = union(polys).difference(self.blocked)
        inner = g.buffer(-width, join_style="mitre", mitre_limit=2)
        add(name, union(parts(inner, 1.0)), mat, lift, riser=kerb)
        add(name + "_edge", union([p for p in parts(g, 1.2)]).difference(inner), kerb, top, tag="concrete")
        return g

    def _gardens(self, add):
        osm = self.osm
        doors = []
        for p, a in self.aprons:
            doors.append(a.buffer(0.5, join_style="mitre"))
        road = self.asphalt.buffer(0.18)
        self.blocked = union(doors + [road, self.void, self.passage, self.track_islands, self.streets.track.buffer(1.52, cap_style="flat")])
        campus = union([Polygon(p) for p in S.CAMPUS])
        lawns, plain, wild = [], [], []
        for name, mat, ang, poly in S.CUT_IN:
            self.blocked = self.blocked.union(add(name, poly.difference(self.blocked), mat, 0.0, angle=ang))
        skip = {588200433, 475558501, 825506709, 1530153838}
        for f in osm.all:
            if f.type == "node" or not f.closed or f.id in skip or "building" in f.tags:
                continue
            if f["landuse"] == "grass" or f["man_made"] == "bioswale" or f["landuse"] == "flowerbed":
                p = f.poly
                if p.is_empty or not p.intersects(box(X0, Z0, X1, Z1)):
                    continue
                if f["man_made"] == "bioswale" or f.id in (772510536, 772510537, 772510538, 772510539, 772510540, 772510544, 772510541, 772510542, 772510543, 772510545, 772465390):
                    wild.append(p)
                elif p.representative_point().within(campus) and p.area < 1400:
                    lawns.append(p)
                else:
                    plain.append(p)
        beds = [p if hasattr(p, "geom_type") else Polygon(p) for _, p in S.BEDS]
        walls = []
        for k, w in S.FOUNDATION.items():
            p = self.plans.get(k)
            if p is None:
                continue
            band = p.footprint.buffer(w, join_style="mitre", mitre_limit=2).difference(p.footprint.buffer(0.0))
            # leave the band out where another building or a landing is close
            near = [q.footprint.buffer(1.4) for n, q in self.plans.items() if n != k and q.footprint.distance(p.footprint) < w + 1.4]
            ends = [a.buffer(0.7, join_style="mitre") for q, a in self.aprons if a.distance(p.footprint) < 3]
            band = band.difference(union(near + ends + [self.asphalt.buffer(2.0), self.cut.buffer(1.5)]))
            band = band.buffer(-0.35).buffer(0.35, join_style="mitre")
            walls += parts(band, 3.0)
        self.foundation = union(walls).difference(union([Polygon(q) for n, _, _, q in S.PAVED if n in ("dana_terrace", "busway_foot")]))
        self.beds = self._raised(add, "bed", wild + beds, MULCH, 0.09)
        self.foundation = self._raised(add, "wall_bed", [self.foundation], MULCH, 0.06, top=0.1, width=0.12)
        custom = [p if hasattr(p, "geom_type") else Polygon(p) for _, p in S.LAWNS + outdoor_matthews.lawns()]
        self.lawns = self._raised(add, "lawn", lawns + custom, LAWN, 0.08)
        self.fields = add("field", union(plain).difference(self.blocked), LAWN, 0.0)

    def _sports(self, add):
        """Two turf fields, tennis courts and the smaller pitches."""
        osm = self.osm
        self.courts = []
        lines = []
        w = lambda i: osm.way(i).poly
        half = 0.06

        def court_lines(poly, inner, box_line, center=True):
            """White lines of a rectangular court given its outline."""
            c = np.array(poly.minimum_rotated_rectangle.exterior.coords)[:4]
            if np.linalg.norm(c[1] - c[0]) < np.linalg.norm(c[2] - c[1]):
                c = np.roll(c, -1, 0)
            o, u, v = c[0], c[1] - c[0], c[3] - c[0]
            L, W = np.linalg.norm(u), np.linalg.norm(v)
            return o, u / L, v / W, L, W

        for i in (1479824140, 1479824141, 1479824142, 1479824143, 1479824144):
            p = w(i)
            o, u, v, L, W = court_lines(p, 0, 0)
            at = lambda a, b: tuple(o + u * a + v * b)
            seg = [(0, 0, L, 0), (0, W, L, W), (0, 0, 0, W), (L, 0, L, W), (0, 1.37, L, 1.37), (0, W - 1.37, L, W - 1.37), (L / 2 - 6.4, 1.37, L / 2 - 6.4, W - 1.37),
                   (L / 2 + 6.4, 1.37, L / 2 + 6.4, W - 1.37), (L / 2 - 6.4, W / 2, L / 2 + 6.4, W / 2)]
            lines += [LineString([at(a, b), at(c, d)]).buffer(half, cap_style="square") for a, b, c, d in seg]
            self.courts.append((i, p, o, u, v, L, W))
        add("court_line", union(lines), WHITE, 0.0, tag="concrete")
        add("court", union([c[1] for c in self.courts]), S.COURT_BLUE, 0.0, tag="concrete")
        self.court_area = [Polygon([(301.5, -78.5), (323.5, -105.5), (329, -104), (345.5, -88), (346, -84), (325, -60), (320, -60)]),
                           Polygon([(330, -54), (350, -78), (354.5, -78.5), (387, -49.5), (384.5, -44), (367, -23.5), (362, -23)])]
        add("court_run", union(self.court_area), S.COURT_GREEN, 0.0, tag="concrete")
        # Carter fields: football with baseball infield, soccer
        fb, so = w(677129699), w(677129698)
        turf, clay = [], []
        d = np.array([0.7605, 0.6494])                   # long axis of both fields
        n = np.array([-d[1], d[0]])
        for p, soccer in ((fb, False), (so, True)):
            c = np.array(p.centroid.coords[0])
            cs = np.array(p.exterior.coords) - c
            L, W = np.abs(cs @ d).max() - 5.0, np.abs(cs @ n).max() - 4.5
            at = lambda a, b: tuple(c + d * a + n * b)
            line = lambda a, b, e, f, k=half: LineString([at(a, b), at(e, f)]).buffer(k, cap_style="square")
            if soccer:
                turf += [line(-L, -W, L, -W), line(-L, W, L, W), line(-L, -W, -L, W), line(L, -W, L, W), line(0, -W, 0, W), Point(at(0, 0)).buffer(9.1, 24).boundary.buffer(half)]
                for sg in (-1, 1):
                    turf += [line(sg * L, -20, sg * (L - 16.5), -20), line(sg * L, 20, sg * (L - 16.5), 20), line(sg * (L - 16.5), -20, sg * (L - 16.5), 20),
                             line(sg * L, -9, sg * (L - 5.5), -9), line(sg * L, 9, sg * (L - 5.5), 9), line(sg * (L - 5.5), -9, sg * (L - 5.5), 9)]
                self.soccer = (c, d, n, L, W)
            else:
                k = np.arange(-45.7, 45.8, 9.144 / 2)
                turf += [line(a, -24.4, a, 24.4) for a in k] + [line(-54.9, -24.4, 54.9, -24.4), line(-54.9, 24.4, 54.9, 24.4), line(-54.9, -24.4, -54.9, 24.4), line(54.9, -24.4, 54.9, 24.4)]
                for h in ((356.5, -1.5), (247, -33.5)):
                    h = np.array(h)
                    q = c - h
                    q /= np.linalg.norm(q)
                    e1 = np.array([q[0] * math.cos(0.785) - q[1] * math.sin(0.785), q[0] * math.sin(0.785) + q[1] * math.cos(0.785)])
                    e2 = np.array([q[0] * math.cos(0.785) + q[1] * math.sin(0.785), -q[0] * math.sin(0.785) + q[1] * math.cos(0.785)])
                    clay += [Point(h).buffer(3.4), Point(h + e1 * 18.3).buffer(2.2), Point(h + e2 * 18.3).buffer(2.2), Point(h + q * 14).buffer(2.7), Point(h + q * 25.9).buffer(2.2),
                             LineString([h, h + e1 * 18.3]).buffer(0.75), LineString([h, h + e2 * 18.3]).buffer(0.75)]
                self.football = (c, d, n, 54.9, 24.4)
        both = union([fb, so])
        add("turf_clay", union(clay).intersection(both), "world_turf_clay", 0.0, tag="dirt")
        add("turf_line", union(turf).intersection(both), WHITE, 0.0, tag="grass")
        add("turf", both, TURF, 0.0, angle=math.atan2(d[1], d[0]))
        # Speare wiffle ball field, West Village volleyball, distant fields
        wiffle = Polygon([(-101.5, -173.5), (-84, -183), (-75.5, -166.5), (-77, -161), (-83, -157.5), (-91.5, -157)])
        add("wiffle", wiffle.buffer(-1.0).buffer(1.0), TURF, 0.0)
        add("volley", w(1042014734), SAND, -0.06, riser="wood_dark")
        add("sweeney", w(173544916), TURF, 0.0)
        add("clay_courts", union([w(226023722), w(696300322)]), "world_turf_clay", 0.0)
        add("basket", w(1157237262), S.COURT_GREEN, 0.0, tag="concrete")
        play = [f.poly for f in osm.all if f["leisure"] == "playground" and f.closed]
        carter = [g for g in play if g.area > 1000 and g.centroid.x < 300]
        outdoor_play.regions(add, union(carter))
        add("playground", union(play), "track_rubber", 0.0)

    def _paths(self, add):
        """Walks of OpenStreetMap with measured widths. Asphalt walks get a brick edge."""
        groups, edges = defaultdict(list), []
        self.walk_lines = []                                  # (line, width, on campus) for lamps, benches and trees
        campus = union([Polygon(p) for p in S.CAMPUS])
        for w in self.osm.ways:
            h = w["highway"]
            if h not in ("footway", "path", "pedestrian", "cycleway", "steps") or w.id in S.SKIP_PATHS or w["tunnel"] in ("yes",) or w["area"] == "yes":
                continue
            if w["footway"] in ("sidewalk", "crossing", "traffic_island") or (w["layer"] or "0") not in ("0",) or w["indoor"] == "yes" or w["covered"] == "yes":
                continue
            if w.closed and w.id not in S.PATHS and w["area"] != "no" and h != "cycleway":
                ring = w.line.buffer(1.0)
                groups[(PAVER if w["surface"] in ("paving_stones",) else CONC, 0.0)].append(ring)
                continue
            inside = w.line.representative_point().within(campus)
            sf = w["surface"]
            mat = {"asphalt": ASPH, "concrete": CONC, "paving_stones": BRICK if inside else PAVER, "bricks": BRICK, "brick": BRICK, "fine_gravel": "world_gravel_path",
                   "gravel": "world_gravel_path", "compacted": "world_gravel_path", "unpaved": DIRT}.get(sf, CONC)
            width, mat, brick = S.PATHS.get(w.id, (3.0 if inside else 2.4, mat, 0))
            if h == "cycleway":
                width, mat, brick = 3.0, ASPH, 0
            if h == "steps":
                width = 2.4
            line = LineString(smooth(w.pts, 2, 2.5)) if len(w.pts) > 2 else w.line
            groups[(mat, angle_of(line))].append(line.buffer(width / 2, cap_style="round", join_style="round"))
            if h != "steps":
                self.walk_lines.append((line, width, inside))
            if brick:
                edges.append((line.buffer(width / 2 - brick, cap_style="round"), line.buffer(width / 2, cap_style="round")))
        core = union([a for a, _ in edges])
        add("walk_core", core, ASPH, 0.0)
        add("walk_edge", union([b for _, b in edges]), BRICK, 0.0)
        self.paths = []
        for (mat, ang), gs in sorted(groups.items(), key=lambda kv: (kv[0][0] != ASPH, kv[0][0] != BRICK, kv[0])):
            self.paths.append(add("walk", union(gs), mat, 0.0, angle=ang))
        self._links(add)

    def _links(self, add):
        """Every door gets a paved connection: from its landing to the nearest walk, plaza or street."""
        paved = union([r.poly for r in self.ground.regions if r.mat is not None and r.name in self.plazas or r.name in ("walk", "walk_core", "walk_edge", "isec_bands", "wiffle")])
        street = union([r.poly(S.WALKS.get(r.name, S.WALK_DEFAULT)[0]) for r in self.roads]).union(paved)
        self.links = []
        green = union([self.lawns, self.beds, self.foundation])
        for p, a in self.aprons:
            if p.id == "matthews_arena" and not outdoor_matthews.links(a) or any(a is q[0] for q in p.drives) or any(a is q["apron"] for q in p.climbs):
                continue
            c = np.array(a.exterior.coords)[:4]
            out = np.array(a.centroid.coords[0])
            near = p.footprint.exterior.interpolate(p.footprint.exterior.project(Point(out)))
            n = out - np.array(near.coords[0])
            n /= max(np.linalg.norm(n), 1e-6)
            t = np.array([-n[1], n[0]])
            half = np.abs((c - out) @ t).max()
            front = out + n * (np.abs((c - out) @ n).max() + 0.3)
            pt = Point(front)
            open_ = street.difference(green)
            if open_.distance(pt) < 0.5 and not green.intersects(pt.buffer(0.3)):
                continue
            goal = np.array(shapely.shortest_line(pt, open_).coords[1])
            if np.linalg.norm(goal - front) > 45:
                continue
            mid = front + n * min(2.0, 0.4 * np.linalg.norm(goal - front))
            line = LineString([front - n * 0.6, mid, goal + (goal - mid) / max(np.linalg.norm(goal - mid), 1e-6) * 1.2])
            w = min(max(2.4, 2 * half - 0.6), 5.0)
            self.links.append((p.id, line, w))
        mats = defaultdict(list)
        for e in self.exits:                              # and so do the stairs out of the rail cut
            a = np.array(e["pad"].centroid.coords[0])
            goal = np.array(shapely.shortest_line(Point(a), street.difference(green)).coords[1])
            if np.linalg.norm(goal - a) < 40:
                self.links.append(("rail_exit", LineString([a - e["t"] * 1.0, a + e["t"] * 0.6, goal + (goal - a) / max(np.linalg.norm(goal - a), 1e-6)]), 1.8))
        for pid, line, w in self.links:
            mats[angle_of(line)].append(line.buffer(w / 2, cap_style="flat", join_style="round"))
        # links cross lawns, so they come before them
        at = next(i for i, r in enumerate(self.ground.regions) if r.name == "bed")
        for ang, gs in mats.items():
            poly = union(gs).difference(union([self.campus, self.asphalt.buffer(0.2), self.cut]))
            self.ground.add("door_walk", poly, BRICK, 0.0, tag="brick", angle=ang)
            self.ground.regions.insert(at, self.ground.regions.pop())

    def _parking(self, add):
        """Car parks with painted stalls. Remembers the stalls for parked cars."""
        self.stalls = []
        lots, lines = [], []
        aisles = union([w.line.buffer(2.9) for w in self.osm.ways if w["highway"] == "service"])
        for f in self.osm.all:
            if f["amenity"] != "parking" or f.type == "node" or not f.closed or f["parking"] in ("multi-storey", "underground"):
                continue
            p = f.poly.difference(union([self.solid.buffer(0.4), self.asphalt.buffer(0.4)]))
            if p.is_empty or not p.intersects(box(X0, Z0, X1, Z1)):
                continue
            lots.append(p)
            for q in parts(p, 120):
                free = q.buffer(-0.4).difference(aisles)
                rect = np.array(q.minimum_rotated_rectangle.exterior.coords)[:4]
                if np.linalg.norm(rect[1] - rect[0]) < np.linalg.norm(rect[2] - rect[1]):
                    rect = np.roll(rect, -1, 0)
                o, u, v = rect[0], rect[1] - rect[0], rect[3] - rect[0]
                L, W = np.linalg.norm(u), np.linalg.norm(v)
                u, v = u / L, v / W
                b, k = 0.4, 0
                rows = []
                while b + 5.0 <= W - 0.2:
                    rows.append((b, 1 if k % 2 else -1))
                    b += 5.0 + (0.2 if k % 2 else 6.2)
                    k += 1
                for b, face in rows:
                    for a in np.arange(0.5, L - 2.6, 2.6):
                        s = Polygon([tuple(o + u * x + v * y) for x, y in ((a, b), (a + 2.6, b), (a + 2.6, b + 5), (a, b + 5))])
                        if free.contains(s):
                            m = o + u * (a + 1.3) + v * (b + 2.5)
                            self.stalls.append((m, v * face, f.id))
                            lines += [LineString([o + u * x + v * b, o + u * x + v * (b + 5)]).buffer(0.05, cap_style="flat") for x in (a, a + 2.6)]
        lots = union(lots)
        self.lots = lots
        add("stall_line", union(lines).intersection(lots) if lines else Polygon(), WHITE, -0.02, tag="asphalt")
        add("parking", lots, WORN, -0.02, dirt=60)

    def _gateway(self, apron, front, n, w):
        """Asphalt from the gate of a garage to the street: along the mapped driveway, or straight to the next carriageway."""
        ways = [v.line for v in self.osm.ways if v["highway"] == "service" and v.line.distance(Point(front)) < 5.0]
        line = [front - n * 1.3, front + n * 1.5]
        if not ways:
            goal = np.array(shapely.shortest_line(Point(front), self.asphalt).coords[1])
            line += [goal + unit(goal - front) * 3.0]
        elif min(v.length for v in ways) < 25.0:
            ends = [np.array(e) for v in ways for e in (v.coords[0], v.coords[-1])]
            line += [max(ends, key=lambda e: np.linalg.norm(e - front))]
        else:
            line[-1] = front + n * 3.0
        return LineString(line).buffer(w / 2, cap_style="flat", join_style="mitre")

    def _service(self, add):
        """Access roads, almost level with the pavement."""
        g = []
        for w in self.osm.ways:
            if w["highway"] == "service" and w["tunnel"] not in ("yes",) and (w["layer"] or "0") == "0" and not w["covered"]:
                half = {"alley": 1.9, "parking_aisle": 2.8, "driveway": 1.9, "drive-through": 1.7}.get(w["service"], 2.7)
                line = LineString(smooth(w.pts, 2, 2.5)) if len(w.pts) > 2 else w.line
                g.append(line.buffer(half, cap_style="round"))
        self.drives = union(g + self.gateways).difference(self.solid.buffer(0.3))
        add("drive", self.drives, ASPH, -0.02, dirt=50)
        lane = LineString([(-66, -118), (-61, -107), (-54, -92)]).buffer(2.6)
        add("cabot_lane", lane, ASPH, -0.02)

    def _street_trees(self, add):
        """Tree pits behind the kerbs. Remembers (x, z, street) for the furniture."""
        rng = np.random.default_rng(23)
        self.pits, cells = [], []
        bad = union([self.solid.buffer(2.3), self.void.buffer(1.6), self.drives.buffer(1.6), self.lots.buffer(0.8), self.asphalt.buffer(0.35)] + [a.buffer(2.6) for _, a in self.aprons]
                    + [f.buffer(1.8) for f, *_ in self.ramps] + [r.poly(1.0) for r in self.roads if r.way["highway"] == "busway"])
        walks = union([line.buffer(w / 2 + 0.5) for line, w, _ in self.walk_lines] + [LineString([c["a"] - c["dir"] * 5, c["b"] + c["dir"] * 5]).buffer(2.0) for c in self.crossings])
        bad = union([bad, walks])
        shapely.prepare(bad)
        taken = []
        for r in self.roads:
            step = S.STREET_TREES.get(r.name)
            if not step or not r.line.intersects(box(X0, Z0, X1, Z1)):
                continue
            for sg, k in ((-1, "l"), (1, "r")):
                for s in np.arange(rng.uniform(3, step), r.line.length - 2, step):
                    p = np.array(r.line.interpolate(s).coords[0])
                    q = np.array(r.line.interpolate(min(s + 0.5, r.line.length)).coords[0]) - np.array(r.line.interpolate(max(s - 0.5, 0)).coords[0])
                    u = q / max(np.linalg.norm(q), 1e-9)
                    c = p + np.array([-u[1], u[0]]) * sg * (r.spec[k] + 1.15)
                    if not (X0 + 6 < c[0] < X1 - 6 and Z0 + 6 < c[1] < Z1 - 6) or shapely.contains_xy(bad, *c) or any(abs(c[0] - a) < step * 0.7 and math.hypot(c[0] - a, c[1] - b) < step * 0.7 for a, b in taken[-400:]):
                        continue
                    taken.append((c[0], c[1]))
                    self.pits.append((c[0], c[1], r.name))
                    v = np.array([-u[1], u[0]])
                    cells.append(Polygon([tuple(c + u * a + v * b) for a, b in ((-0.75, -0.62), (0.75, -0.62), (0.75, 0.62), (-0.75, 0.62))]))
        add("tree_pit", union(cells) if cells else Polygon(), MULCH, -0.02, riser="granite_curb")

    def _sidewalks(self, add):
        strips, walks = defaultdict(list), defaultdict(list)
        for r in self.roads:
            w, mat, band = S.WALKS.get(r.name, S.WALK_DEFAULT)
            ang = angle_of(r.line)
            if band:
                strips[ang].append(r.poly(band + 0.16))
            walks[(mat, ang)].append(union([r.poly(w), r.line.buffer(max(r.spec["l"], r.spec["r"]) + w * 0.9, cap_style="round")]))
        cx, cz, r0, r1 = roads.CIRCLE
        walks[(CONC, 0.0)].append(Point(cx, cz).buffer(r1 + 3.0, 32))
        for ang, gs in strips.items():
            add("walk_band", union(gs), BRICK, 0.0, angle=ang)
        order = sorted(walks.items(), key=lambda kv: (kv[0][0] != BRICK, -sum(g.area for g in kv[1])))
        self.sidewalks = []
        for (mat, ang), gs in order:
            self.sidewalks.append(add("sidewalk", union(gs), mat, 0.0, angle=ang))
        extra = [w.line.buffer(1.3, cap_style="round") for w in self.osm.ways if w["footway"] == "sidewalk" and w["tunnel"] != "yes"]
        self.sidewalks.append(add("sidewalk", union(extra), CONC, 0.0))

    def _rest(self, add):
        osm = self.osm
        area = box(X0, Z0, X1, Z1)
        sites = {i: osm.way(i).poly for i in (181006717,)}
        self.construction = sites
        add("construction", union(list(sites.values())), DIRT, 0.0)
        water = self.water
        add("water", water, "water", -0.3, riser=DIRT)
        add("shore", water.buffer(1.6).intersection(self.fens), DIRT, -0.1)
        campus = union([Polygon(p) for p in S.CAMPUS])
        add("campus_lawn", campus, LAWN, 0.0, angle=0.3)
        green = [f.poly for f in osm.all if f.type != "node" and f.closed and (f["leisure"] in ("park", "garden", "common") or f["landuse"] in ("recreation_ground", "forest", "allotments", "grass"))
                 and f.id not in (546932354, 475558500)]
        self.parks = union(green)
        add("park", self.parks, LAWN, 0.0)
        # small front gardens between pavement and houses, worn asphalt in the courtyards behind them
        front = union([r.poly(S.WALKS.get(r.name, S.WALK_DEFAULT)[0] + 6.5) for r in self.roads if r.spec["name"]])
        gardens = front.intersection(self.others.buffer(2.6, join_style="mitre")).buffer(-0.5).buffer(0.5)
        self.gardens = add("front_garden", gardens, MULCH, 0.03, riser="granite_curb")
        add("forecourt", front, CONC, 0.0)
        homes = [f.poly for f in osm.all if f["landuse"] == "residential" and f.closed and f.type != "node"]
        add("housing_green", union(homes), LAWN, 0.0)
        add("yard", area, WORN, 0.0, dirt=90)


PALETTE = {
    ASPH: (66, 68, 72), WORN: (92, 92, 94), CONC: (176, 172, 164), BRICK: (150, 84, 70), PAVER: (138, 140, 142), LAWN: (104, 132, 74), MULCH: (92, 70, 52), DIRT: (132, 108, 80),
    TURF: (62, 122, 74), STONE: (212, 204, 188), SAND: (214, 196, 150), WHITE: (244, 244, 244), YELLOW: (240, 190, 50), BUS_RED: (166, 58, 50), BIKE_GREEN: (70, 170, 90),
    "granite_curb": (206, 206, 206), "brick_paver_herringbone": (168, 92, 76), "world_kerb_light": (222, 216, 204), "gravel_ballast": (120, 108, 96), "tactile_yellow": (250, 210, 70), "water": (70, 110, 140),
    "rubber_black": (50, 50, 52), "world_paver_light": (196, 190, 178), "world_paver_dark": (120, 118, 116), "world_court_blue": (60, 98, 156), "world_court_green": (104, 146, 110),
    "track_rubber": (150, 80, 60), "world_turf_clay": (166, 86, 58), "world_gravel_path": (190, 178, 156), "metal_grey": (100, 104, 108),
    "world_play_blue": (92, 126, 150), "world_play_green": (118, 150, 92), "world_play_sand": (214, 192, 146),
}
