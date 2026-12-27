"""Street markings as regions of the ground partition, and later signals, signs, manholes and parked cars."""
import math

import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon

import outdoor_sites as S
from outdoor_text import place, text

WHITE, YELLOW, BUS_RED, BIKE_GREEN = "road_marking_white", "road_marking_yellow", "world_bus_lane_red", "world_bike_green"
ROAD = -0.15


def offset(line, d):
    """Parallel line, d metres to the driver's right, in the same drawing direction."""
    if abs(d) < 1e-6:
        return line
    g = line.offset_curve(d, join_style="mitre")
    if g.geom_type != "LineString":
        ps = [p for p in shapely.get_parts(g) if p.length > 0.5]
        if not ps:
            return LineString()
        g = max(ps, key=lambda p: p.length)
    if g.is_empty:
        return g
    a = np.array(line.coords[0])
    return g if np.linalg.norm(np.array(g.coords[0]) - a) <= np.linalg.norm(np.array(g.coords[-1]) - a) else shapely.reverse(g)


def band(line, d0, d1):
    a, b = offset(line, d0), offset(line, d1)
    if a.is_empty or b.is_empty:
        return Polygon()
    g = Polygon(np.r_[np.array(a.coords), np.array(b.coords)[::-1]])
    return g if g.is_valid else g.buffer(0)


def dashes(line, d, on, off, w):
    l = offset(line, d)
    return [shapely.ops.substring(l, s, min(s + on, l.length)).buffer(w / 2, cap_style="flat") for s in np.arange(off / 2, l.length - 0.5, on + off)] if not l.is_empty else []


def rect(c, u, a, b):
    """Rectangle around c: a metres along u, b metres across."""
    v = np.array([-u[1], u[0]])
    return Polygon([tuple(c + u * x + v * y) for x, y in ((-a / 2, -b / 2), (a / 2, -b / 2), (a / 2, b / 2), (-a / 2, b / 2))])


class Streets:
    def __init__(self, layout):
        self.l = layout
        self.rng = np.random.default_rng(11)
        self.stop_lines = []

    def regions(self, add):
        L = self.l
        inner = L.asphalt.buffer(-0.25)
        walk = [rect((c["a"] + c["b"]) / 2, c["dir"], c["length"], c["width"] + 0.5) for c in L.crossings if c["style"] != "none"]
        self.walk = shapely.union_all(walk)
        clear = shapely.union_all([L.junctions, self.walk.buffer(0.9)])
        white, yellow, red, plain = [], [], [], []

        # crosswalks
        for c in L.crossings:
            if c["style"] == "none":
                continue
            u, v, m, w = c["dir"], np.array([-c["dir"][1], c["dir"][0]]), (c["a"] + c["b"]) / 2, c["width"]
            wide = 0.3 if c["style"] == "lines" else 0.16
            for sg in (-1, 1):
                plain.append(rect(m + v * sg * (w / 2 - wide / 2), u, c["length"], wide))
            if c["style"] == "ladder":
                n = max(1, int(round((c["length"] - 0.8) / 1.2)))
                for k in range(n):
                    plain.append(rect(m + u * ((k + 0.5) / n - 0.5) * (c["length"] - 0.8), u, 0.42, w - 0.3))
            self._stop(c, white)

        for r in L.roads:
            s, line = r.spec, r.line
            if r.way["highway"] == "busway":
                continue
            lp, rp = "l" in s["p"], "r" in s["p"]
            if r.way["cycleway:right"] == "share_busway":
                d = s.get("div", 0.0)
                e = s["r"] - (2.45 if rp else 0.3)
                red.append(band(line, d + 0.08, e))
                white.append(band(line, d - 0.08, d + 0.08))
                if rp:
                    white.append(band(line, e, e + 0.12))
                yellow.append(band(line, -s["l"] + 0.35, -s["l"] + 0.47))
                self._words(line, (d + e) / 2, clear, white)
                continue
            if s["c"] == "yellow":
                yellow += [band(line, -0.22, -0.11), band(line, 0.11, 0.22)]
            for sg, k, on in ((-1, "l", lp), (1, "r", rp)):
                if on and s[k] > 4.4:
                    white.append(band(line, sg * (s[k] - 2.35), sg * (s[k] - 2.23)))
                    for a in np.arange(3.2, line.length - 3, 6.4):
                        p = np.array(line.interpolate(a).coords[0])
                        q = np.array(line.interpolate(min(a + 0.5, line.length)).coords[0]) - p
                        q /= max(np.linalg.norm(q), 1e-9)
                        n = np.array([-q[1], q[0]]) * sg
                        white.append(rect(p + n * (s[k] - 1.95), q, 0.1, 0.7))
            if s["name"] in ("Massachusetts Avenue", "Tremont Street", "Melnea Cass Boulevard") and not s["one"]:
                for sg, k in ((-1, "l"), (1, "r")):
                    white += dashes(line, sg * (s[k] - (2.3 if s["p"] else 0)) / 2, 3.0, 9.0, 0.12)
            elif s["one"] and s["lanes"] >= 2:
                white += dashes(line, (s["r"] - s["l"]) / 2, 3.0, 9.0, 0.12)

        plain, clear2 = shapely.union_all(plain).intersection(L.asphalt.buffer(-0.12)), clear
        self._holes(inner)
        add("crosswalk", plain, WHITE, ROAD, tag="asphalt")
        # brick crossing between Centennial Common and West Village
        add("brick_crossing", Polygon([(-221.8, 203.0), (-211.5, 204.0), (-212.2, 212.0), (-222.6, 211.0)]).intersection(L.asphalt), "brick_paver_red", ROAD, tag="brick", angle=0.12)
        stop = shapely.union_all([p for p in self.stop_lines] or [Polygon()]).intersection(inner)
        add("stop_line", stop, WHITE, ROAD, tag="asphalt")
        add("line_white", shapely.union_all(white).intersection(inner).difference(clear2), WHITE, ROAD, tag="asphalt")
        add("line_yellow", shapely.union_all(yellow).intersection(inner.buffer(0.2)).difference(clear2), YELLOW, ROAD, tag="asphalt")
        self.red = shapely.union_all(red).intersection(inner.buffer(0.2)).difference(L.junctions.buffer(-0.5)).difference(self.walk.buffer(0.4))
        add("bus_lane", self.red, BUS_RED, ROAD, tag="asphalt", dirt=60)
        # green surfacing where footways cross the bicycle track along Columbus Avenue
        track = [w for w in L.osm.ways if w["highway"] == "cycleway" and "Pierre" in (w["name"] or "")]
        lines = shapely.union_all([w.line for w in track])
        cross = [w for w in L.osm.ways if w["highway"] in ("footway", "pedestrian", "service") and w["area"] != "yes" and w["footway"] != "sidewalk" and w.line.intersects(lines)]
        self.track = lines
        green = [Point(q).buffer(2.2).intersection(lines.buffer(1.4, cap_style="flat")) for w in cross for q in shapely.get_coordinates(w.line.intersection(lines))]
        add("bike_green", shapely.union_all(green).difference(L.asphalt.buffer(0.3)) if green else Polygon(), BIKE_GREEN, 0.0, tag="asphalt")
        centre = [shapely.ops.substring(w.line, a, a + 1.0).buffer(0.05, cap_style="flat") for w in track for a in np.arange(1, w.line.length - 1.5, 3.0)]
        add("bike_line", shapely.union_all(centre).difference(L.asphalt.buffer(0.3)), YELLOW, 0.0, tag="asphalt")
        # the track itself runs on through plazas and beds
        add("bike_track", lines.buffer(1.5, cap_style="flat").difference(L.asphalt.buffer(0.3)), "asphalt", 0.0, tag="asphalt")

    def _stop(self, c, white):
        """Stop lines in front of signalled crosswalks."""
        if not c["signal"]:
            return
        seg = LineString([c["a"], c["b"]])
        for r in self.l.roads:
            if r.way["highway"] == "busway" or not r.line.intersects(seg):
                continue
            x = r.line.intersection(seg)
            p = np.array(x.coords[0]) if x.geom_type == "Point" else np.array(x.centroid.coords[0])
            s = r.line.project(Point(p))
            d = np.array(r.line.interpolate(min(s + 0.5, r.line.length)).coords[0]) - np.array(r.line.interpolate(max(s - 0.5, 0)).coords[0])
            d /= np.linalg.norm(d)
            if abs(d @ c["dir"]) > 0.75:
                continue
            n = np.array([-d[1], d[0]])
            back = c["width"] / 2 / max(math.sqrt(1 - (d @ c["dir"]) ** 2), 0.5) + 1.2
            sp = r.spec
            lp, rp = (2.3 if "l" in sp["p"] else 0.2), (2.3 if "r" in sp["p"] else 0.2)
            if sp["one"]:
                a, b = -sp["l"] + lp, sp["r"] - rp
                self.stop_lines.append(rect(p - d * back + n * (a + b) / 2, d, 0.4, b - a))
            else:
                self.stop_lines.append(rect(p - d * back + n * (0.35 + sp["r"] - rp) / 2, d, 0.4, sp["r"] - rp - 0.35))
                self.stop_lines.append(rect(p + d * back - n * (0.35 + sp["l"] - lp) / 2, d, 0.4, sp["l"] - lp - 0.35))

    def _words(self, line, d, clear, white):
        """BUS ONLY on the shared lane, readable for the driver."""
        l = offset(line, d)
        a, _ = text("BUS", 2.3, 0.13, 1.1, 0.42)
        b, _ = text("ONLY", 2.3, 0.13, 1.1, 0.32)
        s = 18.0
        while s < l.length - 12:
            p, q = np.array(l.interpolate(s).coords[0]), np.array(l.interpolate(s + 1).coords[0])
            u = q - p
            r = np.array([-u[1], u[0]])
            whole = rect(p + u * 3, u, 9, 3)
            if not whole.intersects(clear):
                white += [place(a, p, r, u), place(b, p + u * 4.2, r, u)]
                s += 62
            else:
                s += 6

    def _holes(self, inner):
        """Manhole covers along the lanes and gully grates at the kerbs: (prefab, x, z, yaw) for the furniture."""
        self.iron, taken = [], []
        shapely.prepare(inner)
        for r in self.l.roads:
            for s in np.arange(self.rng.uniform(6, 20), r.line.length - 3, 34):
                p, q = np.array(r.line.interpolate(s).coords[0]), np.array(r.line.interpolate(s + 0.5).coords[0])
                u = (q - p) / 0.5
                n = np.array([-u[1], u[0]])
                k = self.rng.uniform(-0.45, 0.45) * r.spec["r"]
                found = [("manhole_cover", p + n * k, Point(p + n * k).buffer(0.42), math.atan2(u[0], -u[1]))]
                if self.rng.random() < 0.7:
                    c = p + u * self.rng.uniform(2, 9) + n * (r.spec["r"] - 0.42)
                    found.append(("gully_grate", c, rect(c, u, 0.68, 0.48), math.atan2(n[0], -n[1])))
                for name, c, shape, yaw in found:
                    if inner.contains(shape) and not any(shape.intersects(t) for t in taken):
                        taken.append(shape)
                        self.iron.append((name, float(c[0]), float(c[1]), yaw))
