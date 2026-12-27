"""Carriageways, kerb lines and lane markings from OpenStreetMap centrelines."""
import math
from collections import defaultdict

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

from outdoor_osm import resample, smooth

DRIVE = ("primary", "secondary", "residential", "unclassified", "tertiary", "trunk", "primary_link", "busway")

# Kerb to kerb, metres to the left and to the right of the mapped centreline as a driver sees it, by street.
# Checked against public aerial imagery. "p" says which sides have a parking lane, "c" the centre marking, "div" the
# offset (positive to the right) of the white line between the car lane and the bus lane.
# In the (x, z) plane with z south, shapely's "left" (positive buffers and offsets) is the driver's right.
STREETS = {
    "Huntington Avenue": dict(l=3.8, r=3.8),
    "Columbus Avenue": dict(l=6.9, r=6.9, p="lr", c="yellow"),
    "Massachusetts Avenue": dict(l=9.2, r=9.2, p="lr", c="yellow", lanes=2),
    "Tremont Street": dict(l=5.4, r=5.4),
    "Melnea Cass Boulevard": dict(l=5.6, r=5.6),
    "Hemenway Street": dict(l=5.3, r=5.3, p="lr", c="yellow"),
    "Forsyth Street": dict(l=4.6, r=4.6, p="", c="yellow"),
    "Forsyth Way": dict(l=5.6, r=5.6, p="lr", c="yellow"),
    "Parker Street": dict(l=5.4, r=5.4, p="lr", c="yellow"),
    "Ruggles Street": dict(l=5.3, r=5.3, c="yellow"),
    "Leon Street": dict(l=3.4, r=3.4),
    "Saint Botolph Street": dict(l=4.2, r=4.2, p="r"),
    "Gainsborough Street": dict(l=4.9, r=4.9, p="lr"),
    "Saint Stephen Street": dict(l=4.7, r=4.7, p="lr"),
    "Symphony Road": dict(l=4.2, r=4.2, p="lr"),
    "Opera Place": dict(l=4.9, r=4.9, p="lr"),
    "Speare Place": dict(l=3.6, r=3.6),
    "Westland Avenue": dict(l=7.2, r=7.2, p="lr", c="yellow"),
    "Camden Street": dict(l=4.6, r=4.6, p="lr", c="yellow"),
    "Fenway": dict(l=4.8, r=4.8, p="r"),
    "Greenleaf Street": dict(l=3.2, r=3.2),
}
# Single ways that differ from their street.
WAYS = {
    485257979: dict(l=4.3, r=5.0, p="r", div=-1.05),       # Huntington outbound in front of the shops, with a parking lane
    301735941: dict(l=5.2, r=5.2),              # Forsyth Street turning circle
    8651581: dict(l=6.6, r=6.6, p="lr", c="yellow"),
    798289592: dict(l=4.9, r=4.9, p="l", c="yellow"),
}


def spec(w):
    """dict(l, r, p, c, lanes) of a road way."""
    n = w["name"] or ""
    h = w["highway"]
    one = w["oneway"] == "yes"
    lanes = int(w["lanes"] or (1 if one else 2))
    d = dict(l=0, r=0, p="", c="" if one or lanes < 2 else "yellow", lanes=lanes, one=one, name=n)
    park = 4.2 if h == "residential" else 0
    half = (lanes * (3.1 if h == "residential" else 3.4) + park) / 2 + 0.2
    if h == "busway":
        half = 3.9 if not n.startswith("Ruggles - Lower") else 3.6
        d["c"] = ""
    if h == "primary_link":
        half = 2.6 + 1.6 * (lanes - 1)
        d["c"] = ""
    if h == "residential":
        d["p"] = "lr"
        d["c"] = ""
    d["l"] = d["r"] = half
    d.update({k: v for k, v in STREETS.get(n, {}).items()})
    if n == "Columbus Avenue" and h == "unclassified":
        d.update(l=4.2, r=4.2, p="r", c="" if one else "yellow")
    if n == "Massachusetts Avenue" and one:
        d.update(l=5.6, r=5.6, p="r", c="")
    if n == "Ruggles Street" and one:
        d.update(l=3.6, r=3.6, c="")
    if n == "Tremont Street" and not one:
        d.update(l=8.6, r=8.6, c="yellow")
    if n == "Melnea Cass Boulevard" and not one:
        d.update(l=7.4, r=7.4, c="yellow")
    if n in ("Hemenway Street", "Forsyth Street") and one and w.id != 301735941:
        d.update(c="")
    d.update(WAYS.get(w.id, {}))
    return d


class Road:
    __slots__ = ("way", "spec", "pts", "line", "name")

    def __init__(self, way):
        self.way, self.spec, self.name = way, spec(way), way["name"] or ""
        self.pts = smooth(way.pts, 2, 2.0) if len(way.pts) > 2 else way.pts
        self.line = LineString(self.pts)

    def poly(self, grow=0.0):
        """Carriageway, flat at the ends."""
        s = self.spec
        a = self.line.buffer(s["r"] + grow, cap_style="flat", join_style="mitre", single_sided=True)
        b = self.line.buffer(-(s["l"] + grow), cap_style="flat", join_style="mitre", single_sided=True)
        return shapely.union_all([g if g.is_valid else g.buffer(0) for g in (a, b)])


def load_roads(osm):
    out = []
    for w in osm.ways:
        if w["highway"] in DRIVE and w["tunnel"] != "yes" and (w["layer"] or "0") in ("0", "1", "2") and w["area"] != "yes":
            out.append(Road(w))
    return out


CIRCLE = (-96.0, 212.0, 7.5, 18.6)          # Forsyth Street turning circle: centre, island radius, outer kerb radius
DUAL = ("Huntington Avenue", "Melnea Cass Boulevard", "Massachusetts Avenue", "Tremont Street", "Columbus Avenue", "Ruggles Street")


def medians(roads, raw, reach=9.2):
    """Islands between the two directions of a divided street. Junctions stay open because `raw` holds every road."""
    out = []
    for n in DUAL:
        one = [r for r in roads if r.name == n and r.spec["one"]]
        if len(one) > 1:
            u = shapely.union_all([r.poly() for r in one])
            out.append(u.buffer(reach, 4).buffer(-reach, 4).difference(raw))
    g = shapely.union_all(out).buffer(-0.45, 4).buffer(0.45, 6)
    return shapely.union_all([p for p in shapely.get_parts(g) if p.area > 12])


def carriageways(roads, corner=4.0):
    """(asphalt between the kerbs with rounded corners at junctions, islands between divided carriageways)."""
    cx, cz, r0, r1 = CIRCLE
    ring = Point(cx, cz).buffer(r1, 32).difference(Point(cx, cz).buffer(r0, 24))
    g = [r.poly() for r in roads if r.way.id != 301735941]
    # Joints between ways of one street, and the middle of junctions, are filled with a disc of the narrower road.
    at = defaultdict(list)
    for r in roads:
        for i in (0, -1):
            at[tuple(np.round(r.way.pts[i], 2))].append(min(r.spec["l"], r.spec["r"]))
    g += [Point(p).buffer(min(v) - 0.02, 12) for p, v in at.items() if len(v) > 1 and math.hypot(p[0] - cx, p[1] - cz) > r1 + 2]
    raw = shapely.union_all(g + [ring], grid_size=0.001).buffer(0.3, 4).buffer(-0.3, 4)
    isl = medians(roads, raw)
    u = raw.buffer(corner, 6).buffer(-corner, 6).difference(isl).difference(Point(cx, cz).buffer(r0, 24))
    return u.buffer(-0.05).buffer(0.05), isl
