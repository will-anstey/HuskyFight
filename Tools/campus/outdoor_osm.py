"""OpenStreetMap features in campus metres (x east, z south), for the outdoor generator."""
import json
import os

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

from geo import world

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class Feature:
    """One node, way or relation: id, type, tags, pts (N,2) and closed."""
    __slots__ = ("id", "type", "tags", "pts", "nodes", "rings")

    def __init__(self, e):
        self.id, self.type, self.tags = e["id"], e["type"], e.get("tags") or {}
        self.nodes, self.rings = e.get("nodes"), None
        if self.type == "node":
            self.pts = np.array([world(e["lat"], e["lon"])])
        elif self.type == "way":
            self.pts = np.array([world(p["lat"], p["lon"]) for p in e["geometry"]])
        else:
            self.pts = np.zeros((0, 2))
            self.rings = [(m.get("role"), np.array([world(p["lat"], p["lon"]) for p in m["geometry"]]))
                          for m in e.get("members", []) if m.get("geometry")]

    def __getitem__(self, k):
        return self.tags.get(k)

    @property
    def closed(self):
        return self.type == "relation" or (len(self.pts) > 3 and np.allclose(self.pts[0], self.pts[-1]))

    @property
    def line(self):
        return LineString(self.pts)

    @property
    def point(self):
        return Point(self.pts[0]) if self.type == "node" else self.poly.centroid

    @property
    def poly(self):
        """Valid polygon of a closed way or of a multipolygon relation (outer ways are joined)."""
        if self.type == "way":
            g = Polygon(self.pts) if len(self.pts) > 3 else Polygon()
        else:
            out = shapely.polygonize([LineString(p) for r, p in self.rings if r in ("outer", "outline", "part") and len(p) > 1])
            g = shapely.union_all(list(out.geoms))
            inner = shapely.polygonize([LineString(p) for r, p in self.rings if r == "inner" and len(p) > 1])
            g = g.difference(shapely.union_all(list(inner.geoms)))
        return g if g.is_valid else shapely.make_valid(g).buffer(0)


class Osm:
    def __init__(self, path=os.path.join(ROOT, "Data/osm/campus_raw.json")):
        self.all = [Feature(e) for e in json.load(open(path))["elements"]]
        self.by_id = {(f.type, f.id): f for f in self.all}
        self.nodes = [f for f in self.all if f.type == "node"]
        self.ways = [f for f in self.all if f.type == "way"]

    def way(self, i):
        return self.by_id[("way", i)]

    def select(self, items=None, **tags):
        """Features whose tags match: a value, a tuple of values, or True for any value."""
        out = []
        for f in self.all if items is None else items:
            for k, v in tags.items():
                t = f.tags.get(k.replace("__", ":"))
                if t is None or (v is not True and (t not in v if isinstance(v, (tuple, set, list)) else t != v)):
                    break
            else:
                out.append(f)
        return out

    def buildings(self):
        """(feature, polygon) of every mapped building outline, without building:part ways."""
        out = []
        for f in self.all:
            if "building" in f.tags and f.type != "node" and f.closed:
                g = f.poly
                if g.area > 4:
                    out.append((f, g))
        return out


def smooth(pts, passes=2, max_cut=1.2):
    """Rounds the corners of a polyline (Chaikin, but each cut is limited to max_cut metres)."""
    p = np.asarray(pts, float)
    for _ in range(passes):
        if len(p) < 3:
            return p
        out = [p[0]]
        for a, b, c in zip(p[:-2], p[1:-1], p[2:]):
            la, lc = np.linalg.norm(a - b), np.linalg.norm(c - b)
            if la < 1e-6 or lc < 1e-6:
                continue
            ta, tc = min(0.25 * la, max_cut), min(0.25 * lc, max_cut)
            out += [b + (a - b) * ta / la, b + (c - b) * tc / lc]
        p = np.array(out + [p[-1]])
    return p


def resample(pts, step):
    """Points every step metres along a polyline, ends included; also returns unit tangents."""
    p = np.asarray(pts, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n = max(1, int(round(d[-1] / step)))
    s = np.linspace(0, d[-1], n + 1)
    q = np.c_[np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])]
    t = np.gradient(q, axis=0) if len(q) > 2 else np.repeat((q[-1:] - q[:1]), len(q), 0)
    return q, t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9), s
