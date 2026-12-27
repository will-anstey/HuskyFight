"""Collects outdoor geometry in named layers and turns it into chunk files (docs/ARCHITECTURE.md, sections 6 to 8).

A layer is (chunk key, section name). The chunk key "tile" is spread over the terrain tiles by triangle centroid;
any other key becomes a chunk of its own, for example "ruggles_station".
"""
import itertools
import math
import os
import sys
from collections import defaultdict

import numpy as np
import shapely

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "Tools"))
import hfa  # noqa: E402
import steps  # noqa: E402

TAGS = {n: i for i, n in enumerate("concrete brick metal wood glass grass dirt carpet tile snow fabric foliage water asphalt plastic flesh ice".split())}
LOOT = {"floor": 0, "bin": 1, "locker": 2, "vending": 3}
OPEN = (255, 0, 0, 128)     # vertex colour: unoccluded, clean, no wind, neutral variation

WARM, NEUTRAL, COOL, BLUE = (1.0, 0.78, 0.52), (1.0, 0.89, 0.76), (0.86, 0.93, 1.0), (0.12, 0.32, 1.0)
EMISSIVE = ("light_warm", "light_panel", "led_blue", "led_red", "screen_on", "sign_exit")

# Every prop that is lit at night. put() adds one LightDef per lamp head, so a lamp can never be placed without its light.
# Intensity is illuminance at 1 m where 1.0 is white paper in a normally lit room (ARCHITECTURE, "Light and emission units").
# "at" is the fallback head position (local, front facing -z) while the prop file does not exist; "of" names the emissive
# materials to look for. The renderer makes its own light for light_panel and light_warm surfaces that have no LightDef
# within 0.75 m, so ours must sit on the emissive surface.
LIT = {
    "lamp_campus": dict(at=[(0, 4.3, 0)], of=("light_warm", "light_panel"), color=WARM, intensity=25, range=18),
    "lamp_street": dict(at=[(0, 8.2, -1.4)], of=("light_warm", "light_panel"), color=NEUTRAL, intensity=40, range=25),
    "phone_blue_light": dict(at=[(0, 2.75, 0)], of=("led_blue", "light_panel", "light_warm"), color=BLUE, intensity=2.4, range=10),
    "bus_shelter": dict(at=[(0, 2.25, 0)], of=("light_panel", "light_warm", "screen_on"), color=COOL, intensity=4, range=8),
    "sign_campus": dict(at=[(0, 1.6, -0.25)], of=("light_panel", "light_warm", "screen_on"), color=NEUTRAL, intensity=2, range=6),
    "kiosk_info": dict(at=[(0, 1.5, -0.25)], of=("screen_on", "light_panel"), color=COOL, intensity=2, range=6),
    "light_strip": dict(at=[(0, 0, 0)], of=("light_panel", "light_warm"), color=COOL, intensity=4, range=10),
    "light_globe": dict(at=[(0, 0, 0)], of=("light_warm", "light_panel"), color=WARM, intensity=3, range=7),
    "light_pendant": dict(at=[(0, -0.4, 0)], of=("light_warm", "light_panel"), color=WARM, intensity=3, range=8),
    "sign_exit_wall": dict(at=[(0, 0, -0.05)], of=("sign_exit",), color=(1.0, 0.12, 0.08), intensity=0.6, range=4),
    "truck_food": dict(at=[(0, 2.2, -1.3)], of=("light_warm", "light_panel"), color=WARM, intensity=4, range=9),
}

MAPS = [f"sign_campus_{k}" for k in ("centennial", "isec", "krentzman", "west")]      # campus maps with their own "you are here"
LIT.update({k: LIT["sign_campus"] for k in MAPS})


def yaw_dir(yaw):
    """Forward (x, z) of a yaw angle: 0 is north (-z), positive turns towards east."""
    return np.array([math.sin(yaw), -math.cos(yaw)])


def dir_yaw(dx, dz):
    return math.atan2(dx, -dz)


def yaw_matrix(yaw):
    """Rotation about +y that takes a model facing -z to the given yaw (same as yawRotation in Swift)."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


def quat_from_matrix(m):
    """x, y, z, w."""
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t + 1) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(max(1e-12, 1 + m[i, i] - m[j, j] - m[k, k])) * 2
        q = [0, 0, 0, (m[k, j] - m[j, k]) / s]
        q[i], q[j], q[k] = s / 4, (m[j, i] + m[i, j]) / s, (m[k, i] + m[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


def frame(direction, up=(0, 1, 0)):
    """Right-handed basis with columns (along, up', side) for a direction in space."""
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    s = np.cross(d, np.asarray(up, float))
    if np.linalg.norm(s) < 1e-6:
        s = np.cross(d, (1, 0, 0))
    s /= np.linalg.norm(s)
    return np.stack([d, np.cross(s, d), s], 1)


def triangulate(polys):
    """Constrained Delaunay triangles of polygons. Returns (T,3,2) corners and the polygon index of each."""
    polys = np.asarray(polys, dtype=object)
    if len(polys) == 0:
        return np.zeros((0, 3, 2)), np.zeros(0, int)
    col = shapely.constrained_delaunay_triangles(polys)
    parts, idx = shapely.get_parts(col, return_index=True)
    return shapely.get_coordinates(parts).reshape(-1, 4, 2)[:, :3], idx


def rot_uv(xz, angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.c_[xz[:, 0] * c + xz[:, 1] * s, -xz[:, 0] * s + xz[:, 1] * c]


def offset_points(p, d):
    """Vertices of a polyline moved d metres to the walker's right (z south), with mitred corners."""
    p = np.asarray(p, float)
    e = np.diff(p, axis=0)
    e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
    r = np.c_[-e[:, 1], e[:, 0]]
    if np.allclose(p[0], p[-1]) and len(p) > 3:
        a, b = np.r_[r[-1:], r], np.r_[r, r[:1]]
    else:
        a, b = np.r_[r[:1], r], np.r_[r, r[-1:]]
    m = a + b
    l = np.linalg.norm(m, axis=1, keepdims=True)
    m = np.where(l > 1e-6, m / np.maximum(l, 1e-9), a)
    k = np.maximum((m * a).sum(1, keepdims=True), 0.45)
    return p + m / k * d


class Props:
    """Sizes and lamp heads of the prefabs, read from Assets/props when the files exist."""
    # width (x), height (y), depth (z) used until the prop agent has delivered the mesh
    SIZE = dict(lamp_campus=(.5, 4.6, .5), lamp_street=(.5, 8.6, 3), bench_campus=(1.8, .9, .7), bench_stone=(1.8, .46, .5),
                table_picnic=(1.8, .76, 1.6), chair_adirondack=(.75, .95, .9), bike_rack=(1.8, .9, .7), bike=(.6, 1.05, 1.75),
                bollard=(.2, 1, .2), hydrant=(.4, .8, .4), mailbox=(.6, 1.25, .6), traffic_light=(.6, 5, .6), sign_street=(.8, 3, .8),
                sign_stop=(.75, 2.8, .1), sign_campus=(1.2, 2.2, .3), banner_pole=(1.4, 5, .3), phone_blue_light=(.4, 2.9, .4),
                planter=(1.2, .9, 1.2), dumpster=(2, 1.5, 1.4), cone=(.36, .7, .36), barrier=(1.8, 1, .5), fence_iron=(2.4, 1.2, .08),
                fence_chain=(3, 2.4, .08), car_sedan=(1.85, 1.45, 4.7), car_suv=(1.95, 1.75, 4.8), van=(2, 2.3, 5.5), bus=(2.6, 3.2, 12.2),
                truck_food=(2.4, 3.1, 6.6), train_orange_car=(3, 3.7, 19.8), train_green_car=(2.65, 3.6, 22), train_commuter_car=(3.05, 4.7, 26),
                bus_shelter=(3.6, 2.5, 1.5), statue_husky=(1.2, 1.7, 2), tree_locust=(8, 11, 8), tree_oak=(9, 12, 9), tree_maple=(8, 11, 8),
                tree_elm=(9, 13, 9), tree_pine=(5, 12, 5), tree_small=(4, 5, 4), hedge=(2, 1, .8), shrub=(1.1, .9, 1.1), trash_bin=(.6, 1, .6),
                recycling_bin=(.6, 1, .6), table_cafe=(.8, .75, .8), chair_cafe=(.5, .85, .5), kiosk_info=(1, 2, .4), hoop_basketball=(1.8, 3.9, 1.5),
                bleacher=(6, 1.6, 2.6), bin_closed=(.8, 1, .8), sculpture_plinth=(1, 1.8, 1), light_strip=(1.2, .1, .2), poster=(.6, .9, .03))

    def __init__(self):
        self.cache = {}

    def get(self, name):
        """dict(lo, hi, heads, exists)"""
        if name not in self.cache:
            w, h, d = self.SIZE.get(name, (1, 1, 1))
            e = dict(lo=np.array([-w / 2, 0, -d / 2]), hi=np.array([w / 2, h, d / 2]), heads=None, exists=False)
            path = os.path.join(ROOT, "Assets/props", name + ".hfa")
            if os.path.exists(path):
                _, meta, a = hfa.read(path)
                e.update(lo=np.array(meta["bounds"]["min"], float), hi=np.array(meta["bounds"]["max"], float), exists=True)
                want = LIT.get(name, {}).get("of", ())
                for mat in want:
                    heads = [self.clusters(a["position"][np.unique(a["index"].reshape(-1)[s["indexOffset"]:s["indexOffset"] + s["indexCount"]])])
                             for s in meta["lods"][0]["submeshes"] if s["material"] == mat and s["indexCount"]]
                    if heads:
                        e["heads"] = [c for h in heads for c in h]
                        break
            self.cache[name] = e
        return self.cache[name]

    @staticmethod
    def clusters(p, gap=0.6):
        """Centres of separate groups of emissive vertices, at most four."""
        left, out = np.asarray(p, float), []
        while len(left) and len(out) < 4:
            sel = np.zeros(len(left), bool)
            sel[0] = True
            while True:
                c0, c1 = left[sel].min(0) - gap, left[sel].max(0) + gap
                n = ((left > c0) & (left < c1)).all(1)
                if n.sum() == sel.sum():
                    break
                sel = n
            out.append((left[sel].min(0) + left[sel].max(0)) / 2)
            left = left[~sel]
        return out

    def width(self, name):
        p = self.get(name)
        return float(p["hi"][0] - p["lo"][0])


Props.SIZE.update({k: Props.SIZE["sign_campus"] for k in MAPS})
PROPS = Props()


class Scene:
    def __init__(self):
        self.geo = defaultdict(list)        # (key, section, material) -> [(P, N, UV, C, T)]
        self.section_info = {}              # (key, section) -> dict(role, floor, drawDistance)
        self.inst = defaultdict(list)       # key -> [(prefab, 12 floats, section)]
        self.boxes = defaultdict(list)      # key -> [(10 floats, tag)]
        self.tris = defaultdict(list)       # key -> [(P (n,3,3), tag)]
        self.flights = defaultdict(list)    # key -> [9 floats], see steps.py
        self.lights = defaultdict(list)     # key -> [(16 floats, section)]
        self.loot = defaultdict(list)       # key -> [(x, y, z, yaw, kind)]
        self.doors, self.rooms, self.floors, self.elevators = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
        self.names = {}
        self.missing = defaultdict(int)     # props that were asked for but have no file yet

    # ---- sections -------------------------------------------------------------------------------------------------
    def section(self, layer, role="terrain", draw=None, floor=None):
        self.section_info[layer] = dict(role=role, drawDistance=draw, floor=floor)
        return layer

    # ---- raw geometry ---------------------------------------------------------------------------------------------
    def mesh(self, layer, material, P, N, UV, T, C=None):
        P = np.asarray(P, np.float64).reshape(-1, 3)
        T = np.asarray(T, np.int64).reshape(-1, 3)
        if len(T) == 0:
            return
        N = np.broadcast_to(np.asarray(N, np.float64), P.shape)
        C = np.broadcast_to(np.asarray(OPEN if C is None else C, np.uint8), (len(P), 4))
        self.geo[(layer[0], layer[1], material)].append((P, N, np.asarray(UV, np.float64).reshape(-1, 2), C, T))

    def flat(self, layer, material, corners, uv=None, C=None, double=False):
        """Flat shaded convex polygon given counter-clockwise from its front, with metric UVs."""
        P = np.asarray(corners, float)
        n = np.zeros(3)
        for a, b in zip(P, np.roll(P, -1, 0)):
            n += np.cross(a, b)
        l = np.linalg.norm(n)
        if l < 1e-9:
            return
        n /= l
        if uv is None:
            uv = planar_uv(P, n)
        T = [(0, i, i + 1) for i in range(1, len(P) - 1)]
        self.mesh(layer, material, P, n, uv, T, C)
        if double:
            self.mesh(layer, material, P, -n, uv, [t[::-1] for t in T], C)

    def box(self, layer, material, center, half, yaw=0.0, rot=None, skip="", tag=None, C=None, mats=None):
        """Box with metric UVs. skip leaves out faces: any of "+x-x+y-y+z-z" (local axes). tag adds a collision box."""
        R = yaw_matrix(yaw) if rot is None else np.asarray(rot, float)
        c, h = np.asarray(center, float), np.asarray(half, float)
        drop = {skip[i:i + 2] for i in range(0, len(skip), 2)}
        for name, axis, sign in (("+x", 0, 1), ("-x", 0, -1), ("+y", 1, 1), ("-y", 1, -1), ("+z", 2, 1), ("-z", 2, -1)):
            if name in drop:
                continue
            u, v = [(2, 1), (0, 2), (0, 1)][axis]
            n = np.zeros(3)
            n[axis] = sign
            q = np.zeros((4, 3))
            for i, (a, b) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
                q[i, axis], q[i, u], q[i, v] = sign * h[axis], a * h[u], b * h[v]
            uv = np.c_[q[:, u], -q[:, v]] + (c[0] + c[2], -c[1] if axis != 1 else 0)
            t = [(0, 1, 2), (0, 2, 3)]
            if np.dot(np.cross(q[1] - q[0], q[2] - q[0]), n) < 0:
                t = [(0, 2, 1), (0, 3, 2)]
            self.mesh(layer, (mats or {}).get(name, material), q @ R.T + c, R @ n, uv, t, C)
        if tag is not None:
            self.cbox(layer[0], c, h, R, tag)

    def beam(self, layer, material, a, b, w, h, up=(0, 1, 0), tag=None, skip="", C=None):
        """Box from a to b with width w (sideways) and height h (along up)."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        l = np.linalg.norm(b - a)
        if l < 1e-6:
            return
        self.box(layer, material, (a + b) / 2, (l / 2, h / 2, w / 2), rot=frame(b - a, up), tag=tag, skip=skip, C=C)

    def tube(self, layer, material, pts, r, sides=8, caps=True, C=None):
        """Round pipe through points, with smooth normals and mitred joints."""
        p = np.asarray(pts, float)
        n = len(p)
        seg = np.diff(p, axis=0)
        seg /= np.maximum(np.linalg.norm(seg, axis=1, keepdims=True), 1e-9)
        t = np.r_[seg[:1], seg[:-1] + seg[1:], seg[-1:]] if n > 2 else np.r_[seg, seg]
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        ref = np.array([0, 1, 0.0]) if abs(t[0][1]) < 0.9 else np.array([1, 0, 0.0])
        s = np.cross(t[0], ref)
        s /= np.linalg.norm(s)
        ang = np.linspace(0, 2 * math.pi, sides + 1)
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        P, N, UV = [], [], []
        for i in range(n):
            s = s - t[i] * np.dot(s, t[i])
            s /= np.linalg.norm(s)
            u = np.cross(s, t[i])
            k = 1 / max(0.5, float(np.dot(t[i], seg[i]))) if 0 < i < n - 1 else 1.0
            nn = np.outer(np.cos(ang), s) + np.outer(np.sin(ang), u)
            P.append(p[i] + nn * r * k)
            N.append(nn)
            UV.append(np.c_[ang * r, np.full(sides + 1, d[i])])
        P, N, UV = np.concatenate(P), np.concatenate(N), np.concatenate(UV)
        m = sides + 1
        T = []
        for i in range(n - 1):
            for j in range(sides):
                a, b, c, e = i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j
                T += [(a, b, c), (a, c, e)]
        T = np.array(T)
        if np.dot(np.cross(P[T[0, 1]] - P[T[0, 0]], P[T[0, 2]] - P[T[0, 0]]), N[T[0, 0]]) < 0:
            T = T[:, ::-1]
        self.mesh(layer, material, P, N, UV, T, C)
        if caps:
            for i, sg in ((0, -1), (n - 1, 1)):
                ring = P[i * m:(i + 1) * m - 1]
                q = ring if np.dot(np.cross(ring[1] - ring[0], ring[2] - ring[0]), t[i] * sg) > 0 else ring[::-1]
                self.flat(layer, material, q, C=C)

    def prism(self, layer, material, poly, y0, y1, side=None, bottom=False, top=True, angle=0.0, C=None, tag=None, smooth=False, slope=None, walls=True):
        """Vertical extrusion of a polygon in the xz plane. slope(xz) may add height to the top and the bottom."""
        f = (lambda q: np.zeros(len(q))) if slope is None else slope
        for g in shapely.get_parts(poly):
            if g.geom_type != "Polygon" or g.is_empty or g.area < 1e-6:
                continue
            tri, _ = triangulate([g])
            xz = tri.reshape(-1, 2)
            a2 = (tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1]) - (tri[:, 1, 1] - tri[:, 0, 1]) * (tri[:, 2, 0] - tri[:, 0, 0])
            T = np.arange(len(xz)).reshape(-1, 3)
            up = np.where((a2 < 0)[:, None], T, T[:, ::-1])
            uv = rot_uv(xz, angle)
            if top:
                self.mesh(layer, material, np.c_[xz[:, 0], y1 + f(xz), xz[:, 1]], (0, 1, 0), uv, up, C)
            if bottom:
                self.mesh(layer, material, np.c_[xz[:, 0], y0 + f(xz), xz[:, 1]], (0, -1, 0), uv, up[:, ::-1], C)
            rings = [(g.exterior, True)] + [(r, False) for r in g.interiors]
            for ring, outer in rings if walls else []:
                self.wall_ring(layer, side or material, np.array(ring.coords), y0, y1, ring.is_ccw == outer, C, smooth, f)
            if tag is not None:
                if top:
                    self.ctri(layer[0], np.c_[xz[:, 0], y1 + f(xz), xz[:, 1]].reshape(-1, 3, 3), tag)
                if bottom:
                    self.ctri(layer[0], np.c_[xz[:, 0], y0 + f(xz), xz[:, 1]].reshape(-1, 3, 3), tag)
                for ring, _ in rings if walls else []:
                    q = np.array(ring.coords)
                    lo, hi = y0 + f(q), y1 + f(q)
                    a, b = np.c_[q[:-1, 0], lo[:-1], q[:-1, 1]], np.c_[q[1:, 0], lo[1:], q[1:, 1]]
                    c, d = np.c_[q[1:, 0], hi[1:], q[1:, 1]], np.c_[q[:-1, 0], hi[:-1], q[:-1, 1]]
                    self.ctri(layer[0], np.r_[np.stack([a, b, c], 1), np.stack([a, c, d], 1)], tag)

    def wall_ring(self, layer, material, pts, y0, y1, right=True, C=None, smooth=False, f=None):
        """Vertical strip along a polyline in (x, z). Its front is on the right of the walking direction when the plane is
        drawn with +z up, which is the outside of a counter-clockwise shapely ring. y0 and y1 may be arrays per segment."""
        p = np.asarray(pts, float)
        if not right:
            p = p[::-1]
        e = np.diff(p, axis=0)
        l = np.linalg.norm(e, axis=1)
        k = l > 1e-5
        if not k.all():
            p = np.r_[p[:1], p[1:][k]]
            e, l = e[k], l[k]
        if len(e) == 0:
            return
        s = np.r_[0, np.cumsum(l)]
        h = np.zeros(len(p)) if f is None else f(p)
        m = len(e)
        a, b = p[:-1], p[1:]
        lo0, lo1, hi0, hi1 = (np.broadcast_to(v, m) for v in (np.asarray(y0) + h[:-1], np.asarray(y0) + h[1:], np.asarray(y1) + h[:-1], np.asarray(y1) + h[1:]))
        P = np.stack([np.c_[a[:, 0], lo0, a[:, 1]], np.c_[b[:, 0], lo1, b[:, 1]], np.c_[b[:, 0], hi1, b[:, 1]], np.c_[a[:, 0], hi0, a[:, 1]]], 1).reshape(-1, 3)
        UV = np.stack([np.c_[s[:-1], -lo0], np.c_[s[1:], -lo1], np.c_[s[1:], -hi1], np.c_[s[:-1], -hi0]], 1).reshape(-1, 2)
        n3 = np.c_[e[:, 1] / l, np.zeros(m), -e[:, 0] / l]
        if smooth:
            closed = np.allclose(p[0], p[-1])
            n0 = n3 + np.r_[n3[-1:] if closed else n3[:1], n3[:-1]]
            n1 = n3 + np.r_[n3[1:], n3[:1] if closed else n3[-1:]]
            n0 /= np.maximum(np.linalg.norm(n0, axis=1, keepdims=True), 1e-9)
            n1 /= np.maximum(np.linalg.norm(n1, axis=1, keepdims=True), 1e-9)
            N = np.stack([n0, n1, n1, n0], 1).reshape(-1, 3)
        else:
            N = np.repeat(n3, 4, 0)
        b0 = np.arange(m)[:, None] * 4
        T = np.r_[b0 + (0, 2, 1), b0 + (0, 3, 2)]
        i = int(np.argmax(np.asarray(hi0) - np.asarray(lo0)))
        if np.dot(np.cross(P[T[i, 1]] - P[T[i, 0]], P[T[i, 2]] - P[T[i, 0]]), n3[i]) < 0:
            T = T[:, ::-1]
        self.mesh(layer, material, P, N, UV, T, C)

    def strip(self, layer, material, A, B, flip=False, smooth=False, tag=None, C=None, u0=0.0, v0=0.0, normal=None):
        """Quads between two 3D polylines with the same number of points: A0 A1 B1 B0 is counter-clockwise from the front."""
        A, B = np.asarray(A, float), np.asarray(B, float)
        m = len(A) - 1
        if m < 1:
            return
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))] + u0
        w = np.linalg.norm(B - A, axis=1)
        P = np.stack([A[:-1], A[1:], B[1:], B[:-1]], 1)
        UV = np.stack([np.c_[s[:-1], np.full(m, v0)], np.c_[s[1:], np.full(m, v0)], np.c_[s[1:], v0 - w[1:]], np.c_[s[:-1], v0 - w[:-1]]], 1)
        n = np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        if flip:
            n = -n
        if normal is not None:
            N = np.broadcast_to(np.asarray(normal, float), (m * 4, 3))
        elif smooth:
            closed = np.allclose(A[0], A[-1])
            k = np.r_[n[-1:] if closed else n[:1], n, n[:1] if closed else n[-1:]]
            v = k[:-1] + k[1:]
            v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
            N = np.stack([v[:-1], v[1:], v[1:], v[:-1]], 1).reshape(-1, 3)
        else:
            N = np.repeat(n, 4, 0)
        b = np.arange(m)[:, None] * 4
        T = np.r_[b + (0, 2, 1), b + (0, 3, 2)] if flip else np.r_[b + (0, 1, 2), b + (0, 2, 3)]
        V = P.reshape(-1, 3)
        self.mesh(layer, material, V, N, UV.reshape(-1, 2), T, C)
        if tag is not None:
            self.ctri(layer[0], V[T], tag)

    def wall(self, layer, material, pts, a, b, y0, y1, top=None, ends=True, tag="concrete", smooth=False, C=None, sides="ab", under=False, box=False):
        """Thick wall along a polyline in (x, z) between the offsets a < b to the walker's right (z south). Heights are
        numbers or one value per point. top: another material for the upper side. box: collision as boxes per segment."""
        p = np.asarray(pts, float)
        n = len(p)
        y0, y1 = np.broadcast_to(np.asarray(y0, float), n), np.broadcast_to(np.asarray(y1, float), n)
        q = {k: offset_points(p, d) for k, d in (("a", a), ("b", b))}
        P = {(k, e): np.c_[q[k][:, 0], y, q[k][:, 1]] for k in "ab" for e, y in ((0, y0), (1, y1))}
        ct = None if box else tag
        if "b" in sides:
            self.strip(layer, material, P["b", 0], P["b", 1], smooth=smooth, tag=ct, C=C, v0=-float(y0[0]))
        if "a" in sides:
            self.strip(layer, material, P["a", 0], P["a", 1], flip=True, smooth=smooth, tag=ct, C=C, v0=-float(y0[0]))
        self.strip(layer, top or material, P["a", 1], P["b", 1], flip=True, tag=ct, C=C)
        if under:
            self.strip(layer, material, P["a", 0], P["b", 0], tag=ct, C=C)
        if ends:
            for i, f in ((0, True), (n - 1, False)):
                quad = [P["a", 0][i], P["b", 0][i], P["b", 1][i], P["a", 1][i]]
                self.flat(layer, material, quad if f else quad[::-1], C=C)
                if ct is not None:
                    self.cquad(layer[0], *quad, tag)
        if box and tag is not None:
            m = (a + b) / 2
            c = offset_points(p, m)
            for i in range(n - 1):
                d = c[i + 1] - c[i]
                l = np.linalg.norm(d)
                if l < 0.02:
                    continue
                lo, hi = min(y0[i], y0[i + 1]), max(y1[i], y1[i + 1])
                mid = (c[i] + c[i + 1]) / 2
                self.cbox(layer[0], (mid[0], (lo + hi) / 2, mid[1]), ((b - a) / 2, (hi - lo) / 2, l / 2 + min(0.12, (b - a) / 3)), dir_yaw(*d), tag)

    # ---- everything that is not triangles -------------------------------------------------------------------------
    def put(self, layer, prefab, x, y, z, yaw=0.0, scale=1.0, tilt=None):
        """Places a prefab; tilt is an extra rotation applied after the yaw. Lit prefabs get their LightDefs here."""
        if not PROPS.get(prefab)["exists"]:
            self.missing[prefab] += 1
            return
        R = yaw_matrix(yaw) * (scale if np.isscalar(scale) else np.asarray(scale, float))
        if tilt is not None:
            R = tilt @ R
        self.inst[layer[0]].append((prefab, np.c_[R, [x, y, z]].reshape(-1), layer[1]))
        if prefab in LIT:
            l = LIT[prefab]
            for head in PROPS.get(prefab)["heads"] or l["at"]:
                self.light(layer, R @ np.asarray(head, float) + (x, y, z), l["color"], l["intensity"], l["range"])

    def cbox(self, key, center, half, rot, tag):
        R = yaw_matrix(rot) if np.isscalar(rot) else rot
        self.boxes[key].append((np.r_[center, half, quat_from_matrix(R)], TAGS[tag]))

    def ctri(self, key, P, tag):
        P = np.asarray(P, float).reshape(-1, 3, 3)
        if len(P):
            self.tris[key].append((P, TAGS[tag]))

    def cquad(self, key, a, b, c, d, tag):
        self.ctri(key, [[a, b, c], [a, c, d]], tag)

    def steps(self, key, foot, d, half, h, td, n, tag, sunk=0.0):
        """Walking surface of a flight of steps, see steps.py."""
        for q in steps.surface(foot, d, half, h, td, n, sunk=sunk):
            self.cquad(key, *q, tag)
        self.flights[key].append(steps.record(foot, d, half, h, td, n))

    def croof(self, key, poly, y, tag):
        """Level collision over a polygon."""
        t, _ = triangulate([poly])
        self.ctri(key, np.stack([t[..., 0], np.full(t.shape[:2], float(y)), t[..., 1]], -1), tag)

    def light(self, layer, pos, color=WARM, intensity=25.0, range=18.0, kind=0, direction=(0, -1, 0), size=(0.1, 0.1)):
        """LightDef in the units of ARCHITECTURE section 7. kind: 0 point, 1 spot (size = outer, inner half angle), 2 panel."""
        self.lights[layer[0]].append((np.r_[pos, kind, direction, range, color, intensity, size, 0, 0].astype(float), layer[1]))

    def add_loot(self, key, x, y, z, yaw=0.0, kind="floor"):
        self.loot[key].append((x, y, z, yaw, LOOT[kind]))

    def pierced(self, names=("lamp_campus", "lamp_street", "tree_", "flagpole", "traffic_light", "banner_pole")):
        """Takes out upright props that run through a roof, a deck or a canopy, together with their light. Returns names and places.

        Lamps along a path do not know that the path leads through the lobby of a station."""
        level = []
        for parts in self.geo.values():
            for P, _, _, _, T in parts:
                t = P[T].astype(float)
                n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
                level.append(t[(np.abs(n[:, 1]) > 0.5 * np.linalg.norm(n, axis=1)) & (np.abs(n[:, 1]) > 0.02)])
        t = np.concatenate(level)
        tree = shapely.STRtree(shapely.box(t[:, :, 0].min(1), t[:, :, 2].min(1), t[:, :, 0].max(1), t[:, :, 2].max(1)))
        gone = []
        for key, items in self.inst.items():
            stay = []
            for it in items:
                if it[0].startswith(names):
                    m, p = it[1].reshape(3, 4), PROPS.get(it[0])
                    x, y, z = m[:, 3]
                    q = t[tree.query(shapely.Point(x, z))]
                    e = np.roll(q, -1, 1) - q
                    side = e[:, :, 0] * (z - q[:, :, 2]) - e[:, :, 2] * (x - q[:, :, 0])
                    n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
                    h = q[:, 0, 1] - ((x - q[:, 0, 0]) * n[:, 0] + (z - q[:, 0, 2]) * n[:, 2]) / n[:, 1] - y
                    if (((side >= 0).all(1) | (side <= 0).all(1)) & (h > 0.5) & (h < p["hi"][1] * m[1, 1] - 0.1)).any():
                        gone.append((it[0], tuple(np.round((x, y, z), 1).tolist())))
                        heads = [m[:, :3] @ np.asarray(c, float) + m[:, 3] for c in (p["heads"] or LIT.get(it[0], {}).get("at", ()))]
                        self.lights[key] = [l for l in self.lights[key] if all(np.linalg.norm(l[0][:3] - c) > 0.05 for c in heads)]
                        continue
                stay.append(it)
            self.inst[key] = stay
        return gone

    def trimmed(self, plans, gap=0.05):
        """Keeps the branches of trees out of the rooms: turns every tree whose crown reaches through an outer wall, makes it smaller where
        turning does not help, and leaves it out where neither does. Returns the numbers of trees turned, made smaller and left out."""
        solid = [(b.polygon.buffer(gap, join_style="mitre"), b.y0, b.y1) for p in plans.values() for b in p.bands]
        shapely.prepare([g for g, _, _ in solid])
        tree, crowns, count = shapely.STRtree([g for g, _, _ in solid]), {}, [0, 0, 0]

        def crown(name):
            if name not in crowns:
                _, meta, a = hfa.read(os.path.join(ROOT, "Assets/props", name + ".hfa"))
                at = [a["index"].reshape(-1)[q["indexOffset"]:q["indexOffset"] + q["indexCount"]] for l in meta["lods"][:3] for q in l["submeshes"]]
                crowns[name] = np.unique(np.round(a["position"].reshape(-1, 3)[np.unique(np.concatenate(at))] * 12), axis=0) / 12
            return crowns[name]

        def inside(name, m):
            v = crown(name) @ m[:, :3].T + m[:, 3]
            lo, hi = v.min(0), v.max(0)
            for k in tree.query(shapely.box(lo[0], lo[2], hi[0], hi[2])):
                g, y0, y1 = solid[k]
                if m[1, 3] > y1 - 0.05:                                       # it stands on this roof
                    continue
                q = v[(v[:, 1] > y0) & (v[:, 1] < y1 + 0.1)]
                if len(q) and shapely.contains_xy(g, q[:, 0], q[:, 2]).any():
                    return True
            return False

        for key, items in self.inst.items():
            stay = []
            for it in items:
                m = np.asarray(it[1], float).reshape(3, 4)
                if it[0].startswith("tree_") and inside(it[0], m):
                    for f, a in itertools.product((1.0, 0.92, 0.85, 0.78, 0.7, 0.6), np.radians(np.arange(0, 360, 20))):
                        c, s = f * math.cos(a), f * math.sin(a)
                        n = np.column_stack([m[:, :3] @ np.array([[c, 0, s], [0, f, 0], [-s, 0, c]]), m[:, 3]])
                        if not inside(it[0], n):
                            it = (it[0], n.reshape(np.shape(it[1])).astype(np.float32), *it[2:])
                            count[0 if f == 1.0 else 1] += 1
                            break
                    else:
                        count[2] += 1
                        continue
                stay.append(it)
            self.inst[key] = stay
        return tuple(count)

    def unlit(self):
        """Lit prefabs that have no LightDef within 0.75 m of a lamp head. Must be empty."""
        bad = []
        for key, items in self.inst.items():
            L = np.array([l[:3] for l, _ in self.lights[key]]) if self.lights[key] else np.zeros((0, 3))
            for prefab, m, _ in items:
                if prefab in LIT:
                    m = m.reshape(3, 4)
                    for h in PROPS.get(prefab)["heads"] or LIT[prefab]["at"]:
                        p = m[:, :3] @ np.asarray(h, float) + m[:, 3]
                        if not len(L) or np.linalg.norm(L - p, axis=1).min() > 0.75:
                            bad.append((prefab, tuple(np.round(p, 1))))
        return bad


def planar_uv(P, n):
    if abs(n[1]) > 0.8:
        return np.c_[P[:, 0], P[:, 2]]
    h = math.hypot(n[0], n[2])
    t = np.array([n[2] / h, 0, -n[0] / h])
    return np.c_[P @ t, -(P @ np.cross(n, t))]


def weld(P, N, UV, C, T):
    """Merges identical vertices."""
    k = np.ascontiguousarray(np.c_[np.round(P * 1000), np.round(N * 100), np.round(UV * 500), C].astype(np.int64))
    v = k.view(np.dtype((np.void, k.dtype.itemsize * k.shape[1]))).reshape(-1)
    _, first, inv = np.unique(v, return_index=True, return_inverse=True)
    return P[first], N[first], UV[first], C[first], inv.reshape(-1)[T]


class Chunk:
    """One finished chunk: id, name, meta (ChunkMeta as a dict) and arrays."""

    def __init__(self, id, name, meta, arrays):
        self.id, self.name, self.meta, self.arrays = id, name, meta, arrays

    @property
    def triangles(self):
        return len(self.arrays["index"]) // 3

    def write(self, folder):
        hfa.write(os.path.join(folder, self.id + ".hfa"), "chunk", self.meta, self.arrays)


def bounds_of(P):
    return dict(min=[float(v) for v in P.min(0)], max=[float(v) for v in P.max(0)])


def tile_name(i, j):
    return f"ground_{'e' if i >= 0 else 'w'}{i if i >= 0 else -i - 1}_{'s' if j >= 0 else 'n'}{j if j >= 0 else -j - 1}"


def finish(scene, tile=128.0):
    """Splits "tile" content by a square grid, sorts triangles by section and material, and returns a list of Chunk."""
    def cells(x, z):
        return (np.floor(np.asarray(x) / tile).astype(int) + 512) * 1024 + np.floor(np.asarray(z) / tile).astype(int) + 512

    def name_of(code):
        return tile_name(int(code) // 1024 - 512, int(code) % 1024 - 512)

    def home(key, x, z):
        return key if key != "tile" else name_of(cells(x, z))

    out = defaultdict(lambda: dict(geo=defaultdict(list), inst=[], boxes=[], tris=[], flights=[], lights=[], loot=[]))
    for (key, sec, mat), parts in scene.geo.items():
        for P, N, UV, C, T in parts:
            if key != "tile":
                out[key]["geo"][(sec, mat)].append((P, N, UV, C, T))
                continue
            c = P[T].mean(1)
            code = cells(c[:, 0], c[:, 2])
            if (code == code[0]).all():
                out[name_of(code[0])]["geo"][(sec, mat)].append((P, N, UV, C, T))
                continue
            srt = np.argsort(code, kind="stable")
            for g in np.split(srt, np.flatnonzero(np.diff(code[srt])) + 1):
                u, inv = np.unique(T[g], return_inverse=True)
                out[name_of(code[g[0]])]["geo"][(sec, mat)].append((P[u], N[u], UV[u], C[u], inv.reshape(-1, 3)))
    for key, items in scene.inst.items():
        for it in items:
            out[home(key, it[1][3], it[1][11])]["inst"].append(it)
    for key, items in scene.boxes.items():
        for it in items:
            out[home(key, it[0][0], it[0][2])]["boxes"].append(it)
    for key, items in scene.tris.items():
        for P, tag in items:
            if key != "tile":
                out[key]["tris"].append((P, tag))
                continue
            c = P.mean(1)
            code = cells(c[:, 0], c[:, 2])
            for v in np.unique(code):
                out[name_of(v)]["tris"].append((P[code == v], tag))
    for key, items in scene.flights.items():
        for it in items:
            out[home(key, it[0], it[2])]["flights"].append(it)
    for key, items in scene.lights.items():
        for it in items:
            out[home(key, it[0][0], it[0][2])]["lights"].append(it)
    for key, items in scene.loot.items():
        for it in items:
            out[home(key, it[0], it[2])]["loot"].append(it)

    chunks = []
    for key in sorted(out):
        o = out[key]
        infos = {s: i for (k, s), i in scene.section_info.items() if k == ("tile" if key.startswith("ground_") else key)}
        used = {s for s, _ in o["geo"]} | {s for _, _, s in o["inst"]} | {s for _, s in o["lights"]}
        if used - set(infos):
            raise KeyError(f"{key}: sections {sorted(used - set(infos))} were never declared")
        names = [s for s in infos if s in used]
        if not names:
            continue
        sections, V, idx, off, base = [], [], [], 0, 0
        prefabs = sorted({p for p, _, _ in o["inst"]})
        sidx = {s: i for i, s in enumerate(names)}
        for s in names:
            subs, box = [], []
            for (sec, mat) in sorted(k for k in o["geo"] if k[0] == s):
                acc, b = [[], [], [], [], []], 0
                for part in o["geo"][(sec, mat)]:
                    for a, v in zip(acc, part[:4] + (part[4] + b,)):
                        a.append(v)
                    b += len(part[0])
                P, N, UV, C, T = weld(*[np.concatenate(a) for a in acc])
                T = T[np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1) > 1e-7]
                if not len(T):
                    continue
                V.append((P, N, UV, C))
                idx.append(T + base)
                base += len(P)
                subs.append(dict(material=mat, indexOffset=off, indexCount=int(T.size)))
                off += int(T.size)
                box += [P.min(0), P.max(0)]
            for p, m, sec in o["inst"]:
                if sec == s:
                    e, m = PROPS.get(p), m.reshape(3, 4)
                    q = np.array([[x, y, z] for x in (e["lo"][0], e["hi"][0]) for y in (e["lo"][1], e["hi"][1]) for z in (e["lo"][2], e["hi"][2])]) @ m[:, :3].T + m[:, 3]
                    box += [q.min(0), q.max(0)]
            box += [l[:3] for l, sec in o["lights"] if sec == s]
            i = infos[s]
            d = dict(name=s, role=i["role"], bounds=bounds_of(np.array(box)), lods=[dict(maxDistance=1e9, submeshes=subs)] if subs else [])
            if i["floor"] is not None:
                d["floor"] = i["floor"]
            if i["drawDistance"]:
                d["drawDistance"] = float(i["drawDistance"])
            sections.append(d)
        cat = (lambda i, n, t: np.concatenate([v[i] for v in V]).astype(t) if V else np.zeros((0, n), t))
        nrm = cat(1, 3, np.float64)
        nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
        arrays = dict(position=cat(0, 3, np.float32), normal=nrm.astype(np.float32), uv=cat(2, 2, np.float32), color=cat(3, 4, np.uint8),
                      index=np.concatenate(idx).reshape(-1).astype(np.uint32) if idx else np.zeros(0, np.uint32))
        if o["inst"]:
            pi = {p: i for i, p in enumerate(prefabs)}
            arrays["inst_transform"] = np.array([m for _, m, _ in o["inst"]], np.float32)
            arrays["inst_prefab"] = np.array([pi[p] for p, _, _ in o["inst"]], np.uint16)
            arrays["inst_section"] = np.array([sidx[s] for _, _, s in o["inst"]], np.uint16)
        if o["boxes"]:
            arrays["col_box"] = np.array([b for b, _ in o["boxes"]], np.float32)
            arrays["col_box_tag"] = np.array([t for _, t in o["boxes"]], np.uint8)
        if o["tris"]:
            arrays["col_tri"] = np.concatenate([p for p, _ in o["tris"]]).reshape(-1, 9).astype(np.float32)
            arrays["col_tri_tag"] = np.concatenate([np.full(len(p), t, np.uint8) for p, t in o["tris"]])
        if o["flights"]:
            arrays["flight"] = steps.array(o["flights"])
        if o["lights"]:
            arrays["light"] = np.array([l for l, _ in o["lights"]], np.float32)
            arrays["light"][:, 14] = [sidx[s] for _, s in o["lights"]]
        if o["loot"]:
            arrays["loot"] = np.array([l[:4] for l in o["loot"]], np.float32)
            arrays["loot_kind"] = np.array([l[4] for l in o["loot"]], np.uint8)
        meta = dict(id=key, name=scene.names.get(key, "Grounds"), sections=sections, prefabs=prefabs,
                    bounds=dict(min=[min(s["bounds"]["min"][k] for s in sections) for k in range(3)],
                                max=[max(s["bounds"]["max"][k] for s in sections) for k in range(3)]))
        for k, src in (("doors", scene.doors), ("rooms", scene.rooms), ("floors", scene.floors), ("elevators", scene.elevators)):
            if src.get(key):
                meta[k] = src[key]
        if scene.rooms.get(key):
            meta["enterable"] = True
        chunks.append(Chunk(key, meta["name"], meta, arrays))
    return chunks


class Part:
    """What build.py expects: the fields of interior.Interior, plus pois, cameras and name."""

    def __init__(self, chunk):
        m, a = chunk.meta, chunk.arrays
        self.id, self.name, self.enterable = chunk.id, chunk.name, bool(m.get("enterable"))
        self.sections = []
        for s in m["sections"]:
            meshes = {}
            for q in (s["lods"][0]["submeshes"] if s["lods"] else []):
                i = a["index"][q["indexOffset"]:q["indexOffset"] + q["indexCount"]].astype(np.int64)
                u, inv = np.unique(i, return_inverse=True)
                meshes[q["material"]] = dict(position=a["position"][u], normal=a["normal"][u], uv=a["uv"][u], color=a["color"][u], index=inv.reshape(-1).astype(np.uint32))
            d = dict(name=s["name"], role=s["role"], meshes=meshes, bounds=s["bounds"])
            if "floor" in s:
                d["floor"] = s["floor"]
            if "drawDistance" in s:
                d["draw_distance"] = s["drawDistance"]
            self.sections.append(d)
        self.instances = [(m["prefabs"][p], t, int(s)) for p, t, s in zip(a["inst_prefab"], a["inst_transform"], a["inst_section"])] if "inst_prefab" in a else []
        for k in ("col_box", "col_box_tag", "col_tri", "col_tri_tag", "flight", "light", "loot", "loot_kind"):
            setattr(self, k, a.get(k))
        self.doors, self.rooms, self.floors, self.elevators = m.get("doors", []), m.get("rooms", []), m.get("floors", []), m.get("elevators", [])
        self.pois, self.cameras = [], []
