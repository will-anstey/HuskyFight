"""Shared geometry of the rail corridor, Ruggles Station and the pedestrian bridges, measured from OSM and the USGS model.

Station frame: `s` runs along the tracks towards Back Bay (north-east), `d` across them towards Columbus Avenue
(south-east), both in metres from the north-west Orange Line track at (-120, 299).
"""
import math

import numpy as np
import shapely
import shapely.ops
from shapely.geometry import LineString, Polygon

from outdoor_osm import resample, smooth

# Heights (game y). Real values: rails -2.9 to -3.3, Orange Line platform -2.1, concourse and upper busway about +3.75.
BALLAST, RAIL, ORANGE_PLATFORM, HIGH_PLATFORM = -3.30, -3.10, -2.05, -1.90
CONCOURSE, BUSWAY, DECK = 3.75, 3.50, 4.30
ROAD = -0.15

S0 = np.array([-120.0, 299.0])
ST = np.array([0.6684, -0.7438]) / math.hypot(0.6684, 0.7438)       # along the tracks
SN = np.array([-ST[1], ST[0]])                                       # across, towards Columbus Avenue
STATION_YAW = math.atan2(ST[0], -ST[1])                              # yaw of the direction +s


def st(s, d):
    """World (x, z) of station coordinates."""
    p = S0 + np.multiply.outer(np.asarray(s, float), ST) + np.multiply.outer(np.asarray(d, float), SN)
    return p if p.ndim > 1 else (float(p[0]), float(p[1]))


def to_st(x, z):
    v = np.stack([np.asarray(x, float) - S0[0], np.asarray(z, float) - S0[1]], -1)
    return v @ ST, v @ SN


def srect(s0, s1, d0, d1):
    return Polygon([st(s0, d0), st(s1, d0), st(s1, d1), st(s0, d1)])


# ---------------------------------------------------------------- the rail cut
# Tunnel mouths (north-west corner, south-east corner): under Ruggles Street and under Massachusetts Avenue
MOUTHS = (((-157.0, 340.8), (-131.4, 363.9)), ((410.7, -283.9), (431.4, -260.4)))


def soft(pts, step=2.0, sigma=8.0):
    """Polyline with wide, even curves: points every step metres, smoothed over sigma metres. The ends stay."""
    q, _, _ = resample(np.asarray(pts, float), step)
    n = int(math.ceil(3 * sigma / step))
    k = np.exp(-0.5 * (np.arange(-n, n + 1) * step / sigma) ** 2)
    k /= k.sum()
    i = np.arange(n, 0, -1)[:, None]
    e = np.r_[q[0] + (q[0] - q[1]) * i, q, q[-1] + (q[-1] - q[-2]) * i[::-1]]
    return np.c_[np.convolve(e[:, 0], k, "valid"), np.convolve(e[:, 1], k, "valid")]


def to_mouths(p):
    """Track between the two tunnel mouths, extended straight or cut off there."""
    far = 200.0
    u, v = p[0] - p[3], p[-1] - p[-4]
    q = np.r_[[p[0] + u / np.linalg.norm(u) * far], p, [p[-1] + v / np.linalg.norm(v) * far]]
    l = LineString(q)
    s = []
    for a, b in MOUTHS:
        a, b = np.array(a), np.array(b)
        hit = l.intersection(LineString([a - (b - a), b + (b - a)]))
        s.append(l.project(shapely.get_parts(hit)[0]))
    return resample(np.array(shapely.ops.substring(l, *s).coords), 2.0)[0]


def corridor(osm):
    """(north-west wall line, south-east wall line, polygon) of the open cut, both lines from the Ruggles Street portal to
    the Massachusetts Avenue portal."""
    w = osm.way
    nw = [(-157.0, 340.8), (-147.4, 329.0), (-136.8, 316.0), (-126.6, 303.4), st(-1.0, -2.6), st(93.0, -2.6), (-56.3, 225.2), (-43.5, 212.2), (-22.2, 191.0),
          (-4.4, 173.2), (8.6, 160.3)]
    nw += [tuple(p) for p in w(1487051620).pts[::-1]]
    se = [MOUTHS[0][1], (-111.1, 340.5), (-102.9, 331.6), (-89.6, 317.0), (-77.8, 304.0), st(50.0, 34.5), st(92.6, 34.6), st(92.6, 38.1)]
    se += [tuple(p) for p in w(1489633141).pts] + [(125.0, 84.2), (134.1, 74.0), (131.6, 71.8)]
    se += [tuple(p) for p in w(1486771697).pts if 140 < p[0] < 409.7]
    se += [(419.8, -247.9), MOUTHS[1][1]]
    nw = [p for p in nw if p[0] < 386] + [(386.7, -256.9), MOUTHS[1][0]]
    nw, se = np.array(nw), np.array(se)
    g = Polygon(np.r_[nw, se[::-1]])
    return nw, se, g if g.is_valid else g.buffer(0)


def tracks(osm):
    """Track centrelines from portal to portal as {name: (N,2)}, south-west to north-east."""
    def chain(ids):
        line = shapely.line_merge(shapely.union_all([osm.way(i).line for i in ids]))
        if line.geom_type != "LineString":
            line = max(shapely.get_parts(line), key=lambda g: g.length)
        p = np.array(line.coords)
        return p if p[0, 0] < p[-1, 0] else p[::-1]
    out = {
        "orange2": chain((9267577, 88625312, 1486430861, 1486430868, 832333343, 832333342, 88625311, 1486771699)),
        "orange1": chain((89534621, 89534625, 1486430860, 1486430867, 832333345, 832333344, 89534629)),
        "rail3": chain((89389475, 89534630, 1486430862, 1486430866, 89534627, 1021571363)),
        "rail1": chain((89389474, 89534622, 1486430863, 1486430865, 89534624, 1021571364)),
        "rail2": chain((88625315, 88625309, 1486430864, 1486430869, 27112680, 1021571365)),
    }
    # The Orange Line dives under the commuter tracks at the north-east end; here track 1 keeps its level and follows track 2.
    a, b = out["orange1"], out["orange2"]
    if a[-1, 0] < b[-1, 0] - 5:
        u = (b[-1] - b[-2]) / np.linalg.norm(b[-1] - b[-2])
        tail = np.r_[b[b[:, 0] > a[-1, 0] + 12], [b[-1] + u * 60]]
        out["orange1"] = np.r_[a, tail + 4.3 * np.array([-u[1], u[0]])]
    return {k: to_mouths(soft(v)) for k, v in out.items()}


# ---------------------------------------------------------------- light rail in Huntington Avenue
PORTAL = [(3.5, -175.4), (94.5, -223.9), (98.1, -217.2), (7.7, -169.0)]       # ramp of the Green Line: west north, east north, east south, west south
TRAM_RAIL = -0.13                                                             # top of the rails above the terrain, 2 cm above the carriageway
BEND = (-815.0, 95.0, math.radians(82))                                       # out of sight in the west: start x, radius, angle (to the south)


def tram(osm):
    """Green Line tracks as {name: (N,2)}, from the tunnel mouth to beyond the western edge of the map. west: outbound, north side."""
    w = lambda i: osm.way(i).pts
    def chain(ids):
        p = np.concatenate([w(i) for i in ids])
        p = p[np.argsort(-p[:, 0], kind="stable")]
        return p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 0.5]]
    out = {"west": chain((832390273, 832390270, 832390269)), "east": chain((832390272, 832390271, 832390268))}
    a, b = (np.array([p for p in v if p[0] > BEND[0]]) for v in out.values())
    d = a[-1] - a[-4]
    d /= np.linalg.norm(d)
    n = np.array([-d[1], d[0]])                     # to the right of the outbound direction (north)
    gap = 0.5 * (np.abs((b - a[-1]) @ n)[-6:].mean())
    mid = a[-1] - n * gap
    for v, off, name in ((a, gap, "west"), (b, -gap, "east")):
        r = BEND[1] + off
        c = mid - n * BEND[1]
        t = np.linspace(0, BEND[2], 30)[:, None]
        arc = c + (n * np.cos(t) + d * np.sin(t)) * r
        e = -n * math.sin(BEND[2]) + d * math.cos(BEND[2])
        k = (v - mid) @ d < -14
        p = soft(np.r_[v[k], arc, [arc[-1] + e * 40]])
        # centred between the walls of the tunnel ramp
        g = np.array(PORTAL)
        o, u = (g[0] + g[3]) / 2, (g[1] + g[2]) / 2 - (g[0] + g[3]) / 2
        u /= np.linalg.norm(u)
        r = np.array([-u[1], u[0]])                 # to the south
        a, b = (p - o) @ u, (p - o) @ r
        f = np.clip((a + 34) / 34, 0, 1)
        f = f * f * (3 - 2 * f)
        out[name] = o + u * a[:, None] + r * (b * (1 - f) + (-1.86 if name == "west" else 1.86) * f)[:, None]
    out["store"] = soft(w(641361705), sigma=4.0)
    return out


# ---------------------------------------------------------------- upper busway: centreline and height of the road surface
UPPER = [(-168.4, 344.5, 3.05), (-163.9, 337.7, 3.15), (-135.1, 298.8, 3.45), (-124.5, 284.5, 3.5), (-114.6, 272.5, 3.5), (-78.8, 231.5, 3.5), (-68.5, 220.8, 3.5),
         (-52.5, 204.3, 3.55), (-38.3, 190.5, 3.65), (-8.4, 164.0, 3.95), (-3.0, 160.0, 4.0), (1.6, 157.3, 4.05), (6.8, 155.6, 4.1), (13.8, 154.7, 4.1), (19.4, 155.5, 4.1),
         (23.2, 156.8, 4.1), (27.1, 159.1, 4.05), (29.9, 161.6, 4.0), (32.9, 164.8, 3.9), (35.4, 168.7, 3.85), (37.4, 174.1, 3.65), (38.1, 179.2, 3.35), (37.3, 186.4, 2.55),
         (34.1, 196.2, 1.45), (29.7, 205.0, 0.6), (25.8, 212.1, 0.14), (20.8, 220.7, 0.11), (12.0, 234.0, 0.11), (6.0, 243.2, 0.11)]
# In reality the ramp is still 1 m high where the bus lane from Columbus Avenue joins it (20.8, 220.7), and that lane climbs to it. Our ground is flat there, so the ramp comes down sooner,
# but not before the last track (its wire needs the road above to be at least 3.2 m high).
BUS_HALF = 4.1


class Ribbon:
    """A road or walkway with its own height along a centreline."""

    def __init__(self, pts, half, step=2.0, rounds=2, cut=3.0):
        p = np.array(pts, float)
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))]
        q = smooth(p[:, :2], rounds, cut)
        self.xz, self.t, self.s = resample(q, step)
        self.y = np.interp(self.s * s[-1] / self.s[-1], s, p[:, 2])
        k = np.array([1, 2, 3, 2, 1.0])
        k /= k.sum()
        for _ in range(3):
            self.y = np.convolve(np.r_[self.y[0], self.y[0], self.y, self.y[-1], self.y[-1]], k, "valid")
        self.half = half
        self.r = np.c_[-self.t[:, 1], self.t[:, 0]]            # to the right when walking along

    def edge(self, d):
        """Points at distance d to the right (negative: left)."""
        return self.xz + self.r * (np.asarray(d)[..., None] if np.ndim(d) else d)

    def poly(self, a=None, b=None, i0=0, i1=None):
        """Outline between the offsets -a and b (default: the full width)."""
        a, b = -self.half if a is None else a, self.half if b is None else b
        i1 = len(self.xz) if i1 is None else i1
        g = Polygon(np.r_[self.edge(a)[i0:i1], self.edge(b)[i0:i1][::-1]])
        return g if g.is_valid else g.buffer(0)

    def height(self, x, z):
        """Height at points, from the nearest place on the centreline."""
        l = LineString(self.xz)
        s = shapely.line_locate_point(l, shapely.points(np.asarray(x, float), np.asarray(z, float)))
        return np.interp(s, self.s, self.y)


# ---------------------------------------------------------------- station outline in the station frame
HALL = (24.4, 92.6, -1.3, 75.2)                # concourse block s0, s1, d0, d1
BUS_PLATFORM = (8.6, 122.0, -10.4, -1.3)       # covered bus waiting area at concourse level
BUS_LANE = (-10.4, -18.6)                      # carriageway of the upper busway
PASSAGE = (81.5, 92.5, -19.6, -1.9)            # way in from Forsyth Street at grade under the busway
LOBBY = (72.0, 92.5, -10.2, -1.9)

# ---------------------------------------------------------------- pedestrian bridge to the science building
BRIDGE_STAIR = [(7.2, 86.3), (9.3, 95.6), (11.5, 104.0)]       # 27 risers, west end, beside Snell Library


def bridge_line(osm):
    """Deck centreline of the pedestrian bridge from the top of the stairs to the fork at the south side."""
    p = osm.way(667495959).pts
    k = int(np.argmin(np.hypot(p[:, 0] - 73, p[:, 1] - 166)))
    return p, k
