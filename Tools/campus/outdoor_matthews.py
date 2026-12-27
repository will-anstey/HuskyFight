"""Ground around Matthews Arena as it was until 2025: lawns and wide walk towards St. Botolph Street, car park behind the hall.

Positions are in the axes of matthews_plan.py: x along the hall to the north-east, z to the south-east.
"""
import math

import numpy as np
import shapely
from shapely.geometry import Point, LineString, Polygon

import matthews_plan as mp
from outdoor_mesh import dir_yaw

T, G, V = ("tile", "trees"), ("tile", "furniture"), ("tile", "vehicles")
FRONT = -42.15                                  # inner edge of the pavement of St. Botolph Street
ROW_A, ROW_B, ROW_C = (-88.1, -83.1), (-77.0, -72.0), (-72.0, -67.0)
LANE = (-8.2, -1.2)                             # kept free in front of the roller door for the ice resurfacer
BAY = 2.6


def poly(pts):
    return Polygon([mp.world(p) for p in pts])


def rect(x0, x1, z0, z1):
    return poly([(x0, z0), (x1, z0), (x1, z1), (x0, z1)])


def way(dx, dz):
    a, b = np.array(mp.world((0, 0))), np.array(mp.world((dx, dz)))
    return b - a


def lawns():
    return [("arena_north", rect(12.7, 35.9, -41.75, -26.9)), ("arena_south", rect(-57.8, -6.7, -41.75, -28.5))]


def links(apron):
    """Only the two small doors between the lawns need a walk; everything else opens to paving."""
    x, z = np.array(apron.centroid.coords[0]) - mp.ORIGIN
    return 26 < x * mp._c + z * mp._s < 38 and -x * mp._s + z * mp._c < -20


def regions(l, add, conc, paver, brick, worn, white):
    a = mp.THETA
    l.plazas["arena_walk"] = add("arena_walk", rect(-6.2, 12.2, FRONT, -26.9), paver, 0.0, angle=a)
    add("walk", rect(36.2, 54.2, FRONT, -40.0), brick, 0.0, angle=a)
    add("walk", rect(-57.9, 37.6, -28.2, -23.9), conc, 0.0, angle=a)
    park = poly([(-88.7, FRONT), (-58.2, FRONT), (-58.2, -28), (-41, -28), (-41, 24.0), (54.6, 24.0), (54.6, 34.0), (-89.9, 27.0)])
    hard = shapely.union_all([l.void.buffer(0.5)] + [q.buffer(0.9) for _, q in l.aprons])
    l.arena_stalls, lines = [], []
    at = lambda x, z: np.array(mp.world((x, z)))
    for (x0, x1), face in ((ROW_A, 1), (ROW_B, -1), (ROW_C, 1)):
        for z in np.arange(-38.6, 21.0, BAY):
            if face and (x0 > -80 and z + BAY > LANE[0] and z < LANE[1]) or not park.contains(rect(x0, x1, z, z + BAY)):
                continue
            l.arena_stalls.append((at((x0 + x1) / 2, z + BAY / 2), way(face, 0), "arena"))
            lines += [LineString([at(x0, z + k), at(x1, z + k)]).buffer(0.05, cap_style="flat") for k in (0, BAY)]
    for x in np.arange(-38.0, 48.0, 6.2):                         # along the railway
        edge = next((z for z in np.arange(34, 26, -0.1) if not hard.intersects(rect(x, x + 6.2, z - 2.3, z))), None)
        if edge is None or edge < 30.2:
            continue
        l.arena_stalls.append((at(x + 3.1, edge - 1.15), way(1, 0), "arena"))
        lines += [LineString([at(x + k, edge), at(x + k, edge - 2.3)]).buffer(0.05, cap_style="flat") for k in (0, 6.2)] + [LineString([at(x, edge - 2.3), at(x + 6.2, edge - 2.3)]).buffer(0.05, cap_style="flat")]
    add("stall_line", shapely.union_all(lines), white, -0.02, tag="asphalt")
    add("parking", park, worn, -0.02, dirt=60)


def build(S, l, ground):
    P = S.furniture.p
    l.stalls += l.arena_stalls
    yaw = mp.THETA
    at = lambda x, z: np.array(mp.world((x, z)))
    # rough granite cubes along the pavement in front of the great arch
    rng = np.random.default_rng(5)
    for k in range(8):
        x, z = at(38.2 + 1.9 * k, -44.25)
        c = np.array([x, P.y(x, z) + 0.265, z])
        t = yaw + rng.uniform(-0.12, 0.12)
        S.box(G, "granite_grey", c, (0.275, 0.275, 0.275), yaw=t, tag="concrete", skip="-y")
        P.block(Polygon([(x + a, z + b) for a, b in ((-.4, -.4), (.4, -.4), (.4, .4), (-.4, .4))]), 1.0)
    # the way to the roller door stays free
    P.keep = P.keep.union(rect(-83, -58, *LANE)).union(rect(38, 52, -43.6, -40))
    for prefab, x, z, s in (("tree_locust", 16.4, -36.6, 1.0), ("tree_maple", 22.6, -37.2, 0.9), ("tree_locust", 28.6, -36.4, 0.95), ("tree_elm", 33.4, -37.4, 0.8), ("tree_locust", -11.8, -36.8, 1.0), ("tree_maple", -21.5, -37.0, 0.9),
                            ("tree_locust", -31.5, -36.6, 0.95), ("tree_elm", -43.0, -36.8, 0.85), ("tree_locust", -52.5, -36.4, 0.9)):
        P.tree(T, prefab, *at(x, z), s)
    n = dir_yaw(*way(0, -1))
    for x in np.r_[np.arange(13.9, 29, 1.55), np.arange(-56.6, -39.5, 1.55), np.arange(-33.6, -8, 1.55)]:
        P.put(G, "hedge", *at(x, -27.6 if x > 0 else -29.2), n, 0.5, on={"lawn"})
    for x, z, f in ((-72.0, -22.0, 1), (-72.0, 14.4, 1), (-46.0, 15.6, -1), (4.5, 30.6, 0)):
        P.put(G, "lamp_street", *at(x, z), dir_yaw(*(way(f, 0) if f else way(0, -1))), 0.4, force=True)
    for x, z in ((-1.5, -34.0), (7.5, -34.0)):
        P.put(G, "bench_campus", *at(x, z), dir_yaw(*way(0, -1)), 0.6)
    P.put(G, "dumpster", *at(-49.0, 25.8), dir_yaw(*way(0, 1)), 1.2, cover=1.5)
    for x, z in ((-59.6, -12.0), (-46.0, 7.5), (20.0, 27.0), (-26.0, 26.4), (34.4, -30.0), (-9.0, -31.0)):
        q, turn = at(x, z), rng.uniform(0, 6.28)
        if l.solid.distance(Point(q)) < 0.6:                                # in or at a wall since its outline was changed: step out of it
            n = np.array(l.solid.boundary.interpolate(l.solid.boundary.project(Point(q))).coords[0])
            q = next((e for e in (n + 1.1 * np.array([math.cos(w), math.sin(w)]) for w in np.arange(0, 6.28, 0.26)) if l.solid.distance(Point(e)) > 0.95 and P.free(*e, 0.35)), None)
        if q is not None:
            S.add_loot("tile", q[0], P.y(*q), q[1], turn)
