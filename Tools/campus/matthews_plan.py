"""Matthews Arena, St. Botolph Street, as it stood until 2025: outline, levels and outside doors. plan.py adds it to the campus
under the id `matthews_arena`; matthews.py models it.

Plan axes: x along the hall to the north-east (azimuth 41.7), z to the south-east, origin in the middle of the ice hall. The
outline comes from the city's building layer (units before the demolition), the levels from photographs and project papers,
see docs/research/interiors.md.
"""
import math

import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union

ID = "matthews_arena"
ORIGIN, AZ = (335.55, -249.33), 41.72
THETA = math.radians(AZ - 90)
_c, _s = math.cos(THETA), math.sin(THETA)

# ---------------------------------------------------------------- levels (world heights)
L = 0.12                 # lobby and street doors
F0 = L - 2.40            # concourse, ice level, locker rooms
TOP = L + 1.14           # walkway behind the lower seats, red doors to St. Botolph Street
BALCONY = L + 6.54       # walkway behind the balcony seats
EAVE, RIDGE = 10.2, 23.0        # mean of the two is the surveyed 16.6 m above the street; the slope of 28 degrees is that of the photographs
GROUND = 0.0

# ---------------------------------------------------------------- outline (x0, z0, x1, z1)
HALL = (-41.25, -24.05, 41.25, 24.05)
PORCH = (-6.9, -27.25, 13.0, -24.05)          # arcade with the red doors
HEAD = (41.25, -24.05, 52.3, 13.6)            # lobby along the north-east end of the hall
HEAD2 = (41.25, 13.6, 48.75, 24.05)
FRONT = (37.7, -40.2, 52.3, -24.05)           # brick pavilion with the great arch
ANNEX = (-58.2, -27.9, -41.25, 3.8)           # locker rooms, ice machines
ANNEX2 = (-47.45, 3.8, -41.25, 11.85)
SHED = (-52.55, 19.1, -44.9, 23.2)            # stands free
WALL = 0.45


def world(p):
    return (ORIGIN[0] + p[0] * _c - p[1] * _s, ORIGIN[1] + p[0] * _s + p[1] * _c)


def rect(r):
    x0, z0, x1, z1 = r
    return Polygon([(x0, z0), (x1, z0), (x1, z1), (x0, z1)])


def world_geom(g):
    return shapely.transform(g, lambda a: a @ [[_c, _s], [-_s, _c]] + ORIGIN)


# ---------------------------------------------------------------- outside doors: middle of the wall, way in, size, floor, prefab
IN_SE, IN_NW, IN_SW, IN_NE = math.pi, 0.0, -math.pi / 2, math.pi / 2
PORCH_Z = FRONT[1] + 2.95                     # the front doors stand back below the arch
RED_X = [3.05 + 2.55 * k for k in (-2, -1, 0, 1, 2)]
ROLLER = (-6.55, -3.05)                       # z of the roller door for the ice resurfacer
DOORS = [dict(name="main", x=45.0 + 1.95 * k, z=PORCH_Z, yaw=IN_SE, w=1.72, h=2.25, y=L, kind="double", prefab="door_glass_double", main=True) for k in (-1, 0, 1)] + \
        [dict(name="red", x=x, z=PORCH[1] + 0.2, yaw=IN_SE, w=1.50, h=2.35, y=TOP, kind="double", prefab="door_metal") for x in RED_X] + [
    dict(name="north stair", x=33.9, z=HALL[1] + WALL / 2, yaw=IN_SE, w=1.10, h=2.15, y=TOP, kind="single", prefab="door_metal"),
    dict(name="west tower", x=-36.62, z=HALL[1] + WALL / 2, yaw=IN_SE, w=1.10, h=2.15, y=L, kind="single", prefab="door_metal"),
    dict(name="south tower", x=-36.62, z=HALL[3] - WALL / 2, yaw=IN_NW, w=1.10, h=2.15, y=L, kind="single", prefab="door_metal"),
    dict(name="alley a", x=11.0, z=HALL[3] - WALL / 2, yaw=IN_NW, w=1.60, h=2.25, y=TOP, kind="double", prefab="door_metal"),
    dict(name="alley b", x=-11.0, z=HALL[3] - WALL / 2, yaw=IN_NW, w=1.60, h=2.25, y=TOP, kind="double", prefab="door_metal"),
    dict(name="players", x=-54.6, z=ANNEX[3] - 0.2, yaw=IN_NW, w=1.60, h=2.25, y=L, kind="double", prefab="door_metal"),
    dict(name="lobby side", x=HEAD[2] - 0.2, z=2.67, yaw=IN_SW, w=1.10, h=2.15, y=L, kind="single", prefab="door_metal"),
    dict(name="stair hall", x=45.0, z=HEAD2[3] - 0.2, yaw=IN_NW, w=1.60, h=2.25, y=L, kind="double", prefab="door_metal"),
]

# ground covered by steps, landings and canopies outside
APRONS = [(41.9, FRONT[1] - 0.6, 48.1, FRONT[1] + 0.3), (RED_X[0] - 1.9, PORCH[1] - 4.9, RED_X[4] + 1.9, PORCH[1]), (29.6, HALL[1] - 1.75, 35.0, HALL[1]), (-37.8, HALL[1] - 1.5, -35.4, HALL[1]),
          (-37.8, HALL[3], -35.4, HALL[3] + 1.5), (9.8, HALL[3], 15.6, HALL[3] + 1.75), (-15.6, HALL[3], -9.8, HALL[3] + 1.75), (-56.2, ANNEX[3], -53.0, ANNEX[3] + 3.0),
          (ANNEX[0] - 3.2, ROLLER[0] - 0.4, ANNEX[0], ROLLER[1] + 0.4), (HEAD[2], 1.6, HEAD[2] + 1.3, 3.7), (43.6, HEAD2[3], 46.4, HEAD2[3] + 1.6), SHED]


def footprint():
    g = unary_union([rect(r).buffer(0.001, join_style="mitre") for r in (HALL, PORCH, HEAD, HEAD2, FRONT, ANNEX, ANNEX2)]).buffer(-0.001, join_style="mitre")
    return shapely.remove_repeated_points(g, 0.01)


def plan():
    from plan import BuildingPlan, Door, Floor
    foot = footprint()
    p = BuildingPlan(id=ID, name="Matthews Arena", footprint=world_geom(foot), floors=[Floor(1, L, L + 3.6, world_geom(foot.buffer(-WALL, join_style="mitre")))], openings=[], cores=[],
                     wall=WALL, height=RIDGE, style={}, research={}, enterable=True, tier=1, ground=GROUND, spec=dict(id=ID, builder="matthews", loot=1.6))
    for i, d in enumerate(DOORS):
        x, z = world((d["x"], d["z"]))
        p.doors.append(Door(1, 0, 0.0, d["w"], d["h"], d["kind"], d["prefab"], (x, d["y"], z), d["yaw"] + THETA, d.get("main", False), i))
    p.aprons = [world_geom(rect(a)) for a in APRONS]
    return p
