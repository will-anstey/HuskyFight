"""Collects everything that belongs to one building's interior: sections, props, lights, doors, loot, rooms, collision."""
import copy
import math
import random
import zlib

import numpy as np
import shapely
from shapely.geometry import Polygon

import interior_props as props
import interior_text as text
from interior_geom import TAG, Collision, Frame, Mesh, fwd, polygons, right, tag_of
from interior_model import PALETTE, TYPES, Floor
from interior_room import obb

RAIL_H = 1.07


def main_angle(poly):
    """Direction of most wall length, in radians, between -45 and 45 degrees."""
    c = shapely.get_coordinates(poly.exterior if poly.geom_type == "Polygon" else max(poly.geoms, key=lambda p: p.area).exterior)
    d = np.diff(c, axis=0)
    L = np.hypot(*d.T)
    a = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 90
    best = max(np.arange(0, 90, 0.5), key=lambda t: L[np.abs((a - t + 45) % 90 - 45) < 2].sum())
    k = np.abs((a - best + 45) % 90 - 45) < 2.5
    t = best + (((a - best + 45) % 90 - 45)[k] * L[k]).sum() / max(L[k].sum(), 1e-9)
    return math.radians(t if t <= 45 else t - 90)


class Builder:
    def __init__(self, plan, palette=None, angle=None, wall_t=0.14):
        self.plan = plan
        th = main_angle(plan.footprint) if angle is None else angle
        f = Frame(0, 0, th)
        b = f.local_geom(plan.footprint).bounds
        o = f.world((b[0], b[1]))
        self.frame = Frame(o[0], o[1], th)
        self.size = (b[2] - b[0], b[3] - b[1])
        self.seed = zlib.crc32(plan.id.encode())
        self.rnd = random.Random(self.seed)
        self.palette = dict(PALETTE, **(palette or {}))
        self.wall_t = wall_t
        self.meshes, self.info = {}, {}
        self.inst, self.lights, self.loot, self.doors, self.rooms = [], [], [], [], []
        self.words = []              # boxes around the lettering on walls, in world heights: nothing is hung in front of it
        self.cut = None              # lettering from this height on is made of true shapes (interior_text.cut)
        self.stair_grip = False      # hand rails of the stairs with ends that turn to the wall, and brackets
        self.stair_look = None       # {storey: material}: colours of the storey numbers in the stairs, which then hang where one faces them (Stair.number)
        self.col = Collision()
        self.floors, self.closed = {}, {}
        self.lift_at, self.lift_wells, self.names = {}, {}, {}   # storeys where each lift opens, its space there; names of storeys that differ from their number
        self.cores = [copy.copy(c) for c in plan.cores]
        for c in self.cores:
            c.floors = list(c.floors)
        self.later = []              # callables run when all storeys are written
        self.last = []               # callables run after interior_unblock, when nothing moves any more
        self.notes = []
        self.default_draw = 60.0
        W = plan.wall
        ys = {x.level: x.y for x in plan.floors}
        for pf in plan.floors:
            ny = ys.get(pf.level + 1, pf.ceiling)
            fl = Floor(self, pf.level, pf.y, pf.ceiling, max(ny, pf.ceiling), self.frame.local_geom(pf.outline))
            (self.floors if pf.enterable else self.closed)[pf.level] = fl
        for op in plan.openings:
            fl = self.floors.get(op.floor) or self.closed.get(op.floor)
            if fl is None:
                continue
            l, r, n = plan.opening_points(op)
            n = np.array(n)
            fl.windows.append((self.frame.local(np.array(l) + n * W), self.frame.local(np.array(r) + n * W), op.sill, op.head, op.kind))
        self.entries = []
        for d in plan.doors:
            p = self.frame.local((d.position[0], d.position[2]))
            y = d.yaw - th
            self.entries.append(dict(level=d.floor, p=p + fwd(y) * (W / 2 + 0.02), yaw=y, width=d.width, main=d.main, group=d.entrance, door=d))

    def level_name(self, lv):
        """What the lift button says. `names` can hold others, for example {1: "G", 2: "1"}."""
        return self.names.get(lv, "B" if lv == 0 else str(lv))

    def stair_name(self, core):
        """Stairs are lettered in the order of the plan."""
        st = [c for c in self.cores if c.kind == "stair"]
        return chr(65 + next(i for i, c in enumerate(st) if c is core))

    def basement(self, height=3.6, outline=None, cores=None):
        """Adds level 0 below the ground floor. `cores`: which stairs and lifts go down (all of them by default)."""
        up = self.floors[min(self.floors)]
        y = up.y - height
        fl = Floor(self, 0, y, up.y - 0.32, up.y, up.outline if outline is None else outline)
        self.floors[0] = fl
        for i, c in enumerate(self.cores):
            if (cores is None or i in cores) and min(c.floors) == 1:
                c.floors.insert(0, 0)
        return fl

    # -- sections -----------------------------------------------------------------------------------------------------
    def section(self, key, name=None, floor=None, draw=None, role=None):
        """role: "exterior" for what stands on a roof. Lamps there are off by day, and snow falls on it."""
        if key not in self.info:
            self.info[key] = dict(name=name or (f"floor {key}" if isinstance(key, int) else str(key)),
                                  floor=key if isinstance(key, int) else floor, draw=draw or self.default_draw, role=role or "interior")
            self.meshes[key] = Mesh()
        else:
            i = self.info[key]
            i["name"], i["draw"] = name or i["name"], draw or i["draw"]
            if floor is not None:
                i["floor"] = floor
        return self.meshes[key]

    def mesh(self, key):
        return self.meshes[key] if key in self.meshes else self.section(key)

    def finish_of(self, s):
        P = self.palette
        h, ceil, floor, wall = TYPES[s.type]
        return h, P.get(ceil, ceil), P.get(floor, floor), P.get(wall, wall)

    # -- things -------------------------------------------------------------------------------------------------------
    def prop(self, name, x, z, yaw=0.0, y=0.0, key=None, sx=1.0, sy=1.0, sz=1.0):
        """Places an instance; y is world height."""
        if name == "notice_board":                                   # three boards with different papers
            name = ("notice_board", "notice_board_b", "notice_board_c")[int(abs(x * 7.3 + z * 13.1)) % 3]
        self.inst.append((name, float(x), float(y), float(z), float(yaw), sx, sy, sz, key))
        if key is not None:
            self.mesh(key)

    def light(self, x, y, z, key, intensity=5.0, rng=10.0, color=None, size=(0.6, 1.2), kind=2, yaw=0.0, direction=(0, -1, 0)):
        c = color or self.palette["light"]
        if kind == 2 and abs(math.sin(yaw + self.frame.theta)) > 0.7071:
            size = (size[1], size[0])
        self.lights.append((x, y, z, kind, *direction, rng, *c, intensity, *size, key))
        self.mesh(key)

    def drop(self, x, z, y, kind=0, yaw=0.0, key=None):
        self.loot.append((x, y, z, yaw, kind))

    def wide(self, s, h):
        """Width of such lettering."""
        return text.cut(s, h)[1] if self.cut and h >= self.cut and text.can(s) else text.width(s, h)

    def sign(self, mesh, s, c, r, y, h, mat=None, plate=False, out=None):
        """Lettering on a wall. c: plan point of the centre, r: direction of reading, y: height of the middle, h: capital height."""
        r = np.asarray(r, float)
        n = np.array([-r[1], r[0]])
        c = np.asarray(c, float)
        if self.cut and h >= self.cut and not plate and text.can(s):
            from matthews_base import vpoly, vsolid
            g, w = text.cut(s, h)
            g, m = shapely.transform(g, lambda p: p + (-w / 2, y - h / 2)), text.SOLID.get(mat or "int_text_white", mat)
            if h < 0.16:
                vpoly(mesh, m, g, c, n)
            else:
                vsolid(mesh, m, g, c, n, -0.012, 0.006)
            self.words.append(obb(c[0], c[1], w / 2 + 0.02, 0.10, math.atan2(r[1], r[0]), y - h / 2 - 0.03, y + h / 2 + 0.03))
            return
        w = text.width(s, h)
        if plate:
            hw, hh = w / 2 + 0.03, h / 2 + 0.03
            mesh.vrect("plastic_black", c - r * hw, c + r * hw, y - hh, y + hh)
            c = c + n * 0.002
        text.write(mesh, mat or "int_text_white", s, c - r * w / 2, r, y - h / 2, h)
        self.words.append(obb(c[0], c[1], w / 2 + 0.02, 0.10, math.atan2(r[1], r[0]), y - h / 2 - 0.03, y + h / 2 + 0.03))

    def railing(self, fl, p, q, style=None, mesh=None, y=None, y1=None, key=None, collide=True, nose=0.0):
        """Guard rail from p to q. y is the height of the walking surface at p and y1 at q (for stairs). nose: how far a wooden hand rail runs past its first post."""
        p, q = np.asarray(p, float), np.asarray(q, float)
        L = float(np.hypot(*(q - p)))
        if L < 0.15:
            return
        y = fl.y if y is None else y
        y1 = y if y1 is None else y1
        mesh = mesh or self.mesh(key if key is not None else fl.level)
        style = style or self.palette["rail"]
        d = (q - p) / L
        A = lambda s, h: (p[0] + d[0] * s, y + (y1 - y) * s / L + h, p[1] + d[1] * s)
        m = self.palette["rail_metal"]
        if style == "wall":                      # solid parapet
            mesh.beam(self.palette["wall"], A(0, 0.5), A(L, 0.5), 0.14, 1.0, skip="b")
            mesh.beam(m, A(0, 1.03), A(L, 1.03), 0.16, 0.05)
        else:
            n = max(1, round(L / 1.35))
            if style == "woodbars":                  # wooden hand rail on black bars
                m = "metal_black"
                mesh.beam("wood_oak", A(-nose, 1.045), A(L, 1.045), 0.075, 0.055)
            else:
                mesh.beam(m, A(0, 1.03), A(L, 1.03), 0.055, 0.045)
            for i in range(n + 1):
                a = A(L * i / n, 0)
                mesh.beam(m, (a[0], a[1], a[2]), (a[0], a[1] + (1.035 if nose else 1.02), a[2]), 0.04, 0.04, skip="e")
            if style == "glass":
                g = np.array([-d[1], d[0]]) * 0.006
                k = 1 if abs(y1 - y) < 1e-3 else max(1, math.ceil(L / 2.4))      # along a stair one pane after the other
                sheets = [(0.03 + (L - 0.05) * i / k, 0.01 + (L - 0.05) * (i + 1) / k + 0.01) for i in range(k)]
                for s in (1, -1):
                    for s0, s1 in sheets:
                        a, b, c0, c1 = A(s0, 0.08), A(s1, 0.08), A(s0, 0.96), A(s1, 0.96)
                        o = np.array([g[0] * s, 0, g[1] * s])
                        pts = [np.array(v) + o for v in ((a, b, c1, c0) if s > 0 else (b, a, c0, c1))]
                        mesh.quad("glass_clear", *pts, (g[0] * s / 0.006, 0, g[1] * s / 0.006), ((s0, 0.9), (s1, 0.9), (s1, 0), (s0, 0)))
            else:
                k = 4 if style == "rails" else 0
                if k:
                    for i in range(k):
                        mesh.beam(m, A(0, 0.16 + 0.2 * i), A(L, 0.16 + 0.2 * i), 0.022, 0.022, skip="e")
                else:
                    mesh.beam(m, A(0, 0.1), A(L, 0.1), 0.03, 0.03, skip="e")
                    nb = max(1, round(L / 0.16))
                    w = np.array([-d[1], d[0]])
                    for i in range(nb):
                        s = L * (i + 0.5) / nb
                        a, b = A(s - 0.008, 0.1), A(s + 0.008, 0.1)
                        t0, t1 = A(s - 0.008, 1.02), A(s + 0.008, 1.02)
                        mesh.quad(m, a, b, t1, t0, (w[0], 0, w[1]), ((0, 1), (0.02, 1), (0.02, 0), (0, 0)))
                        mesh.quad(m, b, a, t0, t1, (-w[0], 0, -w[1]), ((0, 1), (0.02, 1), (0.02, 0), (0, 0)))
        if collide:
            t = TAG["glass"] if style == "glass" else TAG["metal"]
            if abs(y1 - y) < 1e-3:
                self.col.wall(p, q, y, y + RAIL_H, 0.06, t)
            else:
                if style == "glass":                 # the pane as it is drawn, the hand rail above it
                    for s0, s1 in sheets:
                        self.col.quad(A(s0, 0.08), A(s1, 0.08), A(s1, 0.96), A(s0, 0.96), t)
                    self.col.quad(A(0, 0.96), A(L, 0.96), A(L, RAIL_H), A(0, RAIL_H), TAG["metal"])
                else:
                    self.col.quad(A(0, 0), A(L, 0), A(L, RAIL_H), A(0, RAIL_H), t)

    # -- result -------------------------------------------------------------------------------------------------------
    def room_defs(self):
        """Name, type, bounds and exact outline of every room. Parts of the circulation that say nothing of their own (entrance mats, links,
        opts["quiet"]) belong to the hall that they open into, so that its name stays while one walks through it."""
        out = []
        for lv, fl in sorted(self.floors.items()):
            rooms, quiet = [], []
            for s in fl.spaces:
                if s.solid or s.void or not s.parts or not (s.name or s.num) or s.type == "elevator":
                    continue
                g = shapely.union_all(s.parts)
                same = next((r for r in rooms if s.group and (r[0].group, r[0].name, r[0].type, r[0].num) == (s.group, s.name, s.type, s.num) and shapely.distance(r[1], g) < 0.2), None)
                if same:
                    same[1] = join(same[1], g)
                elif s.group and (s.opts.get("quiet") or s.name in ("Link", "Entrance") and g.area < 40):
                    quiet.append([s, g])
                else:
                    rooms.append([s, g])
            for s, g in sorted(quiet, key=lambda q: -q[1].area):
                near = [(shapely.length(shapely.intersection(shapely.buffer(g, 0.12, cap_style="flat", join_style="mitre"), r[1].boundary)), i)
                        for i, r in enumerate(rooms) if r[0].group == s.group and shapely.distance(r[1], g) < 0.12]
                if near and max(near)[0] > 0.8:
                    r = rooms[max(near)[1]]
                    r[1] = join(r[1], g)
                else:
                    rooms.append([s, g])
            for s, g in rooms:
                g = self.frame.world_geom(g)
                b = g.bounds
                name = s.name or TITLE.get(s.type, s.type.title())
                if s.num and s.num not in name:
                    name = f"{name} {s.num}"
                out.append(dict(name=name, type=s.type, floor=lv, outline=one_ring(g),
                                bounds=dict(min=[round(b[0], 3), round(fl.y, 3), round(b[1], 3)], max=[round(b[2], 3), round(max(s.top, fl.y + 2), 3), round(b[3], 3)])))
        return out + self.rooms


def join(a, b, gap=0.2):
    """Union that closes the hair lines between neighbours."""
    g = shapely.union_all([a, b])
    c = g.buffer(gap / 2, cap_style="flat", join_style="mitre").buffer(-gap / 2, cap_style="flat", join_style="mitre")
    return shapely.union_all([g, c])


def one_ring(g, tol=0.06):
    """A shape with holes or several parts as one ring: each further ring is linked by an edge that is walked in both directions, so that it
    does not count in an even-odd test."""
    P = sorted((p for p in polygons(shapely.simplify(g, tol)) if p.area > 0.3), key=lambda p: -p.area) or polygons(g)
    rings = [np.asarray(r.coords)[:-1] for p in P for r in (p.exterior, *(h for h in p.interiors if Polygon(h).area > 0.3))]
    ring = np.round(rings[0], 2)
    rest = [np.round(r, 2) for r in rings[1:]]
    while rest:
        best = None
        for k, r in enumerate(rest):
            d = np.hypot(ring[:, None, 0] - r[None, :, 0], ring[:, None, 1] - r[None, :, 1])
            i, j = np.unravel_index(d.argmin(), d.shape)
            if best is None or d[i, j] < best[0]:
                best = d[i, j], k, i, j
        _, k, i, j = best
        r = rest.pop(k)
        ring = np.concatenate([ring[:i + 1], r[j:], r[:j + 1], ring[i:]])
    return [[round(float(x), 2), round(float(z), 2)] for x, z in ring]


TITLE = {"complab": "Computer Lab", "openoffice": "Offices", "seminar": "Seminar Room", "lecture": "Lecture Hall", "mech": "Mechanical Room",
         "restroom": "Restroom", "stair": "Stair", "copy": "Copy Room", "dorm": "Room", "bath": "Bathroom", "living": "Common Room",
         "conference": "Conference Room", "storage": "Storage", "server": "Server Room", "study": "Study Room", "music": "Practice Room"}
