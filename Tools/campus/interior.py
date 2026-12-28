"""Interiors of the enterable buildings.

    import interior; result = interior.build(plan)          used by build.py, no file access except the prop metadata
    Tools/.venv/bin/python Tools/campus/interior.py draw|check|dump <building> ...
"""
import math
import time

import numpy as np
import shapely

import interior_generic
from interior_builder import Builder
from interior_geom import fwd
from interior_layout import finish_storey
from interior_stairs import Stair, lift_defs

SKIP = {"ruggles_station", "matthews_arena"}          # built by the outdoor generator and by matthews.py


class Interior:
    """Result of `build`: everything in world coordinates, section numbers count from 0."""

    def __init__(self):
        self.sections, self.instances, self.doors, self.rooms, self.floors, self.elevators = [], [], [], [], [], []
        self.col_box = self.col_box_tag = self.col_tri = self.col_tri_tag = self.flight = self.light = self.loot = self.loot_kind = None


def make(plan, decorate=True):
    """Builds the storeys in local coordinates and returns the Builder."""
    B = interior_generic.begin(plan)
    if B is None:
        return None
    stairs = []
    for c in B.cores:
        if c.kind != "stair":
            continue
        at = shapely.Point(B.frame.local(c.rect[:2]))        # the tower may go on where the stair of a low wing already ends on the roof
        lv = [(l, fl.y, l in B.floors) for l in c.floors for fl in [B.floors.get(l) or B.closed.get(l)] if fl and fl.outline.distance(at) < 0.5]
        if c.roof:
            lv.append((max(c.floors), plan.deck_y(c), False))
        stairs.append(Stair(B, c, lv))
    B.stairs = stairs
    for lv, fl in sorted(B.floors.items()):
        B.section(lv)
        finish_storey(B, fl, stairs)
    if decorate:
        try:
            import interior_furnish
        except ImportError:
            interior_furnish = None
        if interior_furnish:
            for lv, fl in sorted(B.floors.items()):
                fl.fittings.append(interior_furnish.storey)
    for lv, fl in sorted(B.floors.items()):
        fl.emit()
    for st in stairs:
        st.build()
    interior_generic.end(B)
    if decorate:
        import interior_unblock
        interior_unblock.repair(B)
        for f in B.last:
            f()
    return B


def collect(B):
    """Turns a Builder into world space arrays."""
    R, f, plan = Interior(), B.frame, B.plan
    keys = sorted(B.meshes, key=lambda k: (B.info[k]["floor"] if B.info[k]["floor"] is not None else 0, isinstance(k, str), str(k)))
    index = {k: i for i, k in enumerate(keys)}
    for k in keys:
        i = B.info[k]
        R.sections.append(dict(name=i["name"], floor=i["floor"], draw_distance=i["draw"], role=i["role"], meshes=B.meshes[k].world(f)))
    if B.inst:
        a = np.array([[i[1], i[2], i[3], i[4], i[5], i[6], i[7]] for i in B.inst], float)
        w = f.world(a[:, [0, 2]])
        c, s = np.cos(a[:, 3] + f.theta), np.sin(a[:, 3] + f.theta)
        z = np.zeros(len(a))
        m = np.stack([c * a[:, 4], z, -s * a[:, 6], w[:, 0], z, a[:, 5], z, a[:, 1], s * a[:, 4], z, c * a[:, 6], w[:, 1]], 1).astype(np.float32)
        R.instances = [(i[0], m[j], index[i[8]]) for j, i in enumerate(B.inst)]
    R.col_box, R.col_box_tag, R.col_tri, R.col_tri_tag = B.col.world(f)
    R.flight = B.col.world_flights(f)
    L = np.zeros((len(B.lights), 16), np.float32)
    for j, (x, y, z, kind, dx, dy, dz, rng, r, g, b, k, sx, sz, key) in enumerate(B.lights):
        p, d = f.world((x, z)), f.m @ np.array([dx, dz])
        L[j] = (p[0], y, p[1], kind, d[0], dy, d[1], rng, r, g, b, k, sx, sz, index[key], 0)
    R.light = L
    lo = np.array([l[:4] for l in B.loot], float).reshape(-1, 4)
    if len(lo):
        w = f.world(lo[:, [0, 2]])
        lo = np.stack([w[:, 0], lo[:, 1], w[:, 1], lo[:, 3] + f.theta], 1)
    R.loot, R.loot_kind = lo.astype(np.float32), np.array([l[4] for l in B.loot], np.uint8)
    for d in B.doors:
        (x, z), y = d["position"]
        w = f.world((x, z))
        yaw = (d["yaw"] + f.theta + math.pi) % (2 * math.pi) - math.pi
        R.doors.append(dict(kind=d["kind"], position=[round(float(w[0]), 4), round(float(y), 4), round(float(w[1]), 4)], yaw=round(float(yaw), 5),
                            width=round(float(d["width"]), 3), height=round(float(d["height"]), 3), prefab=d["prefab"], exterior=False, section=index[d["section"]]))
    R.rooms = B.room_defs()
    W = f.world_geom
    for lv, fl in sorted(B.floors.items()):
        b = W(fl.outline).bounds
        R.floors.append(dict(level=lv, y=round(fl.y, 3), ceiling=round(fl.y + fl.H, 3), bounds=[round(v, 2) for v in b]))
    R.elevators = lift_defs(B)
    return R


def build(plan):
    if plan.id in SKIP or not plan.enterable:
        return None
    B = make(plan)
    return collect(B) if B is not None else None


def main():
    import interior_tools
    interior_tools.main()


if __name__ == "__main__":
    main()
