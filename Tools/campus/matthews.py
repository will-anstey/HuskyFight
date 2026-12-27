"""Matthews Arena as it stood until 2025, outside and inside: ice hall, bowl, balcony, lobby, brick pavilion, locker rooms.

    Tools/.venv/bin/python Tools/campus/build.py matthews_arena --no-outdoor

Outline, levels and doors come from matthews_plan.py. Everything is drawn in its plan axes (x along the hall to the north-east,
z to the south-east) with the interior kit, so solid things bring their own collision. The findings behind it are in
docs/research/interiors.md.
"""
import os

import numpy as np

import interior
import matthews_plan as M
from matthews_annex import Annex
from matthews_bowl import Bowl
from matthews_front import Front
from matthews_hall import Hall

PROPS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Assets/props")


class Arena(Bowl, Hall, Front, Annex):
    # columns come first because seats avoid them; seats come before the rooms that name their sections
    PARTS = ("columns", "ice", "boards", "bowl", "benches", "balcony", "seats", "towers", "concourse", "roof", "rafters", "scoreboards", "hall_walls", "lobby", "pavilion", "annex", "outside", "loot")

    def make(self):
        for p in self.PARTS:
            getattr(self, p)()
        return self


def collect(a):
    """Everything in world space: the inside like any other interior, the outside with its levels of detail."""
    R, f = interior.collect(a.B), a.B.frame
    first, home = len(R.sections), {"red": 0, "players": 2, "main": 1, "lobby side": 1, "stair hall": 1}
    R.instances = [i for i in R.instances if os.path.exists(os.path.join(PROPS, i[0] + ".hfa"))]        # props that are not made yet
    for name, o in a.ext.items():
        w = {k: getattr(o, k).world(f) for k in ("base", "near", "mid", "shut", "far")}
        pick = lambda *ks: merge([w[k] for k in ks])
        R.sections.append(dict(name=f"{name} outside", role="exterior", lods=[(a.OPEN[name], pick("base", "near")), (130.0, pick("base", "near", "shut")), (420.0, pick("base", "mid", "shut")), (1e9, pick("far"))]))
    for i, d in enumerate(M.DOORS):
        x, z = M.world((d["x"], d["z"]))
        R.doors.append(dict(kind=d["kind"], position=[round(x, 4), round(d["y"], 4), round(z, 4)], yaw=round(d["yaw"] + M.THETA, 5), width=d["w"], height=d["h"], prefab=d["prefab"], exterior=True, section=first + home.get(d["name"], 0)))
    R.floors = [dict(level=1, y=M.L, ceiling=M.L + 5.0)]
    return R


def merge(parts):
    """Joins the arrays of several meshes material by material."""
    out = {}
    for mat in {m for p in parts for m in p}:
        a, n, r = [p[mat] for p in parts if mat in p], 0, {}
        for k in a[0]:
            if k != "index":
                r[k] = np.concatenate([q[k] for q in a])
        idx = []
        for q in a:
            idx.append(np.asarray(q["index"]).reshape(-1) + n)
            n += len(q["position"])
        r["index"] = np.concatenate(idx)
        out[mat] = r
    return out


def build(plan):
    return collect(Arena().make())
