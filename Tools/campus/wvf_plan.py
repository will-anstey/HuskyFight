"""West Village F as its floor plans show it: outlines, windows, stairs and lifts of storeys 3 to 7.

Data/plans/west_village_f.json holds what was measured from the plans, fitted to the footprint of OpenStreetMap, in campus metres. The two lower
storeys keep that footprint. Above them every storey has its own outline: two bars with a bridge between them on storeys 3, 4 and 6 (each time
at another place) and none on 5 and 7, the saw-tooth front of the flats at the bridge, the set-back glass of the lounge, and on storey 7 only the
northern half of the wide bar, with a roof terrace in front of it. Storey 8 is the plant room storey of the south bar.

plan.py calls `openings` and `cores` for buildings whose table entry has drawn="wvf_plan".
"""
import functools
import json
import math
import os

import numpy as np
from shapely.geometry import LineString, MultiPolygon, Polygon

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Data", "plans", "west_village_f.json")
FIRST, LAST = 3, 7                                                   # the storeys that the plans show
SILL, HIGH = 0.80, 1.70                                              # windows of the rooms
FRAME = 0.165                                                        # where window frames end inside, behind the wall face: style "wvf", depth + 0.045


# The stair outside, from the roof terrace in front of storey 7 up along the wall to the roof of the north bar. Foot and number of steps are those of the plan;
# it is a little wider there than in reality. foot: middle of the lowest riser, landing: its length, gap: opening in the parapet above.
STAIR = dict(foot=(-253.14, 161.71), n=22, tread=0.28, w=1.5, landing=1.65, gap=1.4)


@functools.lru_cache(1)
def data():
    with open(FILE) as f:
        return json.load(f)


def outline(level):
    """Outer face of a storey."""
    ps = [Polygon(r) for r in data()["levels"][str(level)]["outline"]]
    return ps[0] if len(ps) == 1 else MultiPolygon(ps)


def masses():
    """For campus_table: storeys 1 and 2 on the whole footprint, every other storey on its own outline."""
    return [dict(poly=lambda g: g, top=FIRST - 1, rest=False)] + [
        dict(poly=lambda g, l=l: outline(l), bottom=l, top=l, rest=False, multi=True) for l in range(FIRST, LAST + 2)]


def wall_at(plan, level, p, reach=0.6):
    """(edge, distance along it) of the outer wall that p lies on."""
    m, best = np.asarray(p, float), None
    for i in plan.bands[plan.floor(level).band].edges:
        a, d, n, ln = plan.edge_frame(i)
        t = (m[0] - a[0]) * d[0] + (m[1] - a[1]) * d[1]
        off = abs((m[0] - a[0]) * n[0] + (m[1] - a[1]) * n[1]) + max(0.0, -t, t - ln)
        if off < reach and (best is None or off < best[0]):
            best = (off, i, t)
    return best[1:] if best else None


def stretches(plan, level, a, b, reach=0.6):
    """[(edge, from, to)]: the pieces of the outer wall between the perpendiculars at a and b. More than one where glass runs round a bend."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ln = float(np.hypot(*(b - a)))
    u, out = (b - a) / ln, []
    for i in plan.bands[plan.floor(level).band].edges:
        p, d, _, L = plan.edge_frame(i)
        p, d = np.array(p[:2], float), np.array(d[:2], float)
        k, s = float(d @ u), float((p - a) @ u)
        if abs(k) < 0.94:
            continue
        t0, t1 = sorted((-s / k, (ln - s) / k))
        t0, t1 = max(t0, 0.0), min(t1, L)
        m = p + d * (t0 + t1) / 2 - a
        if t1 - t0 > 0.05 and abs(m[0] * u[1] - m[1] * u[0]) < reach:
            out.append((i, t0, t1))
    return out


def roof_stair(plan):
    """(wall that the stair outside runs along, distance of its lowest and of its highest riser on it, next wall, from and to of the gap in the parapet there)"""
    i, t = wall_at(plan, LAST, STAIR["foot"], 1.5)
    a, d, _, _ = plan.edge_frame(i)
    top = t + (STAIR["n"] - 1) * STAIR["tread"]
    j = next(k for k in plan.bands[plan.floor(LAST).band].edges if math.dist(plan.edges[i][2:], plan.edges[k][:2]) < 1e-6)
    c, e, _, _ = plan.edge_frame(j)
    x = (a[0] + d[0] * top - c[0]) * e[0] + (a[1] + d[1] * top - c[1]) * e[1] + 0.12
    return i, float(t), float(top), j, float(x), float(x + STAIR["gap"])


def corners(plan, level):
    """Glass walls near a corner of their storey. Glass on both sides goes on round it: up to a slim post outside, and without the jambs inside (`joined`
    names the ends: a the start of the edge, b its end). Glass on one side only stops where the room behind it does."""
    es = plan.bands[plan.floor(level).band].edges
    glass = {i: sorted((o for o in plan.openings if (o.floor, o.edge, o.group) == (level, i, "curtain")), key=lambda o: o.x0) for i in es}
    for i in es:
        j = next(k for k in es if math.dist(plan.edges[i][2:], plan.edges[k][:2]) < 1e-6)
        (_, d, n, ln), (_, e, _, _) = plan.edge_frame(i), plan.edge_frame(j)
        turn = -(e[0] * n[0] + e[1] * n[1]) / max(1 + d[0] * e[0] + d[1] * e[1], 0.05)            # tangent of half the angle, positive where the wall turns away
        o, q = next((o for o in glass[i][-1:] if ln - o.x1 < 0.4), None), next((q for q in glass[j][:1] if q.x0 < 0.4), None)
        both = o is not None and q is not None
        rim = 0.02 if turn < -0.07 or not both else 0.0 if turn < 0.07 else FRAME * turn
        if o is not None:
            o.x1 = round(ln - (rim if both else max(ln - o.x1, plan.wall * turn)), 4)
        if q is not None:
            q.x0 = round(rim if both else max(q.x0, plan.wall * turn), 4)
        if both and turn > -0.07:
            o.joined, q.joined = getattr(o, "joined", "") + "b", getattr(q, "joined", "") + "a"


def stacked(plan):
    """Glass walls on top of each other begin and end in one line, although the plans of two storeys are a few centimetres apart."""
    from plan import _collinear
    glass = [o for o in plan.openings if o.group == "curtain" and o.floor >= FIRST]
    for l in range(FIRST + 1, LAST + 1):
        for o in glass:
            for q in glass if o.floor == l else ():
                s = _collinear(plan.edges[o.edge], plan.edges[q.edge]) if q.floor == l - 1 else None
                if s is not None:
                    o.x0, o.x1 = (round(v - s, 4) if abs(v - s - u) < 0.08 else u for v, u in ((q.x0, o.x0), (q.x1, o.x1)))


def beside_shafts(plan, i, t0, t1):
    """The parts of a glass wall in front of a stair and beside it. plan.py takes away windows that cross the wall of a shaft; the cut is as wide as that wall
    and becomes a broad mullion."""
    from plan import SHAFT
    a, d, n, _ = plan.edge_frame(i)
    line = LineString([(a[0] + d[0] * t - n[0] * (plan.wall + 0.12), a[1] + d[1] * t - n[1] * (plan.wall + 0.12)) for t in (t0, t1)])
    cut = []
    for s in data()["shafts"]:
        (x, z), (u, v), w, k = s["at"], s["into"], s["w"] / 2, s["d"] / 2
        hit = line.intersection(Polygon([(x - v * p * w + u * q * k, z + u * p * w + v * q * k) for p, q in ((-1, -1), (1, -1), (1, 1), (-1, 1))]))
        if s["kind"] == "stair" and hit.length > 0.3:
            t = sorted((q[0] - a[0]) * d[0] + (q[1] - a[1]) * d[1] for q in hit.coords)
            cut += [(t[0] - SHAFT - 0.005, t[0] - 0.015), (t[1] + 0.015, t[1] + SHAFT + 0.005)]
    at = [t0, *(q for c in sorted(cut) for q in c), t1]
    return [(p, min(q, t1)) for p, q in zip(at[::2], at[1::2]) if min(q, t1) - max(p, t0) > 0.3]


def openings(plan, Opening, Door):
    """Windows of the plans, and the door from the vestibule at the main stair to the roof terrace. `cols` on an opening is the number of its panes."""
    from plan import down, up
    lost = 0
    for l in range(FIRST, LAST + 1):
        fl = plan.floor(l)
        for w in data()["levels"][str(l)].get("windows", ()):
            glass, at = w["kind"] == "curtain", stretches(plan, l, w["a"], w["b"])
            if glass:
                at = [(i, *t) for i, t0, t1 in at for t in beside_shafts(plan, i, t0, t1)]
            if not glass:
                at = sorted(at, key=lambda e: e[1] - e[2])[:1]
            rim, got, whole = 0.02 if glass else 0.12, 0, sum(t1 - t0 for _, t0, t1 in at)
            for i, t0, t1 in at:
                a, d, _, ln = plan.edge_frame(i)
                x0, x1 = max(t0, rim), min(t1, ln - rim)
                if x1 - x0 < 0.3:
                    continue
                if glass:
                    sill, head, group = 0.12, fl.ceiling - fl.y - 0.05, "curtain"
                else:
                    louvre = {"a": w["a"], "b": w["b"]}.get(w.get("louvre"))
                    sill, head = SILL, SILL + HIGH
                    s = None if louvre is None else (louvre[0] - a[0]) * d[0] + (louvre[1] - a[1]) * d[1]
                    group = "plain" if s is None else "grille l" if s < (t0 + t1) / 2 else "grille r"
                sill, head = up(fl.y + sill) - fl.y, down(fl.y + head) - fl.y
                plan.openings.append(Opening(l, i, round(x0, 4), round(x1, 4), sill, head, "window", group=group))
                if not group.startswith("grille"):
                    plan.openings[-1].cols = max(1, round(w.get("bays", 1) * (t1 - t0) / whole))
                got += 1
            lost += not got
        corners(plan, l)
        for w in data()["levels"][str(l)].get("exits", ()):
            i, t = wall_at(plan, l, w)
            a, d, n, ln = plan.edge_frame(i)
            t, m = min(max(t, 0.75), ln - 0.75), plan.wall / 2
            plan.openings.append(Opening(l, i, t - 0.55, t + 0.55, 0.0, 2.25, "door", group="roof"))
            plan.doors.append(Door(l, i, t, 1.1, 2.25, "single", "door_metal", (float(a[0] + d[0] * t - n[0] * m), fl.y, float(a[1] + d[1] * t - n[1] * m)), math.atan2(-n[0], n[1]), False, -1))
    stacked(plan)
    plan.gaps.append(roof_stair(plan)[3:])
    if lost:
        print(f"west_village_f: {lost} windows of the plan found no wall")


def cores(plan, core):
    """The three stairs and two lifts. Only the south stair goes on to storey 8 and the roof."""
    out = []
    for s in data()["shafts"]:
        top = plan.floors[-1].level if (s["kind"], s["name"]) == ("stair", "C") else LAST
        out.append(core(s["kind"], (s["at"][0], s["at"][1], s["w"], s["d"]), math.atan2(s["into"][0], -s["into"][1]), [f.level for f in plan.floors if f.level <= top]))
    return out
