"""Builds the campus: Assets/world/chunks/*.hfa and Assets/world/campus.json.

    Tools/.venv/bin/python Tools/campus/build.py [id ...] [--only id,id] [--jobs 6] [--no-interior] [--no-outdoor] [--out DIR]

Without ids it builds everything. Ids are building ids of campus_table.py, "tiles" (the houses around the campus) and
"outdoor" (ground, streets, trees, railway).

Every building becomes one chunk from the shell (shell.py) and the interior (interior.py). Closed buildings around the
campus are grouped into tiles (neighbours.py), and outdoor.py adds terrain, roads, trees and the railway. Modules that do
not exist yet are skipped.
"""
import argparse
import functools
import glob
import importlib
import importlib.util
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import hfa  # noqa: E402
import panes  # noqa: E402
import plan  # noqa: E402

ROOT = plan.ROOT
WORLD = os.path.join(ROOT, "Assets/world")
ELSEWHERE = {"ruggles_station"}                    # built by outdoor.py


def have(m):
    return importlib.util.find_spec(m) is not None


# ---------------------------------------------------------------- merging parts into one chunk

class Chunk:
    def __init__(self, id, name, enterable):
        self.id, self.name, self.enterable = id, name, enterable
        self.pos, self.nrm, self.uv, self.col, self.idx = [], [], [], [], []
        self.nv = self.ni = 0
        self.sections, self.prefabs, self.inst = [], {}, []
        self.boxes, self.btag, self.tri, self.ttag, self.flights = [], [], [], [], []
        self.light, self.loot, self.loot_kind = [], [], []
        self.doors, self.rooms, self.floors, self.elevators = [], [], [], []

    def _arrays(self, a):
        """Appends one material's arrays; returns its index range."""
        n = len(a["position"])
        i = np.asarray(a["index"], np.uint32).reshape(-1)
        self.pos.append(np.asarray(a["position"], np.float32).reshape(-1, 3))
        self.nrm.append(np.asarray(a["normal"], np.float32).reshape(-1, 3))
        self.uv.append(np.asarray(a["uv"], np.float32).reshape(-1, 2))
        c = a.get("color")
        self.col.append(np.tile(np.array([255, 0, 0, 128], np.uint8), (n, 1)) if c is None else np.asarray(c, np.uint8).reshape(-1, 4))
        self.idx.append(i + np.uint32(self.nv))
        r = (self.ni, len(i))
        self.nv += n
        self.ni += len(i)
        return r

    def add_shell(self, part):
        """Part from shell.build. Its interior halves of windows are kept until the interior comes."""
        base = len(self.sections)
        for s in part.sections:
            ranges, lo, hi = {}, [], []
            for g, m in s.groups.items():
                ranges[g] = {}
                for mat, a in m.arrays().items():
                    ranges[g][mat] = self._arrays(a)
                    lo.append(a["position"].min(0))
                    hi.append(a["position"].max(0))
            lods = []
            for far, groups, swap in s.lods:
                subs = [dict(material=swap.get(mat, mat), indexOffset=r[0], indexCount=r[1]) for g in groups if g in ranges for mat, r in ranges[g].items() if r[1]]
                if subs:
                    lods.append(dict(maxDistance=far, submeshes=subs))
            if lods and lods[-1]["maxDistance"] < 1e9 and s.role == "exterior":
                lods[-1]["maxDistance"] = 1e9
            sec = dict(name=s.name, role=s.role, bounds=bounds(lo, hi), lods=lods)
            if s.floor is not None:
                sec["floor"] = int(s.floor)
            if s.draw:
                sec["drawDistance"] = float(s.draw)
            self.sections.append(sec)
        self._rest(part, base)

    def add_flat(self, part):
        """Part with single-LOD sections (dicts), as interior.py and outdoor.py deliver them."""
        base, remap = len(self.sections), {}
        for k, s in enumerate(part.sections):
            get = (lambda n, d=None, s=s: s.get(n, d)) if isinstance(s, dict) else (lambda n, d=None, s=s: getattr(s, n, d))
            lods, lo, hi = [], [], []
            if get("bounds"):                                      # includes the props that the section places
                lo.append(np.asarray(get("bounds")["min"], float))
                hi.append(np.asarray(get("bounds")["max"], float))
            levels = get("lods") or [(1e9, get("meshes") or {})]
            for far, meshes in [(l["maxDistance"], l["meshes"]) if isinstance(l, dict) else l for l in levels]:
                subs = []
                for mat, a in meshes.items():
                    if len(a["index"]) == 0:
                        continue
                    r = self._arrays(a)
                    lo.append(np.asarray(a["position"]).min(0))
                    hi.append(np.asarray(a["position"]).max(0))
                    subs.append(dict(material=mat, indexOffset=r[0], indexCount=r[1]))
                lods.append(dict(maxDistance=float(far), submeshes=subs))
            if not any(l["submeshes"] for l in lods):              # nothing but placed props
                lods = []
            role = get("role") or "interior"
            sec = dict(name=get("name") or f"part {k}", role=role, bounds=bounds(lo, hi), lods=lods)
            for a, b in (("floor", "floor"), ("draw_distance", "drawDistance"), ("drawDistance", "drawDistance")):
                if get(a) is not None:
                    sec[b] = get(a)
            # the shell's inner window halves of the same storey join this section
            old = next((n for n, q in enumerate(self.sections) if q["role"] == "interior" and role == "interior" and q.get("floor") == sec.get("floor") and q["name"].endswith("windows")), None)
            if old is not None and sec.get("floor") is not None and "stair" not in sec["name"]:
                q = self.sections[old]
                q["name"], q["drawDistance"] = sec["name"], sec.get("drawDistance", 60.0)
                q["lods"][0]["submeshes"] += lods[0]["submeshes"] if lods else []
                q["bounds"] = bounds([q["bounds"]["min"]] + lo, [q["bounds"]["max"]] + hi)
                remap[k] = old
                continue
            remap[k] = len(self.sections)
            self.sections.append(sec)
        self._rest(part, base, remap)

    def _rest(self, part, base, remap=None):
        sec = (lambda s: remap.get(int(s), 0)) if remap is not None else (lambda s: base + int(s))
        for name, t, s in getattr(part, "instances", None) or []:
            self.inst.append((self.prefabs.setdefault(name, len(self.prefabs)), np.asarray(t, np.float32).reshape(12), sec(s)))
        c = part.col.arrays() if hasattr(part, "col") else {k: getattr(part, k, None) for k in ("col_box", "col_box_tag", "col_tri", "col_tri_tag", "flight")}
        for k, w, out, tag in (("col_box", 10, self.boxes, self.btag), ("col_tri", 9, self.tri, self.ttag)):
            if c.get(k) is not None and len(c[k]):
                out.append(np.asarray(c[k], np.float32).reshape(-1, w))
                tag.append(np.asarray(c[k + "_tag"], np.uint8).reshape(-1))
        if c.get("flight") is not None and len(c["flight"]):
            self.flights.append(np.asarray(c["flight"], np.float32).reshape(-1, 9))
        ls = part.lights if hasattr(part, "lights") else getattr(part, "light", None)
        if ls is not None and len(ls):
            a = np.asarray(ls, np.float32).reshape(-1, 16).copy()
            a[:, 14] = [sec(v) for v in a[:, 14]]
            self.light.append(a)
        lt = getattr(part, "loot", None)
        if lt is not None and len(lt):
            self.loot.append(np.asarray(lt, np.float32).reshape(-1, 4))
            self.loot_kind.append(np.asarray(part.loot_kind, np.uint8).reshape(-1))
        for d in getattr(part, "doors", None) or []:
            d = dict(d)
            if d.get("section") is not None:
                d["section"] = sec(d["section"])
            self.doors.append(d)
        self.rooms += list(getattr(part, "rooms", None) or [])
        self.elevators += [dict(e) for e in getattr(part, "elevators", None) or []]
        self.floors += list(getattr(part, "floors", None) or [])

    def write(self, folder, first_door):
        n = first_door
        for d in self.doors:
            d["id"] = n
            n += 1
        cat = lambda v, w, t: np.concatenate(v).astype(t) if v else np.zeros((0, w) if w else 0, t)
        a = dict(position=cat(self.pos, 3, np.float32), normal=cat(self.nrm, 3, np.float32), uv=cat(self.uv, 2, np.float32), color=cat(self.col, 4, np.uint8), index=cat(self.idx, 0, np.uint32))
        for k, q in enumerate(self.sections):                          # nothing but props: a section without a place would be drawn only near the origin
            if q["bounds"]["min"] == q["bounds"]["max"]:
                names, own = list(self.prefabs), [i for i in self.inst if i[2] == k]
                at = [placed(names[i[0]], i[1]) for i in own] + [np.stack([l[:3] - 0.2, l[:3] + 0.2]) for b in self.light for l in b if int(l[14]) == k]
                q["bounds"] = bounds([v[0] for v in at], [v[1] for v in at])
        ends = [np.array([q["bounds"][k] for q in self.sections if q["bounds"]["min"] != q["bounds"]["max"]], float) for k in ("min", "max")]
        lo, hi = ends[0].min(0), ends[1].max(0)
        if len(a["position"]):
            lo, hi = np.minimum(lo, a["position"].min(0)), np.maximum(hi, a["position"].max(0))
        a.update(col_box=cat(self.boxes, 10, np.float32), col_box_tag=cat(self.btag, 0, np.uint8), col_tri=cat(self.tri, 9, np.float32), col_tri_tag=cat(self.ttag, 0, np.uint8), flight=cat(self.flights, 9, np.float32),
                 light=cat(self.light, 16, np.float32), loot=cat(self.loot, 4, np.float32), loot_kind=cat(self.loot_kind, 0, np.uint8),
                 inst_transform=np.array([i[1] for i in self.inst], np.float32).reshape(-1, 12), inst_prefab=np.array([i[0] for i in self.inst], np.uint16), inst_section=np.array([i[2] for i in self.inst], np.uint16))
        meta = dict(id=self.id, name=self.name, bounds=dict(min=[float(v) for v in lo], max=[float(v) for v in hi]), sections=self.sections, prefabs=list(self.prefabs), enterable=bool(self.enterable))
        if self.doors:
            meta["doors"] = self.doors
        if self.rooms:
            meta["rooms"] = self.rooms
        if self.floors:
            meta["floors"] = self.floors
        if self.elevators:
            meta["elevators"] = [dict(e, id=i) for i, e in enumerate(self.elevators)]
        p = os.path.join(folder, self.id + ".hfa")
        hfa.write(p + ".new", "chunk", meta, a)
        glass = panes.process(p + ".new")                              # cuts and numbers the glass; must stay the last step
        os.replace(p + ".new", p)
        near = sum(s["indexCount"] for q in self.sections for s in (q["lods"][0]["submeshes"] if q["lods"] else [])) // 3
        return dict(id=self.id, bytes=os.path.getsize(p), triangles=self.ni // 3, near=near, boxes=len(a["col_box"]), panes=glass or 0, doors=len(self.doors), lights=len(a["light"]), bounds=meta["bounds"])


@functools.lru_cache(None)
def prop_bounds(name):
    b = hfa.read(os.path.join(ROOT, "Assets/props", name + ".hfa"))[1]["bounds"]
    return np.array(b["min"], float), np.array(b["max"], float)


def placed(name, rows):
    """Lower and upper corner of a prop where it stands."""
    lo, hi = prop_bounds(name)
    m = np.asarray(rows, float).reshape(3, 4)
    c, e = m[:, :3] @ (lo + hi) / 2 + m[:, 3], np.abs(m[:, :3]) @ (hi - lo) / 2
    return np.stack([c - e, c + e])


def bounds(lo, hi):
    if not lo:
        return dict(min=[0.0] * 3, max=[0.0] * 3)
    return dict(min=[float(v) for v in np.min(np.array(lo, float), 0)], max=[float(v) for v in np.max(np.array(hi, float), 0)])


# ---------------------------------------------------------------- jobs

def building(id, k, folder, inner):
    import shell
    t = time.time()
    p = plan.plan_all()[id]
    c = Chunk(id, p.name, p.enterable)
    own = p.spec.get("builder")
    if own:                                                            # a module of its own builds the outside and the inside
        c.add_flat(importlib.import_module(own).build(p))
        r = c.write(folder, 1000 + k * 1000)
        r.update(time=time.time() - t, note="", tier=p.tier)
        return r
    part = shell.build(p)
    c.add_shell(part)
    c.floors = [dict(level=int(f.level), y=float(f.y), ceiling=float(f.ceiling)) for f in p.floors if f.enterable]
    note = ""
    if inner and p.enterable and have("interior"):
        import interior
        try:
            q = interior.build(p)
            if getattr(q, "floors", None):
                c.floors = []
            c.add_flat(q)
        except Exception:
            note = "interior failed: " + traceback.format_exc().strip().splitlines()[-1]
            traceback.print_exc()
    r = c.write(folder, 1000 + k * 1000)
    r.update(time=time.time() - t, note=note, tier=p.tier)
    return r


def tiles(folder):
    import neighbours
    out = []
    for id, part in neighbours.build_tiles(plan.plan_all()).items():
        c = Chunk(id, "Boston", False)
        c.add_shell(part)
        r = c.write(folder, 0)
        r.update(time=0, note="", tier=4)
        out.append(r)
    now = {r["id"] for r in out}
    for p in glob.glob(os.path.join(folder, "nb_*_*.hfa")):            # a tile whose last house has gone
        if out and os.path.basename(p)[:-4] not in now:
            os.remove(p)
    return out


def outdoors(folder):
    import outdoor
    out = []
    got = outdoor.build_tiles(plan.plan_all()) if hasattr(outdoor, "build_tiles") else {}
    extra = dict(pois=[], cameras=[])
    k = 0
    for id, part in (got or {}).items():
        c = Chunk(id, getattr(part, "name", None) or id, getattr(part, "enterable", False))
        (c.add_shell if hasattr(part, "col") and part.sections and hasattr(part.sections[0], "groups") else c.add_flat)(part)
        r = c.write(folder, 900000 + 1000 * k)
        k += 1
        r.update(time=0, note="", tier=5)
        out.append(r)
        extra["pois"] += list(getattr(part, "pois", None) or [])
        extra["cameras"] += list(getattr(part, "cameras", None) or [])
    return out, extra


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ids", nargs="*", help="what to build (default: everything)")
    ap.add_argument("--only", default="", help="the same as a list with commas")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", default=WORLD)
    ap.add_argument("--no-interior", action="store_true")
    ap.add_argument("--no-outdoor", action="store_true")
    ap.add_argument("--no-tiles", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    folder = os.path.join(a.out, "chunks")
    os.makedirs(folder, exist_ok=True)
    import styles
    styles.write_materials()
    plans = plan.plan_all()
    only = a.ids + [s for s in a.only.split(",") if s]
    ids = [i for i in plans if i not in ELSEWHERE]
    number = {i: k for k, i in enumerate(plans)}
    todo = [i for i in ids if not only or i in only]
    unknown = [i for i in only if i not in plans and i not in ("tiles", "outdoor")]
    if unknown:
        sys.exit("unknown ids: " + ", ".join(unknown))
    rows, failed = [], []
    todo.sort(key=lambda i: -len(plans[i].openings))
    with ProcessPoolExecutor(max(1, min(6, a.jobs))) as ex:
        fs = {ex.submit(building, i, number[i], folder, not a.no_interior): i for i in todo}
        if not a.no_tiles and have("neighbours") and (not only or "tiles" in only):
            fs[ex.submit(tiles, folder)] = "tiles"
        extra = None
        for f in as_completed(fs):
            try:
                r = f.result()
                rows += r if isinstance(r, list) else [r]
            except Exception:
                failed.append(fs[f])
                traceback.print_exc()
    extra = dict(pois=[], cameras=[])
    if not a.no_outdoor and have("outdoor") and (not only or "outdoor" in only):
        try:
            r, extra = outdoors(folder)
            rows += r
        except Exception:
            failed.append("outdoor")
            traceback.print_exc()
    failed += [r["id"] + " (interior)" for r in rows if "failed" in r["note"]]
    for r in sorted(rows, key=lambda r: r["id"]):
        print(f"{r['id']:34s} t{r['tier']} {r['bytes'] / 1e6:6.2f} MB  {r['triangles']:8d} tris  near {r['near']:7d}  boxes {r['boxes']:5d}  panes {r['panes']:5d}  doors {r['doors']:4d}  lights {r['lights']:4d}  {r['time']:5.1f} s  {r['note']}")
    print(f"{len(rows)} chunks, {sum(r['bytes'] for r in rows) / 1e6:.0f} MB, {sum(r['triangles'] for r in rows) / 1e6:.2f} M triangles, {sum(r['panes'] for r in rows)} panes, {time.time() - t0:.0f} s"
          + (f"; FAILED: {', '.join(failed)}" if failed else ""))
    manifest(a.out, plans, extra)
    sys.exit(1 if failed else 0)


# ---------------------------------------------------------------- manifest

def manifest(out, plans, extra):
    """campus.json lists every chunk file that exists, so that partial builds leave a working map."""
    folder = os.path.join(out, "chunks")
    known = set(plans)
    chunks = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(folder, "*.hfa")))
    path = os.path.join(out, "campus.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    pois = []
    for p in plans.values():
        if p.id in known and p.enterable:
            c = p.footprint.centroid
            pois.append(dict(name=p.name, center=[round(c.x, 1), round(p.ground, 1), round(c.y, 1)], radius=round((p.footprint.area / 3.14159) ** 0.5 + 8, 1),
                             lootTier=p.spec.get("loot", 1.3 if p.tier == 1 else 1.0)))
    pois += extra["pois"] or [q for q in old.get("pois", []) if q["name"] not in {r["name"] for r in pois}]
    cams = [dict(name="quad", position=[14.0, 1.7, -152.0], yaw=2.6, pitch=0.05), dict(name="aerial", position=[-60.0, 130.0, 330.0], yaw=0.15, pitch=-0.42)]
    cams = extra["cameras"] or old.get("cameras") or cams
    m = dict(name="Northeastern University, Boston", attribution="Map data © OpenStreetMap contributors (ODbL). Building heights: City of Boston, open data. Elevation: U.S. Geological Survey.",
             playBounds=old.get("playBounds") or dict(min=[-430.0, -20.0, -330.0], max=[430.0, 140.0, 480.0]), stormStartRadius=old.get("stormStartRadius", 520.0), chunks=chunks, pois=pois,
             minimapRect=old.get("minimapRect") or [-450.0, -350.0, 450.0, 500.0], cameras=cams)
    if old.get("trains"):
        m["trains"] = old["trains"]                    # timetable, written by outdoor.py
    with open(path + ".tmp", "w") as f:
        json.dump(m, f, indent=1, ensure_ascii=False)
    os.replace(path + ".tmp", path)


if __name__ == "__main__":
    main()
