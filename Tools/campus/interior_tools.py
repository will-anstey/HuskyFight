"""Command line for looking at interiors: draw plans, check them, list sizes."""
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.environ.get("INTERIOR_SCRATCH", "/tmp/hf-interior")


def plans():
    snap = os.path.join(SCRATCH, "plans.pkl")
    import plan
    if os.environ.get("INTERIOR_SNAPSHOT") and os.path.exists(snap):
        with open(snap, "rb") as f:
            return pickle.load(f)
    return plan.plan_all()


def main():
    import interior
    import interior_draw as D
    cmd, args = sys.argv[1], sys.argv[2:]
    opts = {a[2:].split("=")[0]: (a.split("=") + ["1"])[1] for a in args if a.startswith("--")}
    P = plans()
    os.makedirs(SCRATCH, exist_ok=True)
    ids = []
    for a in args:
        if a.startswith("--"):
            continue
        i, _, lv = a.partition(":")
        ids += [(k, lv) for k in sorted(P) if (k == i or i == "all" or (i.endswith("*") and k.startswith(i[:-1]))) and P[k].enterable and k not in interior.SKIP]
    if cmd == "draw":
        for i, lv in ids:
            t = time.time()
            B = interior.make(P[i], decorate="bare" not in opts)
            dt = time.time() - t
            ls = [int(x) for x in lv.split(",")] if lv else sorted(B.floors)
            ims = [D.plan(B, l, float(opts.get("scale", 14))) for l in ls]
            path = os.path.join(opts.get("out", SCRATCH), f"{i}.png")
            D.sheet(ims, int(opts.get("cols", 2)), path)
            tri = sum(m.tri_count for m in B.meshes.values())
            print(f"{i}: {dt:.2f} s, {len(B.floors)} storeys, {tri} tris, {len(B.inst)} props, {len(B.lights)} lights, {len(B.doors)} doors, {len(B.loot)} loot -> {path}")
            for l, fl in sorted(B.floors.items()):
                for p in fl.problems:
                    print(f"   L{l}: {p}")
    elif cmd == "sheet":
        ims = []
        for i, lv in ids:
            B = interior.make(P[i], decorate="bare" not in opts)
            ims += [D.plan(B, l, float(opts.get("scale", 9))) for l in ([int(x) for x in lv.split(",")] if lv else sorted(B.floors))]
        print(D.sheet(ims, int(opts.get("cols", 3)), opts["out"]))
    elif cmd == "check":
        from concurrent.futures import ProcessPoolExecutor
        ids = sorted(ids, key=lambda x: -P[x[0]].footprint.area * len(P[x[0]].floors))
        with ProcessPoolExecutor(max(1, min(6, int(opts.get("jobs", 5))))) as ex:
            res = sorted(ex.map(check_one, [P[i] for i, _ in ids], [opts] * len(ids)), key=lambda r: r["id"])
        sum_ = dict(problems=0, storeys=0, spaces=0, tris=0, props=0, lights=0, doors=0, loot=0, area=0.0)
        for r in res:
            for k in sum_:
                sum_[k] += r[k]
            print(f"{r['id']:34s} {r['storeys']:2d} st {r['spaces']:4d} sp {r['area']:6.0f} m2 {r['tris'] / max(r['area'], 1):5.1f} t/m2 {1000 * r['props'] / max(r['area'], 1):4.0f} pr/1000m2 {r['ways']:2d} ways  "
                  f"{r['problems']:3d} problems  {r['time']:.0f} s" + ("" if r["problems"] else "  ok"))
            if "short" not in opts:
                print("".join(f"      {x}\n" for x in r["text"][:int(opts.get("max", 40))]), end="")
        print({k: round(v) for k, v in sum_.items()}, "passed", sum(1 for r in res if not r["problems"]), "of", len(res))
    elif cmd == "view":
        view(P, args, opts)
    elif cmd == "look":
        look(P, args, opts)


def check_one(p, opts):
    import traceback
    import interior
    import interior_check
    t = time.time()
    try:
        B = interior.make(p, decorate="bare" not in opts)
        pr, maps = interior_check.run(B)
    except Exception:
        return dict(id=p.id, storeys=0, spaces=0, problems=1, text=traceback.format_exc().strip().splitlines()[-5:], tris=0, props=0, lights=0, doors=0, loot=0, area=0.0, ways=0, time=time.time() - t)
    text = []
    for l, s, m in pr:
        c = "" if s is None or s.net is None else f" at {s.net.representative_point().x:.1f}, {s.net.representative_point().y:.1f}"
        text.append(f"L{l} {s or ''}{c}: {m}")
    for l, fl in sorted(B.floors.items()):
        text += [f"L{l} note: {x}" for x in fl.problems]
    if "out" in opts:
        import numpy as np
        from PIL import Image
        os.makedirs(opts["out"], exist_ok=True)
        for l, (g, can, ok) in maps.items():
            im = np.full((*ok.shape, 3), 60, np.uint8)
            im[can] = (230, 90, 60)
            im[ok] = (120, 210, 120)
            Image.fromarray(im).save(os.path.join(opts["out"], f"{p.id}_reach{l}.png"))
    return dict(id=p.id, storeys=len(B.floors), spaces=sum(1 for fl in B.floors.values() for s in fl.spaces if not s.solid and not s.void), problems=len(pr), text=text,
                tris=sum(m.tri_count for m in B.meshes.values()), props=len(B.inst), lights=len(B.lights), doors=len(B.doors), loot=len(B.loot),
                area=sum(fl.outline.area for fl in B.floors.values()), ways=len({(e["level"], e["group"]) for e in B.entries if e["group"] >= 0 and e["level"] <= 2}), time=time.time() - t)


def room_view(B, lv, what):
    """Camera (position, target) for a room given by number, name or type; "x,z,yaw" places it by hand."""
    import math
    import numpy as np
    import shapely
    fl = B.floors[lv]
    if what.count(",") >= 2:
        v = [float(x) for x in what.split(",")]
        p, a = np.array(v[:2]), math.radians(v[2])
        h = v[3] if len(v) > 3 else 1.62
        return (p[0], fl.y + h, p[1]), (p[0] + math.sin(a), fl.y + h - 0.07 * (1 if len(v) < 5 else v[4]), p[1] - math.cos(a))
    s = next((s for s in fl.spaces if s.num == what), None) or next((s for s in fl.spaces if s.name == what), None) \
        or max((s for s in fl.spaces if s.type == what and s.net is not None), key=lambda s: s.net.area)
    c = shapely.get_coordinates(s.net)
    inner = shapely.buffer(s.net, -0.35)
    best = None
    pts = [q for g in getattr(inner, "geoms", [inner]) for q in shapely.get_coordinates(g)]
    cc = np.array(s.net.centroid.coords[0])
    room = getattr(s, "room", None)
    for q in pts:
        far = max(np.hypot(*(k - q)) for k in c)
        block = 0
        if room is not None:
            from interior_room import hit, obb
            block = 30 * any(hit(obb(q[0], q[1], 0.2, 0.2, 0, 1.3, 1.8), o) for o in room.occ)
        k = far - block
        if best is None or k > best[0]:
            best = (k, q)
    q = best[1]
    return (q[0], fl.y + 1.66, q[1]), (cc[0], fl.y + 1.15, cc[1])


def view(P, args, opts):
    """view <building> 1:101 2:Lobby ... --out=prefix: renders rooms in Blender."""
    import json
    import subprocess
    import numpy as np
    import interior
    from interior_geom import Frame
    B = interior.make(P[args[0]])
    dump(B, args[1:], opts)


def look(P, args, opts):
    """look <building> 1:101 2:Lobby 1:x,z,yaw[,h[,down]] ... --out=prefix --width=900 --bake: renders the baked chunk with hf-view."""
    import math
    import subprocess
    import numpy as np
    import interior
    from PIL import Image
    root = os.path.dirname(os.path.dirname(HERE))
    if "bake" in opts:
        r = subprocess.run([sys.executable, os.path.join(HERE, "build.py"), "--no-tiles", "--no-outdoor", "--only", args[0]], cwd=root, capture_output=True, text=True)
        print((r.stdout + r.stderr).strip()[-300:])
    B = interior.make(P[args[0]])
    f, w = B.frame, int(opts.get("width", 900))
    h, ims = int(w * float(opts.get("aspect", 0.625))), []
    pre = opts.get("out", os.path.join(SCRATCH, "k_"))
    for a in args[1:]:
        if a.startswith("--"):
            continue
        lv, _, what = a.partition(":")
        p, t = room_view(B, int(lv), what)
        q, d = f.world((p[0], p[2])), f.world((t[0], t[2])) - f.world((p[0], p[2]))
        yaw, pitch = math.degrees(math.atan2(d[0], -d[1])), math.degrees(math.atan2(t[1] - p[1], np.hypot(*d)))
        out = f"{pre}{len(ims):02d}.png"
        r = subprocess.run([os.path.join(root, "build/hf-view"), "--chunk", opts.get("chunk", args[0]), f"--camera={q[0]:.3f},{p[1]:.3f},{q[1]:.3f},{yaw:.2f},{pitch:.2f}", "--fov", opts.get("fov", "68"),
                            "--time-of-day", opts.get("hour", "14"), "--indoors", "1", "--size", f"{w}x{h}", "--scale", opts.get("scale", "1"), "--frames", opts.get("frames", "48"), "--out", out],
                           capture_output=True, text=True, cwd=root)
        if not os.path.exists(out):
            print(a, (r.stdout + r.stderr)[-400:])
            continue
        ims.append(Image.open(out).convert("RGB"))
    if ims:
        c = int(opts.get("cols", 2))
        S = Image.new("RGB", (w * c + 6 * (c - 1), (h + 6) * ((len(ims) + c - 1) // c)), "white")
        for i, im in enumerate(ims):
            S.paste(im, ((i % c) * (w + 6), (i // c) * (h + 6)))
        S.save(pre + "sheet.jpg", quality=88)
        print(pre + "sheet.jpg", S.size)


def dump(B, wants, opts):
    import json
    import subprocess
    import numpy as np
    from interior_geom import Frame
    views, levels = [], set()
    for a in wants:
        if a.startswith("--"):
            continue
        lv, _, w = a.partition(":")
        p, t = room_view(B, int(lv), w)
        views.append((a, [float(x) for x in p], [float(x) for x in t], float(opts.get("fov", 78))))
        levels.add(int(lv))
    keys = [k for k in B.meshes if (k in levels) or not isinstance(k, int)]
    F = Frame(0, 0, 0)
    arr, names = {}, []
    for k in keys:
        for m, d in B.meshes[k].world(F).items():
            i = len(names)
            names.append(m)
            arr[f"p{i}"], arr[f"u{i}"], arr[f"i{i}"] = d["position"], d["uv"], d["index"]
    pr = [list(i[:8]) for i in B.inst if i[8] in keys]
    for x, y, z, yaw, k in B.loot:
        n = {1: "bin_closed", 2: "locker_closed", 3: "vending"}.get(k)
        if n:
            pr.append([n, x, y, z, yaw, 1, 1, 1])
    for d in B.doors:
        if d["section"] in keys:
            (x, z), y = d["position"]
            r = np.array([np.cos(d["yaw"]), np.sin(d["yaw"])])
            for sg in ((1, -1) if d["kind"] == "double" else (1,)):
                q = np.array([x, z]) - r * sg * d["width"] / 2
                a = d["yaw"] + (0 if sg > 0 else np.pi) + float(opts.get("swing", 1.2)) * sg * -1
                pr.append([d["prefab"], float(q[0]), float(y), float(q[1]), float(a), 1, 1, 1])
    li = []
    for l in B.lights:
        if l[14] in keys and any(np.hypot(l[0] - v[1][0], l[2] - v[1][2]) < 22 for v in views):
            li.append([float(x) for x in l[:14]])
    pr = [[q if isinstance(q, str) else float(q) for q in p] for p in pr if any(np.hypot(p[1] - v[1][0], p[3] - v[1][2]) < 30 for v in views)]
    path = os.path.join(SCRATCH, "dump.npz")
    np.savez(path, info=json.dumps(dict(meshes=names, props=pr, lights=li, views=views, sky=float(opts.get("sky", 2.2)), exposure=float(opts.get("exposure", 0.3)))), **arr)
    pre = opts.get("out", os.path.join(SCRATCH, "v_"))
    r = subprocess.run(["/Applications/Blender.app/Contents/MacOS/Blender", "--background", "--factory-startup", "--python", os.path.join(HERE, "interior_blender.py"), "--",
                        path, pre, opts.get("samples", "40"), opts.get("width", "1000")], capture_output=True, text=True)
    bad = [x for x in (r.stdout + r.stderr).splitlines() if "Error" in x or "missing" in x or "Traceback" in x or "line " in x]
    print("\n".join(bad[:12]))
    from PIL import Image
    ims = [Image.open(f"{pre}{i:02d}.jpg") for i in range(len(views))]
    c = int(opts.get("cols", 2))
    w, h = ims[0].size
    S = Image.new("RGB", (w * c + 6 * (c - 1), (h + 6) * ((len(ims) + c - 1) // c)), "white")
    for i, im in enumerate(ims):
        S.paste(im, ((i % c) * (w + 6), (i // c) * (h + 6)))
    S.save(pre + "sheet.jpg", quality=86)
    print(pre + "sheet.jpg", S.size)
