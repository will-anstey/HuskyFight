"""Map sets and materials. A map set is a function that returns images; a material is an entry of materials.json that may use one."""
import json
import os
import time

import numpy as np

import sources
import texlib as T

SURFACE = {n: i for i, n in enumerate(
    "concrete brick metal wood glass grass dirt carpet tile snow fabric foliage water asphalt plastic flesh ice".split())}
MATERIALS = os.path.join(T.ROOT, "Assets", "materials", "materials.json")
STATS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "maps.json")   # what each finished set contains and its measured colour
MAPS, MATS = {}, {}


def maps(name, size=1024, albedo="astc6x6", orm="astc6x6", normal="astc4x4", cutoff=0.5, detail=1):
    """Declares a texture set. The function gets the size in pixels and returns a dict with any of: albedo (linear),
    alpha, tilt (surface slope), height (metres), rough, ao, metal. Missing maps are not written. detail divides the size of the normal
    and ORM maps, for prints that only need sharp colour."""
    def deco(f):
        MAPS[name] = dict(fn=f, size=size, albedo=albedo, orm=orm, normal=normal, cutoff=cutoff, detail=detail)
        return f
    return deco


def mat(name, surface, maps=None, tile=None, color=None, alpha=1.0, rough=None, metal=None, emissive=None, flags=(), average=None, target=None, glow=None, guess="#808080"):
    """color is "#RRGGBB" (sRGB) or linear values and multiplies the albedo texture. target instead sets the mean colour that the
    material should have together with its texture. glow is an emissive map. guess stands in until the texture set is built."""
    c, t, g = (None if v is None else np.asarray(T.rgb(v) if isinstance(v, str) else v, float) for v in (color, target, guess))
    MATS[name] = dict(surface=surface, maps=maps, tile=tile, color=c, alpha=alpha, rough=rough, metal=metal, emissive=emissive,
                      flags=list(flags), average=average, target=t, glow=glow, guess=g)


def _load(p):
    return json.load(open(p)) if os.path.exists(p) else {}


def _save(p, d):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w") as f:
        json.dump(d, f, indent=1)
    os.replace(p + ".tmp", p)


def build_maps(name, quality=1):
    m = MAPS[name]
    t0 = time.time()
    sources.USED.clear()
    r = m["fn"](m["size"])
    t1 = time.time()
    info = {"files": []}
    high = r.pop("height", None)
    if high is not None:
        lo, hi = np.percentile(high, (0.2, 99.8))
        info["relief"] = round(float(hi - lo), 5)
        high = np.clip((high - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
    if "albedo" in r:
        avg = T.write_albedo(name + "_albedo", r["albedo"], m["albedo"], r.get("alpha"), quality, m["cutoff"], name.startswith(("leaves_", "needles_")))
        info["average"] = [round(float(v), 4) for v in avg]
        info["files"].append("albedo")
        info["alpha"] = "alpha" in r
    if m["detail"] > 1:
        s = m["size"] // m["detail"]
        r = {k: T.resize(np.broadcast_to(np.asarray(v, np.float32), (m["size"],) * 2 if k != "tilt" else np.shape(v)), s, s) if k != "albedo" else v for k, v in r.items()}
    if "tilt" in r:
        T.write_normal(name + "_normal", r["tilt"], m["normal"], quality, high)
        info["files"].append("normal")
    if "rough" in r:
        rough = np.broadcast_to(np.asarray(r["rough"], np.float32), (m["size"] // m["detail"],) * 2)
        T.write_orm(name + "_orm", r.get("ao", 1.0), rough, r.get("metal", 0.0), r.get("tilt"), m["orm"], quality)
        info["files"].append("orm")
        info["rough"] = round(float(rough.mean()), 3)
    size = sum(os.path.getsize(os.path.join(T.OUT, f"{name}_{f}.hfa")) for f in info["files"])
    info["bytes"], info["size"], info["sources"] = size, m["size"], sorted(sources.USED)
    d = _load(STATS)
    d[name] = info
    _save(STATS, d)
    print(f"{name:24s} {m['size']} px  {size / 1e6:5.2f} MB  average {T.hexs(info['average']) if 'average' in info else '-':8s} rough {info.get('rough', '-')}"
          f"  made {t1 - t0:.1f} s, encoded {time.time() - t1:.1f} s", flush=True)


def write_materials(order):
    """Writes materials.json from the declared materials and the measured averages."""
    stats, out, waiting = _load(STATS), {}, []
    names = [n for n in order if n in MATS] + [n for n in MATS if n not in order]
    for n in names:
        m, d = MATS[n], {}
        avg = np.array([1.0, 1.0, 1.0])
        s, color = stats.get(m["maps"]) if m["maps"] else None, m["color"]
        if s:
            for f in s["files"]:
                d[f] = f"{m['maps']}_{f}"
            avg = np.array(s.get("average", [1, 1, 1]), float)
        elif m["maps"]:
            waiting.append(n)
        if m["target"] is not None:
            color = m["target"] / avg
        if m["glow"] and stats.get(m["glow"]):
            d["emissiveMap"] = m["glow"] + "_albedo"
        if color is not None or m["alpha"] != 1 or not d.get("albedo"):
            c = color if color is not None else m["guess"] if m["maps"] and not s else np.ones(3)
            d["baseColor"] = [round(float(v), 4) for v in c] + [m["alpha"]]
            avg = avg * c
        if m["rough"] is not None:
            d["roughness"] = m["rough"]
        if m["metal"] is not None:
            d["metallic"] = m["metal"]
        elif "orm" not in d:
            d["metallic"] = 0.0
        if m["emissive"] is not None:
            d["emissive"] = [round(float(v), 4) for v in m["emissive"]]
        if s and s.get("relief"):
            d["heightScale"] = s["relief"]
        flags = list(m["flags"])
        if m["tile"]:
            d["tileSize"] = round(m["tile"], 4)
            flags.append("metricUV")
        d["averageAlbedo"] = [round(float(v), 4) for v in (m["average"] if m["average"] is not None else avg)]
        if flags:
            d["flags"] = flags
        d["surface"] = SURFACE[m["surface"]]
        out[n] = d
    _save(MATERIALS, out)
    if waiting:
        print(f"{len(waiting)} materials still have constants instead of textures: {' '.join(waiting)}")
    return out


def used_sources():
    """{source key: names of the materials that use it}"""
    stats, out = _load(STATS), {}
    for n, m in MATS.items():
        for part in (m["maps"], m["glow"]):
            for k in stats.get(part, {}).get("sources", []) if part else []:
                out.setdefault(k, set()).add(n)
    return {k: sorted(v) for k, v in out.items()}
