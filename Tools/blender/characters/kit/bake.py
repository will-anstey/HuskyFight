"""Second half of a skin, without Blender: carries the detail of the sculpted meshes into textures, paints them and writes the files.

python3 Tools/blender/characters/kit/bake.py <skin> [--size 2048] [--draft]
"""
import importlib
import os
import sys
import time

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths
import rig
import roster
from kit import export, paint, part, props
from kit.geo import join
from kit.native import BVH, raster, spread
from kit.places import Places

sys.path.insert(0, os.path.join(paths.ROOT, "Tools", "textures"))
import texlib

FLAGS = {"skin": ["skin", "noSnow"], "cloth": ["cloth", "noSnow"], "hard": ["noSnow"], "hair": ["noSnow"]}
unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=1), 1e-9)[:, None]
to_blender = lambda a: np.stack([a[:, 0], -a[:, 2], a[:, 1]], 1)


class Context(Places):
    def __init__(self, extra, palette):
        self.j = {k: np.array(v) for k, v in extra["j"].items()}
        self.marks = {k: np.array(v) for k, v in extra["marks"].items()}
        self.face = {k: np.array(v) for k, v in extra["face"].items()}
        self.scale, self.pal = extra["scale"], palette


def bake(name, size=2048, draft=False):
    t0 = time.time()
    parts, extra = part.load(os.path.join(paths.CACHE, f"skin_{name}.npz"))
    lods = [p.low for p in parts if p.name.startswith("lod")]
    parts = [p for p in parts if not p.name.startswith("lod")]
    mod = importlib.import_module("skins." + name)
    c = Context(extra, roster.SKINS[name])
    g = lods[0]
    R = export.Render(g)
    ids = np.nonzero(g.fa["mir"][R.face] == 0)[0]
    tri, b = raster(size, R.uv[R.tri[ids]] * size)
    on = tri >= 0
    T, B = ids[tri[on]], b[on].astype(np.float32)
    n = len(T)
    get = lambda a: np.einsum("ijk,ij->ik", a.astype(np.float32)[R.tri[T]], B)
    P, N, Tn = get(R.p), unit(get(R.n)), get(R.t[:, :3])
    sign = R.t[R.tri[T, 0], 3].astype(np.float32)
    Tn = unit(Tn - N * (N * Tn).sum(1, keepdims=True))
    corner = g.triangles()[0]
    uvm = np.einsum("ijk,ij->ik", g.fa["uvm"].reshape(-1, 2)[corner[T]], B)
    owner = g.fa["part"][R.face[T]]
    pb, nb = to_blender(P), to_blender(N)
    p2, n2 = pb.copy(), nb.copy()
    col, rough, metal, height, curv, alpha = np.zeros((n, 3), np.float32), np.full(n, 0.6, np.float32), np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros(n, np.float32), np.ones(n, np.float32)
    texel = np.ones(n, np.float32)
    all_high = []
    todo = []
    for k, p in enumerate(parts):
        h = p.high or p.low
        nor = h.normals()
        t = h.f.reshape(-1)[h.triangles()[0]]
        s = np.nonzero(owner == k)[0]
        x = h.copy()
        x.at, x.fa, x.uv = {}, {}, None
        # What a skin holds in the menu is not there in a match, so it must not leave its shade on the hands.
        if not p.strands and not p.name.startswith("prop_"):
            all_high += [x] + ([x.mirrored()] if p.mirror else [])
        if not len(s):
            continue
        at = {}
        if p.high is not None:
            tree = BVH(h.v, t)
            _, hit, w = tree.cast(pb[s] + nb[s] * p.front, -nb[s], p.front + p.back, facing=True)
            miss = hit < 0
            if miss.any():
                _, hit[miss], w[miss] = tree.nearest(pb[s][miss])
            mix = lambda a: np.einsum("ij...,ij->i...", a.astype(np.float32)[t[hit]], w)
            p2[s], n2[s] = mix(h.v), unit(mix(nor))
            soft = h.copy().smooth(5, 0.5).v
            curv[s] = mix(((h.v - soft) * nor).sum(1)[:, None])[:, 0]
            at = {q: mix(a) for q, a in h.at.items() if q != "W"}
        else:
            for q, a in p.low.at.items():
                if q != "W":
                    pass
        texel[s] = 1 / (size * p.opts.pop("_px"))
        todo.append((k, p, s, at))
    print(f"  {n / size / size:.0%} of the texture covered, detail carried over in {time.time() - t0:.0f} s", flush=True)
    a = join(all_high)
    tree = BVH(a.v, a.f.reshape(-1)[a.triangles()[0]])
    ao = tree.ao(p2 + n2 * 0.0006, n2, 16 if draft else 40, 0.16)
    print(f"  occlusion after {time.time() - t0:.0f} s", flush=True)
    for k, p, s, at in todo:
        if p.strands:
            ao[s], n2[s], p2[s] = 1, nb[s], np.concatenate([uvm[s], np.zeros((len(s), 1))], 1)
        px = paint.Px(p2[s], n2[s], uvm[s], at, texel[s[0]], ao[s], curv[s])
        f = getattr(mod, "paint_" + p.paint, None) or getattr(paint, p.paint, None) or getattr(props, "paint_" + p.paint)
        f(px, c, **p.opts)
        px.finish()
        col[s], rough[s], metal[s], height[s], alpha[s], ao[s] = px.col, px.rough, px.metal, px.h, px.alpha, np.clip(px.ao, 0, 1)
    # Everything into images. Empty texels copy the nearest painted one.
    near = spread(on, 24)
    flat = np.full(size * size, 0)
    flat[on.ravel()] = np.arange(n)
    src = np.where(near.ravel() >= 0, flat[np.maximum(near.ravel(), 0)], -1)
    img = lambda x: np.where((src >= 0).reshape((-1,) + (1,) * (x.ndim - 1)), x[np.maximum(src, 0)], x.mean(0)).reshape((size, size) + x.shape[1:]).astype(np.float32)
    H, E = img(height), img(texel)
    gx, gy = (np.roll(H, -1, 1) - np.roll(H, 1, 1)) / 2 / E, (np.roll(H, -1, 0) - np.roll(H, 1, 0)) / 2 / E
    ng = rig.to_game(n2)
    Bt = np.cross(N, Tn) * sign[:, None]
    z = np.maximum((ng * N).sum(1), 0.3)
    tilt = np.stack([(ng * Tn).sum(1) / z, (ng * Bt).sum(1) / z], 1)
    tilt = np.clip(tilt, -2.2, 2.2)
    tilt = img(tilt)
    off = src.reshape(size, size) < 0
    tilt[off] = 0
    tilt[..., 0] -= np.clip(gx, -1.6, 1.6)
    tilt[..., 1] += np.clip(gy, -1.6, 1.6)
    col, rough, metal, occ, alpha = img(col), img(rough), img(metal), img(ao), img(alpha)
    texlib.OUT = os.path.join(paths.ASSETS, "textures")
    cut = alpha.min() < 0.5
    base = f"char_{name}"
    mean = texlib.write_albedo(base + "_albedo", col, "astc6x6", alpha if cut else None)
    texlib.write_normal(base + "_normal", tilt, "astc4x4")
    texlib.write_orm(base + "_orm", occ, rough, metal, tilt, "astc8x8")
    from PIL import Image
    tex = os.path.join(paths.CACHE, "tex")
    os.makedirs(tex, exist_ok=True)
    u8 = lambda x: (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)
    nn = np.dstack([tilt, np.ones((size, size))])
    nn /= np.linalg.norm(nn, axis=2, keepdims=True)
    Image.fromarray(np.dstack([u8(texlib.to_srgb(np.clip(col, 0, 1))), u8(alpha)])).save(os.path.join(tex, base + "_albedo.png"))
    Image.fromarray(u8(nn * 0.5 + 0.5)).save(os.path.join(tex, base + "_normal.png"))
    Image.fromarray(u8(np.dstack([occ, rough, metal]))).save(os.path.join(tex, base + "_orm.png"))
    # Mesh and materials.
    used = sorted(set(np.concatenate([np.unique(l.fa["group"]) for l in lods]).tolist()))
    names = [f"{base}_{part.GROUPS[i]}" for i in used]
    mats = {}
    for i, m in zip(used, names):
        gr = part.GROUPS[i]
        flags = list(FLAGS[gr]) + (["alphaTest", "twoSided"] if cut and gr == "hair" else [])
        mats[m] = {"albedo": base + "_albedo", "normal": base + "_normal", "orm": base + "_orm", "averageAlbedo": [round(float(x), 4) for x in mean], "flags": flags}
    for l in lods:
        l.fa["group"] = np.searchsorted(used, l.fa["group"])
    ar = extra["arrays"]
    path, tris = export.write_skin(name, lods, rig.Bind(ar["bind_p"], ar["bind_r"]), names, extra["meta"])
    export.merge_json(os.path.join(paths.ASSETS, "materials.json"), mats, [base])
    roster.write()
    sizes = sum(os.path.getsize(os.path.join(texlib.OUT, base + s + ".hfa")) for s in ("_albedo", "_normal", "_orm"))
    print(f"wrote {name} {tris}, {os.path.getsize(path) / 1e6:.1f} MB mesh, {sizes / 1e6:.1f} MB textures, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    a = paths.args()
    size = int(a[a.index("--size") + 1]) if "--size" in a else 2048
    for k in a:
        if not k.startswith("-") and not k.isdigit():
            bake(k, size, "--draft" in a)
