"""A part of a character: the mesh that goes into the game and the detailed one that is baked onto it."""
import json

import numpy as np

from .geo import Geo

GROUPS = ("skin", "cloth", "hard", "hair")          # become the materials of the skin


class Part:
    """low: game mesh with weights "W", metric pattern uv and "panel" islands. high: source of normals and paint attributes, None to use low.
    paint: name of a painter in paint.py, opts are its settings. density: texels per metre relative to the rest.
    front/back: how far above and below the low surface the detail may lie. mirror: also draw the reflection, with the same texels.
    strands: uv coordinates run over a shared hair texture, x across the lock 0..1, y from root to tip 0..1.
    drop: first LOD that no longer has this part. keep: relative importance when triangles are removed."""

    def __init__(self, name, low, high=None, group="cloth", paint="cloth", density=1.0, front=0.012, back=0.02, mirror=False, strands=False, drop=3, keep=1.0, solid=True, card=6, **opts):
        self.name, self.low, self.high, self.group, self.paint, self.opts = name, low, high, group, paint, opts
        self.density, self.front, self.back, self.mirror, self.strands, self.drop, self.keep, self.solid, self.card = density, front, back, mirror, strands, drop, keep, solid, card
        if group not in GROUPS:
            raise ValueError(group)
        if "W" not in low.at:
            raise ValueError(f"{name}: no weights")


def save(path, parts, extra):
    arrays, info = {}, []
    for i, p in enumerate(parts):
        d = {k: getattr(p, k) for k in ("name", "group", "paint", "density", "front", "back", "mirror", "strands", "drop", "keep", "solid", "opts")}
        for tag in ("low", "high"):
            g = getattr(p, tag)
            if g is None:
                continue
            d[tag] = {"at": list(g.at), "fa": list(g.fa), "uv": g.uv is not None}
            arrays[f"{i}.{tag}.v"], arrays[f"{i}.{tag}.f"] = g.v.astype(np.float32), g.f.astype(np.int32)
            if g.uv is not None:
                arrays[f"{i}.{tag}.uv"] = g.uv.astype(np.float32)
            for k, a in g.at.items():
                arrays[f"{i}.{tag}.at.{k}"] = a.astype(np.float32)
            for k, a in g.fa.items():
                arrays[f"{i}.{tag}.fa.{k}"] = a
        info.append(d)
    for k, a in extra.pop("arrays", {}).items():
        arrays["extra." + k] = a
    arrays["info"] = np.array(json.dumps({"parts": info, "extra": extra}, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))
    np.savez(path, **arrays)


def load(path):
    z = np.load(path)
    info = json.loads(str(z["info"]))
    parts = []
    for i, d in enumerate(info["parts"]):
        gs = {}
        for tag in ("low", "high"):
            if tag in d:
                m = d.pop(tag)
                gs[tag] = Geo(z[f"{i}.{tag}.v"], z[f"{i}.{tag}.f"], z[f"{i}.{tag}.uv"] if m["uv"] else None, {k: z[f"{i}.{tag}.at.{k}"] for k in m["at"]}, {k: z[f"{i}.{tag}.fa.{k}"] for k in m["fa"]})
        opts = d.pop("opts")
        name = d.pop("name")
        parts.append(Part(name, gs["low"], gs.get("high"), **d, **opts))
    extra = info["extra"]
    extra["arrays"] = {k[6:]: z[k] for k in z.files if k.startswith("extra.")}
    return parts, extra
