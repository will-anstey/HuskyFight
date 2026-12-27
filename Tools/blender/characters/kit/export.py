"""Writes a finished skin: levels of detail, skin weights, tangents, materials and the roster."""
import json
import os
from itertools import combinations

import numpy as np

import hfa
import paths
import rig
from rig import J, NJ

from .geo import Geo, join, mirror_joints

DISTANCES = (13.0, 34.0, 1e9)


def pose_products(bind, each=3):
    """Sum over frames of all clips of M_i^T M_j, for every pair of skinning matrices: with it the error of any choice of weights is a quadratic form."""
    clips = hfa.read(os.path.join(paths.ASSETS, "anims.hfa"))[2]
    ib, m = bind.inverse_bind(), []
    for c in clips.values():
        for i in np.unique(np.linspace(0, len(c) - 1, each + 2).round().astype(int)[1:-1]):
            wr, wp = rig.fk(c[i][:-3].reshape(NJ, 4).astype(float), bind.translations, np.array([0, bind.hips_height, 0]))
            m.append((rig.matrices(wr, wp) @ ib)[:, :3])
    m = np.stack(m)                                             # frame, joint, 3, 4
    a = m.transpose(0, 2, 1, 3).reshape(-1, NJ * 4)
    return (a.T @ a).reshape(NJ, 4, NJ, 4).transpose(0, 2, 1, 3) / len(m)


def four(w, p, Q, most=8, turn=0.03, stay=3e-7):
    """Four influences for every vertex that move it, over all clips, as closely as possible to where all of its weights would.
    Simply dropping the small ones tears thin layers: neighbours lose different joints. p: game axes. turn: metres, how much the direction of the normal counts."""
    w = np.maximum(w, 0)
    w = np.where(w < 0.002, 0, w)
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
    many = np.nonzero((w > 0).sum(1) > 4)[0]
    if not len(many):
        return w
    out = w.copy()
    sets = [c for n in (4, 3, 2) for c in combinations(range(most), n)]
    trace = np.trace(Q[:, :, :3, :3], axis1=2, axis2=3)
    for part in np.array_split(many, len(many) // 2000 + 1):
        W, P = w[part], np.concatenate([p[part], np.ones((len(part), 1))], 1)
        c = np.argsort(-W, axis=1, kind="stable")[:, :most]
        G = np.einsum("va,ijab,vb->vij", P, Q, P, optimize=True) + turn ** 2 * trace
        g = np.einsum("vij,vj->vi", G, W)
        k = np.einsum("vi,vi->v", g, W)
        r = np.arange(len(part))[:, None]
        gc = g[r, c]
        D = G[r[:, :, None], c[:, :, None], c[:, None, :]] - gc[:, :, None] - gc[:, None, :] + k[:, None, None]
        wc = W[r, c]
        best, x = np.full(len(part), np.inf), np.zeros((len(part), most))
        for s in sets:
            s = list(s)
            A = D[:, s][:, :, s] + stay * np.eye(len(s))
            b = np.stack([stay * wc[:, s], np.ones((len(part), len(s)))], 2)
            y = np.linalg.solve(A, b)
            mu = (1 - y[:, :, 0].sum(1)) / y[:, :, 1].sum(1)
            z = y[:, :, 0] + mu[:, None] * y[:, :, 1]
            cost = np.einsum("vi,vij,vj->v", z, D[:, s][:, :, s], z) + stay * ((z - wc[:, s]) ** 2).sum(1)
            cost = np.where((z < 0).any(1) | (wc[:, s] <= 0).any(1), np.inf, cost)
            m = cost < best
            best[m] = cost[m]
            x[m] = 0
            x[np.ix_(np.nonzero(m)[0], s)] = z[m]
        o = np.zeros_like(W)
        np.put_along_axis(o, c, x, 1)
        out[part] = o
    return out


def quantise_weights(w):
    """Four influences that add up to 255."""
    w = np.maximum(w, 0)
    idx = np.argsort(-w, axis=1, kind="stable")[:, :4]
    v = np.take_along_axis(w, idx, 1)
    v[v < 0.003] = 0
    v = v / np.maximum(v.sum(1, keepdims=True), 1e-9) * 255
    q = np.floor(v)
    order = np.argsort(-(v - q), axis=1)
    missing = (255 - q.sum(1)).astype(int)
    for k in range(4):
        add = missing > k
        q[np.nonzero(add)[0], order[add, k]] += 1
    idx = np.where(q > 0, idx, 0)
    return idx.astype(np.uint8), q.astype(np.uint8)


def corners(g):
    """Splits a mesh into render vertices: (source vertex, uv, triangles)."""
    t, face = g.triangles()
    flat = g.f.reshape(-1)
    uv = (g.uv if g.uv is not None else np.zeros((len(g.f), 4, 2))).reshape(-1, 2)
    key = np.concatenate([flat[t.ravel()][:, None], np.round(uv[t.ravel()] * 65536).astype(np.int64)], 1)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    src = t.ravel()[first]
    return flat[src], uv[src], inv.reshape(-1, 3), face


def tangents(p, n, uv, tri):
    """Per vertex tangent with the sign of the bitangent. The baker uses the same numbers as the shader."""
    d1, d2 = uv[tri[:, 1]] - uv[tri[:, 0]], uv[tri[:, 2]] - uv[tri[:, 0]]
    e1, e2 = p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    ok = np.abs(det) > 1e-14
    r = np.where(ok, 1 / np.where(ok, det, 1), 0)[:, None]
    t = (e1 * d2[:, 1:] - e2 * d1[:, 1:]) * r
    b = (e2 * d1[:, :1] - e1 * d2[:, :1]) * r
    area = np.linalg.norm(np.cross(e1, e2), axis=1)[:, None]
    unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=1), 1e-12)[:, None]
    T, Bt = np.zeros_like(p), np.zeros_like(p)
    for k in range(3):
        np.add.at(T, tri[:, k], unit(t) * area)
        np.add.at(Bt, tri[:, k], unit(b) * area)
    T = T - n * (T * n).sum(1, keepdims=True)
    bad = np.linalg.norm(T, axis=1) < 1e-9
    if bad.any():
        o = np.cross(n[bad], [0, 1, 0])
        o[np.linalg.norm(o, axis=1) < 0.1] = [1, 0, 0]
        T[bad] = o
    T = unit(T)
    # Game textures have v = 0 at the top while +Y of the normal map points up, so the bitangent runs against v.
    s = np.where((np.cross(n, T) * -Bt).sum(1) < 0, -1.0, 1.0)
    return np.concatenate([T, s[:, None]], 1)


class Render:
    """Vertices of one level of detail in game space, exactly as they are written."""

    def __init__(self, g, sharp=None):
        src, uv, tri, face = corners(g)
        self.src, self.tri, self.face = src, tri, face
        self.p = rig.to_game(g.v)[src]
        n = g.normals()
        if "nrm" in g.at:                   # stored normals (cards) count where they are set
            l = np.linalg.norm(g.at["nrm"], axis=1)[:, None]
            n = np.where(l > 0.5, g.at["nrm"] / np.maximum(l, 1e-9), n)
        self.n = rig.to_game(n)[src]
        l = np.linalg.norm(self.n, axis=1)
        for k in np.nonzero(l < 0.5)[0]:                # corners of slivers whose faces cancel out
            t = tri[(tri == k).any(1)]
            f = np.cross(self.p[t[:, 1]] - self.p[t[:, 0]], self.p[t[:, 2]] - self.p[t[:, 0]]) if len(t) else np.zeros((0, 3))
            a = np.linalg.norm(f, axis=1)
            self.n[k] = f[a.argmax()] / a.max() if len(a) and a.max() > 0 else [0, 1, 0]
            l[k] = 1
        self.n /= np.maximum(l, 1e-9)[:, None]
        self.uv = np.stack([uv[:, 0], 1 - uv[:, 1]], 1)
        self.t = tangents(self.p, self.n, self.uv, tri)
        self.w = g.at["W"][src]
        self.ao = g.at["ao"][src] if "ao" in g.at else np.ones(len(src))


def write_skin(name, levels, bind, materials, extra=None):
    """levels: Geo per LOD, blender axes, atlas uv, vertex attribute W and face attribute "group" (index into materials)."""
    pos, nor, uvs, tan, col, jn, wt, idx, lods = [], [], [], [], [], [], [], [], []
    base = first = 0
    products = pose_products(bind)
    for g, far in zip(levels, DISTANCES):
        r = Render(g)
        pos.append(r.p); nor.append(r.n); uvs.append(r.uv); tan.append(r.t)
        c = np.zeros((len(r.p), 4))
        c[:, 0], c[:, 3] = np.clip(r.ao, 0, 1) * 255, 128
        col.append(np.round(c))
        a, b = quantise_weights(four(g.at["W"], rig.to_game(g.v), products)[r.src])
        jn.append(a); wt.append(b)
        group = g.fa["group"][r.face]
        subs = []
        for m in np.unique(group):
            t = r.tri[group == m]
            subs.append({"material": materials[int(m)], "indexOffset": first, "indexCount": int(t.size)})
            idx.append(t.ravel() + base)
            first += int(t.size)
        lods.append({"maxDistance": far, "submeshes": subs})
        base += len(r.p)
    cat = lambda a, t: np.concatenate(a).astype(t)
    p = cat(pos, np.float32)
    ib = bind.inverse_bind()
    meta = {"name": name, "bounds": {"min": (p.min(0) - 0.001).tolist(), "max": (p.max(0) + 0.001).tolist()}, "lods": lods,
            "bindTranslations": bind.translations.tolist(), "hipsHeight": bind.hips_height}
    meta.update(extra or {})
    path = os.path.join(paths.ASSETS, name + ".hfa")
    hfa.write(path, "mesh", meta, {"position": p, "normal": cat(nor, np.float32), "uv": cat(uvs, np.float32), "tangent": cat(tan, np.float32), "color": cat(col, np.uint8),
                                   "joints": cat(jn, np.uint8), "weights": cat(wt, np.uint8), "index": cat(idx, np.uint32), "inverse_bind": np.swapaxes(ib, 1, 2).reshape(NJ, 16).astype(np.float32)})
    return path, [sum(s["indexCount"] for s in l["submeshes"]) // 3 for l in lods]


def merge_json(path, values, drop_prefix=None):
    """Updates some keys of a JSON object file and removes stale ones. A lock keeps two builds apart."""
    import fcntl
    lock = open(os.path.join(paths.CACHE, "json.lock"), "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    d = json.load(open(path)) if os.path.exists(path) else {}
    if drop_prefix:
        d = {k: v for k, v in d.items() if not any(k == p or k.startswith(p + "_") for p in drop_prefix)}
    d.update(values)
    with open(path + ".tmp", "w") as f:
        json.dump(d, f, indent=1)
    os.replace(path + ".tmp", path)


def linear(h):
    """"#RRGGBB" to linear light."""
    s = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def thinned(g, card, step=2, wide=1.35):
    """Every step-th card, as one quad. card: vertices of one card, in rows of two from root to tip."""
    n = len(g.v) // card
    pick = np.arange(0, n, step)
    rows = (pick[:, None] * card + np.array([0, 1, card - 2, card - 1])).reshape(-1)
    v = g.v[rows].reshape(-1, 2, 3)
    v = v.mean(1, keepdims=True) + (v - v.mean(1, keepdims=True)) * wide
    s = card // 2 - 1
    first, last = g.uv[pick * s], g.uv[pick * s + s - 1]
    f = np.arange(len(pick))[:, None] * 4 + np.array([[0, 1, 3, 2]])
    return Geo(v.reshape(-1, 3), f, np.stack([first[:, 0], first[:, 1], last[:, 2], last[:, 3]], 1), {k: a[rows] for k, a in g.at.items()}, {k: a[pick * s] for k, a in g.fa.items()})


def assembled(parts, level=0, strands=None):
    """All parts of a level joined, with the reflections of mirrored ones. Face attributes: part, mir (a reflection), group (material)."""
    from .part import GROUPS
    out = []
    for i, p in enumerate(parts):
        if level >= p.drop or strands is not None and p.strands != strands:
            continue
        g = thinned(p.low, p.card) if level and p.strands else p.low.copy()
        g.at = {k: a for k, a in g.at.items() if k in ("W", "ao", "nrm")}
        g.fa = {k: a for k, a in g.fa.items() if k == "uvm"}
        g.set(part=i, mir=0, group=GROUPS.index(p.group))
        out.append(g)
        if p.mirror:
            m = g.mirrored()
            m.set(mir=1)
            out.append(m)
    return join(out)
