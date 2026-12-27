"""Fur: which way the hair lies, clumps in the sculpted surface, and tufts that stand off it."""
import numpy as np

from .geo import Geo, grid
from .paint import lic


def lay(g, flow, amount, freq=42.0, length=0.075, seed=1):
    """Stores the direction of the hair and models clumps. flow: function of the points, amount: metres per vertex."""
    f = np.asarray(flow(g.v), float)
    n = g.normals()
    t = f - n * (f * n).sum(1, keepdims=True)
    t /= np.maximum(np.linalg.norm(t, axis=1), 1e-6)[:, None]
    k = lic(g.v, t, freq, length, seed, 9)
    g.v = g.v + n * (k * np.asarray(amount))[:, None]
    g.at["flow"] = f / np.maximum(np.linalg.norm(f, axis=1), 1e-6)[:, None]
    return g


def tufts(g, flow, where, count, length, width, tone, lift=0.42, seed=0, segments=2, curl=0.25):
    """Cards along the hair. where: probability per vertex, tone: column of the tuft sheet per point. Returns a Geo without weights."""
    rng = np.random.default_rng(seed)
    t, face = g.triangles()
    tri = g.f.reshape(-1)[t]
    a = np.linalg.norm(np.cross(g.v[tri[:, 1]] - g.v[tri[:, 0]], g.v[tri[:, 2]] - g.v[tri[:, 0]]), axis=1) * np.asarray(where)[tri].mean(1)
    pick = rng.choice(len(tri), count * 5, p=a / a.sum())
    b = rng.dirichlet([1, 1, 1], len(pick))
    p = np.einsum("ij,ijk->ik", b, g.v[tri[pick]])
    n = np.einsum("ij,ijk->ik", b, g.normals()[tri[pick]])
    keep, chosen = [], np.zeros((0, 3))                  # evenly spread: the best of several candidates
    order = np.arange(len(p))
    gap = np.sqrt(a.sum() / 2 / count) * 0.75
    for i in order:
        if len(keep) >= count:
            break
        if not len(chosen) or np.min(((chosen - p[i]) ** 2).sum(1)) > gap ** 2:
            keep.append(i)
            chosen = np.concatenate([chosen, p[i:i + 1]])
    p, n = p[keep], n[keep] / np.maximum(np.linalg.norm(n[keep], axis=1), 1e-9)[:, None]
    f = np.asarray(flow(p), float)
    f -= n * (f * n).sum(1, keepdims=True)
    f /= np.maximum(np.linalg.norm(f, axis=1), 1e-6)[:, None]
    k = len(p)
    l = np.broadcast_to(np.asarray(length(p) if callable(length) else length, float), (k,)) * (0.8 + 0.4 * rng.random(k))
    w = np.broadcast_to(np.asarray(width(p) if callable(width) else width, float), (k,)) * (0.85 + 0.3 * rng.random(k))
    side = np.cross(f, n)
    ang = rng.normal(0, 0.18, k)
    f = f * np.cos(ang)[:, None] + side * np.sin(ang)[:, None]
    side = np.cross(f, n)
    up = lift * (0.75 + 0.5 * rng.random(k))
    d = f * np.cos(up)[:, None] + n * np.sin(up)[:, None]
    rows, nor = [], []
    pos = p - n * 0.004 - d * (l * 0.16)[:, None]
    for s in range(segments + 1):
        x = s / segments
        dd = f * np.cos(up * (1 - curl * 2 * x))[:, None] + n * np.sin(up * (1 - curl * 2 * x))[:, None]
        if s:
            pos = pos + dd * (l / segments)[:, None]
        rows += [pos - side * (w / 2)[:, None], pos + side * (w / 2)[:, None]]
        nor += [n, n]
    v = np.stack(rows, 1).reshape(-1, 3)
    c = 2 * (segments + 1)
    f0 = np.concatenate([np.array([[2 * s, 2 * s + 1, 2 * s + 3, 2 * s + 2]]) for s in range(segments)])
    faces = (f0[None] + np.arange(k)[:, None, None] * c).reshape(-1, 4)
    col = np.asarray(tone(p + f * (l * 0.55)[:, None]), int)          # the colour of the coat where the tuft lies
    flip = rng.random(k) < 0.5
    x0, x1 = (col + np.where(flip, 0.97, 0.03)) / 4, (col + np.where(flip, 0.03, 0.97)) / 4
    U = np.stack([np.stack([np.where(q % 2 == 0, x0, x1), np.full(k, 0.02 + 0.95 * (q // 2) / segments)], 1) for q in range(c)], 1).reshape(-1, 2)
    out = Geo(v, faces, U[faces])
    out.at["nrm"] = np.stack(nor, 1).reshape(-1, 3)
    out.fa["panel"] = np.zeros(len(faces), int)
    return out
