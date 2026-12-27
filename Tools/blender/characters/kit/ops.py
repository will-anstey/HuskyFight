"""Operations on Geo meshes that use Blender."""
import math

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .geo import Geo, join


def link(o):
    bpy.context.scene.collection.objects.link(o)
    return o


def drop(*objs):
    for o in objs:
        d = o.data
        bpy.data.objects.remove(o, do_unlink=True)
        if d is not None and d.users == 0:
            (bpy.data.meshes if isinstance(d, bpy.types.Mesh) else bpy.data.curves).remove(d)


def to_mesh(g, name="geo", uv=True, smooth=True, check=True):
    me = bpy.data.meshes.new(name)
    tri = g.f[:, 3] < 0
    n = np.where(tri, 3, 4)
    start = np.concatenate([[0], np.cumsum(n)[:-1]])
    keep = g.f >= 0
    me.vertices.add(len(g.v))
    me.vertices.foreach_set("co", g.v.astype(np.float32).ravel())
    me.loops.add(int(n.sum()))
    me.loops.foreach_set("vertex_index", g.f[keep].astype(np.int32))
    me.polygons.add(len(g.f))
    me.polygons.foreach_set("loop_start", start.astype(np.int32))
    me.polygons.foreach_set("use_smooth", np.full(len(g.f), smooth))
    if uv and g.uv is not None:
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", g.uv[keep].astype(np.float32).ravel())
    me.update(calc_edges=True)
    if check:
        me.validate(clean_customdata=False)
    return me


def to_object(g, name="geo", **k):
    return link(bpy.data.objects.new(name, to_mesh(g, name, **k)))


def read_mesh(me, uv=True):
    v = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", v)
    n = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_total", n)
    s = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_start", s)
    if n.max(initial=3) > 4:
        import bmesh
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
        m2 = bpy.data.meshes.new("tmp")
        bm.to_mesh(m2)
        bm.free()
        out = read_mesh(m2, uv)
        bpy.data.meshes.remove(m2)
        return out
    l = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", l)
    idx = s[:, None] + np.minimum(np.arange(4), n[:, None] - 1)
    f = l[idx].astype(np.int64)
    f[n == 3, 3] = -1
    uvs = None
    if uv and me.uv_layers:
        a = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers[0].data.foreach_get("uv", a)
        uvs = a.reshape(-1, 2)[idx].astype(float)
    return Geo(v.reshape(-1, 3), f, uvs)


def face_attribute(me, name, values):
    a = me.attributes.new(name, "INT", "FACE")
    a.data.foreach_set("value", np.asarray(values, np.int32))


def read_face_attribute(me, name):
    a = np.empty(len(me.polygons), np.int32)
    me.attributes[name].data.foreach_get("value", a)
    return a


def evaluated(o):
    dg = bpy.context.evaluated_depsgraph_get()
    e = o.evaluated_get(dg)
    return e.to_mesh()


def activate(o):
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    bpy.context.view_layer.objects.active = o


# ---- texture coordinates ----

def unwrap(g, metric=True, up=(0, 0, 1), align=True):
    """Unwraps along the borders of the face attribute "panel". Islands come out in metres with their v axis along up.
    Every chart is checked: where one method folds or squeezes it, the next one gets a try, and at last a flat projection."""
    if "panel" not in g.fa:
        g.fa["panel"] = np.zeros(len(g.f), int)
    best = score = None
    for method in ("ANGLE_BASED", "MINIMUM_STRETCH", "CONFORMAL", None):
        uv = _unwrap(g, method) if method else _flat(g)
        g.uv = uv
        if best is None:
            islands = uv_islands(g)
        if metric:
            for i in range(islands.max() + 1):
                scale_island(g, islands == i, np.asarray(up, float) if align else None)
        q = _faults(g, islands)
        if best is None:
            best, score = g.uv.copy(), q
        else:
            m = (q < score * 0.6)[islands]
            best[m] = g.uv[m]
            score = np.where(q < score * 0.6, q, score)
        if score.max() < 0.22:
            break
    if score.max() > 0.35:
        print("  WARNING chart faults", np.round(score[score > 0.35], 2), flush=True)
    g.uv = best
    return g


def _faults(g, islands):
    """Per chart: share that is folded over plus share that is squeezed or stretched by more than a factor of 2.5."""
    a2, a3 = uv_area(g.uv, g.f), g.area()
    n = islands.max() + 1
    tot = np.maximum(np.bincount(islands, a3, n), 1e-12)
    sign = np.where(np.bincount(islands, a2, n) < 0, -1, 1)[islands]
    ratio = np.abs(a2) / np.maximum(a3, 1e-12)
    bad = (a2 * sign < 0) | (ratio < 0.16) | (ratio > 6)
    return np.bincount(islands, a3 * bad, n) / tot


def _flat(g):
    """Seen from the average direction of each panel."""
    fn, area = g.face_normals()
    uv = np.zeros((len(g.f), 4, 2))
    comp = g.components(g.fa["panel"])
    c = g.v[np.where(g.f < 0, g.f[:, [2]], g.f)]
    for i in range(comp.max() + 1):
        m = comp == i
        n = (fn[m] * area[m][:, None]).sum(0)
        n /= max(np.linalg.norm(n), 1e-9)
        x = np.cross([0, 0, 1.0] if abs(n[2]) < 0.9 else [0, 1.0, 0], n)
        x /= np.linalg.norm(x)
        uv[m] = np.stack([c[m] @ x, c[m] @ np.cross(n, x)], -1)
    return uv


def _unwrap(g, method):
    o = to_object(g, "unwrap", uv=False)
    me = o.data
    e, ef, _ = g.edges()
    p = g.fa["panel"]
    seam = (ef[:, 1] >= 0) & (p[ef[:, 0]] != p[np.maximum(ef[:, 1], 0)])
    if "seam" in g.at:         # explicit cuts: both ends of the edge are marked
        s = g.at["seam"] > 0.5
        seam |= s[e[:, 0]] & s[e[:, 1]]
    key = {(int(a), int(b)): bool(s) for (a, b), s in zip(e, seam)}
    ev = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get("vertices", ev)
    ev = np.sort(ev.reshape(-1, 2), 1)
    me.edges.foreach_set("use_seam", np.array([key.get((int(a), int(b)), False) for a, b in ev]))
    me.uv_layers.new(name="UVMap")
    activate(o)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.unwrap(method=method, margin=0.0)
    bpy.ops.object.mode_set(mode="OBJECT")
    out = read_mesh(o.data)
    drop(o)
    return out.uv


def uv_islands(g):
    """Connected in texture space: neighbours share an edge with equal coordinates on both sides."""
    e, ef, ce = g.edges()
    n = np.where(g.tri_mask, 3, 4)
    ok = ef[:, 1] >= 0

    def corner(faces, vert):
        k = (g.f[faces] == vert[:, None]).argmax(1)
        return g.uv[faces, k]
    a, b = ef[ok, 0], ef[ok, 1]
    d = np.maximum(np.abs(corner(a, e[ok, 0]) - corner(b, e[ok, 0])).max(1), np.abs(corner(a, e[ok, 1]) - corner(b, e[ok, 1])).max(1))
    p = np.arange(len(g.f))
    a, b = a[d < 1e-6], b[d < 1e-6]
    while True:
        m = np.minimum(p[a], p[b])
        q = p.copy()
        np.minimum.at(q, a, m)
        np.minimum.at(q, b, m)
        q = q[q]
        if (q == p).all():
            break
        p = q
    return np.unique(p, return_inverse=True)[1].reshape(-1)


def uv_area(uv, f):
    q = np.where(f[:, 3:] < 0, 2, 3)[:, 0]
    d = uv[np.arange(len(uv)), q]
    a, b = uv[:, 2] - uv[:, 0], d - uv[:, 1]
    return (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2


def scale_island(g, mask, up=None):
    f = g.f[mask]
    uv = g.uv[mask]
    a2 = np.abs(uv_area(uv, f)).sum()
    a3 = g.area()[mask].sum()
    uv = uv * math.sqrt(a3 / max(a2, 1e-12))
    if up is not None:
        # Least-squares gradient of the height over the island gives the direction that is "up" on the panel.
        k = f >= 0
        p, h = uv[k], g.v[f[k]] @ up
        A = np.concatenate([p - p.mean(0), np.ones((len(p), 1))], 1)
        s = np.linalg.lstsq(A, h, rcond=None)[0][:2]
        if np.linalg.norm(s) > 0.15:
            d = s / np.linalg.norm(s)
            uv = uv @ np.array([[d[1], d[0]], [-d[0], d[1]]])
    k = f >= 0
    lo, hi = uv[k].min(0), uv[k].max(0)
    g.uv[mask] = uv - (lo + hi) / 2


# ---- reduction ----

def decimate(g, target, weight=None, factor=0.004, attributes=True):
    """Quadric edge collapse to about target triangles. weight per vertex 0..1: higher keeps more. UVs are carried along."""
    if g.tris <= target:
        return g.copy()
    o = to_object(g, "dec")
    for k, a in g.fa.items():
        if np.issubdtype(np.asarray(a).dtype, np.integer):
            face_attribute(o.data, "fa_" + k, a)
    m = o.modifiers.new("d", "DECIMATE")
    m.decimate_type = "COLLAPSE"
    m.use_collapse_triangulate = True
    if weight is not None:
        vg = o.vertex_groups.new(name="keep")
        w = np.clip(1 - np.asarray(weight, float), 0, 1)
        q = np.round(w * 32).astype(int)
        for u in np.unique(q):
            vg.add(np.nonzero(q == u)[0].tolist(), float(u) / 32, "REPLACE")
        m.vertex_group = "keep"
        m.vertex_group_factor = factor
    ratio = target / g.tris
    out = None
    for _ in range(5):
        m.ratio = min(1.0, ratio)
        me = evaluated(o)
        got = len(me.polygons)
        if abs(got - target) <= max(12, 0.02 * target) or _ == 4:
            out = read_mesh(me)
            for k, a in g.fa.items():
                if "fa_" + k in me.attributes:
                    out.fa[k] = read_face_attribute(me, "fa_" + k)
            break
        ratio *= target / max(got, 1)
    drop(o)
    out = close_small(out.clean(), 5)
    if not open_edges(g) and open_edges(out):
        out = fill_holes(out)
        if open_edges(out):
            print("  WARNING cracks after the reduction:", open_edges(out), "open edges", flush=True)
    if attributes:
        transfer(g, out)
    return out


def open_edges(g):
    return int((g.edges()[1][:, 1] < 0).sum())


def fill_holes(g):
    """Closes every hole of a mesh that should be closed, with well shaped triangles."""
    import bmesh
    o = to_object(g, "fill")
    for k, a in g.fa.items():
        if np.issubdtype(np.asarray(a).dtype, np.integer):
            face_attribute(o.data, "fa_" + k, a)
    bm = bmesh.new()
    bm.from_mesh(o.data)
    edges = [e for e in bm.edges if len(e.link_faces) == 1]
    faces = bmesh.ops.holes_fill(bm, edges=edges, sides=0)["faces"]
    faces = bmesh.ops.triangulate(bm, faces=faces, quad_method="BEAUTY", ngon_method="BEAUTY")["faces"]
    bmesh.ops.beautify_fill(bm, faces=faces, edges=[e for e in {e for f in faces for e in f.edges} if len(e.link_faces) == 2 and all(f in set(faces) for f in e.link_faces)])
    bm.to_mesh(o.data)
    bm.free()
    out = read_mesh(o.data)
    for k in g.fa:
        if "fa_" + k in o.data.attributes:
            out.fa[k] = read_face_attribute(o.data, "fa_" + k)
    for k, a in g.at.items():
        if len(a) == len(out.v):
            out.at[k] = a
    drop(o)
    return out


def close_small(g, most=8):
    """Fills tiny holes left by the reduction."""
    fill, uv = [], []
    for l in g.loops():
        if len(l) <= most:
            c = []
            for i in l:
                f, k = np.argwhere(g.f == i)[0]
                c.append(g.uv[f, k] if g.uv is not None else [0, 0])
            for k in range(1, len(l) - 1):
                t = [0, k + 1, k]
                fill.append([l[i] for i in t] + [-1])
                uv.append([c[i] for i in t] + [c[t[2]]])
    if not fill:
        return g
    n = len(fill)
    return Geo(g.v, np.concatenate([g.f, fill]), None if g.uv is None else np.concatenate([g.uv, uv]), g.at, {k: np.concatenate([a, np.repeat(a[-1:], n)]) for k, a in g.fa.items()})


# ---- charts that lie over themselves ----

def doubled(uv, f, islands, step=0.0008):
    """Share of every face that shares its texels with another face of the same chart."""
    out = np.zeros(len(f))
    tris = [(i, uv[i, [0, 1, 2]]) for i in range(len(f))] + [(i, uv[i, [0, 2, 3]]) for i in np.nonzero(f[:, 3] >= 0)[0]]
    spots, count = [], {}
    lo = np.stack([uv[islands == k][f[islands == k] >= 0].min(0) for k in range(islands.max() + 1)])
    size = np.ceil((np.stack([uv[islands == k][f[islands == k] >= 0].max(0) for k in range(islands.max() + 1)]) - lo) / step).astype(int) + 3
    grids = [np.zeros((h, w), np.int32) for w, h in size]
    for i, t in tris:
        k = islands[i]
        t = (t - lo[k]) / step
        (x0, y0), (x1, y1) = np.floor(t.min(0)).astype(int), np.ceil(t.max(0)).astype(int) + 1
        x, y = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        e = t[[1, 2, 0]] - t
        s = np.sign(e[0, 0] * e[1, 1] - e[0, 1] * e[1, 0])
        m = np.ones(x.shape, bool)
        for (ax, ay), (dx, dy) in zip(t, e):
            m &= (dx * (y - ay) - dy * (x - ax)) * s > 0.02 * max(abs(dx), abs(dy), 1e-9)
        j, i_ = np.nonzero(m)
        grids[k][j + y0, i_ + x0] += 1
        spots.append((i, k, j + y0, i_ + x0))
    n = np.zeros(len(f))
    for i, k, y, x in spots:
        out[i] += (grids[k][y, x] > 1).sum()
        n[i] += len(y)
    return out / np.maximum(n, 1)


def unfold(g, name="", least=0.12):
    """Faces that share texels with others get a chart of their own; otherwise one of the two shows the colours of the other. Returns the number of faces moved."""
    moved = 0
    for _ in range(4):
        isl = uv_islands(g)
        bad = doubled(g.uv, g.f, isl) > least
        if not bad.any():
            break
        turned = uv_area(g.uv, g.f) * np.where(np.bincount(isl, uv_area(g.uv, g.f)) < 0, -1, 1)[isl] < 0
        group = g.components(np.where(bad, 1 + 2 * isl + turned, 0))
        area = np.bincount(group, g.area())
        go = np.zeros(len(g.f), bool)
        for k in np.unique(isl[bad]):                      # the largest patch of each chart stays
            ids = np.unique(group[bad & (isl == k)])
            for i in ids[ids != ids[np.argmax(area[ids])]]:
                go |= group == i
        if not go.any():
            go = bad & turned
        if not go.any():
            break
        s = g.take(go)
        s.uv, s.at = None, {}
        s.fa = {"panel": np.unique(group[go], return_inverse=True)[1].reshape(-1)}
        unwrap(s)
        g.uv = g.uv.copy()
        g.uv[go] = s.uv + (np.nanmax(np.abs(g.uv)) + 1)     # away from the others, so that no two islands touch
        moved += int(go.sum())
    if moved:
        print(f"  {name}: {moved} faces lay over others in their chart and have their own now", flush=True)
    return moved


# ---- triangles on their backs ----

def iron(parts, least=0.2, rounds=6):
    """The reduction leaves a few triangles lying on their backs, which show as slits. Their edges are swapped with those of the neighbour."""
    from .native import BVH
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-20)
    for p in parts:
        g, h = p.low, p.high
        q = g.f[:, 3] >= 0
        if q.any() and hasattr(p, "group"):                                                      # a twisted quad folds over along the wrong diagonal
            n = lambda *k: unit(np.cross(g.v[g.f[q][:, k[1]]] - g.v[g.f[q][:, k[0]]], g.v[g.f[q][:, k[2]]] - g.v[g.f[q][:, k[0]]]) + 1e-15)
            one = ((n(0, 1, 2) * n(0, 2, 3)).sum(1) >= (n(1, 2, 3) * n(1, 3, 0)).sum(1) - 0.02)[:, None]
            i, t = np.concatenate([np.nonzero(~q)[0], np.nonzero(q)[0], np.nonzero(q)[0]]), np.zeros(((~q).sum(), 4), int) + [0, 1, 2, 3]
            c = np.concatenate([t, np.where(one, [0, 1, 2, 2], [1, 2, 3, 3]), np.where(one, [0, 2, 3, 3], [1, 3, 0, 0])])
            f = np.take_along_axis(g.f[i], c, 1)
            f[:, 3] = -1
            p.low = g = Geo(g.v, f, None if g.uv is None else np.take_along_axis(g.uv[i], c[..., None], 1), g.at, {k: a[i] for k, a in g.fa.items()})
        if h is None:
            continue
        t, hn = h.f.reshape(-1)[h.triangles()[0]], h.normals()
        tree = BVH(h.v, t)

        def facing(f):
            a = g.v[f]
            _, k, b = tree.nearest(a.mean(1).astype(np.float32))
            return (unit(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]) + 1e-15) * np.einsum("ijk,ij->ik", hn[t[k]], b)).sum(1)
        for _ in range(rounds):
            c = facing(g.f[:, :3])
            e, ef, ce = g.edges()
            known, busy, done = set(map(tuple, e.tolist())), set(), 0
            for i in np.argsort(c)[:(c < least).sum()]:
                best = (max(least, c[i] + 0.1), None)
                for k in range(3):
                    j = ef[ce[i, k]]
                    j = int(j[0] if j[1] == i else j[1])
                    if j < 0 or i in busy or j in busy:
                        continue
                    a, b, o = (int(g.f[i, (k + m) % 3]) for m in range(3))
                    s = [m for m in range(3) if g.f[j, m] not in (a, b)]
                    if len(s) != 1 or tuple(sorted((o, int(g.f[j, s[0]])))) in known:
                        continue
                    q, uv = int(g.f[j, s[0]]), None
                    if g.uv is not None:                                                       # not across a seam
                        A, B, O, Q = g.uv[i, k], g.uv[i, (k + 1) % 3], g.uv[i, (k + 2) % 3], g.uv[j, s[0]]
                        if max(np.abs(g.uv[j, (s[0] + 2) % 3] - A).max(), np.abs(g.uv[j, (s[0] + 1) % 3] - B).max()) > 1e-5:
                            continue
                        uv = [[A, Q, O, O], [Q, B, O, O]]
                    new = np.array([[a, q, o], [q, b, o]])
                    v = facing(new).min()
                    if v > best[0]:
                        best = (v, j, new, uv)
                if best[1] is not None:
                    _, j, new, uv = best
                    g.f[[i, j], :3] = new
                    if uv is not None:
                        g.uv[[i, j]] = uv
                    for x in g.fa.values():
                        x[i] = x[j]
                    busy |= {i, j}
                    done += 1
            if not done:
                break
    return parts


# ---- nearest surface ----

class Near:
    """Finds the closest point on a mesh and interpolates its vertex attributes there."""

    def __init__(self, g):
        self.g = g
        t, self.face = g.triangles()
        self.t = g.f.reshape(-1)[t]
        self.tree = BVHTree.FromPolygons(g.v.tolist(), self.t.tolist())

    def find(self, points):
        """(positions, normals, triangle, barycentric, distance)"""
        n = len(points)
        pos, nor, tri, dist = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n, int), np.zeros(n)
        for i, p in enumerate(np.asarray(points, float)):
            a, b, c, d = self.tree.find_nearest(Vector(p))
            pos[i], nor[i], tri[i], dist[i] = a, b, c, d
        return pos, nor, tri, self.bary(pos, tri), dist

    def bary(self, p, tri):
        a, b, c = (self.g.v[self.t[tri, k]] for k in range(3))
        u, v, w = b - a, c - a, p - a
        d00, d01, d11 = (u * u).sum(1), (u * v).sum(1), (v * v).sum(1)
        d20, d21 = (w * u).sum(1), (w * v).sum(1)
        den = np.maximum(d00 * d11 - d01 * d01, 1e-18)
        y, z = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
        out = np.clip(np.stack([1 - y - z, y, z], 1), 0, 1)
        return out / out.sum(1, keepdims=True)

    def attribute(self, a, tri, bary):
        a = np.asarray(a, float)
        t = self.t[tri]
        return (a[t] * bary.reshape(bary.shape + (1,) * (a.ndim - 1))).sum(1)

    def ray(self, points, directions, limit=10.0):
        """(hit, position, distance)"""
        hit, pos, dist = np.zeros(len(points), bool), np.array(points, float), np.full(len(points), np.inf)
        for i, (p, d) in enumerate(zip(points, directions)):
            a, _, _, l = self.tree.ray_cast(Vector(p), Vector(d), limit)
            if a is not None:
                hit[i], pos[i], dist[i] = True, a, l
        return hit, pos, dist


def transfer(src, dst, names=None, offset=None):
    """Copies vertex attributes from the nearest point of another mesh."""
    if not src.at:
        return dst
    near = Near(src)
    _, _, tri, b, _ = near.find(dst.v if offset is None else dst.v + offset)
    for k in names or src.at:
        dst.at[k] = near.attribute(src.at[k], tri, b)
    return dst


# ---- shaping ----

def bevelled(g, width=0.003, segments=2, angle=35, subdivide=0, profile=0.5):
    """High-poly version of a hard-edged mesh."""
    o = to_object(g, "bev")
    for k, a in g.fa.items():
        if np.issubdtype(np.asarray(a).dtype, np.integer):
            face_attribute(o.data, "fa_" + k, a)
    m = o.modifiers.new("b", "BEVEL")
    m.width, m.segments, m.limit_method, m.angle_limit, m.profile = width, segments, "ANGLE", math.radians(angle), profile
    m.use_clamp_overlap = True
    if subdivide:
        s = o.modifiers.new("s", "SUBSURF")
        s.levels = subdivide
    me = evaluated(o)
    out = read_mesh(me)
    for k in g.fa:
        if "fa_" + k in me.attributes:
            out.fa[k] = read_face_attribute(me, "fa_" + k)
    drop(o)
    transfer(g, out)
    return out


def voxel(parts, size=0.004, smooth=2):
    """Union of closed meshes as one skin."""
    g = join(parts) if isinstance(parts, (list, tuple)) else parts
    o = to_object(g, "vox", uv=False)
    m = o.modifiers.new("r", "REMESH")
    m.mode, m.voxel_size, m.use_smooth_shade = "VOXEL", size, True
    out = read_mesh(evaluated(o), uv=False)
    drop(o)
    if smooth:
        out.smooth(smooth, 0.5, keep_volume=True)
    return out


def drape(g, colliders, pin=None, frames=45, extra=0.06, bend=0.6, stiff=12.0, mass=0.25, quality=7, thickness=0.004, self_collision=False, gravity=1.0, damping=2.0,
          friction=8.0, pressure=0.0, rest=None, collision_quality=3):
    """Cloth simulation. extra: share of surplus fabric, which has to go into folds. pin: 0..1 per vertex.
    rest: optional positions that define the lengths of the fabric instead of the start shape."""
    sc = bpy.context.scene
    o = to_object(g, "cloth", uv=False)
    cols = []
    for c in colliders:
        co = to_object(c, "collider", uv=False)
        co.modifiers.new("c", "COLLISION")
        co.collision.thickness_outer = 0.002
        co.collision.thickness_inner = 0.02
        co.collision.cloth_friction = friction
        co.collision.use_culling = False
        cols.append(co)
    m = o.modifiers.new("cloth", "CLOTH")
    s = m.settings
    s.quality, s.mass, s.air_damping = quality, mass, 1.0
    s.tension_stiffness = s.compression_stiffness = stiff
    s.shear_stiffness = stiff * 0.35
    s.bending_model = "ANGULAR"
    s.bending_stiffness = bend
    s.tension_damping = s.compression_damping = s.shear_damping = damping
    s.bending_damping = 0.5
    s.shrink_min = -extra
    s.effector_weights.gravity = gravity
    if pressure:
        s.use_pressure, s.uniform_pressure_force = True, pressure
    if rest is not None:
        o.shape_key_add(name="Basis")
        k = o.shape_key_add(name="rest")
        k.data.foreach_set("co", np.asarray(rest, np.float32).ravel())
        s.rest_shape_key = k
    if pin is not None:
        vg = o.vertex_groups.new(name="pin")
        q = np.round(np.clip(pin, 0, 1) * 20).astype(int)
        for u in np.unique(q[q > 0]):
            vg.add(np.nonzero(q == u)[0].tolist(), float(u) / 20, "REPLACE")
        s.vertex_group_mass, s.pin_stiffness = "pin", 1.0
    cs = m.collision_settings
    cs.use_collision, cs.collision_quality, cs.distance_min = True, collision_quality, thickness
    cs.use_self_collision, cs.self_distance_min = self_collision, 0.003
    m.point_cache.frame_start, m.point_cache.frame_end = 1, frames
    sc.frame_start, sc.frame_end = 1, frames
    for i in range(1, frames + 1):
        sc.frame_set(i)
    me = evaluated(o)
    v = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", v)
    out = g.copy()
    out.v = v.reshape(-1, 3).astype(float)
    sc.frame_set(1)
    drop(o, *cols)
    if not np.isfinite(out.v).all():
        raise RuntimeError("cloth simulation exploded")
    return out


# ---- the scans at full resolution ----

_scans = None


def scan_detail(verts, gender):
    """The body at subdivision level 2 including the sculpted detail of the scans. Returns (Geo, cage face of every face)."""
    import paths
    global _scans
    names = ("GEO-body_male_realistic", "GEO-body_female_realistic")
    if _scans is None or any(n not in bpy.data.objects for n in names):
        with bpy.data.libraries.load(paths.BASE_BLEND) as (src, dst):
            dst.objects = list(names)
        _scans = True
        for n in names:
            o = bpy.data.objects[n]
            for a in list(o.data.shape_keys.key_blocks) if o.data.shape_keys else []:
                o.shape_key_remove(a)
            face_attribute(o.data, "cage", np.arange(len(o.data.polygons)))
    out, first = 0, None
    for n, w in zip(names, (1 - gender, gender)):
        w = float(np.clip(w, 0, 1))
        if w < 0.02:
            continue
        o = bpy.data.objects[n]
        link(o)
        o.data.vertices.foreach_set("co", np.asarray(verts, np.float32).ravel())
        o.data.update()
        for m in o.modifiers:
            m.show_viewport = m.type == "MULTIRES"
            if m.type == "MULTIRES":
                m.levels = 2
        bpy.context.view_layer.update()
        me = evaluated(o)
        g = read_mesh(me, uv=False)
        cage = read_face_attribute(me, "cage")
        # The scans number their edges differently, and with them the new vertices. Without the detail both surfaces are the same, so there every vertex finds its twin by its place.
        for m in o.modifiers:
            m.show_viewport = False
        m = o.modifiers.new("plain", "SUBSURF")
        m.levels = 2
        bpy.context.view_layer.update()
        plain = read_mesh(evaluated(o), uv=False).v.copy()
        o.modifiers.remove(m)
        if first is None:
            first, out = (g, cage, plain), w * g.v
        else:
            from mathutils.kdtree import KDTree
            tree = KDTree(len(plain))
            for i, p in enumerate(plain):
                tree.insert(p, i)
            tree.balance()
            hit = [tree.find(p) for p in first[2]]
            order, far = np.array([h[1] for h in hit]), max(h[2] for h in hit)
            if far > 1e-4 or len(np.unique(order)) != len(order):
                raise RuntimeError(f"the two scans do not match: {far * 1000:.2f} mm, {len(order) - len(np.unique(order))} vertices twice")
            out = out + w * g.v[order]
        bpy.context.scene.collection.objects.unlink(o)
    g, cage, _ = first
    g.v = out
    return g, cage
