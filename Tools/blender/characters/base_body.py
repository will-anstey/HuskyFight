"""Prepares the two scanned base bodies: common axes, joints, skin weights and a relaxed A-pose.

Blender --background --factory-startup --python Tools/blender/characters/base_body.py
Writes cache/body.npz. Both bodies share one topology, so everything here is stored once per vertex.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import numpy as np

import paths
import rig
from rig import q_axis, q_mat, q_rot

# Joint centres on the male scan in its own axes (left side at +x, facing -y), read from the edge loops of the mesh.
CENTRE = {"hips": (0, 0.008, 0.905), "spine1": (0, 0.012, 0.985), "spine2": (0, 0.020, 1.105), "chest": (0, 0.032, 1.225),
          "neck": (0, 0.010, 1.412), "head": (0, -0.022, 1.515), "head_end": (0, -0.03, 1.68)}
LEFT = {"clavicle": (0.022, -0.040, 1.377), "upperarm": (0.177, 0.012, 1.345), "forearm": (0.2955, 0.003, 1.087),
        "hand": (0.3768, -0.066, 0.876),
        "thumb1": (0.370, -0.088, 0.866), "thumb2": (0.3673, -0.1341, 0.8413), "thumb3": (0.3697, -0.1581, 0.8175), "thumb_end": (0.369, -0.178, 0.809),
        "index1": (0.4059, -0.1212, 0.8159), "index2": (0.4194, -0.1476, 0.7833), "index3": (0.4200, -0.1605, 0.7598), "index_end": (0.4175, -0.1720, 0.7430),
        "middle1": (0.4135, -0.1035, 0.8103), "middle2": (0.4296, -0.1235, 0.7688), "middle3": (0.4322, -0.1362, 0.7394), "middle_end": (0.4320, -0.1480, 0.7190),
        "ring1": (0.4125, -0.0830, 0.8046), "ring2": (0.4302, -0.0983, 0.7593), "ring3": (0.4279, -0.1063, 0.7332), "ring_end": (0.4270, -0.1140, 0.7130),
        "pinky1": (0.4043, -0.0679, 0.8025), "pinky2": (0.4213, -0.0631, 0.7579), "pinky3": (0.4236, -0.0626, 0.7395), "pinky_end": (0.4260, -0.0620, 0.7215),
        "thigh": (0.092, 0.006, 0.872), "shin": (0.1365, 0.012, 0.465), "foot": (0.165, 0.045, 0.078), "toes": (0.222, -0.050, 0.016),
        "toes_end": (0.248, -0.120, 0.012)}
CHAIN = {"hips": "spine1", "spine1": "spine2", "spine2": "chest", "chest": "neck", "neck": "head", "head": "head_end",
         "clavicle": "upperarm", "upperarm": "forearm", "forearm": "hand", "hand": "middle1", "thigh": "shin", "shin": "foot", "foot": "toes", "toes": "toes_end"}
for _f in ("thumb",) + rig.FINGERS:
    CHAIN.update({f"{_f}1": f"{_f}2", f"{_f}2": f"{_f}3", f"{_f}3": f"{_f}_end"})
EXT_PARENT = {"hips": None, "spine1": "hips", "spine2": "spine1", "chest": "spine2", "neck": "chest", "head": "neck", "clavicle": "chest",
              "upperarm": "clavicle", "forearm": "upperarm", "hand": "forearm", "thigh": "hips", "shin": "thigh", "foot": "shin", "toes": "foot"}
for _f in ("thumb",) + rig.FINGERS:
    EXT_PARENT.update({f"{_f}1": "hand", f"{_f}2": f"{_f}1", f"{_f}3": f"{_f}2"})


def turned(p):
    """From the scan's axes to ours: facing +Y, the character's left at -x."""
    p = np.asarray(p, float)
    return p * np.array([-1, -1, 1.0])


def named_joints():
    out = {k: turned(v) for k, v in CENTRE.items()}
    for k, v in LEFT.items():
        out[k + "_l"] = turned(v)
        out[k + "_r"] = turned(v) * np.array([-1, 1, 1.0])
    return out


def ext_parent(n):
    if n in EXT_PARENT:
        return EXT_PARENT[n]
    b, s = n[:-2], n[-2:]
    p = EXT_PARENT[b]
    return p if p in CENTRE else p + s


def tail_of(n):
    return CHAIN[n] if n in CHAIN else CHAIN[n[:-2]] + n[-2:]


BONES = [n for n in CENTRE if not n.endswith("_end")] + [n + s for s in ("_l", "_r") for n in LEFT if not n.endswith("_end")]


def verts(me):
    a = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", a)
    return a.reshape(-1, 3).astype(float)


def regressor(points, target, count):
    """Weights over the nearest vertices whose weighted mean is the target. They keep working when the shape changes."""
    d = np.linalg.norm(points - target, axis=1)
    near = np.argsort(d)[:count]
    a = np.concatenate([(points[near] - target).T * 20, np.ones((1, count))])
    w = np.linalg.pinv(a) @ np.array([0, 0, 0, 1.0])
    return near, w


def heat_weights(points, faces, joints):
    me = bpy.data.meshes.new("cage")
    me.from_pydata(points.tolist(), [], faces)
    body = bpy.data.objects.new("cage", me)
    arm = bpy.data.objects.new("rig", bpy.data.armatures.new("rig"))
    for o in (body, arm):
        bpy.context.scene.collection.objects.link(o)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    for n in BONES:
        b = arm.data.edit_bones.new(n)
        b.head, b.tail = joints[n], joints[tail_of(n)]
    for n in BONES:
        if ext_parent(n):
            arm.data.edit_bones[n].parent = arm.data.edit_bones[ext_parent(n)]
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    body.select_set(True)
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    w = np.zeros((len(points), len(BONES)))
    col = {g.index: BONES.index(g.name) for g in body.vertex_groups if g.name in BONES}
    for v in me.vertices:
        for g in v.groups:
            if g.group in col:
                w[v.index, col[g.group]] = g.weight
    return w


def neighbours(n, faces):
    from collections import defaultdict
    nb = defaultdict(set)
    for f in faces:
        for i in range(len(f)):
            a, b = f[i], f[(i + 1) % len(f)]
            nb[a].add(b)
            nb[b].add(a)
    src = np.concatenate([[v] * len(nb[v]) for v in range(n)]).astype(int)
    dst = np.concatenate([list(nb[v]) for v in range(n)]).astype(int)
    return src, dst, np.bincount(src, minlength=n).astype(float)


def smooth(values, ring, rounds, amount=0.5, mask=None):
    src, dst, deg = ring
    for _ in range(rounds):
        avg = np.zeros_like(values)
        np.add.at(avg, src, values[dst])
        avg /= deg[:, None]
        k = amount if mask is None else amount * mask[:, None]
        values = values + (avg - values) * k
    return values


def pose(points, weights, joints, turns):
    """Linear blend skinning on the modelling rig. turns: bone name to a world-space rotation about its own joint."""
    rot, pos = {}, {}
    for n in BONES:
        p = ext_parent(n)
        q = turns.get(n, np.array([0, 0, 0, 1.0]))
        if p is None:
            rot[n], pos[n] = q, joints[n]
        else:
            rot[n] = rig.q_mul(q, rot[p])
            pos[n] = pos[p] + q_rot(rot[p], joints[n] - joints[p])
    out = np.zeros_like(points)
    for k, n in enumerate(BONES):
        out += weights[:, k, None] * (pos[n] + (points - joints[n]) @ q_mat(rot[n]).T)
    ends = {n: pos[n] for n in BONES}
    for n in BONES:
        t = tail_of(n)
        if t.split("_")[-1] == "end" or t.endswith("_end_l") or t.endswith("_end_r"):
            ends[t] = pos[n] + q_rot(rot[n], joints[t] - joints[n])
    return out, ends


def relax_turns(j):
    """Raises the arms to 45 degrees and brings the spread fingers together."""
    out = {}
    fwd = np.array([0, 1.0, 0])
    for s, sg in (("_l", -1), ("_r", 1)):
        # A rotation about +Y (forward) by a negative angle lifts the right arm, which is at +x.
        out["clavicle" + s] = q_axis(fwd, np.radians(-3 * sg))
        out["upperarm" + s] = q_axis(fwd, np.radians(-15 * sg))
        palm = np.cross(j["index1" + s] - j["hand" + s], j["pinky1" + s] - j["hand" + s])
        palm /= np.linalg.norm(palm)
        lift = rig.q_mul(out["upperarm" + s], out["clavicle" + s])
        base = j["middle2" + s] - j["middle1" + s]
        base = base - palm * np.dot(base, palm)
        for f, want in (("index", 2.0), ("middle", 0.0), ("ring", -2.0), ("pinky", -5.0)):
            d = j[f + "2" + s] - j[f + "1" + s]
            d = d - palm * np.dot(d, palm)
            ang = np.degrees(np.arctan2(np.dot(np.cross(base, d), palm), np.dot(base, d)))
            side = np.sign(np.degrees(np.arctan2(np.dot(np.cross(base, j["index2" + s] - j["index1" + s]), palm), 1)))
            out[f + "1" + s] = q_axis(q_rot(lift, palm), np.radians(want * side - ang))
    return out


def main():
    bpy.ops.wm.open_mainfile(filepath=paths.BASE_BLEND, load_ui=False)
    male, female = bpy.data.objects["GEO-body_male_realistic"], bpy.data.objects["GEO-body_female_realistic"]
    faces = [tuple(p.vertices) for p in male.data.polygons]
    fset = np.empty(len(faces), np.int32)
    male.data.attributes[".sculpt_face_set"].data.foreach_get("value", fset)
    uv = np.empty(len(male.data.loops) * 2, np.float32)
    male.data.uv_layers[0].data.foreach_get("uv", uv)
    vm, vf = turned(verts(male.data)), turned(verts(female.data))
    eyes = {}
    for key, o, n in (("m", male, "GEO-body_male_realistic.eye.L"), ("f", female, "GEO-body_female_realistic.eye.L")):
        e = bpy.data.objects[n]
        c = np.array([e.matrix_world @ v.co for v in e.data.vertices]) - np.array(o.matrix_world.translation)
        eyes[key] = turned((c.min(0) + c.max(0)) / 2)
        print("eye", key, eyes[key].round(4), "radius", ((c.max(0) - c.min(0)) / 2).round(4))
    jm = named_joints()
    ring = neighbours(len(vm), faces)
    w = heat_weights(vm, faces, jm)
    total = w.sum(1)
    print("vertices without weights:", (total < 1e-3).sum())
    lost = total < 1e-3
    w[lost] = 0
    w[lost, BONES.index("head")] = 1
    w = w / w.sum(1, keepdims=True)
    # Heat weights are left/right symmetric only as far as the mesh is; average the two sides.
    from mathutils import kdtree
    kd = kdtree.KDTree(len(vm))
    for i, v in enumerate(vm):
        kd.insert(v, i)
    kd.balance()
    mirror = np.array([kd.find((-v[0], v[1], v[2]))[1] for v in vm])
    swap = [BONES.index(n[:-2] + ("_r" if n.endswith("_l") else "_l")) if n[-2:] in ("_l", "_r") else k for k, n in enumerate(BONES)]
    w = (w + w[mirror][:, swap]) / 2
    regs = {}
    for n, p in jm.items():
        count = 24 if any(n.startswith(f) for f in ("thumb",) + rig.FINGERS) else 90
        regs[n] = regressor(vm, p, count)
    jf = {n: (regs[n][1][:, None] * vf[regs[n][0]]).sum(0) for n in jm}
    for n in ("hips", "head", "upperarm_l", "forearm_l", "hand_l", "thigh_l", "shin_l", "foot_l", "toes_l", "index2_l"):
        print(f"{n:12s} male {jm[n].round(3)} female {jf[n].round(3)}")
    pm, jpm = pose(vm, w, jm, relax_turns(jm))
    pf, jpf = pose(vf, w, jf, relax_turns(jf))
    np.savez(os.path.join(paths.CACHE, "body.npz"), male=pm, female=pf, male_scan=vm, female_scan=vf,
             quads=np.array([list(f) + [-1] * (4 - len(f)) for f in faces], np.int32), face_set=fset, uv=uv.reshape(-1, 2),
             weights=w.astype(np.float32), bones=np.array(BONES), mirror=mirror,
             reg_name=np.array(list(jm)), reg_index=np.array([np.pad(regs[n][0], (0, 90 - len(regs[n][0]))) for n in jm]),
             reg_weight=np.array([np.pad(regs[n][1], (0, 90 - len(regs[n][1]))) for n in jm]),
             eye_m=eyes["m"], eye_f=eyes["f"])
    # Check that the regressors still find the joints after posing.
    err = {n: np.linalg.norm((regs[n][1][:, None] * pm[regs[n][0]]).sum(0) - jpm[n]) for n in jpm}
    print("regressor drift after posing, worst (m):", sorted(((round(float(e), 4), n) for n, e in err.items()), reverse=True)[:6])


if __name__ == "__main__":
    main()
