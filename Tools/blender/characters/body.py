"""Parametric human body on the shared topology. numpy only, blender axes (facing +Y, right at +x)."""
import os

import numpy as np

import face
import paths
import rig
from rig import J, JOINTS, NJ, Bind, frame, to_game

_cache = None


def data():
    global _cache
    if _cache is None:
        p = os.path.join(paths.CACHE, "body.npz")
        if not os.path.exists(p):
            raise SystemExit("run base_body.py first")
        z = np.load(p)
        _cache = {k: z[k] for k in z.files}
        _cache["bones"] = list(_cache["bones"])
        _cache["weights"] = _cache["weights"].astype(float)
        _cache["reg_name"] = list(_cache["reg_name"])
    return _cache


# Face sets of the scan, grouped into parts. Left and right follow the character.
PARTS = {"torso": [1], "waist": [19], "pelvis": [18], "head": [17, 22], "mouth_in": [7, 8], "eye_l": [2], "eye_r": [3], "ear_l": [4], "ear_r": [5],
         "upperarm_l": [21], "upperarm_r": [20], "forearm_l": [12], "forearm_r": [11], "hand_l": [9], "hand_r": [10],
         "thigh_l": [24], "thigh_r": [23], "calf_l": [15], "calf_r": [16]}
NAILS = {"l": {"thumb": 83, "index": 79, "middle": 75, "ring": 71, "pinky": 67}, "r": {"thumb": 87, "index": 91, "middle": 95, "ring": 99, "pinky": 103}}


def part_faces(*names):
    """Boolean mask over the faces of the body mesh. Also accepts hands_l, foot_l and so on, which include all their pieces."""
    d = data()
    fs, q, v = d["face_set"], d["quads"], d["male_scan"]
    c = v[q[:, :3]].mean(1)
    m = np.zeros(len(q), bool)
    for n in names:
        if n in PARTS:
            m |= np.isin(fs, PARTS[n])
        elif n.startswith("hands_"):
            m |= (fs >= 64) & (fs <= 103) & ((fs <= 83) if n.endswith("l") else (fs >= 84)) | (fs == (9 if n.endswith("l") else 10))
        elif n.startswith("foot_"):
            m |= (c[:, 2] < 0.085) & ((c[:, 0] < 0) if n.endswith("l") else (c[:, 0] > 0)) & ~np.isin(fs, [15, 16])
        else:
            raise KeyError(n)
    return m


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def bump(x, centre, width):
    return np.exp(-((np.asarray(x, float) - centre) / width) ** 2)


class Body:
    """verts [N,3]; joints: name to position for the modelling rig; bind(): the 44 joint bind pose."""

    def __init__(self, gender=0.0, stature=1.78, shoulders=0.0, chest=0.0, waist=0.0, belly=0.0, hips=0.0, glutes=0.0, arms=0.0, legs=0.0,
                 neck=0.0, bust=None, head=1.06, hands=1.05, feet=1.03, soften=0.35, look=None, lift=0.0):
        """gender 0 is the male scan and 1 the female one. The other shape values are metres of added size, negative for less.
        soften removes that share of the muscle relief, for people who are not bodybuilders. look: values for face.shape.
        lift: height of the bare soles above the floor, for skates and thick soles."""
        d = data()
        v = d["male"] * (1 - gender) + d["female"] * gender
        self.gender = gender
        self.W, self.bones, self.quads, self.uv = d["weights"], d["bones"], d["quads"], d["uv"]
        self.verts = v
        self._girth(shoulders, chest, waist, belly, hips, glutes, arms, legs, neck, bust, gender)
        if soften:
            self._soften(soften)
        self.verts = face.shape(self.verts, d, self.W, self.bones, **(look or {}))
        self._scale_part("head", head, "head", grow=0.55)
        for s in "lr":
            self._scale_part("hand", hands, "hand_" + s)
            self._scale_part("foot", feet, "foot_" + s)
        self.verts[:, 2] -= self.verts[:, 2].min()
        self.verts *= stature / (self.verts[:, 2].max())
        self.verts[:, 2] += lift
        self.stature = stature

    # weights helpers
    def w(self, *names):
        return sum(self.W[:, self.bones.index(n)] for n in names)

    def wprefix(self, prefix, side=None):
        return sum((self.W[:, i] for i, b in enumerate(self.bones) if b.startswith(prefix) and (side is None or b.endswith("_" + side))), np.zeros(len(self.verts)))

    @property
    def joints(self):
        d = data()
        return {n: (d["reg_weight"][i][:, None] * self.verts[d["reg_index"][i]]).sum(0) for i, n in enumerate(d["reg_name"])}

    def _radial(self, a, b):
        ab = b - a
        t = np.clip(((self.verts - a) @ ab) / (ab @ ab), 0, 1)
        r = self.verts - (a + t[:, None] * ab)
        return t, r, np.linalg.norm(r, axis=1)

    def _girth(self, shoulders, chest, waist, belly, hips, glutes, arms, legs, neck, bust, gender):
        j = self.joints
        for s, sg in (("l", -1), ("r", 1)):
            arm = self.w(f"upperarm_{s}", f"forearm_{s}", f"hand_{s}") + sum(self.wprefix(f, s) for f in ("thumb",) + rig.FINGERS)
            clav = self.w(f"clavicle_{s}") * smoothstep(0.03, 0.17, sg * self.verts[:, 0])
            self.verts[:, 0] += sg * shoulders * np.clip(arm + clav, 0, 1)
            j = self.joints
            for bone, end, amount in (("upperarm", "forearm", arms), ("forearm", "hand", arms * 0.7), ("thigh", "shin", legs), ("shin", "foot", legs * 0.6)):
                if amount:
                    t, r, l = self._radial(j[f"{bone}_{s}"], j[f"{end}_{s}"])
                    k = self.w(f"{bone}_{s}") * (0.35 + 0.65 * np.sin(np.pi * np.clip(t * 0.86 + 0.07, 0, 1)))
                    self.verts += (r / np.maximum(l, 1e-6)[:, None]) * (k * amount)[:, None]
        v = self.verts
        trunk = np.clip(self.w("hips", "spine1", "spine2", "chest") + 0.6 * (self.w("clavicle_l", "clavicle_r")) + 0.5 * self.w("thigh_l", "thigh_r"), 0, 1)
        axis = np.interp(v[:, 2], [j["hips"][2], j["spine2"][2], j["chest"][2], j["neck"][2]],
                         [j["hips"][1], j["spine2"][1] + 0.01, j["chest"][1] + 0.01, j["neck"][1]])
        off = np.stack([v[:, 0], v[:, 1] - axis], 1)
        n = off / np.maximum(np.linalg.norm(off, axis=1, keepdims=True), 1e-6)
        z = v[:, 2]
        zc, zw, zh = j["chest"][2] + 0.03, j["spine1"][2] + 0.05, j["hips"][2] - 0.02
        ring = chest * bump(z, zc, 0.12) + waist * bump(z, zw, 0.10) + hips * bump(z, zh, 0.10)
        add = n * (ring * trunk)[:, None]
        front = np.clip(n[:, 1], 0, 1) ** 1.3
        add[:, 1] += belly * front * bump(z, zw - 0.02, 0.10) * trunk * bump(v[:, 0], 0, 0.16)
        add[:, 0] += belly * 0.35 * n[:, 0] * bump(z, zw - 0.01, 0.09) * trunk
        back = np.clip(-n[:, 1], 0, 1)
        add[:, 1] -= glutes * back * bump(z, zh - 0.03, 0.08) * trunk
        v[:, 0] += add[:, 0]
        v[:, 1] += add[:, 1]
        if bust is not None and gender > 0:
            d = data()
            flat = d["male"] * 0.35 + d["female"] * 0.65
            for sg in (-1, 1):
                c = np.array([sg * 0.075, 0.12, 1.20])
                k = np.exp(-(((d["female"] - c) / [0.07, 0.07, 0.07]) ** 2).sum(1))
                v[:, 1] += bust * k
        if neck:
            t, r, l = self._radial(j["neck"], j["head"])
            self.verts += r / np.maximum(l, 1e-6)[:, None] * (self.w("neck") * neck)[:, None]

    def _soften(self, amount):
        """Laplacian smoothing of the trunk and limbs, leaving head, hands and feet alone."""
        d = data()
        if "ring" not in d:
            q = d["quads"]
            e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], np.where(q[:, [3]] >= 0, q[:, [2, 3]], q[:, [2, 0]]), np.where(q[:, [3]] >= 0, q[:, [3, 0]], q[:, [2, 0]])])
            e = np.unique(np.sort(e, 1), axis=0)
            d["ring"] = (np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]]))
        src, dst = d["ring"]
        deg = np.bincount(src, minlength=len(self.verts)).astype(float)
        keep = self.w("head") + self.w("hand_l", "hand_r", "foot_l", "foot_r", "toes_l", "toes_r") + self.wprefix("thumb") + sum(self.wprefix(f) for f in rig.FINGERS)
        k = np.clip(1 - 1.6 * keep, 0, 1) * 0.6
        v0 = self.verts.copy()
        v = v0.copy()
        for i in range(14):
            for step in (k, -k * 1.03):      # Taubin steps keep the volume
                avg = np.zeros_like(v)
                np.add.at(avg, src, v[dst])
                v = v + (avg / deg[:, None] - v) * step[:, None]
        self.verts = v0 + (v - v0) * amount

    def _scale_part(self, prefix, s, joint, grow=0.0):
        if s == 1:
            return
        c = self.joints[joint]
        side = joint[-1] if joint[-2:] in ("_l", "_r") else None
        if prefix == "hand":
            w = self.w("hand_" + side) + sum(self.wprefix(f, side) for f in ("thumb",) + rig.FINGERS)
        elif prefix == "foot":
            w = self.w("foot_" + side, "toes_" + side)
        else:
            w = self.w("head") + grow * 0.5 * self.w("neck")
        self.verts += (self.verts - c) * ((s - 1) * np.clip(w, 0, 1))[:, None]

    def nail_normal(self, side, finger):
        d = data()
        q = d["quads"][d["face_set"] == NAILS[side][finger]]
        q = np.where(q < 0, q[:, [2]], q)
        a, b = self.verts[q[:, 2]] - self.verts[q[:, 0]], self.verts[q[:, 3]] - self.verts[q[:, 1]]
        n = np.cross(a, b).sum(0)
        return n / np.linalg.norm(n)

    def landmarks(self):
        """Extra points that are not joints, in blender axes."""
        d = data()
        out = {}
        for side in "lr":
            f = part_faces("eye_" + side)
            pts = self.verts[np.unique(d["quads"][f])]
            a = np.concatenate([2 * pts, np.ones((len(pts), 1))], 1)
            x = np.linalg.lstsq(a, (pts ** 2).sum(1), rcond=None)[0]
            out["eye_" + side] = x[:3]
            out["eye_radius"] = float(np.sqrt(x[3] + x[:3] @ x[:3]))
            f = part_faces("ear_" + side)
            out["ear_" + side] = self.verts[np.unique(d["quads"][f])].mean(0)
        return out

    def bind(self, tail=None, ears=None):
        return bind_from(self.joints, self.landmarks(), {s: {f: self.nail_normal(s, f) for f in ("thumb",)} for s in "lr"}, tail, ears)

    def joint_weights(self):
        """Weights for the 44 joints from the modelling rig."""
        out = np.zeros((len(self.verts), NJ))
        for i, b in enumerate(self.bones):
            out[:, J[rig.MERGE.get(b, b)]] += self.W[:, i]
        d = data()
        if "jaw" not in d:
            d["jaw"], d["neck_share"] = face.jaw_weights(d)
        lost = out[:, J["neck"]] * (1 - d["neck_share"])      # the chin must not hang on to the neck when the head tilts back
        out[:, J["neck"]] -= lost
        out[:, J["head"]] += lost
        out[:, J["jaw"]] = out[:, J["head"]] * d["jaw"]
        out[:, J["head"]] -= out[:, J["jaw"]]
        return out / out.sum(1, keepdims=True)

    def point(self, name):
        """A face landmark by name. Side landmarks take _l or _r."""
        d = data()
        if name in face.MID:
            return self.verts[face.MID[name]]
        i = face.SIDE[name[:-2]]
        return self.verts[i if name.endswith("_r") else d["mirror"][i]]


def bind_from(j, marks, nails, tail=None, ears=None):
    """44 joint bind pose from the joints of the modelling rig (blender axes)."""
    g = {k: to_game(v) for k, v in j.items()}
    m = {k: to_game(v) for k, v in marks.items() if np.ndim(v)}
    pos, rot = np.zeros((NJ, 3)), np.tile(np.eye(3), (NJ, 1, 1))
    for n in ("hips", "spine1", "spine2", "chest", "neck", "head"):
        pos[J[n]] = g[n] * [0, 1, 1]
    ear = (m["ear_l"] + m["ear_r"]) / 2
    pos[J["jaw"]] = [0, ear[1] - 0.008, ear[2] - 0.016]
    for s in "lr":
        pos[J["ear_" + s]] = m["ear_" + s]
        for n in ("clavicle", "upperarm", "forearm", "hand", "thumb1", "thumb2", "index1", "index2", "thigh", "shin", "foot", "toes"):
            pos[J[f"{n}_{s}"]] = g[f"{n}_{s}"]
        pos[J[f"fingers1_{s}"]] = 0.4 * g[f"middle1_{s}"] + 0.35 * g[f"ring1_{s}"] + 0.25 * g[f"pinky1_{s}"]
        pos[J[f"fingers2_{s}"]] = 0.4 * g[f"middle2_{s}"] + 0.35 * g[f"ring2_{s}"] + 0.25 * g[f"pinky2_{s}"]
        end = 0.4 * g[f"middle3_{s}"] + 0.35 * g[f"ring3_{s}"] + 0.25 * g[f"pinky3_{s}"]
        P = {n: g[f"{n}_{s}"] for n in ("upperarm", "forearm", "hand", "thigh", "shin", "foot", "toes", "index1", "index2", "index3", "pinky1", "middle1", "thumb1", "thumb2", "thumb3")}
        up, fore = P["forearm"] - P["upperarm"], P["hand"] - P["forearm"]
        hinge = np.cross(up, fore)
        hinge /= np.linalg.norm(hinge)
        rot[J[f"upperarm_{s}"]] = frame(-up, x=hinge)
        hand_x = -np.cross(P["index1"] - P["hand"], P["pinky1"] - P["hand"])
        rot[J[f"hand_{s}"]] = H = frame(-(P["middle1"] - P["hand"]), x=hand_x)
        half = hinge / np.linalg.norm(hinge) + H[:, 0]
        rot[J[f"forearm_{s}"]] = frame(-fore, x=half)
        for a, b, c, tag in ((P["index1"], P["index2"], P["index3"], "index"), (pos[J[f"fingers1_{s}"]], pos[J[f"fingers2_{s}"]], end, "fingers")):
            rot[J[f"{tag}1_{s}"]] = frame(a - b, z=H[:, 2])
            rot[J[f"{tag}2_{s}"]] = frame(b - c, z=H[:, 2])
        nail = to_game(nails[s]["thumb"]) * (1 if s == "r" else -1)
        rot[J[f"thumb1_{s}"]] = frame(P["thumb1"] - P["thumb2"], x=nail)
        rot[J[f"thumb2_{s}"]] = frame(P["thumb2"] - P["thumb3"], x=nail)
        toe = P["toes"] - P["foot"]
        yaw = np.arctan2(toe[0], -toe[2])
        F = rig.q_mat(rig.q_axis([0, 1, 0], -yaw))
        K = rig.q_mat(rig.q_axis([0, 1, 0], -yaw * 0.6))
        rot[J[f"thigh_{s}"]] = frame(P["thigh"] - P["shin"], x=K[:, 0])
        rot[J[f"shin_{s}"]] = frame(P["shin"] - P["foot"], x=K[:, 0])
        rot[J[f"foot_{s}"]] = F
        rot[J[f"toes_{s}"]] = F
    h, c = pos[J["hips"]], pos[J["chest"]]
    k = h[1] / 0.905
    pts = tail if tail is not None else [h + np.array(o) * k for o in ((0, 0.0, 0.095), (0, -0.12, 0.125), (0, -0.25, 0.135), (0, -0.38, 0.14), (0, -0.51, 0.14))]
    for i in range(4):
        pos[J["tail1"] + i] = pts[i]
        rot[J["tail1"] + i] = frame(np.asarray(pts[i]) - np.asarray(pts[i + 1]), x=[1, 0, 0])
    if ears is not None:
        for s in "lr":
            pos[J["ear_" + s]], rot[J["ear_" + s]] = ears[s]
    # The grip sits in the palm, between the thumb and the middle of the fingers. Its frame is that of a held item: muzzle -Z, up +Y.
    H, w = rot[J["hand_r"]], pos[J["hand_r"]]
    palm = -H[:, 0]
    reach = np.linalg.norm(pos[J["fingers1_r"]] - w)
    pos[J["weapon_r"]] = w - H[:, 1] * reach * 0.86 + palm * 0.034 * k - H[:, 2] * 0.010 * k
    rot[J["weapon_r"]] = H @ GRIP
    pos[J["back"]] = [0, c[1] + 0.06 * k, c[2] + 0.115 * k]
    return Bind(pos, rot)


# Orientation of a held item in the canonical hand frame. The fist closes around the item's handle, which runs along the
# hand's Z axis (across the palm), and the muzzle points where the knuckles do when the wrist is straight. The handle of a
# pistol leans back by about 15 degrees.
def _grip():
    fwd = np.array([0, -np.cos(np.radians(12)), -np.sin(np.radians(12))])     # item -Z in hand axes: along the fingers, slightly towards the thumb
    up = np.array([0, 0, -1.0])                                               # item +Y: towards the thumb
    z = -fwd
    y = up - z * (up @ z)
    y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], -1)


GRIP = _grip()
