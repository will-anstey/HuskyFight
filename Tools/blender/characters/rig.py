"""Skeleton shared by every character: joint order, canonical frames, kinematics. numpy only.

Two coordinate systems are used and both are right-handed:
  game    +X right of the character, +Y up, -Z forward (what the engine and the clips use)
  blender +X right of the character, +Z up, +Y forward (what the modelling scripts use)

Canonical frames. The zero pose is "standing at attention": arms hang straight down with the palms on the
thighs, legs straight, feet pointing ahead, tail hanging down. In that pose every joint frame is aligned with
the game axes, so identity local rotations everywhere give exactly that pose. This makes clips easy to write:
  +X rotation swings a hanging limb forwards (hip and elbow flexion are +X, knee flexion is -X)
  a spine joint leans forwards with -X
  Z and Y rotations mirror between left and right
A skin is modelled in whatever pose suits it (an A-pose). Its own bind orientation of each joint is measured
from its geometry and stored in inverse_bind, so the same clip gives the same pose on every body.
"""
import numpy as np

JOINTS = ("root hips spine1 spine2 chest neck head jaw ear_l ear_r clavicle_l upperarm_l forearm_l hand_l thumb1_l thumb2_l "
          "index1_l index2_l fingers1_l fingers2_l clavicle_r upperarm_r forearm_r hand_r thumb1_r thumb2_r index1_r index2_r "
          "fingers1_r fingers2_r thigh_l shin_l foot_l toes_l thigh_r shin_r foot_r toes_r tail1 tail2 tail3 tail4 weapon_r back").split()
J = {n: i for i, n in enumerate(JOINTS)}
NJ = len(JOINTS)
_PARENT = {"root": None, "hips": "root", "spine1": "hips", "spine2": "spine1", "chest": "spine2", "neck": "chest", "head": "neck",
           "jaw": "head", "ear_l": "head", "ear_r": "head", "tail1": "hips", "tail2": "tail1", "tail3": "tail2", "tail4": "tail3",
           "weapon_r": "hand_r", "back": "chest"}
for _s in "lr":
    _PARENT.update({f"clavicle_{_s}": "chest", f"upperarm_{_s}": f"clavicle_{_s}", f"forearm_{_s}": f"upperarm_{_s}",
                    f"hand_{_s}": f"forearm_{_s}", f"thumb1_{_s}": f"hand_{_s}", f"thumb2_{_s}": f"thumb1_{_s}",
                    f"index1_{_s}": f"hand_{_s}", f"index2_{_s}": f"index1_{_s}", f"fingers1_{_s}": f"hand_{_s}",
                    f"fingers2_{_s}": f"fingers1_{_s}", f"thigh_{_s}": "hips", f"shin_{_s}": f"thigh_{_s}",
                    f"foot_{_s}": f"shin_{_s}", f"toes_{_s}": f"foot_{_s}"})
PARENT = np.array([-1 if _PARENT[n] is None else J[_PARENT[n]] for n in JOINTS])
assert all(PARENT[i] < i for i in range(NJ))

# The modelling rig splits the fingers; these are merged into the 44 joints on export.
FINGERS = ("index", "middle", "ring", "pinky")
MERGE = {}
for _s in "lr":
    MERGE.update({f"thumb3_{_s}": f"thumb2_{_s}", f"index3_{_s}": f"index2_{_s}"})
    for _f in ("middle", "ring", "pinky"):
        MERGE.update({f"{_f}1_{_s}": f"fingers1_{_s}", f"{_f}2_{_s}": f"fingers2_{_s}", f"{_f}3_{_s}": f"fingers2_{_s}"})

B2G = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)     # blender vector to game vector (matrix acts on columns)


def to_game(p):
    p = np.asarray(p, float)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1)


def to_blender(p):
    p = np.asarray(p, float)
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1)


# ---- quaternions, stored x y z w like the animation files ----

def q_axis(axis, angle):
    axis = np.asarray(axis, float)
    axis = axis / np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1e-12)
    a = np.asarray(angle, float)[..., None] * 0.5
    return np.concatenate([axis * np.sin(a), np.cos(a) * np.ones_like(axis[..., :1])], -1)


def q_mul(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def q_conj(q):
    return np.asarray(q, float) * np.array([-1, -1, -1, 1.0])


def q_norm(q):
    q = np.asarray(q, float)
    return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)


def q_rot(q, v):
    q, v = np.asarray(q, float), np.asarray(v, float)
    u, w = q[..., :3], q[..., 3:]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def q_mat(q):
    q = q_norm(q)
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def mat_q(m):
    """Rotation matrices [..., 3, 3] to quaternions."""
    m = np.asarray(m, float)
    t = np.stack([1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2], 1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2],
                  1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2], 1 + m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]], -1)
    k = np.argmax(t, -1)
    a, b, c = m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]
    d, e, f = m[..., 0, 1] + m[..., 1, 0], m[..., 0, 2] + m[..., 2, 0], m[..., 1, 2] + m[..., 2, 1]
    opts = np.stack([np.stack([t[..., 0], d, e, a], -1), np.stack([d, t[..., 1], f, b], -1),
                     np.stack([e, f, t[..., 2], c], -1), np.stack([a, b, c, t[..., 3]], -1)], -2)
    q = np.take_along_axis(opts, k[..., None, None].repeat(4, -1), -2)[..., 0, :]
    return q_norm(q)


def q_slerp(a, b, t):
    a, b = q_norm(a), q_norm(b)
    t = np.asarray(t, float)[..., None]
    d = np.sum(a * b, -1, keepdims=True)
    b = np.where(d < 0, -b, b)
    d = np.clip(np.abs(d), 0, 1)
    th = np.arccos(d)
    s = np.sin(th)
    small = s < 1e-5
    s = np.where(small, 1, s)
    r = np.where(small, a + (b - a) * t, (a * np.sin((1 - t) * th) + b * np.sin(t * th)) / s)
    return q_norm(r)


def q_between(a, b):
    """Shortest rotation that takes direction a to direction b."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    d = float(np.dot(a, b))
    if d < -0.999999:
        o = np.cross(a, [1, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1, 0])
        return q_axis(o, np.pi)
    return q_norm(np.append(np.cross(a, b), 1 + d))


def rx(deg):
    return q_axis([1, 0, 0], np.radians(deg))


def ry(deg):
    return q_axis([0, 1, 0], np.radians(deg))


def rz(deg):
    return q_axis([0, 0, 1], np.radians(deg))


# ---- kinematics ----

def fk(quats, translations, hips=None, parent=PARENT):
    """World rotations and positions from local rotations [..., J, 4] and joint offsets [J, 3]. hips replaces the hips offset."""
    quats = np.asarray(quats, float)
    lead = quats.shape[:-2]
    n = quats.shape[-2]
    wr, wp = np.zeros(lead + (n, 4)), np.zeros(lead + (n, 3))
    for i in range(n):
        t = np.broadcast_to(np.asarray(translations[i], float), lead + (3,))
        if hips is not None and i == 1:
            t = np.asarray(hips, float)
        p = parent[i]
        if p < 0:
            wr[..., i, :], wp[..., i, :] = quats[..., i, :], t
        else:
            wr[..., i, :] = q_mul(wr[..., p, :], quats[..., i, :])
            wp[..., i, :] = wp[..., p, :] + q_rot(wr[..., p, :], t)
    return wr, wp


def matrices(wr, wp):
    m = np.zeros(wr.shape[:-1] + (4, 4))
    m[..., :3, :3] = q_mat(wr)
    m[..., :3, 3] = wp
    m[..., 3, 3] = 1
    return m


def frame(y, z=None, x=None):
    """Orthonormal axes as matrix columns from an exact Y axis and a hint for Z or X."""
    y = np.asarray(y, float) / np.linalg.norm(y)
    if x is not None:
        x = np.asarray(x, float) - np.dot(x, y) * y
        x /= np.linalg.norm(x)
        return np.stack([x, y, np.cross(x, y)], -1)
    z = np.asarray(z, float) - np.dot(z, y) * y
    z /= np.linalg.norm(z)
    return np.stack([np.cross(y, z), y, z], -1)


class Bind:
    """Bind pose of one skin, in game axes. pos: joint positions, rot: 3x3 world orientation of each canonical frame."""

    def __init__(self, pos, rot):
        self.pos = np.asarray(pos, float)
        self.rot = np.asarray(rot, float)
        self.translations = np.zeros((NJ, 3))
        self.local = np.zeros((NJ, 4))
        for i in range(NJ):
            p = PARENT[i]
            if p < 0:
                self.translations[i], self.local[i] = self.pos[i], mat_q(self.rot[i])
            else:
                self.translations[i] = self.rot[p].T @ (self.pos[i] - self.pos[p])
                self.local[i] = mat_q(self.rot[p].T @ self.rot[i])
        self.hips_height = float(self.pos[J["hips"]][1])

    def inverse_bind(self):
        m = np.zeros((NJ, 4, 4))
        r = np.swapaxes(self.rot, 1, 2)
        m[:, :3, :3] = r
        m[:, :3, 3] = -np.einsum("nij,nj->ni", r, self.pos)
        m[:, 3, 3] = 1
        return m


def skin(bind, quats, hips, vertices, joints, weights):
    """Poses game-space vertices with linear blend skinning, exactly like the renderer. hips is an absolute translation."""
    wr, wp = fk(quats, bind.translations, hips)
    m = matrices(wr, wp) @ bind.inverse_bind()
    v = np.concatenate([vertices, np.ones((len(vertices), 1))], 1)
    out = np.zeros((len(vertices), 3))
    for k in range(joints.shape[1]):
        out += weights[:, k, None] * np.einsum("nij,nj->ni", m[joints[:, k]][:, :3, :], v)
    return out
