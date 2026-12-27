"""Clip authoring: named channels in human terms are interpolated and solved into joint rotations.

Channels (angles in degrees, distances in metres for the 1.78 m reference body, game axes: +X right, +Y up, -Z forward):
  hips   x y z            offset from standing
  hipsR  pitch yaw roll   pitch + bows forwards, yaw + turns right, roll + tips right
  spine  pitch yaw roll   spread over spine1, spine2 and chest
  neck, head pitch yaw roll   relative to their parent, unless gaze is on
  gaze   pitch yaw roll weight   world orientation of the head (pitch + looks down); neck and head share the turn
  ankL/R x y z            ankle position;  footL/R pitch yaw roll (pitch + toes up);  toeL/R bend, + up;  kneeL/R pole yaw, + outwards
  armL/R flex abduct twist elbow pronate wrist deviate     forward kinematics
  handL/R x y z           wrist target, space chosen by handspace;  pointL/R finger direction;  palmL/R palm normal;  elbL/R elbow pole
  ikL/R  0..1             blend from forward kinematics to the target
  clavL/R raise forward;  fingL/R see SHAPES;  tail lift curl sway wag;  ears backL outL backR outR;  jaw open
"""
import math

import numpy as np

import body
import rig
from rig import J, NJ, frame, mat_q, q_axis, q_conj, q_mat, q_mul, q_norm, q_rot, q_slerp, rx, ry, rz

FPS = 30.0
REFERENCE_STATURE = 1.78

# Finger shapes: index1 index2 fingers1 fingers2 thumb-flex thumb-oppose thumb-twist thumb2
SHAPES = {
    "relaxed": (14, 22, 22, 30, 4, 4, 0, 8), "open": (2, 4, 2, 4, -8, -6, 0, 0), "flat": (0, 0, 0, 0, 0, 6, 0, 0),
    "fist": (82, 98, 86, 100, 26, 34, 10, 46), "grip": (58, 62, 70, 74, 18, 30, 6, 34), "trigger": (26, 40, 72, 78, 20, 30, 6, 34),
    "cradle": (34, 34, 40, 40, -6, 26, 0, 10), "point": (4, 6, 84, 98, 24, 32, 10, 40), "cup": (44, 44, 50, 46, 2, 34, 0, 18),
    "claw": (22, 50, 24, 52, 0, 0, 0, 20), "splay": (-6, 2, -8, 2, -16, -14, 0, -6), "pinch": (48, 40, 66, 60, 14, 44, 0, 24),
}


class Reference:
    """Body used to author the clips. Its proportions are also those of skeleton.hfa."""

    def __init__(self):
        self.body = body.Body(gender=0.0, stature=REFERENCE_STATURE)
        self.bind = self.body.bind()
        t = self.bind.translations
        self.t = t
        self.hip_height = self.bind.hips_height
        self.hips_z = 0.0
        self.thigh = np.linalg.norm(t[J["shin_r"]])
        self.shin = np.linalg.norm(t[J["foot_r"]])
        self.upper = np.linalg.norm(t[J["forearm_r"]])
        self.fore = np.linalg.norm(t[J["hand_r"]])
        self.ankle = self.bind.pos[J["foot_r"]][1]
        self.ball = -t[J["toes_r"]][2]
        self.ball_height = self.bind.pos[J["toes_r"]][1]
        self.thumb = {s: (self.bind.local[J["thumb1_" + s]], self.bind.local[J["thumb2_" + s]]) for s in "lr"}


REF = None


def ref():
    global REF
    if REF is None:
        REF = Reference()
    return REF


def euler(pitch, yaw, roll):
    """Human angles to a game-axes rotation: yaw outermost, then pitch, then roll."""
    return q_mul(q_mul(ry(-yaw), rx(-pitch)), rz(-roll))


def solve_leg(hip, ankle, pole, l1, l2):
    d = ankle - hip
    n = np.linalg.norm(d)
    reach = l1 + l2
    soft = reach * 0.985
    if n > soft:                       # ease into full extension instead of snapping
        n2 = soft + (reach * 0.9995 - soft) * (1 - math.exp(-(n - soft) / (reach * 0.9995 - soft)))
    else:
        n2 = n
    u = d / n
    ankle = hip + u * n2
    a = (l1 * l1 - l2 * l2 + n2 * n2) / (2 * n2)
    h = math.sqrt(max(l1 * l1 - a * a, 0))
    p = pole - u * (pole @ u)
    p /= np.linalg.norm(p)
    x = np.cross(u, p)
    knee = hip + u * a + p * h
    return mat_q(frame(hip - knee, x=x)), mat_q(frame(knee - ankle, x=x)), ankle


def solve_arm(shoulder, wrist, pole, l1, l2):
    d = wrist - shoulder
    n = np.linalg.norm(d)
    reach = (l1 + l2) * 0.998
    n2 = min(max(n, abs(l1 - l2) + 0.02), reach)
    u = d / n
    a = (l1 * l1 - l2 * l2 + n2 * n2) / (2 * n2)
    h = math.sqrt(max(l1 * l1 - a * a, 1e-9))
    p = pole - u * (pole @ u)
    k = np.linalg.norm(p)
    p = p / k if k > 1e-5 else np.array([0, 0, 1.0])
    x = np.cross(p, u)
    elbow = shoulder + u * a + p * h
    return mat_q(frame(shoulder - elbow, x=x)), mat_q(frame(elbow - (shoulder + u * n2), x=x))


def twist_y(q):
    """Angle of rotation about the Y axis contained in q."""
    t = np.array([0, q[1], 0, q[3]])
    n = math.hypot(t[1], t[3])
    if n < 1e-6:
        return 0.0
    a = 2 * math.atan2(t[1], t[3])
    return (a + math.pi) % (2 * math.pi) - math.pi


DEFAULTS = {
    "hips": (0, 0, 0), "hipsR": (0, 0, 0), "spine": (0, 0, 0), "neck": (0, 0, 0), "head": (0, 0, 0), "gaze": (0, 0, 0, 0),
    "kneeL": (4,), "kneeR": (4,), "toeL": (0,), "toeR": (0,), "footL": (0, -9, 0), "footR": (0, 9, 0),
    "armL": (2, 9, 0, 14, 12, 4, 0), "armR": (2, 9, 0, 14, 12, 4, 0), "clavL": (0, 0), "clavR": (0, 0),
    "handL": (0, 0, 0), "handR": (0, 0, 0), "pointL": (0, -1, 0), "pointR": (0, -1, 0), "palmL": (1, 0, 0), "palmR": (-1, 0, 0),
    "elbL": (-0.5, -0.6, 0.6), "elbR": (0.5, -0.6, 0.6), "ikL": (0,), "ikR": (0,),
    "fingL": SHAPES["relaxed"], "fingR": SHAPES["relaxed"], "tail": (128, 30, 0, 0), "ears": (0, 0, 0, 0), "jaw": (0,),
}


def standing(width=0.115, turn=9, ahead=0.0):
    """Ankle positions for a relaxed stance."""
    a = ref().ankle
    return {"ankL": (-width, a, -ahead), "ankR": (width, a, ahead), "footL": (0, -turn, 0), "footR": (0, turn, 0)}


def flip(ch):
    """The mirror image of a set of channels."""
    out = {}
    for k, v in ch.items():
        v = np.array(v, float)
        name = k[:-1] + ("R" if k.endswith("L") else "L") if k[-1] in "LR" and k != "hipsR" else k
        if k in ("hips",) or k[:-1] in ("ank", "hand", "point", "palm", "elb"):
            v = v * [-1, 1, 1]
        elif k in ("hipsR", "spine", "neck", "head") or k[:-1] == "foot":
            v = v * [1, -1, -1]
        elif k == "gaze":
            v = v * [1, -1, -1, 1]
        elif k == "tail":
            v = v * [1, 1, -1, -1]
        elif k == "ears":
            v = v[[2, 3, 0, 1]]
        out[name] = v
    return out


def solve(ch, handspace="root"):
    """One frame of channels to (local rotations [44, 4], hips translation)."""
    r = ref()
    c = {k: np.atleast_1d(np.array(SHAPES[ch[k]] if isinstance(ch.get(k), str) else ch.get(k, d), float)) for k, d in DEFAULTS.items()}
    st = standing()
    for k in ("ankL", "ankR"):
        c[k] = np.array(ch.get(k, st[k]), float)
    q = np.tile([0, 0, 0, 1.0], (NJ, 1))
    hips = np.array([0, r.hip_height, r.hips_z]) + c["hips"]
    q[J["hips"]] = euler(*c["hipsR"])
    p, y, l = c["spine"]
    for n, a, b in (("spine1", 0.30, 0.25), ("spine2", 0.36, 0.35), ("chest", 0.34, 0.40)):
        q[J[n]] = euler(p * a, y * b, l * a)
    q[J["neck"]], q[J["head"]] = euler(*c["neck"]), euler(*c["head"])
    q[J["jaw"]] = rx(-c["jaw"][0])
    for s, sg in (("L", -1), ("R", 1)):
        lo = s.lower()
        up, fwd = c["clav" + s]
        q[J["clavicle_" + lo]] = q_mul(ry(sg * fwd), rz(sg * up))
        f, ab, tw, el, pr, wf, wd = c["arm" + s]
        # Flexion is applied after abduction, so that a raised elbow still swings in the walking plane.
        q[J["upperarm_" + lo]] = q_mul(q_mul(rx(f), rz(sg * ab)), ry(sg * tw))
        q[J["forearm_" + lo]] = q_mul(rx(el), ry(sg * pr * 0.55))
        q[J["hand_" + lo]] = q_mul(q_mul(ry(sg * pr * 0.45), rz(-sg * wf)), rx(wd))
        i1, i2, f1, f2, t1, to, tt, t2 = c["fing" + s]
        for n, a in (("index1", i1), ("index2", i2), ("fingers1", f1), ("fingers2", f2)):
            q[J[f"{n}_{lo}"]] = rz(-sg * a)
        q[J["thumb1_" + lo]] = q_mul(r.thumb[lo][0], q_mul(q_mul(rz(-sg * t1), rx(-to)), ry(sg * tt)))
        q[J["thumb2_" + lo]] = q_mul(r.thumb[lo][1], rz(-sg * t2))
    lift, curl, sway, wag = c["tail"]
    q[J["tail1"]] = q_mul(rx(-lift), rz(sway))
    for i in (2, 3, 4):
        q[J[f"tail{i}"]] = q_mul(rx(-curl), rz(wag))
    bl, ol, br, orr = c["ears"]
    q[J["ear_l"]], q[J["ear_r"]] = q_mul(rx(bl), rz(ol)), q_mul(rx(br), rz(-orr))
    q[J["weapon_r"]] = mat_q(body.GRIP)
    t = r.t
    wr, wp = rig.fk(q, t, hips)

    # Legs
    for s, sg in (("L", -1), ("R", 1)):
        lo = s.lower()
        fp, fy, fr = c["foot" + s]
        foot = euler(-fp, fy, fr)
        hip_yaw = c["hipsR"][1]
        yaw = np.radians(hip_yaw * 0.45 + fy * 0.55 + sg * c["knee" + s][0])
        pole = np.array([math.sin(yaw), 0, -math.cos(yaw)]) + 0.35 * q_rot(q[J["hips"]], np.array([0, 0, -1.0]))
        a, b, ank = solve_leg(wp[J["thigh_" + lo]], c["ank" + s], pole, r.thigh, r.shin)
        q[J["thigh_" + lo]] = q_mul(q_conj(wr[J["hips"]]), a)
        q[J["shin_" + lo]] = q_mul(q_conj(a), b)
        q[J["foot_" + lo]] = q_mul(q_conj(b), foot)
        q[J["toes_" + lo]] = rx(c["toe" + s][0])

    # Arms towards their targets
    spaces = {"root": (np.zeros(3), np.array([0, 0, 0, 1.0])), "chest": (wp[J["chest"]], wr[J["chest"]]), "head": (wp[J["head"]], wr[J["head"]]),
              "hips": (wp[J["hips"]], wr[J["hips"]])}
    for s, sg in (("L", -1), ("R", 1)):
        w = float(np.clip(c["ik" + s][0], 0, 1))
        if w <= 0:
            continue
        lo = s.lower()
        o, oq = spaces[ch.get("space" + s, handspace)]
        goal = o + q_rot(oq, c["hand" + s])
        fingers, palm = q_rot(oq, c["point" + s]), q_rot(oq, c["palm" + s])
        hand = mat_q(frame(-fingers, x=-sg * palm))
        ci = J["clavicle_" + lo]
        # The shoulder girdle follows a raised or reaching arm.
        sh = wp[J["upperarm_" + lo]]
        d = q_rot(q_conj(wr[J["chest"]]), goal - sh)
        n = np.linalg.norm(d)
        raise_ = np.clip((np.degrees(np.arcsin(np.clip(d[1] / n, -1, 1))) + 20) * 0.22, 0, 24)
        ahead = np.clip(-d[2] / n, -0.3, 1) * 9 * np.clip(n / (r.upper + r.fore), 0, 1.1)
        clav = q_mul(q[ci], q_mul(ry(sg * ahead), rz(sg * raise_)))
        cw = q_mul(wr[J["chest"]], clav)
        sh = wp[ci] + q_rot(cw, t[J["upperarm_" + lo]])
        up, fore = solve_arm(sh, goal, q_rot(oq, c["elb" + s]), r.upper, r.fore)
        tw = twist_y(q_mul(q_conj(fore), hand))
        fore = q_mul(fore, q_axis([0, 1, 0], tw * 0.5))
        new = {ci: clav, J["upperarm_" + lo]: q_mul(q_conj(cw), up), J["forearm_" + lo]: q_mul(q_conj(up), fore), J["hand_" + lo]: q_mul(q_conj(fore), hand)}
        for k, v in new.items():
            q[k] = q_slerp(q[k], v, w)

    gp, gy, gr, gw = c["gaze"]
    if gw > 0:
        want = euler(gp, gy, gr)
        wr, wp = rig.fk(q, t, hips)
        rel = q_mul(q_conj(wr[J["chest"]]), want)
        half = q_slerp(np.array([0, 0, 0, 1.0]), rel, 0.45)
        q[J["neck"]] = q_slerp(q[J["neck"]], half, gw)
        q[J["head"]] = q_slerp(q[J["head"]], q_mul(q_conj(half), rel), gw)
    return q_norm(q), hips


# ---- interpolation of channels ----

def spline(times, values, t, loop=None):
    """Smooth curve through keys with limited overshoot (Catmull-Rom slopes, clamped at extremes). loop is the period."""
    times, values = np.asarray(times, float), np.asarray(values, float)
    if values.ndim == 1:
        values = values[:, None]
    if loop:
        times = np.concatenate([[times[-1] - loop], times, [times[0] + loop, times[1 % len(times)] + loop if len(times) > 1 else times[0] + 2 * loop]])
        values = np.concatenate([values[-1:], values, values[:1], values[1 % len(values)][None]])
        t = (np.asarray(t, float) - times[1]) % loop + times[1]
    n = len(times)
    if n == 1:
        return np.repeat(values, np.size(t), 0)
    dt = np.diff(times)[:, None]
    d = np.diff(values, axis=0) / dt
    m = np.zeros_like(values)
    m[1:-1] = (d[:-1] * dt[1:] + d[1:] * dt[:-1]) / (dt[1:] + dt[:-1])
    ext = d[:-1] * d[1:] <= 0
    m[1:-1] = np.where(ext, 0, np.sign(m[1:-1]) * np.minimum(np.abs(m[1:-1]), 3 * np.minimum(np.abs(d[:-1]), np.abs(d[1:]))))
    if loop:
        m[0], m[-1] = m[-3], m[2] if n > 3 else 0
    t = np.clip(np.atleast_1d(np.asarray(t, float)), times[0], times[-1])
    i = np.clip(np.searchsorted(times, t, side="right") - 1, 0, n - 2)
    h = dt[i]
    u = ((t - times[i]) / h[:, 0])[:, None]
    return ((2 * u ** 3 - 3 * u ** 2 + 1) * values[i] + (u ** 3 - 2 * u ** 2 + u) * h * m[i]
            + (-2 * u ** 3 + 3 * u ** 2) * values[i + 1] + (u ** 3 - u ** 2) * h * m[i + 1])


# Distal parts arrive later than the body. Seconds.
LAG = {"spine": 0.0, "neck": 0.03, "head": 0.045, "fingL": 0.02, "fingR": 0.02, "tail": 0.07, "ears": 0.05}


def keyed(keys, length, loop=False, base=None, lag=1.0, extra=None):
    """Clip from a list of (time in seconds, channels). A channel only needs keys where it changes.
    base supplies values for channels before their first key; extra(t, channels) may modify every frame."""
    frames = int(round(length * FPS)) + (0 if loop else 1)
    t = np.arange(frames) / FPS
    tracks, flags = {}, {}
    for time, ch in keys:
        for k, v in ch.items():
            if k.startswith("space"):
                flags[k] = v
                continue
            if isinstance(v, str):
                v = SHAPES[v]
            tracks.setdefault(k, []).append((time, np.atleast_1d(np.array(v, float))))
    base = base or {}
    cols = {}
    for k, ks in tracks.items():
        if ks[0][0] > 0 and not loop:
            ks.insert(0, (0.0, np.atleast_1d(np.array(SHAPES[base[k]] if isinstance(base.get(k), str) else base.get(k, DEFAULTS.get(k, standing().get(k))), float))))
        tt = t - LAG.get(k, 0) * lag
        cols[k] = spline([a for a, _ in ks], [b for _, b in ks], tt if loop else np.clip(tt, 0, length), length if loop else None)
    qs, hs = [], []
    for i in range(frames):
        ch = {k: (SHAPES[v] if isinstance(v, str) and not k.startswith("space") else v) for k, v in base.items()}
        ch.update(flags)
        ch.update({k: v[i] for k, v in cols.items()})
        if extra:
            extra(t[i], ch)
        q, h = solve(ch)
        qs.append(q)
        hs.append(h)
    return pack(qs, hs)


def pack(qs, hs):
    """Makes neighbouring quaternions agree in sign and lays the clip out like the file format."""
    q = np.array(qs)
    for i in range(1, len(q)):
        flip_ = (q[i] * q[i - 1]).sum(-1) < 0
        q[i][flip_] *= -1
    return np.concatenate([q.reshape(len(q), -1), np.array(hs)], 1).astype(np.float32)


def unpack(a):
    return a[:, :-3].reshape(len(a), NJ, 4).astype(float), a[:, -3:].astype(float)


def world(a):
    q, h = unpack(a)
    return rig.fk(q, ref().t, h)
