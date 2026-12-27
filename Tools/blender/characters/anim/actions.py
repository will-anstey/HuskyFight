"""Idles, air movement, aiming stances, weapon handling, items and reactions."""
import math

import numpy as np

import body
import rig
from author import SHAPES, flip, keyed, ref, standing
from rig import J, frame, q_rot

TAU = 2 * math.pi


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def hold(grip, forward, up=(0, 1, 0)):
    """Right hand channels for an item whose grip is at a point (root space), pointing along forward."""
    z = -unit(forward)
    y = unit(np.asarray(up, float) - z * np.dot(up, z))
    w = np.stack([np.cross(y, z), y, z], -1)
    h = w @ body.GRIP.T
    return {"handR": np.asarray(grip, float) - h @ ref().t[J["weapon_r"]], "pointR": -h[:, 1], "palmR": -h[:, 0], "ikR": 1}


def support(at, point, palm):
    """Left hand channels so that the palm touches a point."""
    h = frame(-unit(point), x=unit(palm))
    off = ref().t[J["weapon_r"]] * [-1, 1, 1]
    return {"handL": np.asarray(at, float) - h @ off, "pointL": -h[:, 1], "palmL": h[:, 0], "ikL": 1}


def breathe(period, amount=1.0, sway=0.004, phase=0.0):
    """Layer for loops: chest, shoulders, small weight shifts. period divides the loop length."""
    def f(t, ch):
        a = TAU * t / period + phase
        s = math.sin(a)
        ch["spine"] = np.asarray(ch.get("spine", (0, 0, 0)), float) + [-1.1 * amount * s, 0, 0]
        ch["hips"] = np.asarray(ch.get("hips", (0, 0, 0)), float) + [sway * math.sin(a * 0.5), 0.0022 * amount * s, sway * 0.6 * math.cos(a * 0.5)]
        for k in ("clavL", "clavR"):
            ch[k] = np.asarray(ch.get(k, (0, 0)), float) + [1.5 * amount * math.sin(a - 0.35), 0]
        for k in ("handL", "handR"):
            if k in ch:
                ch[k] = np.asarray(ch[k], float) + [0, 0.005 * amount * math.sin(a - 0.5), 0]
        t4 = np.asarray(ch.get("tail", (128, 30, 0, 0)), float)
        ch["tail"] = t4 + [2.5 * math.sin(a - 0.9), 2.0 * math.sin(a - 1.4), 0, 0]
    return f


def blend(a, b, t):
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, str) or isinstance(a.get(k), str):
            continue
        out[k] = np.asarray(a.get(k, v), float) * (1 - t) + np.asarray(v, float) * t
    return out


# ---- stances ----

STAND = dict(standing(0.108, 11, 0.015), hips=(0, -0.012, 0.0), hipsR=(1, 0, 0), spine=(1, 0, 0), gaze=(1, 0, 0, 1),
             armL=(3, 9, 4, 17, 20, 6, 0), armR=(3, 9, 4, 17, 20, 6, 0), fingL="relaxed", fingR="relaxed", clavL=(-1, 0), clavR=(-1, 0), kneeL=(5,), kneeR=(5,))


def armed(width=0.13, ahead=0.13, yaw=24, low=-0.045):
    a = ref().ankle
    return {"ankL": (-width, a, -ahead), "ankR": (width + 0.02, a, ahead), "footL": (0, -2, 0), "footR": (0, 38, 0), "hips": (0.0, low, 0.0), "hipsR": (5, yaw, 0),
            "kneeL": (5,), "kneeR": (6,)}


RIFLE = dict(armed(), spine=(7, 10, 0), gaze=(2, 3, 9, 1), clavR=(4, 3), clavL=(0, 8), elbL=(-0.45, -0.85, 0.05), elbR=(0.75, -0.62, 0.15), fingR="trigger", fingL="cradle",
             **hold((0.105, 1.395, -0.300), (-0.02, 0.0, -1)), **support((0.050, 1.405, -0.585), (0.55, 0.22, -0.80), (0.30, 0.92, 0.15)))
RIFLE_LOW = dict(armed(0.125, 0.10, 20, -0.030), spine=(5, 8, 0), gaze=(1, 0, 0, 1), clavR=(0, 2), clavL=(0, 6), elbL=(-0.55, -0.80, 0.15), elbR=(0.72, -0.60, 0.35), fingR="trigger", fingL="cradle",
                 **hold((0.150, 1.185, -0.225), (-0.42, -0.34, -0.84)), **support((-0.015, 1.105, -0.470), (0.55, 0.05, -0.75), (0.25, 0.94, 0.10)))
PISTOL = dict(armed(0.13, 0.07, 10, -0.050), spine=(8, 2, 0), gaze=(3, 0, 2, 1), clavR=(3, 8), clavL=(3, 9), elbL=(-0.62, -0.75, 0.1), elbR=(0.62, -0.75, 0.1), fingR="trigger", fingL="grip",
              **hold((0.018, 1.470, -0.530), (0, 0, -1)), **support((0.002, 1.440, -0.545), (0.42, -0.10, -0.90), (0.88, 0.30, 0.20)))
LAUNCHER = dict(armed(0.15, 0.15, 26, -0.055), spine=(6, 12, -2), gaze=(2, 2, -8, 1), clavR=(8, 2), clavL=(2, 10), elbL=(-0.35, -0.90, 0.0), elbR=(0.85, -0.50, 0.10), fingR="trigger", fingL="cradle",
                **hold((0.170, 1.375, -0.270), (-0.02, 0.0, -1)), **support((0.075, 1.400, -0.500), (0.60, 0.25, -0.75), (0.30, 0.92, 0.10)))
MELEE = dict(armed(0.16, 0.13, 26, -0.085), spine=(10, 4, 0), gaze=(2, 0, 0, 1), clavR=(2, 0), clavL=(0, 8), elbL=(-0.7, -0.65, 0.1), elbR=(0.85, -0.45, 0.35), fingR="fist", fingL="fist",
             **hold((0.190, 1.190, -0.200), (-0.46, 0.62, -0.64), (0.2, 0.7, 0.6)), **support((-0.005, 1.420, -0.455), (0.72, 0.38, -0.50), (0.30, -0.30, -0.85)))


# ---- clips ----

def idle():
    look = [(0.0, {"gaze": (1, 0, 0, 1), "hips": (-0.012, -0.013, 0), "hipsR": (1, 1, 1.0), "tail": (126, 30, 3, 3), "ears": (0, 0, 0, 0)}),
            (1.6, {"gaze": (0, -9, 1, 1), "ears": (-4, -3, 3, 6), "tail": (128, 31, -6, -5)}),
            (2.7, {"gaze": (1, -7, 1, 1), "hips": (0.014, -0.012, 0.004), "hipsR": (1, -1, -1.0)}),
            (3.8, {"gaze": (2, 8, -1, 1), "ears": (3, 6, -4, -3), "tail": (125, 30, 7, 6)}),
            (4.9, {"gaze": (1, 5, 0, 1), "hips": (0.006, -0.013, 0.002)})]
    return keyed(look, 6.0, loop=True, base=STAND, extra=breathe(3.0, 1.0, 0.0)), {"loop": True}


def idle_armed():
    keys = [(0.0, {"gaze": (1, 0, 0, 1), "hips": (-0.008, -0.030, 0)}), (1.3, {"gaze": (1, -7, 0, 1), "hips": (0.006, -0.032, 0)}), (2.6, {"gaze": (2, 6, 0, 1), "hips": (0.008, -0.030, 0.004)})]
    return keyed(keys, 4.0, loop=True, base=dict(RIFLE_LOW), extra=breathe(2.0, 0.8, 0.0)), {"loop": True}


def crouch_idle():
    a = ref().ankle
    base = {"ankL": (-0.12, a, -0.21), "ankR": (0.15, a + 0.058, 0.235), "footL": (0, -5, 0), "footR": (-41, 16, 0), "toeR": (41,), "kneeL": (8,), "kneeR": (12,), "hips": (0.010, -0.385, 0.03),
            "hipsR": (14, 6, 0), "spine": (27, -2, 0), "gaze": (0, 0, 0, 1), "armL": (32, 14, 14, 62, 10, 4, 0), "armR": (24, 18, 14, 74, 10, 4, 0), "fingL": "relaxed", "fingR": "relaxed", "tail": (92, 18, 0, 0), "ears": (6, 0, 6, 0)}
    keys = [(0.0, {"gaze": (0, 0, 0, 1), "tail": (92, 18, 6, 5)}), (1.4, {"gaze": (0, -10, 0, 1), "ears": (2, -4, 8, 6)}), (2.0, {"tail": (90, 18, -7, -6)}), (2.8, {"gaze": (0, 9, 0, 1), "ears": (8, 6, 2, -4)})]
    return keyed(keys, 4.0, loop=True, base=base, extra=breathe(2.0, 0.8, 0.003)), {"loop": True}


def jump():
    """Starts at take-off, because the simulation leaves the ground at once."""
    a = ref().ankle
    base = dict(STAND)
    keys = [(0.0, {"hips": (0, -0.16, 0.0), "hipsR": (14, 0, 0), "spine": (12, 0, 0), "gaze": (-4, 0, 0, 1), "ankL": (-0.10, a + 0.022, -0.02), "ankR": (0.11, a + 0.038, 0.10), "footL": (-14, -8, 0), "footR": (-22, 8, 0), "toeL": (14,), "toeR": (22,),
                   "armL": (-34, 16, 0, 44, 10, 0, 0), "armR": (-34, 16, 0, 44, 10, 0, 0), "tail": (86, 18, 0, 0), "ears": (26, 0, 26, 0)}),
            (0.10, {"hips": (0, 0.02, 0.0), "hipsR": (4, -4, 0), "spine": (-4, 6, 0), "ankL": (-0.10, a + 0.155, 0.09), "ankR": (0.10, a + 0.165, 0.15), "footL": (-50, -8, 0), "footR": (-55, 8, 0), "toeL": (22,), "toeR": (22,),
                    "armL": (70, 20, 0, 60, 10, 0, 0), "armR": (52, 22, 0, 66, 10, 0, 0), "tail": (62, 8, 0, 0), "ears": (40, 4, 40, 4)}),
            (0.26, {"hips": (0, 0.03, 0.0), "hipsR": (8, -7, 0), "spine": (3, 9, 0), "ankL": (-0.09, a + 0.44, -0.13), "ankR": (0.10, a + 0.16, 0.26), "footL": (-24, -6, 0), "footR": (-62, 8, 0),
                    "armL": (58, 38, 0, 62, 14, 0, 0), "armR": (66, 34, 0, 70, 12, 0, 0), "tail": (78, 12, 0, 0), "ears": (24, 6, 24, 6)}),
            (0.46, {"hips": (0, 0.0, 0.0), "hipsR": (9, -6, 0), "spine": (6, 7, 0), "gaze": (3, 0, 0, 1), "ankL": (-0.10, a + 0.36, -0.12), "ankR": (0.11, a + 0.14, 0.20), "footL": (-14, -6, 0), "footR": (-44, 8, 0),
                    "armL": (38, 52, 0, 52, 14, 0, 0), "armR": (42, 50, 0, 58, 12, 0, 0), "tail": (112, 26, 0, 0), "ears": (6, 8, 6, 8)})]
    return keyed(keys, 0.46, base=base), {"loop": False}


def fall():
    a = ref().ankle
    n = 0.8
    base = {"hips": (0, 0.0, 0), "hipsR": (9, -5, 0), "spine": (7, 6, 0), "gaze": (9, 0, 0, 1), "ankL": (-0.11, a + 0.34, -0.10), "ankR": (0.12, a + 0.13, 0.18), "footL": (-14, -8, 0), "footR": (-40, 9, 0),
            "armL": (34, 62, 0, 48, 14, 0, 0), "armR": (38, 60, 0, 52, 12, 0, 0), "fingL": "splay", "fingR": "splay", "tail": (150, 34, 0, 0), "ears": (-14, 8, -14, 8)}

    def flail(t, ch):
        p = TAU * t / n
        for k, d in (("armL", 0.0), ("armR", 1.9)):
            ch[k] = np.asarray(ch[k], float) + [10 * math.sin(p + d), 7 * math.cos(p + d), 0, 8 * math.sin(p + d + 0.8), 0, 0, 0]
        ch["ankL"] = np.asarray(ch["ankL"], float) + [0, 0.035 * math.sin(p), 0.05 * math.cos(p)]
        ch["ankR"] = np.asarray(ch["ankR"], float) + [0, 0.035 * math.sin(p + 2.2), 0.05 * math.cos(p + 2.2)]
        ch["spine"] = np.asarray(ch["spine"], float) + [1.5 * math.sin(p), 2.5 * math.sin(p + 0.7), 0]
        ch["tail"] = np.asarray(ch["tail"], float) + [7 * math.sin(p * 2), 6 * math.sin(p * 2 + 0.8), 6 * math.sin(p), 5 * math.sin(p + 0.7)]
        ch["ears"] = np.asarray(ch["ears"], float) + [5 * math.sin(p * 2), 0, 5 * math.sin(p * 2 + 0.6), 0]
    return keyed([(0.0, {"jaw": (3,)})], n, loop=True, base=base, extra=flail), {"loop": True}


def land():
    a = ref().ankle
    keys = [(0.0, {"hips": (0, -0.05, 0.0), "hipsR": (10, -4, 0), "spine": (8, 4, 0), "gaze": (6, 0, 0, 1), "ankL": (-0.13, a, -0.07), "ankR": (0.14, a, 0.10), "footL": (0, -10, 0), "footR": (0, 14, 0),
                   "armL": (30, 52, 0, 44, 14, 0, 0), "armR": (34, 50, 0, 50, 12, 0, 0), "tail": (150, 34, 0, 0), "ears": (-12, 8, -12, 8)}),
            (0.11, {"hips": (0, -0.31, 0.03), "hipsR": (22, -3, 0), "spine": (26, 3, 0), "gaze": (9, 0, 0, 1), "armL": (8, 30, 0, 36, 12, 0, 0), "armR": (6, 32, 0, 40, 12, 0, 0), "clavL": (-5, 4), "clavR": (-5, 4),
                    "tail": (98, 10, 0, 0), "ears": (24, 6, 24, 6)}),
            (0.27, {"hips": (0, -0.14, 0.01), "hipsR": (12, 0, 0), "spine": (12, 0, 0), "gaze": (3, 0, 0, 1), "armL": (12, 18, 0, 40, 14, 2, 0), "armR": (12, 18, 0, 40, 14, 2, 0), "tail": (138, 36, 0, 0), "ears": (-6, 0, -6, 0)}),
            (0.52, {"hips": STAND["hips"], "hipsR": STAND["hipsR"], "spine": STAND["spine"], "gaze": STAND["gaze"], "ankL": STAND["ankL"], "ankR": STAND["ankR"], "footL": STAND["footL"], "footR": STAND["footR"],
                    "armL": STAND["armL"], "armR": STAND["armR"], "clavL": STAND["clavL"], "clavR": STAND["clavR"], "tail": (128, 30, 0, 0), "ears": (0, 0, 0, 0)})]
    # The feet stay where they landed until the weight has settled.
    keys[2][1].update(ankL=(-0.13, a, -0.07), ankR=(0.14, a, 0.10), footL=(0, -10, 0), footR=(0, 14, 0))
    keys[1][1].update(ankL=(-0.13, a, -0.07), ankR=(0.14, a, 0.10))
    return keyed(keys, 0.52, base=STAND, lag=0.6), {"loop": False}


def skydive():
    """Stable arch: hips lowest, arms and legs spread and trembling in the wind."""
    n = 2.0
    h = ref().hip_height
    base = {"hips": (0, 0.0, 0.0), "hipsR": (74, 0, 0), "spine": (-20, 0, 0), "neck": (-26, 0, 0), "head": (-30, 0, 0), "gaze": (0, 0, 0, 0),
            "ankL": (-0.27, h + 0.32, 0.66), "ankR": (0.27, h + 0.32, 0.66), "footL": (-118, -14, 0), "footR": (-118, 14, 0), "kneeL": (0,), "kneeR": (0,),
            "armL": (-18, 98, -40, 74, 30, -8, 0), "armR": (-18, 98, -40, 74, 30, -8, 0), "clavL": (6, -8), "clavR": (6, -8), "fingL": "splay", "fingR": "splay", "tail": (100, 6, 0, 0), "ears": (46, 10, 46, 10)}

    def wind(t, ch):
        p = TAU * t / n
        roll = 5 * math.sin(p)
        ch["hipsR"] = np.asarray(ch["hipsR"], float) + [2 * math.sin(p + 1), 2 * math.cos(p), roll]
        for k, d in (("armL", 0), ("armR", 2.1)):
            ch[k] = np.asarray(ch[k], float) + [4 * math.sin(4 * p + d), 4 * math.sin(p + d) + 1.6 * math.sin(7 * p + d), 0, 5 * math.sin(3 * p + d), 0, 0, 0]
        for k, d in (("ankL", 0.5), ("ankR", 2.7)):
            ch[k] = np.asarray(ch[k], float) + [0.012 * math.sin(3 * p + d), 0.035 * math.sin(2 * p + d) + 0.01 * math.sin(6 * p + d), 0.02 * math.cos(2 * p + d)]
        ch["hips"] = np.asarray(ch["hips"], float) + [0.01 * math.sin(p), 0.012 * math.sin(2 * p), 0]
        ch["tail"] = np.asarray(ch["tail"], float) + [9 * math.sin(5 * p), 8 * math.sin(5 * p + 0.9), 10 * math.sin(4 * p), 9 * math.sin(4 * p + 0.8)]
        ch["ears"] = np.asarray(ch["ears"], float) + [7 * math.sin(6 * p), 3 * math.sin(5 * p), 7 * math.sin(6 * p + 1), 3 * math.sin(5 * p + 1)]
    return keyed([(0.0, {"jaw": (4,)})], n, loop=True, base=base, extra=wind), {"loop": True}


def glide():
    """Hanging from the bar of the glider. The hands are on a level bar 0.52 m wide, above and slightly ahead of the head."""
    n = 2.4
    a = ref().ankle
    bar = (0.26, 2.065, -0.09)
    base = {"hips": (0, 0.0, 0.02), "hipsR": (4, 0, 0), "spine": (-5, 0, 0), "gaze": (8, 0, 0, 1), "ankL": (-0.075, a + 0.10, 0.17), "ankR": (0.085, a + 0.17, 0.27), "footL": (-48, -6, 0), "footR": (-58, 6, 0),
            "kneeL": (3,), "kneeR": (3,), "handL": (-bar[0], bar[1] - 0.075, bar[2] + 0.02), "handR": (bar[0], bar[1] - 0.075, bar[2] + 0.02), "pointL": (0, 0.95, -0.2), "pointR": (0, 0.95, -0.2),
            "palmL": (0, 0.2, -0.98), "palmR": (0, 0.2, -0.98), "ikL": 1, "ikR": 1, "elbL": (-0.9, -0.2, 0.25), "elbR": (0.9, -0.2, 0.25), "fingL": "fist", "fingR": "fist", "tail": (104, 12, 0, 0), "ears": (30, 8, 30, 8)}

    def sway(t, ch):
        p = TAU * t / n
        s = math.sin(p)
        ch["hips"] = np.asarray(ch["hips"], float) + [0.022 * s, 0.004 * math.cos(2 * p), 0.012 * math.cos(p)]
        ch["hipsR"] = np.asarray(ch["hipsR"], float) + [1.5 * math.cos(p), 3 * math.sin(p - 0.5), -5 * s]
        ch["spine"] = np.asarray(ch["spine"], float) + [0, 0, 3 * s]
        for k, d in (("ankL", 0.7), ("ankR", 1.3)):
            q = p - d
            ch[k] = np.asarray(ch[k], float) + [0.075 * math.sin(q), 0.02 * math.cos(2 * q), 0.05 * math.cos(q)]
        ch["tail"] = np.asarray(ch["tail"], float) + [6 * math.sin(3 * p), 7 * math.sin(3 * p + 0.8), 12 * math.sin(p - 0.8), 10 * math.sin(p - 1.5)]
        ch["ears"] = np.asarray(ch["ears"], float) + [5 * math.sin(4 * p), 0, 5 * math.sin(4 * p + 1), 0]
    return keyed([(0.0, {"jaw": (0,)})], n, loop=True, base=base, extra=sway), {"loop": True}


def aim(base, period=2.5):
    def f():
        return keyed([(0.0, {"jaw": (0,)})], period, loop=True, base=base, extra=breathe(period, 0.55, 0.0)), {"loop": True}
    return f


def reload_rifle():
    """Tip the weapon, strip the magazine down and away, bring a fresh one from the belt, seat it with a slap, back on target."""
    up = dict(hold((0.120, 1.330, -0.270), (-0.16, 0.30, -0.93), (-0.45, 0.85, 0.25)))
    mag = lambda at, **k: dict(support(at, (0.55, 0.45, -0.60), (0.25, 0.80, -0.35)), **k)
    keys = [(0.0, {k: RIFLE[k] for k in ("handR", "pointR", "palmR", "handL", "pointL", "palmL", "gaze", "spine", "fingL", "elbL")}),
            (0.22, dict(up, gaze=(16, -4, 5, 1), spine=(9, 6, 0))),
            (0.40, dict(mag((0.050, 1.245, -0.395)), fingL="cup")),
            (0.52, dict(mag((0.052, 1.250, -0.392)), fingL="grip")),
            (0.68, dict(mag((-0.045, 1.115, -0.330)), fingL="grip", spine=(11, 3, 0))),
            (0.92, dict(support((-0.205, 0.965, -0.060), (0.15, -0.85, -0.35), (0.75, 0.0, -0.45)), fingL="open", gaze=(24, -14, 3, 1), elbL=(-0.75, -0.2, 0.7))),
            (1.06, dict(support((-0.200, 0.960, -0.065), (0.15, -0.85, -0.35), (0.75, 0.0, -0.45)), fingL="grip")),
            (1.32, dict(mag((0.030, 1.150, -0.370)), fingL="grip", gaze=(17, -4, 5, 1), elbL=RIFLE["elbL"])),
            (1.46, dict(mag((0.050, 1.262, -0.392)), fingL="grip", **hold((0.120, 1.345, -0.270), (-0.16, 0.31, -0.93), (-0.45, 0.85, 0.25)))),
            (1.56, dict(mag((0.045, 1.205, -0.385)), fingL="flat")),
            (1.64, dict(mag((0.050, 1.258, -0.392)), fingL="flat", spine=(8, 7, 0))),
            (1.90, {k: RIFLE[k] for k in ("handL", "pointL", "palmL", "handR", "pointR", "palmR", "fingL", "gaze", "spine")}),
            (2.00, {k: RIFLE[k] for k in ("handL", "pointL", "palmL", "handR", "pointR", "palmR", "fingL", "gaze", "spine")})]
    return keyed(keys, 2.0, base=RIFLE, extra=None, lag=0.5), {"loop": False, "events": [{"time": 0.60, "name": "mag_out"}, {"time": 1.46, "name": "mag_in"}, {"time": 1.64, "name": "ready"}]}


def reload_pistol():
    tilt = dict(hold((0.045, 1.405, -0.385), (-0.30, 0.36, -0.88), (-0.35, 0.90, 0.30)))
    base = {k: PISTOL[k] for k in ("handR", "pointR", "palmR", "handL", "pointL", "palmL", "gaze", "spine", "fingL", "elbL")}
    keys = [(0.0, base), (0.18, dict(tilt, gaze=(13, -2, 2, 1), spine=(7, 3, 0))),
            (0.34, dict(support((-0.190, 0.985, -0.060), (0.15, -0.85, -0.35), (0.75, 0.0, -0.45)), fingL="open", elbL=(-0.75, -0.2, 0.7))),
            (0.46, dict(support((-0.186, 0.980, -0.065), (0.15, -0.85, -0.35), (0.75, 0.0, -0.45)), fingL="pinch", gaze=(18, -8, 2, 1))),
            (0.72, dict(support((0.038, 1.270, -0.375), (0.35, 0.80, -0.40), (0.45, 0.20, -0.80)), fingL="pinch", elbL=PISTOL["elbL"], gaze=(14, -2, 2, 1))),
            (0.84, dict(support((0.040, 1.330, -0.380), (0.35, 0.80, -0.40), (0.45, 0.20, -0.80)), fingL="flat")),
            (1.02, dict(support((0.030, 1.480, -0.440), (0.75, -0.10, -0.55), (0.30, -0.90, 0.20)), fingL="pinch")),
            (1.12, dict(support((0.040, 1.470, -0.360), (0.75, -0.10, -0.55), (0.30, -0.90, 0.20)), fingL="pinch")),
            (1.34, base), (1.40, base)]
    return keyed(keys, 1.4, base=PISTOL, lag=0.5), {"loop": False, "events": [{"time": 0.24, "name": "mag_out"}, {"time": 0.84, "name": "mag_in"}, {"time": 1.12, "name": "ready"}]}


def reload_shell():
    """One round into the side or the muzzle. Played once per round."""
    tip = dict(hold((0.165, 1.205, -0.285), (-0.12, 0.27, -0.95), (0.40, 0.88, 0.25)))
    keys = [(0.0, dict(tip, gaze=(16, -3, 4, 1), **{k: v for k, v in support((-0.180, 0.975, -0.090), (0.15, -0.85, -0.35), (0.75, 0.0, -0.45)).items()}, fingL="pinch", elbL=(-0.75, -0.3, 0.6))),
            (0.24, dict(support((0.075, 1.140, -0.450), (0.50, 0.55, -0.55), (0.35, 0.75, -0.35)), fingL="pinch", elbL=RIFLE["elbL"])),
            (0.36, dict(support((0.088, 1.190, -0.385), (0.50, 0.55, -0.55), (0.35, 0.75, -0.35)), fingL="flat", **hold((0.167, 1.217, -0.280), (-0.12, 0.28, -0.95), (0.40, 0.88, 0.25)))),
            (0.46, dict(support((0.010, 1.090, -0.350), (0.30, 0.10, -0.60), (0.45, 0.65, -0.35)), fingL="relaxed", **tip)),
            (0.66, dict(support((-0.180, 0.975, -0.090), (0.15, -0.85, -0.35), (0.75, 0.0, -0.45)), fingL="pinch", elbL=(-0.75, -0.3, 0.6)))]
    return keyed(keys, 0.66, base=dict(LAUNCHER), lag=0.4), {"loop": False, "events": [{"time": 0.36, "name": "shell"}]}


def throw():
    a = ref().ankle
    base = dict(STAND, ankL=(-0.12, a, -0.11), ankR=(0.14, a, 0.13), footL=(0, -4, 0), footR=(0, 34, 0), hips=(0, -0.04, 0.02), hipsR=(3, 16, 0))
    keys = [(0.0, {"hipsR": (3, 16, 0), "hips": (0, -0.04, 0.02), "spine": (3, 8, 0), "gaze": (0, 0, 0, 1), "armL": (46, 14, 10, 52, 20, 0, 0), "armR": (30, 24, 0, 96, 6, 0, 0), "fingR": "cup", "fingL": "relaxed", "clavR": (0, 0)}),
            (0.24, {"hipsR": (-3, 40, 5), "hips": (0.03, -0.055, 0.075), "spine": (-9, 30, 6), "gaze": (-3, 0, 0, 1), "armL": (92, 8, 10, 16, 50, -8, 0), "armR": (-22, 96, 0, 104, -10, -18, 0), "clavR": (10, -10), "fingL": "splay",
                    "footL": (6, -4, 0), "tail": (110, 24, 12, 8), "ears": (12, 0, 12, 0)}),
            (0.36, {"hipsR": (6, 6, 0), "hips": (0.0, -0.07, -0.045), "spine": (2, 12, 0), "armL": (62, 24, 10, 60, 40, 0, 0), "armR": (58, 98, 0, 112, -20, -34, 0), "clavR": (12, 6), "footL": (0, -4, 0)}),
            (0.45, {"hipsR": (14, -18, -4), "hips": (-0.015, -0.085, -0.085), "spine": (16, -18, -4), "gaze": (2, 0, 0, 1), "armL": (8, 34, 10, 88, 20, 0, 0), "armR": (112, 42, 0, 26, 24, 16, 0), "clavR": (8, 14), "fingR": "splay",
                    "footR": (-24, 30, 0), "toeR": (24,), "ankR": (0.14, a + 0.035, 0.115), "tail": (140, 34, -14, -10)}),
            (0.62, {"hipsR": (17, -30, -5), "hips": (-0.02, -0.10, -0.10), "spine": (24, -30, -5), "armL": (-22, 38, 0, 84, 20, 0, 0), "armR": (54, -14, 0, 30, 50, 34, 0), "clavR": (0, 16), "fingR": "relaxed"}),
            (0.90, {"hipsR": (3, 16, 0), "hips": (0, -0.04, 0.02), "spine": (3, 8, 0), "gaze": (0, 0, 0, 1), "armL": (24, 14, 10, 52, 20, 0, 0), "armR": (22, 22, 0, 70, 10, 0, 0), "clavR": (0, 0), "footR": (0, 34, 0), "toeR": (0,),
                    "ankR": (0.14, a, 0.13), "tail": (128, 30, 0, 0), "ears": (0, 0, 0, 0)})]
    return keyed(keys, 0.9, base=base, lag=0.7), {"loop": False, "events": [{"time": 0.43, "name": "release"}]}


def melee():
    """Two-handed swing from high right to low left, hips first."""
    a = ref().ankle
    b = {k: MELEE[k] for k in MELEE}
    def grip(at, fwd, up, gap=0.36, point=(0.6, 0.2, -0.6), palm=(0.3, -0.3, -0.85)):
        h = hold(at, fwd, up)
        h.update(support(np.asarray(at, float) + unit(fwd) * gap, point, palm))
        return h
    keys = [(0.0, {k: MELEE[k] for k in ("handR", "pointR", "palmR", "handL", "pointL", "palmL", "hipsR", "hips", "spine")}),
            (0.12, dict(grip((0.300, 1.430, -0.010), (0.10, 0.80, 0.55), (0.3, -0.5, 0.8), 0.34, (0.6, 0.55, 0.3), (0.35, -0.2, -0.9)), hipsR=(0, 44, 3), hips=(0.03, -0.085, 0.05), spine=(-4, 30, 4), clavR=(8, -4), ears=(16, 0, 16, 0), tail=(112, 24, 12, 8))),
            (0.21, dict(grip((0.170, 1.270, -0.360), (0.20, 0.10, -0.95), (-0.6, 0.6, 0.0), 0.34, (0.75, -0.15, -0.5), (0.1, -0.4, -0.9)), hipsR=(10, 6, -2), hips=(0.0, -0.115, -0.05), spine=(14, 2, 0), clavR=(2, 10))),
            (0.29, dict(grip((-0.060, 1.060, -0.330), (-0.80, -0.42, -0.42), (-0.4, 0.8, 0.3), 0.34, (0.2, -0.75, -0.55), (0.75, -0.2, 0.55)), hipsR=(15, -22, -5), hips=(-0.03, -0.135, -0.07), spine=(20, -26, -4), clavR=(0, 14), tail=(142, 34, -16, -12))),
            (0.40, dict(grip((-0.120, 0.985, -0.215), (-0.78, -0.12, 0.42), (-0.2, 0.9, 0.3), 0.30, (-0.25, -0.65, 0.05), (0.75, -0.2, 0.55)), hipsR=(14, -30, -5), spine=(20, -34, -4))),
            (0.70, {k: MELEE[k] for k in ("handR", "pointR", "palmR", "handL", "pointL", "palmL", "hipsR", "hips", "spine", "clavR")} | {"tail": (128, 30, 0, 0), "ears": (0, 0, 0, 0)})]
    return keyed(keys, 0.70, base=b, lag=0.5), {"loop": False, "events": [{"time": 0.24, "name": "hit"}]}


def drink():
    cup = lambda at, fwd, up=(0, 1, 0): dict(hold(at, fwd, up), fingR="cup")
    keys = [(0.0, dict(cup((0.150, 1.170, -0.300), (-0.10, 0.0, -1)), gaze=(12, 6, 0, 1), spine=(2, 3, 0))),
            (0.35, dict(cup((0.030, 1.500, -0.225), (-0.55, -0.05, -0.83), (0.1, 1, 0.25)), gaze=(2, 2, 0, 1), elbR=(0.75, -0.6, 0.0))),
            (0.65, dict(cup((0.022, 1.565, -0.215), (-0.55, 0.30, -0.78), (0.15, 0.55, 0.85)), gaze=(-19, 2, 0, 1), spine=(-5, 1, 0), jaw=(5,), ears=(14, 6, 14, 6))),
            (1.05, dict(cup((0.022, 1.575, -0.212), (-0.55, 0.42, -0.72), (0.15, 0.45, 0.90)), gaze=(-23, 1, 1, 1), spine=(-6, 1, 0), jaw=(3,))),
            (1.30, dict(cup((0.022, 1.570, -0.212), (-0.55, 0.40, -0.72), (0.15, 0.45, 0.90)), gaze=(-21, 1, 0, 1), jaw=(5,))),
            (1.62, dict(cup((0.120, 1.330, -0.330), (-0.20, 0.0, -0.98)), gaze=(1, 0, 0, 1), spine=(2, 2, 0), jaw=(8,), ears=(-8, 0, -8, 0), tail=(134, 34, 8, 7))),
            (2.00, dict(cup((0.150, 1.170, -0.300), (-0.10, 0.0, -1)), gaze=(4, 2, 0, 1), jaw=(0,), ears=(0, 0, 0, 0), tail=(128, 30, 0, 0)))]
    return keyed(keys, 2.0, base=dict(STAND, elbR=(0.8, -0.6, 0.2), armL=(2, 10, 4, 24, 20, 6, 0)), extra=None), {"loop": False}


def eat():
    bite = lambda at, fwd, up=(0, 1, 0): dict(hold(at, fwd, up), fingR="pinch")
    lh = lambda at: dict(support(at, (0.55, 0.25, -0.60), (0.35, 0.90, 0.10)), fingL="open")
    down = (0.110, 1.270, -0.300)
    keys = [(0.0, dict(bite(down, (-0.55, 0.1, -0.80)), **lh((-0.02, 1.215, -0.330)), gaze=(16, 2, 0, 1), spine=(5, 0, 0)))]
    for i, t in enumerate((0.42, 1.12, 1.82)):
        side = (-1) ** i
        keys += [(t, dict(bite((0.045, 1.520, -0.225), (-0.72, 0.15, -0.55)), **lh((-0.03, 1.355, -0.290)), gaze=(7, 3 * side, 0, 1), spine=(8, 0, 0), jaw=(13,), ears=(-6, 0, -6, 0))),
                 (t + 0.10, dict(gaze=(11, 4 * side, 3 * side, 1), jaw=(1,))),
                 (t + 0.26, dict(bite((0.085, 1.380, -0.290), (-0.60, 0.1, -0.75)), **lh((-0.025, 1.260, -0.320)), gaze=(4, -5 * side, -2 * side, 1), spine=(3, 0, 0), jaw=(7,), ears=(4, 4, 4, 4), tail=(134, 34, 9 * side, 8 * side))),
                 (t + 0.38, dict(jaw=(1,))), (t + 0.48, dict(jaw=(6,)))]
    keys += [(2.40, dict(bite(down, (-0.55, 0.1, -0.80)), **lh((-0.02, 1.215, -0.330)), gaze=(5, 0, 0, 1), jaw=(0,), spine=(2, 0, 0), ears=(0, 0, 0, 0)))]
    return keyed(keys, 2.4, base=dict(STAND, elbR=(0.75, -0.65, 0.2), elbL=(-0.75, -0.65, 0.2))), {"loop": False}


def apply():
    """Kneading a hand warmer or strapping on gear: both hands work at the chest, then press it to the heart."""
    n = 2.0
    base = dict(STAND, ikL=1, ikR=1, spine=(9, 0, 0), gaze=(20, 0, 0, 1), elbL=(-0.85, -0.5, 0.2), elbR=(0.85, -0.5, 0.2), fingL="cup", fingR="cup", pointL=(0.72, 0.25, -0.60), pointR=(-0.72, 0.25, -0.60),
                palmL=(0.62, 0.0, 0.75), palmR=(-0.62, 0.0, 0.75), handL=(-0.125, 1.225, -0.255), handR=(0.125, 1.225, -0.255))
    keys = [(0.0, {"handL": base["handL"], "handR": base["handR"], "hips": (0, -0.02, 0)}),
            (1.38, {"handL": (-0.120, 1.235, -0.250), "handR": (0.120, 1.235, -0.250), "gaze": (17, 0, 0, 1), "spine": (8, 0, 0), "palmR": (-0.62, 0.0, 0.75), "pointR": (-0.72, 0.25, -0.60)}),
            (1.60, {"handR": (0.105, 1.300, -0.205), "handL": (-0.150, 1.200, -0.235), "palmR": (-0.35, 0.0, 0.94), "pointR": (-0.90, 0.30, -0.15), "gaze": (4, 0, 0, 1), "spine": (-3, 0, 0), "hips": (0, -0.005, 0), "fingR": "flat",
                    "ears": (-8, 0, -8, 0), "tail": (138, 36, 0, 0)}),
            (2.00, {"handR": (0.115, 1.290, -0.210), "gaze": (1, 0, 0, 1), "spine": (0, 0, 0), "ears": (0, 0, 0, 0), "tail": (128, 30, 0, 0)})]

    def rub(t, ch):
        k = max(0.0, min(1.0, t / 0.2)) * max(0.0, min(1.0, (1.45 - t) / 0.2))
        s = math.sin(TAU * 3.6 * t)
        ch["handL"] = np.asarray(ch["handL"], float) + [0.012 * s * k, 0.030 * s * k, 0]
        ch["handR"] = np.asarray(ch["handR"], float) + [0.012 * s * k, -0.030 * s * k, 0]
        ch["spine"] = np.asarray(ch["spine"], float) + [0.8 * s * k, 1.2 * s * k, 0]
    return keyed(keys, n, base=base, extra=rub), {"loop": False}


def open_():
    """Lean in, grab the lid with both hands, heave it open and peek inside."""
    a = ref().ankle
    base = dict(STAND, ankL=(-0.12, a, -0.10), ankR=(0.13, a, 0.09), fingL="relaxed", fingR="relaxed", ikL=0, ikR=0, elbL=(-0.8, -0.4, 0.4), elbR=(0.8, -0.4, 0.4))
    H = lambda x, y, z, up: {"handL": (-x, y, z), "handR": (x, y, z), "pointL": (0.12, up, -1), "pointR": (-0.12, up, -1), "palmL": (0.1, -0.9, -0.35), "palmR": (-0.1, -0.9, -0.35)}
    keys = [(0.0, dict(H(0.17, 1.02, -0.26, -0.3), ikL=0, ikR=0, hips=STAND["hips"], hipsR=(1, 0, 0), spine=(1, 0, 0), gaze=(12, 0, 0, 1))),
            (0.24, dict(H(0.17, 0.93, -0.50, -0.2), ikL=1, ikR=1, hips=(0, -0.13, -0.02), hipsR=(20, 0, 0), spine=(24, 0, 0), gaze=(34, 0, 0, 1), fingL="open", fingR="open", ears=(8, 0, 8, 0))),
            (0.36, dict(H(0.17, 0.90, -0.51, -0.2), hips=(0, -0.16, 0.0), fingL="cup", fingR="cup")),
            (0.58, dict(H(0.20, 1.14, -0.47, 0.25), hips=(0, -0.05, 0.04), hipsR=(9, 0, 0), spine=(6, 0, 0), gaze=(24, 0, 0, 1), clavL=(6, 0), clavR=(6, 0), fingL="splay", fingR="splay", ears=(-14, 0, -14, 0), tail=(140, 36, 6, 6))),
            (0.82, dict(H(0.22, 1.02, -0.44, 0.1), hips=(0, -0.08, -0.03), hipsR=(17, -4, 0), spine=(18, -5, 0), gaze=(38, -8, 0, 1), ikL=1, ikR=1, clavL=(0, 0), clavR=(0, 0), tail=(132, 32, -9, -8))),
            (1.20, dict(H(0.17, 1.00, -0.26, -0.3), ikL=0, ikR=0, hips=STAND["hips"], hipsR=(1, 0, 0), spine=(1, 0, 0), gaze=(4, 0, 0, 1), fingL="relaxed", fingR="relaxed", ears=(0, 0, 0, 0), tail=(128, 30, 0, 0)))]
    return keyed(keys, 1.2, base=base), {"loop": False, "events": [{"time": 0.52, "name": "open"}]}


def hit():
    """Flinch. Played as a difference from its first frame on top of whatever else is going on."""
    keys = [(0.0, {k: STAND[k] for k in ("hipsR", "spine", "gaze", "armL", "armR", "clavL", "clavR")}),
            (0.07, {"hipsR": (-5, 6, 3), "spine": (-11, 14, 6), "gaze": (-9, 13, 8, 1), "armL": (22, 24, 6, 46, 20, 0, 0), "armR": (-12, 26, 0, 36, 20, 0, 0), "clavL": (9, 4), "clavR": (9, -6), "ears": (34, 8, 34, 8), "tail": (108, 14, 8, 6)}),
            (0.18, {"hipsR": (5, -2, -1), "spine": (7, -4, -2), "gaze": (7, -4, -2, 1), "armL": (12, 16, 4, 34, 20, 0, 0), "armR": (4, 16, 4, 28, 20, 0, 0), "clavL": (2, 0), "clavR": (2, 0), "ears": (12, 4, 12, 4), "tail": (136, 34, -4, -4)}),
            (0.40, {k: STAND[k] for k in ("hipsR", "spine", "gaze", "armL", "armR", "clavL", "clavR")} | {"ears": (0, 0, 0, 0), "tail": (128, 30, 0, 0)})]
    return keyed(keys, 0.40, base=STAND, lag=0.4), {"loop": False}


def knocked_out():
    """Rocked back, knees give way, and the storm lifts the limp body into a slow spin."""
    a = ref().ankle
    keys = [(0.0, {k: STAND[k] for k in ("hips", "hipsR", "spine", "gaze", "ankL", "ankR", "footL", "footR", "armL", "armR")}),
            (0.10, {"hipsR": (-12, 8, 0), "hips": (0, -0.03, 0.06), "spine": (-20, 10, 0), "gaze": (-26, 8, 6, 1), "armL": (40, 40, 0, 40, 20, 0, 0), "armR": (26, 46, 0, 36, 20, 0, 0), "fingL": "splay", "fingR": "splay", "ears": (30, 10, 30, 10), "jaw": (9,)}),
            (0.30, {"hipsR": (-4, 4, 0), "hips": (0.02, -0.14, 0.13), "spine": (4, 0, 4), "gaze": (10, -6, -10, 1), "ankL": (-0.11, a, -0.02), "ankR": (0.13, a, 0.20), "footL": STAND["footL"], "footR": (0, 14, 0), "armL": (22, 36, 0, 30, 20, 0, 0), "armR": (10, 40, 0, 26, 20, 0, 0)}),
            (0.58, {"hipsR": (8, -4, 0), "hips": (0.0, -0.42, 0.10), "spine": (26, -4, -4), "gaze": (30, 6, 12, 1), "ankL": (-0.13, a + 0.03, 0.04), "ankR": (0.14, a + 0.07, 0.30), "footL": (-20, -8, 0), "footR": (-52, 14, 0), "toeL": (20,), "toeR": (46,),
                    "armL": (12, 18, 0, 22, 20, 6, 0), "armR": (4, 20, 0, 18, 20, 6, 0), "fingL": "relaxed", "fingR": "relaxed", "tail": (60, 6, 0, 0), "ears": (30, 26, 30, 26), "jaw": (3,)}),
            (0.90, {"hipsR": (-10, 60, 8), "hips": (0, -0.12, 0.05), "spine": (-14, 6, 6), "gaze": (0, 0, 0, 0.0), "neck": (-14, 0, 6), "head": (-16, 0, 6), "ankL": (-0.18, a + 0.12, 0.02), "ankR": (0.16, a + 0.18, 0.16), "footL": (-46, 40, 0), "footR": (-50, 80, 0),
                    "armL": (34, 58, 0, 26, 20, 0, 0), "armR": (28, 62, 0, 22, 20, 0, 0), "toeL": (0,), "toeR": (0,)})]
    base = dict(STAND)
    n = 2.0
    h = ref().hip_height

    def lift(t, ch):
        """From 0.9 s the whole figure turns and rises; legs trail outside in."""
        if t < 0.90:
            return
        u = (t - 0.90) / (n - 0.90)
        turn = 60 + 400 * u ** 1.4
        up = 0.62 * u ** 1.5
        ch["hipsR"] = np.array([-10 - 22 * u, turn, 8 + 6 * math.sin(4 * u)])
        ch["hips"] = np.array([0.10 * math.sin(5 * u), -0.12 + 0.12 * u + up, 0.05 * (1 - u)])
        yaw = math.radians(turn - 38 * min(1, 2 * u))
        c, s = math.cos(yaw), math.sin(yaw)
        for k, x, z, y in (("ankL", -0.19, 0.12, 0.10), ("ankR", 0.17, 0.30, 0.20)):
            x, z = x * (1 + 0.5 * u), z * (1 + 0.4 * u)
            ch[k] = np.array([x * c - z * s, a + y + up * 0.92 + 0.05 * math.sin(7 * u + x * 9), x * s + z * c])
        for k, d in (("footL", -10), ("footR", 14)):
            ch[k] = np.array([-52, math.degrees(yaw) + d, 0])
        for k, d in (("armL", 0.0), ("armR", 1.7)):
            ch[k] = np.array([30 + 12 * math.sin(6 * u + d), 62 + 34 * u, 0, 26 + 10 * math.cos(5 * u + d), 20, 0, 0])
        ch["spine"] = np.array([-14 - 8 * u, 10 * math.sin(5 * u), 6 * math.sin(4 * u)])
        ch["tail"] = np.array([80 + 30 * u, 10, 14 * math.sin(8 * u), 12 * math.sin(8 * u + 1)])
    return keyed(keys, n, base=base, extra=lift, lag=0.6), {"loop": False}


def build():
    return {"idle": idle(), "idle_armed": idle_armed(), "crouch_idle": crouch_idle(), "jump": jump(), "fall": fall(), "land": land(), "skydive": skydive(), "glide": glide(),
            "aim_rifle": aim(RIFLE)(), "aim_pistol": aim(PISTOL)(), "aim_launcher": aim(LAUNCHER)(), "aim_melee": aim(MELEE, 2.0)(), "reload_rifle": reload_rifle(), "reload_pistol": reload_pistol(),
            "reload_shell": reload_shell(), "throw": throw(), "melee": melee(), "drink": drink(), "eat": eat(), "apply": apply(), "open": open_(), "hit": hit(), "knocked_out": knocked_out()}
