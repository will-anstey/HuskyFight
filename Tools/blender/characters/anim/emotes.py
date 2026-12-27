"""Emotes, victory and the menu idle. All moves are our own.

emote_dance is "the Zamboni": steer the ice resurfacer left and right, two hockey stops, scoop the snow and throw it in the air.
"""
import math

import numpy as np

from actions import STAND, TAU, breathe
from author import keyed, ref

A = lambda: ref().ankle


def both(x, y, z, point, palm, **k):
    """Mirrored hand targets."""
    p, q = np.asarray(point, float), np.asarray(palm, float)
    return dict({"handR": (x, y, z), "handL": (-x, y, z), "pointR": p, "pointL": p * [-1, 1, 1], "palmR": q, "palmL": q * [-1, 1, 1], "ikL": 1, "ikR": 1}, **k)


def wave():
    a = A()
    hip = {"handL": (-0.235, 1.035, 0.005), "pointL": (0.55, -0.55, -0.62), "palmL": (0.80, 0.35, 0.45), "elbL": (-1, 0.1, 0.35), "ikL": 1, "fingL": "relaxed"}
    keys = [(0.0, {"hips": STAND["hips"], "hipsR": (1, 0, 0), "spine": (1, 0, 0), "gaze": (1, 0, 0, 1), "ikR": 0, "ikL": 0, "handR": (0.26, 0.95, -0.12), "pointR": (0, -0.9, -0.4), "palmR": (-0.9, 0, 0)}),
            (0.22, {"hips": (-0.01, -0.045, 0.01), "hipsR": (3, -3, -2), "spine": (6, -5, -3), "gaze": (6, 2, -3, 1), "handR": (0.34, 1.12, -0.26), "pointR": (0.2, 0.1, -1), "palmR": (-0.5, -0.8, 0), "ikR": 1, "ears": (10, 0, 10, 0), "tail": (118, 24, -8, -6)}),
            (0.50, dict(hip, hips=(-0.045, -0.018, 0.0), hipsR=(0, 4, -5), spine=(-4, 3, 9), gaze=(-5, 3, 6, 1), handR=(0.46, 1.80, -0.16), pointR=(0.10, 1, -0.05), palmR=(0, 0.05, -1), elbR=(1, -0.5, 0.1), fingR="splay", clavR=(6, 0),
                         ears=(-10, 0, -10, 0), tail=(142, 38, 10, 10))),
            (2.05, dict(hip, ikR=1, hips=(-0.045, -0.018, 0.0), hipsR=(0, 4, -5), spine=(-3, 3, 8), gaze=(-4, 3, 6, 1), handR=(0.46, 1.79, -0.17), pointR=(0.10, 1, -0.05), palmR=(0, 0.05, -1), fingR="splay", clavR=(6, 0))),
            (2.35, {"ikR": 1, "handR": (0.36, 1.35, -0.30), "pointR": (0.1, 0.5, -0.9), "palmR": (-0.3, -0.7, -0.6), "fingR": "relaxed", "hips": (-0.01, -0.02, 0), "hipsR": (1, 0, -1), "spine": (3, 0, 1), "gaze": (3, 0, 1, 1), "clavR": (0, 0), "ikL": 0.4}),
            (2.70, {"handR": (0.26, 0.95, -0.10), "pointR": (0, -0.95, -0.3), "palmR": (-0.9, 0, 0), "ikR": 0, "ikL": 0, "hips": STAND["hips"], "hipsR": (1, 0, 0), "spine": (1, 0, 0), "gaze": (1, 0, 0, 1), "ears": (0, 0, 0, 0), "tail": (128, 30, 0, 0)})]

    def shake(t, ch):
        k = min(1, max(0, (t - 0.48) / 0.18)) * min(1, max(0, (2.12 - t) / 0.22))
        s = math.sin(TAU * 2.2 * (t - 0.5))
        lag = math.sin(TAU * 2.2 * (t - 0.5) - 0.7)
        ch["handR"] = np.asarray(ch["handR"], float) + np.array([0.115 * s, -0.030 * s * s, 0]) * k
        ch["pointR"] = np.asarray(ch["pointR"], float) + np.array([0.60 * lag, 0, 0]) * k
        ch["spine"] = np.asarray(ch["spine"], float) + np.array([0, 0, 2.2 * lag]) * k
        ch["hips"] = np.asarray(ch["hips"], float) + np.array([0, 0.010 * abs(s), 0]) * k
        ch["tail"] = np.asarray(ch["tail"], float) + np.array([0, 0, 20 * math.sin(TAU * 3.3 * t), 16 * math.sin(TAU * 3.3 * t - 1)]) * k
    return keyed(keys, 2.7, base=STAND, extra=shake, lag=0.5), {"loop": False}


def dance():
    """Eight beats at 120 a minute."""
    a, beat = A(), 0.5
    drive = dict(hipsR=(16, 0, 0), spine=(8, 0, 0), gaze=(2, 0, 0, 1), fingL="fist", fingR="fist", elbL=(-0.9, -0.5, 0.1), elbR=(0.9, -0.5, 0.1), ikL=1, ikR=1)
    base = dict(STAND, **drive)
    w = 0.19
    foot = lambda lx, rx, lz=0.0, rz=0.0, ly=0.0, ry=0.0: {"ankL": (lx, a + ly, lz), "ankR": (rx, a + ry, rz)}
    keys = [
        # steer left: step out, close
        (0.00, dict(foot(-0.20, 0.20), hips=(0.02, -0.21, 0.09), hipsR=(17, 0, 3), spine=(8, 0, -2), gaze=(2, 0, 0, 1), footL=(0, -14, 0), footR=(0, 14, 0), ears=(4, 0, 4, 0))),
        (0.22, dict(foot(-0.30, 0.20, ly=0.075), hips=(-0.04, -0.17, 0.09), hipsR=(16, -8, -4), spine=(8, 0, 4), gaze=(3, -14, -5, 1))),
        (0.40, dict(foot(-0.40, 0.20), hips=(-0.12, -0.23, 0.09), hipsR=(18, -12, -6), spine=(9, -4, 7), gaze=(4, -20, -8, 1), ears=(2, 6, 10, -4))),
        (0.68, dict(foot(-0.40, 0.06, ry=0.075), hips=(-0.17, -0.17, 0.09), hipsR=(15, -8, -2), spine=(7, -4, 2))),
        (0.86, dict(foot(-0.40, 0.00), hips=(-0.20, -0.23, 0.09), hipsR=(18, -6, 0), spine=(9, -2, 0), gaze=(3, -10, 0, 1))),
        # and back to the right
        (1.18, dict(foot(-0.40, 0.12, ry=0.075), hips=(-0.14, -0.17, 0.09), hipsR=(16, 8, 4), spine=(8, 0, -4), gaze=(3, 14, 5, 1))),
        (1.36, dict(foot(-0.40, 0.22), hips=(-0.06, -0.23, 0.09), hipsR=(18, 12, 6), spine=(9, 4, -7), gaze=(4, 20, 8, 1), ears=(10, -4, 2, 6))),
        (1.64, dict(foot(-0.26, 0.22, ly=0.075), hips=(0.0, -0.17, 0.09), hipsR=(15, 8, 2), spine=(7, 4, -2), footL=(0, -14, 0), footR=(0, 14, 0))),
        (1.84, dict(foot(-0.18, 0.22), hips=(0.02, -0.24, 0.07), hipsR=(18, 0, 0), spine=(10, 0, 0), gaze=(3, 6, 0, 1))),
        # hockey stop: hop, both blades sideways, spray to the left
        (1.99, dict(foot(-0.18, 0.20, ly=0.09, ry=0.09), hips=(0.0, -0.02, 0.02), hipsR=(6, 30, 0), spine=(2, -14, 0), footL=(-10, 24, 0), footR=(-10, 36, 0), ears=(-12, 4, -12, 4))),
        (2.10, dict(foot(-0.14, 0.20, lz=-0.13, rz=0.11), hips=(0.02, -0.27, 0.03), hipsR=(12, 58, 10), spine=(6, -46, -20), gaze=(3, -6, -6, 1), footL=(0, 58, 8), footR=(0, 62, 8), ears=(22, 8, 22, 8), tail=(112, 18, -22, -16))),
        (2.34, dict(foot(-0.14, 0.20, lz=-0.13, rz=0.11), hips=(0.03, -0.24, 0.03), hipsR=(12, 54, 9), spine=(6, -44, -18), footL=(0, 58, 6), footR=(0, 62, 6), tail=(132, 32, 6, 8))),
        # the other side
        (2.48, dict(foot(-0.19, 0.18, ly=0.09, ry=0.09), hips=(0.0, -0.03, 0.02), hipsR=(6, 0, 0), spine=(2, 0, 0), footL=(-10, 0, 0), footR=(-10, 0, 0), ears=(-12, 4, -12, 4))),
        (2.60, dict(foot(-0.20, 0.14, lz=0.11, rz=-0.13), hips=(-0.02, -0.27, 0.03), hipsR=(12, -58, -10), spine=(6, 46, 20), gaze=(3, 6, 6, 1), footL=(0, -62, -8), footR=(0, -58, -8), ears=(22, 8, 22, 8), tail=(112, 18, 22, 16))),
        (2.84, dict(foot(-0.20, 0.14, lz=0.11, rz=-0.13), hips=(-0.03, -0.24, 0.03), hipsR=(12, -54, -9), spine=(6, 44, 18), footL=(0, -62, -6), footR=(0, -58, -6), tail=(132, 32, -6, -8))),
        # scoop
        (3.00, dict(foot(-0.20, 0.20, ly=0.05), hips=(0.0, -0.20, 0.05), hipsR=(22, 0, 0), spine=(24, 0, 0), gaze=(24, 0, 0, 1), footL=(-6, -14, 0), footR=(0, 14, 0))),
        (3.18, dict(foot(-0.21, 0.21), hips=(0.0, -0.33, 0.07), hipsR=(34, 0, 0), spine=(36, 0, 0), gaze=(42, 0, 0, 1), footL=(0, -14, 0), footR=(0, 14, 0), ears=(14, 0, 14, 0), tail=(100, 14, 0, 0))),
        # throw it up
        (3.44, dict(foot(-0.21, 0.21, ly=0.055, ry=0.055), hips=(0.0, 0.035, -0.02), hipsR=(-2, 0, 0), spine=(-13, 0, 0), gaze=(-24, 0, 0, 1), footL=(-34, -14, 0), footR=(-34, 14, 0), toeL=(34,), toeR=(34,), ears=(-14, 0, -14, 0), tail=(146, 38, 8, 8))),
        (3.66, dict(foot(-0.21, 0.21, ly=0.045, ry=0.045), hips=(0.0, 0.02, 0.0), hipsR=(0, 0, 0), spine=(-9, 0, 0), gaze=(-18, 0, 0, 1), footL=(-29, -14, 0), footR=(-29, 14, 0), toeL=(29,), toeR=(29,))),
        (3.86, dict(foot(-0.20, 0.20), hips=(0.01, -0.12, 0.05), hipsR=(12, 0, 1), spine=(5, 0, 0), gaze=(0, 0, 0, 1), footL=(0, -14, 0), footR=(0, 14, 0), toeL=(0,), toeR=(0,)))]

    def hands(t, ch):
        """Wheel while driving, arms wide in the stops, scoop and toss."""
        seg = lambda a0, a1: max(0.0, min(1.0, (t - a0) / (a1 - a0)))
        s = lambda x: x * x * (3 - 2 * x)
        turn = -62 * s(seg(0.05, 0.42)) + 62 * s(seg(0.80, 1.02)) + 62 * s(seg(1.05, 1.40)) - 62 * s(seg(1.62, 1.90))
        hx = float(np.asarray(ch["hips"])[0])
        hy = float(np.asarray(ch["hips"])[1])
        th = math.radians(turn)
        wheel = {}
        for k, sg in (("R", 1), ("L", -1)):
            ang = th + (0 if sg > 0 else math.pi)
            x, y = w * math.cos(ang), -w * math.sin(ang)
            wheel[k] = (np.array([hx + x, 1.27 + hy * 0.75 + y * 0.80, -0.36 - y * 0.42]), np.array([-0.15 * sg - 0.5 * math.sin(th) * 0, 0.45, -0.85]), np.array([-0.85 * sg, -0.35, -0.2]))
        yaw = 1 if t < 2.42 else -1
        wide = {"R": (np.array([0.62, 1.12 + 0.16 * yaw, -0.16 - 0.10 * yaw]), np.array([0.85, -0.05, -0.45]), np.array([0, -1, 0.1])),
                "L": (np.array([-0.62, 1.12 - 0.16 * yaw, -0.16 + 0.10 * yaw]), np.array([-0.85, -0.05, -0.45]), np.array([0, -1, 0.1]))}
        scoop = {k: (np.array([0.10 * sg, 0.34, -0.46]), np.array([-0.25 * sg, -0.35, -0.9]), np.array([-0.45 * sg, 0.80, -0.2])) for k, sg in (("R", 1), ("L", -1))}
        toss = {k: (np.array([0.36 * sg, 1.94, -0.26]), np.array([0.35 * sg, 0.93, -0.1]), np.array([-0.1 * sg, 0.25, -0.95])) for k, sg in (("R", 1), ("L", -1))}
        k1, k2, k3, k4 = s(seg(1.88, 2.08)), s(seg(2.86, 3.14)), s(seg(3.20, 3.44)), s(seg(3.70, 4.0))
        for side in "RL":
            out = []
            for i in range(3):
                v = wheel[side][i] * (1 - k1) + wide[side][i] * k1
                v = v * (1 - k2) + scoop[side][i] * k2
                v = v * (1 - k3) + toss[side][i] * k3
                v = v * (1 - k4) + wheel[side][i] * k4
                out.append(v)
            # The throw travels in front of the body, not through it.
            out[0] = out[0] + np.array([0, 0, -0.16 * math.sin(math.pi * k3)]) + np.array([0, 0.10 * math.sin(math.pi * k4), -0.10 * math.sin(math.pi * k4)])
            ch["hand" + side], ch["point" + side], ch["palm" + side] = out
            ch["fing" + side] = "fist" if (t < 1.86 or t > 3.90) else ("cup" if 2.95 < t < 3.36 else "splay")
        p = TAU * t / beat
        ch["tail"] = np.asarray(ch.get("tail", (128, 30, 0, 0)), float) + [0, 0, 16 * math.sin(p), 14 * math.sin(p - 0.9)]
        # Double-time bounce while driving.
        if t < 1.9:
            ch["hips"] = np.asarray(ch["hips"], float) + [0, 0.018 * math.cos(2 * p) * min(1, (1.9 - t) / 0.2), 0]
    return keyed(keys, 4.0, loop=True, base=base, extra=hands, lag=0.4), {"loop": True}


def howl():
    a = A()
    keys = [(0.0, dict(hips=STAND["hips"], hipsR=(1, 0, 0), spine=(1, 0, 0), gaze=(1, 0, 0, 1), ikL=0, ikR=0, jaw=(0,), clavL=(-1, 0), clavR=(-1, 0))),
            (0.55, dict({k: v for k, v in both(0.14, -0.20, -0.24, (-0.10, 0.80, -0.58), (-0.80, 0.05, 0.55)).items() if k[:2] != "ik"}, hips=(0, -0.10, 0.03), hipsR=(10, 0, 0), spine=(14, 0, 0), gaze=(20, 0, 0, 1), armL=(-16, 20, 0, 36, 10, 0, 0), armR=(-16, 20, 0, 36, 10, 0, 0), ikL=0, ikR=0, clavL=(10, -8), clavR=(10, -8), jaw=(6,), ears=(12, 6, 12, 6), tail=(104, 16, 0, 0))),
            (0.95, dict(both(0.084, -0.075, -0.150, (-0.10, 0.80, -0.58), (-0.80, 0.05, 0.55), spaceL="head", spaceR="head"), hips=(0, -0.03, -0.02), hipsR=(-5, 0, 0), spine=(-14, 0, 0), gaze=(-38, 0, 0, 1), elbL=(-0.95, -0.3, -0.1), elbR=(0.95, -0.3, -0.1), clavL=(6, 4), clavR=(6, 4),
                        fingL="cup", fingR="cup", jaw=(26,), ears=(52, 8, 52, 8), tail=(150, 40, 0, 0))),
            (1.60, dict(both(0.080, -0.070, -0.145, (-0.10, 0.80, -0.58), (-0.80, 0.05, 0.55)), hips=(0, 0.012, -0.03), hipsR=(-7, 0, 0), spine=(-19, 0, 0), gaze=(-50, 0, 0, 1), jaw=(30,), footL=(-18, -11, 0), footR=(-18, 11, 0), toeL=(18,), toeR=(18,),
                        ankL=(-0.108, a + 0.030, -0.015), ankR=(0.108, a + 0.030, 0.015))),
            (2.45, dict(both(0.080, -0.070, -0.145, (-0.10, 0.80, -0.58), (-0.80, 0.05, 0.55)), hips=(0, 0.008, -0.03), hipsR=(-7, 0, 0), spine=(-19, 0, 0), gaze=(-47, 0, 0, 1), jaw=(20,), footL=(-15, -11, 0), footR=(-15, 11, 0), toeL=(15,), toeR=(15,),
                        ankL=(-0.108, a + 0.025, -0.015), ankR=(0.108, a + 0.025, 0.015), ears=(50, 8, 50, 8))),
            (2.78, dict(hips=(0, -0.075, 0.0), hipsR=(8, 0, 0), spine=(13, 0, 0), gaze=(13, 0, 0, 1), ikL=0, ikR=0, jaw=(4,), footL=(0, -11, 0), footR=(0, 11, 0), toeL=(0,), toeR=(0,), ankL=STAND["ankL"], ankR=STAND["ankR"],
                        fingL="relaxed", fingR="relaxed", clavL=(-3, 0), clavR=(-3, 0), ears=(4, 0, 4, 0), tail=(128, 30, 0, 0), armL=(6, 14, 4, 26, 20, 6, 0), armR=(6, 14, 4, 26, 20, 6, 0))),
            (3.50, dict(ikL=0, ikR=0, hips=STAND["hips"], hipsR=(1, 0, 0), spine=(1, 0, 0), gaze=(1, 0, 0, 1), jaw=(0,), clavL=(-1, 0), clavR=(-1, 0), armL=STAND["armL"], armR=STAND["armR"], ears=(0, 0, 0, 0)))]

    def tremble(t, ch):
        k = max(0, min(1, (t - 1.0) / 0.3)) * max(0, min(1, (2.5 - t) / 0.2))
        v = math.sin(TAU * 5.5 * t)
        ch["gaze"] = np.asarray(ch["gaze"], float) + np.array([1.3 * v, 0, 1.0 * math.sin(TAU * 2.6 * t), 0]) * k
        ch["jaw"] = np.asarray(ch["jaw"], float) + 3.5 * v * k
        ch["spine"] = np.asarray(ch["spine"], float) + np.array([0.6 * v, 0, 0]) * k
        ch["tail"] = np.asarray(ch["tail"], float) + np.array([2 * v, 0, 0, 3 * v]) * k
        # Shakes the snow off like a wet dog, from the head down.
        q = max(0, min(1, (t - 2.72) / 0.12)) * max(0, min(1, (3.36 - t) / 0.3))
        f = TAU * 4.6 * (t - 2.72)
        ch["gaze"] = np.asarray(ch["gaze"], float) + np.array([0, 24 * math.sin(f), 13 * math.sin(f + 0.5), 0]) * q
        ch["spine"] = np.asarray(ch["spine"], float) + np.array([0, -11 * math.sin(f - 0.8), 0]) * q
        ch["hipsR"] = np.asarray(ch["hipsR"], float) + np.array([0, 5 * math.sin(f - 1.6), 0]) * q
        ch["ears"] = np.asarray(ch["ears"], float) + np.array([10 * math.sin(f), 22 * math.sin(f - 0.8), -10 * math.sin(f), -22 * math.sin(f - 0.8)]) * q
        ch["tail"] = np.asarray(ch["tail"], float) + np.array([0, 0, 26 * math.sin(f - 2.2), 20 * math.sin(f - 3.0)]) * q
    return keyed(keys, 3.5, base=STAND, extra=tremble, lag=0.6), {"loop": False, "events": [{"time": 0.92, "name": "howl"}]}


def victory():
    """Top Dog: heaves an imaginary trophy overhead, shows it to both stands, then a stick-ride celebration with one knee up."""
    a = A()
    cup = lambda x, y, z, tilt=0.0, **k: dict({"handR": (x + 0.150, y + 0.10 * tilt, z), "handL": (x - 0.150, y - 0.10 * tilt, z), "pointR": (-0.15, 0.80, -0.55), "pointL": (0.15, 0.80, -0.55), "palmR": (-0.95, 0.10, -0.1), "palmL": (0.95, 0.10, -0.1), "ikL": 1, "ikR": 1}, **k)
    feet = lambda ly=0.0, ry=0.0, lp=0.0, rp=0.0: {"ankL": (-0.15, a + ly, -0.02), "ankR": (0.15, a + ry, 0.02), "footL": (lp, -14, 0), "footR": (rp, 14, 0), "toeL": (max(0, -lp),), "toeR": (max(0, -rp),)}
    keys = [(0.00, dict(feet(), **cup(0, 1.02, -0.34), hips=(0, -0.17, 0.03), hipsR=(14, 0, 0), spine=(18, 0, 0), gaze=(18, 0, 0, 1), clavL=(0, 6), clavR=(0, 6), jaw=(0,), ears=(6, 0, 6, 0), tail=(112, 22, 0, 0))),
            (0.24, dict(feet(0.11, 0.11, -42, -42), **cup(0, 1.62, -0.36), hips=(0, 0.10, -0.01), hipsR=(0, 0, 0), spine=(-6, 0, 0), gaze=(-14, 0, 0, 1), jaw=(16,), ears=(-14, 4, -14, 4), tail=(96, 12, 0, 0))),
            (0.42, dict(feet(), **cup(0, 1.98, -0.17), hips=(0, -0.10, 0.0), hipsR=(5, 0, 0), spine=(-6, 0, 0), gaze=(-24, 0, 0, 1), clavL=(16, 0), clavR=(16, 0), jaw=(20,), ears=(22, 6, 22, 6), tail=(150, 40, 0, 0))),
            (0.62, dict(feet(0.0, 0.0), **cup(-0.03, 2.00, -0.15, 0.3), hips=(-0.03, -0.015, 0.0), hipsR=(2, -9, -3), spine=(-8, -16, 3), gaze=(-20, -14, 4, 1), jaw=(14,))),
            (1.08, dict(feet(), **cup(-0.09, 1.99, -0.17, 0.5), hips=(-0.05, -0.02, 0.0), hipsR=(2, -14, -4), spine=(-7, -24, 5), gaze=(-10, -30, 6, 1), jaw=(8,), ears=(0, 8, 0, -4))),
            (1.54, dict(feet(), **cup(0.09, 1.99, -0.17, -0.5), hips=(0.05, -0.02, 0.0), hipsR=(2, 14, 4), spine=(-7, 24, -5), gaze=(-10, 30, -6, 1), jaw=(12,), ears=(0, -4, 0, 8))),
            (1.88, dict(feet(), **cup(0, 1.72, -0.32, 0.0), hips=(0.02, -0.07, 0.0), hipsR=(6, 2, 0), spine=(4, 2, 0), gaze=(-4, 0, 0, 1), clavL=(4, 6), clavR=(4, 6), jaw=(6,), fingL="cup", fingR="cup")),
            # knee up, elbow drive
            (2.14, dict(ankL=(-0.15, a, -0.02), footL=(0, -14, 0), ankR=(0.13, a + 0.42, -0.15), footR=(-24, 8, 0), hips=(-0.09, -0.06, -0.01), hipsR=(-4, 10, 6), spine=(9, 16, -4), gaze=(2, 10, -4, 1), handR=(0.30, 1.52, -0.26), pointR=(-0.1, 0.96, -0.25), palmR=(-0.85, 0, 0.5), ikR=1,
                        handL=(-0.34, 1.16, -0.18), pointL=(0.15, -0.3, -0.95), palmL=(0.9, -0.2, 0.1), ikL=1, fingL="fist", fingR="fist", jaw=(16,), ears=(-10, 0, -10, 0), tail=(142, 36, 12, 10))),
            (2.36, dict(handR=(0.27, 1.12, -0.18), pointR=(-0.1, 0.80, -0.6), ankR=(0.13, a + 0.47, -0.17), hips=(-0.09, -0.09, 0.0), hipsR=(-2, 6, 5), spine=(17, 2, -6), gaze=(6, 6, -4, 1), ears=(16, 4, 16, 4), tail=(120, 26, -14, -12))),
            (2.58, dict(handR=(0.30, 1.54, -0.26), pointR=(-0.1, 0.96, -0.25), ankR=(0.13, a + 0.41, -0.15), hips=(-0.09, -0.05, -0.01), hipsR=(-4, 10, 6), spine=(8, 16, -4), gaze=(1, 10, -4, 1), ears=(-10, 0, -10, 0), tail=(142, 36, 12, 10))),
            (2.80, dict(handR=(0.27, 1.12, -0.18), pointR=(-0.1, 0.80, -0.6), ankR=(0.13, a + 0.47, -0.17), hips=(-0.09, -0.09, 0.0), hipsR=(-2, 6, 5), spine=(17, 2, -6), gaze=(6, 6, -4, 1), jaw=(8,), tail=(120, 26, -14, -12))),
            (3.10, dict(ankR=(0.15, a + 0.05, 0.0), footR=(-8, 14, 0), hips=(-0.02, -0.06, 0.0), hipsR=(6, 2, 1), spine=(8, 0, 0), gaze=(4, 0, 0, 1), handR=(0.24, 1.25, -0.30), pointR=(-0.15, 0.4, -0.9), palmR=(-0.95, 0.1, -0.1), handL=(-0.24, 1.18, -0.30), pointL=(0.15, 0.4, -0.9), palmL=(0.95, 0.1, -0.1), jaw=(2,))),
            (3.30, dict(feet(), hips=(0, -0.11, 0.02)))]

    def shake(t, ch):
        k = max(0, min(1, (t - 0.45) / 0.15)) * max(0, min(1, (1.75 - t) / 0.2))
        s = math.sin(TAU * 3.2 * t)
        for h in ("handL", "handR"):
            ch[h] = np.asarray(ch[h], float) + np.array([0, 0.034 * s, 0]) * k
        ch["hips"] = np.asarray(ch["hips"], float) + np.array([0, 0.012 * s, 0]) * k
        ch["tail"] = np.asarray(ch["tail"], float) + np.array([0, 0, 24 * math.sin(TAU * 2.5 * t), 18 * math.sin(TAU * 2.5 * t - 0.9)]) * max(k, 0.35)
    return keyed(keys, 3.6, loop=True, base=dict(STAND, elbL=(-0.95, -0.3, 0.2), elbR=(0.95, -0.3, 0.2), fingL="cup", fingR="cup"), extra=shake, lag=0.5), {"loop": True}


def menu_idle():
    """Weight on one leg, a look over the shoulder, then blows into cold hands, rubs them and settles again."""
    a = A()
    rest = dict(hips=(0.045, -0.018, 0.005), hipsR=(0, 6, 5), spine=(1, -4, -7), gaze=(1, -2, 1, 1))
    base = dict(STAND, ankL=(-0.165, a, -0.085), ankR=(0.085, a, 0.035), footL=(0, -24, 0), footR=(0, 12, 0), kneeL=(9,), armL=(5, 11, 4, 22, 22, 8, 0), armR=(-1, 8, 4, 20, 22, 8, 0), elbL=(-0.9, -0.55, 0.1), elbR=(0.9, -0.55, 0.1), **rest)
    blow = both(0.060, 1.460, -0.265, (-0.62, 0.72, -0.30), (-0.45, 0.10, 0.88))
    away = {k: v for k, v in both(0.17, 1.12, -0.27, (-0.35, -0.1, -0.93), (-0.75, 0, 0.6)).items() if k[:2] != "ik"}
    keys = [(0.0, dict(rest, ikL=0, ikR=0, ears=(0, 0, 0, 0), tail=(130, 32, 6, 5), fingL="relaxed", fingR="relaxed", **away)),
            (1.1, dict(gaze=(0, -30, 2, 1), spine=(0, -14, -6), hipsR=(0, 2, 5), ears=(-6, -4, 6, 10))),
            (2.0, dict(gaze=(-1, -33, 3, 1), spine=(0, -15, -6), tail=(134, 34, -10, -9))),
            (2.7, dict(gaze=(3, -4, 0, 1), spine=(3, -3, -6), hipsR=(1, 6, 4), ikL=0, ikR=0, ears=(4, 0, 0, 0), **away)),
            (3.25, dict(blow, gaze=(9, 0, 0, 1), spine=(8, -2, -5), clavL=(7, 5), clavR=(7, 5), fingL="cup", fingR="cup", jaw=(4,), ears=(12, 4, 12, 4), hips=(0.035, -0.030, 0.0))),
            (4.05, dict(blow, gaze=(12, 0, 0, 1), spine=(10, -2, -5), clavL=(8, 6), clavR=(8, 6), jaw=(7,), hips=(0.035, -0.034, 0.0))),
            (4.35, dict(both(0.085, 1.300, -0.285, (-0.60, 0.40, -0.68), (-0.62, 0.0, 0.78)), gaze=(8, 3, 0, 1), spine=(6, -2, -5), clavL=(2, 3), clavR=(2, 3), jaw=(0,), fingL="flat", fingR="flat", ears=(0, 0, 0, 0))),
            (5.35, dict(both(0.085, 1.300, -0.285, (-0.60, 0.40, -0.68), (-0.62, 0.0, 0.78)), gaze=(4, 9, 0, 1), spine=(5, 0, -5), ikL=1, ikR=1, tail=(126, 30, 12, 10))),
            (6.05, dict(rest, ikL=0, ikR=0, gaze=(-3, 12, -2, 1), spine=(-4, 4, -6), clavL=(9, -6), clavR=(9, -6), fingL="relaxed", fingR="relaxed", ears=(-8, 2, -4, -2), **away)),
            (6.60, dict(gaze=(2, 8, 0, 1), spine=(1, 1, -7), clavL=(-3, 0), clavR=(-3, 0), tail=(130, 32, -6, -5))),
            (7.40, dict(rest, gaze=(1, 0, 1, 1), clavL=(-1, 0), clavR=(-1, 0)))]

    def rub(t, ch):
        k = max(0, min(1, (t - 4.35) / 0.12)) * max(0, min(1, (5.4 - t) / 0.12))
        s = math.sin(TAU * 4.0 * t)
        ch["handL"] = np.asarray(ch["handL"], float) + np.array([0, 0.022 * s, -0.022 * s]) * k
        ch["handR"] = np.asarray(ch["handR"], float) + np.array([0, -0.022 * s, 0.022 * s]) * k
        ch["spine"] = np.asarray(ch["spine"], float) + np.array([0, 0.9 * s, 0]) * k
        breathe(4.0, 1.0, 0.003)(t, ch)
    return keyed(keys, 8.0, loop=True, base=base, extra=rub), {"loop": True}


def build():
    return {"victory": victory(), "emote_wave": wave(), "emote_dance": dance(), "emote_howl": howl(), "menu_idle": menu_idle()}
