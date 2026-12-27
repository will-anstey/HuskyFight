"""Moves for the skin style "skates": long strides, crossovers, backward skating, crouched glide, idling on the blades and the hockey stop.

Feet are given relative to the moving body, because a blade glides along with it. psi is the foot's own phase: 0 when the blade
is set down, about a half when it starts to push, then it leaves the ice and comes back under the body. Left leads by half a cycle.
"""
import math

import numpy as np

from author import SHAPES, flip, pack, ref, solve, spline

TAU = 2 * math.pi


def keyed(keys, psi):
    return spline([k[0] for k in keys], [k[1:] for k in keys], psi % 1.0, loop=1.0)[0]


def wave(p, peak):
    return math.cos(TAU * (p - peak))


def stride(g):
    """keys of the right foot: psi, side (+ outwards), height, forward, toe out, toes up, edge (blade tilted under the body)."""
    n, r = g["frames"], ref()
    qs, hs = [], []
    head = math.radians(g.get("heading", 0))
    for i in range(n):
        ph = i / n
        ch = {}
        for s, sg, psi in (("L", -1, ph), ("R", 1, ph + 0.5)):
            k = keyed(g["foot"] if not isinstance(g["foot"], dict) else g["foot"][s], psi)
            side, up, fwd, out, toes, edge = k
            up = max(up, 0.0)
            c, d = math.cos(math.radians(edge)), math.sin(math.radians(edge))
            # Measured along the travel; blades point where it goes.
            x, z = side * sg, -fwd
            ch["ank" + s] = np.array([x * math.cos(head) - z * math.sin(head), up + r.ankle * c, x * math.sin(head) + z * math.cos(head)]) + np.array([g.get("shift", 0.0), 0, 0])
            ch["foot" + s] = (toes, out * sg + g.get("foot_yaw", 0.0), edge * sg)
            ch["toe" + s] = (0,)
            ch["knee" + s] = (g.get("knee_out", 6.0) + 0.25 * edge,)
            a = g["arms"]
            w = wave(ph if s == "L" else ph + 0.5, a.get("at", 0.62))
            e = wave(ph if s == "L" else ph + 0.5, a.get("at", 0.62) + 0.06)
            ch["arm" + s] = (a["flex"] + a["swing"] * w, a["out"] - a.get("cross", 0) * max(0, w) + a.get("flare", 0) * max(0, -w), a.get("twist", 8) + a.get("twist_swing", 8) * max(0, w),
                             a["elbow"] + a["elbow_swing"] * e, 8, 4 - 6 * w, 0)
            ch["clav" + s] = (2 * w, 9 * w)
            ch["fing" + s] = SHAPES[a.get("hand", "cradle")]
        at = g.get("at", 0.27)                                # middle of the glide on the left blade
        bob = g["bob"] * math.cos(2 * TAU * (ph - at))
        sway = -g["sway"] * wave(ph, at)
        ch["hips"] = np.array([sway + g.get("shift", 0.0), g["height"] + bob, -g.get("ahead", 0.0)])
        yaw, roll = -g["twist"] * wave(ph, at + 0.12), g["roll"] * wave(ph, at)
        base = g.get("pelvis_yaw", 0.0)
        bank = g.get("bank", 0.0)
        ch["hipsR"] = np.array([g["tilt"] + 1.5 * math.cos(2 * TAU * (ph - at)), base + yaw, roll + bank])
        ch["spine"] = np.array([g["lean"], -yaw * 1.9 - base * g.get("untwist", 0.95), -roll * 1.4 - bank * 0.7])
        ch["gaze"] = np.array([0.8 * math.cos(2 * TAU * (ph - at)), 0, 0, 1.0])
        ch["tail"] = (118 + 6 * bob * 40, 26, 10 * wave(ph, at + 0.1), 8 * wave(ph, at + 0.2))
        ch["ears"] = (14, 4, 14, 4)
        q, h = solve(ch)
        qs.append(q)
        hs.append(h)
    return pack(qs, hs)


# psi, side, height, forward, toe out, toes up, edge
FORWARD = [(0.00, 0.035, 0.004, 0.055, 3, 0, -4), (0.14, 0.050, 0.0, 0.050, 4, 0, -2), (0.32, 0.080, 0.0, 0.020, 9, 0, 4), (0.44, 0.160, 0.0, -0.055, 22, 0, 14),
           (0.55, 0.370, 0.0, -0.215, 34, -2, 27), (0.63, 0.510, 0.012, -0.365, 38, -14, 32), (0.71, 0.430, 0.105, -0.470, 30, -34, 24), (0.81, 0.215, 0.130, -0.360, 14, -30, 8), (0.91, 0.065, 0.062, -0.110, 4, -10, -2)]
SPRINT = [(0.00, 0.030, 0.004, 0.110, 6, 2, -4), (0.12, 0.045, 0.0, 0.085, 8, 0, 0), (0.28, 0.095, 0.0, 0.010, 16, 0, 8), (0.41, 0.225, 0.0, -0.130, 32, 0, 21),
          (0.51, 0.420, 0.0, -0.320, 42, -6, 32), (0.59, 0.530, 0.030, -0.500, 42, -26, 34), (0.68, 0.420, 0.200, -0.590, 30, -52, 22), (0.80, 0.185, 0.215, -0.350, 12, -38, 6), (0.91, 0.050, 0.100, 0.010, 5, -8, -2)]
# Backwards the blade carves a C outwards, comes back under the body and passes in front of the other.
BACK = [(0.00, 0.020, 0.0, 0.060, -6, 0, 0), (0.15, 0.090, 0.0, 0.010, -16, 0, 4), (0.32, 0.250, 0.0, -0.060, -10, 0, 16), (0.47, 0.390, 0.0, -0.020, 10, 0, 25),
        (0.60, 0.350, 0.0, 0.150, 24, 0, 18), (0.73, 0.180, 0.030, 0.270, 16, 4, 6), (0.86, 0.000, 0.045, 0.210, 2, 6, -4)]
# Crossovers, seen along the travel to the right: the outer blade steps over in front, the inner one pushes away underneath.
OUTER = [(0.00, -0.075, 0.003, 0.230, 0, 3, -14), (0.18, -0.050, 0.0, 0.120, 2, 0, -8), (0.36, 0.030, 0.0, -0.060, 8, 0, 6), (0.50, 0.150, 0.0, -0.270, 18, -4, 20),
         (0.60, 0.170, 0.050, -0.390, 16, -24, 14), (0.74, 0.060, 0.170, -0.210, 6, -20, 0), (0.88, -0.060, 0.110, 0.110, 0, 0, -12)]
INNER = [(0.00, 0.070, 0.003, 0.250, 0, 3, 12), (0.18, 0.050, 0.0, 0.130, -2, 0, 14), (0.36, -0.010, 0.0, -0.080, -6, 0, 18), (0.50, -0.110, 0.0, -0.330, -10, -8, 24),
         (0.60, -0.120, 0.045, -0.450, -8, -26, 16), (0.74, -0.020, 0.130, -0.240, -2, -18, 4), (0.88, 0.070, 0.085, 0.110, 0, 0, 8)]

RUNNER = dict(frames=36, speed=5.2, foot=FORWARD, height=-0.165, bob=0.016, sway=0.078, twist=8, roll=5, tilt=17, lean=21, ahead=0.030, knee_out=5,
              arms=dict(flex=12, swing=36, out=17, cross=13, flare=9, elbow=78, elbow_swing=16, twist=12, twist_swing=16))
RACER = dict(RUNNER, frames=26, speed=7.4, foot=SPRINT, height=-0.205, bob=0.020, sway=0.070, twist=12, roll=6, tilt=24, lean=27, ahead=0.060,
             arms=dict(flex=16, swing=56, out=15, cross=18, flare=12, elbow=80, elbow_swing=24, twist=10, twist_swing=20))
BACKWARD = dict(frames=34, speed=4.6, foot=BACK, heading=0, height=-0.180, bob=0.012, sway=0.060, twist=7, roll=5, tilt=6, lean=17, ahead=-0.035, knee_out=10,
                arms=dict(flex=26, swing=12, out=24, elbow=66, elbow_swing=8, twist=14))


def sideways(side):
    g = dict(frames=32, speed=4.8, heading=0, foot=None, height=-0.170, bob=0.014, sway=0.0, twist=9, roll=3, tilt=9, lean=14, ahead=0.0, knee_out=3,
             pelvis_yaw=50, foot_yaw=0.0, bank=-9, untwist=1.0, arms=dict(flex=20, swing=16, out=24, elbow=70, elbow_swing=8, twist=12))
    # The travel is to the right: along x. Keys give the distance along it as "forward".
    r = ref()
    n, qs, hs = g["frames"], [], []
    for i in range(n):
        ph = i / n
        ch = {}
        for s, keys, psi in (("L", OUTER, ph), ("R", INNER, ph + 0.5)):
            across, up, along, out, toes, edge = keyed(keys, psi)
            sg = -1 if s == "L" else 1
            up = max(up, 0)
            # across: + away from the other foot in the travel frame. Facing is to the left of the travel.
            ch["ank" + s] = np.array([along + 0.03, up + r.ankle * math.cos(math.radians(edge)), across * sg + (-0.04 if s == "L" else 0.05)])
            ch["foot" + s] = (toes, 74 + out * sg, edge * sg)
            ch["toe" + s] = (0,)
            ch["knee" + s] = (3 + 0.2 * edge,)
            a = g["arms"]
            w = wave(psi, 0.62)
            ch["arm" + s] = (a["flex"] + a["swing"] * w, a["out"], a["twist"], a["elbow"] + a["elbow_swing"] * w, 8, 4, 0)
            ch["fing" + s] = SHAPES["cradle"]
        yaw = -g["twist"] * wave(ph, 0.3)
        ch["hips"] = np.array([0.02 + 0.012 * math.cos(2 * TAU * ph), g["height"] + g["bob"] * math.cos(2 * TAU * (ph - 0.2)), 0.0])
        roll = g["roll"] * wave(ph, 0.25)
        ch["hipsR"] = np.array([g["tilt"] * 0.6, g["pelvis_yaw"] + yaw, g["bank"] + roll])
        ch["spine"] = np.array([g["lean"], -yaw - g["pelvis_yaw"], -g["bank"] * 0.6 - roll])
        ch["gaze"] = (0, 0, 0, 1.0)
        ch["tail"] = (122, 28, -8, 6 * wave(ph, 0.4))
        ch["ears"] = (10, 4, 10, 4)
        if side < 0:
            ch = flip(ch)
        q, h = solve(ch)
        qs.append(q)
        hs.append(h)
    a = pack(qs, hs)
    return np.roll(a, n // 2, 0) if side < 0 else a            # the left blade lands at phase 0 in both directions


def crouched():
    r = ref()
    n, qs, hs = 60, [], []
    for i in range(n):
        ph = i / n
        w, v = wave(ph, 0.25), wave(ph, 0.0)
        ch = {"hips": np.array([0.035 * w, -0.385 + 0.010 * math.cos(2 * TAU * ph), 0.02]), "hipsR": (21, 5 * v, 3 * w), "spine": (27, -6 * v, -4 * w), "gaze": (0, 0, 0, 1),
              "ankL": (-0.150, r.ankle, -0.075 - 0.055 * w), "ankR": (0.150, r.ankle, 0.045 + 0.055 * w), "footL": (0, -6 - 4 * w, -3), "footR": (0, 7 - 4 * w, 3), "kneeL": (12,), "kneeR": (12,),
              "armL": (34 + 6 * v, 20, 12, 74, 8, 4, 0), "armR": (34 - 6 * v, 20, 12, 74, 8, 4, 0), "fingL": SHAPES["cradle"], "fingR": SHAPES["cradle"], "tail": (112, 24, 8 * w, 6 * v), "ears": (12, 4, 12, 4)}
        q, h = solve(ch)
        qs.append(q)
        hs.append(h)
    return pack(qs, hs)


def idle(seconds=5.0, crouch=0.0):
    """Weight from blade to blade, each one rolling a little forwards and back."""
    r = ref()
    n, qs, hs = int(seconds * 30), [], []
    for i in range(n):
        ph = i / n
        w, v, u = wave(ph, 0.25), wave(2 * ph, 0.1), wave(ph, 0.08)
        b = wave(3 * ph, 0.3)
        ch = {"hips": np.array([0.034 * w, -0.062 - 0.008 * w * w + 0.003 * b, 0.012 * v]), "hipsR": (7 + 0.8 * v, 3.5 * u, 3.0 * w), "spine": (9 + 0.9 * b, -4.5 * u, -4.2 * w), "gaze": (0, 7 * wave(ph, 0.4), 0, 0.9),
              "ankL": (-0.128, r.ankle, -0.012 - 0.050 * wave(ph, 0.02)), "ankR": (0.128, r.ankle, 0.012 + 0.050 * wave(ph, 0.02)), "footL": (0, -11 - 3 * u, -3 - 2 * w), "footR": (0, 12 - 3 * u, 3 - 2 * w), "kneeL": (7,), "kneeR": (7,),
              "armL": (10 + 4 * u + b, 17, 10, 34 + 5 * v, 14, 6, 0), "armR": (10 - 4 * u + b, 17, 10, 36 - 5 * v, 14, 6, 0), "clavL": (0.8 * b, 2), "clavR": (0.8 * b, 2), "fingL": SHAPES["cradle"], "fingR": SHAPES["cradle"],
              "tail": (126, 30, 8 * w, 6 * u), "ears": (2, 0, 2, 0)}
        q, h = solve(ch)
        qs.append(q)
        hs.append(h)
    return pack(qs, hs)


def stop(side):
    """Both blades across the direction of travel, body thrown back against it, then up again. The travel was straight ahead."""
    r = ref()
    keys = [(0.00, 0.35, 0.35), (0.10, 1.0, 1.0), (0.30, 1.0, 0.85), (0.50, 0.70, 0.42), (0.72, 0.25, 0.12), (0.90, 0.0, 0.0)]        # time, turn, dig
    n, qs, hs = 27, [], []
    for i in range(n):
        t = i / 30
        turn, dig = (float(np.interp(t, [k[0] for k in keys], [k[j] for k in keys])) for j in (1, 2))
        turn, dig = turn * turn * (3 - 2 * turn), dig * dig * (3 - 2 * dig)
        ch = {"hips": np.array([0.02 * turn, -0.062 - 0.185 * dig, 0.215 * dig]), "hipsR": (7 - 4 * dig, 62 * turn, 13 * dig), "spine": (9 + 15 * dig, -58 * turn, -20 * dig), "gaze": (0, 0, 0, 1),
              # Turned to the right: the right blade is behind, the left one in front takes the pressure.
              "ankL": (-0.128 + 0.150 * turn, r.ankle * (1 - 0.10 * dig), -0.012 - 0.235 * dig - 0.03 * turn), "ankR": (0.128 - 0.055 * turn, r.ankle * (1 - 0.10 * dig), 0.012 + 0.110 * turn - 0.02 * dig),
              "footL": (0, -11 + 95 * turn, -3 + 27 * dig), "footR": (0, 12 + 68 * turn, 3 + 21 * dig), "kneeL": (7 - 4 * turn,), "kneeR": (7,),
              "armL": (10 + 26 * dig, 17 + 22 * dig, 10, 34 + 30 * dig, 14, 6, 0), "armR": (10 + 4 * dig, 17 + 34 * dig, 10, 36 + 26 * dig, 14, 6, 0), "fingL": SHAPES["cradle"], "fingR": SHAPES["cradle"],
              "tail": (126 - 30 * dig, 30, -14 * turn, 0), "ears": (2 + 18 * dig, 4, 2 + 18 * dig, 4)}
        if side < 0:
            ch = flip(ch)
        q, h = solve(ch)
        qs.append(q)
        hs.append(h)
    return pack(qs, hs)


def build():
    loop = lambda a, speed=None: (a, {"loop": True, **({"speed": speed} if speed else {})})
    return {"skate_f": loop(stride(RUNNER), RUNNER["speed"]), "skate_b": loop(stride(BACKWARD), BACKWARD["speed"]), "skate_l": loop(sideways(-1), 4.8), "skate_r": loop(sideways(1), 4.8),
            "skate_sprint": loop(stride(RACER), RACER["speed"]), "skate_crouch": loop(crouched(), 2.6), "skate_idle": loop(idle()), "skate_stop_l": (stop(-1), {"loop": False}), "skate_stop_r": (stop(1), {"loop": False})}
