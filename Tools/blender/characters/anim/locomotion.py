"""Walks, runs, strafes, sprint and crouch walks.

Every gait is a cycle of two steps with the left contact at phase 0 and the right one half a cycle later, so clips can be
blended by phase. In stance the foot is pinned to ground that moves backwards at exactly the clip's speed, so it cannot slide.
"""
import math

import numpy as np

from author import FPS, SHAPES, pack, ref, solve, spline

TAU = 2 * math.pi


def wave(phase, peak, power=1.0):
    """Cosine that peaks (+1) at the given phase. power above 1 sharpens both extremes."""
    c = math.cos(TAU * (phase - peak))
    return math.copysign(abs(c) ** (1 / power), c) if power != 1 else c


class Foot:
    """Path of one ankle over the cycle, in game axes. psi is the foot's own phase, 0 at contact."""

    def __init__(self, g, side):
        r = ref()
        self.g, self.sg = g, side
        self.stride = g["speed"] * g["frames"] / FPS
        self.duty = g["duty"]
        ang = math.radians(g.get("heading", 0))                    # direction of travel relative to the facing, + right
        self.m = np.array([math.sin(ang), 0, -math.cos(ang)])
        self.side = np.array([math.cos(ang), 0, math.sin(ang)])    # to the right of travel
        self.yaw = g.get("foot_yaw", 7 * side) if not isinstance(g.get("foot_yaw"), (tuple, list)) else g["foot_yaw"][0 if side < 0 else 1]
        f = math.radians(self.yaw)
        self.ff = np.array([math.sin(f), 0, -math.cos(f)])
        self.track = g.get("track", 0.05) * side + g.get("track_shift", 0.0)
        self.lead = g["lead"] + (g.get("lead_split", 0.0) * side)
        self.pitch_keys = g["pitch"]
        self.toe_keys = g.get("toe")
        ps = np.linspace(0, self.duty, 14)
        pts = [self.stance(p) for p in ps]
        ts = list(ps)
        lift = pts[-1]
        for tau, along, up in g["swing"]:
            p = self.duty + tau * (1 - self.duty)
            base = self.track * self.side * (1 - math.sin(math.pi * tau) * g.get("narrow", 0.0)) + self.side * (self.sg * g.get("circumduct", 0.0) * math.sin(math.pi * tau))
            pts.append(base + self.m * along + np.array([0, up, 0]))
            ts.append(p)
        self.ts, self.pts = np.array(ts), np.array(pts)

    def pitch(self, psi):
        k = self.pitch_keys
        return float(spline([a for a, _ in k], [b for _, b in k], psi, loop=1.0)[0, 0])

    def toe(self, psi):
        th = self.pitch(psi)
        if psi <= self.duty:
            return max(0.0, -th)
        # The toes relax after the push-off and lift a little before contact.
        t = (psi - self.duty) / (1 - self.duty)
        start = max(0.0, -self.pitch(self.duty))
        return start * max(0.0, 1 - t / 0.22) + 9 * math.sin(math.pi * min(1, t)) * (t > 0.5)

    def pivot(self, sole, th):
        """Ankle position for a foot whose heel or ball stays on the ground."""
        r = ref()
        a = math.radians(th)
        if th >= 0:
            px, off = -0.052, (0.052, r.ankle)
            h0 = 0.0
        else:
            px, off = r.ball, (-r.ball, r.ankle - r.ball_height)
            h0 = r.ball_height
        f = off[0] * math.cos(a) - off[1] * math.sin(a)
        u = off[0] * math.sin(a) + off[1] * math.cos(a)
        return sole + self.ff * (px + f) + np.array([0, h0 + u, 0])

    def stance(self, psi):
        sole = self.track * self.side + self.m * (self.lead - self.stride * psi)
        return self.pivot(sole, self.pitch(psi))

    def ankle(self, psi):
        r = ref()
        if psi <= self.duty + 1e-9:
            return self.stance(psi)
        p = spline(self.ts, self.pts, psi, loop=1.0)[0]
        # Keep heel, ball and toe tip above the floor.
        a = math.radians(self.pitch(psi))
        t = math.radians(self.pitch(psi) + self.toe(psi))
        heel = p[1] - r.ankle * math.cos(a) - 0.052 * math.sin(a)
        ball = p[1] - (r.ankle - r.ball_height) * math.cos(a) + r.ball * math.sin(a) - r.ball_height
        tip = ball + 0.075 * math.sin(t)
        low = min(heel, ball, tip)
        if low < 0.012:
            p = p + np.array([0, 0.012 - low, 0]) * min(1.0, (psi - self.duty) / 0.03)
        return p


def cycle(g):
    n = g["frames"]
    feet = {"L": Foot(g, -1), "R": Foot(g, 1)}
    qs, hs = [], []
    mid = g["duty"] / 2
    heading = math.radians(g.get("heading", 0))
    fwd, right = np.array([math.sin(heading), 0, -math.cos(heading)]), np.array([math.cos(heading), 0, math.sin(heading)])
    for i in range(n):
        ph = i / n
        psi = {"L": ph % 1, "R": (ph + 0.5) % 1}
        ch = {}
        low = g.get("low_at", mid)                    # phase of the lowest point after each contact
        bob = -g["bob"] * math.cos(2 * TAU * (ph - low))
        sway = -g["sway"] * wave(ph, mid)             # over the standing foot; left is -x
        surge = g.get("surge", 0.0) * math.cos(2 * TAU * (ph - g.get("surge_at", 0.6)))
        ch["hips"] = np.array([0, g["height"] + bob, 0]) + right * sway + fwd * (g.get("ahead", 0.0) + surge)
        yaw = -g["twist"] * wave(ph, g.get("twist_at", 0.02))          # left side leads when the left foot lands
        roll = g["drop"] * wave(ph, mid + g.get("drop_lag", 0.0))      # the free side drops: right side down in left stance
        pitch = g["tilt"] + g.get("tilt_osc", 0.0) * math.cos(2 * TAU * (ph - g.get("tilt_at", 0.0)))
        base_yaw = g.get("pelvis_yaw", 0.0)
        # tilt and roll belong to the direction of travel; turn them into the facing frame
        h = heading if g.get("lean_with_travel", True) else 0.0
        ch["hipsR"] = np.array([pitch * math.cos(h) - roll * math.sin(h) * 0, base_yaw + yaw, roll + pitch * math.sin(h) * g.get("bank", 0.6)])
        counter = g["counter"] * wave(ph, g.get("counter_at", 0.05))   # shoulders turn against the pelvis
        ch["spine"] = np.array([g["lean"] + g.get("lean_osc", 0.0) * math.cos(2 * TAU * (ph - g.get("lean_at", 0.10))),
                                -counter - yaw - base_yaw * g.get("untwist", 1.0), -roll * 1.15 - pitch * math.sin(h) * g.get("bank", 0.6) * 0.8])
        ch["gaze"] = np.array([g.get("gaze", 0.0) + g.get("nod", 0.0) * math.cos(2 * TAU * (ph - low - 0.06)), -counter * 0.10, -roll * 0.12, 1.0])
        for s, sg in (("L", -1), ("R", 1)):
            p = psi[s]
            f = feet[s]
            ch["ank" + s] = f.ankle(p)
            ch["foot" + s] = (f.pitch(p), f.yaw, g.get("invert", 0.0) * sg)
            ch["toe" + s] = (f.toe(p),)
            ch["knee" + s] = (g.get("knee_out", 3.0) + g.get("knee_out_swing", 0.0) * max(0.0, math.sin(math.pi * np.clip((p - f.duty) / (1 - f.duty), 0, 1))),)
            # Arms swing against the legs: the right arm is forward when the left foot lands (psi of the right foot is 0.5).
            a = g["arms"]
            w = wave(p, 0.5 + a.get("lag", 0.03))
            e = wave(p, 0.5 + a.get("elbow_lag", 0.06))
            k = wave(p, 0.5 + a.get("lag", 0.03) + 0.05)
            ch["arm" + s] = (a["flex"] + a["swing"] * w, a["out"] - a.get("cross", 0.0) * max(0, w) + a.get("flare", 0.0) * max(0, -w),
                             a.get("twist", 0.0) + a.get("twist_swing", 0.0) * max(0, w), a["elbow"] + a["elbow_swing"] * e,
                             a.get("pronate", 10), a.get("wrist", 4) + a.get("wrist_swing", 5) * -k, a.get("deviate", 0))
            ch["clav" + s] = (a.get("shrug", 0.0) + a.get("shrug_osc", 1.5) * math.cos(2 * TAU * (ph - low - 0.10)), a.get("reach", 6) * w)
            ch["fing" + s] = SHAPES[a.get("hand", "relaxed")]
        t = g.get("tail", {})
        ch["tail"] = (t.get("lift", 128) + t.get("bounce", 7) * math.cos(2 * TAU * (ph - low - 0.16)), t.get("curl", 28) + t.get("curl_osc", 5) * math.cos(2 * TAU * (ph - low - 0.26)),
                      t.get("sway", 9) * wave(ph, mid + 0.14), t.get("wag", 7) * wave(ph, mid + 0.26))
        er = g.get("ears", {})
        flop = er.get("flop", 5) * math.cos(2 * TAU * (ph - low - 0.10))
        ch["ears"] = (er.get("back", 8) + flop, er.get("out", 4), er.get("back", 8) + flop, er.get("out", 4))
        q, h = solve(ch)
        qs.append(q)
        hs.append(h)
    return pack(qs, hs)


# phase: foot pitch. + is toes up. The first and last keys describe the contact.
WALK = dict(frames=26, speed=1.8, duty=0.58, lead=0.355, track=0.052, height=-0.036, bob=0.022, low_at=0.045, sway=0.020, twist=8, drop=4, drop_lag=-0.10,
            tilt=3, lean=2.5, lean_osc=0.8, counter=9, surge=0.008, gaze=1, nod=0.6,
            pitch=[(0.0, 21), (0.05, 11), (0.10, 1), (0.16, 0), (0.30, 0), (0.40, -10), (0.50, -34), (0.58, -60), (0.66, -56), (0.75, -26), (0.85, 4), (0.93, 20)],
            swing=[(0.20, -0.33, 0.255), (0.46, 0.02, 0.170), (0.74, 0.27, 0.120)],
            arms=dict(flex=3, swing=23, out=9, elbow=24, elbow_swing=11, cross=2, reach=5, wrist=5, pronate=16, lag=0.03, elbow_lag=0.08),
            tail=dict(lift=122, bounce=5, sway=11, wag=9), ears=dict(back=2, flop=3))

RUN = dict(frames=19, speed=5.5, duty=0.255, lead=0.315, track=0.030, height=-0.078, bob=0.042, sway=0.010, twist=10, drop=4, drop_lag=-0.04,
           tilt=8, tilt_osc=1.5, lean=7, lean_osc=1.6, counter=15, surge=0.012, gaze=2, nod=1.2, ahead=0.0,
           pitch=[(0.0, 8), (0.04, 0), (0.11, 0), (0.17, -14), (0.255, -58), (0.34, -84), (0.47, -98), (0.60, -66), (0.74, -14), (0.86, 13), (0.95, 13)],
           swing=[(0.15, -0.58, 0.365), (0.35, -0.36, 0.530), (0.56, 0.09, 0.460), (0.76, 0.41, 0.290), (0.91, 0.42, 0.160)],
           arms=dict(flex=-9, swing=37, out=13, cross=9, elbow=92, elbow_swing=14, twist=8, twist_swing=16, reach=9, wrist=2, hand="cradle", pronate=4, lag=0.03, elbow_lag=0.05),
           tail=dict(lift=112, curl=24, bounce=11, curl_osc=8, sway=9, wag=8), ears=dict(back=24, flop=9))

SPRINT = dict(frames=15, speed=7.5, duty=0.245, lead=0.320, track=0.026, height=-0.085, bob=0.036, sway=0.008, twist=13, drop=4, drop_lag=-0.04,
              tilt=14, tilt_osc=1.5, lean=13, lean_osc=1.6, counter=20, surge=0.012, gaze=4, nod=1.4, ahead=0.02,
              pitch=[(0.0, 0), (0.04, -3), (0.11, -6), (0.17, -24), (0.245, -62), (0.33, -96), (0.45, -110), (0.59, -72), (0.74, -16), (0.86, 10), (0.95, 7)],
              swing=[(0.14, -0.66, 0.40), (0.33, -0.43, 0.620), (0.54, 0.12, 0.580), (0.74, 0.50, 0.390), (0.90, 0.46, 0.200)],
              arms=dict(flex=-4, swing=56, out=11, cross=10, elbow=92, elbow_swing=24, twist=6, twist_swing=18, reach=12, wrist=0, hand="flat", pronate=0, lag=0.02, elbow_lag=0.04),
              tail=dict(lift=98, curl=16, bounce=13, curl_osc=9, sway=8, wag=8), ears=dict(back=44, flop=10))

RUN_B = dict(frames=18, speed=4.4, heading=180, duty=0.32, lead=0.475, track=0.055, height=-0.095, bob=0.026, sway=0.014, twist=7, drop=3, drop_lag=-0.03,
             tilt=5, bank=0, lean=9, lean_osc=1.2, counter=10, gaze=1, nod=0.8, twist_at=0.52, counter_at=0.55, knee_out=8, foot_yaw=(-9, 9),
             pitch=[(0.0, -42), (0.05, -28), (0.11, -8), (0.16, 0), (0.24, 0), (0.32, 12), (0.42, 4), (0.58, -30), (0.78, -46), (0.92, -48)],
             swing=[(0.20, -0.30, 0.195), (0.45, 0.02, 0.270), (0.70, 0.36, 0.285), (0.90, 0.43, 0.215)],
             arms=dict(flex=2, swing=-20, out=19, elbow=84, elbow_swing=-8, twist=8, reach=-5, hand="cradle", pronate=8, lag=0.03),
             tail=dict(lift=134, curl=32, bounce=8), ears=dict(back=-2, flop=6))


def strafe(base, side, **kw):
    """Sideways gait: hips and feet turn towards the travel while the shoulders stay square, legs cross."""
    g = dict(base)
    g.update(heading=90 * side, pelvis_yaw=46 * side, foot_yaw=(52 * side - 4, 52 * side + 4), bank=0.75)
    g.update(kw)
    # With the pelvis turned, one hip travels ahead of the other.
    g["lead_split"] = 0.097 * math.cos(math.radians(g["pelvis_yaw"])) * side
    return g


RUN_S = dict(RUN, frames=18, speed=5.0, duty=0.275, lead=0.315, track=0.045, height=-0.090, bob=0.032, twist=7, drop=3, tilt=6, lean=5, counter=6, knee_out=2,
             pitch=[(0.0, 5), (0.05, 0), (0.12, 0), (0.19, -14), (0.275, -48), (0.37, -70), (0.50, -74), (0.63, -44), (0.77, -8), (0.90, 9)],
             swing=[(0.17, -0.49, 0.290), (0.38, -0.25, 0.390), (0.58, 0.10, 0.330), (0.78, 0.36, 0.210), (0.92, 0.36, 0.135)],
             arms=dict(flex=6, swing=15, out=18, elbow=82, elbow_swing=8, twist=12, reach=4, hand="cradle", pronate=6, lag=0.03),
             tail=dict(lift=124, curl=28, bounce=9, sway=14), ears=dict(back=10, flop=7))

WALK_B = dict(WALK, frames=26, speed=1.5, heading=180, duty=0.60, lead=0.425, height=-0.045, bob=0.013, twist=5, twist_at=0.52, counter=6, counter_at=0.55, tilt=2, lean=2, bank=0,
              foot_yaw=(-9, 9), knee_out=6,
              pitch=[(0.0, -36), (0.06, -24), (0.13, -4), (0.20, 0), (0.44, 0), (0.53, 9), (0.60, 14), (0.70, 4), (0.85, -26), (0.95, -36)],
              swing=[(0.25, -0.24, 0.125), (0.52, 0.04, 0.150), (0.78, 0.29, 0.175)],
              arms=dict(flex=3, swing=-13, out=11, elbow=26, elbow_swing=-5, reach=-3, wrist=5, pronate=16))

WALK_S = dict(WALK, frames=25, speed=1.6, duty=0.59, lead=0.330, height=-0.044, bob=0.014, twist=5, drop=3, counter=4, tilt=2, lean=2, track=0.055,
              pitch=[(0.0, 13), (0.06, 4), (0.12, 0), (0.34, 0), (0.44, -10), (0.52, -27), (0.59, -42), (0.69, -40), (0.80, -14), (0.90, 9)],
              swing=[(0.22, -0.29, 0.200), (0.48, 0.02, 0.170), (0.75, 0.26, 0.125)],
              arms=dict(flex=5, swing=9, out=12, elbow=30, elbow_swing=5, reach=2, wrist=5, pronate=14))

CROUCH = dict(frames=24, speed=2.6, duty=0.52, lead=0.47, track=0.085, height=-0.365, bob=0.015, low_at=0.10, sway=0.022, twist=11, drop=3, drop_lag=-0.06,
              tilt=20, lean=30, lean_osc=1.4, counter=10, surge=0.008, gaze=-1, nod=0.8, ahead=-0.02, knee_out=9, foot_yaw=(-8, 8),
              pitch=[(0.0, 12), (0.06, 3), (0.12, 0), (0.30, 0), (0.42, -16), (0.52, -44), (0.62, -52), (0.74, -30), (0.86, 0), (0.95, 12)],
              swing=[(0.22, -0.42, 0.230), (0.48, 0.02, 0.215), (0.75, 0.40, 0.140)],
              arms=dict(flex=24, swing=16, out=16, elbow=72, elbow_swing=10, twist=10, reach=5, hand="cradle", pronate=10),
              tail=dict(lift=88, curl=16, bounce=5, sway=12, wag=10), ears=dict(back=12, flop=3))

CROUCH_B = dict(CROUCH, speed=2.2, heading=180, lean_with_travel=False, lead=0.40, twist_at=0.52, counter_at=0.55, bank=0, tilt=16, lean=28,
                pitch=[(0.0, -34), (0.07, -20), (0.14, -2), (0.20, 0), (0.40, 0), (0.52, 11), (0.62, 8), (0.76, -14), (0.90, -34)],
                swing=[(0.25, -0.33, 0.150), (0.52, 0.02, 0.185), (0.78, 0.33, 0.205)],
                arms=dict(CROUCH["arms"], swing=-9, elbow_swing=-4, reach=-3))

CROUCH_S = dict(CROUCH, speed=2.3, lean_with_travel=False, lead=0.40, twist=6, counter=4, tilt=15, lean=26,
                pitch=[(0.0, 8), (0.06, 2), (0.12, 0), (0.32, 0), (0.43, -12), (0.52, -32), (0.63, -38), (0.76, -18), (0.88, 6)],
                swing=[(0.22, -0.35, 0.205), (0.48, 0.02, 0.200), (0.75, 0.34, 0.140)],
                arms=dict(CROUCH["arms"], swing=7, elbow_swing=4, reach=2))

GAITS = {
    "walk_f": WALK, "walk_b": WALK_B, "walk_l": strafe(WALK_S, -1, pelvis_yaw=-34, foot_yaw=(-44, -36), bank=0.5), "walk_r": strafe(WALK_S, 1, pelvis_yaw=34, foot_yaw=(36, 44), bank=0.5),
    "run_f": RUN, "run_b": RUN_B, "run_l": strafe(RUN_S, -1), "run_r": strafe(RUN_S, 1), "sprint": SPRINT,
    "crouch_f": CROUCH, "crouch_b": CROUCH_B, "crouch_l": strafe(CROUCH_S, -1, pelvis_yaw=-36, foot_yaw=(-48, -40), bank=0.0), "crouch_r": strafe(CROUCH_S, 1, pelvis_yaw=36, foot_yaw=(40, 48), bank=0.0),
}


def build():
    """name to (frames array, metadata)."""
    out = {}
    for name, g in GAITS.items():
        d = g["duty"]
        ev = [{"time": round(0.0, 4), "name": "step_l"}, {"time": round(0.5 * g["frames"] / FPS, 4), "name": "step_r"}]
        out[name] = (cycle(g), {"loop": True, "speed": g["speed"], "events": ev})
    return out


def report(name, a, g):
    """Numbers that show whether a gait is sound."""
    import rig
    from author import world
    from rig import J
    wr, wp = world(a)
    n = len(a)
    ph = np.arange(n) / n
    h = math.radians(g.get("heading", 0))
    m = np.array([math.sin(h), 0, -math.cos(h)])
    slide, miss = [], []
    for s, off in (("l", 0.0), ("r", 0.5)):
        psi = (ph + off) % 1
        on = psi <= g["duty"] - 1e-6
        # The part of the foot that carries the weight: heel while the toes are up, ball afterwards.
        ball, foot = wp[:, J["toes_" + s]], wp[:, J["foot_" + s]]
        heel = foot + rig.q_rot(wr[:, J["foot_" + s]], np.array([0, -ref().ankle, 0.052]))
        f = Foot(g, -1 if s == "l" else 1)
        planned = np.array([f.ankle(p) for p in psi])
        miss.append(np.linalg.norm(planned - foot, axis=1)[on].max())
        for i in range(n):
            k = (i + 1) % n
            if on[i] and on[k] and psi[k] > psi[i]:
                if f.pitch(psi[i]) * f.pitch(psi[k]) < -1e-6 and min(abs(f.pitch(psi[i])), abs(f.pitch(psi[k]))) > 0.5:
                    continue
                pt = heel if max(f.pitch(psi[i]), f.pitch(psi[k])) > 0.01 else ball
                v = (pt[k] - pt[i]) * FPS
                slide.append(np.linalg.norm((v + m * g["speed"])[[0, 2]]))
    r = ref()
    out = []
    for s in "lr":
        d = np.linalg.norm(wp[:, J["foot_" + s]] - wp[:, J["thigh_" + s]], axis=1) / (r.thigh + r.shin)
        flex = 180 - np.degrees(np.arccos(np.clip((r.thigh ** 2 + r.shin ** 2 - (d * (r.thigh + r.shin)) ** 2) / (2 * r.thigh * r.shin), -1, 1)))
        out.append(flex)
    low = min(wp[:, J["toes_l"], 1].min(), wp[:, J["toes_r"], 1].min()) - r.ball_height
    print(f"{name:9s} {n:2d}f v={g['speed']}  slide max {max(slide):.3f} m/s  reach miss {max(miss) * 100:.1f} cm  knee contact {out[0][0]:.0f} mid {out[0][int(g['duty'] / 2 * n)]:.0f} off {out[0][int(g['duty'] * n)]:.0f} max {out[0].max():.0f}  lowest ball {low * 100:.1f} cm")
