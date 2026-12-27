"""One idle and one menu pose for every skin. In the menu the right hand holds the prop of kit/props.py.

hold(at, y, palm)    hand around a handle that passes through `at` and points to y on the side of the thumb
lay(at, palm, point) open hand that carries something flat
"""
import math

import numpy as np

from actions import STAND, TAU, breathe
from author import keyed, standing

unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)
TILT = math.radians(12)


def hold(at, y, palm, side="R"):
    """Channels of a hand that holds a handle. y: where the thumb end of the handle points, palm: where the palm looks (made square to y)."""
    y, at = unit(y), np.asarray(at, float)
    p = np.asarray(palm, float)
    p = unit(p - y * (p @ y))
    f0 = np.cross(p, y) if side == "R" else np.cross(y, p)                       # the item's -Z
    f, t = math.cos(TILT) * f0 - math.sin(TILT) * y, math.sin(TILT) * f0 + math.cos(TILT) * y
    return {"hand" + side: at - f * 0.082 - p * 0.034 - t * 0.010, "point" + side: f, "palm" + side: p, "ik" + side: 1}


def tuck(at, turned, tip, roll, elbow, thumb):
    """Flat hand on something that is pressed against the body by the forearm. turned: how far the palm looks past the body, in radians; found by a search without collisions."""
    p = np.array([-math.sin(turned) * math.cos(tip), math.sin(tip), math.cos(turned) * math.cos(tip)])
    s = unit(np.cross([0, 1, 0], p))
    f = -s * math.cos(roll) + np.cross(p, s) * math.sin(roll)
    e, a = elbow
    return dict(hold(at, np.cross(f, p), p), elbR=(math.cos(e) * math.cos(a), math.sin(e), -math.sin(a) * math.cos(e)), fingR=(8, 12, 10, 14, *thumb, -4))


def lay(at, palm, point, side="R"):
    p = unit(palm)
    f = np.asarray(point, float)
    f = unit(f - p * (f @ p))
    y = np.cross(f, p) if side == "R" else np.cross(p, f)
    return hold(at, y, p, side)


def left(x, y, z, point, palm, **k):
    return dict(handL=(x, y, z), pointL=point, palmL=palm, ikL=1, **k)


def hip(side="L"):
    s = -1 if side == "L" else 1
    return {"hand" + side: (0.232 * s, 1.035, 0.010), "point" + side: (-0.55 * s, -0.55, -0.62), "palm" + side: (-0.80 * s, 0.35, 0.45), "elb" + side: (s, 0.1, 0.35), "ik" + side: 1, "fing" + side: "relaxed"}


def down(side="L"):
    """Back to the arm that hangs: the target only matters while the hand is on its way."""
    s = -1 if side == "L" else 1
    return {"hand" + side: (0.27 * s, 0.93, -0.12), "point" + side: (0, -0.95, -0.3), "palm" + side: (-0.9 * s, 0, 0.1), "ik" + side: 0, "fing" + side: "relaxed"}


def wag(speed=2.2, size=14):
    def f(t, ch):
        s = math.sin(TAU * speed * t)
        ch["tail"] = np.asarray(ch.get("tail", (130, 32, 0, 0)), float) + [0, 0, size * s, size * 0.8 * math.sin(TAU * speed * t - 1)]
    return f


def layers(*fs):
    def f(t, ch):
        for g in fs:
            g(t, ch)
    return f


def beat(t, a, b, ease=0.15):
    """1 between a and b, soft at both ends."""
    return max(0.0, min(1.0, (t - a) / ease)) * max(0.0, min(1.0, (b - t) / ease))


def add(ch, k, v):
    ch[k] = np.asarray(ch[k], float) + np.asarray(v, float)


def menu(keys, extra=None, base=None, length=8.0):
    b = dict(STAND, elbL=(-0.9, -0.55, 0.1), elbR=(0.9, -0.55, 0.1), tail=(130, 32, 6, 5), ears=(0, 0, 0, 0), jaw=(0,), **{k: v for k, v in down("L").items() if k != "fingL"})
    b.update(base or {})
    return keyed(keys, length, loop=True, base=b, extra=layers(breathe(4.0, 1.0, 0.004), *([extra] if extra else []))), {"loop": True}


# ---------------------------------------------------------------- menu

def menu_hockey():
    """Both hands on the end of the stick. Taps the ice twice, nods."""
    y = unit((0.10, 0.93, 0.34))
    g = np.array([0.075, 1.075, -0.355])

    def stick(up=0.0, dx=0.0):
        a = g + [dx, up, 0]
        return dict(hold(a, y, (-0.9, 0, -0.35)), **hold(a + y * 0.098, y, (0.75, 0, -0.55), "L"))
    rest = dict(hips=(0.028, -0.020, 0.0), hipsR=(4, 0, 3), spine=(4, 0, -4), gaze=(1, -3, 0, 1), fingL="grip", fingR="grip")
    keys = [(0.0, dict(rest, **stick())), (1.5, dict(hips=(-0.035, -0.022, 0.0), hipsR=(4, 5, -3), spine=(3, -4, 5), gaze=(0, -2, 5, 1), **stick(0, -0.012))),
            (2.45, dict(gaze=(17, 2, 2, 1), spine=(7, -3, 3), **stick(0, -0.01))), (2.68, stick(0.075, -0.01)), (2.84, stick(-0.004, -0.01)), (3.04, stick(0.055, -0.01)), (3.18, stick(-0.004, -0.01)),
            (4.1, dict(gaze=(-5, 0, -3, 1), spine=(1, 0, 0), hips=(0.0, -0.012, 0.0), hipsR=(2, 0, 0), **stick())), (4.5, dict(gaze=(6, 0, -3, 1))), (4.9, dict(gaze=(-2, 0, -2, 1))),
            (5.9, dict(gaze=(0, 24, 0, 1), hips=(0.042, -0.022, 0.0), hipsR=(4, 4, 4), spine=(3, 8, -5), **stick(0, 0.012))), (7.1, dict(rest, **stick()))]

    def rock(t, ch):
        s = math.sin(TAU * t / 2.0)
        add(ch, "hips", [0, 0, 0.009 * s])
        for k in ("footL", "footR"):
            add(ch, k, [1.6 * s, 0, 0])
    return menu(keys, rock, dict(standing(0.150, 15), elbL=(-1, -0.25, 0.15), elbR=(1, -0.25, 0.15)))


def menu_husky():
    """Weighs a snowball in the paw, winds up, lets the camera off and grins."""
    ball = lambda x, y, z, palm=(-0.12, 1, 0.05), point=(-0.30, 0.05, -0.95): lay((x, y, z), palm, point)
    r = np.array([0.215, 1.205, -0.335])
    toss = lambda d: ball(*(r + [0, d, 0]))
    rest = dict(hips=(0.034, -0.018, 0.0), hipsR=(2, 6, 4), spine=(1, -5, -5), gaze=(2, -3, 5, 1), fingR="cup", jaw=(3,), tail=(136, 36, 6, 5), ears=(4, 0, 4, 0))
    look = (17, 17, 4, 1)
    aim, over = (-0.15, 0.35, -0.95), (0.1, 0.95, 0.35)
    keys = [(0.0, dict(rest, **ball(*r))), (0.75, dict(gaze=look, **toss(-0.045))), (0.95, toss(0.055)), (1.25, toss(-0.030)), (1.42, dict(gaze=look, **toss(-0.050))), (1.62, toss(0.070)), (1.95, dict(gaze=(12, 15, 4, 1), **toss(-0.035))), (2.25, toss(0)),
            (2.9, dict(gaze=(-2, -6, -9, 1), ears=(-4, 6, 8, 2), jaw=(2,), **toss(0.01))),
            (3.7, dict(ball(0.40, 1.60, 0.06, aim, over), **left(-0.20, 1.36, -0.42, (0.15, 0.25, -1), (0.4, -0.9, 0)), hips=(0.055, -0.040, 0.03), hipsR=(-2, 26, 5), spine=(-6, 20, -4), gaze=(1, -4, -6, 1), ears=(14, 0, 14, 0), jaw=(5,), fingL="open")),
            (4.55, dict(ball(0.42, 1.62, 0.09, aim, (0.1, 0.95, 0.40)), hipsR=(-2, 30, 5), spine=(-7, 23, -4), gaze=(2, -5, -7, 1), jaw=(4,))),
            (4.75, dict(ball(0.33, 1.63, -0.22, (-0.2, -0.1, -1), (0.0, 0.9, -0.5)), hipsR=(6, 4, 2), spine=(6, 0, 0), hips=(0.0, -0.040, -0.02))),
            (5.35, dict(ball(0.30, 1.42, -0.30, (-0.2, 0.7, -0.5), (0, 0.6, -0.8)), **left(-0.24, 1.10, -0.26, (0.2, -0.3, -0.9), (0.6, 0, 0.5)), gaze=(-4, 2, 12, 1), jaw=(11,), spine=(-4, 2, 5), hipsR=(0, 2, 0), hips=(0.0, -0.012, 0.0), ears=(-14, 10, -14, 10))),
            (6.2, dict(down("L"), gaze=(-1, 2, 9, 1), jaw=(8,), ears=(-8, 6, -8, 6), **ball(*r))), (7.2, dict(rest, **down("L"), **ball(*r)))]
    return menu(keys, layers(wag(2.5, 15), lambda t, ch: add(ch, "spine", [0, 0, 1.6 * beat(t, 5.0, 6.3) * math.sin(TAU * 4 * t)])), dict(standing(0.125, 12)))


def menu_aoun():
    """Notes in the right hand, welcomes and explains with the left."""
    f = lambda dx=0.0, dy=0.0: tuck((0.0673 + dx, 1.113 + dy, -0.2612), 0.8483, -0.0643, -0.2643, (-0.4035, 0.1874), (-3.8, 26.2, 6.8))
    rest = dict(hips=(0.018, -0.008, 0.0), hipsR=(0, 0, 2), spine=(-1, 0, -2), gaze=(0, -2, 0, 1), **f())
    give = lambda x, y, z: left(x, y, z, (-0.35, 0.15, -0.93), (0.15, 0.92, -0.25), fingL="open", elbL=(-0.7, -0.7, 0.2))
    pat = lambda y: left(-0.150, y, -0.262, (0.93, 0.05, 0.10), (0, -0.1, 1), fingL="relaxed")
    keys = [(0.0, dict(rest, **down("L"))), (1.4, dict(rest, **down("L"))), (2.15, dict(give(-0.27, 1.13, -0.31), gaze=(1, 0, -3, 1), spine=(2, -3, 1), hips=(-0.014, -0.009, 0.0), hipsR=(0, 2, -2))),
            (2.65, dict(give(-0.33, 1.10, -0.33), gaze=(5, -2, -2, 1))), (3.1, dict(give(-0.31, 1.15, -0.34), gaze=(0, -3, -3, 1))), (3.55, dict(give(-0.36, 1.10, -0.32), gaze=(5, -3, -1, 1), spine=(3, -5, 1))), (4.1, dict(give(-0.33, 1.13, -0.33), gaze=(-1, 0, 2, 1))),
            (4.95, dict(pat(1.185), gaze=(10, 2, 0, 1), spine=(2, 0, -1), hips=(0.010, -0.008, 0), hipsR=(0, 0, 1))), (5.6, dict(pat(1.180), gaze=(-1, 0, 0, 1))), (6.6, dict(rest, **down("L")))]
    return menu(keys, None, dict(standing(0.095, 9), armL=(2, 8, 4, 16, 18, 6, 0)))


def menu_cos():
    """Swirls the flask, holds it against the light: eureka."""
    g, up = np.array([0.185, 1.235, -0.335]), np.array([0.115, 1.525, -0.375])
    rest = dict(hips=(-0.022, -0.012, 0.0), hipsR=(1, -4, -3), spine=(2, 3, 4), gaze=(10, 13, 4, 1), fingR="cup", elbR=(0.9, -0.6, 0.1))
    idea = lambda y: left(-0.215, y, -0.250, (0.05, 1, -0.10), (0.35, 0, -0.93), fingL="point", elbL=(-0.7, -0.75, 0.1))
    keys = [(0.0, dict(rest, G=g, **hip())), (1.9, dict(rest, G=g, **hip())), (2.7, dict(G=up, gaze=(-1, 12, 7, 1), spine=(-1, 3, 2), hips=(0.012, -0.010, 0.0), hipsR=(0, -2, 2))), (3.9, dict(G=up + [0, 0.01, 0], gaze=(-2, 11, -4, 1), **hip())),
            (4.7, dict(idea(1.475), G=g + [0.01, 0.03, 0], gaze=(-3, -4, 0, 1), spine=(-3, 0, 0))), (5.05, dict(idea(1.505), gaze=(4, -4, 0, 1))), (5.6, dict(idea(1.480), gaze=(-1, -3, 3, 1))), (6.7, dict(rest, G=g, **hip()))]

    def swirl(t, ch):
        k = 0.25 + 0.75 * max(beat(t, -1, 2.3, 0.4), beat(t, 6.4, 9, 0.5))
        a = TAU * 1.75 * t
        ch.update(hold(np.asarray(ch.pop("G"), float) + np.array([math.cos(a), 0, math.sin(a)]) * 0.020 * k, (0.13 * k * math.cos(a + 0.6), 1, 0.13 * k * math.sin(a + 0.6)), (-1, 0, -0.10)))
    return menu(keys, swirl)


def menu_coe():
    """The rolled plan on the shoulder, inspects something high up, points at it."""
    way = lambda a: (0.10, 0.90 * math.cos(math.radians(a)) + 0.40 * math.sin(math.radians(a)), 0.40 * math.cos(math.radians(a)) - 0.90 * math.sin(math.radians(a)))
    rest = dict(hips=(0.036, -0.016, 0.0), hipsR=(0, 5, 4), spine=(0, -4, -5), gaze=(0, -3, 2, 1), fingR="grip", elbR=(0.8, -0.8, 0.0))
    g, side = (0.265, 1.175, -0.205), (-1, 0, 0.1)
    show = lambda y, z, a, b: hold((0.215, y, z), (-0.10, a, b), (-1, 0, -0.05))
    keys = [(0.0, dict(rest, **hold(g, way(0), side), **hip())), (1.5, dict(gaze=(-15, -27, 0, 1), spine=(-3, -12, -4), hipsR=(0, 2, 4))), (2.5, dict(gaze=(-19, -16, -3, 1), spine=(-4, -9, -4), **hold(g, way(0), side))),
            (2.95, hold(g, way(16), side)), (3.12, hold(g, way(-1), side)), (3.40, hold(g, way(13), side)), (3.56, dict(hold(g, way(-1), side), gaze=(-6, -6, 0, 1))),
            (4.45, dict(show(1.285, -0.425, 0.42, -0.90), gaze=(-3, 4, 0, 1), spine=(5, -10, 0), hips=(-0.020, -0.022, -0.02), hipsR=(3, -7, -2))), (4.95, dict(show(1.265, -0.440, 0.34, -0.93), gaze=(4, 3, 0, 1))), (5.35, dict(show(1.285, -0.425, 0.42, -0.90), gaze=(-2, 2, 3, 1))),
            (6.5, dict(rest, **hold(g, way(0), side), **hip()))]
    return menu(keys, None, dict(standing(0.130, 14)))


def menu_khoury():
    """Types on the laptop in the beat of the headphones, waves without letting go of it."""
    lap = dict(lay((0.050, 1.115, -0.330), (0.03, 1, 0.22), (-0.20, 0, -1)), fingR="open", elbR=(0.7, -0.8, 0.3))
    keyb = lambda x=0.0, z=0.0: left(-0.105 + x, 1.185, -0.225 + z, (0.42, -0.30, -0.86), (0.05, -0.95, 0.30), fingL="claw", elbL=(-0.95, -0.35, 0.2))
    hello = lambda x, lean: left(x, 1.430, -0.270, (lean, 1, -0.05), (0.15, 0, -1), fingL="splay", elbL=(-0.8, -0.7, 0.1))
    rest = dict(hips=(-0.030, -0.014, 0.0), hipsR=(1, -3, -4), spine=(6, 2, 4), gaze=(26, 2, 0, 1), **lap)
    keys = [(0.0, dict(rest, **keyb())), (1.0, keyb(0.03, -0.02)), (1.9, dict(keyb(-0.02, 0.0), gaze=(23, 5, 3, 1))), (3.0, dict(keyb(0.02, -0.02), gaze=(26, 1, -2, 1), hips=(0.004, -0.012, 0.0), hipsR=(1, 0, 0), spine=(6, 0, 0))), (3.7, keyb(0.05, -0.03)),
            (4.45, dict(hello(-0.265, -0.12), gaze=(-3, -2, 5, 1), spine=(-1, 0, 2))), (4.80, hello(-0.225, 0.20)), (5.15, dict(hello(-0.275, -0.18), gaze=(-2, -2, 6, 1))), (5.45, hello(-0.245, 0.05)),
            (6.3, dict(keyb(), gaze=(22, 2, 1, 1), spine=(5, 1, 2))), (7.2, dict(rest, **keyb(0.02, -0.01)))]

    def typing(t, ch):
        k = beat(t, -1, 3.9, 0.3) + beat(t, 6.2, 9, 0.3)
        n = [math.sin(TAU * f * t + p) for f, p in ((6.5, 0), (5.25, 1), (7.0, 2), (4.5, 0.5))]
        add(ch, "fingL", np.array([12 * n[0], 8 * n[0], 12 * n[1], 8 * n[1], 6 * n[2], 0, 0, 5 * n[2]]) * k)
        add(ch, "handL", np.array([0.012 * n[3], 0.004 * n[0], 0.006 * n[1]]) * k)
        s = math.sin(TAU * 1.5 * t)
        add(ch, "gaze", [2.6 * s, 0, 0, 0])
        add(ch, "hips", [0, -0.004 * abs(s), 0])
        ch["kneeL"] = (5 + 3 * s,)
    return menu(keys, typing)


def menu_bouve():
    """Ticks off a chart, looks up and reassures."""
    board = dict(lay((0.085, 1.165, -0.300), (-0.05, 0.80, 0.60), (-0.35, 0.55, -0.75)), fingR="open", elbR=(0.75, -0.7, 0.3))
    pen = lambda d, x=0.0: left(-0.095 + x, 1.285 - d * 0.5, -0.300 + d * 0.8, (0.70, -0.42, -0.45), (0.15, -0.75, -0.40), fingL="pinch", elbL=(-0.95, -0.4, 0.2))
    chest = left(-0.085, 1.330, -0.218, (0.75, 0.62, 0.0), (0.1, 0, 1), fingL="relaxed", elbL=(-0.8, -0.6, 0.1))
    rest = dict(hips=(0.030, -0.015, 0.0), hipsR=(1, 4, 4), spine=(5, -2, -4), gaze=(25, 2, 0, 1), **board)
    keys = [(0.0, dict(rest, **pen(0.0))), (0.55, pen(0.0, 0.03)), (0.95, pen(0.03)), (1.4, pen(0.03, 0.03)), (1.8, pen(0.06)), (2.3, dict(pen(0.06, 0.03), gaze=(26, 4, 2, 1))), (2.7, pen(0.05, 0.01)),
            (3.6, dict(chest, gaze=(0, -3, -4, 1), spine=(1, -1, 0), hips=(0.0, -0.012, 0.0), hipsR=(0, 1, 0))), (4.1, dict(gaze=(8, -3, -4, 1))), (4.5, dict(gaze=(-1, -3, -3, 1))), (5.2, dict(chest, gaze=(1, 4, 5, 1), spine=(1, 1, 3), hips=(-0.022, -0.014, 0.0), hipsR=(0, -2, -3))),
            (6.4, dict(pen(0.0), gaze=(20, 2, 1, 1))), (7.2, dict(rest, **pen(0.0)))]
    return menu(keys)


def menu_dmsb():
    """The case in the hand, checks the big watch, straightens the lapel."""
    c = lambda a=0.0: hold((0.300, 0.800 + 0.02 * abs(a), -0.035 - 0.10 * a), (0, 0.45 * -a, -1), (-1, 0, 0))
    watch = left(-0.060, 1.265, -0.300, (0.92, 0.10, -0.25), (0.05, -0.72, -0.66), fingL="relaxed", elbL=(-0.95, -0.25, 0.1))
    lapel = lambda d=0.0: left(-0.120, 1.285 - d, -0.215, (0.50, 0.85, 0.0), (0.2, 0, 1), fingL="pinch", elbL=(-0.9, -0.45, 0.1))
    rest = dict(hips=(0.034, -0.014, 0.0), hipsR=(0, 6, 4), spine=(-2, -5, -5), gaze=(-2, -3, 0, 1), fingR="grip", elbR=(1, 0, 0.3))
    keys = [(0.0, dict(rest, **c(), **down("L"))), (1.3, dict(rest, **c(), **down("L"))), (2.05, dict(watch, gaze=(23, -3, 0, 1), spine=(3, -2, -3))), (2.9, dict(watch, gaze=(24, -3, 0, 1))),
            (3.7, dict(lapel(), gaze=(1, 0, -4, 1), spine=(-3, 0, 0), hips=(0, -0.010, 0.0), hipsR=(0, 0, 0))), (4.05, lapel(0.05)), (4.45, dict(lapel(0.0), gaze=(-4, 0, -3, 1))), (4.8, lapel(0.05)),
            (5.8, dict(down("L"), gaze=(-2, 5, 3, 1), hips=(-0.030, -0.014, 0.0), hipsR=(0, -4, -4), spine=(-2, 4, 5), **c(0.25))), (7.1, dict(rest, **c(), **down("L")))]
    return menu(keys, None, dict(standing(0.105, 12)))


def menu_camd():
    """Measures the view with the brush at arm's length, then paints it into the air."""
    out, r = np.array([0.110, 1.555, -0.545]), np.array([0.255, 1.165, -0.265])
    up = lambda g, y=(0, 1, 0.05): hold(g, y, (-1, 0, -0.05))
    dab = lambda x, y: hold((x, y, -0.475), (-0.25, 0.42, -0.87), (-0.95, -0.2, 0.1))
    rest = dict(hips=(0.040, -0.016, 0.0), hipsR=(0, 6, 5), spine=(-1, -5, -7), gaze=(0, -3, 6, 1), fingR="pinch", elbR=(0.9, -0.6, 0.1))
    keys = [(0.0, dict(rest, **up(r, (-0.15, 1, -0.2)), **hip())), (1.0, dict(up(out), gaze=(0, 4, 13, 1), spine=(1, -8, -5), hips=(0.030, -0.018, 0.01))), (1.8, dict(up(out + [0, -0.03, 0]), gaze=(0, 4, 15, 1))), (2.25, dict(up(out + [-0.06, -0.02, 0.0]), gaze=(1, 0, -9, 1), spine=(1, -6, -2))),
            (3.2, dict(dab(0.02, 1.42), gaze=(5, -2, 3, 1), spine=(5, -8, 0), hips=(-0.010, -0.022, -0.015), hipsR=(2, -3, -1))), (3.55, dab(0.20, 1.53)), (3.85, dab(0.09, 1.36)), (4.15, dab(0.25, 1.44)), (4.4, dict(dab(0.06, 1.27), gaze=(9, 2, 2, 1))),
            (5.2, dict(up(r + [0.03, 0.05, 0], (-0.10, 1, 0.1)), gaze=(-6, -4, -10, 1), spine=(-5, 2, 4), hips=(-0.030, -0.014, 0.02), hipsR=(-1, 3, -4))), (6.0, dict(gaze=(-2, -4, -12, 1))), (7.1, dict(rest, **up(r, (-0.15, 1, -0.2)), **hip()))]
    return menu(keys)


def menu_cssh():
    """Reads, turns the page, looks up and quotes."""
    bk = np.array([0.045, 1.205, -0.315])
    b = dict(lay(bk, (0.0, 0.88, 0.47), (-0.15, 0.45, -0.88)), fingR="open", elbR=(0.7, -0.75, 0.3))
    pg = lambda x, y: left(bk[0] + x - 0.105, bk[1] + y + 0.050, bk[2] + 0.055, (0.86, -0.10, -0.42), (0.1, -0.80, -0.35), fingL="pinch", elbL=(-0.95, -0.3, 0.2))
    side = left(-0.105, 1.190, -0.235, (0.70, 0.10, -0.70), (0.2, 0.75, 0.60), fingL="open", elbL=(-0.9, -0.5, 0.2))
    quote = lambda y, z: left(-0.228, y, z, (0.05, 1, -0.18), (0.45, 0, -0.9), fingL="point", elbL=(-0.7, -0.75, 0.1))
    rest = dict(hips=(-0.026, -0.014, 0.0), hipsR=(1, -4, -3), spine=(5, 2, 4), gaze=(26, 1, 0, 1), jaw=(0,), **b)
    keys = [(0.0, dict(rest, **side)), (1.0, dict(rest, **side)), (1.7, dict(pg(0.11, 0.035), gaze=(26, 8, 0, 1))), (2.1, pg(0.02, 0.095)), (2.5, dict(pg(-0.09, 0.040), gaze=(26, -6, 0, 1))), (3.3, dict(side, gaze=(26, -3, 1, 1), jaw=(0,))),
            (4.2, dict(quote(1.500, -0.265), gaze=(-4, -2, 3, 1), spine=(-1, 0, 0), hips=(0.0, -0.010, 0.0), hipsR=(0, 0, 0))), (4.55, dict(quote(1.470, -0.285), gaze=(3, -2, 2, 1), jaw=(5,))), (4.9, dict(quote(1.505, -0.265), gaze=(-3, -3, 4, 1), jaw=(1,))), (5.25, dict(quote(1.475, -0.285), gaze=(2, -2, 3, 1), jaw=(5,))),
            (5.7, dict(quote(1.480, -0.275), gaze=(-2, -2, 0, 1), jaw=(0,))), (6.6, dict(side, gaze=(18, 0, 0, 1))), (7.3, dict(rest, **side))]
    return menu(keys)


def menu_cps():
    """Coffee from the steel mug, thumb behind the strap, warms up on her toes."""
    low = hold((0.200, 1.165, -0.300), (-0.05, 1, 0.02), (-1, 0, -0.15))
    y = unit((-0.04, 0.80, 0.60))
    sip = hold(np.array([0.0, 1.578, -0.176]) - y * 0.122, y, (-0.92, 0, -0.30))
    strap = left(-0.108, 1.290, -0.205, (0.35, 0.90, 0.10), (0.35, 0, 0.95), fingL="fist", elbL=(-0.75, -0.7, 0.1))
    rest = dict(hips=(0.034, -0.016, 0.0), hipsR=(1, 4, 4), spine=(2, -3, -5), gaze=(1, -4, 2, 1), fingR="cup", elbR=(0.85, -0.65, 0.05), clavL=(-1, 0), clavR=(-1, 0), **strap)
    keys = [(0.0, dict(rest, **low)), (1.2, dict(low, gaze=(4, 6, 3, 1))), (2.0, dict(sip, gaze=(-5, 0, 0, 1), spine=(-1, 0, 0), hips=(0.01, -0.010, 0.0), hipsR=(0, 0, 1))), (2.35, dict(gaze=(-13, 0, 0, 1), spine=(-4, 0, 0))), (2.95, dict(sip, gaze=(-14, 0, 0, 1), spine=(-5, 0, 0), clavL=(-1, 0), clavR=(-1, 0))),
            (3.75, dict(low, gaze=(4, 0, -5, 1), spine=(5, 0, 3), clavL=(5, 0), clavR=(5, 0), hips=(-0.022, -0.012, 0.0), hipsR=(1, -2, -3))), (4.3, dict(gaze=(-3, 0, -6, 1), spine=(-2, 1, 4), clavL=(-3, 0), clavR=(-3, 0))), (5.3, dict(low, gaze=(-9, -18, 0, 1), spine=(-1, -7, 4))), (6.2, dict(gaze=(0, -4, 2, 1))), (7.1, dict(rest, **low))]

    def heels(t, ch):
        add(ch, "hips", [0, 0.018 * beat(t, 4.9, 6.9, 0.3) * (0.5 - 0.5 * math.cos(TAU * 1.5 * (t - 4.9))), 0])
    return menu(keys, heels)


def menu_law():
    """The gavel at the shoulder, two knocks into the palm: order."""
    up = lambda a=0.0: hold((0.262, 1.170, -0.235), (0.24, math.cos(0.50 + a), math.sin(0.50 + a)), (-1, 0, 0.05))
    hit = lambda a: hold((0.165, 1.115, -0.300), (-0.86, 0.22 + math.sin(a), -0.34), (-0.25, -0.75, 0.62))
    palm = left(-0.265, 1.120, -0.350, (0.40, 0.05, -0.91), (0.10, 0.98, 0.0), fingL="cradle", elbL=(-0.85, -0.6, 0.15))
    rest = dict(hips=(0.022, -0.010, 0.0), hipsR=(0, 4, 3), spine=(-2, -3, -4), gaze=(-3, -3, 0, 1), fingR="grip", elbR=(0.85, -0.7, 0.05))
    keys = [(0.0, dict(rest, **up(), **hip())), (1.4, dict(rest, **up(), **hip())), (2.3, dict(hit(0.75), **palm, gaze=(6, -5, 0, 1), spine=(2, -5, 0), hips=(0, -0.012, 0.0), hipsR=(1, 0, 0))), (2.60, hit(0.0)), (2.90, hit(0.55)), (3.12, dict(hit(0.0), gaze=(-2, -4, 0, 1))),
            (3.7, dict(hit(0.02), **palm, gaze=(-5, -3, -2, 1), spine=(0, -4, 0))), (4.3, dict(hit(0.0), **palm, gaze=(3, -3, -2, 1))), (4.8, dict(gaze=(-3, -3, 0, 1))), (5.35, hold((0.255, 1.120, -0.300), (0.36, 0.50, -0.78), (-0.9, -0.2, 0.3))), (6.0, dict(rest, **up(0.12), **hip())), (6.4, up(-0.03)), (7.0, dict(rest, **up(), **hip()))]
    return menu(keys, None, dict(standing(0.100, 11)))


def menu_mills():
    """Warms both hands on a cup, shivers, and then sees the snow."""
    def cup(x, y, z, tip=0.0):
        d = (0, math.cos(tip), math.sin(tip))
        return dict(hold((x, y, z), d, (-0.72, 0, 0.69)), **hold((x, y - 0.012, z), d, (0.72, 0, 0.69), "L"))
    c, high = cup(0.0, 1.235, -0.325), cup(0.0, 1.425, -0.290)
    tense, loose = dict(clavL=(7, 6), clavR=(7, 6)), dict(clavL=(1, 0), clavR=(1, 0))
    rest = dict(hips=(0.018, -0.024, 0.0), hipsR=(3, 0, 2), spine=(7, 0, -2), gaze=(4, 0, 0, 1), jaw=(0,), fingL="cup", fingR="cup", elbL=(-0.7, -0.75, 0.1), elbR=(0.7, -0.75, 0.1), **tense)
    keys = [(0.0, dict(rest, **c)), (1.9, dict(rest, **c)), (2.8, dict(high, gaze=(13, 0, 0, 1), jaw=(4,), spine=(6, 0, 0))), (3.5, dict(high, gaze=(15, 0, 0, 1), jaw=(6,), **tense)),
            (4.4, dict(c, gaze=(-19, 15, 5, 1), spine=(-4, 5, 0), jaw=(7,), hips=(-0.012, -0.012, 0.0), hipsR=(0, 0, -1), **loose)), (5.4, dict(c, gaze=(-21, -12, -4, 1), spine=(-4, -5, 0), jaw=(8,), **loose)), (6.1, dict(gaze=(0, -3, 5, 1), jaw=(2,), spine=(3, 0, 0))), (7.0, dict(rest, **c))]

    def shiver(t, ch):
        k = beat(t, 0.5, 1.9, 0.25) + beat(t, 6.6, 7.6, 0.25)
        s = math.sin(TAU * 9 * t)
        add(ch, "spine", np.array([0.5, 1.4, 0]) * s * k)
        add(ch, "gaze", np.array([0.6, 1.0, 0, 0]) * math.sin(TAU * 9 * t + 1) * k)
        for h in ("handL", "handR"):
            add(ch, h, np.array([0.0025, 0.002, 0]) * s * k)
        add(ch, "hips", [0, -0.006 * k * (0.5 + 0.5 * math.sin(TAU * 3 * t)), 0])
    return menu(keys, shiver, dict(standing(0.110, 4)))


# ---------------------------------------------------------------- in the game, with nothing in the hands

def idle(keys, extra=None, base=None, length=6.0):
    b = dict(STAND, elbL=(-0.9, -0.55, 0.1), elbR=(0.9, -0.55, 0.1), tail=(130, 32, 0, 0), ears=(0, 0, 0, 0), jaw=(0,))
    b.update({k: v for s in "LR" for k, v in down(s).items() if k[:4] != "fing"})
    b.update(base or {})
    return keyed(keys, length, loop=True, base=b, extra=layers(breathe(length / 2, 1.0, 0.004), *([extra] if extra else []))), {"loop": True}


def both(x, y, z, point, palm, elb=(0.9, -0.55, 0.1), fing="relaxed"):
    m = lambda v: (-v[0], v[1], v[2])
    return dict(handR=(x, y, z), handL=(-x, y, z), pointR=point, pointL=m(point), palmR=palm, palmL=m(palm), elbR=elb, elbL=m(elb), ikL=1, ikR=1, fingL=fing, fingR=fing)


def idles():
    on_left, on_right, even = dict(hips=(-0.032, -0.014, 0.0), hipsR=(1, -3, -4)), dict(hips=(0.032, -0.014, 0.0), hipsR=(1, 3, 4)), dict(hips=(0, -0.010, 0.0), hipsR=(0, 0, 0))
    bow_l, bow_r = dict(spine=(1, 3, 5)), dict(spine=(1, -3, -5))
    out = {}
    # Sniffs the air, listens in two directions.
    out["husky"] = idle([(0.0, dict(on_right, **bow_r, gaze=(1, 0, 3, 1), ears=(0, 0, 0, 0), jaw=(3,))), (1.0, dict(gaze=(-11, 10, 0, 1), ears=(8, 0, 8, 0), jaw=(0,))), (1.35, dict(gaze=(-8, 12, 0, 1))), (1.7, dict(gaze=(-12, 13, 0, 1))), (2.6, dict(on_left, **bow_l, gaze=(2, -16, -6, 1), ears=(-6, 8, 10, 0))), (2.8, dict(ears=(6, 0, 10, 0))),
                             (3.0, dict(ears=(-6, 8, 10, 0), jaw=(0,))), (4.0, dict(gaze=(0, -5, 8, 1), ears=(4, 0, 4, 0), jaw=(6,)))], wag(2.0, 11), dict(standing(0.13, 12), armL=(6, 13, 4, 26, 24, 8, 0), armR=(6, 13, 4, 26, 24, 8, 0)))
    # Hands behind the back.
    behind = both(0.062, 0.985, 0.200, (-0.72, -0.66, 0.05), (0.10, 0, 1), (0.95, 0.1, 0.45))
    out["aoun"] = idle([(0.0, dict(behind, hips=(0.0, -0.006, 0.0), hipsR=(-1, 0, 0), spine=(-3, 0, 0), gaze=(0, -4, 0, 1))), (1.6, dict(gaze=(-1, 14, 1, 1), spine=(-3, 4, 1), hips=(0.012, -0.007, 0))), (3.0, dict(gaze=(5, 3, 0, 1), spine=(-2, 1, 0))), (3.4, dict(gaze=(-1, 0, 0, 1))), (4.6, dict(gaze=(0, -13, -2, 1), spine=(-3, -4, -1), hips=(-0.012, -0.007, 0)))], None, dict(standing(0.105, 11)))
    # Hands folded in front of the belt.
    fold = dict(handR=(0.098, 1.000, -0.262), handL=(-0.098, 1.012, -0.278), pointR=(-0.90, -0.38, -0.05), pointL=(0.90, -0.38, -0.05), palmR=(0, 0, 1), palmL=(0, 0, 1), ikL=1, ikR=1, elbR=(0.95, -0.3, 0.2), elbL=(-0.95, -0.3, 0.2))
    out["law"] = idle([(0.0, dict(fold, hips=(0.010, -0.008, 0.0), hipsR=(0, 0, 1), spine=(-2, 0, -1), gaze=(-3, -3, 0, 1))), (2.0, dict(gaze=(-3, 15, 0, 1), spine=(-2, 5, -1))), (3.6, dict(gaze=(-2, -2, 4, 1), spine=(-2, 0, 0))), (4.8, dict(gaze=(-4, -14, 0, 1), spine=(-2, -4, 0)))], None, dict(standing(0.095, 11)))
    # Hands on the hips: checks the building, top to bottom. The nurse stretches her neck instead.
    hips = dict(hip("L"), **hip("R"))
    out["coe"] = idle([(0.0, dict(hips, **on_right, **bow_r, gaze=(-2, 0, 0, 1))), (1.4, dict(gaze=(-17, 22, 0, 1), spine=(-3, 6, -4))), (2.6, dict(even, gaze=(-15, -8, 0, 1), spine=(-3, -2, 0))), (3.6, dict(gaze=(12, -12, 0, 1), spine=(3, -3, 4))), (4.2, dict(gaze=(4, -6, 0, 1))), (4.6, dict(gaze=(8, -4, 0, 1)))], None, dict(standing(0.135, 14)))
    out["bouve"] = idle([(0.0, dict(hips, **on_left, **bow_l, gaze=(0, 2, 0, 1), clavL=(-1, 0), clavR=(-1, 0))), (1.3, dict(gaze=(4, 2, 17, 1), clavL=(-3, 0), clavR=(-3, 0))), (2.4, dict(even, gaze=(4, 0, -17, 1), spine=(1, 0, 0))), (3.4, dict(on_right, **bow_r, gaze=(-1, -14, 0, 1), clavL=(6, 0), clavR=(6, 0))), (4.0, dict(clavL=(-3, 0), clavR=(-3, 0))), (4.9, dict(gaze=(0, 8, 0, 1)))])
    # Hands at the straps of the pack.
    straps = both(0.112, 1.300, -0.205, (-0.32, 0.93, 0.10), (-0.30, 0, 0.95), (0.80, -0.65, 0.1), "fist")

    def music(t, ch):
        s = math.sin(TAU * 1.5 * t)
        add(ch, "gaze", [3.4 * s, 0, 0, 0])
        add(ch, "hips", [0, -0.004 * abs(s), 0])
    out["khoury"] = idle([(0.0, dict(straps, **on_right, **bow_r, gaze=(5, 0, 0, 1))), (1.5, dict(gaze=(6, 11, 5, 1))), (3.0, dict(on_left, **bow_l, gaze=(5, 0, -4, 1))), (4.5, dict(gaze=(4, -13, -5, 1)))], music)
    toes = lambda t, ch: add(ch, "hips", [0, 0.016 * beat(t, 2.0, 4.0, 0.3) * (0.5 - 0.5 * math.cos(TAU * 1.5 * (t - 2.0))), 0])
    out["cps"] = idle([(0.0, dict(straps, **on_left, **bow_l, gaze=(1, 0, 0, 1), clavL=(-1, 0), clavR=(-1, 0))), (1.3, dict(gaze=(-4, 17, 0, 1))), (2.6, dict(even, spine=(3, 0, 0), gaze=(3, 2, 0, 1), clavL=(6, 0), clavR=(6, 0))), (4.2, dict(on_right, **bow_r, gaze=(-2, -15, 0, 1), clavL=(-2, 0), clavR=(-2, 0))), (5.2, dict(gaze=(1, -4, 0, 1)))], toes)
    # Looks at the watch.
    see = left(-0.060, 1.265, -0.300, (0.92, 0.10, -0.25), (0.05, -0.72, -0.66), elbL=(-0.95, -0.25, 0.1), fingL="relaxed")
    out["dmsb"] = idle([(0.0, dict(on_right, spine=(-2, -3, -5), gaze=(-2, 0, 0, 1), **down("L"))), (1.4, dict(gaze=(-3, 15, 0, 1), spine=(-2, 0, -5), **down("L"))), (2.4, dict(see, **even, gaze=(23, -3, 0, 1), spine=(3, -2, 0))), (3.2, dict(see, gaze=(24, -3, 0, 1))), (4.3, dict(on_left, spine=(-2, 3, 5), gaze=(-3, -10, 0, 1), **down("L"))), (5.2, dict(down("L"), gaze=(-2, -4, 0, 1)))], None, dict(standing(0.115, 12)))
    # A frame of two hands around the view.
    view = dict(handR=(0.155, 1.500, -0.420), handL=(-0.155, 1.585, -0.420), pointR=(-0.35, 0.93, -0.05), pointL=(0.35, -0.93, -0.05), palmR=(0, 0, -1), palmL=(0, 0, 1), ikL=1, ikR=1, elbR=(0.95, -0.4, 0.1), elbL=(-0.95, -0.1, 0.1), fingL="point", fingR="point")
    rest = dict(down("L"), **down("R"))
    out["camd"] = idle([(0.0, dict(rest, **on_right, **bow_r, gaze=(0, 0, 5, 1))), (1.2, dict(rest, gaze=(-2, 10, 9, 1))), (2.2, dict(view, **even, gaze=(1, 0, -6, 1), spine=(-1, 0, 0))), (3.4, dict(view, gaze=(1, 0, 8, 1), spine=(-3, 0, 0))), (4.5, dict(rest, **on_left, **bow_l, gaze=(0, -8, -8, 1)))])
    # Hand at the chin.
    think = dict(handR=(0.052, 1.430, -0.235), pointR=(-0.35, 0.90, 0.20), palmR=(-0.45, -0.15, 0.88), elbR=(0.45, -0.95, 0.0), ikR=1, fingR="point", handL=(0.085, 1.120, -0.245), pointL=(0.95, 0.15, 0.10), palmL=(0, 0.2, 1), elbL=(-0.9, -0.4, 0.1), ikL=1, fingL="relaxed")
    out["cssh"] = idle([(0.0, dict(think, **on_right, **bow_r, gaze=(4, 2, 5, 1))), (1.6, dict(gaze=(-10, 14, 4, 1), spine=(0, 2, -4))), (3.2, dict(think, **on_left, **bow_l, gaze=(6, 0, -5, 1))), (3.6, dict(gaze=(1, 0, -5, 1))), (4.0, dict(gaze=(6, 0, -4, 1))), (5.0, dict(gaze=(-4, -10, 0, 1)))])
    # Straightens the goggles on the forehead.
    gog = dict(handR=(0.075, 1.690, -0.185), pointR=(-0.75, 0.60, -0.10), palmR=(-0.2, -0.2, 0.95), elbR=(0.95, -0.25, 0.0), ikR=1, fingR="pinch")
    out["cos"] = idle([(0.0, dict(on_left, **bow_l, gaze=(1, 0, 0, 1), **down("R"))), (1.4, dict(gaze=(4, 14, 5, 1), **down("R"))), (2.4, dict(gog, **even, gaze=(3, 2, 0, 1), spine=(1, 0, 0))), (2.9, dict(gog, gaze=(-2, 0, 0, 1))), (4.0, dict(on_right, **bow_r, gaze=(-3, -10, -3, 1), **down("R"))), (5.1, dict(gaze=(0, -3, 0, 1), **down("R")))])
    # Hugs himself in the cold, then looks at the snow.
    hug = dict(handR=(-0.120, 1.235, -0.268), handL=(0.120, 1.200, -0.300), pointR=(-0.88, 0.42, 0.15), pointL=(0.88, 0.42, 0.15), palmR=(0.1, 0, 1), palmL=(-0.1, 0, 1), elbR=(0.75, -0.75, 0.0), elbL=(-0.75, -0.75, 0.0), ikL=1, ikR=1)
    tense, loose = dict(clavL=(6, 4), clavR=(6, 4)), dict(clavL=(1, 0), clavR=(1, 0))

    def rub(t, ch):
        k = beat(t, 0.4, 2.2, 0.3) + beat(t, 4.6, 5.8, 0.3)
        s = math.sin(TAU * 2.5 * t)
        add(ch, "handR", [0, 0.028 * s * k, 0])
        add(ch, "handL", [0, -0.028 * s * k, 0])
        add(ch, "spine", [0, 1.0 * math.sin(TAU * 8 * t) * k, 0])
    out["mills"] = idle([(0.0, dict(hug, hips=(0.01, -0.022, 0.0), hipsR=(3, 0, 1), spine=(6, 0, 0), gaze=(5, 0, 0, 1), **tense)), (2.4, dict(gaze=(-16, 12, 3, 1), spine=(-1, 3, 0), **loose)), (3.6, dict(gaze=(-14, -12, -3, 1), spine=(-1, -3, 0), **loose)), (4.7, dict(gaze=(6, 0, 0, 1), spine=(6, 0, 0), **tense))], rub, dict(standing(0.105, 4)))
    return out


def build():
    menus = {"hockey": menu_hockey, "husky": menu_husky, "aoun": menu_aoun, "cos": menu_cos, "coe": menu_coe, "khoury": menu_khoury, "bouve": menu_bouve, "dmsb": menu_dmsb, "camd": menu_camd, "cssh": menu_cssh, "cps": menu_cps, "law": menu_law, "mills": menu_mills}
    out = {f"menu_{k}": f() for k, f in menus.items()}
    out.update({f"idle_{k}": v for k, v in idles().items()})
    return out
