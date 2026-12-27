"""The list of every sound. Generator modules add to SOUNDS; build.py renders, masters and encodes them."""
import sys

SOUNDS = {}

# How the engine treats each kind of sound. group is the volume slider it belongs to. curve is the level in dB at a
# distance in metres (straight lines on a log-distance axis, silent beyond the last point). wall is what a solid
# obstacle does at full occlusion: dB and a low-pass in Hz. send is the reverb level in dB, limit the number of voices
# at a time. delayed sounds arrive at the speed of sound. Everything with a place in the world is pushed down while a
# warning sounds, except for what is over it.
CLASSES = dict(
    shot=dict(group="effects", limit=14, send=-15, wall=(-9, 650), delayed=True,
              curve=((2, 0), (5, -4), (10, -8), (20, -12), (40, -16), (70, -20), (110, -27), (150, -60))),
    # Takes over from shot between 50 and 110 m. Together they fall steadily, see "distance" in check/engine.
    shotFar=dict(group="effects", limit=10, send=-20, wall=(-5, 900), delayed=True,
                 curve=((40, -60), (48, -31), (55, -27.5), (70, -23.8), (110, -21.6), (150, -21.8), (200, -23), (350, -26.5), (600, -33), (800, -60))),
    explosion=dict(group="effects", limit=8, send=-12, wall=(-8, 600), delayed=True,
                   curve=((3, 0), (8, -3), (20, -8), (50, -14), (100, -20), (200, -28), (350, -36), (450, -60))),
    glass=dict(group="effects", limit=5, send=-14, wall=(-8, 900), delayed=True, curve=((3, 0), (8, -4), (20, -9), (50, -16), (100, -23), (180, -34), (230, -60))),
    melee=dict(group="effects", limit=8, send=-18, wall=(-10, 700), curve=((2, 0), (5, -4), (10, -10), (20, -18), (35, -28), (45, -60))),
    handling=dict(group="effects", limit=8, send=-22, wall=(-10, 800), curve=((1.5, 0), (4, -5), (8, -11), (14, -18), (22, -28), (28, -60))),
    interact=dict(group="effects", limit=8, send=-18, wall=(-9, 800), curve=((2, 0), (5, -4), (10, -9), (18, -15), (30, -24), (40, -60))),
    impact=dict(group="effects", limit=10, send=-18, wall=(-9, 700), curve=((2.5, 0), (6, -4), (12, -9), (25, -16), (45, -24), (70, -34), (85, -60))),
    whizz=dict(group="effects", limit=4, send=-30, wall=(-6, 1500), curve=((2, 0), (5, -6), (10, -14), (20, -60))),
    decoy=dict(group="effects", limit=4, send=-15, wall=(-7, 900), curve=((2, 0), (6, -3), (15, -8), (30, -14), (55, -22), (80, -60))),
    footstep=dict(group="effects", limit=14, send=-20, wall=(-6, 900), curve=((2, 0), (5, -2), (10, -6), (15, -11), (22, -18), (28, -25), (35, -34), (42, -60))),
    loopSmall=dict(group="effects", limit=6, send=-20, wall=(-9, 700), curve=((1, 0), (3, -6), (7, -14), (14, -24), (20, -60))),
    loopLarge=dict(group="effects", limit=4, send=-22, wall=(-8, 500), curve=((10, 0), (25, -4), (60, -9), (120, -15), (250, -23), (450, -32), (600, -60))),
    ambient=dict(group="effects", limit=4, send=-22, wall=(-12, 900), curve=((10, 0), (25, -4), (60, -10), (120, -20), (200, -60))),
    # Per car. The engine moves these along the car to the point nearest to the ears, so the distances can be short.
    trainRoll=dict(group="effects", limit=12, send=-18, wall=(-11, 420), curve=((3, 0), (6, -2), (12, -4.5), (25, -8), (60, -13), (120, -19), (220, -28), (330, -60))),
    trainTone=dict(group="effects", limit=8, send=-16, wall=(-12, 700), curve=((3, 0), (6, -4), (12, -8), (25, -13), (60, -20), (120, -29), (180, -60))),
    trainAxle=dict(group="effects", limit=8, send=-18, wall=(-11, 420), curve=((3, 0), (6, -4), (12, -8), (25, -14), (60, -23), (90, -60))),
    trainPart=dict(group="effects", limit=8, send=-16, wall=(-10, 650), curve=((3, 0), (6, -3), (12, -7), (25, -13), (60, -22), (110, -34), (130, -60))),
    rails=dict(group="effects", limit=2, send=-24, wall=(-14, 900), curve=((1.7, 0), (3, -3), (5, -9), (9, -20), (13, -60))),
    horn=dict(group="effects", limit=4, send=-10, wall=(-7, 1200), delayed=True, over=True, curve=((10, 0), (25, -3), (60, -7), (120, -12), (250, -20), (450, -31), (700, -60))),
    flat=dict(group="effects", limit=8), flatLoop=dict(group="effects", limit=6), ui=dict(group="effects", limit=6),
    ambience=dict(group="effects"), music=dict(group="music"), stinger=dict(group="music", limit=2), space=dict(group="effects"))


def add(name, fn, count=4, cls="impact", gain=0.0, lufs=-16.0, peak=-1.0, squeeze=4.0, jitter=0.03, fout=0.012, fin=0.0005,
        trimmed=True, **meta):
    """fn(v, r) returns the raw samples of variation v using the random generator r.

    lufs, peak and squeeze control mastering (see dsp.master). The rest is for the engine: cls picks an entry of CLASSES,
    gain is the loudness in the game in LUFS (loudest 125 ms, or the average of a loop) at the reference distance, and
    jitter is the random pitch range as a fraction. meta: priority 0 to 100, loop, stream (played from disk), duck
    (pushes everything else down while it plays), raw (not mastered)."""
    assert name not in SOUNDS, name
    assert cls in CLASSES, cls
    frame = sys._getframe(1)
    while frame.f_globals["__name__"] == __name__:
        frame = frame.f_back
    SOUNDS[name] = dict(fn=fn, count=count, cls=cls, gain=gain, lufs=lufs, peak=peak, squeeze=squeeze, jitter=jitter,
                        fout=fout, fin=fin, trimmed=trimmed, module=frame.f_globals["__name__"], meta=meta)


def sound(name, *args, **kw):
    """Decorator form of add."""
    def wrap(fn):
        add(name, fn, *args, **kw)
        return fn
    return wrap
