"""Beds that run underneath the match. Everything is built from periodic parts, so a loop joins its own start exactly.

Nothing in here may sound like a footstep, a door or a shot: players listen for those."""
from dsp import *
from registry import add
from weapons import jit

BLOCK = 4096      # loops are whole numbers of the longest analysis window


def length(seconds):
    return int(seconds * SR / BLOCK) * BLOCK


def curve(x, t):
    """Samples a periodic curve at the frame times that paint() asks for."""
    return np.interp(t, np.arange(0, len(x), 256) / SR, x[::256], period=len(x) / SR)


def bed(n, r, gain, win=4096):
    return norm(paint(white(n, r), gain, win, circ=True))


def wide(left, right, center=0.55):
    """Two channels that share enough to stay solid in mono."""
    m = (left + right) / 2
    return np.stack([center * m + (1 - center) * left, center * m + (1 - center) * right]) * 1.2


def place(out, x, at, pan, gain):
    """Adds a mono event to a stereo loop. pan is -1 to 1."""
    a = (pan + 1) * np.pi / 4
    put(out[0], x, at, gain * np.cos(a), circ=True)
    put(out[1], x, at, gain * np.sin(a), circ=True)


def loop(name, seconds, level, **kw):
    def wrap(fn):
        add(name, fn, 1, "ambience", level, -22.0, squeeze=6.0, trimmed=False, fin=0, fout=0, loop=True, stream=True, jitter=0.0, priority=0, seconds=seconds, **kw)
        return fn
    return wrap


# ---------------------------------------------------------------- birds

def whistle(f, seconds, r, wobble=0.008):
    n = N(seconds)
    c = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(f)), f) * (1 + wobble * wander(n, r, 60, -1, 1))
    return (sweep(n, c) + 0.1 * sweep(n, 2 * c)) * bump(n, seconds / 2, seconds / 2, 0.9) * wander(n, r, 45, 0.55, 1)


def chickadee(r):
    """Black-capped chickadee, the state bird, saying its own name: two quick high notes, then buzzy ones."""
    n = N(1.35)
    x = np.zeros(n)
    k = jit(r, 0.04)
    put(x, whistle([5200 * k, 7600 * k, 6100 * k], 0.045, r), 0.02, 0.8)
    put(x, whistle([7000 * k, 5400 * k], 0.04, r), 0.09, 0.7)
    at = 0.19
    for i in range(r.integers(3, 6)):
        m = N(r.uniform(0.11, 0.14))
        bend = np.interp(np.linspace(0, 1, m), [0, 0.2, 1], [1.05, 1.0, 0.955]) * (1 + 0.012 * wander(m, r, 200, -1, 1))
        ph = TAU * k * np.cumsum(bend) / SR
        y = sum(np.sin((3080 + 405 * j) * ph + j * 2) * g for j, g in enumerate((0.35, 0.8, 1.0, 0.85, 0.5, 0.25))) * (0.45 + 0.55 * wander(m, r, 260))
        put(x, norm(y + 0.25 * band(white(m, r), 3000, 5600)) * bump(m, m / SR / 2, m / SR / 2, 0.5), at, 0.6 * 0.94 ** i)
        at += m / SR + r.uniform(0.028, 0.045)
    return x


def sparrow(r):
    n = N(1.9)
    x = np.zeros(n)
    at = 0.02
    for _ in range(r.integers(3, 6)):
        k = jit(r, 0.08)
        put(x, whistle([2900 * k, 5300 * k, 3600 * k, 4300 * k], r.uniform(0.055, 0.09), r, 0.02), at, r.uniform(0.5, 1))
        at += r.uniform(0.22, 0.42)
    return x


def far_away(x, r, wet=0.28, cut=7000):
    return near(lp(x, cut, 2), r, wet, 0.45, 5000)


add("bird.chickadee", lambda v, r: far_away(chickadee(r), r), 4, "ambient", -39.0, -20.0, fin=0.004, fout=0.1, priority=8, jitter=0.04)
add("bird.sparrow", lambda v, r: far_away(sparrow(r), r), 4, "ambient", -39.0, -20.0, fin=0.004, fout=0.1, priority=8, jitter=0.05)


# ---------------------------------------------------------------- outdoors

def traffic(n, r, passes, level=1.0):
    """City at a distance: a low wash and single cars that swell and fade across the image."""
    drift = wander(n, r, 0.12, 0.55, 1)
    ch = [bed(n, r, lambda f, t: (around(f, 120, 1.0) + 0.5 * around(f, 420, 0.9) + 0.06 * around(f, 1500, 0.8)) * curve(drift, t)) for _ in range(2)]
    out = wide(*ch, 0.4)
    for i in range(passes):
        w = r.uniform(3.2, 5.0)
        m = N(2 * w)
        s = T(m) / (2 * w)
        e = 1 / (1 + ((s - 0.5) * 9) ** 2) * bump(m, w, w, 0.8)
        car = norm(paint(white(m, r), lambda f, t: around(f, 700 * jit(r, 0.0), 0.9) + 0.6 * around(f, 180, 0.7), 1024)) * e
        d = 1 if r.random() < 0.5 else -1
        pan = d * (s * 1.5 - 0.75)
        at = (i + r.uniform(0.1, 0.9)) * n / SR / passes
        g = level * r.uniform(0.16, 0.34)
        put(out[0], car * np.cos((pan + 1) * np.pi / 4), at, g, circ=True)
        put(out[1], car * np.sin((pan + 1) * np.pi / 4), at, g, circ=True)
    return out


@loop("amb.campusDay", 48, -41.0)
def campus_day(v, r):
    n = length(48)
    air = wander(n, r, 0.25, 0.25, 1, 1.4)
    out = 0.75 * traffic(n, r, 6) + 0.22 * wide(*[bed(n, r, lambda f, t: around(f, 650, 1.1) * curve(air, t)) for _ in range(2)])
    for fn, at, pan, g in ((sparrow, 5.2, -0.6, 0.05), (chickadee, 14.0, 0.7, 0.05), (sparrow, 23.4, 0.35, 0.035), (sparrow, 31.7, -0.8, 0.04),
                           (chickadee, 40.9, -0.3, 0.04)):
        place(out, far_away(fn(r), r, 0.5, 5200), at, pan, g)
    return out


@loop("amb.wind", 40, -38.0)
def wind_winter(v, r):
    """Winter wind around brick corners and through bare branches."""
    n = length(40)
    gust = wander(n, r, 0.35, 0.12, 1, 1.3)
    lag = np.roll(gust, N(0.35))
    f1, f2 = wander(n, r, 0.5, 0.85, 1.2), wander(n, r, 0.4, 0.9, 1.15)

    def ch(g):
        body_ = bed(n, r, lambda f, t: around(f, 210 + 260 * curve(g, t), 1.15) * (0.25 + 0.75 * curve(g, t)))
        twigs = bed(n, r, lambda f, t: around(f, 2300, 0.9) * curve(g, t) ** 2)
        song = bed(n, r, lambda f, t: (around(f, 540 * curve(f1, t), 0.055) + 0.7 * around(f, 815 * curve(f2, t), 0.05)) * curve(g, t) ** 2.5)
        return body_ + 0.08 * twigs + 0.3 * song
    return wide(ch(gust), ch(lag), 0.45)


@loop("amb.night", 48, -44.0)
def night(v, r):
    """The quads after dark: roof fans, a buzzing lamp, a road far away."""
    n = length(48)
    out = 0.6 * traffic(n, r, 3, 0.8)
    fans = wide(*[bed(n, r, lambda f, t: around(f, 155, 0.35) + 0.5 * around(f, 310, 0.3) + 0.12 * around(f, 900, 0.8)) for _ in range(2)], 0.5)
    t = np.arange(n) / SR
    whole = lambda f: round(f * n / SR) * SR / n      # a whole number of cycles per loop
    lamp = sum(a * np.sin(TAU * whole(f) * t + f) for f, a in ((120, 1), (240, 0.5), (360, 0.55), (600, 0.25), (840, 0.12))) * wander(n, r, 0.6, 0.7, 1)
    out = out + 0.4 * fans + 0.035 * norm(lamp) * np.array([[0.4], [1.0]])
    air = wander(n, r, 0.3, 0.1, 1, 1.6)
    return out + 0.2 * wide(*[bed(n, r, lambda f, t: around(f, 480, 1.0) * curve(air, t)) for _ in range(2)])


# ---------------------------------------------------------------- indoors

def vent(n, r, peaks, slow=0.3, depth=0.25):
    m = wander(n, r, slow, 1 - depth, 1)
    return wide(*[bed(n, r, lambda f, t: sum(a * around(f, fc, w) for fc, w, a in peaks) * curve(m, t)) for _ in range(2)], 0.5)


@loop("amb.room", 30, -48.0)
def room_tone(v, r):
    n = length(30)
    return vent(n, r, ((95, 0.6, 1), (240, 0.7, 0.55), (900, 1.0, 0.10), (3500, 1.0, 0.018)))


@loop("amb.corridor", 36, -45.0)
def corridor(v, r):
    """Ducts above a dropped ceiling. The parallel walls colour the air."""
    n = length(36)
    x = vent(n, r, ((82, 0.12, 1), (164, 0.10, 0.75), (246, 0.10, 0.5), (400, 0.6, 0.28), (1250, 0.9, 0.05)), 0.2, 0.35)
    t = np.arange(n) / SR
    whole = lambda f: round(f * n / SR) * SR / n
    tube = sum(a * np.sin(TAU * whole(f) * t + f) for f, a in ((120, 0.7), (240, 1), (480, 0.35), (720, 0.2), (960, 0.12)))
    return x + 0.03 * norm(tube) * wander(n, r, 1.5, 0.75, 1)


@loop("amb.library", 36, -49.0)
def library(v, r):
    """Hush: soft air from slot diffusers and, now and then, a page."""
    n = length(36)
    out = vent(n, r, ((110, 0.6, 0.7), (380, 0.9, 0.5), (1500, 1.1, 0.22), (5000, 0.9, 0.05)), 0.15, 0.15)
    for at, pan in ((6.1, -0.6), (17.3, 0.5), (27.9, 0.1)):
        m = N(0.55)
        e = bump(m, 0.16, 0.14) + 0.6 * bump(m, 0.36, 0.1)
        page = norm(noise(m, r, (300, -26), (1200, -4), (3500, 0), (9000, -10)) * e * wander(m, r, 40, 0.3, 1))
        place(out, near(page, r, 0.5, 0.5), at, pan, 0.085)
    return out


@loop("amb.gym", 36, -44.0)
def gym(v, r):
    """A big hard hall: slow fans under the roof and the lights singing."""
    n = length(36)
    x = vent(n, r, ((68, 0.35, 1), (137, 0.4, 0.8), (290, 0.7, 0.4), (760, 0.8, 0.12), (2600, 0.9, 0.02)), 0.35, 0.4)
    t = np.arange(n) / SR
    whole = lambda f: round(f * n / SR) * SR / n
    lights = sum(a * np.sin(TAU * whole(f) * t + f) for f, a in ((120, 0.5), (240, 0.5), (360, 1), (480, 0.45), (1080, 0.25), (1560, 0.12)))
    return x + 0.04 * norm(lights) * np.array([[1.0], [0.8]]) * wander(n, r, 0.8, 0.7, 1)


@loop("amb.arena", 40, -45.0)
def arena(v, r):
    """Matthews Arena between two games: behind the boards two compressors keep the ice cold, almost in step, and high up the air hardly moves."""
    n = length(40)
    t = np.arange(n) / SR
    whole = lambda f: round(f * n / SR) * SR / n
    plant = sum(a * (np.sin(TAU * whole(f) * t + f) + 0.8 * np.sin(TAU * whole(f + d) * t + 2 * f)) for f, d, a in ((59, 0.17, 0.8), (118, 0.3, 1), (177, 0.45, 0.45), (236, 0.6, 0.5), (354, 0.9, 0.2), (472, 1.2, 0.12)))
    pumps = vent(n, r, ((118, 0.12, 1), (240, 0.2, 0.45), (520, 0.5, 0.12)), 0.5, 0.2)
    roof = vent(n, r, ((66, 0.45, 1), (150, 0.6, 0.7), (380, 0.8, 0.35), (1100, 0.9, 0.09), (3200, 0.9, 0.014)), 0.12, 0.45)
    out = 0.30 * norm(plant) * np.array([[1.0], [0.72]]) + 0.35 * pumps * np.array([[1.0], [0.75]]) + 0.9 * roof
    for at, pan, g in ((11.3, 0.5, 0.030), (29.6, -0.6, 0.022)):       # the ice settles
        place(out, far_away(ice_chirp(N(0.9), r, 0.05, 5200, 240, 0.5), r, 0.8, 4200), at, pan, g)
    return out


@loop("amb.tunnel", 40, -42.0)
def tunnel(v, r):
    """Under Huntington Avenue: moving air, a deep note in the tube, drips with a long way to fall."""
    n = length(40)
    draught = wander(n, r, 0.2, 0.35, 1)
    x = wide(*[bed(n, r, lambda f, t: (around(f, 61, 0.14) + 0.8 * around(f, 122, 0.12) + 0.5 * around(f, 187, 0.12) + 0.35 * around(f, 420, 0.8)) * curve(draught, t)) for _ in range(2)], 0.45)
    ir = room("drip", 2.6, 2.4, r, 0.02, ((0.06, -4, 5000), (0.13, -8, 4000)), 0.5, 150, 6000)
    for at in (2.2, 7.9, 9.0, 15.6, 22.3, 23.1, 30.8, 36.4):
        f = 900 * 1.9 ** r.random()
        m = N(0.12)
        d = np.sin(TAU * f * (T(m) + 7 * T(m) ** 2)) * decay(m, 0.05, attack=0.0007)
        wet = np.stack([convolve(d, ir[c]) for c in (0, 1)])
        wet = wet / np.abs(wet).max()
        p = r.uniform(-0.8, 0.8)
        g = 0.09 * r.uniform(0.4, 1)
        place(x, d, at, p, g)
        put(x, wet * 0.6, at, g, circ=True)
    return x


# ---------------------------------------------------------------- the Nor'easter

@loop("amb.stormFar", 40, -36.0)
def storm_far(v, r):
    """A wall of weather some blocks away: felt more than heard."""
    n = length(40)
    surge = wander(n, r, 0.22, 0.45, 1)
    lag = np.roll(surge, N(0.8))
    ch = [bed(n, r, lambda f, t: (around(f, 58, 0.7) + 0.75 * around(f, 150, 0.7) + 0.4 * around(f, 360 + 120 * curve(g, t), 0.6)) * curve(g, t), 4096) for g in (surge, lag)]
    return wide(*ch, 0.4)


def howl(n, r, gust, base, spread, width=0.045, p=2.2):
    """Wind singing in a gap: a narrow band of noise that climbs with the gust."""
    d = wander(n, r, 0.5, 0.92, 1.1)
    return bed(n, r, lambda f, t: around(f, base * (1 + spread * curve(gust, t)) * curve(d, t), width) * curve(gust, t) ** p)


@loop("amb.stormNear", 40, -27.0)
def storm_near(v, r):
    n = length(40)
    gust = wander(n, r, 0.5, 0.1, 1, 1.25)
    lag = np.roll(gust, N(0.25))

    def ch(g):
        roar = bed(n, r, lambda f, t: (around(f, 90, 0.8) + 0.9 * around(f, 260 + 420 * curve(g, t), 1.1)) * (0.35 + 0.65 * curve(g, t)))
        snow = bed(n, r, lambda f, t: around(f, 4200, 0.9) * (0.15 + 0.85 * curve(g, t)) ** 1.8, 1024)
        return roar + 0.14 * snow + 0.34 * howl(n, r, g, 380, 0.7, 0.05, 1.8)
    return wide(ch(gust), ch(lag), 0.4)


@loop("amb.stormInside", 44, -21.0)
def storm_inside(v, r):
    """Inside the wall: the roar never stops, several howls at once, ice crystals against the hood. The howls are broad: as pure
    tones that climb and fall they were taken for a siren."""
    n = length(44)
    gust = wander(n, r, 0.65, 0.1, 1, 1.15)
    buffet = wander(n, r, 8, 0.7, 1)

    def ch(g):
        roar = bed(n, r, lambda f, t: (0.8 * around(f, 75, 0.8) + around(f, 280 + 480 * curve(g, t), 1.0) + 0.05 * around(f, 1900, 0.8)) * (0.35 + 0.65 * curve(g, t)))
        howls = howl(n, r, g, 330, 0.75, 0.15, 1.6) + 0.8 * howl(n, r, np.roll(g, N(0.9)), 520, 0.6, 0.12, 1.8) + 0.5 * howl(n, r, np.roll(g, N(1.7)), 880, 0.45, 0.105, 2.0)
        ice = grains(n, 900 * (0.2 + 0.8 * g) ** 2, r, 2800, 11000, (1.5, 6), 1.0, circ=True)
        hiss = bed(n, r, lambda f, t: around(f, 5200, 0.8) * (0.2 + 0.8 * curve(g, t)) ** 1.6, 1024)
        return roar * buffet + 0.35 * norm(howls) + 0.07 * norm(ice) + 0.09 * hiss
    return wide(ch(gust), ch(np.roll(gust, N(0.18))), 0.4)


@loop("amb.stormIndoors", 40, -33.0)
def storm_indoors(v, r):
    """The same storm from behind walls: the building leans, windows whistle."""
    n = length(40)
    gust = wander(n, r, 0.4, 0.25, 1, 1.2)

    def ch(g):
        press = bed(n, r, lambda f, t: (around(f, 62, 0.6) + 0.6 * around(f, 140, 0.6) + 0.18 * around(f, 420, 0.6)) * curve(g, t))
        gap = howl(n, r, g, 690, 0.35, 0.03, 3.0) + 0.6 * howl(n, r, np.roll(g, N(1.2)), 1060, 0.3, 0.025, 3.5)
        pane = norm(grains(n, 60 * g ** 3, r, 180, 900, (2, 6), 0.7, circ=True))
        return press + 0.12 * norm(gap) + 0.05 * pane
    return wide(ch(gust), ch(np.roll(gust, N(0.4))), 0.45)
