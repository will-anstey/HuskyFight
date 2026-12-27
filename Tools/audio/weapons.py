"""Weapons and throwables: frost and hockey gadgets. Pneumatics, wood, ice, rubber and cloth, never gunpowder."""
from dsp import *
from registry import add, sound


def jit(r, amount=0.05):
    return 1 + amount * r.uniform(-1, 1)


def puff(n, r, hi, lo, tau, t60, attack=0.0008, floor=250):
    """Burst of air whose brightness collapses from hi to lo Hz."""
    x = paint(white(n, r), lambda f, t: below(f, lo + (hi - lo) * np.exp(-t / tau), 15) * above(f, floor, 9), 256)
    return norm(x * decay(n, t60, attack=attack))


def crackle(n, r, rate, tau, lo=2500, hi=10000, start=0.0, heavy=2.2, q=(3, 11)):
    """Ice breaking up: grains that thin out with a time constant."""
    t = T(n) - start
    e = np.where(t >= 0, np.exp(-np.maximum(t, 0) / tau), 0)
    return grains(n, rate * e, r, lo, hi, q, heavy) * np.sqrt(e)


def cloth(n, r, start, length, lo=400, hi=5200, strokes=None):
    """Fabric rubbing on fabric: a few overlapping soft strokes with a fine, irregular grain."""
    x = noise(n, r, (60, -46), (lo, -7), (1300, 0), (hi, -9), (17000, -40))
    e = np.zeros(n)
    k = strokes or max(2, int(length / 0.09))
    for i in range(k):
        w = length * r.uniform(0.22, 0.42)
        c = start + w * 0.8 + (length - 1.6 * w) * (i + 0.5 * r.random()) / k
        e += bump(n, c, w * 0.9, 1.6) * r.uniform(0.35, 1)
    fine = 0.62 + 0.38 * lp(np.abs(white(n, r)), 260, 2)
    return norm(x * e * fine)


def splats(n, r, rate, lo=300, hi=2600, heavy=1.0):
    """Wet lumps landing: soft, noisy, with a slight upward slurp."""
    return blobs(n, rate, r, lo, hi, heavy=heavy)


def slide(n, r, start, length, lo=1800, hi=6500, rate=900):
    """One part sliding along another."""
    e = bump(n, start + length / 2, length / 2, 0.8)
    return norm(grains(n, rate * e, r, lo, hi, (1.5, 5), 1.0) * e + 0.3 * band(white(n, r), lo, hi) * e)


def gas(n, r, start, length, f0=5200, f1=5200, width=1.1):
    """A short vent of compressed air. The pitch of the hiss may move from f0 to f1."""
    e = env(n, (0, 0), (start, 0), (start + 0.012, 1), (start + length * 0.55, 0.7), (start + length, 0))
    c = lambda t: f0 * (f1 / f0) ** np.clip((t - start) / length, 0, 1)
    return norm(paint(white(n, r), lambda f, t: around(f, c(t), width), 512) * e)


# ---------------------------------------------------------------- fire

def frostbite(v, r):
    n, k = N(0.4), jit(r, 0.05)
    pop = thump(n, 1350 * k, 460 * k, 0.008, 0.055, 0.0003)
    cavity = contact(modes(n, np.array([505, 1190, 2080]) * k, [0.055, 0.04, 0.025], [1, 0.6, 0.35]), 0.4)
    low = blast(n, 3.2 * jit(r), r, 420, 0.07)
    snap = hp(white(n, r), 2200) * decay(n, 0.016)
    ice = sum(body("ice", n, 2700 * jit(r, 0.2), r, 0.12, 12, 0.08, 1.0, at) * a for at, a in ((0.0015, 1), (0.02 + 0.01 * r.random(), 0.45), (0.05 + 0.02 * r.random(), 0.3)))
    x = mix(n, (pop, 0.8), (norm(cavity), 0.65), (low, 0.8), (thump(n, 210, 95, 0.016, 0.09), 0.5), (norm(snap), 0.55), (norm(ice), 0.26),
            (puff(n, r, 8000, 1300, 0.03, 0.17), 0.3), (crackle(n, r, 1300, 0.07, 3200, 11500, 0.012), 0.1))
    return drive(x, 1.5)


def flurry(v, r):
    n, k = N(0.18), jit(r, 0.07)
    low = blast(n, 2.4 * k, r, 700, 0.045)
    air = band(white(n, r), 600, 4200) * decay(n, 0.05, attack=0.0011)
    tube = contact(modes(n, scatter(np.array([310, 640, 1010]), r, 0.03) * k, [0.04, 0.03, 0.02], [1, 0.7, 0.5]), 0.9)
    tick = body("plastic", n, 1500 * jit(r, 0.1), r, 0.3, 11, 0.06, 0.8, 0.002 + 0.002 * r.random())
    back = body("plastic", n, 2300 * jit(r, 0.1), r, 0.25, 9, 0.06, 0.6, 0.030 + 0.005 * r.random())
    snow = grains(n, 3000 * decay(n, 0.09), r, 1800, 8000, (1.5, 4), 1.0) * decay(n, 0.1, attack=0.002)
    return mix(n, (low, 0.8), (norm(tube), 0.55), (norm(air), 0.75), (tick, 0.42), (back, 0.2), (norm(snow), 0.25))


def blizzard(v, r):
    n, k = N(0.6), jit(r, 0.05)
    valve = body("metal", n, 900 * jit(r, 0.06), r, 0.22, 14, 0.05, 0.09)
    burst = puff(n, r, 12000, 1300, 0.04, 0.22, 0.0005, 420)
    gulp = puff(n, r, 1500, 300, 0.05, 0.16, 0.0008, 120)
    punch = blast(n, 5.0 / k, r, 300, 0.12)
    chest = contact(modes(n, np.array([158, 262, 455, 760]) * k, [0.085, 0.07, 0.055, 0.04], [0.9, 1, 0.75, 0.5], r), 0.7)
    ice = crackle(n, r, 800, 0.12, 2400, 10500, 0.03, 2.4, (3, 12))
    x = mix(n, (punch, 0.9), (thump(n, 170, 62, 0.016, 0.12), 0.5), (norm(chest), 0.55), (gulp, 0.55), (burst, 0.75), (valve, 0.3), (ice, 0.2))
    return drive(x, 1.9)


def snowblower(v, r):
    n, k = N(1.05), jit(r, 0.05)
    low = blast(n, 9.0 / k, r, 170, 0.3)
    chest = thump(n, 150 * k, 58 * k, 0.03, 0.2, 0.002)
    barrel = contact(modes(n, np.array([121, 243, 362, 607]) * k, [0.16, 0.13, 0.1, 0.07], [1, 0.7, 0.5, 0.3], r), 2.0)
    air = puff(n, r, 3200, 330, 0.08, 0.42, 0.003, 90)
    e = env(n, (0, 0.1), (0.015, 0.3), (0.05, 1), (0.16, 0.65), (0.42, 0.2), (0.85, 0), p=1.4)
    spray = band(white(n, r), 1100, 9000) * e * wander(n, r, 75, 0.2, 1)
    slush = grains(n, 1900 * e, r, 700, 6500, (1.2, 4), 1.5) * np.sqrt(e)
    drops = bubbles(n, 150 * env(n, (0, 0), (0.07, 1), (0.5, 0.35), (0.85, 0)), r, 380, 2600, (0.012, 0.05), 9)
    x = mix(n, (low, 1.0), (chest, 0.5), (norm(barrel), 0.45), (air, 0.95), (norm(spray), 0.4), (norm(slush), 0.42), (drops, 0.16))
    return drive(x, 2.0)


def slapshot(v, r):
    n, k = N(0.7), jit(r, 0.035)
    at = 0.006
    scrape = band(white(n, r), 1800, 7000) * bump(n, at * 0.8, at, 1)
    crack = band(white(n, r), 900, 9000) * decay(n, 0.022, at) + 0.5 * hp(white(n, r), 3000) * decay(n, 0.006, at)
    wood = body("wood", n, 470 * k, r, 0.16, 22, 0.07, 0.95, at, 0.6)
    ring = contact(modes(n, scatter(np.array([247, 668, 1290, 1330, 2110, 3060]), r, 0.02) * k, [0.12, 0.13, 0.1, 0.09, 0.07, 0.05], [0.6, 1, 0.7, 0.5, 0.4, 0.3], r, at), 0.2)
    thud = np.roll(blast(n, 4.0, r, 260, 0.09), N(at))
    puck = np.roll(body("rubber", n, 230 * jit(r), r, 0.6, 8), N(at))
    fly = whoosh(n, r, 0.10, 2600, 0.24, 0.6, 900)
    x = mix(n, (thud, 0.75), (norm(crack), 0.85), (wood, 0.75), (norm(ring), 0.45), (puck, 0.4), (fly, 0.07), (norm(scrape), 0.1))
    x = drive(x, 1.7)
    for d, g in ((0.031, 0.2), (0.057, 0.15), (0.092, 0.1)):   # the rink answers
        put(x, lp(x[:N(0.12)], 2600) * decay(N(0.12), 0.2), d, g)
    return x


def shatter(n, r, count, spread, lo=1800, hi=9000, t=0.5):
    """Many small pieces of ice or glass, most of them early."""
    x = np.zeros(n)
    for i in range(count):
        at = spread * r.random() ** 2.2
        f = lo * (hi / lo) ** r.random()
        put(x, body("glass", N(0.5), f, r, 0.06, 8, 0.1, t * r.uniform(0.4, 1.3), 0, 0.5), at, r.exponential() * (1 - 0.7 * at / spread))
    return norm(x)


def icicle(v, r):
    n, k = N(2.3), jit(r, 0.04)
    big = sum(body("glass", n, 1250 * k * (1 + 0.5 * i * r.random()), r, 0.07, 24, 0.09, 1.0 - 0.15 * i, at, 0.6) * 0.75 ** i
              for i, at in enumerate([0, 0.004, 0.011, 0.024]))
    snap = band(white(n, r), 1400, 14000) * decay(n, 0.02)
    low = blast(n, 6.0, r, 240, 0.2)
    burst = white(N(0.006), r) * decay(N(0.006), 0.006)
    pyew = ice_chirp(n, r, 0.016, 11500, 230 * k, 0.34) * 0.5 + ice_chirp(n, r, 0.040, 9500, 205 * k, 0.5, 0.085) * 0.28 \
        + ice_chirp(n, r, 0.075, 8000, 190 * k, 0.65, 0.21) * 0.16
    pyew = 0.55 * norm(convolve(pyew, burst)[:n]) + 0.25 * norm(pyew)
    f = scatter(np.array([1310, 1319, 1840, 2087, 2101, 2960, 2977, 4120, 5230, 6890]), r, 0.03) * k
    halo = modes(n, f, np.linspace(2.0, 0.7, 10), np.linspace(1, 0.4, 10), r) * env(n, (0, 0), (0.05, 1), (2.3, 1)) * wander(n, r, 9, 0.4, 1)
    x = mix(n, (norm(big), 0.9), (norm(snap), 0.75), (low, 0.8), (thump(n, 180, 55, 0.022, 0.2), 0.45), (shatter(n, r, 34, 0.35), 0.5), (pyew, 0.55),
            (norm(halo), 0.06), (crackle(n, r, 520, 0.3, 3000, 12500, 0.03, 2.2, (4, 14)), 0.12))
    return drive(x, 1.6)


def icicle_charge(v, r):
    """Ice under growing strain: glassy partials that rise, tremble and spit frost."""
    n = N(1.25)
    t = T(n)
    u = np.clip(t / 1.1, 0, 1)
    f = 330 * (4.2 ** u) * jit(r, 0.02) * wander(n, r, 9, 0.985, 1.015)
    e = u ** 1.6 * env(n, (0, 1), (1.17, 1), (1.25, 0))
    trem = 0.6 + 0.4 * np.sin(TAU * np.cumsum(6 + 22 * u) / SR)
    x = sum(a * sweep(n, f * m, r.random() * 6) * wander(n, r, 45, 0.15, 1) for m, a in ((1, 0.55), (1.52, 0.5), (2.32, 0.6), (2.76, 0.7), (4.21, 0.45), (5.4, 0.4), (6.9, 0.25)))
    frost = paint(white(n, r), lambda fq, tt: around(fq, 2200 * 3.4 ** np.clip(tt / 1.1, 0, 1), 0.5) + 0.6 * around(fq, 5200 * 1.6 ** np.clip(tt / 1.1, 0, 1), 0.3), 512) * e
    tick = grains(n, 40 + 420 * e, r, 2500, 11000, (5, 16), 1.8) * e
    return 0.8 * norm(x * e * trem) + 0.5 * norm(frost) + 0.3 * norm(tick) + 0.12 * sweep(n, f / 4) * e


def tumble(n, r, start, length, f0, f1, lo=250, hi=3200):
    """Cloth turning over in the air: soft strokes that come slower and quieter as it loses speed."""
    x = noise(n, r, (60, -40), (lo, -4), (800, 0), (hi, -10), (12000, -40))
    e, t, i = np.zeros(n), start, 0
    while t < start + length:
        u = (t - start) / length
        gap = 1 / (f0 + (f1 - f0) * u)
        e += bump(n, t + gap * 0.4, gap * 0.75, 1.5) * (1 - 0.75 * u) * r.uniform(0.5, 1) * (0.6 if i == 0 else 1)
        t += gap * jit(r, 0.18)
        i += 1
    return norm(x * e * (0.6 + 0.4 * lp(np.abs(white(n, r)), 260, 2)))


def tee_cannon(v, r):
    """A rolled shirt leaving a long tube on low pressure: a hollow, almost sung 'thoonk', then cloth in the air."""
    n, k = N(1.1), jit(r, 0.04)
    f0 = glide(n, 178 * k, 104 * k, 0.022)
    tube = sum(a * sweep(n, f0 * m, r.random() * 0.6) * decay(n, t, attack=0.0022) for m, t, a in
               ((1, 0.2, 1), (3.02, 0.17, 0.8), (4.96, 0.13, 0.6), (7.05, 0.09, 0.32), (8.9, 0.07, 0.18)))
    air = white(n, r) * decay(n, 0.17, attack=0.005)
    air = sum(bp(air, 104 * k * m, 5) * a for m, a in ((1, 0.8), (3, 1), (5, 0.9), (7, 0.6), (9, 0.4)))
    valve = clack(n, r, "metal", 1250, 0.5, 24, 0.12)
    push = thud(n, r, 92, 0.12, 3.0)
    puffy = norm(paint(white(n, r), lambda f, t: around(f, 900 * np.exp(-t / 0.12) + 260, 0.9), 512) * decay(n, 0.2, attack=0.012))
    x = mix(n, (norm(tube), 1.0), (norm(air), 0.32), (push, 0.35), (valve, 0.1), (puffy, 0.16))
    return drive(x, 1.4) + 0.2 * tumble(n, r, 0.12, 0.8, 21 * jit(r), 9)


def campus_ir(r):
    """What a courtyard between brick buildings does to a sound that comes from far away."""
    return room("far", 1.7, 1.25, r, 0.0, ((0.085, -6, 2400), (0.17, -10, 1700), (0.27, -13, 1300), (0.42, -18, 1000)), 0.8, 90, 2600)


def distant(fn, top=2500, wet=0.45, length=1.7):
    """The same event from 150 m or more. Corners of buildings take 3 dB an octave from 700 Hz on, and from top on the air takes
    the rest, but the weapon can still be told. Then the campus answers. The engine dulls it further with the real distance."""
    def make(v, r):
        x = contact(fn(v, r), 0.25)
        m = fast_len(len(x) + N(0.02))
        f = np.fft.rfftfreq(m, 1 / SR)
        x = np.fft.irfft(np.fft.rfft(x, m) * below(f, 700, 3) * below(f, top, 10), m)[:len(x)]
        x = eq(x, ("low", 150, 0.7, 1.5))
        dry = pad(norm(x), N(length))
        far = pad(convolve(norm(x), campus_ir(r)[0]), N(length))
        return (dry + wet * norm(far)) * env(len(dry), (0, 1), (length * 0.6, 1), (length, 0))
    return make


FIRE = dict(frostbite=(frostbite, 5, -16.0), flurry=(flurry, 7, -18.0), blizzard=(blizzard, 5, -14.0), snowblower=(snowblower, 4, -12.0),
            slapshot=(slapshot, 4, -13.0), icicle=(icicle, 3, -12.0), teeCannon=(tee_cannon, 4, -12.5))
for w, (fn, count, gain) in FIRE.items():
    add(f"{w}.fire", fn, count, "shot", gain, -14.0, fout=0.05, priority=80, jitter=0.025)
    add(f"{w}.far", distant(fn, dict(slapshot=3200, icicle=3500, frostbite=3000, flurry=2900).get(w, 2400)), 3, "shotFar", gain - 1, -17.0,
        fout=0.25, fin=0.001, priority=55, jitter=0.03)
add("icicle.charge", icicle_charge, 2, "interact", -24.0, -19.0, fout=0.03, fin=0.01, priority=60, jitter=0.01)


# ---------------------------------------------------------------- handling

SOLID = ("wood", "metal", "glass", "ice", "plastic", "stone", "rubber")


def clack(n, r, kind, f, ms=0.4, count=24, t=0.35, loose=1.0):
    """Two parts meeting: one main contact, then a few smaller ones as they settle."""
    x = body(kind, n, f * jit(r, 0.06), r, ms, count, 0.06, t, rough=0.8)
    for _ in range(r.integers(2, 5)):
        at = r.uniform(0.003, 0.034)
        put(x, body(kind, n, f * r.uniform(0.8, 1.9), r, ms * 0.8, count, 0.08, t * r.uniform(0.4, 0.9), rough=0.9), at, 0.42 * loose * r.exponential() * np.exp(-at / 0.03))
    return norm(x)


def steps(*parts, length=0.5, bed=0.025):
    """A handling sound from parts: (kind, start, level, options). A quiet bed of rubbing holds the parts together."""
    def make(v, r):
        n = N(length)
        x = np.zeros(n)
        for kind, at, level, *o in parts:
            at = max(0.0, at + 0.006 * r.standard_normal() * (at > 0))
            o = o[0] if o else {}
            s = o.get("s", 0.25)
            e = bump(n, at + s / 2, s / 2, 0.8)
            if kind in SOLID:
                put(x, clack(n - N(at), r, kind, o.get("f", 900), o.get("ms", 0.4), 24, o.get("t", 0.35)), at, level * jit(r, 0.15))
            elif kind == "thud":
                put(x, thud(n - N(at), r, o.get("f", 180) * jit(r), o.get("t", 0.1) * 0.6), at, level)
            elif kind == "slide":
                x += level * slide(n, r, at, o.get("s", 0.12), o.get("lo", 1800), o.get("hi", 6500), o.get("rate", 900))
            elif kind == "cloth":
                x += level * cloth(n, r, at, o.get("s", 0.3), o.get("lo", 400), o.get("hi", 5200))
            elif kind == "gas":
                x += level * gas(n, r, at, s, o.get("f0", 5200), o.get("f1", 5200))
            elif kind == "beads":
                x += level * grains(n, o.get("rate", 420) * e, r, o.get("lo", 1100), o.get("hi", 7200), (2, 7), 1.3) * e
            elif kind == "snow":
                x += level * norm(grains(n, 3200 * e, r, 500, 5200, (1.2, 4), 1.3) * e * wander(n, r, 40, 0.3, 1))
            elif kind == "slush":
                w = lambda f, t: around(f, 550 + 1100 * np.sin(np.pi * np.clip((t - at) / s, 0, 1)) ** 2, 0.7)
                x += level * (0.7 * norm(paint(white(n, r), w, 512) * e * wander(n, r, 38, 0.15, 1, 1.3)) + 0.7 * splats(n, r, 260 * e) * e)
            elif kind == "spring":
                put(x, norm(modes(n - N(at), scatter(np.array([620, 1240, 1870, 2510, 3350]), r, 0.04), 0.07, [1, .7, .5, .4, .3], r)), at, level)
            elif kind == "air":
                x += level * puff(n, r, o.get("hi", 2500), 400, 0.05, o.get("t", 0.1), 0.004, 200)
        rub = noise(n, r, (60, -14), (160, 0), (700, -6), (3000, -8), (9000, -26)) * wander(n, r, 14, 0.05, 1, 1.5) * bump(n, length * 0.45, length * 0.5, 0.7)
        return near(x + bed * rub, r)
    return make


RELOAD = dict(
    frostbite=[
        steps(("plastic", 0, 0.8, dict(f=1500, ms=0.3)), ("slide", 0.02, 0.4, dict(s=0.09)), ("ice", 0.03, 0.12, dict(f=3200)), length=0.3),
        steps(("slide", 0, 0.35, dict(s=0.08, lo=1200)), ("metal", 0.085, 0.45, dict(f=430, ms=0.8, t=0.12)), ("plastic", 0.085, 0.7, dict(f=820)), ("thud", 0.085, 0.6), length=0.35),
        steps(("metal", 0, 0.7, dict(f=1250, t=0.1)), ("slide", 0.01, 0.3, dict(s=0.07)), ("metal", 0.09, 0.9, dict(f=880, t=0.14)), ("thud", 0.09, 0.4), ("ice", 0.094, 0.16, dict(f=3600, t=0.8)), length=0.35)],
    flurry=[
        steps(("plastic", 0, 0.9, dict(f=820, ms=0.5)), ("spring", 0.012, 0.12), ("plastic", 0.07, 0.35, dict(f=1500)), length=0.35),
        steps(("beads", 0, 0.8, dict(s=0.5, rate=520)), ("beads", 0.02, 0.4, dict(s=0.4, rate=150, lo=700, hi=1800)), ("plastic", 0.02, 0.25, dict(f=600)), length=0.6),
        steps(("plastic", 0, 0.7, dict(f=1150)), ("plastic", 0.045, 1.0, dict(f=760, ms=0.6)), ("thud", 0.045, 0.45), length=0.25)],
    blizzard=[
        steps(("metal", 0, 0.5, dict(f=1500, t=0.08)), ("gas", 0.02, 0.6, dict(s=0.26, f0=6500, f1=3800)), ("metal", 0.05, 0.25, dict(f=2100, t=0.08)), length=0.4),
        steps(("slide", 0, 0.25, dict(s=0.07, lo=900, hi=3500)), ("metal", 0.08, 0.8, dict(f=390, ms=1.0, t=0.16)), ("thud", 0.08, 0.7), *[("metal", 0.17 + 0.035 * i, 0.28, dict(f=1900, t=0.05)) for i in range(4)], length=0.45),
        steps(("gas", 0, 0.45, dict(s=0.1, f0=3000, f1=6000)), ("metal", 0.1, 0.9, dict(f=760, t=0.13)), ("plastic", 0.1, 0.5, dict(f=600)), ("thud", 0.1, 0.4), length=0.35)],
    snowblower=[
        steps(("slush", 0, 0.9, dict(s=0.38)), ("plastic", 0.02, 0.25, dict(f=520, ms=1.0)), length=0.5),
        steps(("snow", 0, 0.7, dict(s=0.26)), ("thud", 0.17, 0.9, dict(f=150, t=0.14)), ("plastic", 0.17, 0.4, dict(f=430, ms=1.2)), length=0.45),
        steps(("slide", 0, 0.5, dict(s=0.08, lo=900, hi=4000)), ("plastic", 0.07, 0.9, dict(f=520, ms=0.7)), ("metal", 0.07, 0.3, dict(f=700, t=0.1)), ("slide", 0.17, 0.4, dict(s=0.07, lo=900, hi=4000)), ("plastic", 0.235, 1.0, dict(f=430, ms=0.8)), ("metal", 0.235, 0.35, dict(f=560, t=0.12)), ("thud", 0.235, 0.7), length=0.45)],
    slapshot=[
        steps(("cloth", 0, 0.4, dict(s=0.2)), ("rubber", 0.1, 0.9, dict(f=260, ms=1.4, t=1.2)), length=0.35),
        steps(("rubber", 0, 0.8, dict(f=320, ms=0.7, t=1.2)), ("wood", 0, 0.6, dict(f=520, ms=0.5, t=0.8)), ("ice", 0.002, 0.2, dict(f=2300, t=0.8)), length=0.35),
        steps(("wood", 0, 0.8, dict(f=610, ms=0.4, t=1.0)), ("ice", 0, 0.2, dict(f=2100, t=0.7)), ("wood", 0.13, 1.0, dict(f=560, ms=0.35, t=1.1)), ("ice", 0.13, 0.25, dict(f=2400, t=0.8)), ("thud", 0.13, 0.3), length=0.45)],
    icicle=[
        steps(("glass", 0, 0.5, dict(f=2400, t=0.25)), ("slide", 0.01, 0.35, dict(s=0.2, lo=3500, hi=11000, rate=1500)), length=0.4),
        steps(("glass", 0, 0.5, dict(f=1900, t=0.5, ms=0.15)), ("glass", 0.1, 0.4, dict(f=2600, t=0.45, ms=0.12)), ("glass", 0.19, 0.8, dict(f=1500, t=0.5, ms=0.2)), ("thud", 0.19, 0.3, dict(f=230)), length=0.6),
        None],
    teeCannon=[
        steps(("cloth", 0, 0.9, dict(s=0.42, lo=250, hi=3000)), ("thud", 0.3, 0.45, dict(f=140, t=0.12)), length=0.55),
        steps(("rubber", 0, 0.5, dict(f=175, ms=1.2, t=2.0)), ("plastic", 0, 0.6, dict(f=360, ms=1.0, t=1.6)), ("metal", 0.075, 0.5, dict(f=1450, t=0.09)), ("thud", 0, 0.6, dict(f=170)), length=0.35),
        steps(("gas", 0, 0.7, dict(s=0.46, f0=2600, f1=7200)), ("metal", 0.47, 0.6, dict(f=1700, t=0.08)), length=0.6)])


def icicle_lock(v, r):
    x = steps(("glass", 0, 0.6, dict(f=1700, t=0.35, ms=0.2)), ("metal", 0.004, 0.45, dict(f=1100, t=0.15)), ("thud", 0, 0.4, dict(f=210)), length=0.6)(v, r)
    n = len(x)
    f = np.interp(T(n), [0, 0.6], [900, 1500]) * jit(r, 0.02)
    hum = sum(a * sweep(n, f * m, r.random() * 6) * wander(n, r, 40, 0.1, 1) for m, a in ((1, 0.5), (1.53, 0.6), (2.31, 0.5), (2.76, 0.4), (4.2, 0.3)))
    e = env(n, (0, 0), (0.05, 0), (0.32, 1), (0.6, 0))
    return x + 0.022 * norm(hum * e) + 0.09 * grains(n, 500 * e, r, 3000, 11000, (4, 12), 1.6) * e


RELOAD["icicle"][2] = icicle_lock
for w, parts in RELOAD.items():
    for i, fn in enumerate(parts):
        add(f"{w}.reload{i + 1}", fn, 2, "handling", -27.0, -20.0, jitter=0.03, priority=45)

# How a weapon settles into the hands.
EQUIP = dict(
    hockeyStick=[("cloth", 0, 0.5, dict(s=0.26)), ("wood", 0.12, 0.7, dict(f=480, ms=0.8, t=0.7)), ("rubber", 0.12, 0.4, dict(f=250, ms=1.5))],
    frostbite=[("cloth", 0, 0.5, dict(s=0.2)), ("plastic", 0.09, 0.7, dict(f=1100)), ("metal", 0.15, 0.4, dict(f=1500, t=0.08)), ("ice", 0.15, 0.1, dict(f=3300))],
    flurry=[("cloth", 0, 0.5, dict(s=0.24)), ("plastic", 0.09, 0.8, dict(f=760)), ("beads", 0.08, 0.35, dict(s=0.25, rate=160))],
    blizzard=[("cloth", 0, 0.5, dict(s=0.26)), ("metal", 0.1, 0.6, dict(f=640, t=0.1)), ("plastic", 0.1, 0.5, dict(f=700)), ("gas", 0.17, 0.16, dict(s=0.1))],
    snowblower=[("cloth", 0, 0.6, dict(s=0.3, lo=250)), ("plastic", 0.12, 0.9, dict(f=430, ms=1.0)), ("thud", 0.12, 0.7), ("metal", 0.2, 0.25, dict(f=900, t=0.1))],
    slapshot=[("cloth", 0, 0.45, dict(s=0.26)), ("wood", 0.11, 0.8, dict(f=520, ms=0.6, t=0.9)), ("rubber", 0.17, 0.5, dict(f=280, ms=1.2))],
    icicle=[("cloth", 0, 0.45, dict(s=0.26)), ("glass", 0.11, 0.55, dict(f=1800, t=0.4, ms=0.2)), ("metal", 0.11, 0.35, dict(f=980, t=0.1)), ("glass", 0.19, 0.22, dict(f=2700, t=0.3))],
    teeCannon=[("cloth", 0, 0.6, dict(s=0.32, lo=250)), ("plastic", 0.12, 0.8, dict(f=300, ms=1.4, t=1.5)), ("rubber", 0.12, 0.6, dict(f=165, ms=1.6, t=2)), ("metal", 0.21, 0.25, dict(f=1500, t=0.08))])
for w, parts in EQUIP.items():
    add(f"{w}.equip", steps(*parts, length=0.42), 2, "handling", -28.0, -20.0, priority=40)

DRY = dict(
    frostbite=[("metal", 0, 0.9, dict(f=1900, t=0.06, ms=0.25)), ("air", 0.006, 0.25, dict(hi=5000, t=0.05))],
    flurry=[("plastic", 0, 0.9, dict(f=1500, ms=0.3)), ("plastic", 0.03, 0.5, dict(f=2000, ms=0.3))],
    blizzard=[("metal", 0, 0.9, dict(f=1200, t=0.08, ms=0.3)), ("gas", 0.01, 0.2, dict(s=0.12, f0=3500, f1=2200))],
    snowblower=[("plastic", 0, 0.9, dict(f=480, ms=0.9)), ("thud", 0, 0.5), ("metal", 0.012, 0.25, dict(f=900, t=0.08))],
    slapshot=[("wood", 0, 0.8, dict(f=760, ms=0.5, t=0.6)), ("cloth", 0, 0.25, dict(s=0.15))],
    icicle=[("glass", 0, 0.7, dict(f=2100, t=0.22, ms=0.2)), ("plastic", 0, 0.5, dict(f=1200))],
    teeCannon=[("rubber", 0, 0.7, dict(f=190, ms=1.0, t=1.8)), ("plastic", 0, 0.5, dict(f=520, ms=0.7)), ("air", 0.01, 0.3, dict(hi=1500, t=0.09))])
for w, parts in DRY.items():
    add(f"{w}.dry", steps(*parts, length=0.2, bed=0.008), 2, "handling", -26.0, -21.0, priority=50)


# ---------------------------------------------------------------- melee

@sound("hockeyStick.swing", 4, "melee", -23.0, -20.0, fin=0.01, fout=0.05, priority=50, jitter=0.05)
def stick_swing(v, r):
    n, c = N(0.46), 0.2
    return whoosh(n, r, c, 720 * jit(r, 0.12), 0.30, 0.75, 210) + 0.35 * whoosh(n, r, c + 0.02, 2300 * jit(r, 0.1), 0.2, 0.5, 700)


@sound("hockeyStick.hit", 5, "melee", -14.5, -15.0, fout=0.04, priority=65)
def stick_hit(v, r):
    n = N(0.36)
    x = mix(n, (thud(n, r, 130 * jit(r), 0.11, 1.0), 1.0), (thump(n, 170, 78, 0.012, 0.07), 0.45), (clack(n, r, "wood", 420, 0.35, 26, 0.9), 0.7),
            (norm(band(white(n, r), 300, 3200) * decay(n, 0.05, attack=0.0006)), 0.5), (cloth(n, r, 0.012, 0.18, 300, 4200), 0.16),
            (crackle(n, r, 900, 0.05, 1500, 7000, 0.01, 1.4, (1.5, 5)), 0.08))
    return near(drive(x, 1.7), r, 0.18)


@sound("fists.swing", 4, "melee", -26.0, -21.0, fin=0.008, fout=0.04, priority=45, jitter=0.06)
def fist_swing(v, r):
    n = N(0.28)
    return whoosh(n, r, 0.12, 1250 * jit(r, 0.12), 0.18, 0.8, 380) + 0.25 * cloth(n, r, 0.03, 0.2)


@sound("fists.hit", 5, "melee", -16.0, -16.0, fout=0.03, priority=65)
def fist_hit(v, r):
    """A mitten against a winter coat."""
    n = N(0.28)
    x = mix(n, (thud(n, r, 170 * jit(r), 0.075, 1.2), 1.0), (thump(n, 190, 92, 0.01, 0.055), 0.4), (norm(band(white(n, r), 350, 1500) * decay(n, 0.045, attack=0.0009)), 0.6),
            (norm(band(white(n, r), 1200, 5200) * decay(n, 0.018, attack=0.0004)), 0.4), (cloth(n, r, 0.008, 0.15), 0.18))
    return near(drive(x, 1.6), r, 0.18)


# ---------------------------------------------------------------- throwables

@sound("throw", 3, "handling", -27.0, -20.0, fin=0.006, fout=0.05, priority=45, jitter=0.05)
def throw(v, r):
    n = N(0.4)
    return whoosh(n, r, 0.15, 900 * jit(r, 0.12), 0.24, 0.8, 260) + 0.4 * cloth(n, r, 0.0, 0.26)


@sound("slushBomb.explode", 4, "explosion", -12.0, -14.0, fout=0.08, priority=78)
def splat(v, r):
    n = N(1.0)
    x = np.zeros(n)
    for i in range(8):     # one lump breaks into many
        c = 380 * 6 ** r.random()
        put(x, blob(c * 1.5, c * r.uniform(0.6, 1.1), r.uniform(0.05, 0.12), r, 0.6, 0.08), 0.11 * (i / 8) ** 1.4, r.uniform(0.5, 1) * 0.88 ** i)
    slap = band(white(n, r), 250, 5200) * decay(n, 0.075, attack=0.0008)
    e = env(n, (0, 0), (0.03, 0.4), (0.09, 1), (0.3, 0.45), (0.62, 0))
    squelch = paint(white(n, r), lambda f, t: around(f, 420 + 900 * np.sin(np.pi * np.clip(t / 0.34, 0, 1)) ** 2, 0.8), 512) * e * wander(n, r, 42, 0.12, 1, 1.5)
    e2 = env(n, (0, 1), (0.1, 0.8), (0.45, 0.25), (0.95, 0))
    spray = band(white(n, r), 1500, 9000) * e2 ** 1.6 * wander(n, r, 60, 0.15, 1, 1.4)
    lumps = splats(n, r, 110 * e2 * env(n, (0, 0), (0.08, 0.3), (0.15, 1), (1, 1)), 320, 2400)
    y = mix(n, (thud(n, r, 105 * jit(r), 0.16, 1.4), 0.9), (norm(slap), 0.8), (norm(x), 0.8), (norm(squelch), 0.5), (norm(spray), 0.4), (lumps, 0.42))
    return near(drive(y, 1.7), r, 0.2, 0.2)


@sound("steamCan.burst", 3, "explosion", -16.0, -16.0, fout=0.15, priority=70)
def steam_burst(v, r):
    n = N(1.0)
    can = body("metal", n, 610 * jit(r), r, 0.4, 14, 0.04, 0.3)
    x = mix(n, (thump(n, 190, 80, 0.015, 0.12), 0.7), (can, 0.4), (puff(n, r, 15000, 3200, 0.25, 0.75, 0.004, 1100), 0.8), (puff(n, r, 5000, 800, 0.06, 0.2, 0.002, 200), 0.5))
    return drive(x, 1.3)


@sound("steamCan.hiss", 1, "loopSmall", -26.0, -22.0, fin=0.06, fout=1.2, squeeze=2.0, priority=40, jitter=0.02)
def steam_hiss(v, r):
    n = N(9.0)
    t = T(n)
    press = np.exp(-t / 9.0) * (0.86 + 0.14 * wander(n, r, 7))
    x = paint(white(n, r), lambda f, tt: around(f, 6800 * np.exp(-tt / 14), 0.95) + 0.35 * around(f, 2600, 0.4), 1024)
    sput = 1 - 0.75 * np.clip((t - 5.5) / 3, 0, 1) * wander(n, r, 26, 0, 1, 0.7)
    return x * press * sput


def squeak(v, r):
    """A rubber toy: air through a little reed, up when squeezed, down when it breathes in again."""
    n = N(0.34)
    a, b = r.uniform(0.05, 0.085), r.uniform(0.07, 0.11)
    f0 = r.uniform(820, 1050)
    f = np.interp(T(n), [0, a * 0.5, a, a + 0.03, a + 0.05, a + 0.05 + b, 1], [f0, f0 * 1.75, f0 * 1.9, f0 * 1.55, f0 * 1.05, f0 * 0.72, f0 * 0.6])
    f = f * (1 + 0.012 * np.sin(TAU * 74 * T(n)))
    e = env(n, (0, 0), (0.006, 1), (a, 0.9), (a + 0.028, 0.03), (a + 0.05, 0.4), (a + 0.05 + b * 0.7, 0.28), (a + 0.05 + b, 0))
    ph = TAU * np.cumsum(f) / SR
    x = sum(np.sin(k * ph + 0.4 * k) / k ** 0.75 * around(f * k, 3000, 1.1, 0.12) for k in range(1, 10))
    rasp = 1 - 0.35 * np.maximum(np.sin(TAU * 118 * T(n)), 0)
    air = band(white(n, r), 2500, 9000) * e * 0.12
    return norm(x * e * rasp) + air + 0.12 * mix(n, (body("rubber", n, 380, r, 1.5), 1.0))


add("squeakyToy.squeak", squeak, 6, "decoy", -18.0, -17.0, fin=0.002, fout=0.02, priority=60, jitter=0.07)


@sound("teeCannon.burst", 3, "explosion", -13.0, -15.0, fout=0.12, priority=74)
def tee_burst(v, r):
    """A bundle of shirts bursts open: a soft, wide 'fwoomp', then a dozen shirts flutter down."""
    n = N(1.4)
    push = 1.0 * thud(n, r, 74 * jit(r), 0.17, 5.0) + 0.55 * blast(n, 9, r, 700, 0.16)
    open_ = norm(paint(white(n, r), lambda f, t: around(f, 1500 * np.exp(-t / 0.07) + 330, 0.95), 512) * decay(n, 0.26, attack=0.005))
    x = push + 0.8 * open_
    for i in range(6):
        at = 0.05 + 0.09 * i * jit(r, 0.3)
        put(x, tumble(N(0.8), r, 0.0, 0.6, r.uniform(13, 21), 8, 300, 3000), at, 0.34 * 0.8 ** i)
    return near(drive(x, 1.5), r, 0.22, 0.35, 5000)


@sound("squeakyToy.explode", 2, "explosion", -18.0, -16.0, fout=0.05, priority=60)
def toy_pop(v, r):
    n = N(0.6)
    x = mix(n, (norm(squeak(v, r)), 0.6), (norm(squeak(v, r)), 0.5, 0.17), (thump(n, 420, 180, 0.012, 0.08), 0.6))
    return pad(x, n)


@sound("throwable.bounce", 4, "impact", -25.0, -19.0, priority=35, jitter=0.06)
def bounce(v, r):
    n = N(0.25)
    return near(mix(n, (thud(n, r, 210 * jit(r, 0.1), 0.05), 0.7), (clack(n, r, "plastic", 480 * jit(r, 0.15), 0.8, 20, 1.2), 0.8),
                    (crackle(n, r, 700, 0.04, 1500, 6000, 0.004, 1.2, (1.5, 5)), 0.12)), r)


@sound("whizz", 6, "whizz", -22.0, -21.0, fin=0.004, fout=0.05, priority=58, jitter=0.08)
def whizz(v, r):
    """A frozen pellet or a puck passing close by."""
    n = N(0.3)
    x = whoosh(n, r, 0.08, 5200 * jit(r, 0.2), 0.14, 0.5, 1400, 256)
    f = np.interp(T(n), [0, 0.06, 0.1, 0.3], np.array([2900, 2800, 2050, 1900]) * jit(r, 0.15))
    return x + 0.16 * sweep(n, f) * bump(n, 0.08, 0.075) + 0.4 * whoosh(n, r, 0.1, 900, 0.2, 0.7, 300)


@sound("puck.boards", 5, "impact", -15.0, -15.0, fout=0.06, priority=62, jitter=0.03)
def puck_boards(v, r):
    """Vulcanised rubber against the boards of a rink: a hollow boom, a hard clack and a rattle of the glass above."""
    n = N(0.7)
    k = jit(r, 0.07)
    panel = body("wood", n, 96 * k, r, 0.9, 36, 0.09, 0.8, 0, 0.8)
    clk = clack(n, r, "plastic", 560 * k, 0.22, 28, 1.9)
    snap = band(white(n, r), 900, 9000) * decay(n, 0.014)
    rattle = sum(body("glass", n, 520 * jit(r, 0.3), r, 0.5, 24, 0.09, 0.09, at, 0.9) * a
                 for at, a in ((0.005, 1), (0.024, 0.7), (0.041, 0.5), (0.066 + 0.01 * r.random(), 0.4), (0.098, 0.2)))
    x = mix(n, (panel, 0.8), (thud(n, r, 120, 0.11, 0.8), 0.7), (clk, 0.9), (norm(snap), 0.8), (norm(rattle), 0.4))
    return near(drive(x, 1.8), r, 0.3, 0.35, 6000)
