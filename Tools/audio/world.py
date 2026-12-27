"""Things a player touches: pickups, containers, doors, food, armour, glider, airship, supply crate."""
from dsp import *
from registry import add, sound
from weapons import clack, cloth, gas, jit, slide, squeak, steps, tumble
from foley import creak


def zipper(n, r, at, length, up=True):
    """Teeth of a zip: a fast, uneven row of tiny clicks whose rate follows the hand."""
    t = np.clip((T(n) - at) / length, 0, 1)
    on = (T(n) >= at) & (T(n) < at + length)
    p = ticks(n, (330 + 420 * np.sin(np.pi * t) ** 0.7) * on, r, 0.3) + 0.05 * white(n, r) * on
    c = lambda tt: 2700 * (1.7 if up else 0.65) ** np.clip((tt - at) / length, 0, 1)
    x = paint(p, lambda f, tt: around(f, c(tt), 0.8) + 0.6 * around(f, 6800, 0.5), 256)
    return norm(x * bump(n, at + length / 2, length / 2, 0.6))


def crinkle(n, r, e, lo=1600, hi=10500, rate=700):
    """Foil, crisp packets and thin plastic: sharp little folds."""
    return norm(grains(n, rate * e, r, lo, hi, (1.5, 7), 2.0) * np.sqrt(np.maximum(e, 0)))


def cardboard(n, r, at, f=170, level=1.0):
    x = np.zeros(n)
    m = n - N(at)
    y = 0.8 * thud(m, r, f, 0.07, 1.4) + 0.6 * norm(band(white(m, r), 350, 2600) * decay(m, 0.06, attack=0.001)) + 0.3 * clack(m, r, "wood", 420, 1.2, 20, 0.4)
    return put(x, y, at, level)


# ---------------------------------------------------------------- pickups: pickup.<ItemKind case>, weapons share one

PICKUP = dict(
    weapon=[("cloth", 0, 0.35, dict(s=0.16)), ("plastic", 0.06, 0.8, dict(f=620, ms=0.7)), ("metal", 0.066, 0.4, dict(f=820, t=0.2)), ("thud", 0.06, 0.4), ("plastic", 0.15, 0.4, dict(f=980))],
    pellets=[("beads", 0, 0.9, dict(s=0.3, rate=600)), ("plastic", 0.02, 0.4, dict(f=700)), ("plastic", 0.2, 0.3, dict(f=850))],
    slush=[("slush", 0, 0.9, dict(s=0.28)), ("plastic", 0.01, 0.45, dict(f=430, ms=1.2))],
    pucks=[("rubber", 0, 0.9, dict(f=310, ms=0.7, t=2)), ("rubber", 0.085, 0.8, dict(f=350, ms=0.7, t=2)), ("cloth", 0, 0.2, dict(s=0.2)), ("wood", 0.085, 0.15, dict(f=800, t=0.4))],
    icicles=[("glass", 0, 0.6, dict(f=2100, t=0.3, ms=0.12)), ("glass", 0.055, 0.8, dict(f=1700, t=0.35, ms=0.15)), ("glass", 0.13, 0.5, dict(f=2600, t=0.3, ms=0.1)), ("cloth", 0, 0.15, dict(s=0.22))],
    shirts=[("cloth", 0, 1.0, dict(s=0.3, lo=220, hi=3200)), ("thud", 0.06, 0.6, dict(f=130, t=0.1))],
    slushBomb=[("slush", 0, 0.7, dict(s=0.2)), ("thud", 0.02, 0.6, dict(f=170)), ("plastic", 0.02, 0.4, dict(f=520, ms=1.0))],
    steamCan=[("metal", 0, 0.9, dict(f=760, t=0.32, ms=0.3)), ("metal", 0.09, 0.5, dict(f=900, t=0.28)), ("cloth", 0, 0.2, dict(s=0.2)), ("gas", 0.12, 0.08, dict(s=0.12))],
    icedCoffee=[("plastic", 0, 0.6, dict(f=780, ms=0.8)), ("ice", 0.03, 0.55, dict(f=1900, t=1.1)), ("ice", 0.075, 0.7, dict(f=1500, t=1.2)), ("ice", 0.14, 0.5, dict(f=2200, t=1.0)), ("slush", 0.03, 0.15, dict(s=0.25))],
    hoodie=[("cloth", 0, 1.0, dict(s=0.34, lo=300, hi=4200)), ("thud", 0.05, 0.3, dict(f=120))],
    goaliePads=[("thud", 0, 0.9, dict(f=125, t=0.14)), ("plastic", 0.01, 0.5, dict(f=360, ms=1.4, t=0.8)), ("cloth", 0, 0.5, dict(s=0.3, lo=250)), ("plastic", 0.16, 0.45, dict(f=1250)), ("plastic", 0.2, 0.35, dict(f=1450))])
for k, parts in PICKUP.items():
    add(f"pickup.{k}", steps(*parts, length=0.4), 3 if k in ("weapon", "pellets") else 2, "handling", -24.0, -20.0, priority=46, jitter=0.04)


@sound("pickup.squeakyToy", 2, "handling", -25.0, -20.0, priority=46, jitter=0.06)
def pick_toy(v, r):
    x = steps(("rubber", 0, 0.7, dict(f=420, ms=1.2, t=2)), ("cloth", 0, 0.3, dict(s=0.2)), length=0.36)(v, r)
    q = varispeed(squeak(v, r), 1.35)
    return put(x, q, 0.05, 0.35)


@sound("pickup.pizzaSlice", 2, "handling", -24.0, -20.0, priority=46, jitter=0.04)
def pick_pizza(v, r):
    n = N(0.4)
    return near(cardboard(n, r, 0, 260, 0.9) + 0.35 * slide(n, r, 0.04, 0.2, 500, 3200, 1500) + cardboard(n, r, 0.17, 320, 0.4), r)


@sound("pickup.carePackage", 2, "handling", -23.0, -19.0, priority=46, jitter=0.04)
def pick_box(v, r):
    n = N(0.45)
    return near(cardboard(n, r, 0, 135, 1.0) + cardboard(n, r, 0.12, 170, 0.5) + 0.3 * slide(n, r, 0.02, 0.26, 400, 2600, 1300) + 0.2 * steps(("beads", 0.05, 1, dict(s=0.2, rate=90)), length=0.45)(v, r)[:n], r)


@sound("pickup.handWarmers", 2, "handling", -24.0, -20.0, priority=46, jitter=0.05)
def pick_warmers(v, r):
    n = N(0.4)
    return near(0.9 * crinkle(n, r, bump(n, 0.12, 0.13)) + 0.35 * norm(grains(n, 1500 * bump(n, 0.16, 0.12), r, 2500, 8000, (1, 3), 0.8)) + 0.2 * cloth(n, r, 0, 0.25), r)


@sound("pickup.parka", 2, "handling", -24.0, -20.0, priority=46, jitter=0.04)
def pick_parka(v, r):
    n = N(0.6)
    return near(0.95 * cloth(n, r, 0, 0.42, 350, 7000) + 0.3 * cloth(n, r, 0.05, 0.3, 1500, 9000) + 0.3 * zipper(n, r, 0.3, 0.16) + 0.25 * thud(n, r, 110, 0.1, 3), r)


# ---------------------------------------------------------------- containers

@sound("bin.open", 3, "interact", -21.0, -18.0, fout=0.05, priority=55)
def bin_open(v, r):
    """The swing lid of a campus litter bin, then a hand in paper cups and wrappers."""
    n = N(1.05)
    lid = clack(n, r, "plastic", 290, 0.9, 28, 1.6) + 0.35 * clack(n, r, "metal", 520, 0.6, 24, 0.25)
    sq = creak(n, r, 0.0, 0.14, 210) * 0.12
    e = bump(n, 0.45, 0.26, 0.8) * wander(n, r, 9, 0.2, 1)
    x = 0.85 * lid + sq + 0.55 * crinkle(n, r, e, 1200, 9500, 420) + 0.35 * norm(noise(n, r, (150, -12), (600, 0), (2500, -5), (8000, -20)) * e)
    put(x, clack(N(0.35), r, "plastic", 270, 1.0, 28, 1.6), 0.76, 0.6)
    put(x, clack(N(0.25), r, "plastic", 300, 1.0, 28, 1.4), 0.83, 0.3)
    return near(x, r, 0.2, 0.18)


@sound("locker.open", 3, "interact", -20.0, -18.0, fout=0.06, priority=55)
def locker_open(v, r):
    """A dented steel locker: latch, dry hinge, and the door against its neighbour."""
    n = N(1.1)
    x = 0.8 * pad(clack(N(0.3), r, "metal", 640, 0.3, 28, 0.3), n)
    put(x, clack(N(0.3), r, "metal", 480, 0.4, 28, 0.35), 0.06, 0.6)
    a, b = 0.12, 0.34 * jit(r, 0.12)
    f = np.interp(T(n), [a, a + b * 0.5, a + b], np.array([780, 1240, 990]) * jit(r, 0.12)) * wander(n, r, 40, 0.97, 1.03)
    ph = TAU * np.cumsum(f) / SR
    hinge = sum(np.sin(k * ph) / k ** 0.6 * wander(n, r, 60, 0.1, 1) for k in range(1, 7)) * bump(n, a + b / 2, b / 2, 0.7)
    x += 0.13 * norm(hinge) + 0.06 * creak(n, r, a, b, 160)
    sheet = lambda f0, t: norm(body("metal", N(0.6), f0, r, 0.8, 40, 0.07, t, 0, 0.9) + 0.6 * thud(N(0.6), r, 130, 0.07))
    put(x, sheet(148 * jit(r), 0.34), a + b + 0.03, 1.0)
    put(x, sheet(171 * jit(r), 0.25), a + b + 0.115, 0.4)
    return near(drive(x, 1.3), r, 0.25, 0.3)


@sound("vending.clunk", 2, "interact", -20.0, -18.0, fout=0.06, priority=55, jitter=0.02)
def vending_clunk(v, r):
    """Coil turns, something falls twice, the flap answers."""
    n = N(1.9)
    x = 0.4 * pad(clack(N(0.2), r, "plastic", 1300, 0.4, 24, 0.8), n)
    e = env(n, (0, 0), (0.1, 0), (0.14, 1), (0.74, 1), (0.8, 0))
    ph = np.cumsum(np.full(n, 118.0) * (1 + 0.01 * wander(n, r, 9, -1, 1))) / SR
    motor = sum(np.sin(TAU * k * ph + k) / k ** 0.8 for k in (1, 2, 3, 5, 7, 9, 12)) + 0.5 * band(white(n, r), 700, 3500) * (0.5 + 0.5 * np.sin(TAU * ph))
    x += 0.2 * norm(motor * e)
    for i, at in enumerate((0.86, 1.0, 1.045)):
        m = N(0.5)
        y = 0.9 * thud(m, r, 120 + 30 * i, 0.09, 1.0) + 0.7 * body("metal", m, 210 * jit(r, 0.1), r, 0.9, 34, 0.07, 0.22, 0, 0.9) + 0.4 * clack(m, r, "plastic", 480, 0.8, 24, 1.2)
        put(x, norm(y), at, (1, 0.55, 0.35)[i])
    put(x, clack(N(0.35), r, "plastic", 340, 1.0, 28, 1.8), 1.36, 0.45)
    put(x, clack(N(0.25), r, "plastic", 360, 1.0, 28, 1.6), 1.44, 0.25)
    return near(drive(x, 1.3), r, 0.2, 0.2)


@sound("vending.hum", 1, "loopSmall", -38.0, -24.0, trimmed=False, fin=0, fout=0, loop=True, priority=20, jitter=0.0)
def vending_hum(v, r):
    n = N(6.0)
    t = T(n)
    buzz = sum(a * np.sin(TAU * f * t + r.random() * 6) for f, a in ((60, 0.5), (120, 1), (180, 0.35), (240, 0.6), (360, 0.4), (480, 0.22), (600, 0.12), (720, 0.12), (1080, 0.05), (1440, 0.035)))
    fan = noise(n, r, (30, -30), (110, -4), (300, 0), (900, -8), (4000, -24), (12000, -44)) * wander(n, r, 5, 0.8, 1)
    rattle = norm(grains(n, 38, r, 900, 3600, (3, 10), 0.8, circ=True)) * 0.05
    return 0.24 * norm(buzz) * wander(n, r, 1.5, 0.85, 1) + 0.6 * norm(fan) + rattle


# ---------------------------------------------------------------- doors

def groan(n, r, at, length, rate, bands=((240, 9, 1.0), (520, 13, 1.0), (930, 13, 0.75), (1650, 11, 0.5), (2700, 8, 0.3))):
    """A hinge that gives way in little jumps, slow enough to count them nearly, through the panel that hangs on it."""
    t = T(n)
    ph = np.cumsum(np.interp(t, np.linspace(at, at + length, len(rate)), rate) * wander(n, r, 7, 0.8, 1.25)) / SR
    i = np.nonzero(np.diff(np.floor(ph), prepend=0))[0]
    i = i[(t[i] > at) & (t[i] < at + length)]
    p = np.zeros(n)
    p[i] = r.uniform(0.35, 1, len(i))
    return norm(sum(bp(p, f * jit(r, 0.08), q) * a for f, q, a in bands) * bump(n, at + length / 2, length / 2, 0.8))


OPENS, SHUTS = 0.31, 0.41      # what a leaf needs in the game: 1 / Interactions.doorSpeed, and three quarters of that speed on its way back
STEEL = ((380, 14, 0.8), (820, 16, 1.0), (1500, 15, 0.8), (2450, 12, 0.55), (3900, 9, 0.35))
PIVOT = ((310, 12, 1.0), (640, 14, 0.9), (1180, 14, 0.6), (2100, 10, 0.35))


def door(kind, opening):
    """Something lets go at once, the hinge and the air answer while the leaf moves, and it arrives exactly when the picture does:
    against its stop when it opens, in its frame when it shuts. The latch catches a few milliseconds after the frame."""
    def make(v, r):
        k = jit(r, 0.06)
        n = N(1.0)
        x = np.zeros(n)
        c, w = (0.19, 0.17) if opening else (0.25, 0.2)
        rates = ((24, 60, 40), (20, 44, 66), (36, 27))[v % 3] if opening else ((40, 24), (30, 46, 28), (22, 18))[v % 3]
        hinge = lambda g, **o: g * (1.0, 1.25, 0.65)[v % 3] * groan(n, r, 0.07, (0.22, 0.24, 0.17)[v % 3] if opening else (0.24, 0.3, 0.2)[v % 3], rates, **o)
        air = lambda g, lo, hi: g * norm(band(white(n, r), lo, hi) * bump(n, c, w))
        if kind == "wood":
            if opening:
                put(x, clack(N(0.3), r, "metal", 900 * k, 0.4, 26, 0.16), 0, 0.8)
                put(x, clack(N(0.3), r, "wood", 260 * k, 1.0, 26, 0.6), 0.045, 0.42)
                x += hinge(0.24) + air(0.09, 120, 900)
                put(x, lp(thud(N(0.25), r, 150 * k, 0.06, 4), 700, 1), OPENS, 0.4)
            else:
                x += hinge(0.1) + air(0.09, 120, 900)
                put(x, norm(0.4 * body("wood", N(0.55), 92 * k, r, 1.4, 34, 0.07, 0.8, 0, 0.8) + 0.9 * thud(N(0.55), r, 105 * k, 0.13, 1.6)), SHUTS, 1.0)
                put(x, clack(N(0.3), r, "metal", 820 * k, 0.4, 26, 0.16), SHUTS + 0.006, 0.35)
        elif kind == "metal":
            if opening:   # the bar goes in and the latch lets go
                put(x, norm(clack(N(0.4), r, "metal", 330 * k, 0.6, 30, 0.4) + 1.0 * thud(N(0.4), r, 150, 0.07)), 0, 1.0)
                put(x, clack(N(0.3), r, "metal", 760 * k, 0.4, 28, 0.2), 0.03, 0.25)
                x += hinge(0.09, bands=STEEL) + air(0.08, 90, 700)
                put(x, norm(thud(N(0.3), r, 140 * k, 0.07, 5) + 0.35 * body("metal", N(0.3), 240 * k, r, 1.6, 26, 0.08, 0.3)), OPENS, 0.48)
            else:         # the leaf hits its frame and rings
                x += air(0.045, 90, 700)
                slam = body("metal", N(0.59), 108 * k, r, 0.8, 46, 0.07, 0.95, 0, 0.9) + 0.6 * body("metal", N(0.59), 290 * k, r, 0.6, 30, 0.08, 0.5)
                put(x, norm(0.54 * norm(slam) + 1.0 * thud(N(0.59), r, 92 * k, 0.15, 1.3)), SHUTS, 1.0)
                put(x, clack(N(0.3), r, "metal", 560 * k, 0.4, 28, 0.25), SHUTS + 0.015, 0.6)
        else:
            if opening:   # a hand on the pull, and the pane shakes in its frame
                put(x, clack(N(0.3), r, "metal", 620 * k, 0.5, 28, 0.2), 0, 0.4)
                put(x, norm(body("glass", N(0.5), 210 * k, r, 1.5, 30, 0.08, 0.14) + 0.7 * thud(N(0.5), r, 135 * k, 0.07, 2)), 0.028, 0.52)
                x += hinge(0.065, bands=PIVOT) + 0.05 * gas(n, r, 0.05, 0.32, 1500, 900, 1.2) + air(0.07, 70, 420)
                put(x, norm(thud(N(0.3), r, 125 * k, 0.06, 6) + 0.5 * body("glass", N(0.3), 230 * k, r, 1.8, 26, 0.08, 0.1)), OPENS, 0.48)
            else:         # it goes past the frame once and comes back
                x += hinge(0.05, bands=PIVOT) + 0.03 * gas(n, r, 0.0, 0.42, 1000, 700, 1.2)
                put(x, norm(thud(N(0.55), r, 98 * k, 0.12, 2.4) + 0.45 * body("glass", N(0.55), 175 * k, r, 1.4, 34, 0.08, 0.12, 0, 0.9)), SHUTS, 1.0)
                put(x, clack(N(0.3), r, "metal", 700 * k, 0.5, 26, 0.15), SHUTS + 0.02, 0.12)
                put(x, norm(thud(N(0.4), r, 120 * k, 0.07, 2.4) + 0.4 * body("glass", N(0.4), 200 * k, r, 1.6, 30, 0.08, 0.1)), SHUTS + 0.13, 0.25)
        return near(drive(x, 1.3), r, 0.24, 0.26)
    return make


for k in ("wood", "metal", "glass"):
    add(f"door.{k}.open", door(k, True), 3, "interact", -24.0, -19.0, trimmed=False, fout=0.06, priority=50)
    add(f"door.{k}.close", door(k, False), 3, "interact", -22.0, -18.0, trimmed=False, fout=0.08, priority=50)


# ---------------------------------------------------------------- food, armour

@sound("use.icedCoffee", 2, "interact", -22.0, -19.0, fin=0.01, fout=0.06, priority=52, jitter=0.03)
def drink(v, r):
    """A pull on the straw, the slurp at the bottom of the cup, ice settling, a swallow."""
    n = N(2.4)
    e = env(n, (0, 0), (0.06, 0.55), (0.7, 0.6), (0.95, 1), (1.55, 0.95), (1.62, 0))
    wet = env(n, (0, 0.45), (0.6, 0.6), (0.9, 1), (1.6, 1))
    f = lambda t: 900 + 500 * np.clip(t / 0.9, 0, 1) + 700 * np.clip((t - 0.9) / 0.6, 0, 1)
    air = paint(white(n, r), lambda fq, t: around(fq, f(t), 0.6) + 0.5 * around(fq, 2.4 * f(t), 0.5) + 0.12 * around(fq, 6500, 0.7), 256)
    chop = 1 - wet * (1 - np.clip(3.2 * (wander(n, r, 75, 0, 1) - 0.33), 0, 1))     # liquid keeps closing the straw
    x = 0.6 * norm(air * e * (0.35 + 0.65 * chop)) + 0.75 * norm(bubbles(n, 150 * wet ** 2 * e, r, 380, 1700, (0.012, 0.035), 12, 0.7) * e) + 0.3 * norm(blobs(n, 60 * wet * e, r, 300, 900, (0.02, 0.05), (1.3, 2.2), 0.5) * e)
    for at in (0.02, 1.68, 1.75, 1.83):
        put(x, clack(N(0.25), r, "ice", 1700 * jit(r, 0.25), 0.3, 22, 1.0), at + 0.02 * r.random(), 0.4 * jit(r, 0.3))
    for at, g in ((1.98, 0.5), (2.03, 0.3)):
        put(x, blob(360, 170, 0.08, r, 0.7, 0.2), at, g)
    return near(x, r, 0.12, 0.1)


def bite(n, r, rate, lo, hi, length):
    """Teeth through something crisp: cracks that come fast, stand out from one another and stop when the jaw does."""
    e = env(n, (0, 0), (0.008, 0.8), (length * 0.5, 1), (length, 0.3), (length * 1.5, 0))
    return norm(grains(n, rate * e, r, lo, hi, (0.7, 2.6), 1.6))


@sound("use.pizzaSlice", 2, "interact", -22.0, -19.0, fin=0.004, fout=0.06, priority=52, jitter=0.03)
def eat(v, r):
    """Two bites through a crisp crust, each followed by some satisfied chewing."""
    n, m = N(2.6), N(0.36)
    x = np.zeros(n)
    at = 0.015
    for i in range(7):
        if i in (0, 4):
            y = bite(m, r, 900, 1300, 11000, 0.15) + 0.2 * thud(m, r, 300, 0.05, 2)
            y += 0.25 * norm(blobs(m, 260 * bump(m, 0.21, 0.05), r, 500, 1700, (0.01, 0.03), (1.2, 2.0), 0.6))        # the cheese lets go
        else:
            w = (0, 1, 2, 3, 0, 1.5, 2.5)[i]                                                                    # crumbs get finer and wetter
            y = lp(bite(m, r, 900, 1500, 11000 * 0.86 ** w, 0.11) + 0.15 * thud(m, r, 230, 0.045, 3), 9000 * 0.8 ** w, 1)
            k = N(0.12)
            put(y, norm(blobs(k, 200 * bump(k, 0.05, 0.05), r, 450, 1500, (0.01, 0.03), (1.2, 2.2), 0.6)), 0.125, 0.3 + 0.06 * w)
        put(x, y, at, 1.0 if i in (0, 4) else 0.62 * jit(r, 0.12))
        at += (0.42 if i in (0, 4) else 0.31) * jit(r, 0.08)
    return near(x, r, 0.12, 0.1)


@sound("use.carePackage", 2, "interact", -21.0, -18.0, fout=0.06, priority=52, jitter=0.02)
def unpack(v, r):
    """Tape off, flaps up, rummage."""
    n = N(2.9)
    e = env(n, (0, 0), (0.03, 0.6), (0.4, 1), (0.52, 0.9), (0.56, 0))
    ph = np.cumsum(120 + 420 * np.clip(T(n) / 0.5, 0, 1) ** 1.5 + 60 * wander(n, r, 30, -1, 1)) / SR
    pulse = np.diff(np.floor(ph), prepend=0) * r.uniform(0.3, 1, n)
    tape = paint(pulse + 0.06 * white(n, r), lambda f, t: around(f, 1500 + 3200 * np.clip(t / 0.5, 0, 1), 1.1), 256) * e
    x = 0.7 * norm(tape) + cardboard(n, r, 0.72, 180, 0.9) + cardboard(n, r, 0.95, 210, 0.7) + 0.35 * slide(n, r, 0.6, 0.45, 350, 2600, 1500)
    e2 = env(n, (0, 0), (1.15, 0), (1.3, 1), (2.5, 0.8), (2.8, 0)) * wander(n, r, 5, 0.15, 1)
    x += 0.5 * crinkle(n, r, e2, 1300, 9500, 480) + 0.35 * norm(noise(n, r, (120, -10), (450, 0), (2200, -7), (8000, -24)) * e2)
    for at in (1.55, 2.05, 2.42):
        put(x, clack(N(0.25), r, "plastic", 620 * jit(r, 0.3), 0.8, 24, 1.0), at + 0.06 * r.random(), 0.4)
    return near(x, r, 0.16, 0.14)


@sound("use.handWarmers", 2, "interact", -23.0, -19.0, fout=0.06, priority=52, jitter=0.03)
def warmers(v, r):
    """A foil pouch crackles and tears, the iron powder in it is shaken, palms rub to and fro."""
    n = N(2.3)
    fold = np.clip((wander(n, r, 9, 0, 1) - 0.3) / 0.7, 0, 1) ** 1.5 * env(n, (0, 0), (0.02, 1), (0.46, 1), (0.5, 0))
    x = norm(grains(n, 620 * fold, r, 1800, 12000, (3, 12), 2.5))
    e = env(n, (0, 0), (0.3, 0), (0.32, 0.3), (0.5, 1), (0.53, 0))            # the tear runs along the seam and gets faster
    x += 0.55 * norm(grains(n, 900 * e + 2600 * e ** 3, r, 1500, 8500, (1.0, 3.5), 1.4) * e)
    at, m = 0.64, N(0.2)
    for i in range(6):       # against one side of the pouch and then the other
        e = env(m, (0, 0), (0.02, 0.15), (0.05, 1), (0.09, 0.12), (0.17, 0), p=1.3)
        y = norm(grains(m, 7000 * e, r, 1700 if i % 2 else 2300, 9000, (0.9, 2.5), 1.0) * np.sqrt(e))
        put(y, thud(N(0.1), r, 330, 0.03, 2.5), 0.05, 0.2)
        put(x, y, at, (0.4 if i % 2 else 0.58) * jit(r, 0.12))
        at += (0.13 if i % 2 else 0.165) * jit(r, 0.06)
    for i in range(4):       # faster is brighter
        go = bump(n, 1.66 + 0.155 * i, 0.08, 1.2)
        rub = paint(white(n, r), lambda f, t: around(f, 800 + 2200 * np.interp(t, T(n), go), 1.0), 512)
        x += (0.34 if i % 2 else 0.44) * norm(rub * go * wander(n, r, 110, 0.25, 1))
    return near(x, r, 0.14, 0.12)


def armor_on(kind):
    def make(v, r):
        n = N(1.25)
        if kind == "goaliePads":
            x = 0.8 * thud(n, r, 115, 0.13, 2) + 0.6 * cloth(n, r, 0, 0.5, 250, 3600) + 0.4 * pad(clack(N(0.4), r, "plastic", 330, 1.4, 28, 1.2), n)
            for at, f in ((0.46, 1150), (0.5, 1500), (0.78, 1200), (0.82, 1550)):
                put(x, clack(N(0.2), r, "plastic", f, 0.3, 22, 0.8), at, 0.55)
            put(x, thud(N(0.3), r, 140, 0.08, 1.5), 0.98, 0.7)
        else:
            big = kind == "parka"
            x = 0.9 * cloth(n, r, 0, 0.55, 300, 7000 if big else 4200) + 0.55 * cloth(n, r, 0.42, 0.4, 300, 7000 if big else 4200)
            x += (0.5 if big else 0.4) * zipper(n, r, 0.66, 0.34 if big else 0.26) + 0.3 * thud(n, r, 120, 0.09, 4)
            if big:
                put(x, thud(N(0.3), r, 125, 0.09, 2), 1.04, 0.5)
        return near(x, r, 0.15, 0.12)
    return make


for k in ("hoodie", "parka", "goaliePads"):
    add(f"armor.on.{k}", armor_on(k), 2, "interact", -22.0, -19.0, fin=0.004, fout=0.06, priority=54, jitter=0.03)


@sound("armor.break", 3, "explosion", -15.0, -15.0, fout=0.1, priority=72)
def armor_break(v, r):
    """Seams rip, a plate cracks, down flies."""
    n = N(0.95)
    e = env(n, (0, 1), (0.16, 0.8), (0.24, 0))
    ph = np.cumsum(260 + 500 * T(n) / 0.2 + 90 * wander(n, r, 60, -1, 1)) / SR
    rip = paint(np.diff(np.floor(ph), prepend=0) * r.uniform(0.2, 1, n) + 0.05 * white(n, r), lambda f, t: around(f, 1700 + 5000 * t, 1.1), 256) * e
    x = 0.9 * thud(n, r, 125, 0.1, 0.9) + 0.75 * norm(rip) + 0.8 * pad(clack(N(0.5), r, "plastic", 420 * jit(r), 0.2, 30, 2.2), n)
    put(x, clack(N(0.3), r, "plastic", 640 * jit(r, 0.2), 0.2, 28, 1.6), 0.05, 0.6)
    put(x, clack(N(0.3), r, "plastic", 900 * jit(r, 0.2), 0.2, 26, 1.4), 0.12, 0.35)
    x += 0.2 * norm(paint(white(n, r), lambda f, t: around(f, 2600 - 1400 * np.clip(t / 0.8, 0, 1), 0.9), 512) * env(n, (0, 0), (0.12, 1), (0.9, 0), p=1.5))
    return near(drive(x, 1.6), r, 0.2, 0.2)


# ---------------------------------------------------------------- in the air

def flutter(n, r, f0, f1, tau, circ=False):
    """Cloth in a slipstream: air noise that swells and sags unevenly. Rate falls from f0 to f1 flaps per second."""
    if circ:   # a whole number of flaps per loop
        w = wander(n, r, 3.0, -0.5, 0.5)
        ph = round(f0 * n / SR) * np.arange(n) / n + (w - w[0]) * 1.6
    else:
        ph = np.cumsum(glide(n, f0, f1, tau) * wander(n, r, 9, 0.6, 1.4)) / SR
    e = 0.22 + 0.78 * (0.5 + 0.5 * np.sin(TAU * ph)) ** 1.6 * wander(n, r, 14, 0.35, 1)
    x = noise(n, r, (60, -24), (200, -2), (520, 0), (1500, -7), (5000, -22), (12000, -40))
    return x * e


@sound("glider.open", 3, "interact", -15.0, -16.0, fout=0.12, priority=68)
def glider_open(v, r):
    """A buckle, a rush of air, cloth pulled taut, lines taking the weight."""
    n = N(1.35)
    at = 0.21
    m = n - N(at)
    x = 0.4 * pad(clack(N(0.2), r, "plastic", 1300, 0.3, 24, 0.8), n) + 0.65 * whoosh(n, r, 0.15, 1500, 0.3, 0.9, 260)
    pop = 0.5 * thud(m, r, 165 * jit(r), 0.06, 4.0) + 0.9 * norm(paint(white(m, r), lambda f, t: around(f, 1000 * np.exp(-t / 0.05) + 380, 0.7), 256) * decay(m, 0.1, attack=0.006))
    put(x, norm(pop), at, 0.55)
    put(x, tumble(m, r, 0.06, 0.95, 24, 13, 300, 3200), at, 0.65)
    x += 0.10 * creak(n, r, 0.3, 0.5, 130)
    return near(drive(x, 1.3), r, 0.1, 0.12)


def stereo_loop(n, r, make):
    """Two related but not identical channels, mixed so that the image stays wide without a hole in the middle."""
    c, a, b = make(r), make(r), make(r)
    return np.stack([0.75 * c + 0.65 * a, 0.75 * c + 0.65 * b])


@sound("glider.wind", 1, "flatLoop", -27.0, -22.0, trimmed=False, fin=0, fout=0, loop=True, priority=66, jitter=0.0)
def glider_wind(v, r):
    n = 2048 * 187   # 8 s
    slow = wander(n, r, 0.9, 0.7, 1)

    def one(r):
        w = paint(white(n, r), lambda f, t: around(f, 520, 1.1) + 0.3 * around(f, 2400, 0.8), 2048, circ=True)
        return norm(w) * slow * 0.55 + 0.5 * norm(flutter(n, r, 11.5, 0, 0, True)) + 0.1 * norm(noise(n, r, (100, -30), (2500, -6), (6000, 0), (14000, -14)))
    return stereo_loop(n, r, one)


@sound("wind.fall", 1, "flatLoop", -22.0, -20.0, trimmed=False, fin=0, fout=0, loop=True, priority=66, jitter=0.0)
def wind_fall(v, r):
    """Air past the ears at full speed. The engine raises level and pitch with speed."""
    n = 2048 * 187
    buffet = wander(n, r, 7, 0.55, 1) * wander(n, r, 1.1, 0.8, 1)
    drift = wander(n, r, 0.8, 0.85, 1.2)

    def one(r):
        d = np.interp(np.arange(n), np.arange(0, n, 512), drift[::512], period=n)
        g = lambda f, t: around(f, 330 * np.interp(t, np.arange(n) / SR, d), 1.15) + 0.45 * around(f, 1500 * np.interp(t, np.arange(n) / SR, d), 0.8) + 0.12 * around(f, 5200, 0.8)
        return norm(paint(white(n, r), g, 2048, circ=True)) * buffet * wander(n, r, 13, 0.7, 1)
    return stereo_loop(n, r, one)


@sound("airship.engines", 1, "loopLarge", -24.0, -20.0, trimmed=False, fin=0, fout=0, loop=True, priority=64, jitter=0.0)
def airship(v, r):
    """Four slow propellers slightly out of step, so that they beat against each other, over a warm diesel hum."""
    n = N(8.0)
    x = np.zeros(n)
    for i, blade in enumerate((47.0, 47.625, 48.375, 49.125)):       # whole cycles in 8 s
        ph = TAU * blade * np.arange(n) / SR + r.random() * 6
        tone = sum(np.sin(k * ph + r.random() * 6) / k ** 1.05 for k in range(1, 14))
        chop = band(white(n, r), 160, 1900, circ=True) * np.maximum(np.sin(ph), 0) ** 2.5
        x += norm(tone) + 0.55 * norm(chop)
    ph = TAU * 27.5 * np.arange(n) / SR
    diesel = sum(np.sin(k * ph + r.random() * 6) * a for k, a in ((1, 0.4), (2, 1), (3, 0.5), (4, 0.7), (6, 0.45), (8, 0.3), (10, 0.18)))
    air = noise(n, r, (40, -10), (180, 0), (700, -7), (3000, -20), (10000, -40))
    return norm(x) + 0.35 * norm(diesel) * wander(n, r, 3, 0.8, 1) + 0.3 * norm(air) * wander(n, r, 2, 0.7, 1)


# ---------------------------------------------------------------- supply crate

@sound("crate.land", 2, "explosion", -13.0, -15.0, fout=0.12, priority=70)
def crate_land(v, r):
    n = N(1.3)
    x = 1.0 * thud(n, r, 62, 0.22, 1.6) + 0.55 * norm(body("wood", n, 74, r, 1.2, 40, 0.1, 0.9, 0, 0.9)) + 0.5 * clack(n, r, "metal", 260, 0.5, 34, 0.14, 1.3) \
        + 0.6 * norm(band(white(n, r), 250, 5000) * decay(n, 0.09, attack=0.001)) + 0.3 * norm(grains(n, 1500 * decay(n, 0.6), r, 350, 2600, (1, 3), 0.9) * decay(n, 0.5))
    for at, g in ((0.13, 0.5), (0.24, 0.32), (0.3, 0.2)):
        put(x, norm(clack(N(0.4), r, "wood", 170, 1.2, 30, 0.9) + 0.6 * thud(N(0.4), r, 95, 0.1)), at + 0.02 * r.random(), g)
    x += 0.3 * norm(paint(white(n, r), lambda f, t: around(f, 1800 * np.exp(-t / 0.4) + 400, 1.0), 512) * decay(n, 0.8, attack=0.02))   # snow thrown up
    return near(drive(x, 1.7), r, 0.22, 0.4, 5000)


@sound("crate.open", 2, "interact", -18.0, -17.0, fout=0.1, priority=60)
def crate_open(v, r):
    n = N(1.35)
    x = 0.8 * pad(clack(N(0.3), r, "metal", 540, 0.4, 28, 0.3), n)
    put(x, clack(N(0.3), r, "metal", 610, 0.4, 28, 0.3), 0.14, 0.7)
    x += 0.3 * creak(n, r, 0.26, 0.42, 88) + 0.25 * gas(n, r, 0.24, 0.5, 3400, 2000)
    put(x, norm(clack(N(0.5), r, "wood", 190, 1.2, 32, 1.0) + 0.7 * thud(N(0.5), r, 100, 0.12)), 0.74, 0.9)
    f = np.array([1568, 1976, 2349, 3136])
    for i, fi in enumerate(f):
        put(x, modes(N(0.5), [fi, fi * 2.76, fi * 5.4], [0.5, 0.2, 0.08], [1, 0.3, 0.1]), 0.78 + 0.055 * i, 0.07)
    return near(drive(x, 1.3), r, 0.2, 0.25)


@sound("crate.beacon", 1, "loopLarge", -32.0, -22.0, trimmed=False, fin=0, fout=0, loop=True, priority=30, jitter=0.0)
def crate_beacon(v, r):
    n = N(2.4)
    x = np.zeros(n)
    for at, f, g in ((0.0, 880, 1), (0.16, 1318.5, 0.7)):
        put(x, modes(N(1.6), [f, f * 1.004, f * 2.76, f * 5.4], [1.1, 0.9, 0.3, 0.1], [1, 0.6, 0.22, 0.06]) * (1 - np.exp(-T(N(1.6)) / 0.003)), at, g, circ=True)
    return x


# ---------------------------------------------------------------- getting about

@sound("airship.leave", 2, "interact", -19.0, -17.0, fin=0.02, fout=0.3, priority=62)
def airship_leave(v, r):
    """Out of the hatch: the engines' lee ends and the wind takes hold."""
    n = N(1.5)
    gust = paint(white(n, r), lambda f, t: around(f, 300 + 1500 * np.clip(t / 0.28, 0, 1) ** 2 * np.exp(-np.maximum(t - 0.28, 0) / 0.5), 0.95)
                 * np.where(t < 0.28, (np.clip(t, 0, None) / 0.28) ** 2, np.exp(-(t - 0.28) / 0.42)), 1024)
    x = norm(gust) + 0.3 * tumble(n, r, 0.18, 0.9, 19, 11, 250, 2400) + 0.25 * pad(clack(N(0.3), r, "metal", 420, 0.6, 30, 0.2), n) + 0.35 * thud(n, r, 85, 0.12, 3)
    return near(x, r, 0.12, 0.2, 5000)


@sound("glider.close", 2, "interact", -21.0, -18.0, fin=0.004, fout=0.12, priority=58)
def glider_close(v, r):
    """The canopy loses its air, folds twice and is buckled away."""
    n = N(1.0)
    x = 0.9 * tumble(n, r, 0.0, 0.5, 17, 7, 220, 2600) + 0.5 * norm(paint(white(n, r), lambda f, t: around(f, 900 * np.exp(-t / 0.16) + 300, 0.9), 512) * decay(n, 0.25, attack=0.02))
    x += 0.4 * cloth(n, r, 0.36, 0.34)
    put(x, clack(N(0.2), r, "plastic", 1250, 0.3, 24, 0.8), 0.72 * jit(r), 0.35)
    return near(x, r, 0.15, 0.12)


@sound("mantle", 3, "footstep", -27.0, -18.0, fout=0.05, priority=50, jitter=0.05)
def mantle(v, r):
    """Two gloves on the edge, a pull, one knee over."""
    n = N(0.75)
    x = np.zeros(n)
    for at, f, g in ((0.0, 210, 1.0), (0.055, 180, 0.8), (0.36, 120, 0.7)):
        m = N(0.2)
        put(x, thud(m, r, f * jit(r, 0.1), 0.05, 1.6) + 0.5 * norm(band(white(m, r), 500, 4200) * decay(m, 0.03, attack=0.0015)), at + 0.012 * r.random(), g)
    return near(x + 0.5 * cloth(n, r, 0.06, 0.5), r, 0.16, 0.12)


@sound("crate.incoming", 1, "loopLarge", -22.0, -18.0, fin=0.02, fout=0.6, priority=66, jitter=0.0)
def crate_incoming(v, r):
    """High above: the chute fills with a whump and flaps, and the beacon starts to call."""
    n = N(4.2)
    x = 0.8 * pad(norm(thud(N(0.5), r, 80, 0.16, 6.0) + 0.6 * norm(paint(white(N(0.5), r), lambda f, t: around(f, 700 * np.exp(-t / 0.1) + 200, 0.8), 512) * decay(N(0.5), 0.2, attack=0.015))), n)
    x += 0.5 * tumble(n, r, 0.15, 3.6, 12, 7, 180, 1500) * env(n, (0, 1), (1.2, 0.6), (4.2, 0.15))
    for i in range(3):
        for dt, f, g in ((0.0, 880, 1), (0.16, 1318.5, 0.7)):
            put(x, modes(N(1.2), [f, f * 1.004, f * 2.76], [0.9, 0.7, 0.25], [1, 0.6, 0.2]) * (1 - np.exp(-T(N(1.2)) / 0.004)), 0.8 + 1.1 * i + dt, 0.16)
    return near(lp(x, 4200, 1), r, 0.4, 0.9, 2800)


@sound("emote.howl", 3, "decoy", -16.0, -16.0, fin=0.03, fout=0.12, priority=64, jitter=0.03)
def howl(v, r):
    """A husky's song: a yawning 'aw' that rises, opens into a long 'ooo', wavers and slides away."""
    long = (1.9, 2.3, 1.6)[v % 3]
    n = N(long + 0.1)
    top = (640, 585, 700)[v % 3] * jit(r, 0.03)
    f = np.interp(T(n), [0, 0.12, 0.42, 0.62, long * 0.62, long * 0.86, long], [top * 0.52, top * 0.6, top * 0.97, top, top * (0.97, 1.03, 0.94)[v % 3], top * 0.8, top * 0.6])
    f = lp(np.concatenate([np.full(N(0.2), f[0]), f]), 7, 2)[N(0.2):]
    f *= 1 + 0.012 * np.sin(TAU * 5.1 * T(n) + r.random() * 6) * np.clip(T(n) / 0.8 - 0.4, 0, 1) + 0.004 * wander(n, r, 18, -1, 1)
    ph = TAU * np.cumsum(f) / SR
    u = np.clip(T(n) / 0.55, 0, 1)
    f1, f2 = 900 - 330 * u, 1350 - 420 * u          # the mouth closes from 'aw' to 'oo'
    x = np.zeros(n)
    for k in range(1, 15):
        fk = f * k
        x += k ** -0.75 * (around(fk, f1, 0.38) + 0.5 * around(fk, f2, 0.3) + 0.12 * around(fk, 2700, 0.35) + 0.02) * np.sin(k * ph + 0.12 * k * wander(n, r, 25, -1, 1))
    e = env(n, (0, 0), (0.09, 0.55), (0.45, 1), (long * 0.7, 0.9), (long, 0.0), p=1.2)
    breath = paint(white(n, r), lambda q, t: around(q, 1100, 0.9) + 0.4 * around(q, 3300, 0.5), 512)
    x = norm(x * e) * (1 + 0.1 * lp(white(n, r), 70, 1, tail=0.02) / 0.05) + 0.05 * norm(breath * e)
    return near(x, r, 0.2, 0.35, 5000)
