"""Trains and lifts. The engine puts a running train together: loops that follow its speed, and single sounds for wheels, air and doors.

Loops are recorded, so to speak, at full speed: 11 m/s for the Green Line, 15 for the Orange Line, 30 for commuter rail."""
from ambience import bed, curve, length
from dsp import *
from feedback import bell, horn
from foley import crunch
from registry import add, sound
from weapons import clack, cloth, gas, jit, puff


def closed(n, f, phase=0.0):
    """Sine along a frequency curve that ends exactly where it began."""
    c = np.cumsum(np.broadcast_to(np.asarray(f, float), (n,))) / SR
    return np.sin(TAU * c * (max(1, round(c[-1])) / c[-1]) + phase)


def loop(name, seconds, cls, level, priority):
    """fn(n, r) returns n samples that repeat."""
    def wrap(fn):
        add(name, lambda v, r: fn(length(seconds), r), 1, cls, level, -20.0, squeeze=6.0, trimmed=False, fin=0, fout=0, loop=True, jitter=0.0, priority=priority)
        return fn
    return wrap


# ---------------------------------------------------------------- wheels and motors

def rolling(n, r, bands, worn, turn):
    """Steel on steel: rough noise in bands of (Hz, octaves, level), the hollow note of worn rails, and wheels that are
    not quite round. turn is how often they go round in a second."""
    swell = wander(n, r, 2.5, 0.75, 1)
    x = bed(n, r, lambda f, t: sum(a * around(f, fc, w) for fc, w, a in bands) * curve(swell, t), 2048)
    song = bed(n, r, lambda f, t: around(f, worn, 0.07) + 0.6 * around(f, worn * 2.03, 0.06) + 0.3 * around(f, worn * 3.1, 0.06)) * wander(n, r, 3, 0.25, 1, 1.5)
    beat = 1 + sum(a * np.maximum(closed(n, turn * k, r.random() * TAU), 0) ** 6 for k, a in ((1, 0.45), (1.05, 0.35)))
    return norm(x * beat) + 0.3 * norm(song)


@loop("train.roll.light", 8, "trainRoll", -22.5, 58)
def roll_light(n, r):
    return rolling(n, r, ((95, 0.6, 1.0), (240, 0.7, 1.0), (820, 0.95, 1.0), (2300, 0.8, 0.26)), 540, 5.2)


@loop("train.roll.heavy", 8, "trainRoll", -20.5, 62)
def roll_heavy(n, r):
    return rolling(n, r, ((60, 0.5, 2.0), (125, 0.6, 1.5), (480, 0.9, 1.0), (1500, 0.8, 0.36)), 410, 5.8)


@loop("train.roll.fast", 8, "trainRoll", -17.5, 64)
def roll_fast(n, r):
    """Thirty metres a second: the air itself tears along the cars."""
    return rolling(n, r, ((56, 0.5, 2.2), (140, 0.7, 1.5), (620, 1.0, 1.0), (2100, 0.9, 0.42), (5200, 0.7, 0.08)), 330, 9.6)


def motor(n, r, f, parts):
    bend = 1 + 0.004 * wander(n, r, 5, -1, 1)
    tones = sum(a * closed(n, f * m * bend, r.random() * TAU) for m, a in parts)
    teeth = bed(n, r, lambda q, t: around(q, f, 0.05) + 0.6 * around(q, 2 * f, 0.05) + 0.4 * around(q, 5 * f, 0.3))
    return norm(tones) * wander(n, r, 3, 0.65, 1) + 0.22 * teeth


@loop("train.hum.green", 6, "trainTone", -28.0, 44)
def hum_green(n, r):
    """The rising note of a trolley. The engine bends it down to a growl for a standing start."""
    return motor(n, r, 620, ((0.5, 0.4), (1, 1), (2, 0.45), (3.02, 0.28), (4.03, 0.14), (6.1, 0.09)))


@loop("train.hum.orange", 6, "trainTone", -28.0, 44)
def hum_orange(n, r):
    return motor(n, r, 430, ((0.25, 0.6), (0.5, 0.5), (1, 1), (2, 0.5), (2.51, 0.22), (4, 0.22), (5.02, 0.1)))


@loop("train.diesel", 6, "trainRoll", -17.0, 60)
def diesel(n, r):
    """A locomotive that pulls: twelve uneven cylinders, the fan above them, the whistle of the turbocharger."""
    m = N(0.16)
    pulses = [norm(blast(m, 4.5 * jit(r, 0.15), r, 900, 0.03) + 0.9 * norm(modes(m, scatter(np.array([88, 176, 305, 515, 830]), r, 0.03), [0.1, 0.07, 0.05, 0.035, 0.025], [1, 0.9, 0.7, 0.45, 0.25], r)))
              for _ in range(8)]
    push = r.uniform(0.6, 1.0, 12)
    count = round(7.4 * n / SR) * 12
    x = np.zeros(n)
    for i in range(count):
        put(x, pulses[r.integers(8)], (i + 0.05 * r.standard_normal()) * n / SR / count, push[i % 12] * jit(r, 0.12), circ=True)
    fan = bed(n, r, lambda f, t: around(f, 52, 0.4) * 1.6 + around(f, 420, 0.8) + 0.35 * around(f, 1500, 0.8))
    whistle = bed(n, r, lambda f, t: around(f, 1930, 0.014) + 0.5 * around(f, 2870, 0.012))
    return norm(x) + 0.35 * fan + 0.07 * whistle


@loop("train.squeal", 7, "trainTone", -23.0, 50)
def squeal(n, r):
    """Flanges in a curve: every wheel sings its own note for a moment, then lets go."""
    x = np.zeros(n)
    for f, a in ((1760, 0.45), (2340, 1.0), (2890, 0.75), (3560, 0.6), (4710, 0.3)):
        grip = wander(n, r, 2.4, 0, 1, 2.4)
        f = f * jit(r, 0.05) * (1 + 0.005 * wander(n, r, 9, -1, 1) - 0.012 * (1 - grip))
        x += a * (closed(n, f) + 0.25 * closed(n, 2 * f) + 0.1 * closed(n, 3 * f)) * grip * wander(n, r, 45, 0.5, 1)
    w = wander(n, r, 4, 0.2, 1)
    return norm(x) + 0.10 * bed(n, r, lambda f, t: around(f, 5400, 0.6) * curve(w, t), 1024)


@loop("train.brake", 6, "trainTone", -25.0, 48)
def brake(n, r):
    """Blocks on turning wheels: a dry hiss, and a few notes that never settle."""
    w = wander(n, r, 6, 0.55, 1)
    x = 0.8 * bed(n, r, lambda f, t: (around(f, 1700, 0.8) + 0.5 * around(f, 4200, 0.6)) * curve(w, t), 1024)
    for f, a in ((1180, 0.5), (1830, 0.6), (2610, 0.35), (3900, 0.15)):
        x += 0.55 * a * closed(n, f * jit(r, 0.05) * (1 + 0.006 * wander(n, r, 12, -1, 1))) * wander(n, r, 5, 0, 1, 1.6) * wander(n, r, 60, 0.4, 1)
    return x


@loop("train.rails", 7, "rails", -27.0, 72)
def rails(n, r):
    """The rails sing before the train can be seen: high notes run ahead of it through the steel."""
    x = np.zeros(n)
    for f in scatter(np.geomspace(1500, 7800, 12), r, 0.03):
        x += (1500 / f) ** 0.35 * bed(n, r, lambda q, t: around(q, f, 0.011)) * wander(n, r, 7, 0.0, 1, 2.0)
    zing = np.zeros(n)
    for i in range(int(2.6 * n / SR)):
        put(zing, ice_chirp(N(0.5), r, r.uniform(0.03, 0.07), 9000, 900, 0.3), r.random() * n / SR, r.exponential(), circ=True)
    return norm(x) + 0.35 * norm(zing) + 0.10 * bed(n, r, lambda f, t: around(f, 260, 0.8))


def axle(heavy):
    """One axle over a joint between two rails."""
    def make(v, r):
        n, k = N(0.34), jit(r, 0.09)
        x = thud(n, r, (74 if heavy else 118) * k, 0.11 if heavy else 0.07, 1.0) + 0.5 * body("metal", n, (165 if heavy else 270) * k, r, 0.7, 30, 0.08, 0.16)
        x += 0.24 * body("metal", n, (1050 if heavy else 1500) * k, r, 0.2, 24, 0.08, 0.12)
        return near(drive(x, 1.6), r, 0.2, 0.2)
    return make


add("train.axle.light", axle(False), 6, "trainAxle", -23.5, -17.0, fout=0.06, jitter=0.03, priority=34)
add("train.axle.heavy", axle(True), 6, "trainAxle", -20.5, -15.0, fout=0.06, jitter=0.03, priority=36)


@sound("train.gust", 3, "trainPart", -15.0, -15.0, fin=0.02, fout=0.25, priority=60, jitter=0.05)
def gust(v, r):
    """The air that a fast train pushes along hits whoever stands beside it."""
    n = N(1.5)
    e = env(n, (0, 0), (0.05, 1), (0.22, 0.55), (0.7, 0.25), (1.5, 0), p=1.3)
    x = norm(paint(white(n, r), lambda f, t: around(f, 90, 0.7) * 2.4 + around(f, 260 + 900 * np.exp(-t / 0.18), 1.1), 1024) * e)
    return x + 0.8 * blast(n, 26, r, 120, 0.3) + 0.16 * norm(grains(n, 1500 * e, r, 2200, 9000, (1.5, 5), 1.2) * e)


# ---------------------------------------------------------------- at the platform

@sound("train.air", 3, "trainPart", -23.0, -18.0, fout=0.12, priority=44, jitter=0.05)
def air(v, r):
    """The brakes let go of their air."""
    n, s = N(1.6), r.uniform(0.75, 1.1)
    return near(mix(n, (gas(n, r, 0.012, s, 3900, 2300, 1.2), 0.8), (puff(n, r, 9000, 1500, 0.05, 0.3, 0.001, 300), 0.6), (thud(n, r, 150, 0.06), 0.4),
                    (clack(n, r, "metal", 620, 0.4, 24, 0.12), 0.18), (np.roll(clack(n, r, "metal", 830, 0.4, 20, 0.1), N(s)), 0.14)), r, 0.25, 0.3)


def tone(n, f, t60, at):
    """A small loudspeaker that plays a clean note."""
    x = sum(a * sweep(n, f * m) for m, a in ((1, 1), (2, 0.35), (3, 0.16), (5, 0.05))) * decay(n, t60, at, 0.004)
    return np.where(T(n) >= at, x, 0)


def chime(notes, t60):
    def make(v, r):
        n = N(notes[-1][0] + 1.0)
        return near(band(sum(tone(n, f, t60, at) for at, f in notes), 300, 6000), r, 0.3, 0.35, 5000)
    return make


add("train.chime.green", chime(((0, 1046.5), (0.17, 784.0), (0.34, 1046.5)), 0.5), 1, "trainPart", -23.0, -19.0, fout=0.15, jitter=0.0, priority=56)
add("train.chime.orange", chime(((0, 659.3), (0.26, 987.8), (0.52, 830.6)), 0.8), 1, "trainPart", -22.0, -19.0, fout=0.15, jitter=0.0, priority=56)


def train_door(opening):
    """Two leaves on rollers, moved by air."""
    def make(v, r):
        n, end = N(1.5), 0.86 * jit(r, 0.02)
        e = env(n, (0, 0), (0.06, 0.4), (0.2, 1), (end - 0.12, 0.8), (end, 0.15), (end + 0.03, 0))
        rollers = grains(n, 1100 * e, r, 240, 2600, (1.5, 6), 0.9) * np.sqrt(e) + 0.5 * norm(band(white(n, r), 180, 1200) * e)
        x = 0.55 * norm(rollers) + 0.5 * gas(n, r, 0.0, 0.3 if opening else 0.22, 4200, 2600) + 0.3 * clack(n, r, "metal", 480, 0.5, 26, 0.12)
        stop = thud(N(0.3), r, 105, 0.08) + 0.5 * clack(N(0.3), r, "metal", 300, 0.8, 28, 0.14) if opening else \
            1.2 * thud(N(0.3), r, 135, 0.07, 3.0) + 0.35 * clack(N(0.3), r, "plastic", 420, 0.8, 24, 1.0)
        put(x, norm(stop), end, 0.75)
        if not opening:
            put(x, clack(N(0.3), r, "metal", 760, 0.35, 24, 0.12), end + 0.1, 0.35)      # locked
        return near(x, r, 0.22, 0.22)
    return make


add("train.doors.open", train_door(True), 2, "trainPart", -24.0, -18.0, fout=0.08, priority=46)
add("train.doors.close", train_door(False), 2, "trainPart", -22.0, -18.0, fout=0.08, priority=46)


# ---------------------------------------------------------------- warnings

def gong(n, r, f, hard=1.0):
    """A brass saucer under the floor, struck by a hammer."""
    ring = modes(n, scatter(np.array([1, 1.51, 2.03, 2.71, 3.62, 4.58, 5.93]), r, 0.004) * f, np.array([1.3, 0.9, 0.75, 0.5, 0.34, 0.22, 0.15]),
                 np.array([1, 0.8, 0.75, 0.6, 0.45, 0.3, 0.2]) * hard ** np.arange(7), r)
    return norm(ring) + 0.35 * clack(n, r, "metal", 1700, 0.15, 20, 0.08)


@sound("train.bell", 2, "horn", -13.0, -13.0, fout=0.3, priority=92, jitter=0.0)
def bell_warning(v, r):
    """Get off the track: the trolley's gong as fast as the foot can stamp."""
    n = N(2.3)
    x = np.zeros(n)
    f = 742 * (1, 1.012)[v]
    for i in range(6):
        put(x, gong(N(1.4), r, f, 1.1), 0.175 * i + 0.012 * r.random(), 0.85 + 0.15 * (i == 0))
    return near(drive(x, 1.6), r, 0.2, 0.3)


@sound("train.bell.soft", 1, "trainPart", -19.0, -17.0, fout=0.3, priority=58, jitter=0.0)
def bell_depart(v, r):
    """Two strokes: the trolley is about to leave."""
    n = N(1.9)
    x = np.zeros(n)
    for at, g in ((0, 1), (0.33, 0.85)):
        put(x, gong(N(1.4), r, 742, 0.85), at, g)
    return near(x, r, 0.2, 0.3)


def blow(notes, seconds, reed, air, scoop):
    """Several horns on one valve. They speak a little after each other and fade together when the air is shut off."""
    def make(v, r):
        n = N(seconds + 0.35)
        x = sum(a * horn(n, f * jit(r, 0.003), r, 0.004 + 0.016 * r.random(), seconds, reed, air, scoop, 0.05, 1) for f, a in notes)
        push = 1 - 0.12 * np.exp(-T(n) / 0.12) + 0.05 * wander(n, r, 7, -1, 1)
        return near(drive(x * push, 1.7), r, 0.22, 0.35)
    return make


add("train.horn.orange", blow(((392.0, 1.0), (493.9, 0.9)), 1.25, 0.45, 0.06, 0.03), 2, "horn", -11.0, -12.0, fin=0.004, fout=0.12, jitter=0.0, priority=94)
add("train.horn.commuter", blow(((261.6, 0.9), (329.6, 1.0), (392.0, 1.0), (466.2, 0.95), (587.3, 0.8)), 1.7, 0.4, 0.07, 0.05), 2, "horn", -8.5, -11.0,
    fin=0.004, fout=0.12, jitter=0.0, priority=96)


@sound("train.hit", 3, "explosion", -12.0, -14.0, fout=0.12, priority=84, jitter=0.03)
def train_hit(v, r):
    """Somebody in a thick coat was in the way: a dull blow against a big hollow front, cloth, and a cloud of snow."""
    n, k = N(1.1), jit(r, 0.06)
    front = contact(modes(n, scatter(np.array([92, 151, 228, 340]), r, 0.03) * k, [0.22, 0.17, 0.12, 0.08], [1, 0.8, 0.5, 0.3], r), 5)
    e = env(n, (0, 0.3), (0.03, 1), (0.2, 0.5), (0.7, 0.12), (1.1, 0))
    snow = norm(paint(white(n, r), lambda f, t: around(f, 1700 * np.exp(-t / 0.25) + 500, 1.1), 512) * e)
    x = mix(n, (thud(n, r, 82 * k, 0.16, 2.2), 1.0), (norm(front), 0.5), (cloth(n, r, 0.0, 0.34, 220, 3400), 0.55), (snow, 0.32), (crunch(n, r, 0.7 * e), 0.22),
            (thud(N(0.4), r, 100, 0.12, 3.0), 0.35, 0.21 + 0.05 * r.random()), (cloth(N(0.5), r, 0, 0.4, 250, 3500), 0.25, 0.2))
    return near(drive(x, 1.7), r, 0.2, 0.25)


# ---------------------------------------------------------------- lifts

@loop("elevator.hum", 6, "loopSmall", -31.0, 34)
def lift_hum(n, r):
    """Motor and guide shoes: a warm hum, a soft whine and the rails ticking by."""
    hum = sum(a * closed(n, f * (1 + 0.002 * wander(n, r, 4, -1, 1)), r.random() * TAU) for f, a in ((60, 0.7), (120, 1), (180, 0.4), (240, 0.55), (365, 0.3), (730, 0.16), (1460, 0.06)))
    run = bed(n, r, lambda f, t: around(f, 210, 0.7) * 1.4 + around(f, 900, 0.8) * 0.45)
    ticks_ = np.zeros(n)
    for i in range(round(n / SR * 1.0)):
        put(ticks_, clack(N(0.2), r, "metal", 420 * jit(r), 0.9, 22, 0.1), (i + 0.1 * r.random()) * 1.0, r.uniform(0.5, 1), circ=True)
    return norm(hum) * wander(n, r, 2, 0.85, 1) + 0.45 * run + 0.10 * ticks_


@sound("elevator.ding", 1, "interact", -21.0, -18.0, fout=0.3, priority=54, jitter=0.0)
def ding(v, r):
    n = N(1.8)
    return near(bell(n, 1174.7, 1.5, 1, 0.6) + 0.5 * bell(n, 2349, 0.7, 1, 0.3) + 0.2 * clack(n, r, "plastic", 900, 0.4, 16, 0.6), r, 0.25, 0.4)


@sound("elevator.button", 2, "interact", -27.0, -20.0, fout=0.05, priority=45, jitter=0.02)
def button(v, r):
    n = N(0.4)
    x = 0.7 * clack(n, r, "plastic", 1100, 0.3, 18, 0.9) + 0.35 * np.roll(clack(n, r, "plastic", 1500, 0.3, 16, 0.7), N(0.075))
    return near(x + 0.22 * tone(n, 1396.9, 0.16, 0.05), r, 0.2, 0.12)


def lift_door(opening):
    """Brushed steel on a sill, drawn by a small motor."""
    def make(v, r):
        n, end = N(1.4), 0.95
        e = env(n, (0, 0), (0.12, 0.8), (0.5, 1), (end - 0.1, 0.5), (end, 0.1), (end + 0.02, 0))
        whirr = sum(a * sweep(n, np.interp(T(n), [0, 0.35, 0.7, end], [140, 330, 320, 120]) * m, m) for m, a in ((1, 1), (2, 0.6), (3, 0.35), (6, 0.12))) * e
        rollers = grains(n, 700 * e, r, 320, 3800, (2, 8), 0.9) * np.sqrt(e) + 0.7 * norm(band(white(n, r), 250, 1600) * e)
        x = 0.30 * norm(whirr) + 0.45 * norm(rollers) + 0.35 * clack(n, r, "metal", 520, 0.6, 26, 0.12)
        put(x, norm(thud(N(0.3), r, 130, 0.07, 2.5) + (0.35 if opening else 0.6) * clack(N(0.3), r, "metal", 350, 1.0, 28, 0.15)), end, 0.55 if opening else 0.75)
        return near(x, r, 0.22, 0.2)
    return make


add("elevator.open", lift_door(True), 2, "interact", -25.0, -19.0, fin=0.004, fout=0.08, priority=46)
add("elevator.close", lift_door(False), 2, "interact", -24.0, -19.0, fin=0.004, fout=0.08, priority=46)


@sound("elevator.start", 2, "interact", -27.0, -19.0, fout=0.06, priority=40)
def lift_start(v, r):
    """The brake opens and the ropes take the load."""
    n = N(0.6)
    return near(mix(n, (thud(n, r, 88, 0.09, 2.5), 0.9), (clack(n, r, "metal", 300, 0.9, 26, 0.12), 0.35), (np.roll(clack(n, r, "metal", 520, 0.6, 22, 0.1), N(0.11)), 0.2)), r, 0.25, 0.2)


@sound("elevator.stop", 2, "interact", -26.0, -19.0, fout=0.06, priority=40)
def lift_stop(v, r):
    n = N(0.7)
    return near(mix(n, (thud(n, r, 80, 0.12, 3), 0.9), (clack(n, r, "metal", 260, 1.0, 26, 0.14), 0.4), (np.roll(thud(n, r, 95, 0.08, 3), N(0.13)), 0.35)), r, 0.25, 0.2)
