"""What the game tells the player: hits, danger, the storm, the countdown and the menus. Heard without a position."""
from dsp import *
from registry import sound
from weapons import clack, cloth, crackle, jit, shatter
from foley import crunch


def bell(n, f, t60, a=1.0, bright=1.0):
    """Small struck bar, like a glockenspiel: partials 1, 2.76, 5.40, 8.93 of a free bar."""
    return a * modes(n, np.array([1, 2.756, 5.404, 8.933]) * f, t60 * np.array([1, 0.42, 0.18, 0.09]), np.array([1, 0.42, 0.2, 0.1]) * [1, bright, bright, bright])


def horn(n, f0, r, on=0.0, off=None, reed=0.6, air=0.05, scoop=0.05, fall=0.0, players=3):
    """Compressed-air horn: many harmonics through a flared bell, a little late, a little out of tune with itself."""
    t = T(n)
    off = off if off is not None else n / SR
    e = np.clip((t - on) / 0.045, 0, 1) ** 0.7 * np.clip((off - t) / 0.09, 0, 1)
    bend = 1 - scoop * np.exp(-np.maximum(t - on, 0) / 0.05) - fall * np.clip((t - off + 0.12) / 0.12, 0, 1)
    x = np.zeros(n)
    for p in range(players):
        ph = TAU * np.cumsum(f0 * bend * (1 + 0.0035 * (p - (players - 1) / 2) + 0.0008 * wander(n, r, 6, -1, 1))) / SR
        for k in range(1, int(min(60, 9000 / f0))):
            fk = f0 * k
            g = k ** -reed * (0.5 + 1.0 * around(fk, 620, 0.7) + 0.7 * around(fk, 1700, 0.6)) / (1 + (fk / 4200) ** 2)
            x += g * np.sin(k * ph + r.random() * TAU) * np.clip((t - on) / (0.03 + 0.004 * k), 0, 1)
    x = norm(x * e)
    return x + air * norm(band(white(n, r), 500, 7000) * e)


def outdoors(x, r, wet=0.4, seconds=2.2, t60=1.7):
    """Stereo, with the campus around it."""
    ir = room("open", seconds, t60, r, 0.012, ((0.07, -7, 3000), (0.15, -11, 2200), (0.24, -14, 1600)), 0.6, 110, 5000)
    n = len(x) + ir.shape[1]
    y = np.stack([pad(convolve(x, ir[c]), n) for c in (0, 1)])
    return pad(x, n) + wet * y / np.abs(y).max() * np.abs(x).max()


# ---------------------------------------------------------------- hits

@sound("hit.marker", 5, "flat", -25.0, -20.0, fout=0.01, priority=74, jitter=0.02)
def hit_marker(v, r):
    n = N(0.09)
    return mix(n, (body("ice", n, 2500 * jit(r, 0.04), r, 0.14, 18, 0.05, 0.5), 0.8), (body("wood", n, 850, r, 0.3, 18, 0.05, 0.5), 0.5),
               (crackle(n, r, 1500, 0.02, 3500, 11000, 0.002, 1.2), 0.12))


@sound("train.alert", 1, "flat", -19.0, -18.0, fout=0.12, priority=92, jitter=0.0)
def train_alert(v, r):
    """You stand on a track and a train is on its way: the bell of a level crossing, small and close, four quick strokes."""
    n = N(1.25)
    x = np.zeros(n)
    for i in range(4):
        f = (987.8, 880.0)[i % 2]
        put(x, bell(N(0.6), f, 0.42, 1, 1.4) + 0.5 * bell(N(0.6), 2 * f, 0.2) + 0.35 * clack(N(0.6), r, "metal", 1900, 0.15, 16, 0.05), 0.15 * i, 1 if i % 2 == 0 else 0.85)
    return near(x, r, 0.15, 0.15)


@sound("hit.armor", 3, "flat", -26.0, -20.0, fout=0.01, priority=74, jitter=0.03)
def hit_armor(v, r):
    n = N(0.1)
    return mix(n, (body("plastic", n, 760 * jit(r, 0.05), r, 0.35, 24, 0.05, 1.3), 0.9), (thud(n, r, 260, 0.03), 0.4))


@sound("hit.critical", 3, "flat", -22.0, -18.0, fout=0.03, priority=78, jitter=0.015)
def hit_critical(v, r):
    n = N(0.34)
    return mix(n, (body("ice", n, 2300, r, 0.1, 20, 0.05, 0.7), 0.8), (bell(n, 2093, 0.32) + 0.7 * np.roll(bell(n, 3136, 0.26), N(0.028)), 0.34),
               (shatter(n, r, 8, 0.05, 3500, 11000, 0.2), 0.3), (thud(n, r, 240, 0.03), 0.3))


@sound("knockout.confirm", 2, "flat", -19.0, -17.0, fout=0.08, priority=82, jitter=0.0)
def knockout_confirm(v, r):
    """You sent somebody on co-op: a stamp, and two bright notes."""
    n = N(0.95)
    x = mix(n, (thud(n, r, 115, 0.1, 1.0), 0.9), (clack(n, r, "wood", 480, 0.35, 26, 0.9), 0.55), (norm(crunch(n, r, env(n, (0, 0.5), (0.02, 1), (0.12, 0)))), 0.25))
    for at, f, g in ((0.07, 1174.7, 0.8), (0.155, 1760.0, 1.0)):
        put(x, bell(N(0.8), f, 0.75) + 0.4 * bell(N(0.8), f * 0.5, 0.5, 1, 0.3), at, 0.26 * g)
    return near(x, r, 0.2, 0.25)


@sound("knockout.swirl", 3, "explosion", -17.0, -17.0, fin=0.01, fout=0.2, priority=70, jitter=0.03)
def knockout_swirl(v, r):
    """Somebody is swept away in a whirl of snow: it spins up, tightens and is gone."""
    n = N(1.75)
    turn = np.cumsum(np.interp(T(n), [0, 0.9, 1.2, 1.75], [2.5, 9, 13, 14])) / SR
    level = env(n, (0, 0), (0.12, 0.6), (0.95, 1), (1.16, 0.85), (1.22, 0.1), (1.7, 0))
    c = np.interp(np.arange(0, 2, 0.001), [0, 1.0, 1.2, 1.8], [620, 2100, 3200, 900])
    rot = np.interp(np.arange(0, n, 128) / SR, T(n), turn)
    g = lambda f, t: around(f, np.interp(t, np.arange(len(c)) / 1000, c) * (1 + 0.3 * np.sin(TAU * np.interp(t, np.arange(len(rot)) * 128 / SR, rot))), 0.75)
    snow = norm(paint(white(n, r), g, 512)) * level * (0.6 + 0.4 * np.sin(TAU * turn))
    x = 0.9 * snow + 0.16 * norm(grains(n, 2600 * level, r, 2500, 9500, (1.5, 5), 1.2)) * level
    put(x, norm(paint(white(N(0.4), r), lambda f, t: around(f, 1500 * np.exp(-t / 0.1) + 400, 0.9), 512) * decay(N(0.4), 0.22, attack=0.006)), 1.17, 0.6)
    for i, f in enumerate((2637, 3136, 3951, 4699)):
        put(x, bell(N(0.45), f * jit(r, 0.01), 0.4, 1, 0.5), 1.2 + 0.045 * i, 0.045)
    return near(x, r, 0.15, 0.2)


@sound("hurt", 5, "flat", -18.0, -17.0, fout=0.03, priority=84, jitter=0.05)
def hurt(v, r):
    n = N(0.26)
    x = mix(n, (thud(n, r, 135 * jit(r), 0.085, 1.0), 1.0), (norm(band(white(n, r), 500, 3400) * decay(n, 0.035, attack=0.0006)), 0.6),
            (norm(crunch(n, r, env(n, (0, 0.6), (0.01, 1), (0.1, 0)))), 0.35), (cloth(n, r, 0.005, 0.16), 0.15))
    return drive(x, 1.6)


@sound("hurt.armor", 4, "flat", -19.0, -17.0, fout=0.03, priority=84, jitter=0.05)
def hurt_armor(v, r):
    n = N(0.26)
    x = mix(n, (thud(n, r, 150 * jit(r), 0.07, 1.0), 0.9), (clack(n, r, "plastic", 430, 0.3, 26, 1.5), 0.8), (cloth(n, r, 0.005, 0.16), 0.2))
    return drive(x, 1.5)


@sound("hurt.storm", 3, "flat", -22.0, -19.0, fin=0.004, fout=0.08, priority=66, jitter=0.05)
def hurt_storm(v, r):
    """A lash of ice crystals."""
    n = N(0.5)
    e = bump(n, 0.14, 0.13) + 0.4 * bump(n, 0.3, 0.16)
    return 0.7 * whoosh(n, r, 0.15, 3400, 0.34, 0.8, 900) + 0.6 * norm(grains(n, 3800 * e, r, 2500, 11000, (2, 8), 1.4) * e) + 0.25 * whoosh(n, r, 0.16, 600, 0.36, 0.7, 250)


@sound("health.low", 1, "flatLoop", -27.0, -22.0, trimmed=False, fin=0, fout=0, loop=True, priority=83, jitter=0.0)
def heartbeat(v, r):
    n = N(3.2)
    x = np.zeros(n)
    for i in range(4):
        for at, f, g in ((0.0, 52, 1.0), (0.17, 66, 0.62)):
            m = N(0.4)
            y = norm(sweep(m, glide(m, f * 1.7, f, 0.02)) * decay(m, 0.17, attack=0.006)) + 0.35 * norm(lp(white(m, r), 260) * decay(m, 0.07, attack=0.004))
            put(x, y, 0.02 + 0.8 * i + at * jit(r, 0.02), g * jit(r, 0.05), circ=True)
    breath = paint(white(n - n % 1024, r), lambda f, t: around(f, 900, 0.8), 1024, circ=True)
    e = np.maximum(np.sin(TAU * T(len(breath)) / (len(breath) / SR) * 2), 0) ** 1.5
    x[:len(breath)] += 0.05 * norm(breath) * e
    return x


@sound("heal.done", 1, "flat", -26.0, -20.0, fout=0.12, priority=60, jitter=0.0)
def heal_done(v, r):
    """Warmth coming back: a soft swell with a little sparkle, nothing that rings like a bell."""
    n = N(1.0)
    t = T(n)
    swell = env(n, (0, 0), (0.16, 1), (0.3, 0.8), (1.0, 0), p=1.6)
    x = sum(a * sweep(n, np.full(n, f * m), r.random() * 6) for f, a in ((293.7, 1), (440.0, 0.8), (587.3, 0.6), (740.0, 0.35)) for m in (0.997, 1.003))
    glow = norm(paint(white(n, r), lambda fq, tt: around(fq, 900 + 1500 * np.clip(tt / 0.4, 0, 1), 0.6), 512)) * swell
    return near(norm(x) * swell * (0.85 + 0.15 * np.sin(TAU * 6 * t)) + 0.25 * glow + 0.12 * norm(grains(n, 160 * swell, r, 3000, 9000, (8, 20), 1.0)) * swell, r, 0.25, 0.3)


# ---------------------------------------------------------------- storm and countdown

@sound("storm.warning", 1, "flat", -18.0, -17.0, fin=0.004, fout=0.6, priority=90, jitter=0.0, duck=True)
def storm_warning(v, r):
    """A harbour foghorn over the rooftops: one short, one long."""
    n = N(3.9)
    low = horn(n, 92.5, r, 0.02, 1.1, 0.55, 0.05, 0.10, 0.12) + 0.7 * horn(n, 138.6, r, 0.05, 1.1, 0.6, 0.03, 0.08, 0.1)
    long_ = horn(n, 92.5, r, 1.45, 3.7, 0.55, 0.05, 0.10, 0.16) + 0.7 * horn(n, 138.6, r, 1.48, 3.7, 0.6, 0.03, 0.08, 0.14)
    x = lp(low + long_, 2600, 2)
    gust = paint(white(n, r), lambda f, t: around(f, 500 + 700 * np.sin(np.pi * np.clip(t / 3.9, 0, 1)), 0.9), 1024) * bump(n, 2.0, 1.95)
    return outdoors(x + 0.12 * norm(gust) * np.abs(x).max(), r, 0.55, 2.4, 2.0)


@sound("storm.closing", 1, "flat", -19.0, -17.0, fin=0.02, fout=0.7, priority=88, jitter=0.0, duck=True)
def storm_closing(v, r):
    """The wall of snow starts to move: ground rumble, a rising gust, ice letting go."""
    n = N(3.4)
    e = env(n, (0, 0), (1.5, 0.8), (2.0, 1), (3.4, 0), p=1.4)
    x = 0.8 * norm(paint(white(n, r), lambda f, t: around(f, 260 + 1100 * np.clip(t / 1.9, 0, 1) ** 2, 0.85) + 0.5 * around(f, 90, 0.6), 1024) * e * wander(n, r, 9, 0.6, 1))
    x += 0.35 * norm(paint(white(n, r), lambda f, t: around(f, 740 + 500 * np.clip(t / 2, 0, 1), 0.07) + 0.6 * around(f, 1130 + 600 * np.clip(t / 2, 0, 1), 0.06), 2048) * e)
    for at, g in ((0.0, 1.0), (0.42, 0.7), (1.86, 1.0)):
        put(x, thud(N(1.2), r, 58, 0.42, 3) + 0.4 * thump(N(1.2), 88, 52, 0.03, 0.6, 0.004), at, 0.75 * g)
    for at, reach, g in ((0.55, 0.03, 0.5), (1.1, 0.05, 0.35), (1.9, 0.024, 0.6)):
        put(x, norm(convolve(ice_chirp(N(0.9), r, reach, 9000, 220, 0.5), white(N(0.004), r) * decay(N(0.004), 0.004))[:N(0.9)]), at, 0.22 * g)
    return outdoors(x, r, 0.4, 2.0, 1.6)


@sound("countdown.tick", 1, "flat", -21.0, -18.0, fout=0.05, priority=86, jitter=0.0)
def countdown_tick(v, r):
    n = N(0.4)
    x = mix(n, (clack(n, r, "wood", 760, 0.3, 24, 0.9, 0.5), 0.8), (bell(n, 1174.7, 0.3, 1, 0.5), 0.35), (thud(n, r, 170, 0.05), 0.4))
    return near(x, r, 0.25, 0.25)


@sound("countdown.go", 1, "flat", -15.0, -15.0, fin=0.003, fout=0.5, priority=88, jitter=0.0, duck=True)
def countdown_go(v, r):
    """The arena horn that opens the game: a stack of air horns on an open chord."""
    n = N(1.75)
    x = sum(g * horn(n, f, r, 0.004 * i, 1.5, 0.5, 0.05, 0.06, 0.05) for i, (f, g) in enumerate(((146.8, 1.0), (220.0, 0.9), (293.7, 0.8), (440.0, 0.45))))
    x = norm(x) + 0.35 * thud(n, r, 80, 0.2, 2)
    return outdoors(x, r, 0.45, 2.0, 1.7)


# ---------------------------------------------------------------- interface

@sound("ui.hover", 3, "ui", -40.0, -24.0, fout=0.008, priority=10, jitter=0.03)
def ui_hover(v, r):
    n = N(0.05)
    return mix(n, (body("ice", n, 3100, r, 0.25, 14, 0.05, 0.35), 0.6), (body("wood", n, 1500, r, 0.4, 14, 0.05, 0.4), 0.5))


@sound("ui.click", 2, "ui", -29.0, -20.0, fout=0.015, priority=92, jitter=0.015)
def ui_click(v, r):
    """A puck set down on ice."""
    n = N(0.16)
    return near(mix(n, (body("rubber", n, 330, r, 0.7, 20, 0.05, 2.2), 0.8), (body("wood", n, 720, r, 0.4, 20, 0.05, 0.7), 0.55), (body("ice", n, 2700, r, 0.15, 16, 0.05, 0.6), 0.22)), r, 0.15, 0.08)


@sound("ui.back", 2, "ui", -30.0, -20.0, fout=0.015, priority=92, jitter=0.015)
def ui_back(v, r):
    n = N(0.2)
    return near(mix(n, (body("rubber", n, 250, r, 0.9, 20, 0.05, 2.4), 0.8), (body("wood", n, 520, r, 0.5, 20, 0.05, 0.7), 0.5), (slide_back(n, r), 0.18)), r, 0.15, 0.08)


def slide_back(n, r):
    return norm(band(white(n, r), 1200, 5200) * bump(n, 0.06, 0.055))


@sound("ui.error", 1, "ui", -28.0, -20.0, fout=0.03, priority=93, jitter=0.0)
def ui_error(v, r):
    n = N(0.34)
    x = np.zeros(n)
    for at, f in ((0.0, 233.1), (0.11, 220.0)):
        m = n - N(at)
        put(x, 0.7 * body("rubber", m, f, r, 1.4, 20, 0.04, 3) + 0.35 * sweep(m, np.full(m, f)) * decay(m, 0.12, attack=0.002) + 0.3 * thud(m, r, 150, 0.05), at)
    return x


@sound("ui.confirm", 1, "ui", -25.0, -19.0, fout=0.06, priority=93, jitter=0.0)
def ui_confirm(v, r):
    """Two taps of a stick on the ice and a bright fifth: let's go."""
    n = N(0.75)
    x = 0.7 * clack(n, r, "wood", 640, 0.35, 24, 0.9, 0.6)
    put(x, clack(N(0.4), r, "wood", 700, 0.35, 24, 0.9, 0.6), 0.1, 0.9)
    for at, f in ((0.1, 880.0), (0.17, 1318.5)):
        put(x, bell(N(0.55), f, 0.5, 1, 0.6), at, 0.2)
    return near(x, r, 0.2, 0.2)


@sound("ui.tick", 1, "ui", -36.0, -23.0, fout=0.006, priority=12, jitter=0.02)
def ui_tick(v, r):
    """One notch of a slider."""
    n = N(0.03)
    return body("plastic", n, 1900, r, 0.3, 16, 0.05, 0.8)
