"""Signal toolkit shared by the HuskyFight sound generators. numpy only, 48 kHz, float64, mono (n,) or stereo (2, n).

Filters are exact frequency responses applied by FFT, so nothing needs a sample-by-sample loop. With circ=True the
signal is treated as periodic, which is what makes the ambience loops close perfectly.
"""
import zlib

import numpy as np

SR = 48000
TAU = 2 * np.pi


def rng(name):
    """Repeatable random numbers that depend only on the name of a sound."""
    return np.random.default_rng(zlib.crc32(name.encode()))


def N(seconds):
    return int(round(seconds * SR))


def T(n):
    return np.arange(n) / SR


def db(x):
    return 10.0 ** (np.asarray(x, float) / 20)


def todb(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-9))


def fast_len(n):
    """Smallest 2^a 3^b 5^c at or above n, for quick FFTs."""
    best = 1 << max(0, int(np.ceil(np.log2(max(n, 1)))))
    for k in (3, 5, 9, 15, 25, 27, 45, 75):
        best = min(best, k << max(0, int(np.ceil(np.log2(max(n, 1) / k)))))
    return best


# ---------------------------------------------------------------- envelopes

def env(n, *pts, p=1.0):
    """Straight lines through (seconds, value) points, raised to the power p."""
    xs, ys = zip(*pts)
    return np.interp(T(n), xs, ys) ** p


def edb(n, *pts):
    """Straight lines in decibels through (seconds, dB) points."""
    xs, ys = zip(*pts)
    return db(np.interp(T(n), xs, ys))


def decay(n, t60, start=0.0, attack=0.0):
    """Exponential decay that begins at start; attack is the time constant of a soft onset."""
    t = T(n) - start
    e = np.where(t >= 0, 10 ** (-3 * np.maximum(t, 0) / t60), 0.0)
    return e * (1 - np.exp(-np.maximum(t, 0) / attack)) if attack > 0 else e


def bump(n, center, width, p=2.0):
    """Smooth hump, zero outside center +- width."""
    u = np.clip(np.abs(T(n) - center) / width, 0, 1)
    return np.cos(u * np.pi / 2) ** p


def fade(x, fin=0.0005, fout=0.01):
    """Raised-cosine ends, so that a sound starts and stops at exactly zero."""
    x = np.array(x, float)
    a, b = min(N(fin), x.shape[-1] // 2), min(N(fout), x.shape[-1] // 2)
    if a:
        x[..., :a] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(a) / a)
    if b:
        x[..., -b:] *= 0.5 + 0.5 * np.cos(np.pi * (np.arange(b) + 1) / b)
    return x


def pad(x, n):
    """Zero-pads or cuts to n samples."""
    if x.shape[-1] >= n:
        return x[..., :n]
    return np.concatenate([x, np.zeros(x.shape[:-1] + (n - x.shape[-1],))], -1)


def put(out, x, at, gain=1.0, circ=False):
    """Adds x into out at a time in seconds. With circ the overhang wraps to the start."""
    i = int(round(at * SR))
    n = out.shape[-1]
    if circ:
        i %= n
        while x.shape[-1] > 0:
            k = min(n - i, x.shape[-1])
            out[..., i:i + k] += gain * x[..., :k]
            x, i = x[..., k:], 0
        return out
    if i < 0:
        x, i = x[..., -i:], 0
    k = min(n - i, x.shape[-1])
    if k > 0:
        out[..., i:i + k] += gain * x[..., :k]
    return out


def mix(n, *parts):
    """Sum of (signal, gain) or (signal, gain, start seconds)."""
    out = np.zeros(n)
    for p in parts:
        put(out, p[0], p[2] if len(p) > 2 else 0.0, p[1])
    return out


# ---------------------------------------------------------------- filters

def _z(m):
    return np.exp(-1j * TAU * np.arange(m // 2 + 1) / m)


def biquad(kind, f, q=0.7071, gain=0.0):
    """RBJ cookbook coefficients b, a."""
    w = TAU * min(f, SR * 0.49) / SR
    c, s = np.cos(w), np.sin(w)
    al, A = s / (2 * q), 10 ** (gain / 40)
    if kind == "lp":
        return ((1 - c) / 2, 1 - c, (1 - c) / 2), (1 + al, -2 * c, 1 - al)
    if kind == "hp":
        return ((1 + c) / 2, -(1 + c), (1 + c) / 2), (1 + al, -2 * c, 1 - al)
    if kind == "bp":
        return (al, 0, -al), (1 + al, -2 * c, 1 - al)
    if kind == "notch":
        return (1, -2 * c, 1), (1 + al, -2 * c, 1 - al)
    if kind == "peak":
        return (1 + al * A, -2 * c, 1 - al * A), (1 + al / A, -2 * c, 1 - al / A)
    r = 2 * np.sqrt(A) * al
    if kind == "low":
        return ((A * ((A + 1) - (A - 1) * c + r), 2 * A * ((A - 1) - (A + 1) * c), A * ((A + 1) - (A - 1) * c - r)),
                ((A + 1) + (A - 1) * c + r, -2 * ((A - 1) + (A + 1) * c), (A + 1) + (A - 1) * c - r))
    if kind == "high":
        return ((A * ((A + 1) + (A - 1) * c + r), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - r)),
                ((A + 1) - (A - 1) * c + r, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - r))
    raise ValueError(kind)


def response(coefs, m):
    z = _z(m)
    h = np.ones(len(z), complex)
    for b, a in coefs:
        h *= (b[0] + b[1] * z + b[2] * z * z) / (a[0] + a[1] * z + a[2] * z * z)
    return h


def apply(x, coefs, circ=False, tail=0.2):
    n = x.shape[-1]
    m = n if circ else fast_len(n + N(tail))
    return np.fft.irfft(np.fft.rfft(x, m) * response(coefs, m), m)[..., :n]


def _butter(kind, f, order):
    if order == 1:
        k = np.tan(np.pi * min(f, SR * 0.49) / SR)
        b = (k, k, 0) if kind == "lp" else (1, -1, 0)
        return [(b, (k + 1, k - 1, 0))]
    return [biquad(kind, f, 1 / (2 * np.cos(np.pi * (2 * i + 1) / (2 * order)))) for i in range(order // 2)]


def lp(x, f, order=2, **k):
    return apply(x, _butter("lp", f, order), **k)


def hp(x, f, order=2, **k):
    return apply(x, _butter("hp", f, order), **k)


def bp(x, f, q=1.0, **k):
    return apply(x, [biquad("bp", f, q)], **k)


def band(x, lo, hi, order=2, **k):
    return apply(x, _butter("hp", lo, order) + _butter("lp", hi, order), **k)


def eq(x, *bands, **k):
    """bands are (kind, f, q, dB) with kind peak, low or high."""
    return apply(x, [biquad(b[0], b[1], b[2], b[3]) for b in bands], **k)


def convolve(x, h):
    """Linear convolution. x and h may each be mono or stereo."""
    n = x.shape[-1] + h.shape[-1] - 1
    m = fast_len(n)
    return np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(h, m), m)[..., :n]


def paint(x, gain, win=1024, circ=False):
    """Time-varying zero-phase filter: the short-time spectrum of x times gain(f, t).

    f arrives as a column in Hz and t as a row in seconds. Good for noise; keep win short for fast changes."""
    hop = win // 4
    n = x.shape[-1]
    w = np.sqrt(0.5 - 0.5 * np.cos(TAU * (np.arange(win) + 0.5) / win))
    if circ:
        assert n % win == 0, "loop length must be a multiple of the window"
        starts = np.arange(0, n, hop)
        idx = (starts[:, None] + np.arange(win)) % n
        fr = x[idx] * w
        t = (starts + win / 2) / SR % (n / SR)
    else:
        y = np.concatenate([np.zeros(win), x, np.zeros(2 * win)])
        starts = np.arange(0, n + win, hop)
        idx = starts[:, None] + np.arange(win)
        fr = y[idx] * w
        t = (starts - win / 2) / SR
    f = np.fft.rfftfreq(win, 1 / SR)
    g = np.broadcast_to(gain(f[:, None], np.maximum(t, 0)[None, :]), (len(f), len(t))).T
    fr = np.fft.irfft(np.fft.rfft(fr, axis=1) * g, win, axis=1) * w
    out = np.zeros(n if circ else len(y))
    for k in range(4):   # frames k, k+4, ... do not overlap
        out[idx[k::4].reshape(-1)] += fr[k::4].reshape(-1)
    out *= 0.5
    return out if circ else out[win:win + n]


def around(f, f0, width=1.0, floor=0.0):
    """Gain shaped like a bell on a log-frequency axis. width is in octaves."""
    return np.maximum(np.exp(-0.5 * (np.log2(np.maximum(f, 1) / f0) / width) ** 2), floor)


def below(f, fc, slope=12):
    """Low-pass gain with a slope in dB per octave."""
    return 1 / np.sqrt(1 + (np.maximum(f, 1) / fc) ** (slope / 3.01))


def above(f, fc, slope=12):
    return 1 / np.sqrt(1 + (fc / np.maximum(f, 1)) ** (slope / 3.01))


# ---------------------------------------------------------------- sources

def white(n, r):
    return r.standard_normal(n)


def noise(n, r, *curve):
    """Noise whose spectrum follows (Hz, dB) points on a log-frequency axis. Periodic in n, unit RMS."""
    f = np.fft.rfftfreq(n, 1 / SR)
    m = np.zeros(len(f)) if not curve else np.interp(
        np.log2(np.maximum(f, 1)), np.log2([c[0] for c in curve]), [c[1] for c in curve])
    s = np.exp(1j * TAU * r.random(len(f))) * np.sqrt(r.exponential(size=len(f))) * db(m)
    s[0] = 0
    x = np.fft.irfft(s, n)
    return x / np.sqrt(np.mean(x * x) + 1e-30)


def wander(n, r, rate, lo=0.0, hi=1.0, p=1.0):
    """Slow periodic random curve between lo and hi. rate is roughly its fastest change in Hz."""
    k = max(2, int(rate * n / SR))
    s = np.zeros(n // 2 + 1, complex)
    s[1:k + 1] = r.standard_normal(k) + 1j * r.standard_normal(k)
    s[1:k + 1] *= 1 / np.sqrt(np.arange(1, k + 1))
    x = np.fft.irfft(s, n)
    x = (x - x.min()) / (x.max() - x.min())
    return lo + (hi - lo) * x ** p


def sweep(n, f, phase=0.0):
    """Sine that follows a frequency curve."""
    f = np.broadcast_to(f, (n,)).astype(float)
    return np.sin(TAU * np.cumsum(f) / SR + phase)


def glide(n, f0, f1, tau):
    """Frequency curve that falls or rises from f0 towards f1 with a time constant."""
    return f1 + (f0 - f1) * np.exp(-T(n) / tau)


def thump(n, f0, f1, tau, t60, attack=0.0008):
    """Pressure pulse with weight: a sine that settles from f0 to f1 while it dies away."""
    return sweep(n, glide(n, f0, f1, tau)) * decay(n, t60, attack=attack)


def modes(n, f, t60, a, r=None, start=0.0):
    """Struck object: damped partials. With r the phases are random, otherwise every partial starts at zero."""
    f, t60, a = np.broadcast_arrays(np.atleast_1d(np.asarray(f, float)), t60, a)
    i0 = N(start)
    t = T(max(n - i0, 0))
    y = np.zeros(n)
    for fi, d, ai in zip(f, t60, a):
        if fi < SR * 0.46 and ai:
            k = min(len(t), int(d * 1.6 * SR) + 64)
            ph = r.random() * TAU if r is not None else 0.0
            y[i0:i0 + k] += ai * 10 ** (-3 * t[:k] / d) * np.sin(TAU * fi * t[:k] + ph)
    return y


def contact(x, ms):
    """Softens an ideal strike to a contact that lasts ms milliseconds: longer is a softer, duller hit."""
    k = max(2, int(ms * SR / 1000))
    h = 0.5 - 0.5 * np.cos(TAU * (np.arange(k) + 0.5) / k)
    return convolve(x, h / h.sum())[:x.shape[-1]]


def scatter(f, r, amount):
    """Detunes a set of partials so that no two objects are the same."""
    f = np.asarray(f, float)
    return f * (1 + amount * r.standard_normal(f.shape))


# Quality factor, tilt of the partials in dB per octave, share of plain contact noise, longest decay in seconds.
MATERIAL = dict(wood=(34, -4.5, 0.45, 0.22), metal=(95, -2.5, 0.3, 1.4), glass=(210, -1.0, 0.25, 0.9), ice=(60, -1.0, 0.5, 0.25),
                plastic=(13, -3.5, 0.5, 0.08), stone=(20, -3.5, 0.6, 0.08), rubber=(5, -7.0, 0.2, 0.12))


def material(name, f0, r, count=28, spread=0.05):
    """Partials, decay times and strengths of a struck body. Partials crowd together irregularly up to 11 kHz, and each
    rings for about the same number of cycles, which is what separates a clack from a beep."""
    q, tilt, _, longest = MATERIAL[name]
    k = np.arange(1, count + 1)
    f = f0 * k ** max(0.6, np.log(11000 / f0) / np.log(count)) * (1 + spread * r.standard_normal(count))
    f = np.maximum(f, f0 * 0.8)
    t = np.minimum(2.2 * q * r.uniform(0.6, 1.4, count) / f, longest) / (1 + (1.5 * f0 / f) ** 2)   # mounting damps the lowest
    a = (f / f0) ** (tilt / 6.02) * r.exponential(size=count) ** 0.7
    return f, t, a


def body(name, n, f0, r, ms=0.6, count=28, spread=0.05, t=1.0, start=0.0, rough=0.5):
    """A struck body, unit peak. The strike is a cluster of micro-impacts rather than one ideal impulse; rough sets how
    strong the later ones are, ms how long the contact lasts and t scales the ringing."""
    f, d, a = material(name, f0, r, count, spread)
    m = N(0.005)
    hit = rough * 0.35 * white(m, r) * decay(m, 0.006)
    hit[0] = 1
    x = norm(convolve(modes(n, f, d * t, a, r), hit)[:n])
    snap = band(white(n, r), max(300, f0 * 0.8), 13000) * decay(n, 0.007 + 0.004 * t)
    x = contact(x + MATERIAL[name][2] * norm(snap), ms)
    x = np.concatenate([np.zeros(N(start)), x])[:n]
    return x / (np.abs(x).max() + 1e-12)


def blast(n, ms, r=None, noise_hz=0.0, t60=0.15):
    """Pressure pulse of escaping air (Friedlander shape): one push and one pull, no ringing. With noise_hz the pulse
    is followed by turbulence below that frequency."""
    t = T(n) / (ms / 1000)
    x = (1 - t) * np.exp(-1.1 * t) * (1 - np.exp(-t * 14))
    if noise_hz:
        w = lp(white(n, r), noise_hz, 2) * decay(n, t60, attack=ms / 2500)
        x = x + 0.75 * w / (np.abs(w).max() + 1e-12)
    return x / np.abs(x).max()


def grains(n, rate, r, lo, hi, q=(2, 7), heavy=1.5, bank=28, circ=False):
    """Cloud of tiny impacts through small resonators: ice, grit, leaves, snow. rate is events per second,
    a number or a curve. A larger heavy makes a few grains stand out from the rest. Unit RMS where it is busiest."""
    rate = np.broadcast_to(np.asarray(rate, float), (n,))
    at = np.nonzero(r.random(n) < rate / SR)[0]
    if not len(at):
        return np.zeros(n)
    amp = r.exponential(size=len(at)) ** heavy * r.choice([-1.0, 1.0], len(at))
    which = r.integers(bank, size=len(at))
    fb = lo * (hi / lo) ** ((np.arange(bank) + r.random(bank)) / bank)
    qb = r.uniform(q[0], q[1], bank)
    m = n if circ else fast_len(n + N(0.05))
    s = np.zeros(m // 2 + 1, complex)
    for b in range(bank):
        tr = np.zeros(m)
        k = which == b
        np.add.at(tr, at[k], amp[k])
        li = min(m, int(2.3 * qb[b] / (np.pi * fb[b]) * SR * 3) + 8)
        t = np.arange(li) / SR
        h = np.exp(-np.pi * fb[b] / qb[b] * t) * np.sin(TAU * fb[b] * t)
        s += np.fft.rfft(tr) * np.fft.rfft(h, m) * (fb[b] / lo) ** 0.25
    x = np.fft.irfft(s, m)[:n]
    w = max(1, min(n, N(0.02)))
    busy = np.sqrt(np.convolve(x * x, np.ones(w) / w, "same").max())
    return x / (busy + 1e-12)


def bubbles(n, rate, r, lo, hi, t60=(0.01, 0.05), rise=6.0, heavy=1.0, circ=False):
    """Water and slush: Minnaert bubbles whose pitch rises as they close."""
    rate = np.broadcast_to(np.asarray(rate, float), (n,))
    out = np.zeros(n)
    for i in np.nonzero(r.random(n) < rate / SR)[0]:
        f = lo * (hi / lo) ** r.random()
        d = r.uniform(*t60) * (lo / f) ** 0.35
        t = T(int(d * SR * 1.3) + 32)
        b = np.sin(TAU * f * (t + rise * t * t)) * 10 ** (-3 * t / d) * (1 - np.exp(-t / 0.0006))
        put(out, b, i / SR, r.exponential() ** heavy, circ=circ)
    return out / (np.abs(out).max() + 1e-12)


def blob(f0, f1, seconds, r, rough=0.3, attack=0.25):
    """One wet lump: a soft-edged bit of narrow noise whose pitch slides as the cavity in it closes."""
    n = N(seconds)
    j = lp(white(n, r), 900, 2, tail=0.02)
    f = np.geomspace(f0, f1, n) * (1 + rough * j / (np.abs(j).max() + 1e-9) * 2)
    e = env(n, (0, 0), (seconds * attack, 1), (seconds, 0), p=1.6)
    return sweep(n, np.maximum(f, 40), r.random() * 6) * e


def blobs(n, rate, r, lo, hi, long=(0.012, 0.05), rise=(1.2, 2.2), rough=0.3, heavy=1.0, circ=False):
    """Slush, mud and thick drinks: many wet lumps. rate is events per second, a number or a curve."""
    rate = np.broadcast_to(np.asarray(rate, float), (n,))
    out = np.zeros(n)
    for i in np.nonzero(r.random(n) < rate / SR)[0]:
        f = lo * (hi / lo) ** r.random()
        put(out, blob(f, f * r.uniform(*rise), r.uniform(*long) * (lo / f) ** 0.3, r, rough), i / SR, r.exponential() ** heavy, circ=circ)
    return out / (np.abs(out).max() + 1e-12)


def ice_chirp(n, r, reach=0.03, top=9000.0, bottom=260.0, t60=0.35, start=0.0):
    """The falling 'pyew' of a frozen lake. High bending waves outrun low ones through a sheet of ice, so a crack that
    travelled some way arrives as a chirp. reach is the arrival time of the top frequency in seconds."""
    i0 = N(start)
    t = T(max(n - i0, 1)) + reach
    f = np.maximum(top * (reach / t) ** 2, bottom)
    y = np.sin(TAU * np.cumsum(f) / SR + r.random() * TAU) * 10 ** (-3 * (t - reach) / t60) * (f / top) ** 0.12
    out = np.zeros(n)
    out[i0:i0 + len(y)] = y[:n - i0]
    return out


def whoosh(n, r, center, peak_hz, width=0.32, octaves=0.9, low_hz=None, win=512):
    """Air pushed aside by something fast: a band of noise whose pitch and level follow the speed."""
    low_hz = low_hz or peak_hz * 0.35
    b = lambda t: np.exp(-0.5 * ((t - center) / (width / 2.4)) ** 2)
    x = paint(white(n, r), lambda f, t: around(f, low_hz + (peak_hz - low_hz) * b(t), octaves) * b(t) ** 1.4, win)
    return x / (np.abs(x).max() + 1e-12)


def drive(x, amount):
    """Gentle saturation that keeps the peak at one."""
    p = np.abs(x).max() + 1e-12
    return np.tanh(amount * x / p) / np.tanh(amount)


def norm(x, peak=1.0):
    return x * (peak / (np.abs(x).max() + 1e-12))


def varispeed(x, ratio):
    """Plays x at a speed that may vary from sample to sample."""
    pos = np.cumsum(np.broadcast_to(ratio, (x.shape[-1],))) - 1
    pos = pos[pos < x.shape[-1] - 1]
    return np.interp(pos, np.arange(x.shape[-1]), x)


def resample(x, src, dst=SR):
    """Band-limited conversion between sample rates by FFT."""
    if src == dst:
        return x
    g = np.gcd(int(src), int(dst))
    up, down = int(dst) // g, int(src) // g
    n = x.shape[-1]
    m = int(np.ceil(n / down)) * down
    m2 = m * up // down
    s = np.fft.rfft(x, m)
    k = min(m // 2 + 1, m2 // 2 + 1)
    s2 = np.zeros(x.shape[:-1] + (m2 // 2 + 1,), complex)
    s2[..., :k] = s[..., :k]
    return np.fft.irfft(s2, m2) * (m2 / m)


def ticks(n, rate, r, jitter=0.3):
    """Train of single-sample pulses whose spacing follows a rate curve but is never quite even."""
    rate = np.broadcast_to(np.asarray(rate, float), (n,))
    out = np.zeros(n)
    i = 0.0
    while i < n:
        f = rate[int(i)]
        if f > 1:
            out[int(i)] = r.uniform(0.4, 1.0)
        i += SR / max(f, 60.0) * max(0.25, 1 + jitter * r.standard_normal())
    return out


# ---------------------------------------------------------------- space

def room(name, seconds, t60, r, predelay=0.0, early=(), hi_damp=0.35, lo=120, hi=9000, level=1.0, stereo=True):
    """Impulse response: a few early reflections and a diffuse tail that loses its highs first.

    t60 is the decay time at 500 Hz. early is a list of (seconds, dB, cutoff Hz)."""
    n = N(seconds)
    ch = 2 if stereo else 1
    out = np.zeros((ch, n))
    for c in range(ch):
        x = white(n, r)

        def g(f, t):
            d = t60 / (1 + hi_damp * np.maximum(np.log2(np.maximum(f, 30) / 500), 0) ** 1.3)
            return 10 ** (-3 * t / d) * above(f, lo) * below(f, hi)
        x = paint(x, g, 512) * (1 - np.exp(-T(n) / 0.006))
        out[c] = np.roll(x, N(predelay))
        out[c, :N(predelay)] = 0
        for at, lev, cut in early:
            j = N(max(0.0005, at * (1 + (0.035 if c else -0.035) + 0.01 * r.standard_normal())))
            tap = np.zeros(N(0.02))
            tap[2] = 1
            tap = lp(tap, cut, 2)
            put(out[c], tap / (np.abs(tap).max() + 1e-12), j / SR, db(lev) * r.choice([-1, 1]) * np.sqrt(np.mean(out[c] ** 2)) * 40)
    out *= level / np.sqrt((out ** 2).sum(-1).mean())
    out = fade(out, 0, seconds * 0.2)
    return out if stereo else out[0]


def near(x, r, wet=0.22, t60=0.13, cut=7000):
    """What a microphone at arm's length hears: the sound plus a few centimetres to metres of surroundings."""
    n = N(t60 * 1.1)
    ir = band(white(n, r), 220, cut) * decay(n, t60)
    ir[:N(0.0015)] = 0
    ir *= 1 + 5 * (r.random(n) < 14 / n * np.exp(-3 * np.arange(n) / n) * 3)   # a few distinct reflections
    ir /= np.sqrt((ir ** 2).sum())
    return pad(x, x.shape[-1] + n) + wet * pad(convolve(x, ir), x.shape[-1] + n)


def thud(n, r, f=160, t60=0.07, soft=1.6):
    """Something heavy and damped meeting something soft: low noise with a push, no ringing tone."""
    x = lp(white(n, r), f * 1.6, 2) * decay(n, t60, attack=soft / 2500)
    return norm(0.8 * norm(x) + blast(n, 480 / f, None) * 0.9)


# ---------------------------------------------------------------- measuring and mastering

_K = [((1.53512485958697, -2.69169618940638, 1.19839281085285), (1.0, -1.69065929318241, 0.73248077421585)),
      ((1.0, -2.0, 1.0), (1.0, -1.99004745483398, 0.99007225036621))]


def kweight(x, circ=False):
    """ITU-R BS.1770 weighting."""
    return apply(x, _K, circ=circ, tail=0.3)


def loudness(x, window=0.125):
    """Loudest stretch of the sound in LUFS, averaged over a window like a sound level meter set to Fast."""
    y = np.atleast_2d(kweight(np.atleast_2d(pad(x, max(x.shape[-1], N(window))))))
    c = np.concatenate([[0.0], np.cumsum((y ** 2).sum(0))])
    w = N(window)
    return -0.691 + 10 * np.log10(max((c[w:] - c[:-w]).max() / w, 1e-12))


def integrated(x):
    """Gated programme loudness in LUFS (BS.1770-4)."""
    y = np.atleast_2d(kweight(np.atleast_2d(x)))
    w, h = N(0.4), N(0.1)
    c = np.concatenate([[0.0], np.cumsum((y ** 2).sum(0))])
    s = np.arange(0, max(len(c) - 1 - w, 0) + 1, h)
    p = (c[np.minimum(s + w, len(c) - 1)] - c[s]) / w
    p = p[p > 10 ** ((-70 + 0.691) / 10)]
    if not len(p):
        return -120.0
    p = p[p > p.mean() * 0.1]
    return -0.691 + 10 * np.log10(p.mean())


def true_peak(x):
    """Peak between the samples, from four times oversampling."""
    n = x.shape[-1]
    m = fast_len(n + 64)
    s = np.fft.rfft(x, m)
    y = np.fft.irfft(np.concatenate([s, np.zeros(s.shape[:-1] + (4 * m // 2 + 1 - s.shape[-1],))], -1), 4 * m) * 4
    return np.abs(y).max()


def limit(x, ceiling=0.89, look=0.0015, release=130.0, circ=False):
    """Look-ahead limiter that cannot overshoot. release is in dB per second."""
    a = np.abs(x) if x.ndim == 1 else np.abs(x).max(0)
    if a.max() <= ceiling:
        return x
    w = N(look)
    k = min(len(a), SR // 2) if circ else w
    a = np.concatenate([a[-k:], a, a[:k]]) if circ else np.concatenate([np.zeros(k), a, np.zeros(k)])
    g = np.minimum(0, todb(ceiling) - todb(a))
    ramp = np.arange(len(g)) * release / SR
    g = np.minimum(0, np.minimum.accumulate(g - ramp) + ramp)   # recovers in a straight line in dB
    s = 1
    while s < w:                                                # lowest gain needed within the next w samples
        d = min(s, w - s)
        g = np.minimum(g, np.concatenate([g[d:], np.zeros(d)]))
        s += d
    h = np.hanning(w + 2)[1:-1]
    g = np.convolve(np.concatenate([np.full(w - 1, g[0]), g]), h / h.sum(), "valid")
    return x * db(g[k:len(g) - k])


def trim(x, floor=-62.0, lead=0.0006):
    """Cuts silence before the onset and after the tail."""
    a = np.abs(x) if x.ndim == 1 else np.abs(x).max(0)
    w = N(0.004)
    e = np.sqrt(np.convolve(a * a, np.ones(w) / w, "same"))
    k = np.nonzero(e > e.max() * db(floor))[0]
    if not len(k):
        return x
    on = np.nonzero(a > a.max() * db(-46))[0]
    return x[..., max(0, on[0] - N(lead)):min(x.shape[-1], k[-1] + w)]


def master(x, lufs=-16.0, peak=-1.0, squeeze=4.0, fin=0.0005, fout=0.012, cut=22.0, trimmed=True, window=0.125):
    """Finishes a one-shot: no DC, no silence, clean ends, a common loudness. Peaks may be limited by up to
    squeeze dB to get there; a sound that would need more stays quieter instead of being crushed."""
    x = hp(np.asarray(x, float), cut, 2, tail=0.4)
    if trimmed:
        x = trim(x)
    x = fade(x, fin, fout)
    x = x * db(lufs - loudness(x, window))
    over = todb(np.abs(x).max()) - peak
    if over > squeeze:
        x = x * db(squeeze - over)
    x = limit(x, db(peak - 0.2))
    tp = todb(true_peak(x))
    return x * db(min(0, peak - tp)) if tp > peak else x
