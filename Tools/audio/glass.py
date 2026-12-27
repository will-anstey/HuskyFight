"""Glass that breaks: a window pane, a pane as large as a wall, and the toughened glass of a door that crumbles."""
from dsp import *
from registry import add
from weapons import clack, crackle, jit


def shard(r, f, ring):
    """One piece that falls on something hard: many high notes that do not belong together, soon over, and the click that starts them.
    Few notes that ring on would be a wind chime."""
    k = r.integers(7, 13)
    fs = f * np.cumprod(np.concatenate([[1], r.uniform(1.06, 1.36, k - 1)]))
    n = N(min(ring * 1.4, 0.5) + 0.01)
    x = modes(n, fs, ring * (f / fs) ** 0.5 * r.uniform(0.3, 1.2, k), r.exponential(size=k) ** 0.8, r)
    return norm(contact(norm(x) + 0.9 * norm(hp(white(n, r), 1500) * decay(n, 0.011)), r.uniform(0.03, 0.11))) * (1 - np.exp(-T(n) / 0.00012))


def rain(n, r, count, at, spread, lo, hi, ring, settle):
    """Pieces that reach the floor around a moment, jump a few times and come to rest. Large ones are deep, loud and early."""
    x = np.zeros(n)
    for _ in range(count):
        big = r.random() ** 1.7                                  # 0 a splinter, 1 a plate
        f = hi * (lo / hi) ** big * jit(r, 0.1)
        t = at + spread * (r.standard_normal() - 0.5 * big)
        gain, gap = (0.25 + 0.75 * big) * r.exponential() ** 0.7, r.uniform(0.05, 0.16)
        s = shard(r, f, ring * r.uniform(0.35, 1.2) * (0.5 + 0.5 * big))
        for _ in range(r.integers(1, 5)):
            if 0.03 < t < n / SR - 0.01:
                put(x, s, t, gain)
            t += gap
            gap *= r.uniform(0.55, 0.75)
            gain *= r.uniform(0.35, 0.6)
    for _ in range(int(count * settle)):                         # the last ones slide off the frame
        put(x, shard(r, r.uniform(lo * 2, hi), ring * 0.5), at + 0.4 + r.exponential() * 0.45, 0.12 * r.exponential())
    return norm(x)


def dust(n, r, e, lo=2600, hi=11500):
    """Everything too small to be heard as a piece of its own."""
    return norm(norm(grains(n, 4200 * e, r, lo, hi, (3, 12), 1.5, 40) * np.sqrt(e)) + 0.35 * norm(band(white(n, r), lo, hi) * e))


def broken(kind):
    def make(v, r):
        n, k = N(dict(small=1.9, large=2.9, door=2.0)[kind]), jit(r, 0.06)
        crack = norm(hp(white(n, r), 1800) * decay(n, 0.014)) + 0.7 * norm(sum(body("glass", n, f * k, r, 0.05, 20, 0.09, 0.4, at, 0.7) * a for f, at, a in ((1500, 0, 1), (2300, 0.006, 0.7), (1900, 0.017, 0.6))))
        if kind == "small":
            x = mix(n, (crack, 0.8), (body("glass", n, 420 * k, r, 0.5, 18, 0.07, 0.16), 0.5), (thud(n, r, 190, 0.05, 0.8), 0.4),
                    (crackle(n, r, 1900, 0.055, 2600, 12000, 0.002, 1.8, (4, 14)), 0.5), (rain(n, r, 22, 0.18, 0.09, 2300, 8600, 0.09, 0), 0.42),
                    (rain(n, r, 46, 0.44 * k, 0.13, 1900, 8600, 0.12, 0.3), 0.75), (dust(n, r, 0.45 * bump(n, 0.16, 0.2) + bump(n, 0.46 * k, 0.3)), 0.4))
        elif kind == "large":
            sheet = contact(modes(n, scatter(np.array([96, 151, 233, 318, 447]), r, 0.04) * k, [0.3, 0.26, 0.2, 0.16, 0.12], [1, 0.9, 0.7, 0.5, 0.35], r), 2.0)
            x = mix(n, (crack, 0.75), (norm(sheet), 0.6), (blast(n, 7, r, 260, 0.2), 0.55), (crackle(n, r, 2600, 0.11, 2000, 11000, 0.002, 2.0, (4, 14)), 0.55),
                    (rain(n, r, 34, 0.24, 0.11, 1300, 6800, 0.13, 0.0), 0.5), (rain(n, r, 110, 0.60 * k, 0.19, 900, 8000, 0.17, 0.4), 0.9),
                    (dust(n, r, 0.6 * bump(n, 0.2, 0.26) + bump(n, 0.62 * k, 0.42), 1900, 10500), 0.5), (np.roll(thud(n, r, 120, 0.12, 2.0), N(0.56 * k)), 0.35))
        else:       # toughened: one bang, and then thousands of cubes
            e = env(n, (0, 1), (0.05, 0.5), (0.16, 0.35), (0.4, 0.95), (0.58, 1), (0.85, 0.42), (1.25, 0.1), (1.8, 0), p=1.5)
            hail = dust(n, r, e)
            x = mix(n, (crack, 0.7), (blast(n, 5, r, 420, 0.12), 0.7), (thud(n, r, 130, 0.08, 1.0), 0.45), (hail, 0.55), (rain(n, r, 90, 0.5, 0.2, 2300, 8800, 0.1, 0.35), 0.62), (np.roll(clack(n, r, "metal", 410, 0.8, 26, 0.16), N(0.05)), 0.2))
        return near(drive(x, 1.5), r, 0.2, 0.3)
    return make


add("glass.break.small", broken("small"), 5, "glass", -18.0, -16.0, fout=0.15, priority=70, jitter=0.04)
add("glass.break.large", broken("large"), 4, "glass", -13.5, -14.0, fout=0.2, priority=76, jitter=0.03)
add("glass.break.door", broken("door"), 4, "glass", -15.5, -15.0, fout=0.2, priority=74, jitter=0.03)
