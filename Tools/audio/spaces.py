"""Impulse responses for the engine's reverb: stereo, without the direct sound, neutral in level between 300 and 3000 Hz."""
from dsp import *
from registry import add

SPACES = dict(   # seconds, decay at 500 Hz, pre-delay, early reflections (s, dB, Hz), loss of highs, low cut, high cut
    outdoors=(1.5, 1.15, 0.018, ((0.062, -5, 2600), (0.118, -8, 2000), (0.19, -11, 1600), (0.31, -15, 1200)), 0.75, 160, 3600),
    room=(0.55, 0.42, 0.003, ((0.0062, -4, 7000), (0.0093, -5, 6500), (0.0137, -7, 6000), (0.019, -9, 5000)), 0.35, 140, 8000),
    corridor=(1.3, 1.0, 0.004, ((0.0071, -3, 6500), (0.0142, -5, 6000), (0.021, -7, 5500), (0.046, -8, 4500), (0.083, -11, 4000)), 0.4, 170, 6500),
    hall=(2.3, 1.9, 0.014, ((0.021, -4, 6000), (0.034, -6, 5500), (0.052, -8, 5000), (0.081, -10, 4000)), 0.5, 110, 6000),
    gym=(2.8, 2.4, 0.012, ((0.024, -3, 5500), (0.039, -5, 5000), (0.066, -7, 4500), (0.095, -9, 4000)), 0.45, 120, 5200),
    arena=(3.4, 3.0, 0.017, ((0.021, -3, 7000), (0.043, -5, 6500), (0.071, -6, 6000), (0.112, -9, 5000)), 0.38, 120, 6800),
    tunnel=(3.0, 2.7, 0.006, ((0.011, -3, 5000), (0.023, -4, 4500), (0.047, -6, 4000), (0.094, -8, 3500), (0.14, -10, 3000)), 0.65, 70, 4200))


def space(name):
    def make(v, r):
        s, t60, pre, early, damp, lo, hi = SPACES[name]
        x = room(name, s, t60, r, pre, early, damp, lo, hi)
        if name == "tunnel":   # sound runs along the bore: a flutter between the walls
            n = x.shape[1]
            x *= 1 + 0.35 * np.sin(TAU * 43 * T(n)) * np.exp(-T(n) / 0.5)
        f = np.fft.rfftfreq(fast_len(2 * x.shape[1]), 1 / SR)
        p = np.abs(np.fft.rfft(x, fast_len(2 * x.shape[1]))) ** 2
        return x / np.sqrt(p[:, (f > 300) & (f < 3000)].mean())
    return make


for _s in SPACES:
    add(f"space.{_s}", space(_s), 1, "space", 0.0, raw=True)
