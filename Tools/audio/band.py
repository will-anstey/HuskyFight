"""The band that plays music.py: samplers for the CC0 recordings in samples.json, a drumline, and a few synthesised
instruments (arena organ, pads, ice bells, bass). A Song is a set of stereo stems; in a loop every note, echo and
reverb tail that runs past the end comes back in at the start, so the loop has no seam to hide.
"""
import functools
import os
import pathlib
import re

from dsp import *
from sheet import read_wav

FOLDER = pathlib.Path(os.environ.get("HF_SAMPLES", "samples"))   # where fetch_samples.py put the recordings
PC = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)

FILES = {   # articulation: file name pattern
    "trumpet.sus": r"Brass__Trumpet__sus__", "trumpet.stac": r"Brass__Trumpet__stac__",
    "horn.sus": r"Brass__F Horn__sus__.*(_v3_|(D4|F4)_v1_)", "horn.soft": r"Brass__F Horn__sus__.*(_v2_|(D4|F4)_v1_)",
    "horn.stac": r"Brass__F Horn__stac__", "trombone.sus": r"Brass__Tenor Trombone__sus__",
    "trombone.stac": r"Brass__Tenor Trombone__stac__", "tuba.sus": r"Brass__Tuba__sus__", "tuba.stac": r"Brass__Tuba__stac__",
    "cello.spic": r"Strings__Cello Section__spic__", "viola.spic": r"Strings__Viola Section__spic__",
    "violin.spic": r"Strings__Violin Section__Spic__", "violin.trem": r"Strings__Violin Section__Trem__",
    "cello.trem": r"Strings__Cello Section__trem__", "violin.sus": r"Strings__Violin Section__susVib__",
    "cello.sus": r"Strings__Cello Section__susvib__", "glock.sus": r".*Glockenspiel__glock_medium", "glock.loud": r".*Glockenspiel__glock_loud",
    "timpani.sus": r".*Timpani 1__Hit__.*_v4_", "timpani.soft": r".*Timpani 1__Hit__.*_v3_", "timpani.roll": r".*Timpani 1__Roll__"}
TIMPANI = {"hit": {1: 42.0, 2: 46.83, 3: 49.53, 4: 52.4, 5: 54.6}, "roll": {2: 47.6, 4: 52.4}}   # measured pitch of each drum
TUNING = {"glock": 0.12}   # the recorded glockenspiel is 12 cents sharp

# players of a section: (which of the nearest recordings, pan, delay in ms, cents)
PLAYERS = {"trumpet": [(0, -0.28, 0, 3), (1, 0.04, 9, -5), (2, 0.34, 14, 6)],
           "horn": [(0, -0.5, 3, 0), (1, -0.3, 13, 6), (2, -0.62, 9, -6)],
           "trombone": [(0, 0.36, 2, 0), (1, 0.54, 11, -5)], "tuba": [(0, 0.12, 0, 0)],
           "violin": [(0, -0.4, 0, 0), (1, -0.12, 9, 7)], "viola": [(0, 0.12, 2, 0)], "cello": [(0, 0.4, 0, 0), (1, 0.18, 6, -4)],
           "glock": [(0, 0.22, 0, 0)], "timpani": [(0, -0.1, 0, 0)]}


def pitch(name):
    """'F#4' -> 66, with C4 as middle C."""
    m, i = PC[name[0]], 1
    while name[i] in "#b":
        m += 1 if name[i] == "#" else -1
        i += 1
    return m + 12 * (int(name[i:]) + 1)


def hz(midi):
    return 440.0 * 2 ** ((np.asarray(midi, float) - 69) / 12)


def score(text):
    """'D4:1.5 A4> r:2 F3+C4:.5' -> [(beat, beats, [midi], accent)]. The length is one beat unless given; > is louder,
    - softer; | and spaces only help the eye."""
    out, at = [], 0.0
    for w in text.replace("|", " ").split():
        name, _, d = w.partition(":")
        d = float(d) if d else 1.0
        acc = name.count(">") - name.count("-")
        name = name.replace(">", "").replace("-", "")
        if name != "r":
            out.append((at, d, [pitch(p) for p in name.split("+")], acc))
        at += d
    return out


def shift(notes, semitones=0, beats=0.0):
    return [(a + beats, d, [m + semitones for m in ms], acc) for a, d, ms, acc in notes]


# ---------------------------------------------------------------- recordings

@functools.lru_cache(None)
def files():
    return sorted(p for p in FOLDER.glob("*/*.wav"))


@functools.lru_cache(None)
def recording(path, seconds=9.0, ref=-20.0):
    """Stereo at 48 kHz, starting one millisecond before the note, brought to one loudness."""
    x, sr = read_wav(str(path))
    x = np.atleast_2d(x)
    x = x if len(x) == 2 else np.repeat(x, 2, 0)
    a = np.abs(x).max(0)
    on = max(0, int(np.nonzero(a > a.max() * 0.05)[0][0] - 0.001 * sr))
    x = resample(x[:, on:on + int(seconds * sr)], sr)
    x = fade(hp(x, 24), 0.0006, 0.05)
    return x * db(ref - loudness(x[:, :N(0.7)]))


@functools.lru_cache(None)
def zones(inst):
    """[(midi of the recording, path)] of one articulation."""
    out = []
    for p in files():
        if re.match(FILES[inst], p.name):
            if "Timpani" in p.name:
                k = int(re.search(r"__Timpani(\d)_", p.name)[1])
                out.append((TIMPANI["roll" if "Roll" in p.name else "hit"][k], p))
            else:
                g = re.search(r"_([A-G]#?)(-?\d)_", p.name)
                out.append((PC[g[1][0]] + (g[1][1:] == "#") + 12 * (int(g[2]) + 2) + TUNING.get(inst.split(".")[0], 0), p))
    assert out, f"no recordings for {inst} in {FOLDER}: run fetch_samples.py and set HF_SAMPLES"
    return out


def tone(inst, midi, seconds, which=0, cents=0.0, release=0.09, bright=None, start=0.0):
    """One note of a recorded instrument, moved to the exact pitch. bright is a low-pass in Hz for softer playing."""
    z = sorted(zones(inst), key=lambda z: (abs(z[0] - midi), str(z[1])))
    m0, p = z[min(which, len(z) - 1)]
    ratio = 2 ** ((midi - m0 + cents / 100) / 12)
    x = recording(p)[:, N(start):]
    need = int((seconds + release) * SR * ratio) + 256
    x = x[:, :need]
    m2 = fast_len(int(x.shape[1] / ratio) + 256)
    m = int(round(m2 * ratio))
    s = np.fft.rfft(pad(x, m), m)
    k = min(len(s[0]), m2 // 2 + 1)
    if bright:
        s = s * below(np.arange(s.shape[1]) * SR / m / ratio, bright, 9)
    s2 = np.zeros((2, m2 // 2 + 1), complex)
    s2[:, :k] = s[:, :k]
    y = np.fft.irfft(s2, m2) * (m2 / m)
    n = min(int((seconds + release) * SR), int(x.shape[1] / ratio))
    return fade(y[:, :n], 0.0004 if start == 0 else 0.02, min(release, n / SR * 0.5))


# ---------------------------------------------------------------- drums and other struck things

V1, HIT = "VSCO 1 Percussion__drums__", {}
for _k, _p in dict(snareX=r"snare__drum3_marching__snare3_(rimshot_ff|fff|rimshot_f)_", snare=r"snare__drum3_marching__snare3_f_",
                   tap=r"snare__drum3_marching__snare3_(mp|p)_", ghost=r"snare__drum3_marching__snare3_(pp|ppp)_[12]", click=r"snare__drum3_marching__snare3_click",
                   high=r"tenor__tenor_higher__tenorH_(ff|fff)_", highsoft=r"tenor__tenor_higher__tenorH_(mf|f)_",
                   low=r"tenor__tenor_lower__tenor_(ff|fff)_", lowsoft=r"tenor__tenor_lower__tenor_(mf|f)_").items():
    HIT[_k] = re.escape(V1) + _p
HIT |= dict(bass=r".*Bass Drum 1__BDrumNew_hit_v[57]", basssoft=r".*Bass Drum 1__BDrumNew_hit_v[23]", crash=r".*crash1_ff", crashsoft=r".*crash1_mf",
            choke=r".*crash1_short", swell2=r".*susCymb1_cresc_2s", swell4=r".*susCymb1_cresc_4s", ride=r".*susCymb1_hit_stick", splash=r".*susCymb1_hit_f1",
            clap=r".*Claps__Clap", solo=r".*Claps__SoloClap_vl[34]", sleigh=r".*Sleighbells_Hit", roll=r".*rollSN_v4", rollhard=r".*rollSN_v5")


@functools.lru_cache(None)
def takes(kind):
    out = [p for p in files() if re.match(HIT[kind], p.name)]
    assert out, kind
    return out


@functools.lru_cache(4096)
def struck(kind, take, cents, seconds):
    """A drum stroke, tuned by varying the speed in steps so that results can be reused."""
    p = takes(kind)[take % len(takes(kind))]
    x = recording(p, max(1.0, seconds * 1.6))
    r = 2 ** (cents / 1200)
    at = np.arange(int(min(x.shape[1] / r, SR * seconds))) * r
    return fade(np.stack([np.interp(at, np.arange(x.shape[1]), c) for c in x]), 0.0003, min(0.3, seconds * 0.4))


def placed(x, pan, width=0.5):
    """Puts a mono or stereo sound at pan -1..1; width is how much of its own stereo image it keeps."""
    x = np.atleast_2d(x)
    m = x.mean(0)
    s = (x[0] - x[-1]) * 0.5 * width
    a = (pan + 1) * np.pi / 4
    return np.stack([m * np.cos(a) * 1.414 + s, m * np.sin(a) * 1.414 - s])


# ---------------------------------------------------------------- synthesised instruments

DRAWBARS = np.array([0.5, 1.5, 1, 2, 3, 4, 5, 6, 8])


def organ_note(midi, seconds, r, stops="888600004", click=0.05, percussion=0.5):
    """Tone-wheel organ: nine sine drawbars, a key click and a short percussive second harmonic."""
    n = N(seconds + 0.03)
    t = T(n)
    f = hz(midi)
    x = np.zeros(n)
    for k, s in zip(DRAWBARS, stops):
        if s != "0" and f * k < 9000:
            x += db(3 * (int(s) - 8)) * np.sin(TAU * f * k * t + r.random() * TAU)
    x += percussion * np.sin(TAU * f * 2 * t) * np.exp(-t / 0.11)
    x += click * hp(white(n, r), 1800, tail=0.01) * np.exp(-t / 0.0025) * 6
    return x * np.clip(t / 0.004, 0, 1) * np.clip((seconds + 0.02 - t) / 0.02, 0, 1)


def rotary(x, turns, depth=1.0):
    """Rotating speaker over a whole loop; turns is the number of revolutions, so that it closes."""
    n = len(x)
    hi = hp(x, 800, 2, circ=True)
    lo = x - hi
    ph = TAU * turns * np.arange(n) / n
    out = []
    for side in (0.0, 1.9):
        d = 0.00034 * SR * depth * (1 + np.sin(ph + side))
        w = np.interp((np.arange(n) - d) % n, np.arange(n + 1), np.append(hi, hi[0])) * (1 + 0.42 * depth * np.cos(ph + side))
        out.append(w + lo * (1 + 0.14 * depth * np.cos(ph * 0.75 + side) if turns % 4 == 0 else 1))
    return np.stack(out)


def ice(f, seconds=1.6, bright=1.0, r=None):
    """Icicle bell: a few glassy partials, slightly stretched, with a tick of contact at the front."""
    n = N(seconds)
    x = modes(n, np.array([1, 2.004, 2.93, 4.07, 5.6, 7.9]) * f, seconds * 0.8 * np.array([1, 0.7, 0.5, 0.33, 0.2, 0.12]),
              np.array([1, 0.35, 0.25, 0.22 * bright, 0.16 * bright, 0.1 * bright]))
    if r is not None:
        x += 0.18 * band(white(n, r), 4000, 13000) * np.exp(-T(n) / 0.004)
    return fade(x, 0.0008, 0.1)


def bass_note(midi, seconds, r, bite=1.0, soft=0.0):
    """Synth bass: a sub sine with harmonics that close down after the attack. soft makes it swell in and out for so long."""
    n = N(seconds + 0.06 + soft)
    t = T(n)
    f = hz(midi)
    x = np.sin(TAU * f * t)
    for k in range(2, 14):
        if f * k < 2600:
            x += 0.75 / k * np.exp(-t * k * 1.1) * bite * np.sin(TAU * f * k * t + 0.3 * k) * (1 if k % 2 else 0.7)
    return x * np.clip(t / (0.004 + soft), 0, 1) * np.clip((seconds + 0.05 + soft - t) / (0.05 + soft), 0, 1)


def pad_tone(n, f, r, cents=22, tilt=-7.0, top=5000, breath=0.12):
    """Endless choir-like tone: harmonics smeared into narrow bands of noise with random phase. Periodic in n, stereo."""
    df = SR / n
    out = []
    for _ in range(2):
        s = np.zeros(n // 2 + 1, complex)
        k = 1
        while f * k < top:
            c = f * k
            sg = c * (2 ** (cents / 1200) - 1)
            i = np.arange(max(1, int((c - 3 * sg) / df)), min(n // 2, int((c + 3 * sg) / df) + 2))
            a = k ** (tilt / 6.02) * np.exp(-0.5 * ((i * df - c) / sg) ** 2) / np.sqrt(sg / df)
            s[i] += a * np.exp(1j * TAU * r.random(len(i)))
            k += 1
        x = np.fft.irfft(s, n)
        out.append(x / np.sqrt(np.mean(x * x)))
    return np.stack(out) * (1 - breath)


# ---------------------------------------------------------------- a piece of music

class Song:
    """beat is the length of a beat in samples, so that bars always fall on whole samples."""

    def __init__(self, name, beat, bars, loop=True, tail=0.0):
        self.name, self.beat, self.loop = name, beat, loop
        self.n = beat * 4 * bars + N(tail)
        self.stems = {}
        self.r = rng(name)

    def stem(self, name):
        return self.stems.setdefault(name, np.zeros((2, self.n)))

    def add(self, stem, x, beats, gain=1.0, pan=0.0, width=0.5, ms=0.0):
        put(self.stem(stem), placed(x, pan, width), beats * self.beat / SR + ms / 1000, gain, circ=self.loop)

    def play(self, stem, inst, notes, bar=1, vel=0.8, hold=0.94, release=0.1, players=None, bite=True, swell=None, human=5.0, octave=0, pan=0.0):
        """inst is an articulation such as 'horn.sus'. Louder notes are brighter, and get a tongued attack from the
        staccato recordings when bite is set. swell is a pair of dB values from the start to the end of each long note."""
        family, art = inst.split(".")
        r = self.r
        seats = PLAYERS[family][:players] if players else PLAYERS[family]
        for at, d, ms, acc in notes:
            v = float(np.clip(vel + 0.13 * acc, 0.1, 1.15))
            sec = d * self.beat / SR * hold
            bright = None if v > 0.95 else 900 * 2 ** (v * 4.4)
            for m in ms:
                m += 12 * octave
                for which, p, delay, cents in seats:
                    late = delay + human * r.standard_normal()
                    x = tone(inst, m, sec, which, cents + 2.5 * r.standard_normal(), release, bright)
                    if swell and d >= 1:
                        x = x * db(np.linspace(swell[0], swell[1], x.shape[1]))
                    g = db(24 * (v - 1)) / np.sqrt(len(seats))
                    self.add(stem, x, at + 4 * (bar - 1), g, np.clip(p + pan, -1, 1), 0.4, late)
                    if bite and art in ("sus", "soft") and family + ".stac" in FILES and v > 0.55:
                        y = tone(family + ".stac", m, min(sec, 0.16), which % 2, cents, 0.12, bright)
                        self.add(stem, y, at + 4 * (bar - 1), g * 0.55 * v, np.clip(p + pan, -1, 1), 0.4, late - 2)

    # drums are written as text, sixteen characters to the bar

    def drums(self, stem, pattern, bar, write, level=1.0):
        """pattern has one character for each sixteenth; write(symbol, beat) places the strokes."""
        for i, c in enumerate(pattern.replace(" ", "").replace("|", "")):
            if c != ".":
                write(c, 4 * (bar - 1) + i / 4, level)

    def stroke(self, stem, kind, beats, vel, players=1, spread=3.0, pan=0.0, fan=0.3, cents=0, seconds=0.6, ms=0.0):
        r = self.r
        for p in range(players):
            q = pan + (fan * (2 * p / (players - 1) - 1) if players > 1 else 0)
            c = cents + 12 * int(r.integers(-3, 4)) + (25 * (p - (players - 1) / 2) if players > 1 else 0)
            x = struck(kind, int(r.integers(16)), int(round(c / 6)) * 6, seconds)
            self.add(stem, x, beats, vel * r.uniform(0.86, 1.08) / players ** 0.6, q, 0.5, ms + spread * r.standard_normal())

    def snare(self, pattern, bar, level=1.0, players=4, stem="snare"):
        """X rimshot, x accent, o tap, , ghost, f flam, d and D doubles, z press roll."""
        s16 = self.beat / 4 / SR * 1000

        def write(c, at, g):
            hit = lambda kind, v, ms=0.0: self.stroke(stem, kind, at, v * g, players, 3.2, -0.05, 0.32, 40, 0.5, ms)
            if c in "Xf":
                if c == "f":
                    hit("tap", 0.4, -26)
                hit("snareX", 1.0)
            elif c == "x":
                hit("snare", 0.74)
            elif c == "o":
                hit("tap", 0.36)
            elif c == ",":
                hit("ghost", 0.2)
            elif c in "dD":
                hit("snareX" if c == "D" else "tap", 0.9 if c == "D" else 0.38)
                hit("tap", 0.34, s16 / 2)
            elif c == "z":
                for k in range(5):
                    hit("tap" if k == 0 else "ghost", 0.42 * 0.84 ** k, s16 * k / 5)
        self.drums(stem, pattern, bar, write, level)

    def tenors(self, pattern, bar, level=1.0):
        """1 to 4 from the lowest to the highest drum."""
        tune = {"1": ("low", -250, -0.45), "2": ("low", 100, -0.15), "3": ("high", -100, 0.15), "4": ("high", 260, 0.45)}

        def write(c, at, g):
            kind, cents, pan = tune[c]
            v = (0.95 if at % 1 == 0 else 0.68) * g
            self.stroke("tenor", kind if v > 0.6 else kind + "soft", at, v, 2, 3.0, pan * 0.8, 0.12, cents, 0.7)
        self.drums("tenor", pattern, bar, write, level)

    def basses(self, pattern, bar, level=1.0):
        """1 to 5 from the lowest to the highest marching bass drum, A all together, a all softly."""
        def write(c, at, g):
            for k in range(5) if c in "Aa" else [int(c) - 1]:
                v = {"A": 0.55, "a": 0.26}.get(c, 0.85) * g
                self.stroke("bass", "bass" if v > 0.4 else "basssoft", at, v, 1, 2.0, 0.22 * (k - 2), 0, (-420, -60, 260, 560, 860)[k], 0.9)
        self.drums("bass", pattern, bar, write, level)

    def hits(self, pattern, bar, level=1.0):
        """C crash, c soft crash, s choked crash, r ride, S splash, p crowd clap, b sleigh bells, k sticks on ice, v skate."""
        def write(c, at, g):
            r = self.r
            if c in "CcsrS":
                kind = {"C": "crash", "c": "crashsoft", "s": "choke", "r": "ride", "S": "splash"}[c]
                self.stroke("cymbal", kind, at, g, 1, 1.0, r.uniform(-0.25, 0.25), 0, 0, {"C": 5.0, "c": 4.0, "s": 0.7, "r": 2.5, "S": 4.0}[c])
            elif c == "p":
                self.stroke("crowd", "clap", at, 0.8 * g, 7, 11.0, 0, 0.85, 0, 0.35)
                self.stroke("crowd", "solo", at, 0.4 * g, 4, 14.0, 0, 0.6, 0, 0.3)
            elif c == "b":
                self.stroke("perc", "sleigh", at, 0.7 * g, 1, 2.0, 0.35, 0, 0, 0.5)
            elif c == "k":
                for _ in range(3):
                    x = body("wood", N(0.12), 760 * r.uniform(0.92, 1.1), r, 0.35, 24, 0.06, 0.4, rough=0.7) + 0.35 * body("ice", N(0.12), 1900 * r.uniform(0.9, 1.1), r, 0.3, 18, t=0.5)
                    self.add("perc", x * 0.2, at, g, r.uniform(-0.6, 0.6), 0, 5 * r.standard_normal())
            elif c == "v":
                n = N(0.17)
                x = paint(white(n, r), lambda f, t: around(f, 3400 + 24000 * t, 0.75) * np.clip(t / 0.05, 0, 1) ** 2 * np.clip((0.16 - t) / 0.09, 0, 1) ** 1.5, 512)
                self.add("perc", x * 0.3, at, g, r.uniform(-0.45, 0.45), 0, -50)
        self.drums("cymbal", pattern, bar, write, level)

    def sample(self, stem, kind, bar, beat, level=1.0, seconds=6.0, ends=None, pan=0.0, cents=0):
        """A long recording such as a cymbal swell. ends places its loudest point there instead of its start."""
        x = struck(kind, 0, cents, seconds)
        at = 4 * (bar - 1) + beat
        if ends is not None:
            e = np.convolve(np.abs(x).max(0), np.ones(N(0.05)), "same")
            at = 4 * (bar - 1) + ends - np.argmax(e) / self.beat
        self.add(stem, x, at, level, pan, 0.8)

    def roll(self, bar, beats, start=0.12, end=0.9, stem="snare", per=8, players=3):
        """Snare roll that grows; per is strokes to the beat."""
        for i in range(int(beats * per)):
            u = i / (beats * per)
            v = start * (end / start) ** u
            self.stroke(stem, "ghost" if v < 0.3 else "tap" if v < 0.62 else "snare", 4 * (bar - 1) + i / per, v, players, 4.0, 0, 0.35, 40, 0.4)

    def bells(self, notes, bar, vel=0.8, echo=0.42, real=0.6, stem="bells", seconds=1.6):
        """Ice bells doubled by a glockenspiel, with an echo three sixteenths later."""
        for at, d, ms, acc in notes:
            for m in ms:
                g = vel * db(3 * acc)
                pan = 0.5 * np.sin(m * 1.7)
                x = placed(ice(hz(m), seconds, 0.8 * vel, self.r), pan) * 0.16
                if real and 74 <= m <= 106:
                    y = tone("glock.sus", m, seconds * 0.8, 0, 0, 0.3)
                    x = pad(x, max(x.shape[1], y.shape[1])) + pad(placed(y, pan), max(x.shape[1], y.shape[1])) * real
                for k in range(4 if echo else 1):
                    self.add(stem, x if k == 0 else x[::-1] if k % 2 else x, at + 4 * (bar - 1) + 0.75 * k, g * (echo ** k if echo else 1), 0, 1.0)

    def organ(self, chords, bar, vel=0.8, stops="888600004", hold=0.95, stem="organ"):
        for at, d, ms, acc in chords:
            for m in ms:
                x = organ_note(m, d * self.beat / SR * hold, self.r, stops)
                self.add(stem, x, at + 4 * (bar - 1), 0.08 * vel * db(3 * acc) / len(ms) ** 0.3, 0, 0)

    def bass(self, notes, bar, vel=0.9, bite=1.0, hold=0.92, stem="sub", soft=0.0):
        for at, d, ms, acc in notes:
            for m in ms:
                self.add(stem, bass_note(m, d * self.beat / SR * hold, self.r, bite, soft) * 0.2, at + 4 * (bar - 1), vel * db(2 * acc), 0, 0)

    def pads(self, chords, bar, vel=0.8, attack=0.5, release=0.9, tilt=-7.0, top=4500, stem="pad"):
        """Long chords. Each pitch is one endless tone whose level is drawn over the whole piece."""
        curves = {}
        t = np.arange(self.n) / SR
        L = self.n / SR
        for at, d, ms, acc in chords:
            a = (at + 4 * (bar - 1)) * self.beat / SR
            u = (t - a + attack) % L - attack if self.loop else t - a
            e = np.clip((u + attack * 0.5) / attack, 0, 1) * np.clip((d * self.beat / SR + release * 0.5 - u) / release, 0, 1)
            for m in ms:
                curves[m] = np.maximum(curves.get(m, 0), np.sin(e * np.pi / 2) * db(3 * acc))
        for m, c in curves.items():
            put(self.stem(stem), pad_tone(self.n, float(hz(m)), self.r, tilt=tilt, top=top) * c * 0.05 * vel, 0, circ=self.loop)

    # mixing

    def shade(self, stem, *curve):
        """Long dynamics of a whole stem, as pairs of bar and dB joined by soft bends. Call it before balance."""
        at, g = np.array(curve, float).T
        t = np.arange(self.n) / (4 * self.beat) + 1
        i = np.clip(np.searchsorted(at, t, "right") - 1, 0, len(at) - 2)
        u = np.clip((t - at[i]) / (at[i + 1] - at[i]), 0, 1)
        self.stems[stem] = self.stem(stem) * db(g[i] + (g[i + 1] - g[i]) * u * u * (3 - 2 * u))

    def balance(self, levels, eqs=None):
        """Brings the loudest 400 ms of each stem to the given LUFS and shapes it."""
        for k, x in self.stems.items():
            if eqs and k in eqs:
                x = eq(x, *eqs[k], circ=self.loop)
            self.stems[k] = x * db(levels[k] - loudness(x, 0.4))

    def reverb(self, x, ir):
        if self.loop:
            return np.fft.irfft(np.fft.rfft(x, self.n) * np.fft.rfft(pad(ir, self.n), self.n), self.n)
        return convolve(x, ir)[:, :self.n]

    def mix(self, sends, only=None, hall=2.3):
        """Dry stems plus a large, dark arena reverb. sends are in dB per stem."""
        r = rng("arena")
        ir = room("arena", hall * 1.3, hall, r, 0.028, ((0.031, -4, 5000), (0.047, -6, 4200), (0.071, -8, 3600), (0.113, -10, 3000)), 0.55, 150, 6000)
        ir = ir / np.sqrt((ir ** 2).sum(1)).mean()
        dry = np.zeros((2, self.n))
        wet = np.zeros((2, self.n))
        for k, x in self.stems.items():
            if only is None or k in only:
                dry += x
                wet += x * db(sends.get(k, -12))
        return dry + self.reverb(wet, ir)

    def glue(self, x, threshold=-20.0, ratio=1.8, attack=0.03, release=0.25):
        """Bus compressor with a smooth detector; knows the end of a loop from its start."""
        n = self.n
        p = (kweight(x, circ=self.loop) ** 2).mean(0)
        k = np.exp(-T(N(release * 3)) / release) * (1 - np.exp(-T(N(release * 3)) / attack))
        k = pad(k / k.sum(), n if self.loop else fast_len(n + N(release * 3)))
        m = len(k)
        e = np.maximum(np.fft.irfft(np.fft.rfft(p, m) * np.fft.rfft(k), m)[:n], 1e-12)
        over = 10 * np.log10(e) - threshold
        g = -(1 - 1 / ratio) * np.where(over > 4, over, np.where(over < -4, 0, (over + 4) ** 2 / 16))
        return x * db(g)

    def master(self, x, lufs=-15.0, peak=-1.2, tilt=(), drive_=0.0):
        x = hp(x, 26, 2, circ=self.loop)
        if tilt:
            x = eq(x, *tilt, circ=self.loop)
        for _ in range(3):   # the limiter takes a little loudness away, so approach the target
            x = limit(x * db(lufs - integrated(x)), db(peak), circ=self.loop)
        return x
