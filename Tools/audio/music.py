"""Original music for HuskyFight, written for this game. Everything grows out of one motif: a rising fifth in the rhythm
3+3+2 (D A G), answered by the bright, cold major sixth of the Dorian mode. No existing melody, chant, cheer or school
song is quoted. The recordings it is played with are CC0, see samples.json and docs/CREDITS.md.
"""
from band import Song, score, shift
from dsp import *
from registry import add

# ---------------------------------------------------------------- the theme, in D

THEME = score("D4>:1.5 A4>:1.5 G4 | A4:.5 C5:.5 B4> G4:.5 E4:1.5 | F4>:1.5 C5>:1.5 B4 | A4>:3 E4:.5 F4:.5 |"
              "G4>:1.5 D5>:1.5 C5 | D5:.5 F5:.5 E5> C5:.5 A4:1.5 | Bb4> A4:.5 G4 F4:.5 E4 | A4>:3.5 r:.5")
COUNTER = score("F4:2 E4:2 | D4:2 B3:2 | C4:2 A3:2 | C4:3 B3 | D4:2 F4:2 | C4:2 A3:2 | D4:2 Bb3:2 | D4:2 C#4:2")
CHORDS = score("A3+D4+F4:4 | G3+B3+D4:4 | A3+C4+F4:4 | A3+C4+E4:4 | Bb3+D4+F4:4 | A3+C4+F4:4 | G3+Bb3+D4:4 | A3+D4+E4:2 A3+C#4+E4:2")
ROOTS = ["D2", "G2", "F2", "A2", "Bb2", "F2", "G2", "A2"]
TONES = ["D3+A3+D4+F4", "D3+G3+B3+D4", "F3+A3+C4+F4", "E3+A3+C4+E4", "F3+Bb3+D4+F4", "F3+A3+C4+F4", "G3+Bb3+D4+F4", "E3+A3+C#4+E4"]

# the climax a tone higher, with a new ending that falls back to D
CLIMB = score("E4>:1.5 B4>:1.5 A4 | B4:.5 D5:.5 C#5> A4:.5 F#4:1.5 | G4>:1.5 D5>:1.5 C#5 | B4>:3 F#4:.5 G4:.5 |"
              "A4>:1.5 E5>:1.5 D5 | E5:.5 G5:.5 F#5> D5:.5 B4:1.5 | G5>:1.5 E5>:1.5 D5 | F#5>:1.5 A5>:2.3 r:.2")
CLIMB_LOW = score("B3:1.5 G4:1.5 E4 | G4:.5 B4:.5 A4> E4:.5 C#4:1.5 | D4:1.5 B4:1.5 A4 | F#4:3 D4:.5 E4:.5 |"
                  "E4:1.5 C5:1.5 A4 | B4:.5 D5:.5 D5 B4:.5 G4:1.5 | E5:1.5 C5:1.5 G4 | D5:1.5 F#5:2.3 r:.2")
CLIMB_CHORDS = score("B3+E4+G4:4 | A3+C#4+E4:4 | B3+D4+G4:4 | B3+D4+F#4:4 | C4+E4+G4:4 | B3+D4+G4:4 | C4+E4+G4:4 | A3+D4+F#4:4")
CLIMB_ROOTS = ["E2", "A2", "G2", "B2", "C3", "G2", "C2", "D2"]
CLIMB_TONES = ["E3+B3+E4+G4", "E3+A3+C#4+E4", "G3+B3+D4+G4", "F#3+B3+D4+F#4", "G3+C4+E4+G4", "G3+B3+D4+G4", "G3+C4+E4+G4", "F#3+A3+D4+F#4"]

# the open, cold middle
WIDE = score("F4:2 D5:2 | C5:3 A4:.5 Bb4:.5 | G4:2 Bb4 D5 | E5:3 C5 | F5:1.5 E5:.5 C5 A4 | B4:3 G4:.5 A4:.5 | E5:1.5 D5:.5 C5 B4 | B4:2 D#5:1.9 r:.1")
WIDE_CHORDS = score("Bb2+F3+D4+F4:4 | A2+F3+C4+F4:4 | G2+D3+Bb3+F4:4 | C3+G3+C4+E4:4 | D3+A3+C4+F4:4 | B2+G3+B3+D4:4 | C3+G3+C4+E4:4 | B2+F#3+B3+E4:2 B2+F#3+A3+D#4:2")
WIDE_ROOTS = score("Bb1:4 | A1:4 | G1:4 | C2:4 | D2:4 | B1:4 | C2:4 | B1:4")
WIDE_ARP = ["Bb4+F5+D6+C6", "A4+F5+C6+A5", "G4+D5+Bb5+F5", "G4+E5+C6+G5", "A4+F5+C6+E6", "G4+D5+B5+G5", "G4+E5+C6+D6", "F#4+E5+B5+F#5"]


def bars(names, rhythm):
    """The same rhythm on another root in every bar."""
    return score(" ".join(rhythm.replace("*", n) for n in names))


def ostinato(tones, order):
    """Walks through the four notes of each bar's chord; order has one digit for each step, . is a rest."""
    out = []
    step = 4 / len(order)
    for b, t in enumerate(tones):
        notes = t.split("+")
        for i, c in enumerate(order):
            if c != ".":
                out += shift(score(f"{notes[int(c)]}{'>' if i * step in (0, 1.5, 3) else ''}:{step}"), 0, 4 * b + i * step)
    return out


SENDS = dict(trumpet=-10, horn=-8, trombone=-11, tuba=-14, strings=-13, high=-9, snare=-16, tenor=-13, bass=-17, cymbal=-14, crowd=-6,
             perc=-13, bells=-9, organ=-11, sub=-60, pad=-10, air=-7, timpani=-10)
EQS = dict(snare=[("low", 180, 0.7, -5), ("peak", 420, 1.0, -2.5), ("high", 6000, 0.7, 2)], tenor=[("peak", 330, 1.0, -3), ("high", 5000, 0.7, 2)],
           bass=[("low", 60, 0.7, 2), ("peak", 260, 1.0, -4)], trumpet=[("low", 250, 0.7, -3), ("peak", 2600, 0.8, 1.5)], horn=[("low", 160, 0.7, -3)],
           trombone=[("low", 140, 0.7, -3), ("peak", 1500, 0.8, 1.5)], strings=[("low", 120, 0.7, -4), ("peak", 3000, 0.8, 2)], pad=[("low", 180, 0.7, -5)], air=[("low", 1500, 0.7, -8)],
           cymbal=[("low", 500, 0.7, -8)], organ=[("low", 200, 0.7, -4)], crowd=[("low", 400, 0.7, -6)], bells=[("low", 400, 0.7, -6)],
           timpani=[("peak", 250, 0.8, -2)])


def menu():
    """Main menu theme, 40 bars at 107 beats a minute. It is first heard from bar 39 on, so the drum break is the pick-up."""
    s = Song("music.menu", 26880, 40)
    riff = score("D3>:1.5 D3:1.5 C3 | D3>:1.5 F3:1.5 G3 | D3>:1.5 D3:1.5 C3 | Bb2>:1.5 C3:1.5 A2")

    # bars 1-4: cold air, sticks on ice, a low brass riff
    s.play("trombone", "trombone.stac", riff, 1, 0.82, hold=0.3)
    s.play("tuba", "tuba.stac", riff, 1, 0.85, hold=0.3, octave=-1)
    s.bass(shift(riff, -12), 1, 0.8, hold=0.5)
    s.bells(ostinato(["D5+A5+E6+F6", "D5+A5+E6+G6", "D5+A5+E6+F6", "D5+Bb5+F6+E6"], "01213121"), 1, 0.7)
    s.organ(score("D4+A4+D5:16"), 1, 0.45, "008600000")
    s.organ(score("r:2 A4:.25 C5:.25 D5:.25 E5:.25 F5:.25 E5:.25 D5:.25 C5:.25"), 4, 0.6)
    s.hits("C...k.......k... ....k.......k.v. ....k...v...k... ..v.k...k.k.k.k.", 1, 0.8)
    s.basses("a.....a.....a... a.....a.....a.3. A.....A.....A... A.....A.....A.12", 1)
    s.snare("o..o..o.,.o..o., o..o..o.,.o.oo,, o..o..oo,,o..ood ooooooooXoXoXdXd", 1, 0.62)

    # bars 5-12: horns have the theme
    s.play("horn", "horn.sus", THEME, 5, 0.84)
    s.play("trombone", "trombone.sus", CHORDS, 5, 0.52, players=1, swell=(-1, 1), bite=False)
    s.bass(bars(ROOTS, "*>:1.5 *:1.5 *"), 5, 0.9)
    s.play("tuba", "tuba.stac", bars(ROOTS, "*>:1.5 *:1.5 *"), 5, 0.8, hold=0.5)
    s.play("strings", "viola.spic", ostinato(TONES, "01213121"), 5, 0.72)
    s.play("strings", "cello.spic", bars(ROOTS, "*>:.5 *:.5 *:.5 *>:.5 *:.5 *:.5 *>:.5 *:.5"), 5, 0.72)
    s.hits("C...k.......k... ....k..v....k..v " * 4, 5, 0.75)
    s.basses("A.....2...3.1... A..2..3...3.1.2. A.....2...3.1... A..2..4.3.2.1.A. "
             "A.....2...3.1... A..2..3...3.1.2. A.....2...3.1... A..A..A.5.4.3.2.", 5, 0.85)
    s.snare("o.,oX.,o,.ooX.,, o.,oX.od,.ooX.,o o.,oX.,o,.ooX.,, o.,oX.oo,ooXooDd "
            "o.,oX.,o,.ooX.,, o.,oX.od,.ooX.,o o.,oX.od,.ooX.dd XooXooXoDdDdXdXd", 5, 0.8)
    s.organ(score("r:2 A4:.25 C#5:.25 E5:.25 G5:.25 A5:.25 G5:.25 E5:.25 C#5:.25"), 12, 0.9)
    s.sample("cymbal", "swell2", 12, 0, 0.6, 6, ends=4)

    # bars 13-20: trumpets, arena organ, the whole drumline and the crowd
    s.play("trumpet", "trumpet.sus", THEME, 13, 0.97)
    s.organ(shift(THEME, 12), 13, 0.75, "868600000")
    s.play("horn", "horn.sus", COUNTER, 13, 0.8, swell=(-1.5, 1.5))
    s.play("trombone", "trombone.sus", bars(["A3+D4+F4", "G3+B3+D4", "A3+C4+F4", "A3+C4+E4", "Bb3+D4+F4", "A3+C4+F4", "G3+Bb3+D4", "A3+C#4+E4"], "*>:1.5 *>:1.5 *"), 13, 0.82, hold=0.8)
    s.bass(bars(ROOTS, "*>:1.5 *>:1.5 *:.5 *:.5"), 13, 1.0)
    s.play("tuba", "tuba.stac", bars(ROOTS, "*>:1.5 *>:1.5 *"), 13, 0.92, hold=0.6)
    s.play("strings", "viola.spic", ostinato(TONES, "0120213102120312"), 13, 0.78)
    s.play("strings", "violin.spic", shift(ostinato(TONES, "0.12.21.0.12.31."), 12), 13, 0.7)
    s.play("strings", "cello.spic", bars(ROOTS, "*>:.5 *:.5 *:.5 *>:.5 *:.5 *:.5 *>:.5 *:.5"), 13, 0.85)
    s.hits("C...p.......p... ....p.......p.v. ....p.......p... ....p.......p.v. "
           "C...p.......p... ....p.......p.v. c...p.......p... ....p...p...p.p.", 13)
    s.basses("A..A..A...1.A... A..A..A.4321A... A..A..A...1.A... A..A..A.5432A.1. "
             "A..A..A...1.A... A..A..A.4321A... A..A..A...1.A... A..A..A.5.4.3.2.", 13)
    s.snare("Xo,oXo,oo,ooXo,d Xo,oXoddo,XoXodd Xo,oXo,oo,ooXo,d XooXooXoddddXdXd "
            "Xo,oXo,oo,ooXo,d Xo,oXoddo,XoXodd Xo,oXo,oo,ooXodd XooXooXoDdDdzzXX", 13)
    s.tenors("1..2..3.2.3.4... ..1.2.3.4.3.2.1. 1..2..3.2.3.4... 1122334433221122 "
             "1..2..3.2.3.4... ..1.2.3.4.3.2.1. 1..2..3.2.3.4... 1212232334341234", 13, 0.8)
    s.organ(score("r:2 E5:.25 G5:.25 A5:.25 C#6:.25 E6:.25 C#6:.25 A5:.25 G5:.25"), 20, 0.85)

    # bars 21-28: the wide middle, half time
    s.pads(WIDE_CHORDS, 21, 0.9, 0.8, 1.4)
    s.pads(score("D3+A3+D4:16"), 1, 0.6, 1.0, 1.5)
    s.play("horn", "horn.soft", WIDE[:9], 21, 0.74, swell=(-2, 1))
    s.play("high", "violin.sus", shift([w for w in WIDE if w[0] >= 16], 12), 21, 0.82, bite=False, swell=(-2, 1), release=0.2)
    s.play("horn", "horn.soft", [w for w in WIDE if w[0] >= 16], 21, 0.7, swell=(-2, 1))
    s.play("strings", "cello.sus", WIDE_ROOTS, 21, 0.72, octave=1, bite=False, release=0.3)
    s.bass(WIDE_ROOTS, 21, 0.75, 0.5)
    s.bells(ostinato(WIDE_ARP, "01232123"), 21, 0.8)
    s.play("timpani", "timpani.sus", score("Bb2>:4 A2:4 G2:4 C3:4 D3>:4 B2:4 C3>:4 B2:2 B2:2"), 21, 0.8, hold=1.0)
    s.play("timpani", "timpani.roll", score("B2:4"), 28, 0.8, swell=(-14, 0), hold=0.98)
    s.basses("a.......3....... a.........2.3... a.......3....... a...3.....2.3.1. "
             "A.......3....... A.........2.3... A.......3....... ", 21, 0.8)
    s.hits("C.v...v.k.v...v. ..v...v.k.v...v. ..v...v.k.v...v. ..v...v.k.v...v. "
           "S.v...v.k.v...v. ..v...v.k.v...v. ..v...v.k.v...v. ", 21, 0.6)
    s.roll(27, 8, 0.1, 0.92)
    s.sample("cymbal", "swell4", 28, 0, 0.95, 8, ends=4)
    s.organ(score("B4+F#5:2 B4+D#5+F#5+A5:1.8"), 28, 0.7, "888804000")

    # bars 29-36: everything, a tone higher
    s.play("trumpet", "trumpet.sus", CLIMB, 29, 1.0)
    s.play("trumpet", "trumpet.sus", CLIMB_LOW, 29, 0.86, players=2)
    s.play("horn", "horn.sus", CLIMB, 29, 0.92, players=2)
    s.play("trombone", "trombone.sus", [(a + 4 * b, d, CLIMB_CHORDS[b][2], 1) for b in range(8) for a, d in ((0, 1.5), (1.5, 1.5), (3, 1))], 29, 0.86, hold=0.84)
    s.organ([(a + 4 * b, d, CLIMB_CHORDS[b][2] + [CLIMB_CHORDS[b][2][0] + 12], 0) for b in range(8) for a, d in ((0, 1.5), (1.5, 1.5), (3, 1))], 29, 0.8, "888806004")
    s.play("high", "violin.trem", score("B5:4 C#6:4 D6:4 D6:4 C6:4 B5:4 C6:4 D6:3.6"), 29, 0.95, bite=False, swell=(-2, 1), release=0.15)
    s.bass(bars(CLIMB_ROOTS, "*>:1.5 *>:1.5 *:.5 *:.5"), 29, 1.0)
    s.play("tuba", "tuba.stac", bars(CLIMB_ROOTS, "*>:1.5 *>:1.5 *"), 29, 0.95, hold=0.6)
    s.play("strings", "viola.spic", ostinato(CLIMB_TONES, "0120213102120312"), 29, 0.85)
    s.play("strings", "cello.spic", bars(CLIMB_ROOTS, "*>:.5 *:.5 *:.5 *>:.5 *:.5 *:.5 *>:.5 *:.5"), 29, 0.9)
    s.play("timpani", "timpani.sus", score("E3>:4 A2:4 G2:4 B2:4 C3>:4 G2:4 C3>:4 D3>:1.5 D3>:2.5"), 29, 0.85, hold=1.0)
    s.hits("C...p.......p... ....p.......p.v. c...p.......p... ....p.......p.v. "
           "C...p.......p... ....p.......p.v. C...p.......p... C...p.C.p...p.p.", 29)
    s.basses("A..A..A...1.A... A..A..A.4321A... A..A..A...1.A... A..A..A.5432A.1. "
             "A..A..A...1.A... A..A..A.4321A... A..A..A.A..A.... A.....A...5432..", 29)
    s.snare("Xo,oXo,oo,ooXo,d Xo,oXoddo,XoXodd XooXXooXooXoXodd XooXooXoddddXdXd "
            "Xo,oXo,oo,ooXo,d Xo,oXoddo,XoXodd XooXooXoXooXooXo X.....XdDdDdXdXd", 29)
    s.tenors("1..2..3.2.3.4... ..1.2.3.4.3.2.1. 1..2..3.2.3.4... 1122334433221122 "
             "1..2..3.2.3.4... ..1.2.3.4.3.2.1. 1.2.3.1.2.3.1.2. 1.....1234343412", 29, 0.9)

    # bars 37-40: hits, then the drum break that leads back
    for inst, ch, v in (("trumpet", "D4+A4+D5", 1.0), ("trombone", "D3+A3+D4", 0.95), ("horn", "D4+F4+A4", 0.9)):
        up = {"trumpet": "D4+A4+D5>:1.5 D4+A4+D5>:1.5 C4+G4+C5> | F4+C5+F5>:1.5 G4+D5+G5>:1.5 E4+G4+C5> | D4+A4+D5>:1.2",
              "trombone": "D3+A3+D4>:1.5 D3+A3+D4>:1.5 C3+G3+C4> | F3+C4+F4>:1.5 G3+D4>:1.5 C3+G3+C4> | D3+A3+D4>:1.2",
              "horn": "D4+F4+A4>:1.5 D4+F4+A4>:1.5 C4+E4+G4> | F4+A4+C5>:1.5 G4+B4+D5>:1.5 G4+C5> | F4+A4+D5>:1.2"}[inst]
        s.play(inst, inst + ".sus", score(up), 37, v, hold=0.5, release=0.12)
    s.organ(score("D4+A4+D5+F5:1.5 D4+A4+D5+F5:1.5 C4+G4+C5+E5 | F4+C5+F5+A5:1.5 G4+D5+G5+B5:1.5 G4+C5+E5 | D4+A4+D5+F5:1.2"), 37, 0.8, "888806004", 0.5)
    hits = score("D2>:1.5 D2>:1.5 C2> | F2>:1.5 G2>:1.5 C2> | D2>:1.5")
    s.bass(hits, 37, 1.0, hold=0.55)
    s.play("tuba", "tuba.stac", hits, 37, 0.95, hold=0.5)
    s.hits("C.....s.....s... s.....s.....s... C...k.......k... k...k...k.k.kkkk", 37)
    s.basses("A.....A.....A... A.....A.....A... A..1..2..3..4.5. A...A...A.A.A.A.", 37)
    s.snare("X.....X.....X.dd X.....X.....XdXd fooXooXodoXooXoo fddXddXdDdDdzzzz", 37)
    s.tenors("......1.2.3..... ......1.2.3.4... 1..2..3..4..3.2. 1122334412341234", 37)

    s.stems["organ"] = rotary_over(s, 6.2)
    s.balance(dict(trumpet=-15.5, horn=-18, trombone=-19.5, tuba=-23, strings=-22, high=-23, snare=-19, tenor=-20.5, bass=-18, cymbal=-24, crowd=-25,
                   perc=-27, bells=-25, organ=-22, sub=-20.5, pad=-25.5, timpani=-23), EQS)
    return s


def rotary_over(s, rate):
    """The organ through its rotating speaker, with a little drive. The number of turns is whole, so the loop closes."""
    from band import rotary
    x = s.stems["organ"].mean(0)
    x = np.tanh(x / (np.sqrt(np.mean(x[x != 0] ** 2)) * 4)) if x.any() else x
    return rotary(x, 4 * max(1, round(rate * s.n / SR / 4)))


def lobby():
    """Waiting for players: relaxed, a little impatient. 32 bars at 100 beats a minute."""
    s = Song("music.lobby", 28800, 32)
    pads = score("D3+A3+C4+E4:8 | Bb2+F3+A3+D4:8 | F3+A3+C4+G4:4 | E3+G3+C4+D4:4 | G2+D3+Bb3+F4:4 | A2+G3+D4+E4:2 A2+G3+C#4+E4:2")
    groove = ("D2>:.75 r:.25 D2:.5 r:1 A2:.5 C3:.5 D3:.5 | D2>:.75 r:.25 D2:.5 r:1.5 F2:.5 A2:.5 | Bb1>:.75 r:.25 Bb1:.5 r:1 F2:.5 A2:.5 Bb2:.5 |"
              "Bb1>:.75 r:.25 Bb1:.5 r:1.5 C2:.5 D2:.5 | F2>:.75 r:.25 F2:.5 r:1 C3:.5 A2:.5 F2:.5 | E2>:.75 r:.25 E2:.5 r:1 G2:.5 E2:.5 C2:.5 |"
              "G1>:.75 r:.25 G1:.5 r:1 D2:.5 G2:.5 G2:.5 | A1>:.75 r:.25 A1:.5 r:1 E2:.5 A2:.5 C#3:.5")
    arp = ["D5+A5+E5+C6", "D5+A5+E5+F5", "D5+A5+F5+C6", "D5+A5+F5+E5", "C5+A5+G5+F5", "C5+G5+E5+D5", "D5+Bb5+F5+A5", "D5+A5+E5+G5"]
    for b in (1, 9, 17, 25):
        s.pads(pads, b, 0.9, 0.7, 1.2)
        s.bass(score(groove), b, 0.8 if b < 25 else 0.95, 0.8)
        s.bells(ostinato(arp, "..0..1.2..1..3.." if b != 17 else "0..1..2...1.3..."), b, 0.75 if b != 25 else 0.9)
        s.basses("a.......2.a..... a..2....2.a...3. a.......2.a..... a..2....2.a.3.2. " * 2, b, 0.8 if b < 25 else 1.0)
        s.hits("....k..v....k... ....k..v....k.v. " * 4, b, 0.62)
    ghost = ",..,o.,.,.,.o..,"
    s.snare(" ".join([ghost] * 7 + [",..,o.,.o.oodddd"]), 9, 0.62, 2)
    s.snare(" ".join([ghost] * 3 + [",..,o.,.,,,.o.,,"] + [ghost] * 3 + ["ooooodoooooddddd"]), 17, 0.62, 2)

    # the theme, stretched out, in a soft horn
    s.play("horn", "horn.soft", score("D4:3 A4:3 G4:2 | F4:3 C5:3 A4:2 | A4:2 G4:2 | E4:3 F4 | G4:3 D4 | E4:3.5 r:.5"), 9, 0.66, swell=(-2, 1), players=2)
    # bells answer
    s.bells(score("A5>:1.5 F5 E5:.5 D5 | E5:3 r | D5>:1.5 F5 A5:.5 C6 | A5:3 r | C6>:1.5 A5 G5:.5 F5 | G5:1.5 E5:1.5 D5 | Bb5>:1.5 A5 G5:.5 F5 | E5:3 r"), 17, 1.0, 0.3, 0.9)
    s.play("strings", "cello.spic", bars(["D3", "D3", "Bb2", "Bb2", "F3", "E3", "G2", "A2"], "*>:.75 *:.75 *:.5 *>:.75 *:.75 *:.5"), 17, 0.62)
    # and the band warms up behind them
    s.play("horn", "horn.sus", score("D4:1.5 A4:1.5 G4 | A4:.5 C5:.5 B4 G4:.5 E4:1.5 | F4:1.5 C5:1.5 A4 | D5:3 r | A4:1.5 C5:1.5 F4 | G4:.5 A4:.5 G4 E4:.5 C4:1.5 | D4:1.5 Bb4:1.5 A4 | E4:3 r"), 25, 0.72, players=2)
    s.play("trombone", "trombone.sus", score("A3+D4:8 | A3+D4:8 | A3+C4:4 | G3+C4:4 | Bb3+D4:4 | A3+D4:2 A3+C#4:1.5 r:.5"), 25, 0.48, players=1, bite=False, swell=(-2, 0))
    s.play("strings", "viola.spic", ostinato(["D3+A3+D4+E4", "D3+A3+D4+F4", "D3+Bb3+D4+F4", "D3+A3+D4+F4", "F3+A3+C4+F4", "E3+G3+C4+E4", "D3+G3+Bb3+D4", "E3+A3+C#4+E4"], "01213121"), 25, 0.62)
    s.snare("o.,oX.,o,.ooX.,, o.,oX.,o,.ooX.,o o.,oX.,o,.ooX.,, o.,oX.od,.ooX.,o o.,oX.,o,.ooX.,, o.,oX.,o,.ooX.,o o.,oX.od,.ooX.,, o.,oX.ooddooz...", 25, 0.55, 3)
    s.organ(score("A4+D5:8 | A4+D5+F5:8 | A4+C5:4 | G4+C5:4 | Bb4+D5:4 | A4+D5:2 A4+C#5:1.7"), 25, 0.4, "008500000")
    s.stems["organ"] = rotary_over(s, 1.0)
    s.balance(dict(horn=-20.5, trombone=-25, strings=-25, snare=-25, bass=-20, perc=-27, bells=-21, organ=-27, sub=-19, pad=-23), EQS)
    return s


def airship():
    """Over the rooftops and down: open fifths over a pedal, and a fanfare that only arrives in the last third.
    24 bars at 112.5 beats a minute, a loop, since nobody knows when they will land."""
    s = Song("music.airship", 25600, 24)
    tones = ("D3+A3+D4+F#4 D3+B3+D4+G4 D3+A3+D4+F#4 D3+G3+C4+E4 D3+A3+D4+F#4 D3+G3+B3+D4 D3+G3+C4+E4 D3+A3+D4+F#4 "
             "F3+Bb3+D4+F4 E3+G3+C4+E4 F#3+A3+D4+F#4 F#3+A3+D4+E4 G3+B3+D4+G4 E3+G3+B3+E4 E3+G3+C4+E4 E3+A3+B3+E4 "
             "F#3+A3+D4+F#4 F#3+A3+D4+E4 E3+G3+C4+E4 D3+G3+B3+D4 F3+Bb3+D4+F4 E3+G3+C4+G4 F#3+A3+D4+F#4 F#3+A3+D4+A4").split()
    roots = "D2 D2 D2 D2 D2 D2 D2 D2 Bb1 C2 D2 F#2 G2 E2 C2 A1 D2 F#2 C2 B1 Bb1 C2 D2 D2".split()
    glide = score("D4:3 A4:3 G4:2 | F#4:1.5 G4:1.5 A4 | E4:4 | D4:3 B4:3 A4:2 | G4:1.5 A4:1.5 C5 | A4:3.6 r:.4")
    lift = score("F4>:1.5 Bb4>:1.5 A4 | G4:1.5 C5>:1.5 D5 | F#5>:3 E5:.5 D5:.5 | A4:3.6 r:.4 | G4>:1.5 D5>:1.5 B4 | G5>:1.5 F#5:.5 E5:2 | E5>:1.5 D5:.5 C5 D5 | D5:2 E5:1.9 r:.1")
    call = score("A4>:1.5 D5>:1.5 E5 | F#5>:3 r:.5 D5:.5 | E5>:1.5 G5>:1.5 E5 | D5:3.4 r:.6 | F5>:1.5 D5>:1.5 Bb4 | G5>:1.5 E5>:1.5 C5 | F#5>:1.5 A5>:2.3 r:.2")
    under = score("F#4:1.5 A4:1.5 C5 | D5:3 r:.5 A4:.5 | C5:1.5 E5:1.5 C5 | B4:3.4 r:.6 | D5:1.5 Bb4:1.5 F4 | E5:1.5 C5:1.5 G4 | D5:1.5 F#5:2.3 r:.2")
    chords = score("Bb3+D4+F4:4 | G3+C4+E4:4 | A3+D4+F#4:4 | A3+D4+E4:4 | B3+D4+G4:4 | G3+B3+E4:4 | G3+C4+E4:4 | A3+D4+E4:2 A3+C#4+E4:1.9 r:.1")

    s.pads(score("D3+A3+D4+E4:4 | D3+B3+D4+G4:4 | D3+A3+D4+F#4:4 | D3+G3+C4+E4:4 | D3+A3+D4+E4:4 | D3+B3+D4+G4:4 | D3+G3+C4+E4:4 | D3+A3+D4+F#4:4 | r:60 | D3+A3+D4+F#4:4"), 1, 0.8, 0.8, 1.2)
    # the engines: bows on one note, with the harp-like figure of the violas above
    s.play("strings", "cello.spic", bars(roots, "*>:.5 *:.5 *:.5 *>:.5 *:.5 *:.5 *>:.5 *:.5"), 1, 0.72, octave=1)
    s.play("strings", "viola.spic", ostinato(tones[:8], "01232123"), 1, 0.66)
    s.play("strings", "viola.spic", ostinato(tones[8:16], "0120213102120312"), 9, 0.76)
    s.play("strings", "viola.spic", ostinato(tones[16:], "0120213102120312"), 17, 0.84)
    s.play("strings", "violin.spic", shift(ostinato(tones[16:23], "0.12.21.0.12.31."), 12), 17, 0.76)
    s.bells(ostinato(["D5+A5+E6+F#6", "D5+B5+D6+G6", "D5+A5+F#6+A5", "D5+G5+E6+C6"] * 2, "0..1..2...3.1..."), 1, 0.8)
    s.bass(bars(roots[:8], "*:3.9 r:.1"), 1, 0.7, 0.35)
    s.bass(bars(roots[8:16], "*>:1.5 *:1.5 *"), 9, 0.85)
    s.bass(bars(roots[16:23], "*>:1.5 *>:1.5 *:.5 *:.5"), 17, 1.0)
    s.bass(score("D2:3.9 r:.1"), 24, 0.75, 0.4)

    s.play("horn", "horn.soft", glide, 1, 0.76, swell=(-2, 1))
    s.play("horn", "horn.sus", lift, 9, 0.88, swell=(-1, 1), octave=-1)
    s.play("high", "violin.sus", lift, 9, 0.86, bite=False, swell=(-2, 1), release=0.18)
    s.play("high", "violin.trem", [n for n in shift(lift, 12) if n[2][0] <= 88], 9, 0.62, bite=False, swell=(-3, 1), release=0.18)
    s.play("trombone", "trombone.sus", chords, 9, 0.62, bite=False, swell=(-3, 1))
    s.play("trumpet", "trumpet.sus", call, 17, 1.0)
    s.play("trumpet", "trumpet.sus", under, 17, 0.84, players=2)
    s.play("horn", "horn.sus", call, 17, 0.9, players=2, octave=-1)
    s.play("trombone", "trombone.sus", bars(["A3+D4+F#4", "A3+D4+F#4", "G3+C4+E4", "G3+B3+D4", "F3+Bb3+D4", "G3+C4+E4"], "*>:1.5 *>:1.5 *") + shift(score("A3+D4+F#4>:1.5 A3+D4+F#4>:2.3"), 0, 24), 17, 0.86, hold=0.84)
    s.play("tuba", "tuba.stac", bars(roots[8:16], "*>:1.5 *:1.5 *"), 9, 0.76, hold=0.55)
    s.play("tuba", "tuba.stac", bars(roots[16:23], "*>:1.5 *>:1.5 *"), 17, 0.92, hold=0.6)
    s.play("high", "violin.trem", score("D6:4 D6:4 C6:4 B5:4 Bb5:4 C6:4 D6:4 A5:3.6"), 17, 0.86, bite=False, swell=(-2, 1), release=0.3)
    s.play("timpani", "timpani.soft", score("D3:8 D3:8 D3:8 D3:6 D3 D3"), 1, 0.72, hold=0.6)
    s.play("timpani", "timpani.sus", score("Bb2>:4 C3>:4 D3>:4 F#3:4 G2>:4 E3:4 C3>:4 A2:4 D3>:4 F#3:4 C3>:4 B2:4 Bb2>:4 C3>:4 D3>:1.5 D3>:6.5"), 9, 0.82, hold=1.0)
    s.play("timpani", "timpani.roll", score("A2:4"), 16, 0.8, swell=(-14, 0), hold=0.98)

    s.hits("k..k..k.k..k..k. " * 7 + "k..k..k.k.k.kkk. ", 1, 0.55)
    s.hits("C...k.......k... ....k..v....k... ....k.......k... ....k..v....k... c...k.......k... ....k..v....k... ....k.......k... ....k..v..k.kkkk "
           "C...p.......p... ....p.......p.v. c...p.......p... ....p.......p.v. C...p.......p... ....p.......p.v. C.....C.....p... ....p..v....v...", 9, 0.8)
    s.basses("a.......a....... a.......a...2... a.......a....... a.......a...2.3. a.....a.....a... a.....a.....2... a.....a.....a... a.....a...1.2.3. "
             "A.....2...3.1... A..2..3...3.1.2. A.....2...3.1... A..2..3...3.1.2. A.....2...3.1... A..2..3...3.1.2. A.....2...3.1... A..A..A.5.4.3.2. "
             "A..A..A...1.A... A..A..A.4321A... A..A..A...1.A... A..A..A.5432A.1. A..A..A...1.A... A..A..A.4321A... A.....A...5432.. A.......a.......", 1, 0.9)
    s.snare(",..,..,.,..,..,. " * 3 + ",..,..,.,..,o.oo " + ",..,o.,.,..,o.,. " * 3 + ",..,o.,.ooooodod ", 1, 0.62, 2)
    s.snare("o.,oX.,o,.ooX.,, o.,oX.od,.ooX.,o " * 3 + "o.,oX.,o,.ooX.,, XooXooXoDdDdXdXd "
            "Xo,oXo,oo,ooXo,d Xo,oXoddo,XoXodd Xo,oXo,oo,ooXo,d XooXooXoddddXdXd Xo,oXo,oo,ooXo,d Xo,oXoddo,XoXodd X.....XdXoodoo,o o.,oo.,o,.o.,.,.", 9, 0.78)
    s.tenors("1..2..3.2.3.4... ..1.2.3.4.3.2.1. 1..2..3.2.3.4... 1122334433221122 1..2..3.2.3.4... ..1.2.3.4.3.2.1. 1.....1234343412", 17, 0.8)
    s.sample("cymbal", "swell2", 8, 0, 0.7, 6, ends=4)
    s.sample("cymbal", "swell4", 16, 0, 0.8, 8, ends=4)
    s.organ([(a + 4 * b, d, score(c)[0][2], 0) for b, c in enumerate(["F#4+A4+D5", "F#4+A4+D5", "E4+G4+C5", "D4+G4+B4", "D4+F4+Bb4", "E4+G4+C5"]) for a, d in ((0, 1.5), (1.5, 1.5), (3, 1))]
            + shift(score("F#4+A4+D5:1.5 F#4+A4+D5+F#5:2.3"), 0, 24), 17, 0.6, "888604000")
    s.stems["organ"] = rotary_over(s, 6.0)
    s.balance(dict(trumpet=-15.5, horn=-17.5, trombone=-19.5, tuba=-23, strings=-20.5, high=-22, snare=-20.5, tenor=-22, bass=-19, cymbal=-24, crowd=-26,
                   perc=-27, bells=-22.5, organ=-25, sub=-20.5, pad=-23, timpani=-21.5), EQS)
    return s


def calm():
    """Nobody near: wide chords like snow light, a few bells and one far horn. 18 bars at 72 beats a minute, once, and then a
    long rest. It comes out of nothing, opens twice (bars 8 and 13) and leaves again; low strings only join the open places."""
    s = Song("music.calm", 40000, 18, loop=False, tail=5.0)
    s.pads(score("D3+A3+E4:8 | Bb2+F3+D4+A4:4 | A2+F3+C4+G4:4 | G2+D3+Bb3+A4:4 | C3+G3+D4+E4:4 | D3+A3+E4+F4:4 | A2+E3+C4+G4:4 |"
                 "Bb2+F3+D4+A4:4 | F3+C4+G4+A4:4 | G2+D3+Bb3+F4:4 | A2+E3+G3+D4:4 | D3+A3+E4+F#4:4 | B2+F#3+D4+A4:4 | G2+D3+B3+F#4:4 | A2+E3+B3+C#4:4 |"
                 "Bb2+F3+D4+E4:4 | D3+A3+D4+E4:4"), 1, 0.9, 2.0, 2.8, tilt=-7.5, top=5200)
    s.shade("pad", (1, -40), (1.4, -20), (2.6, -6), (6, -5), (8.6, 0), (11, -7), (13.4, 0), (16, -4), (18, -8), (19.6, -14))
    # the light on the snow: the same chords two octaves up, hardly more than breath
    s.pads(score("A5+E6:8 | A5+D6:4 | G5+C6:4 | A5+D6:4 | G5+E6:4 | A5+F6:4 | G5+C6:4 | A5+D6:4 | A5+G6:4 | F5+D6:4 | G5+D6:4 | A5+F#6:4 | A5+D6:4 | B5+F#6:4 |"
                 "B5+C#6:4 | A5+E6:4 | A5+D6+E6:4"), 1, 0.9, 2.6, 3.4, tilt=-5.0, top=12000, stem="air")
    s.shade("air", (1, -40), (3.5, -9), (6, -8), (8.6, -1), (11, -9), (13.6, 0), (17, -3), (19.6, -12))
    s.bells(score("r:4 | D5:1.5 A5:1.5 G5 | r F5:1.5 A5:1.5 | C6:2 G5:2 | Bb5:1.5 A5:1.5 F5 | E5:4 | r:8 | F5:1.5 D6:2.5 | r:4 | D5:.5 F5:.5 Bb5 A5:2 | r:4 |"
                  "F#5:1.5 A5:1.5 E6 | r:4 | B5:1.5 F#5:1.5 D6 | C#6:4 | D5:1.5 A5:1.5 E5 | D6:4"), 1, 0.74, 0.5, 0.55, seconds=2.4)
    s.play("horn", "horn.soft", score("r:20 | r:4 | A4:3 C5 | B4:2 G4:2 | D5:3 C5 | A4:3 G4 | Bb4:2 D5 C5 | D5:2 E5:1.8 r:.2"), 1, 0.7, players=2, swell=(-4, 1), release=0.5, hold=0.98)
    s.play("horn", "horn.soft", score("A4:4 | F#4:3 A4 | B4:3 D5 | C#5:3.6 r:.4"), 13, 0.6, players=1, swell=(-3, 0), release=0.5)
    s.shade("horn", (6.9, -3), (8.6, 0), (10.5, -5), (12.9, -1), (14, 0), (17, -5))
    s.play("high", "violin.sus", score("F#5:3 E5 | D5:3 F#5 | B5:3 A5 | E5:3.6 r:.4 | D5:3 E5 | A5:4"), 13, 0.66, bite=False, swell=(-5, 1), release=0.7, hold=1.0)
    s.shade("high", (13, -5), (15.2, 0), (17, -4), (19, -10))
    s.play("strings", "cello.sus", score("D3:4 A2:4 | Bb2:4 F3:4 | G2:4 A2:4 | D3:4 B2:4 | G2:4 A2:4 | Bb2:4 D3:4"), 7, 0.55, bite=False, swell=(-6, 0), release=0.9, hold=1.0)
    s.play("strings", "cello.sus", score("D3:4 A2:4 | Bb2:4 r:4 | r:4 A2:4 | D3:4 B2:4 | G2:4 A2:4 | Bb2:4 D3:4"), 7, 0.5, bite=False, swell=(-8, 0), release=1.1, hold=1.0, octave=-1, players=1)
    s.shade("strings", (7, -8), (8.8, 0), (10.6, -9), (12, -7), (13.8, 0), (16, -3), (18.5, -10))
    s.bass(score("D2:4 A1:4 | Bb1:4 r:4 | r:4 A1:4 | D2:4 B1:4 | G1:4 A1:4 | Bb1:4 D2:4"), 7, 0.7, 0.2, 0.95, soft=0.8)
    s.shade("sub", (7, -14), (8.8, 0), (10, -8), (12, -8), (13.6, 0), (16, -4), (18.5, -12))
    s.play("timpani", "timpani.roll", score("A2:4"), 12, 0.5, swell=(-18, -3), hold=0.98, release=0.8)
    s.balance(dict(horn=-21.5, high=-22.5, strings=-22, bells=-20.5, sub=-29, pad=-18.5, air=-29, timpani=-28), EQS)
    return s


TENSE = "D3+A3+C4+F4 D3+A3+C4+F4 D3+Bb3+D4+F4 D3+Bb3+D4+F4 G2+Bb3+D4+G4 G2+Bb3+D4+G4 A2+A3+C#4+E4 A2+A3+C#4+G4".split()
TENSE2 = "D3+A3+C4+F4 D3+A3+D4+F4 Bb2+F3+D4+F4 Bb2+F3+D4+F4 C3+G3+C4+E4 C3+G3+E4+G4 Eb3+G3+Bb3+Eb4 A2+G3+C#4+E4".split()


def tension(layer):
    """Late game. Four layers of the same 24 bars at 120 beats a minute; the engine fades them in one after another."""
    s = Song("music.tension", 24000, 24)
    s.r = rng(f"music.tension.{layer}")
    chords = TENSE + TENSE2 + TENSE
    roots = [c.split("+")[0] for c in chords]
    if layer == "pulse":        # a heartbeat, a drone, ice ticking
        s.basses("a..a............ a..a..........2. " * 12, 1, 1.0)
        s.pads([x for b, c in enumerate(chords) for x in shift(score(c + ":4"), 0, 4 * b)], 1, 0.8, 0.6, 0.9, tilt=-10, top=2200)
        s.bass(bars([r.replace("3", "2").replace("Bb2", "Bb1").replace("G2", "G1").replace("A2", "A1") for r in roots], "*:3.8 r:.2"), 1, 0.8, 0.25)
        s.hits("..k...k...k...k. ..k...k...k..kk. " * 12, 1, 0.45)
        s.bells(score("A5:8 r:8 F6:8 r:8 E6:8 r:8 " * 2), 1, 0.5, 0.55, 0.4)
        levels = dict(bass=-19, pad=-24, sub=-21, perc=-31, bells=-29)
    elif layer == "drive":      # bows and sticks start to run
        s.play("strings", "cello.spic", bars(roots, "*>:.5 *:.5 *:.5 *>:.5 *:.5 *:.5 *>:.5 *:.5"), 1, 0.86)
        s.play("strings", "viola.spic", ostinato(chords, "1213121312131213"), 1, 0.76)
        s.snare("o,,o,,o,o,,o,,o, o,,o,,o,o,,oo,dd " * 12, 1, 0.7, 3)
        s.hits("..v...v...v...v. " * 24, 1, 0.55)
        levels = dict(strings=-18.5, snare=-24.5, perc=-29)
    elif layer == "brass":      # weight and warning
        low = [(4 * b + a, d, m, acc) for b, c in enumerate(chords) for a, d, m, acc in ([(0, 3.6, score(c)[0][2][1:], 0)] if b % 2 == 0 else [(0, 1.5, score(c)[0][2][1:], 1), (1.5, 1.5, score(c)[0][2][1:], 1), (3, 0.9, score(c)[0][2][1:], 1)])]
        s.play("trombone", "trombone.sus", low, 1, 0.8, swell=(-7, 1), hold=0.92)
        s.play("tuba", "tuba.stac", bars([r.replace("3", "2") for r in roots], "*>:1.5 *>:1.5 *>"), 1, 0.85, hold=0.6)
        s.play("horn", "horn.sus", score("r:8 | D4:1.5 F4:1.5 E4 | D4:3 r | r:8 | D5:1.5 C5:1.5 Bb4 | A4:3 r |" * 3), 1, 0.86, players=3, swell=(-2, 1))
        s.play("high", "violin.trem", score("A5:8 | Bb5:8 | G5:8 | A5:4 C#6:3.8 r:.2 | A5:8 | F5:8 | G5:8 | Eb5:4 E5:3.8 r:.2 | D6:8 | D6:8 | Bb5:8 | A5:4 C#6:3.8 r:.2"), 1, 0.72, bite=False, swell=(-4, 2), release=0.2)
        for b in (8, 16, 24):
            s.play("timpani", "timpani.roll", score("A2:4"), b, 0.85, swell=(-14, 0), hold=0.98)
        s.play("timpani", "timpani.sus", score("D3>:16 G2:8 r:8 " * 3), 1, 0.85, hold=0.4)
        levels = dict(trombone=-18.5, tuba=-23, horn=-19, high=-23.5, timpani=-22)
    else:                       # the last circle: the full drumline and the motif at double speed
        motif = "D5>:.75 A5>:.75 G5:.5 A5:.5 C6:.5 B5> | r:4 |"
        s.play("trumpet", "trumpet.sus", score(motif + "D5>:.75 F5>:.75 Bb5:.5 A5:.5 F5:.5 D5> | r:4 | G4>:.75 D5>:.75 C5:.5 Bb4:.5 D5:.5 G5> | r:4 | A4>:.75 E5>:.75 G5:.5 A5:2 | r:4 |"
                                               + motif + "D5>:.75 F5>:.75 Bb5:.5 A5:.5 F5:.5 D5> | r:4 | E5>:.75 G5>:.75 C6:.5 G5:.5 E5:.5 C5> | r:4 | Eb5>:.75 G5>:.75 Bb5:.5 G5:2 | E5>:.75 G5>:.75 A5:.5 C#6:2 |"
                                               + motif + "D5>:.75 F5>:.75 Bb5:.5 A5:.5 F5:.5 D5> | r:4 | G4>:.75 D5>:.75 C5:.5 Bb4:.5 D5:.5 G5> | r:4 | A4>:.75 E5>:.75 G5:.5 A5:2 | A5>:.75 G5>:.75 E5:.5 C#5:2"), 1, 0.96)
        s.snare("Xo,oXo,oo,ooXo,d Xo,oXoddo,XoXodd XooXooXoXooXooXo XooXooXoddddXdXd " * 6, 1, 0.95)
        s.basses("A..A..A...1.A... A..A..A.4321A... A..A..A...1.A... A..A..A.5432A.1. " * 6, 1)
        s.tenors("1..2..3.2.3.4... ..1.2.3.4.3.2.1. 1.2.3.1.2.3.1.2. 1122334433221122 " * 6, 1, 0.9)
        s.hits("C...........k... ....k.......k... c...k.......k... ....k.......k... " * 6, 1, 0.9)
        s.organ([x for b, c in enumerate(chords) for x in shift(score("+".join(c.split("+")[1:]) + ":1.5 " + "+".join(c.split("+")[1:]) + ":1.5 " + "+".join(c.split("+")[1:])), 0, 4 * b)], 1, 0.7, "886600000", 0.8)
        s.stems["organ"] = rotary_over(s, 6.0)
        levels = dict(trumpet=-18, snare=-20.5, bass=-20, tenor=-21.5, cymbal=-25.5, perc=-28, organ=-26)
    s.balance(levels, EQS)
    return s


def victory():
    """Last husky standing: the theme in the major, and home."""
    s = Song("music.victory", 26880, 7, loop=False, tail=2.6)
    top = score("D4>:1.5 A4>:1.5 G4 | B4:.5 D5:.5 C#5> A4:.5 F#4:1.5 | G4>:1.5 D5>:1.5 E5 | F#5>:1.5 E5>:1.5 C#5 | D5>:1.5 F5>:.5 E5>:1.5 G5:.5 | F#5>:4.6")
    low = score("A3:1.5 F#4:1.5 D4 | G4:.5 B4:.5 A4 F#4:.5 D4:1.5 | B3:1.5 B4:1.5 B4 | D5:1.5 C#5:1.5 A4 | Bb4:1.5 Bb4:.5 C5:1.5 C5:.5 | A4+D5:4.6")
    ch = score("A3+D4+F#4:4 | G3+B3+D4:4 | B3+D4+G4:4 | A3+D4+E4:1.5 A3+C#4+E4:2.5 | Bb3+D4+F4:2 C4+E4+G4:2 | A3+D4+F#4:4.6")
    root = score("D2>:1.5 D2:1.5 F#2 | G2>:1.5 G2:1.5 F#2 | E2>:1.5 E2:1.5 E2 | A2>:1.5 A2:1.5 A2 | Bb2>:2 C3>:2 | D2>:4.6")
    lead = 2.0   # beats before the band comes in
    at = lambda notes: shift(notes, 0, lead)
    s.roll(1, 2, 0.25, 1.0, per=8)
    s.organ(score("A4:.25 B4:.25 C#5:.25 D5:.25 E5:.25 F#5:.25 G5:.25 A5:.25"), 1, 0.9)
    s.sample("cymbal", "swell2", 1, 0, 0.7, 6, ends=lead)
    s.play("trumpet", "trumpet.sus", at(top), 1, 1.0, release=0.25)
    s.play("trumpet", "trumpet.sus", at(low), 1, 0.85, players=2, release=0.25)
    s.play("horn", "horn.sus", at(top), 1, 0.9, players=2, release=0.3)
    s.play("trombone", "trombone.sus", at(ch), 1, 0.85, release=0.3)
    s.play("tuba", "tuba.sus", at(root), 1, 0.9, release=0.3)
    s.bass(at(root), 1, 0.95)
    s.organ(at(ch), 1, 0.7, "888806004")
    s.organ(at(shift(top, 12)), 1, 0.45, "008600000")
    s.play("high", "violin.trem", at(score("D6:4 | B5:4 | B5:4 | A5:4 | Bb5:2 C6:2 | D6:4.6")), 1, 0.9, bite=False, swell=(-3, 1), release=0.35)
    s.play("strings", "viola.spic", at(ostinato(["D3+A3+D4+F#4", "D3+G3+B3+D4", "E3+G3+B3+E4", "E3+A3+C#4+E4"], "0120213102120312")), 1, 0.85)
    s.bells(at(score("r:20 D6:.25 F#6:.25 A6:.25 D6:.25 F#6:.25 A6:.25 D7:1")), 1, 0.9)
    s.play("timpani", "timpani.sus", at(score("D3>:4 G2:4 E3:4 A2:4 Bb2>:2 C3>:2 D3>:4")), 1, 0.9, hold=1.0)
    s.play("timpani", "timpani.roll", at(score("r:20 D3:4.4")), 1, 0.8, swell=(-6, -2), release=0.5)
    s.snare("........ Xo,oXo,oo,ooXo,d Xo,oXoddo,XoXodd XooXooXooXooXodd XooXooXoXdXdXdXd X..dX.o.X..dXdXd X..............", 1)
    s.basses("........ A..A..A...1.A... A..A..A.4321A... A..A..A...1.A... A.....A.....A.A. A.......A....... A..............", 1)
    s.tenors("........ 1..2..3.2.3.4... ..1.2.3.4.3.2.1. 1..2..3.2.3.4... 1.....2.....3344 1..12...3..34... 1..............", 1, 0.85)
    s.hits("........ C...p.......p... ....p.......p... C...p.......p... ....p.......p... s.....s.C.....s. C..p..p..p..p.pp ppp.p.p..p......", 1)
    s.stems["organ"] = rotary_over(s, 6.2)
    s.balance(dict(trumpet=-15, horn=-18.5, trombone=-19, tuba=-22, strings=-23, high=-22, snare=-19, tenor=-21, bass=-18.5, cymbal=-23, crowd=-23, bells=-23,
                   organ=-22, sub=-21, timpani=-21), EQS)
    return s


def stinger_victory():
    s = Song("stinger.victory", 24000, 1, loop=False, tail=2.2)
    s.roll(1, 1, 0.4, 1.0)
    s.organ(score("A4:.25 D5:.25 F#5:.25 A5:.25 | D4+A4+D5+F#5:3"), 1, 0.8, "888806004")
    s.play("trumpet", "trumpet.sus", score("r A4>:.5 D5>:2.6"), 1, 1.0, release=0.4)
    s.play("trumpet", "trumpet.sus", score("r F#4:.5 A4>:2.6"), 1, 0.85, players=2, release=0.4)
    s.play("horn", "horn.sus", score("r D4:.5 F#4+A4>:2.6"), 1, 0.9, players=2, release=0.4)
    s.play("trombone", "trombone.sus", score("r A3+D4:.5 A3+D4>:2.6"), 1, 0.9, release=0.4)
    s.bass(score("r A2:.5 D2>:2.6"), 1)
    s.hits("....p.C.p.pp.pp.", 1)
    s.basses("....1.A.", 1)
    s.bells(score("r:1.5 D6:.25 F#6:.25 A6:.25 D7:1"), 1, 0.9)
    s.stems["organ"] = rotary_over(s, 6.2)
    s.balance(dict(trumpet=-15, horn=-18.5, trombone=-19, bass=-18, snare=-20, cymbal=-22, crowd=-23, bells=-22, organ=-21, sub=-21), EQS)
    return s


def stinger_defeat():
    """Sent home, but not sad about it: the motif walks back down."""
    s = Song("stinger.defeat", 33600, 1, loop=False, tail=2.6)
    s.play("horn", "horn.soft", score("A4>:1 G4:.5 F4:.5 E4 | D4:2"), 1, 0.74, players=3, release=0.5)
    s.play("strings", "cello.sus", score("D3:1 | C3:1 | A2:1 | D3:2"), 1, 0.7, bite=False, release=0.6, players=1)
    s.play("trombone", "trombone.sus", score("F3+A3:1 | E3+G3:1 | E3+C#4:1 | D3+A3:2"), 1, 0.5, bite=False, players=1, release=0.6)
    s.bells(score("r:3 A5:.33 F5:.33 D5:1"), 1, 0.7)
    s.bass(score("D2:1 C2:1 A1:1 D2:2"), 1, 0.7, 0.4)
    s.basses("a...........A...", 1)
    s.balance(dict(horn=-18, strings=-23, trombone=-23, bells=-22, sub=-22, bass=-19), EQS)
    return s


# a full band is loud in the middle: a little more floor and air around it
OPEN = [("low", 110, 0.7, 2.0), ("peak", 650, 0.6, -1.6), ("high", 3500, 0.7, 1.4), ("high", 7500, 0.7, 1.4)]
MIX = {"music.menu": (menu, -15.0, OPEN), "music.lobby": (lobby, -17.0, OPEN[1:]),
       "music.airship": (airship, -15.5, OPEN), "music.calm": (calm, -20.0, [("high", 6000, 0.7, 1.0)]),
       "music.victory": (victory, -14.5, OPEN), "stinger.victory": (stinger_victory, -14.5, OPEN),
       "stinger.defeat": (stinger_defeat, -17.0, [])}
for _l in ("pulse", "drive", "brass", "final"):
    MIX[f"music.tension.{_l}"] = (lambda l=_l: tension(l), None, [("high", 7000, 0.7, 1.0)])


def render(name):
    """Mixed and mastered, stereo. The tension layers keep their written balance so that they add up as intended."""
    make, lufs, tilt = MIX[name]
    s = make()
    x = s.glue(s.mix(SENDS))
    if lufs is None:
        return limit(eq(hp(x, 26, 2, circ=True), *tilt, circ=True) * db(1.0), db(-3), circ=True)
    x = s.master(x, lufs, tilt=tilt)
    return x if s.loop else fade(x, 0.0005, 0.6)


for _n, (_f, _lufs, _) in MIX.items():
    _loop = _n in ("music.menu", "music.lobby", "music.airship") or "tension" in _n
    add(_n, (lambda v, r, n=_n: render(n)), 1, "music" if _n.startswith("music") else "stinger", 0.0, trimmed=False, jitter=0.0, priority=100, stream=True,
        **(dict(loop=True) if _loop else {}))
