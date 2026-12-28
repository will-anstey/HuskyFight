# Music and sound

Everything was composed, played and mixed by programs in Python with numpy, on top of the workshop of the game in `Tools/audio` (`dsp`, `band`, `sheet`, `music.py`). Nobody can listen inside a script, so every
judgement is a measurement, and the user has to listen at the end. Contents: grid, motif, arc, instruments, mix, master, effects, measuring.

## Grid

48 kHz. A beat is a whole number of samples: 45 s and 32 bars give 170.6667 beats a minute and 16,875 samples to a beat, 67,500 to a bar. Choose other lengths so that this stays true. Every sound is placed by its *front*, exact to the
sample. Only claps, the marching line and hi-hats are played a few milliseconds loose, so that it breathes.

The composer writes `cues.json`: every hit, accent, light accent, start and end with time, bar and beat. The plan and the editor use it.

## Motif and harmony

The motif of the game: a rising fifth and a step back, D A G, in the rhythm 3+3+2. It appears in several sizes at once: over two bars in the opening, over one in the hook, over half a bar in the bass, over two beats in the last blows.
Repetition at different speeds makes it one piece.

D Dorian (opening and first drop), E Dorian for the second drop (a tone higher is the cheapest way to more energy), G major for the title. All melodies are our own. Hook of the first drop, one bar each, accents marked `>`:

```
9  D5>:1.5 A5>:1.5 G5        10 A5>:.5 C6:.5 B5> G5>:.5 E5:1.5     11 F5>:1.5 C6>:1.5 B5     12 A5>:3 E5:.5 F5:.5
14 G5>:1.5 D6>:1.5 C6        15 D6>:.5 F6:.5 E6> C6>:.5 A5:1.5     16 Bb5> A5:.5 G5> F5:.5 E5>
title  29 G4>:1.5 D5>:1.5 C5   30 E5>:.5 G5:.5 F#5> D5>:.5 B4:1.5  31 G5>:1.5 Bb5:.5 A5>:.5
```

Patterns, sixteen characters to a bar (x full, k a little less, o soft, g ghost): kick `x.......k.x.....`, every other bar `x.x.....k.x...o.`; snare `....x..g.g..x...`. Kick and snare on every beat would be a polka at this tempo.
Stabs of the band on 1 and 3 of every bar carry the cuts, never twice in a row with the same colour.

## Arc

Loudness per bar in the finished mix (LUFS): bars 1-2 -26 and -30, 3-4 -23, 5-7 -17, 8 -19, first drop -13 to -14, the calm bar of the President -18.5, flight -14 to -17, second drop -11.5 to -13, title -10.5, end -15 to -18. What makes a drop big is what comes before it: a stop of two beats with only cold air and two stick clicks (bar 8),
a bar with walking bass, vibraphone and finger snaps in the middle of the first drop (13), black and silence for the last beat before the title (28.4). Leave tails out of a silence: gate the rooms too.
Then half time and wide chords for the flight (17-20): it feels slower without changing the tempo.

## Instruments

Samples of VSCO 2 Community Edition and the Versilian Community Sample Library (both CC0, loaded by `Tools/audio/fetch_samples.py`, the folder goes into `HF_SAMPLES`): brass, strings, timpani, marching drums. Everything else is calculated: arena organ with drawbars and a rotating
speaker (the signature sound), sub, reese and growl bass, saw walls, kit, risers, reversed cymbals, wind. Curves that make overtones run at four times the sample rate.

Layering: under every played part lies a quiet synthetic edge with a hard front (hook, stabs, lead), so that it is heard on a phone. The sub leans on its octave for the same reason.

## Mix

- One lead at a time. Everybody else gives way *only in the bands in which the lead has something to say* (bands of hearing from 260 Hz to 7 kHz, every 11 ms): the lead stands 3 dB above the rest in the first drop, 6 in the break, 8 in the second. At most 2 to 10 dB less, by part.
- Kick and snare push the others down: sub 14 and 5 dB, reese 9 and 4, pads 6 and 5, stabs 0 and 1. Down in 2.5 ms, back in about 100.
- Levels are measured, not guessed: the loudest 400 ms of every part in LUFS. Kick -11.5, snare -12.5, sub -12.6, hook -11.5, trumpets -13, stabs -17, reese -17, strings -26, pads -27.
- Three rooms: plate 1.5 s, arena 3 s, booth 0.4 s. Low end mono. Stereo narrow (0.9) in the first drop, wide (1.45) in the second.
- Stems: drums, bass, music. The effects make bass and music step back, never the drums.
- Master of the music: gentle tone correction, glue 1.5 to 1 from -15 dB, soft clipping, limiter with true peaks (four times oversampling) at -1.75 dB, -12.8 LUFS. The final mix is brought to -14 afterwards.

## Effects

A second program reads the edit file, the `events` of the takes and a hand-written list of cues, and mixes them with the stems. Takes tell it about steps, shots, hits, glass, doors, with place and distance, and it plays the sounds of the game's own bank (`Assets/audio`) for them.
By hand come: wind, airship, whooshes for every entrance of a title or picture, hits of cards, crowd, howl, trains, storm, glass, the slow puck, confetti. All of these were calculated, none downloaded.

    { at: "24", sound: "glass.wall", gain: 9, pan: 0.2, note: "why" }                     a cue by hand
    { event: "s24_glass landingPuff", ... }                                                the moment comes from the take
    s25_night: { level: -7, most: { shot: 9, impact: 3, footstep: 3 }, drop: ["glassBroken"] }   how a shot's own events are treated

Rules that mattered:

- `gain` 0 is the same loudness for every sound (-20 LUFS in the loudest eighth of a second). Then numbers mean something.
- An event that lies within 45 ms of its planned beat is moved onto it, otherwise onto the nearest sixteenth. The eye forgives that, the ear does not.
- **Thin out.** At most so many shots and steps a second, everything of a take 7 dB below the music as a whole, and what nobody would hear is dropped: it is only fog.
- Every scene has its room (outdoors, hall, arena, gym). At a cut to another place the old one is choked within 20 to 80 ms. A few things may ring on.
- A blow whose low part works against the music at that moment is turned round (phase).
- Effects step back under kick and snare: 8 dB below 150 Hz, 3.5 dB above 1 kHz.
- In slow motion the sound stretches as well: lower, longer, muffled, then the silence.
- Humour lives in the sound: a tap of nervous sticks, a lift bell in the middle of the chaos, a squeaky toy at the very end.

## Final values

48 kHz, 24 bit, exactly the length of the film. **-14 LUFS** (what YouTube plays), **true peak at most -1 dBTP in the finished mp4** (so aim for -1.4 in the wav), low end below 110 Hz mono, nothing left at the last sample.
In the silence before the title every sample is 0.

## Measuring instead of listening

- Every planned blow against the grid: front within 5 ms.
- Loudness per bar for music, effects and both: does the arc look like the plan?
- For every cue: is there a band in which it stands 3 dB above the rest? If not, it is covered: louder, another pitch, or leave it out.
- Octaves against pink noise: no hole and no hill over 6 dB in the drops.
- Correlation of the channels in the low end, clicks at cuts, kick and snare against the effects.
- A sheet with waveform, spectrogram, cue points and loudness. Looking at it shows missing sounds at once.
- Then say plainly in the report that nobody has heard it yet.
