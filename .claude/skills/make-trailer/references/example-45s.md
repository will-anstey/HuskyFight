# The finished trailer as a model

45.000 seconds, 2,700 pictures, 43 shots, 3840 x 2160 at 60 pictures a second. This is what the plan (`trailer/DIRECTION.md`) held, with what was really filmed. Take the structure, not the
content: a second trailer that repeats it is no news. Contents: idea, grid and bars, words, roll call, the shots with their cameras, look, who did what, time.

## The idea

A snow day at Northeastern. Classes are canceled, the fight is on. It starts deadpan and quiet like a campus film, an airship slides into the picture, forty students jump, and from the first drop on every
picture lands on a beat. The Husky is the hero: first out of the airship, first to find something, last one standing. The arc is quiet, jump, silence, roll call, one flight through the open buildings, storm, duel, title.
Tone: confident, fast, warm, a bit cheeky, like a sports film made by students who love their campus.

## Grid and bars

170.667 beats a minute, 4/4. Bar n starts at (n - 1) x 1.40625 s. Beat 0.3515625 s, sixteenth 0.08789 s. One bar is 84.375 pictures, a cut at time t is at picture round(t x 60).

| Bars | Time | Music | Picture |
|---|---|---|---|
| 1-2 | 0.000 | Cold air, far arena organ, one deep hit on 1 | Snowed-in campus from the air. The airship slides in over our heads |
| 3-4 | 2.813 | Pulse wakes up | Along the deck of the airship, all thirteen side by side |
| 5 | 5.625 | Build, snares | The Husky jumps, everybody follows |
| 6 | 7.031 | Build | Skydive, close, campus below |
| 7 | 8.438 | Riser | Gliders open, down between the buildings |
| 8 | 9.844 | Beats 1-2 landing, beats 3-4 near silence | First find in golden light |
| 9-16 | 11.250 | First drop, accents on 1 and 3 of every bar | Roll call, 13 characters |
| 17-20 | 22.500 | Half time, wide chords | One flight through the open buildings |
| 21-22 | 28.125 | Second drop, a tone higher | Trains |
| 23-24 | 30.938 | | The Nor'easter, then a leap through glass |
| 25-26 | 33.750 | | Night fight, then four shots of one beat |
| 27-28 | 36.563 | Everything stops on 28.3, silence on 28.4 | The duel. The puck flies at us in slow motion, black |
| 29-30 | 39.375 | The biggest hit, theme in major | The Husky howls. HUSKYFIGHT |
| 31-32 | 42.188 | Last phrase, tail to silence | Group picture, end card. Black at 45.000 |

## Words

Nothing else was written on the screen.

- 1-2: NORTHEASTERN UNIVERSITY / BOSTON, then CLASSES ARE CANCELED.
- 3-7: 40 STUDENTS. 0 GEAR. 1 CAMPUS. Giant numerals with the word beside them. 8.3: DECLARE YOUR MAJOR.
- 9-16: name cards, below.
- 17: EVERY BUILDING. EVERY FLOOR. The places themselves are real three-dimensional letters that stand in the rooms.
- 22: MIND THE TRAINS. 23.2: OUTRUN THE NOR’EASTER. 26: LOOT EVERYTHING. (one piece per shot)
- 27: 1 TOP DOG. (the fourth numeral, answers bars 3-7)
- 29: HUSKYFIGHT, then FORTY STUDENTS. ONE NOR’EASTER.
- 31: A CAMPUS BATTLE ROYALE, SOLO VS BOTS / LAN MULTIPLAYER / FOR MAC, small: Unofficial and fan-made. Not affiliated with Northeastern University.

## Roll call

Full pictures for the three stars, slanted split screens for the pairs: the left half slams in on beat 1, the right one on beat 3, both stay to the end of the bar, so every name can be read. In each: a moment of action, then nearly
frozen (2 to 4 % speed) while the camera glides on, the name behind or beside them in their colour. The names are the skin names of the game.

| Bar | Who | Name / line | Action |
|---|---|---|---|
| 9 | husky | TOP DOG / FIRST OF THE PACK | bursts out of the snow on the brick wall of Krentzman Quad |
| 10 | hockey | ROAD TRIP / NORTHEASTERN HOCKEY | hockey stop in Matthews Arena, a wall of ice in the air |
| 11 | cos, coe | PEER REVIEWED, LOAD BEARING | down the stair of ISEC; lands under the 12 ton crane in EXP |
| 12 | khoury, bouve | MERGE CONFLICT, ON ROUNDS | dives through a server room; jumps off the basketball court |
| 13 | aoun | PRESIDENT AOUN / OFFICE OF THE PRESIDENT | walks calmly through the chaos |
| 14 | cssh, camd | PRIMARY SOURCE, FINAL CRIT | reads on while books burst; shirt cannon in the studio |
| 15 | dmsb, cps | ELEVATOR PITCH, SECOND SHIFT | elevator doors open, snow hits, not impressed; food fight |
| 16 | law, mills | MOOT POINT, COAST TO COAST | gavel in the moot court; dives for the bed on the 16th floor |

## The shots as filmed

Camera at the start > at the end, `[x, y, z]`, look `[yaw, pitch]`, a point, or a person. "on" means it travels along. All with `season: "snowDay"`, `day: 358`.

| Shot | Camera | Light | What happens when |
|---|---|---|---|
| s01_campus (2 bars) | [-338, 112, 338] > [-329.5, 112.8, 328.6], [42, -6] > [42, -3.7], fov 54 > 63 | 8.8, clouds 0.3 | Postcard for one beat, gondola in at 0.25 s, the whole ship at 2.55. `ship: { from: [-555.3, 114, 545.7], to: [69.9, 114, -101.7], speed: 36, t: -8.313 }` |
| s03_deck (2 bars) | on airship, [0.95, 1.36, 4.12] > [0.06, 1.38, -0.1], fov 47 | 8.7 | A face goes by on every beat, the Husky last, turns to us |
| s05_jump | on airship, [1.55, 1.3, 0.2] > [-7.8, -5.5, 0.4], husky, fov 70 | 9.6 | Feet leave the edge at 0.12, we go over it behind him |
| s06_dive | on husky, [-1.1, 3.6, 0.8] > [-0.2, 2.1, 1.5], fov 66 | 9.7, snowfall 0.35 | Swings round his head from above to the front |
| s07_gliders | on husky, [1.25, 2.75, -3.5] > [0.4, 2.05, -2.1], fov 64 | 9.7 | Gliders snap open on beat 1, round the corner of Richards Hall |
| s08_landing (half) | [7.57, 0.11, -138.85], husky+0.92, fov 54 | 9.8 | Impact at 0.03, fast to 0.2, then 25 % speed like a poster |
| s08_loot (half) | [19.98, 1.27, -131.5], [180, 9.2], fov 45 | 9.8, exposure 0.4 | From inside a locker: door open by 0.1, gold on his face |
| s09_husky | [7.75, 0.72, -148.25] > [6.7, 2.34, -146.2], fov 56 > 39 | 9.9, clouds 0.2 | Bursts out of the snow at 0, frozen 0.34 to 1.24 |
| s10_hockey | [343.6, -1.84, -249.3] > [343.2, -1.72, -250.4], fov 50 | exposure 0.78 | Hockey stop at 0.35, frozen 0.43 to 1.25 |
| s11_cos | [132.35, 0.62, 153.75] > [131.9, 0.91, 154.4], fov 46 > 35 | 15.5 | Fires at 0.32 |
| s11_coe (half) | [94.68, 0.53, 214.2] > [94.4, 0.81, 215.5], fov 52 > 39 | 15.6 | Lands at 0.13 |
| s12_khoury | [-331.5, 12.8, 68.8] > [-331.15, 13.1, 68.55], fov 62 > 48 | exposure 0.7 | Dives at us, frozen from 0.39 |
| s12_bouve (half) | [-166.8, 5.9, -160.9] > [-166.7, 5.9, -160.1], fov 46 > 41 | 16.3 | Slush bomb leaves the hand at 0.03 |
| s13_aoun | [11.8, 0.8, -131.9] > [10.9, 0.9, -133.6], aoun+1.1, fov 26 | 16.75, clouds 0.45, snowfall 0.55 | Everybody else flies, he walks |
| s14_cssh | [50.1, -2.75, 91] > [50.5, -2.6, 91.7], fov 38 | 15.6 | Shelves burst at 0.35 |
| s14_camd (half) | [-169.3, 2, 281.8] > [-168.8, 2.2, 282.4], fov 41 | 15.5 | Cannon at 0.18 |
| s15_dmsb | [123.3, 0.9, 157.4] > [121.9, 1.25, 158.9], fov 34 | 15.6 | Doors on beat 1, volley on beat 2 |
| s15_cps (half) | [-138.7, 1.6, -262.9] > [-139, 1.7, -263.9], fov 42 | 15.6 | Frozen before the throw at 0.25 |
| s16_law | [-162.1, 2.2, 35] > [-161.4, 2.9, 34.2], fov 33 | 15.6 | Gavel at 0.35, the scales become a halo |
| s16_mills (half) | [-293.4, 50.6, 14.7] > [-293.7, 50.7, 14.3], fov 50 | 16.6 | Seen from the pillow |
| s17 to s20 (8 halves) | Snell, Curry, ISEC, EXP, Marino, Stetson East, a dorm in West Village H, out of the window | 8 to 9.2 or 15.5 to 15.8, whichever sends sun into the room | See below |
| s21_train | [-100.8, 0.8, -120.9] > [-101, 0.6, -120.5], [203, 4], fov 66 | 15.72, clouds 0.22 | A tram half a metre before the lens, its end uncovers the fight on beat 3 |
| s22_track | [-8.4, 0.3, -163] > [-8.9, 0.4, -162.6], fov 27 | 16.35 | Dances on the rails, dives aside just before beat 4 |
| s23_wall (half) | [-60, 97.4, 438.7] > [-60.6, 105, 455.6], [2, -2], fov 40 | 0.5 (moon), clouds 0, speed 3 | `storm: { center: [-67.5, 654.9], radius: [[-0.3, 660], [1, 399]] }` |
| s23_storm (half) | [-162, 0.94, 201.9] > [-165.8, 0.88, 200.9], [105, 11.7], fov 60 | 12.8, clouds 0.1, exposure 0.27, speed 3 | `storm: { center: [-393.8, 139.9], radius: [[-0.3, 663.5], [1, 387.5]] }`, the pack runs past us |
| s24_glass | [43.4, 1.35, 4.6] > [40, 0.62, 6.15], fov 60 | 16.8, snowfall 1 | A pane of Curry breaks on beat 1, slow 0.17 to 0.93, feet down on beat 4 |
| s25_night | [25, 6.1, 134.9] > [35.6, 6.1, 145.9], fov 62 | 21.5, snowfall 0.7 | We race beside the Husky over the Arc Bridge |
| s26_tee, chest, icicle, stick (one beat each) | Curry, stacks of Snell, tram stop (fov 13.5), in front of Ell Hall | 21.5 | One gag each |
| s27_husky, s27_hockey (halves) | [15.6, 1.4, -123] and [17.3, 1.45, -120.1], fov 33 | 21.5, last storm circle, radius 12 round [15.9, -121.3] | Tight portraits, mirrored |
| s28_puck | [14.8, 1.45, -123.5] > [15.5, 0.83, -121.8], fov 36 | the same | Slap shot on beat 2, puck nearly still on beat 3, black on beat 4 |
| s29_howl (2 bars) | [-291.6, 54.8, 28.6] > [-292.9, 54.8, 28.3], fov 50 | 7.35, pink | On the roof of West Village H, paper everywhere |
| s31_group (2 bars) | [-297.2, 54.5, 29] > [-297.7, 54, 29.3], [62, 6.2], fov 40 | 7.38 | All thirteen, then the squeaky toy flies in |

**The flight (17 to 20)** reads as one take although it has eight. The camera leaves every room *through a letter* (the gap of an L, the U, the C, the P, the O, between two letters), and the next shot begins inside a copy of the same letter at the same place
before the lens, with the same speed (13 to 20 m/s at the cut), roll (4 to 8 degrees, to alternating sides) and lens (fov 70 at the cut, 62 in the middle). So red walls fill both sides of the cut. In the middle of a room the camera slows down (11 m/s in Snell, 5 in the small dorm) and the lens gets longer, so that the word can be read: it
stays whole in the picture for about 0.45 s. A small script made these shot files from a list of words, places and ways, and checked that nothing is closer than 0.18 m.

## Look

- One day: crisp morning (bars 1 to 8), golden afternoon (9 to 16, the President at violet dusk), low sun through windows (17 to 20), orange street (21, 22), moonlight and dusk for the storm (23, 24), night (25 to 28), pink first light of the next morning (29 to 32).
- Winter, but never the flat grey of the presets. Warm rooms against blue windows. Rim light on everybody who gets a name.
- Black bars in the quiet opening, gone with the drop, back for the duel.
- Eyes on the upper third, wide lens for speed, long lens for portraits and trains.

## Who did what

Director (plan, film tool, all decisions), and helpers for: music, places, letters and flight, editor and titles (these four started first, 15 minutes after the request), then four stagers (opening and end; cards of bars 9 to 13; cards of bars 14 to 16 and the duel;
trains, storm and night), and sound. Late in the work one helper who had seen nothing before reviewed the whole film with fresh eyes, that was worth it. From the request to the finished files it took eleven hours of a night and a morning, waiting for usage limits and two
GPU timeouts included. Making everything again from finished sources was estimated at two hours, about one of it for the 4K takes.

## What would be better next time

- An address where to get the game on the end card.
- The game's own Husky with whole fingers (`husky-paws.md`), so that no copy is needed.
- A cut of 15 or 30 seconds and an upright one (1080 x 1920) planned from the start: hero in the middle third, words that fit.
