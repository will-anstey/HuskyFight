# Edit and titles

The editor puts the takes on the grid of the music, adds transitions, split screens, titles and the grade, and renders one master. The first trailer had a program of its own for that
(hf-cut, Swift and Metal, about 4,400 lines with all title designs). For a simple film ffmpeg or a short script is enough. Write your own editor when titles have to stand *behind* people,
change with the beat and carry the look of the game. Contents: principles, the edit file, transitions, titles, words on pictures, checks, memory.

## Principles

- **One text file describes the whole film** and everything else is made from it: picture, sound effects (they read clips and entrances) and checks.
- **Places are music, not seconds:** `"bar.beat.sixteenth"` from 1 with offsets, `"9"`, `"8.3"`, `"8.4.3"`, `"27-4f"` (f = pictures), `"8.3+0.05s"`. Lengths `"2 bars"`, `"1.5b"`, `"3x"`, `"12f"`.
- Sizes and offsets are units of a canvas of 3840 x 2160, whatever the output.
- An unknown key is an error with its place.
- Light is added up in linear light, movement has real blur. The colours of a take come out unchanged when nothing is applied: test that (`prove`).
- Fast looks: a sheet with two pictures for every beat, a sheet with the pictures around every cut, a plan that draws only places and boxes without the GPU.
- A final take wins over a draft, except when the draft is newer: then say so loudly.

## The edit file

```json
{ "length": "33", "takes": ["../build/takes/final", "../build/takes/draft"], "music": "../build/sound/mix.wav",
  "look": {"contrast": 1.03, "saturation": 1.03, "vignette": 0.14, "grain": 0.010, "glow": 0.05},
  "fade": [["1", 0], ["1+7f", 1], ["32.4", 1], ["33-3f", 0]],
  "bars": [["1", 277], ["9", 277], ["9+7f", 0, "expoOut"], ["27-4f", 0], ["27+8f", 200, "expoOut"], ["29-1f", 200], ["29", 0, "hold"]],
  "clips": [
    {"take": "s09_husky", "at": "9", "to": "10", "matte": {"small": 110}, "enter": {"kind": "slam"},
     "hits": {"on": [3], "punch": 0.03, "shake": 14, "fringe": 0.004}, "back": {"exposure": -0.7, "saturation": 0.75}},
    {"take": "s11_cos", "at": "11", "to": "12", "mask": {"side": "left"}, "offset": [-930, 0], "enter": {"kind": "push", "from": "left"}},
    {"take": "s11_coe", "at": "11", "to": "11.3", "in": "20f", "speed": 0, "ghost": {"ink": "coe"}, "mask": {"side": "right"}, "offset": [930, 0]},
    {"take": "s11_coe", "at": "11.3", "to": "12", "mask": {"side": "right"}, "offset": [930, 0], "enter": {"kind": "slam"}} ],
  "titles": [ {"style": "star", "at": "9", "to": "10", "first": "TOP", "second": "DOG", "lines": ["FIRST OF THE PACK"], "ink": "husky", "front": 1} ] }
```

- `bars`: the height of black bars at top and bottom. They are there in the quiet opening, open with the first drop, come back for the duel and vanish with the title. A cheap and strong device.
- `back`: another exposure or saturation for everything farther away than the matte. Darkening the background by 0.4 to 0.8 stops makes room for words and lifts the hero.
- `matte`: who may stand in front of the words. Limit it to a part of the picture, and ignore spots smaller than about 110 units, or every flake cuts a hole into the letters.
- `mask` and `ghost`: slanted split screens (lean 0.27, takes shifted by ± 930). While the left half already runs, the right one is only the silhouette of the second person in their colour, until it slams in on beat 3.
- `hits`: on a beat the picture jumps a little: scale 3 %, 14 units of shake, slight colour fringe.

## Transitions

Most cuts are plain cuts on a beat. Kinds that were used: `slam` (a jolt of scale and light), `whip` (sideways blur, always in the direction of the movement), `push` (halves of a split screen), `zoom`, `flash`, and
one `shatter` for the title: the last picture before it is black, then it breaks like glass.

- The change itself is exactly on the cut, its lead-in and tail lie around it.
- Light on a cut is more *exposure* of the new picture (2.9 times in the first picture, gone after five), never a white layer: that looks like fog.
- In quick succession (one beat per shot) use hardly any light, 0.1 to 0.25 of the normal strength, or the film flashes.
- Cut on movement, keep its direction. Big changes of direction belong on a bar line.

## Titles

The look is that of the game: SF Pro in weight 0.62 and width -0.2 (`HUDText.font(.heavy)`), capitals, tracking 1.2 %, slabs that lean 0.27 with thinner stripes behind them. Small lines in wide capitals with wide tracking (weight 0.4 to 0.56,
width +0.1 to +0.2). Colours: night 070C16, frost D3E8FF, snow F5F9FE, red D5152F, bright red FF4A5E, ice 7FD2FF, amber FFB02E; each character has their own in `Assets/characters/roster.json`.

Designs that worked:

| Design | How it moves |
|---|---|
| caption, notice | Small wide lines, fade with a slight drift. Quiet opening |
| count | Giant numerals 40, 0, 1, half as high as the picture, behind the people. The word beside them lands two beats later. The last one flies past the lens |
| star | One half of the name before the hero, the other behind them, slammed together (husky) or skidding in like skates (hockey) |
| card | Lower third of a half: first word plain, second on a slab in the colour of the person, below it the college in capitals of 69 units |
| calm | The President: no slab, no shake, thin line, large quiet letters |
| storm | Letters blow in with the wind, lean with every gust, and are torn off by the breaking glass |
| loot | EVERY / THING. grows with every shot of one beat |
| logo | HUSKY breaks out of the glass, FIGHT slams under it, a tagline of two halves with a gap for the hero |
| end | The group picture, small logo, what the game is, three claims on three beats, the disclaimer |

## Words on pictures: what was learned

- **Faces are holy.** No word over a face, in no picture. Let the editor check it: takes carry the place of every head.
- Words stay inside the middle 90 %. Only giant numerals may leave it.
- A name needs one second of standing still, everything else 0.6 s. A number is read once in full before anybody may step in front of it.
- White letters never behind flying snow. White on snow needs a shade, and shades are black, not dark blue.
- The dark behind words is there from the first picture after a cut to the last before the next. If it has to go within a shot, over 0.45 s, or it is seen as a flicker.
- A word lands on its beat, so it sets off about 4 pictures earlier. No word starts on the same picture as a cut.
- On an upright phone the film is seven centimetres wide: capitals of 49 units are 0.9 mm there, too small. 69 can be read.
- Contrast of letters on a slab at least 3.4 to 1; choose white or night accordingly.
- Real apostrophes (’), American spelling, exact names of the colleges (BOUVÉ, D’AMORE-MCKIM).
- The end card has to say what this is (A CAMPUS BATTLE ROYALE), for which machine, and that it is unofficial. An address where to get the game was missing the last time: ask for one.

## Checks the editor should make

Gaps and missing takes; takes shorter than their clip; final takes older than their draft; reading times; words outside the safe area; words in front of a face (head box from the take's `.json`, moved with scale and offset);
silhouettes without head or chest; contrast of letters.

## Memory: how the first version took the Mac to its limit

A decoded 4K picture has 66 MB. An `AVAssetReader` for each of 43 takes decodes ahead on its own: more than 20 GB went to the disk, and the film server beside it got a GPU timeout. What works:

- ProRes pictures stand for themselves. Read the table of places once (`makeSampleCursorAtFirstSampleInDecodeOrder`, `currentSampleStorageRange`), check that picture i stands at i/60 s, then read just the bytes of
  the picture you need with `pread` (`F_NOCACHE`) and decode it with **one `VTDecompressionSession` for all takes** (never more than two: 4K and drafts), synchronously, no queue. Pixel format `kCVPixelFormatType_4444AYpCbCr16`.
- For small outputs set `kVTDecompressionPropertyKey_ReducedResolutionDecode` (half, quarter, eighth).
- No `CVMetalTextureCache`, it holds pictures back.
- Before every picture count your own memory: wait above 3 GB, stop above 5 GB. The decoded pictures belong to `VTDecoderXPCService`, a helper that `footprint` and Activity Monitor do not show at your program: add it up.
- One command buffer per picture, at most two at a time, check each, stop at the first error, respect `trailer/build/PAUSE` and the locks of the film server.
- Stop the film server before the master is rendered.

Master: ProRes 422 HQ, 3840 x 2160, 60 pictures a second, tagged 1-13-1, with the sound of the mix. 45 s take about 5 GB.
