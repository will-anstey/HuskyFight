# Shots: writing, staging, judging

A shot was a file `trailer/shots/s<bar>_<name>.json5`: JSON with comments and keys without quotes. The format below worked for 43 very different shots, so begin with it.
Contents: space and time, keys of a shot, actors, things and light, examples, what makes a shot work, judging, traps.

## Space and time

Metres. **+X is east, +Y up, +Z south.** Yaw 0 looks north, 90 east, 180 south, 270 west; pitch up is positive; degrees. Outside `[x, z]` is the ground under the open sky, inside
buildings give all three numbers. A value that changes is a list of keys `[[time, value], [time, value, "ease"]]`, the ease describes the way to that key: linear smooth in out inout
hold expo back bounce elastic. Film time 0 is the cut into the shot, `length` the cut out of it. Game time may be negative: things happen before the shot starts.

## Keys of a shot

| key | default | |
|---|---|---|
| `note` | | one sentence: what the audience sees, what happens on which beat |
| `length` | one bar | seconds of film |
| `before`, `after` | 0.2 | extra film at both ends for transitions |
| `speed` | 1 | game seconds per second of film, may change. 0.03 is nearly frozen, 60 a time lapse |
| `preroll` | 1.5 | seconds of game that are drawn but not kept: actors run in, light settles |
| `simulate` | 0 | seconds of game before that, not drawn, for fights already going on |
| `seed` | 1 | other chances for fights, flakes and bursts |
| `shutter` | 0.5 | 1 is very soft, 0.2 hard and nervous |
| `exposure`, `loot`, `clear` | 1, true | brightness; loot on the campus; take loot away at a place |
| `matte` | | metres. What is nearer can stand in front of words. For every shot with a name card |
| `focus` | | `{ on: "husky", aperture: 1, limit: 1.4 }`, aperture in percent of the height: 0.5 soft, 1 clear, 2 strong |
| `sky` | | `season`, `day`, `hour`, `clouds`, `snow`, `snowfall`, `wind`, `drift`, `storm: { center, radius, inside }` |
| `camera` | | `{ keys: [{ t, at, look }], fov, roll, handheld, shakes: [{ t, power, decay }], on, lag }` |

**Sky.** Always write `day: 358` (all numbers in `spots.md` were taken with it: sunrise 7.3, sunset 16.1). The presets are overcast and flat. `clouds` 0.2 to 0.4 gives sun and long shadows.
Good hours: 8.6 to 9.9 clear and crisp, 15 to 15.7 golden with blue shadows, 16.0 to 16.3 orange along the street, 16.75 pink and violet, 21.5 night with lit windows.

**Camera.** The way through the keys is smooth and does not stop at them. `look` is a point, a direction `[yaw, pitch]`, or somebody: `"husky+1.6"` is 1.6 m above their feet. `fov` is vertical: 20 to 30
long lens, 40 portrait, 60 to 75 wide and fast. `handheld` 0.5 calm, 2 rough. With `on:` an actor, the airship or a train the camera travels along, and places are `[right, up, forward]`.

## Actors

**By the rules** (running, shooting, being hit): `{ skin: "husky", at: [x, z], yaw: 180, item: "blizzard", do: [...] }`. `do` starts things at a game time: `go` with `pace` walk (1.7 m/s) jog (3.6)
run (5.2) sprint (7.4), `stop: false` to run on, `look`, `turn` (how quickly), `hold: "fire"` with `for`, `item`, `emote`, `hit`, `push: [x, y, z]` in m/s, `place`. They aim at what
they look at. One step is 1/60 s of game time, so in very slow motion use keys.

**By keys** (choreography, jumps, posing): `keys: [{ t, at, yaw, jump, mode }]`. They are at these places at exactly these times, legs and arms follow. `jump: 1.2` means: get there in a jump that is 1.2 m high.
`mode` is `skydiving`, `gliding` or `airborne`. `clock: "film"` lets them live in film time. The emote `menu` is the hero pose of each character with their own prop. Skins: husky hockey aoun cos coe
khoury bouve dmsb camd cssh cps law mills.

**Crowds:** `[{ count: 14, around: [x, z], radius: 16, items: [...], health: 60 }]` are bots who fight each other.

## Things, light, effects

`props` (any mesh of the game or a file, with keys for place, turn, size, glow), `effects` (kind, t, at, vector, scale, `every`, `spread`), `lights` (at or on, color, power, range: 15 is a lamp, 60 a flash),
`items`, `containers` (`opens: 0.4`), `glass` (t, at, radius, towards), `doors`, `lifts`, `train: { line, at, t }` (its front is there at that time), `ship: { from, to, speed, t }`.

## Examples

Somebody runs up and fires in slow motion:

```js
{ note: "He runs up, stops and fires in slow motion.", length: 1.40625, speed: [[0, 1], [0.45, 1], [0.6, 0.15], [1.1, 0.15], [1.3, 1]],
  sky: { season: "snowDay", day: 358, time: "goldenHour" }, matte: 5.5, focus: { on: "husky", aperture: 1.2 },
  camera: { keys: [{ t: 0, at: [12.2, 1.2, -118.5], look: "husky+1.2" }, { t: 1.4, at: [13.6, 1.35, -118.9], look: "husky+1.45" }], fov: 40, handheld: 0.6, shakes: [{ t: 0.55, power: 0.6 }] },
  actors: [{ skin: "husky", item: "blizzard", at: [14, -127], yaw: 180, do: [{ t: -1, go: [14, -122], pace: "sprint" }, { t: 0.4, look: [10, 1.5, -100], turn: 20, hold: "aim", for: 5 }, { t: 0.5, hold: "fire", for: 2 }] }] }
```

A hero who leaps at the lens and hangs in the air for his name card: `speed: [[0, 1], [0.26, 1], [0.34, 0.03], [1.24, 0.03], [1.30, 1]]`, the camera glides on round him while he is nearly frozen, lens from
56 to 41 degrees in the first third of a second, roll from -4 to 4.

A pack that runs from the storm: camera `on: "bouve"`, `turn: "start"`, from `[0.6, 1.1, 4.2]` to `[-0.5, 0.9, 3.4]`, fov 42, handheld 1.5, lag 0.08.

A night fight that has been going on for a while: `simulate: 3`, one crowd of 14, camera low, handheld 1.

## What makes a shot work

- **One idea, readable at once.** The strongest moment sits on its beat to within two pictures (0.03 s). Say in the note when it is.
- **Size.** People fill at least half of the height, faces matter. Eyes on the upper third. A wide shot needs one clear large shape.
- **Energy.** Nothing starts or ends at rest. Run-up, anticipation, recoil, landing with weight. Somebody who only stands and shoots is not a shot.
- **The camera always moves, with a purpose:** pushes in, slides past something close, is thrown back by a hit. Low and close with a wide lens for speed, a long lens for portraits and trains.
- **Layers.** Snow close to the lens, a railing sliding past, somebody crossing in front, light behind.
- **Light from behind or from the side.** Look towards the sun and people get a rim. Look away from it and everything goes flat. Rim light on everybody who gets a name.
- **Direction.** Movement goes on over a cut in the same direction. Change it on a bar line only.
- **Room for words** where the plan has words: calm, free of faces and of flying snow.
- **Continuity:** one day from morning to morning, and the hero wears the same things everywhere.
- A flight through buildings reads as one take when every room is left through a letter or a doorway and the next shot starts inside a copy of it: same place before the lens, same speed, roll and lens.

## Judging

Rough versions of all shots first. Then per shot: What do I look at? Is it big enough? Does it start in the middle of something? Is there depth? Is the light exciting? Would I want to play this? If a shot stays dull
after two rounds, change the camera radically (lower, closer, wider, against the action) instead of polishing it. Check in full size: hands, feet, faces, what stands behind heads, first and last picture, and the
pictures in the handles.

## Traps

- Actors by the rules who stand on a track are really run over. Put them beside it or move them by keys.
- The zero point of the airship is the floor of its deck. Its engines are at right 3.3 to 5.5, forward -4 to 0: no camera there.
- The storm is a wall 180 m high and looks like one only in clear air: `clouds` 0.45, `snowfall` 0.1, radius 600, 130 to 400 m away. With thick snowfall it is only haze.
- An orange wall of snow at sunset looks like a wildfire. Blue-grey and white is right.
- Whoever jumps out of a window has the glider open in the first picture outside. Anything else looks terrible as a still.
- Faults of the game's own clips, as of December 2026: in `menu_husky` the raised paw turns half around within three pictures (keys 2.9 to 3.7), in `menu_cssh` fingers stick through the
  cover of the book (1.0 to 1.7). Film around them, and see `husky-paws.md` for the fingers.
- Loot that floats and turns is right in the game and distracting in a portrait: `loot: false`.
- A grey haze on every picture means too much `snowfall`, or a sun within 15 degrees of the lens.
