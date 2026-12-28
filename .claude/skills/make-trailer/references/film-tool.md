# The film tool

The game cannot be filmed off the screen in this quality: pictures would be missing, the camera would shake, and nothing would hit a beat. So a small program
of its own runs the real game (campus, rules, animation, effects, renderer) one picture at a time and takes as long as it needs for each. The first one was
called hf-film and had about 2,300 lines of Swift. Contents: what it has to do, how it gets at the game, patches, lens, clocks, server, takes, commands, own things, hook and patches in full.

## How small may it be?

Build only what the plan needs. For a few flights through the campus without people, `build/hf-view` with a list of cameras may be enough (`docs/TESTING.md`).
For real gameplay of a normal match, the game itself with `--automation` and `camera ... play` gives a picture at a time through `screenshot`. As soon as
actors, slow motion, repeatable takes or blur of motion are wanted, write the film tool.

## Getting at the game without changing it

A Swift package of its own in `trailer/film`. Its targets HFCore, HFAnim, HFWorld and HFSim are symbolic links to `Sources/...`; HFRender is a folder of links in which
only the patched files are copies, made by a script with `sed`. The script counts its matches and stops with a clear message when the game has changed.
`SceneBuilder.swift` is linked from `Sources/HuskyFight`, and `Presets.swift` copied without its `import HFUI`.

Settings: `-c release`, language mode 6, `-enforce-exclusivity=unchecked` for the engine, macOS 27. Assets are an APFS clone (`cp -cpR Assets`), so they need no room, and the
tool keeps its own copy of `Shaders`: program and shaders have to come from the same moment. Every build goes into a folder of its own and is only installed when
`Renderer.rehearse()` has passed.

What was patched in the copies (names as of December 2026):

| File | Change | Why |
|---|---|---|
| `Renderer.swift` | `targets`, `uniforms`, `decals`, `needsReset`, `alone`, `encode`, `show(into:)` no longer private | the hook below needs them |
| `Passes.swift` | `taskCapacity` from 40,960 to 131,072 | in 4K a cloud of snow close to the lens needs longer draw lists |
| `BurstPass`, `ShardPass`, `Decals` | `UInt32.random` replaced by a chance that repeats | the draft and the 4K take must look the same |
| `SkyPass`, `AirPass`, `SnowPass` | clouds, storm and snow start over with every shot | otherwise the sky depends on what was filmed before |

The hook is an extension of `Renderer` in the same module, in full at the end of this file.

**Chance that repeats:** a seed made by hashing the seed of the shot, the kind of effect, its place rounded to 0.25 m, and how often the same thing has happened there before.
Round the place, because positions that follow an animation differ by millimetres between takes.

Graphics settings while filming: dynamic resolution, frame interpolation and the game's own motion blur off, HDR on, view distance 2 (draft) or 3 (final), internal scale
1.5 (draft) or 2 (final). So the final is drawn at half the size in each direction and put together by the upscaler and by many moments.

## From the renderer to a picture

- **Draft** 1280 x 720, one moment per picture. **Final** 3840 x 2160, 8 moments, up to 24 when the camera moves fast: `ceil(pixels of movement x shutter / 5)`, or the blur
  falls apart into steps. The movement is measured for points at 4 and 40 m.
- The moments of a picture lie at `t + shutter x (k + 0.5) / n / 60`. Each is drawn completely, waited for, and added up in **linear light** (`rgba32Float`). Only the sum
  is developed: exposure, the game's shoulder from 0.64 to white, then the sRGB curve. That gives true blur of motion and smooth edges.
- **Depth of field** in the same step, from the depth of the renderer: a gather with 48 samples in the draft and 96 in the final, another turn for every moment. Something far away
  never bleeds over something sharp in front of it.
- **Matte:** what is nearer than so many metres is 1 in alpha. Words can stand behind people that way. The picture itself is always complete and not multiplied by alpha.
- Before the first picture the shot is drawn for at least 10 steps, normally 1.5 s of game time, without keeping anything: light, shadows and snow have to settle.

## Two clocks

*Film time* is what the audience sees, *game time* runs inside the match. Slow motion is a speed over film time, and its integral is the game time. Keep both in every list
of events, because the sound needs film time and the rules need game time. Camera, sky, focus and lights follow film time, actors, effects, glass and trains follow game time. An actor can
be told to live in film time: he walks on while everything else hangs in the air.

Actors come in two kinds. Those *by the rules* are players of the simulation with scripted input: running, shooting, hits, doors and glass are real. Those *moved by keys* are placed at exact
times, the animation follows. Use the first for fights and the second for everything that has to hit a beat.

## A server films for everybody

Loading the campus takes long and is dangerous beside another program that draws. So one process loads once, reads orders from a folder (`trailer/build/queue`), films them one after the
other and writes the log back to whoever asked. A draft then takes about 3 s, a still 1 s, a 4K shot about a minute. It

- holds file locks (`flock`) that the editor and `hf-view` respect too, and waits while the process `HuskyFight` runs or memory is short (`kern.memorystatus_vm_pressure_level`, 4 GB free),
- looks before every order and every half second at how much of its own memory is compressed (`task_vm_info.compressed`), and starts afresh above 300 MB,
- starts afresh after 200 orders or 9 GB, and when a new version is installed,
- writes `trailer/build/PAUSE` with the reason at the first GPU error and ends. Everything that draws refuses to work while that file exists, until somebody has looked at it.
- An order whose sender has died is dropped, and one that a crashed server had begun is not tried again.

A picture that took the GPU longer than 250 ms is reported, and with `--careful` the tool stops above 1 s. Measure a new kind of shot that way in small sizes before filming it in 4K.

## Format of a take

`build/takes/<draft|final>/<shot>.mov`: ProRes 4444, 60 pictures a second without gaps, at least 12 pictures more at both ends for transitions. Values follow the sRGB curve with Rec. 709
primaries and matrix, and the file is tagged 1-13-1. Pixel format for writing: `kCVPixelFormatType_4444AYpCbCr16`. Write to `.part.mov` and rename at the end.

Beside it `<shot>.json`, for the editor and the sound:

```json
{"shot": "s09_husky", "fps": 60, "size": [3840, 2160], "length": 1.40625, "first": -12, "count": 108, "matte": true, "samples": 8,
 "frames": [{"t": -0.2, "world": -0.2, "camera": {"position": [0,0,0], "yaw": 0, "pitch": 0, "roll": 0, "fov": 40},
             "actors": {"husky": {"head": [0.51, 0.22], "chest": [0.5, 0.4], "feet": [0.5, 0.9], "distance": 2.4}}}],
 "events": [{"t": 0.21, "kind": "shot", "item": "blizzard", "actor": "husky", "position": [0,0,0], "pan": 0.1, "distance": 2.5}]}
```

`t` is film time from the cut, `world` game time. Places on the screen are shares of width and height from the top left. And a contact sheet `<shot>.jpg` with 12 pictures and their
times: it is what one looks at all day, so make it good.

## Commands that proved useful

`shoot a b c`, `--quality final`, `--only 0.3,0.6 --still 0.4` (just a part, no film), `--sheet 12`, `--out folder` (experiments stay away from the takes), `check` (finds mistakes in the shot file without
drawing), and `ask`: `ground`, `free`, `ray`, `sight`, `walk`, `rooms`, `doors`, `glass`, `lifts`, `loot`, `trains`, `effects`, `items`. Questions about the campus need no GPU
and save many bad takes: is there room for a camera, is something between lens and actor, when does a train pass.

An unknown key in a shot file is an error that lists the keys that exist. Without that, a typing mistake costs a take.

## Things of our own

- Meshes in the format of the game (`Tools/hfa.py`, kind `mesh`): frozen bursts of snow and splashes, flying pages, large letters. `colour` red 255 and alpha 128 is neutral. Load them by path, and
  under a new name when the file has changed, because the renderer keeps meshes by name.
- Large letters in rooms come from the outlines of SF Pro (`CTFontCreatePathForGlyph`), extruded 0.28 of their height, white front and red sides.
- A movement that no clip has (the slap shot): solve poses from the skeleton, bake them as still models, 152 of them, and show each for a fraction of a picture.
- Blender is needed only for characters: `references/husky-paws.md`.

## In full: the hook

The part that cost the most trial and error. It may need changes when the renderer has changed.

```swift
import HFCore
import Metal
import simd

/// What the film tool needs from the renderer beyond the finished picture.
extension Renderer {
  /// Draws a frame in light that is not cut off at white: linear sRGB primaries, straight up to 0.64 and then with a shoulder that ends at `peak`.
  public func renderFilm(_ frame: RenderFrame, to texture: any MTLTexture, peak: Float) {
    alone { if encode(frame, for: SIMD2(texture.width, texture.height), patient: true) { _ = show(into: texture, DisplayTarget(format: texture.pixelFormat, peak: peak, wideGamut: false)) } }
  }

  /// Depth of the latest frame at the internal size, reversed: metres are near / depth. Read it only after `waitUntilCompleted`.
  public var filmDepth: any MTLTexture { targets.depth }
  /// The part of the depth texture that is used.
  public var filmSize: SIMD2<Float> { uniforms.renderSize }
  /// Where the pixels of the latest frame were shifted to, in clip space.
  public var filmJitter: SIMD2<Float> { uniforms.jitter }

  /// Forgets everything of the shot before: marks on walls and floors, and the history of the picture.
  public func filmReset() { decals.removeAll(); needsReset = true }
}

/// Chance that repeats: an effect looks the same in every take of a shot, in the draft as in the final one. It depends on the shot, the place, what
/// it is, and how often the same thing has happened there before.
public enum FilmChance {
  nonisolated(unsafe) private static var shot: UInt64 = 1, extra: UInt64 = 0
  nonisolated(unsafe) private static var seen: [UInt64: UInt64] = [:], wishes: [Int: UInt64] = [:]

  nonisolated(unsafe) private static var started: Set<Int> = []
  /// How far the clouds have drifted at the start of the shot, in km to the east and to the south.
  nonisolated(unsafe) private static var clouds = SIMD2<Float>()

  public static func begin(_ seed: UInt64, clouds: SIMD2<Float>) { (shot, extra, self.clouds) = (seed, 0, clouds); seen.removeAll(); wishes.removeAll(); started.removeAll() }
  static var sky: SIMD2<Float> { clouds }
  /// True once in a shot for each pass. Clouds, storm and snow drift on for as long as the game runs. In a film they start over with every shot, or
  /// its sky would depend on what was filmed before it.
  static func fresh(_ pass: Int) -> Bool { started.insert(pass).inserted }
  /// Seeds for some of the effects of the next frame, by their number in it.
  public static func wish(_ s: [Int: UInt64]) { wishes = s }
  static func effect(_ i: Int) { extra = wishes[i] ?? 0 }

  private static func mix(_ a: UInt64, _ b: UInt64) -> UInt64 {
    var z = (a ^ b) &+ 0x9E37_79B9_7F4A_7C15
    z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
    z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
    return z ^ (z >> 31)
  }
  static func next(_ p: SIMD3<Float>, _ kind: UInt32, _ a: Float, _ b: Float) -> UInt32 {
    // Places that follow an animation differ by millimetres between takes, so they are rounded.
    func cell(_ v: Float) -> UInt64 { abs(v) < 1e6 ? UInt64(bitPattern: Int64((v * 4).rounded())) : 0 }
    var key = mix(UInt64(kind), UInt64(a.bitPattern) << 32 | UInt64(b.bitPattern))
    for v in [p.x, p.y, p.z] { key = mix(key, cell(v)) }
    let n = seen[key, default: 0]
    seen[key] = n + 1
    return UInt32(truncatingIfNeeded: mix(mix(key, shot), n << 32 | (kind >= 98 ? 0 : extra)))
  }
}
```

## In full: the patches

From the script that prepares the package (`$game` is `Sources` of the game, `put` moves the new file into place when it differs). Files that are not named here are only linked.

```zsh
sed -e 's/^  private var targets: RenderTargets!/  var targets: RenderTargets!/' -e 's/^  private var uniforms = FrameUniforms()/  var uniforms = FrameUniforms()/' \
    -e 's/^  private let decals: DecalPass/  let decals: DecalPass/' -e 's/^  private var needsReset = true/  var needsReset = true/' \
    -e 's/^  private func alone(/  func alone(/' -e 's/^  private func encode(_ frame/  func encode(_ frame/' -e 's/^  private func show(into/  func show(into/' \
    $game/HFRender/Renderer.swift > Sources/HFRender/.new
[[ $(grep -c '^  var targets: RenderTargets!\|^  var uniforms = FrameUniforms()\|^  func alone(\|^  func encode(_ frame\|^  func show(into\|^  let decals: DecalPass\|^  var needsReset = true' Sources/HFRender/.new) == 7 ]] || { echo "Renderer.swift has changed: look at prepare.sh"; exit 1; }
put Sources/HFRender/.new Sources/HFRender/Renderer.swift
# Longer draw lists: at 3840 x 2160 a cloud of snow close to the lens needs more tasks than the game ever does.
sed -e 's/static let taskCapacity = 40_960/static let taskCapacity = 131_072/' $game/HFRender/Passes.swift > Sources/HFRender/.new
[[ $(grep -c 'taskCapacity = 131_072' Sources/HFRender/.new) == 1 ]] || { echo "Passes.swift has changed: look at prepare.sh"; exit 1; }
put Sources/HFRender/.new Sources/HFRender/Passes.swift
# Chance that repeats
chance() { # file, how often it has to match, sed commands
  local f=$1 n=$2; shift 2
  sed "$@" $game/HFRender/$f > Sources/HFRender/.new
  [[ $(grep -c 'FilmChance' Sources/HFRender/.new) == $n && $(grep -c 'random(in:\|random.next(' Sources/HFRender/.new) == 0 ]] || { echo "$f has changed: look at prepare.sh"; exit 1; }
  put Sources/HFRender/.new Sources/HFRender/$f
}
chance Effects/BurstPass.swift 2 -e 's/UInt32.random(in: 0...0xffff_ffff)/FilmChance.next(p, style.rawValue, 0, life)/' \
  -e 's/for e in f.effects { start(e, f.environment) }/for (i, e) in f.effects.enumerated() { FilmChance.effect(i); start(e, f.environment) }/'
chance Effects/ShardPass.swift 1 -e 's/UInt32.random(in: 0...0xffff_ffff)/FilmChance.next(e.position, 99, 0, 0)/'
chance Effects/SkyPass.swift 1 -e 's/^  func advance(_ f: RenderFrame, _ k: inout EffectsUniforms) {$/& if FilmChance.fresh(0) { moved = FilmChance.sky; empty = true; mapAge = 1000 }/'
chance Effects/AirPass.swift 1 -e 's/^      turn += dt \* 0.018$/      if FilmChance.fresh(1) { (turn, rise) = (0, 0) }; turn += dt * 0.018/'
chance Effects/SnowPass.swift 1 -e 's/^    calm += SIMD3(Double(calmWind.x)/    if FilmChance.fresh(2) { calm = .zero; wild = .zero }; calm += SIMD3(Double(calmWind.x)/'
chance Decals.swift 1 -e 's/random.next(upperBound: UInt32(1 << 20))/FilmChance.next(e.position, 98, radius, 0) \& 0xF_FFFF/'
```
