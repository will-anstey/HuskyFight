# HuskyFight architecture and contracts

> **Read `docs/FEEDBACK.md` first.** It holds the notes of the person who ordered the game after the first playtest (2026-12-25) and what they mean for each part. Where the two differ, FEEDBACK.md wins.


Read this whole file before you write anything. Several agents work in parallel, and these contracts are what keep their work compatible. If a contract is wrong or missing something, say so in your report; do not silently diverge.


## GPU safety

On 2026-12-25 at 18:28 one of our previews took the whole Mac down. Shaders had been given two new inputs, an older copy of the viewer ran with them, and the inputs were never set. The GPU read from random addresses, the driver hung, and macOS restarted. These rules come before everything else:

1. **Shaders and program are a pair.** For looking at things use `build/hf-view`, which has its own copy of the shaders (installed by `scripts/build_view.sh`). Do not copy `hf-view` anywhere, and do not point it at another `Shaders` folder.
2. **Only the owners of shaders** (renderer, effects, HUD) run a build of their own on the live `Shaders` folder, with `HF_LIVE_SHADERS=1`. After every change of a shader's inputs or of a struct, change the Swift side in the same step and run `hf-view --rehearse` before the first real picture. It checks every call and draws nothing.
3. **All pipelines** are made with `gpu.pipeline(_:)` or `gpu.renderPipeline(_:)`, all draws go through `FrameEncoder.use`, all dispatches through `dispatch`. That is what `ShaderInputs` checks. Never call the encoder around it.
4. **Loops and indices in shaders have fixed upper limits**, also when the count comes from our own buffers: `min(count, 64u)`.
5. **The first GPU error ends the run.** Renderer and viewer stop by themselves. Do not start the same thing again before the cause is known. `ls /Library/Logs/DiagnosticReports | grep gpuEvent` lists the errors of all programs.
6. New shader code runs first on a small scene with `MTL_SHADER_VALIDATION=1`, which catches bad addresses instead of using them.
7. At most two viewers draw at the same time; the others wait by themselves. Previews are at most 1600x1000 and at most ten in a row. Blender renders with the CPU or EEVEE, one at a time for each agent. A running game counts as one of the two, and nobody starts to draw while the Mac is short of memory (see the swap with `sysctl vm.swapusage`).
8. **Memory is reused or freed only after the GPU has said that it is done with it.** Metal 4 does not keep anything alive for us. On 2026-12-26 at 04:38 four programs were drawing, the first frame of one took longer than our wait of 2 s, the result of the wait was ignored, and the next frame wrote over memory that the GPU was still reading. So: check the result of every wait; no answer means that the frame is dropped and nothing is released; counting frames is not a proof that they are finished; a program ends only when its last work is done.
9. **Whatever traces the scene of the frame before** may use distances and the fixed world only, never the rows of moving things: the CPU is already writing the next frame into them.
10. **One thread makes the frames.** The display link belongs to the run loop of the game thread, but macOS 27.2 now and then deals out a waiting update on the main thread, when AppKit flushes its windows, even while the game thread draws. On 2026-12-26 at 21:05 two threads were in `Renderer.gather` at once and the game crashed. The same thing lets one thread write over what the GPU still reads for the other, so it may also have been behind the fault of 04:38. `GameLoop.metalDisplayLink` now sends such updates back to the game thread, and `Renderer.alone` turns away whoever comes second. Do not take either out. `stats` counts both (`strays`, `crowded`).

## 1. The game

A native macOS battle royale on a 1:1 recreation of Northeastern University's Boston campus as it stands in December 2026. 40 players (people on the LAN plus bots) jump from an airship with nothing, loot real buildings inside and out, and fight while **the Nor'easter**, a closing blizzard, shrinks the safe area. Last one standing is **Top Dog**.

Tone: playful, winter sports, campus in-jokes. No blood, no real firearms, no gore. Weapons are frost and hockey themed gadgets. Somebody who is knocked out is swept away in a whirl of snow ("sent on co-op"). President Aoun is portrayed with respect.

Originality: everything is our own design. Do not copy characters, weapons, maps, UI, sounds or music from any existing game or film, and do not reproduce the university's logos, seal or official husky mark. Plain lettering of building names and "NORTHEASTERN" is fine. Buildings, streets and rooms follow the real ones, but murals, sculptures, paintings, posters and photographs are works of their own: where a real one stands, put an original artwork of ours in its place, with its own subject, shapes and colours. Music is composed for the game; no existing tunes, chants or fight songs. Vehicles, shops, food and electronics carry invented names or none. Third-party content must be CC0 or similarly permissive and be listed in `docs/CREDITS.md`. Map data is OpenStreetMap (ODbL), which must be credited in game.

Look: Xbox 360 / PS3 era polygon counts with a 2026 lighting pipeline. Clean silhouettes, good materials, great light.

## 2. Machine rules

- M3 Pro (14 GPU cores, 18 GB), macOS 27.2, Swift 6.4, Command Line Tools only. **No Xcode**: no `xcodebuild`, no offline `metal` compiler. Shaders are `.metal` files in `Shaders/`, compiled at run time with `makeLibrary(source:)`, language version 4.0. Concatenate shared headers yourself; there is no `#include` of project files.
- **Disk:** about 160 GB is free since 25 December, so space is no longer tight. Budgets for what ships: textures 700 MB, world 600 MB, characters 200 MB, props 200 MB, audio 60 MB. Put scratch files in `$CLAUDE_JOB_DIR/tmp/<your area>/` and delete them when done.
- **Work can stop without warning** (the account has a usage limit). Finish a complete first version of your whole area before you polish any part of it, and leave the project in a working state after every step: never leave a half-written file or a package that does not compile.
- Other agents and the user's own apps share this machine. Only stop processes that you started, by pid. Run one heavy job at a time. Use at most 6 build jobs (`swift build -j 6`).
- Build your own module with your own scratch folder so that you do not block others, and always with the lean flags (they halve the folder size): `swift build -c release -j 6 --disable-index-store -debug-info-format none --target HFSim --scratch-path .build-sim`. Release only, never a debug build as well. Delete the folder when you finish.
- Blender: `/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --python script.py -- args` (5.3.1, Metal GPU Cycles works). Scripts live in `Tools/blender/`. Everything must be reproducible from scripts.
- Python: `/usr/bin/env python3` is 3.12 with numpy and pillow. Campus tools use the venv `Tools/.venv` (adds shapely).
- Do not run git commands that write. Do not touch files outside your ownership (section 4) without saying so in your report.
- **Look at what you make.** Render or capture it, open the PNG with the Read tool, and fix what looks wrong. Work that nobody has looked at is not finished.
- **Swift 6.4.2 mixes up closures.** In a type, `let a = [1].map { $0 + 10 }, b = [1].map { $0 + 20 }` gives `b` the closure of `a`, with and without optimisation. `??`, `&&` and `||` do the same, because their right side is a closure too. Write one declaration per property as soon as an initialiser holds one of these. Local and global variables are not affected. This bug silenced distant shots and made food sound like a gun for a day.

## 3. Units and axes

Metres. Right-handed. **+X east, +Y up, +Z south** (north is -Z). Yaw 0 faces north, positive turns clockwise from above. Ground level is y = 0 on the main quads. Origin: 42.3390 N, 71.0885 W; `CampusGeo` (Swift) and `Tools/campus/geo.py` convert.

Blender (Z up) to game: `(x, y, z)_game = (bx, bz, -by)`. A model facing game north faces +Y in Blender.

Props and characters: pivot on the floor at the centre of the footprint, front facing -Z. Handheld items: pivot at the right-hand grip, muzzle towards -Z, up +Y. Doors: pivot at floor level on the hinge edge, the leaf extending towards +X, thickness centred on Z.

## 4. Modules and ownership

| Path | Contents | Depends on |
|---|---|---|
| `Sources/HFCore` | Math, HFA files, formats, RenderFrame, HUD draw list. Shared contract, edited only by the lead | - |
| `Sources/HFAnim` | Pose evaluation, blending, IK. Produces skinning palettes | HFCore |
| `Sources/HFWorld` | Chunk loading for gameplay, collision BVH, queries, navigation | HFCore |
| `Sources/HFSim` | Rules, movement, weapons, loot, storm, bots. `Types.swift` is a shared contract | HFWorld |
| `Sources/HFNet` | LAN discovery, transport, replication, prediction | HFSim |
| `Sources/HFRender`, `Shaders/` | Metal renderer | HFCore |
| `Sources/HFAudio` | Audio engine | HFCore |
| `Sources/HFUI` | SwiftUI menus and HUD layout. `AppModel`, `Settings` and `HUDContext` are shared contracts | HFSim |
| `Sources/hf-hud` | Renders HUD layouts and menus with mock data to PNG | HFUI, HFRender |
| `Sources/HuskyFight` | App shell, input, game loop, match session, automation. Owned by the lead | all |
| `Sources/hf-tool` | Command line: bake, headless matches | no AppKit UI |
| `Sources/hf-view` | Asset viewer in the real renderer, window or offscreen PNG. Owned by the renderer agent | HFRender, HFAnim |
| `Tools/campus`, `Tools/blender`, `Tools/textures`, `Tools/audio` | Content generators | - |
| `Assets/` | Generated content, loaded at run time | - |

Swift 6 language mode. The game runs on one dedicated game thread (input, simulation, animation, render encoding). AppKit and SwiftUI stay on the main thread and talk to it through lock-protected state. Use `DispatchQueue.concurrentPerform` for wide work. No allocation-heavy code in per-frame paths. No third-party Swift packages.

## 5. HFA1 container

`"HFA1"`, u32 JSON length, u32 version, u32 zero, JSON `{"kind", "meta", "arrays": {name: {type, shape, offset, length}}}`, then arrays aligned to 256 bytes. Little-endian. Swift: `HFAFile`, `HFAWriter`. Python: `Tools/hfa.py`. Check files with `build/hf-tool info file.hfa`.

## 6. Mesh files (kind `mesh`)

Meta decodes as `MeshMeta`. Arrays:

| Name | Type | Notes |
|---|---|---|
| `position` | f32 [V,3] | |
| `normal` | f32 [V,3] | unit length |
| `uv` | f32 [V,2] | v = 0 at the top of the image |
| `tangent` | f32 [V,4] | optional, derived when missing |
| `color` | u8 [V,4] | optional. R baked occlusion (255 open), G dirt/wear, B wind weight, A variation |
| `joints`, `weights` | u8 [V,4] | skinned only, weights sum to 255 |
| `index` | u32 [I] | counter-clockwise front faces |

All LODs share the vertex arrays or append to them; `lods` lists them from nearest to farthest with `maxDistance`, and the last one should be 1e9 or the prop's cull distance. Architecture uses **metric UVs** (1 unit = 1 metre): the material's `tileSize` sets the repeat, so never scale UVs for a texture.

Surfaces are drawn **from the front only**, unless their material is `twoSided`, `alphaTest` or `foliage`. Seen from behind they are simply not there. So a builder may leave out what nobody sees, but where a player does get behind something it needs a second face: section 8 tells how `backs.py` finds those places. Only people are drawn from both sides, because one looks into coats and sleeves.

LOD guide: weapons 4-8k triangles in hand, 1.5k on the ground; characters 9-14k / 4k / 1.2k; furniture 200-1500 with a sub-150 LOD; trees 6k / 1.5k / a crossed-card impostor; cars 5k / 1k.

## 7. Materials

`Assets/materials/materials.json` is a map from name to `MaterialDef`. Props and characters may add their own `materials.json` next to their meshes; the loader merges all of them. Prefix character materials with `char_` and prop-only ones with `prop_`. Textures are HFA files of kind `texture` in `Assets/textures/`: meta `{width, height, format: "astc4x4"|"astc6x6"|"astc8x8"|"rgba8", srgb, mips}`, arrays `mip0`, `mip1`, ... Normal maps are OpenGL style (+Y up), two-channel reconstruct-Z.

Shared names (use these; the material library must provide every one):

- Facade: brick_red brick_tan brick_striped sandstone_buff brick_dark brick_grey_glazed brick_buff concrete_smooth concrete_board concrete_panel limestone granite_grey granite_dark terracotta_panel metal_panel_silver metal_panel_bronze metal_panel_dark metal_ribbed metal_ribbed_dark metal_fin_bronze stucco_cream roof_membrane roof_gravel roof_shingle roof_slate roof_copper window_frame_dark window_frame_white window_frame_bronze glass_clear glass_tinted glass_opaque glass_frosted
- Ground: asphalt asphalt_worn road_marking_white road_marking_yellow concrete_sidewalk brick_paver_red paver_grey granite_curb grass_lawn mulch dirt gravel_ballast turf_field track_rubber rail_steel tie_wood tactile_yellow
- Interior: drywall_white drywall_grey drywall_red drywall_blue drywall_yellow cmu_painted plaster_cream wood_panel_oak wood_panel_walnut acoustic_tile ceiling_exposed terrazzo_light terrazzo_dark vct_beige vct_grey carpet_grey carpet_red carpet_blue wood_floor_maple wood_floor_oak tile_white tile_subway rubber_floor concrete_polished marble_light
- Common: wood_oak wood_dark wood_ply metal_brushed metal_black metal_white metal_red metal_grey metal_galvanized chrome brass plastic_black plastic_white plastic_red plastic_blue plastic_grey rubber_black fabric_grey fabric_red fabric_navy fabric_tan leather_black leather_brown paper_white cardboard book_spines whiteboard screen_on screen_off mirror water ice_blue ice_frost snow
- Emissive: light_panel light_warm sign_exit led_blue led_red
- Plants: bark_grey bark_brown leaves_locust leaves_oak leaves_maple leaves_elm leaves_hedge needles_pine ivy
- Vehicles: car_red car_black car_white car_silver car_blue car_glass train_orange train_green train_purple

### Light and emission units

One relative scale for everything: **1.0 is the brightness of white paper in a normally lit room (about 500 lux)**. Noon sun is about 20.

- `LightDef.intensity` is the illuminance on a surface 1 m in front of the light and falls off with 1/d^2, for all three kinds. Ceiling panel 4-6 (range 10), pendant or globe 1.5-3 (range 7), campus lamp at 4-6 m height 20-30 (range 18).
- Panel: `direction` is the way it shines, `size` is width and depth in metres. Spot: `size.x` is the outer half angle in radians, `size.y` the inner one.
- `MaterialDef.emissive` is visible brightness on the same scale: light_panel 12, light_warm 8, led_* 4, sign_exit 3, screen_on 1.5.
- `light_panel` and `light_warm` surfaces without a `LightDef` within 0.75 m get a matching light generated at load, for chunks and for props. Exporting a `LightDef` is still better because it controls range and colour.
- Snow and wetness need no flag: the renderer finds what is open to the sky by tracing down over the whole map at load. Wires, poles and rails do not count. How snow lies is decided by `snowMelt`, `snowHold` and `snowAmount` in `Common.metal`, and `snowLayer` in `Geometry.metal` draws it from close by; keep them in step, because rays use the first three only.
- Two flags give surfaces light without a lamp. `lamplit`: the light of lamps that travel with a thing, such as those in the saloon of a train, is worked out when the prop is built (`Prop.lamp` in `Tools/blender/props_lib.py`) and lies in the green of its vertex colours, 1 meaning `LAMP_FULL`; it costs nothing and shines out through the windows. `daylit`: milky glass in a roof (`int_skylight`), whose `emissive` is the share of the daylight on the roof that comes through, so it is bright at noon and dark at night.
- People get a soft contact shadow of their own (`BodyShade` in `RenderFrame.shades`), because rays at half resolution miss the gap below a sole.

## 8. World

`Assets/world/campus.json` is a `CampusManifest`. Each entry of `chunks` is `Assets/world/chunks/<id>.hfa`, kind `chunk`, meta `ChunkMeta`: one per building and one per terrain tile. Buildings that are not enterable are grouped into tiles.

Besides the mesh arrays of section 6 (in world coordinates):

| Array | Type | Row |
|---|---|---|
| `inst_transform` | f32 [N,12] | 3x4 row-major matrix |
| `inst_prefab` | u16 [N] | index into `prefabs`, names in `Assets/props` |
| `inst_section` | u16 [N] | index into `sections`, drawn only with it |
| `col_box` | f32 [N,10] | centre, half extents, quaternion xyzw |
| `col_box_tag` | u8 [N] | `SurfaceTag` |
| `col_tri` | f32 [T,9] | three corners, any winding |
| `col_tri_tag` | u8 [T] | `SurfaceTag` |
| `flight` | f32 [N,9] | a flight of steps: middle of the lowest riser xyz, direction of climbing xz, half width, riser, tread, number of risers |
| `light` | f32 [N,16] | `LightDef`; its section decides whether a lamp is out of doors and off by day |
| `loot` | f32 [N,4] | position on the floor, yaw |
| `loot_kind` | u8 [N] | `LootSpotKind` |

Rules:
- Collision is separate from visuals and simple. Stairs collide as smooth ramps through the middles of the treads (`Tools/campus/steps.py` makes them and the row in `flight`), and `HFWorld/Steps.swift` tells the animation where the treads are, so that feet stand on what one sees. Walls are boxes, slabs and terrain are triangles. Doorways are open in static collision; doors are listed in `doors` and simulated. Prefabs bring their own collision from their mesh meta.
- Clear openings: doors at least 1.0 m wide and 2.1 m high, corridors at least 1.8 m, stairs at least 1.4 m. A player is a capsule of radius 0.32 m and height 1.8 m, steps up 0.45 m and walks slopes up to 48 degrees.
- Windows of enterable buildings are real openings with `glass_clear`, and that glass collides (tag `glass`). Distant LODs and closed buildings use `glass_opaque`.
- Interiors are one section per floor with `drawDistance` near 60 m. Every walkable floor needs a ceiling and lights.
- Every enterable building needs at least two ways in where the real one has them, and every room must be reachable on foot.

Campus generator (`Tools/campus/`): `plan.py` turns footprints and research into a `BuildingPlan`; `shell.py` builds exteriors, `interior.py` interiors, `outdoor.py` everything else, and `build.py` writes the chunks.

After a change of the map, in this order:

1. `Tools/campus/build.py [id ...]` writes the chunks and cuts their glass into panes. If an interior fails, its building is written as a bare shell, listed as FAILED, and the exit code is 1: do not go on then. If props were built, run `Tools/campus/prop_panes.py`.
2. `hf-tool bake-nav` finds the ways of the bots, and with them all places that can be reached. Then `hf-tool check-world --all > report.txt` and `Tools/campus/drop_loot.py report.txt`: it takes away loot on the floor that lies hidden in something or that nobody can get to. Collision stays the same, so nothing has to be baked again.
3. `Tools/campus/backs.py` closes surfaces that show their back (about 15 minutes and 7 GB). It looks around from 100,000 places on foot and in the air, with every level of detail at its distance, and gives a second face to each triangle whose back is the nearest thing somewhere. A back is made of what its front is made of, with some exceptions: large floors, decks and roofs get plain concrete or plaster, lamps and mirrors a housing, outer walls plaster where a room shows them, and an inner wall that crosses behind a window shows closed blinds. The black curtains in the rail tunnels stay open from behind (vertex colour `CURTAIN`). Collision and panes stay the same, so nothing has to be baked again. `--check` only looks and tells how much of the view is a back, `--places 5000` makes that quick.
4. `Tools/campus/voids.py` finds what step 3 cannot close: directions in which there is neither a front nor a back, so that one looks past the end of a floor into the sky below the world. It lists each spot with a camera for `hf-view`. `--places 6000` takes a minute, all places 13; `--rooms` looks around indoors with doors shut and opaque glass.
5. `Tools/campus/clash.py` (faces that flicker), `Tools/validate.py`, `hf-tool check-world --all`, `hf-tool nav escape` (does everybody get away from everywhere) and `HF_CAMPUS=1 Tests/run.sh`.

Rebuilding a chunk drops its backs, so step 3 belongs to every change.

The outdoor builder places lamps, trees, flagpoles and traffic lights by the plan alone. `Scene.pierced()` takes out those that would run through a roof, a deck or a canopy, together with their light, and `Scene.trimmed()` the trees whose branches would reach into a building.

What keeps a building closed when one looks into it from any side:
- Leftover space between rooms and the outer wall that has a window but no door is a *niche* (`Floor.niches()`): it gets a floor, a ceiling and walls, but no furniture, no loot and no name.
- Below the floors of every storey lies bare concrete, 12 mm deeper and a little into the outer wall (`Floor._underlay()`). Floors end at the faces of the walls, and where walls of different thickness meet, a gap would stay open.
- Window frames reach the glass from both sides.

How a building looks from outside comes from `styles.py` (one dict per kind, `OWN` for single buildings) and the window rules in `campus_table.py`. With `through=True` the holes of a storey go right through the wall, which makes arcades. What needs more than that has a module in `Tools/campus/heroes/`: ISEC with its fins (`overcoat.py` lays such a coat of sheets round any outline), Speare Hall with its arcade after photographs.

Interiors come from three sources, looked up in this order:
1. *Drawn by hand*: a module of its own, named in `interior_generic.HEROES`, such as `interior_isec.py`, `interior_exp.py`, `interior_blackman.py` or `interior_cabot.py`. `interior_hero.Draw` lays out the storeys, `interior_kit.py`, `interior_sets.py` and `interior_food.py` hold stairs, counters, stands and so on. A room with `opts=dict(drop=1.25, tag="water")` is a basin that one wades through.
2. *Known rooms*: `interior_known.py` and its three groups put the rooms that photographs, plans or articles show (dining halls, lobbies, courtrooms, libraries) into buildings that otherwise follow the common scheme.
3. *The common scheme*: `interior_generic.py` lays corridors, rooms and restrooms round the stairs that `plan.py` found, by the use of the building.

West Village F follows a floor plan to the centimetre. `Data/plans/west_village_f.json` holds what was measured in it, in campus metres: outlines, rooms, doors, windows, furniture and the lines of the walls. `wvf_plan.py` gives the shell its storeys, windows, stairs and lifts; `interior_wvf.py` makes the rooms, `interior_wvf_rooms.py` puts up the furniture, `interior_wvf_halls.py` does corridors and lounges, `interior_wvf_plant.py` the plant storey. Such a storey sets `Floor.exact`: doors stand where the plan has them, and the borders of rooms stay as drawn. Then `wvf_walls.py` moves and turns both faces of every inner wall onto the lines of the plan, because one thickness for each pair of rooms would leave steps of some centimetres. Where walls meet, their ends are cut along the far side of the other wall (`Wall.cut`), gaps of up to 6 cm between them are closed (`Floor._slits`), outside corners are filled up to the point where both faces meet (`Floor._corners`), and strips that belong to no room go to the one beside them (`Floor._crumbs`). `Floor.mitre`, set for the whole building, makes baseboards meet in corners of any angle and run right up to the trim of the doors. Faces that would meet with a step of a few millimetres lean to each other instead (`Floor._soften`), where two rooms are open to each other the walls of both end in one point (`Floor._weld`), and floors and ceilings reach 14 mm into the walls, so that no slit shows. They end at the openings of doors: two floors at the same height would flicker there. What can only be closed when two storeys are there, such as the ledges where the walls of a stair do not stand exactly above each other, waits in `Builder.later`. Thin walls that stand within a room, beside a fridge or before a shaft, are the list `partitions` of the JSON and become `Floor.extra`. The tiles of a kitchen lie between its two rows of cabinets and end where the plan ends them (`Furniture.floors`). Carpet and lamps of a corridor follow one line through its middle (`Halls.courses`), and `HANG` lists what hangs on which stretch of its walls. The boards beside the stairs of flats 22 and 28 stay as slim as on the plan (`wvf_walls.GUARD`), or the ways on both sides of them would be too narrow. Furniture named in `Builder.fixed` stays as long as the room can be walked through. Where the plan shows tables and chairs closer together than anybody can walk, `Furniture.make_way` moves them by some centimetres, until bots reach every door too: on their map a way aslant to the axes needs about 0.9 m. Chairs, sofas and tables that would stand in each other on the plan move apart by up to 15 cm.

What is known and what is invented in each of them is written in `docs/research/interiors.md`. Afterwards `interior_unblock.repair()` takes away furniture that closes a room, the chairs of a table included. Lettering written with `Builder.sign` keeps its wall free: nothing is hung in front of it. It is cut out of a picture, which breaks up into specks when seen from the side; from the height `Builder.cut` on it is made of real shapes instead. `Builder.stair_look` gives the storey numbers in the stairs a colour for each storey and hangs them where one faces them.

Lifts stop on every storey that their shaft passes. `interior_stairs.lift_landings()` makes the 1.5 m in front of every landing door one space, before the walls are drawn: a room gives that corner to the corridor, and a lobby gets the whole width of the shaft. If no door fits all the same, the storey reports "... opens into ...", which `interior.py check` prints. Where the core of a building was found to be somewhere else than the automatic layout puts it, `interior_cores.CORES` says where its stairs and lifts are.

Ramps that leave a street (the tunnel ramp of the Green Line, the underpass at Massachusetts Avenue) begin exactly at the height of the street (`Rail.from_street()`), because no street is level.

The four parking garages (`garages.py` shell, gates, decks, ramps; `interior_garage.py` stalls, cars, lamps, signs, loot) have open decks instead of windows. Level heights follow from the height of the building, ramps climb at most 15 %, and `plan.drives` tells the outdoor builder where asphalt has to cross the sidewalk. Level 2 of Columbus Garage carries the public way to the footbridge over the railway. The roof of West Village Garage is a courtyard with trees (`outdoor_court.py`), reached by two outside stairs.

```python
@dataclass
class Opening:      # window or door in an outer wall
    floor: int; edge: int; x0: float; x1: float; sill: float; head: float; kind: str   # "window" | "door"
@dataclass
class Core:         # vertical circulation, reserved on every floor it serves
    kind: str; rect: tuple; yaw: float; floors: list[int]   # kind "stair" | "elevator"; rect = (cx, cz, width, depth)
@dataclass
class Floor:
    level: int; y: float; ceiling: float; outline: "shapely Polygon"   # interior face of the outer wall, world XZ
@dataclass
class BuildingPlan:
    id: str; name: str; footprint: "shapely Polygon"; floors: list[Floor]; openings: list[Opening]; cores: list[Core]
    wall: float; height: float; style: dict; research: dict; enterable: bool; tier: int
```
Edge i runs from exterior ring vertex i to i+1 of the footprint (counter-clockwise seen from above with north up), and x0/x1 are metres along it.

## 9. Characters and animation

`Assets/characters/skeleton.hfa` (kind `skeleton`, `SkeletonMeta`, array `inverse_bind` f32 [J,16] column-major). Joint order:

root hips spine1 spine2 chest neck head jaw ear_l ear_r clavicle_l upperarm_l forearm_l hand_l thumb1_l thumb2_l index1_l index2_l fingers1_l fingers2_l clavicle_r upperarm_r forearm_r hand_r thumb1_r thumb2_r index1_r index2_r fingers1_r fingers2_r thigh_l shin_l foot_l toes_l thigh_r shin_r foot_r toes_r tail1 tail2 tail3 tail4 weapon_r back

Each skin is `Assets/characters/<mesh>.hfa` with its own `inverse_bind` array, `bindTranslations` and `hipsHeight`. Animation supplies local rotations for every joint plus the hips translation (scaled by hips height); all other translations come from the skin, so one animation set fits every body. `roster.json` is an array of `SkinDef`.

`Assets/characters/anims.hfa` (kind `animset`, `AnimationSetMeta`): one array per clip, f32 [frames, J*4+3] (J = 44, so 179 columns): local rotations as quaternions xyzw in joint order, then the hips translation. 30 fps. Clips:

idle idle_armed walk_f walk_b walk_l walk_r run_f run_b run_l run_r sprint crouch_idle crouch_f crouch_b crouch_l crouch_r jump fall land skydive glide aim_rifle aim_pistol aim_launcher aim_melee reload_rifle reload_pistol reload_shell throw melee drink eat apply open hit knocked_out victory emote_wave emote_dance emote_howl menu_idle

Weapon meshes have sockets `grip`, `foregrip`, `muzzle` and `sight`. HFAnim places the weapon and solves both arms with IK, so clips only need sensible arm poses.

## 10. Props

`Assets/props/<name>.hfa`.

- Items: one per `ItemKind` case in `HFSim/Types.swift`, plus puck, icicle_shard, shirt_ball, slush_ball, pellet, glider, airship, bin_closed, bin_open, locker_closed, locker_open, vending, supply_crate.
- Glass that can break: an optional array `panes` f32 [N,12], and pane numbers as the vertex colours of glass, at most 255 for each prop. `Tools/campus/prop_panes.py` adds both to finished files, so run it after building props, including those that move (`MOVING`: cars of trains, the cab of the lifts). The Orange Line car with open doors has the numbers of the one with closed doors; panes that slid into the wall have no size. See FEEDBACK.md, section 1.
- Trains: the cars have clear glass (`glass_train`) and a saloon with seats, poles and lamps at LOD 0 and 1, and flat cards with a dim glow (`train_window_far`) at LOD 2. The cab window stays dark.
- Doors: door_wood door_wood_glass door_metal door_glass door_glass_double.
- Interior: chair_lecture chair_tablet chair_task chair_cafe armchair sofa stool_lab stool_bar table_seminar table_round table_cafe table_study desk_office desk_dorm desk_computer bed_dorm wardrobe shelf_books shelf_low shelf_lab cabinet_file whiteboard_wall screen_projector screen_tv podium lab_bench fume_hood lab_equipment counter_food register kiosk_info printer fridge washer sink_counter toilet stall mirror_wall trash_bin recycling_bin plant_pot water_fountain extinguisher sign_exit_wall light_panel light_pendant light_strip light_globe column_round elevator_doors notice_board poster banner treadmill bike_exercise rack_weights bench_weights hoop_basketball bleacher ping_pong piano sculpture_plinth server_rack printer_3d workbench. For the flats of West Village F: bed_loft, bed_low (each also _navy, _grey) dresser_dorm shelf_wall_books closet_rod_a to _c drape_a to _d bathtub_l bathtub_r shower_rollin grab_bar vanity_single vanity_double stove_range cooktop hood_microwave oven_tower_a to _c table_dining_a, _b table_side_a, _b sink_laundry dryer_big
- Outdoors: lamp_campus lamp_street bench_campus bench_stone table_picnic chair_adirondack bike_rack bike bollard hydrant mailbox traffic_light sign_street sign_stop sign_campus banner_pole phone_blue_light planter dumpster cone barrier fence_iron fence_chain car_sedan car_suv van bus truck_food train_orange_car train_green_car train_commuter_car bus_shelter statue_husky
- Trees: tree_locust tree_oak tree_maple tree_elm tree_pine tree_small hedge shrub. Leaves use the `leaves_*` materials so that the renderer can thin them by season.

## 11. Runtime APIs other modules rely on

```swift
// HFWorld
final class CampusWorld { init(root: URL) throws; let manifest: CampusManifest; let chunks: [LoadedChunk]; let collision: CollisionWorld; let doors: [DoorDef] }
final class CollisionWorld { func raycast(from:direction:maxDistance:) -> RayHit?; func moveCapsule(...) -> MoveResult; func isIndoors(_:) -> Bool; func groundHeight(at:) -> Float? }
final class NavWorld { init(world: CampusWorld) throws; func path(from:to:) -> [SIMD3<Float>]?; func randomPoint(near:radius:using:) -> SIMD3<Float>? }
// HFSim
final class Simulation { init(world: CampusWorld, nav: NavWorld?, config: MatchConfig); private(set) var state: MatchState
  func addPlayer(name: String, skin: String, isBot: Bool) -> PlayerID; func removePlayer(_ id: PlayerID); func start()
  func step(inputs: [PlayerID: PlayerInput]) -> [GameEvent] }          // exactly one 1/60 s tick, deterministic for a seed
enum PlayerMotor { static func step(_ p: inout PlayerState, input: PlayerInput, world: CollisionWorld, dt: Float) }   // also used for client prediction
enum CameraRig { static func thirdPerson(...) }                          // same maths for aiming in the simulation and for the view
// HFAnim
final class Animator { func pose(...) }                                  // writes skinning matrices for a character into RenderFrame.palettes
// HFRender: Renderer in Sources/HFRender/Renderer.swift. Keep its public surface.
```

The camera is third person over the shoulder, with an aim zoom. Bots and people produce the same `PlayerInput`.

When a wall pushes the camera into somebody, that person fades out and back in within about an eighth of a second (`CharacterCast.inTheWay`, `presence` of characters and of what they hold). `INSTANCE_THIN` stands for this in the shaders. It is separate from the dissolve into snow of someone who was knocked out. Shadow and mirror image stay.

## 12. Performance

The goal is a new picture for every refresh of the display, 120 a second. In full screen the game has 3024x1898 pixels, because macOS leaves out the strip beside the notch. The default preset (Balanced) gets there with about 60 real frames a second, and `Between.metal` fills in a picture halfway between two of them. So a real frame and the picture before it have **16.7 ms of GPU time** together.

`Pacing` decides from the GPU's times. When real frames alone fit into a refresh, nothing is filled in. Otherwise the internal picture changes its size, from 1512 pixels in width at the start down to 888, where MetalFX enlarges it three times and cannot do more. Two frames in a row over the budget are enough for a smaller one. Below 1163 pixels `thrift` puts off part of the updates of the light cache as well, because the picture alone does not save enough.

Measured in full screen on Dec 27, 2026 with an M3 Pro (14 GPU cores), golden hour, 40 players, default settings, ten seconds in each place:

| Place | Pictures shown per second | Internal width | GPU, ms for a pair |
|---|---|---|---|
| Menu | 120 | 888 | 13.4 |
| Airship over the campus | 117 to 120 | 1000 to 1256 | 12.9 |
| Krentzman Quad to the east | 117 to 120, 72 to 84 in the dark | 984 | 13.6 |
| Krentzman Quad to the west | 116 to 120, 80 in the dark | 984 | 13.4 |
| Gym in Barletta Natatorium | 116 to 120, 80 to 84 in the dark | 912 | 13.2 |
| Beside Blackman Auditorium | 115 to 120 | 984 to 1064 | 13.1 |
| Ruggles Station, lower level | 120 | 968 | 14.3 |
| Street at Carter Playground | 118 to 120 | 1048 to 1128 | 13.2 |
| West Village H | 118 to 120 | 944 | 13.3 |

"In the dark" means the seconds in which macOS adapts the brightness of the display, see "Dark rooms" below. All of this was measured in a dark room.

West Village F with the interior from its floor plan, measured with the same settings on Dec 29, 2026: 116 to 120 in ten places from the lobbies over the flats to the roof terrace, lowest reading 93, internal width 888 to 1064, 13.0 to 14.2 ms for a pair.

Whole matches in full screen, 11 minutes from the countdown to the results:

| Room | Shown on average | Lowest reading |
|---|---|---|
| lit | 119.5 | 76, for six seconds, when the light was switched on |
| dark | 109.4 | 79.8 |
| dark, three matches in a row (autumn, winter night, snow day) | 98.7, 102.3, 111.0 | 79.1, 74.2, 53.7 |

A reading covers the last 120 pictures. The 53.7 and the 74.2 came once each and lasted about a second: the first while the game tried the other way after a jam, the second in a slip, see below. Memory after the first, second and third match: 5,021, 5,064 and 5,084 MB.

A flight through 364 views on every storey and outside, in the dark room, showed 106.8 on average. Two of them were below 78 for a moment (72 and 76). One view needs more than 16.7 ms for a pair at the smallest size: West Village H at -324.9, 8.5, 55.9 with yaw 22.5, 17.6 ms. The preset Beautiful shows an even 60 in all nine places, with an internal width between 1184 and 2088.

Where the time goes at the smallest size, in ms for a pair of pictures (menu, quad):

| Pass | ms | Pass | ms |
|---|---|---|---|
| MetalFX upscaling | 3.4, 2.9 | mirror rays | 0.7, 0.6 |
| G-buffer | 2.5, 1.6 | picture in between | 0.5, 0.5 |
| light cache | 1.9, 2.1 | air grid | 0.4, 0.4 |
| bounce rays | 0.9, 1.2 | bloom | 0.4, 0.4 |
| sun rays | 0.9, 0.6 | lighting | 0.4, 0.4 |
| glass | 0.7, 0.7 | culling | 0.2, 0.2 |
| second picture | 0.7, 0.8 | filters for light, shadow, mirrors | 1.0, 1.0 |
| final pass | 0.7, 0.8 | all together | 15.5, 14.3 |

These are times with the passes one after the other (`passes on`, `hf-view --in-turn`). Normally the rays run side by side, so do the filters, and light cache, people for rays and scene for rays run beside the rasterising (`Renderer.overlapping`). That saves about 1 ms. The game thread needs about 4 ms of CPU time for a frame.

The campus has 9.22 M triangles, 169,969 instances, 1,295 sections, 46,740 lights and 527 materials. With 3024x1898 pixels it takes 3,258 MB of GPU memory: geometry 832, textures 688, acceleration structures for rays 590, render targets 321, and buffers. The game as a whole stays at about 5 GB through a match.

What keeps the cost down:

- **Rays see less than the eye.** Furniture is in the scene for rays only within 45 m (`roomRays`), in the building around the camera within 110 m (`homeRays`).
- **Crowds.** Eight people are drawn in full detail at most. Those behind them change to simpler models 10 % sooner with every place (`SkinningPass.closest`).
- **The storm wall** is drawn at a quarter of the size, and only in blocks where it can be seen (`stormBlocks`). Its points are put together by how much storm each of them shows (`stormBetween`). Averaged evenly, points without storm pull the distance of its foot towards the camera, and a jagged line runs across walls that stand in front of it.
- **Tables have fixed sizes,** and what does not fit is left out. `stats` shows how full they are, and `problems` tells when one was too small. Highest use over the campus: rays 39 % of 65,536, tasks 7 % of 40,960, movable things 79 % of 8,192 (with the strongest scope), constants 7 % of 12 MB. People are entered first, so that nobody is the one who is left out.

Things that were tried and are too slow here: MetalFX frame interpolation (9 ms) and the MetalFX denoised upscaler (9.6 ms).

What keeps the picture calm:

- **Thin things need a coarser level that keeps their brightness** before they get thinner than an internal pixel. ISEC's fins, 5.5 cm thick, change from 45 m on to flat blades whose normals lean outwards.
- **A shadow tile of 8x8 pixels may only be called fully lit or fully dark after 32 quiet frames** (`CERTAIN` in `Shadows.metal`). Otherwise faint light under trees ends in square edges.
- **Nothing that looks sharp may come from single cells.** Those of the light cache have edges, and `openToSky` jumps at the height of every roof and awning. On panes in front of dark rooms both showed as a mosaic. So mirror images blend between cells (`cacheSmooth`), and dust on glass asks the sun map (`sunReaches`).
- **Filters weigh a neighbour by its distance from the plane of the surface,** not by the difference in depth, because the ground is seen at a flat angle nearly everywhere. The slope of the plane comes from the depth of the neighbour that fits the stored normal best. Behind a fence or between leaves no neighbour does, so there it follows from the normal alone. With depth taken from whatever stood beside it, every mesh of a fence had light of its own, which crept across the ground as blotches.
- **Smooth metal seen in a mirror is a mirror itself.** A mirror ray that meets it goes on once (`mirrorRadiance` in `Reflections.metal`). With the average of all light in its place, the edge of a steel plate shone white in the plate beside it, though both show a dark floor. The second ray costs about 0.1 ms, and 0.6 to 1.3 ms right in front of a wall of steel.

### The order of pictures

A frame has two pictures, and only the final pass and the HUD belong to one of them. Everything before is done once, in one long command buffer.

| Refresh | CPU | GPU |
|---|---|---|
| A | hands over the final pass of the last real picture, then builds frame n and hands over its main work | second picture of n-1, main work of n |
| B | hands over the final pass of the picture in between; the rules of the game move on here (`GameLoop.moveOn`) | first picture of n |

So the CPU has a whole refresh for a frame, taps and mouse movements are taken in 120 times a second, and both pictures of a frame are ready within a millisecond of each other, about 10 ms after the call for the first one.

### How macOS takes the pictures

`CAMetalDisplayLink` calls once per refresh and hands out one of three drawables. A picture that is ready is not yet a picture on the display, and `stats` counts both: `fps` the calls, `shown` what really appeared (`presentedTime`). macOS 27.2 has two ways of taking them, measured at 120 Hz with every picture's times recorded:

- **It shows the drawables themselves.** Full screen, with nothing on top. All pictures appear, one after the other, two refreshes after their call (`waits` 2). When one is late, those that follow wait behind it (3). That often stays so and does no harm. A drawable is then given out nearly a refresh before it is free, and the GPU waits for it.
- **It puts the screen together itself.** A window, or full screen with something on top: a notification, the dialog of another program, the mark of a running screen capture. DockDoor, for example, takes a picture of each new window. macOS then takes **only the newest picture that is ready** once per refresh, and the others never appear. As both pictures of a frame get ready at nearly the same time, every filled-in one was lost: 120 calls, and 60 pictures a second on the display.

`PictureQueue` watches what becomes of the pictures and does three things about it:

- **Each picture has its own time.** `Presenter` hands it over 0.5 refreshes after its call, or 1.5 before it is due if macOS calls three or more ahead. Its thread has a deadline with the scheduler and is exact to about 0.02 ms. If macOS puts the screen together and pictures still get lost, they come a refresh later for the next ten seconds. While macOS shows the drawables themselves that must not happen: no picture is in time any more, and 80 a second are left.
- **Jams.** With the mark of a capture on top, or after a few frames that took too long, pictures wait three refreshes and more, the three drawables do not suffice, and macOS leaves out every fourth or fifth call for as long as it likes. `GameLoop.compose` then makes the layer 0.2 % transparent, so macOS has to put the screen together itself. It needs a drawable for only a moment, and nothing waits any more. That lasts 2 s, and twice as long whenever the jam comes back soon. The first 20 s after every change of size are like that from the start, because full screen nearly always begins with a jam.
- **Slips.** About every 100 s the built-in display slips by half a refresh. Neither this program nor the system's log explains it, and a fixed rate instead of 60 to 120 Hz does not prevent it. macOS goes on calling as before, so every picture comes half a refresh late, and 88 a second are left, or 107 if macOS puts the screen together. By itself this lasts until the next slip. Leaving out 1 to 6 refreshes, pauses up to 60 ms, a new display link or a short time at another rate ended it in 7 of 210 tries. A change of `composed` does so far more often, so it changes every tenth of a second until macOS has found its way back. In 20 minutes there were nine slips: eight took one to four changes (0.1 to 0.5 s), one took 26 (3.2 s).

Leaving out single refreshes on purpose, as an earlier version did, was a mistake: it does not end a jam and can start one.

Other ways that lead nowhere: `drawable.present(at:)` throws when the drawable comes from a display link. A second GPU queue that copies finished pictures into the drawables changes nothing, because they get free just as late. A transparent layer on top does not make macOS put the screen together, only one that is not opaque itself does.

With more work than fits into two refreshes, macOS leaves out a call now and then by itself. At 17.5 ms for a pair about 112 pictures a second are left.

**Dark rooms.** When the light in the room changes, macOS adapts the brightness of the display for two to three seconds, in every refresh. In a dark room the light of the game itself is enough for that, so it goes on for a quarter of the time or even more than half of it. Meanwhile 80 to 90 pictures a second appear where macOS shows the drawables themselves, because each of the three is held for a refresh longer. Where it puts the screen together itself, only 40 are left in full screen, and the GPU slows its clock down as well. So `PictureQueue` leaves that way as soon as fewer than 78 a second appear (`isPoor`), and does not try it again for 20 to 80 s. Matches in a dark room show 99 to 111 pictures a second on average and 80 to 90 while the brightness changes. Every try costs about half a second with 40, at most once in 80 s when they keep failing. A window keeps its 118. The system's log tells when the brightness changes: `log show --predicate 'process == "WindowServer"'`, lines with `commitBrightness`.

To hold 120 there as well, each drawable would have to be taken a refresh later (`preferredFrameLatency` 1), with finished pictures waiting in textures of our own. That has not been tried: about 90 was agreed to be enough on Dec 27, 2026.

**60 pictures a second** (the frame rate setting, and the preset Beautiful) is a display link with 60 calls. A pair of pictures then has 33 ms, and MetalFX writes the full size. A display that has no 120 Hz gets real frames only, because there is time for each of them. `PictureQueue.pace` notices such a display after one to two seconds. A shorter slow phase changes nothing, because every switch costs new textures and a moment without the pictures from before.

## 13. Verification

- `python3 Tools/validate.py [files or folders]` checks assets against this document. Zero errors before you report.
- `build/hf-view` renders the campus, props and people with the real renderer into a PNG (`build/hf-view --help`; read "GPU safety" first).

- `scripts/build_app.sh` builds `build/HuskyFight.app`. Start the binary inside it with `--automation /path/to/socket` and drive it with `Tools/hfctl.py <socket> "screenshot /tmp/x.png" stats "key 13 down" ...`. `scripts/capture_window.sh out.png <pid>` captures the real window.
- Only one agent at a time should hold the full-screen game or run GPU benchmarks; close the game when you are done.
- Report honestly: what works, what you saw in captures, what is still wrong, and any contract that needs to change.
