# Feedback from the first playtest (2026-12-25, build of 07:21)

The person who ordered the game played it and wrote these eight notes. They outrank everything in ARCHITECTURE.md that says otherwise.

1. All glass should be breakable by punching or shooting it.
2. Interiors need more accuracy, especially Marino Center (needs to be a very open first floor with the stairs going up to the second floor, needs to have the gym, exterior needs to say Marino Center on it), search online for photos, as well as Curry Center, and the dining halls in Steast and IV need to be made accurate, elevators should work, Matthews Arena should be there in full with a hockey rink and stands, etc., modeled to look just like the original Matthews Arena.
3. Improve the character model fidelity and add more personality relative to their position, like the hockey player should look like a hockey player and have all the gear and skate instead of run.
4. Lots of light glitches and clipping errors, light spazzes around the trees and lots of weird clipping points, needs much more polish.
5. Textures need to be improved, especially ground textures. The brick should look like brick and the grass should look like grass and feel like it, and the light should reflect properly on it. Think of the original Call of Duty level fidelity.
6. When in the airship you should be able to zoom in and out to see the whole airship.
7. Add Green and Orange Line trains that kill you if they run you over, make them relatively frequent.
8. Slow down the speed of the nor'easter by 2x. It should take twice as long now to close into a circle.

## Where the notes stand (2026-12-27)

| Note | Done | Known to be missing or estimated |
|---|---|---|
| 1 Glass | 223,641 panes of the campus break from punches, sticks, shots, projectiles, explosions and falling bodies: windows, doors, cars, bus shelters, screens, mirrors, bottles in the labs. So do the windows of every train and the mirror in every lift | The airship, glass blocks and glass more than 60 m outside the playable area stay whole. Also three panes of the concession stand, the upper shelf of the trophy case and 12 bottles |
| 2 Interiors | Marino, Curry, Stetson East, International Village and West Village H drawn by hand from photos and articles, Snell from its floor plans. So are ISEC with its winding stair, EXP with the robotics bay, Blackman Auditorium, the Raytheon Amphitheater, Cabot Center, the pool in Barletta and SquashBusters. About 40 more buildings hold the rooms that are documented for them: Churchill Dining Hall, the Sacred Space in Ell, Speare Commons, the moot court in Dockser, the atriums of Ryder and Behrakis and others. Four parking garages can be entered. 108 lifts with 567 stops work. Matthews Arena stands complete as it was until 2025 | Exact room positions in Marino, names of the shops in Curry, order of the stations in both dining halls, the second floor of International Village. Upper floors and most ordinary rooms are invented behind real outer walls, and large halls have fewer seats than in reality. `docs/research/interiors.md` says for each building what is known and what is not |
| 3 Characters | 13 to 18 thousand triangles up close, own outfit, idle and menu pose for each of the 13 skins. The hockey player wears full gear and skates everywhere | Small patches where clothes meet in some poses (professional studies vest, social sciences while sprinting) |
| 4 Glitches | Light under trees, shimmering fins, glowing tunnels, doubled faces, props in walls and in the air, feet on stairs, squares in dark windows, circles around people on walls, holes in the own head when a wall pushes the camera close, a line across the picture near the storm. Blotches of light behind fences and between leaves, coats that glowed inside, lamps that stood through roofs, a frozen fountain in autumn. Everything that used to vanish when seen from behind has a back now: door frames, window bars, decks from below, parked cars, curtains, the running track in Marino (half a million small faces, found by looking around from 100,000 places). Doors, lifts and stairs are walked by a program after every build. A still picture changes in about 0.1 % of its pixels | Leaves in front of sunlit walls crumble when the camera moves sideways. Background that a close, fast person has just uncovered crumbles for about 0.2 s |
| 5 Ground | Photographed brick, paving, asphalt and soil with relief, real blades of grass near the camera that bend in the wind and under feet, wet and snowy versions. Windows of ordinary houses show blinds and curtains | |
| 6 Airship | The wheel zooms from the deck to 130 m away, twice the length of the ship. On the way in the camera goes round the tail and never through the envelope | |
| 7 Trains | Green and Orange Line about every 45 s in each direction, commuter rail about every 100 s. They run over whoever is in the way, with horn, bell and brakes. The cars have clear windows, seats, poles and light inside | The interiors are our own design in the spirit of the real cars |
| 8 Storm | Every closing takes twice as long as in the first version: 140 s for the first instead of 70, then 110, 100, 90, 80, 60 and 60 | The waiting times between them are as before |

## What each note means for the code

Owners: R renderer, X exteriors, I interiors, O outdoors, S simulation, C characters, M materials, P props, A audio, N network, H menus and HUD, B bots, G integration (main session).

### 1. Glass
A **pane** is one piece of glass up to about 2.5 m wide and 3 m high. Panes are numbered per chunk; the global number is the chunk's first pane plus the local one, with chunks in manifest order. The glass of props comes after the chunk's own, see below.
- Chunk arrays, written by `Tools/campus/panes.py` as the last step of `build.py` for every exterior and interior chunk (X):
  - `panes`: float32 (n, 12) = centre xyz, half width, unit axis u xyz, half height, unit axis v xyz, 0. The normal is u × v.
  - In every glass submesh of every LOD the vertex colour, read as a little-endian uint32, is local pane number + 1, or 0 for glass that cannot break. Vertices are not shared between panes. Faces larger than a pane are split.
  - `col_pane`: uint32 per collision triangle, local pane number + 1 or 0.
- Glass of props (cars, bus shelters, mirrors, screens, food counters, bottles in the labs): `Tools/campus/prop_panes.py` writes the same into the prop files, to be run again whenever props were built. In the 12th column of `panes`, `cover`, 0 is glass that stands by itself and keeps people out; anything else is glass on something solid (`GlassPane.cover`). The vertex colour holds the number in its lowest byte, and above it what the glass looks like once it is broken: nothing is left, or jagged pieces in the frame. In a chunk the panes of its props are numbered after its own, in the order of the instances: `CampusWorld.load` and `WorldLoader` have to agree on that.
- Glass on something solid has a layer of its own, `SurfaceMask.fittings`. Only what breaks glass asks for it (`.rounds`), so bodies, bots, the camera and the navigation never notice it. The solid is a plain box and may stick out in front of the glass, so `CollisionWorld.fitting(under:along:)` looks a little further along the way of a round.
- A blow goes to what the crosshair is on, if that is in reach, so that small panes can be hit as well.
- Glass that moves, the windows of trains and the mirrors in lifts, is found by where its car or cab is on this tick: `Movers.visitGlass(near:)`, `CollisionWorld.pane(_:)`. Its numbers come after those of the campus. Each of the first 256 trains of a line has numbers of its own, so a broken window drives off with its train, the next train is whole, and the list of broken panes only ever grows. All in all there are about 700,000 numbers; the network protocol has room for 1,048,576.
- The renderer learns the first number of a moving prop from `PropInstance.firstPane`. A prop without one keeps its glass.
- What cannot break: the airship, solid glass blocks, and glass more than 60 m outside the playable area.
- `CollisionWorld.breakPane(_:)` and `isPaneBroken(_:)` (S): a broken pane stops nothing any more, neither people nor rounds nor sight.
- `MatchState.brokenPanes: [UInt32]` in order of breaking, and `GameEvent.glassBroken(pane:position:normal:size:)` (S). Punches, stick swings, rounds of every kind, projectiles, explosions and a body that lands through it break glass. A round goes on through the hole.
- Glass doors, and glass parts of doors: `DoorState.broken`. The frame stays, the way is free. Model `<prefab>_broken` (P).
- `Renderer.setBrokenPanes(_:)` (R) takes the list; the vertex or mesh stage drops triangles whose bit is set. Broken panes also leave rays alone.
- Shards and sound: effect `.glassBreak` with vector = normal and scale = size (R effects), sound `glass.break` (A).

### 2. Interiors, elevators, Matthews Arena
Search for photos, floor plans, virtual tours and videos first and write what they show, with sources, to `docs/research/interiors.md`. Photos are references only, nothing is copied into the assets.
- Marino Center (I): very open ground floor, the big stairs up to the second floor, climbing wall, juice bar and shops by the entrance as they really are, second floor with basketball courts, third floor with the fitness floor and track. The sign MARINO CENTER on the outside (X).
- Curry Student Center, Stetson East dining hall and International Village dining hall (I): real layout, seating, serveries, ceilings, colours.
- **Elevators** (S, I, P). Chunk meta `elevators`: `[{id, name, position, yaw, width, depth, height, doorWidth, stops: [{level, name, y}]}]`. `position` is the middle of the cab floor at y = 0 of the first stop's level, local -Z is the door side (`rear: true` on a stop whose door is on the other side). The generator leaves the shaft open through all floors and leaves out the landing doors; the game draws cab and doors from `elevator_cab`, `elevator_door_cab` and `elevator_door_landing` (P), made for width 1.9, depth 1.6, height 2.4, doorWidth 1.1 and scaled to fit.
  Outside, the interact key calls the cab. Inside, a tap goes one floor up (from the top to the bottom), and with the key held a number key picks the floor. `MatchState.elevators: [ElevatorState]` with height, target, door opening. The cab carries whoever stands in it. Bots take the stairs.
- **Matthews Arena** (X, whole building inside and out): as it stood until 2025, on its real footprint at 238 St. Botolph Street. Ice sheet with boards, glass (breakable), lines, goals, benches and penalty boxes, seating bowl and balcony, steel trusses, scoreboard, concourse, lobby. Also a loot area with its own point of interest. The ice is slippery for everybody who does not wear skates.

### 3. Characters
C: real outfits instead of the stand-ins, one skin after the other, hockey player and husky first. `SkinDef.style` (optional string) names a way of moving: `skates` glides on skates everywhere, with strides, crossovers and hockey stops. Speeds stay equal for everybody. Every skin gets its own idle and menu pose with a prop that fits (pipette, laptop, hard hat, stethoscope, notes and so on). `step.skate` sounds (A).

### 4. Glitches
R: reproduce flicker with a still camera over many frames, not with single pictures: `hf-view --flicker <frames>` writes a map of what changes from frame to frame. Trees in the wind, their shadows and bounced light come first. No z-fighting: X, I and O check their chunks for overlapping parallel faces closer than 5 mm and for props that stand in walls, in each other or in the air. Trees keep away from walls. C: no skin through clothes.

### 5. Ground
M: photographed CC0 sources where they exist, 2048 px for ground, with height. R: real blades of grass near the camera made in mesh shaders, moved by wind and by people, fading into the texture; large-scale variation against visible tiling; relief of paving seen at grazing light. O: assigns the right material and tile size everywhere.

### 6. Airship
G: the wheel zooms from the deck out to the whole ship. Passengers are visible on deck.

### 7. Trains
Manifest `trains`: `[{line: "green" | "orange" | "commuter", name, path: [[x, y, z], ...], cars, mesh, carLength, gap, speed, headway, offset, stops: [{at, dwell}]}]`. `path` runs along the top of the rails in the direction of travel, one entry per track; distances in metres, times in seconds (O).
Where a train is depends only on the match clock, so nothing goes over the network (S): `TrainSchedule.cars(at:)`. A moving train eliminates whoever it touches (`EliminationCause.train`), a standing one is solid. Headways: Green and Orange Line about 45 s per direction, commuter rail about 100 s. Horn, bell, rumble and brakes (A). Kill feed and warning (H).

### 8. Storm
S: every closing takes twice as long as before. Waiting times stay.
