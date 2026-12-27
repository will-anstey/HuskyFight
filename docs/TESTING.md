# Testing

## Automatic tests

```sh
Tests/run.sh                          # world, rules, movement, bots
Tests/run.sh --filter MotorTests      # some of them; any argument of `swift test` works
Tests/HFNetTests/run.sh               # network
Tests/HFRenderTests/run.sh            # when the renderer may use memory again, without a GPU
Tools/.venv/bin/python Tools/validate.py   # all files in Assets
```

Both scripts build only the modules they test, in folders of their own (`.build-sim`, `.build-net`). They work while the renderer or the app does not compile.

The Command Line Tools ship the macros of Swift Testing in a folder that the compiler does not search. That is why `Package.swift` and the two scripts pass `-plugin-path /Library/Developer/CommandLineTools/usr/lib/swift/host/plugins/testing`. With Xcode installed this is not needed.

## Matches without a window

`build/hf-tool` is built together with the app. Without arguments it lists everything it can do. The most useful commands:

| Command | Answers |
|---|---|
| `hf-tool match --world campus --seed 7` | does a whole match run to its end, how long, who and what eliminates whom |
| `hf-tool botmatch --seeds 10` | how bots of different skill compare, where they get stuck |
| `hf-tool check-world --world campus --kind hole --all` | is there a place where somebody falls out of the world |
| `hf-tool nav report` | which rooms, doors and loot nobody can reach on foot |
| `hf-tool nav escape` | can everybody get away from every place where one can land; it runs, jumps and climbs there with the real movement. `--places file` takes the places from the output of `check-world` |
| `hf-tool bake-nav` | writes the ways of the bots again; `scripts/build_app.sh` does this by itself |

## Checks of the campus

They read the files in `Assets/world` and need no GPU. Start them with `Tools/.venv/bin/python Tools/campus/<name>` after a change of the map; the order of all steps is in `ARCHITECTURE.md`, section 8.

| Program | Finds |
|---|---|
| `interior.py check all` | rooms without a door, stairs without headroom, furniture in the way, for the plans as they are written (builds nothing) |
| `voids.py --places 6000` | spots from which one looks past the end of a surface into nothing |
| `backs.py --check --places 5000` | surfaces that are seen from behind |
| `clash.py` | faces that lie in the same plane and flicker |
| `slits.py` | gaps in the outer skin of the houses |
| `outdoor_holes.py` | places where somebody falls out of the world |
| `propcheck.py` | props in walls, in the air or in the floor |

## Looking at things

`build/hf-view` draws campus, props and characters into PNG files. Install it with `scripts/build_view.sh`. **Read "GPU safety" in `ARCHITECTURE.md` first**: a viewer that did not fit its shaders once crashed the whole Mac.

```sh
build/hf-view --world --camera 20,1.7,-112,70,0 --preset autumn,afternoon --size 1600x1000 --frames 90 --stats --out quad.png
build/hf-view --skin husky --clip idle --time 0.5 --size 700x1000 --orbit 25,-4 --fov 28 --out husky.png
build/hf-view ... --flicker 60        # map of what changes from frame to frame with a still camera
```

After a change of shaders, `--rehearse` checks all their inputs without drawing. `build_app.sh` does the same with the finished app and keeps the old one if the check fails.

## Driving the running game

Start the program inside the app with a socket and send it commands:

```sh
HF_SUPPORT=/tmp/hf-support build/HuskyFight.app/Contents/MacOS/HuskyFight --automation /tmp/hf.sock &
python3 Tools/hfctl.py /tmp/hf.sock "skin husky" "solo 40 0.5" "autopilot on"
python3 Tools/hfctl.py /tmp/hf.sock "state" "stats" "costs"
scripts/capture_window.sh picture.png <pid>     # the real window
```

`HF_SUPPORT` gives the test its own settings folder. Without it the test changes the settings of whoever plays on this Mac.

| Command | Does |
|---|---|
| `screen [name]` | shows or changes the menu screen: mainMenu, skins, solo, lan, lobby, settings, credits, inGame, paused, results |
| `skin <id>`, `set season\|dayTime\|upscaler\|scale\|dynamic\|fps\|distance\|between\|rt\|hdr\|stats <value>` | settings |
| `solo [players] [skill]` | starts a match against bots |
| `name <name>`, `host [players] [skill]`, `games`, `join [host]`, `lobby`, `begin`, `leave` | matches on the local network; `games` lists what the screen `lan` has found |
| `players` | where everybody is, to compare several copies |
| `autopilot on\|off` | a bot steers your player |
| `key <code> down\|up`, `mouse <dx> <dy>`, `button left\|right down\|up`, `scroll <n>` | input |
| `camera <x> <y> <z> <yaw> <pitch> [fov] [play]`, `camera off` | free camera, angles in degrees; with `play` the keys still move the player |
| `teleport <x> <y> <z> [yaw] [pitch]`, `give <item> [rarity]`, `heal` | only in matches against bots |
| `hurry storm\|crate` | skips the wait for the storm's next step or for the next supply crate, only against bots |
| `state`, `lift` | where the match and the nearest lift stand |
| `stats` | GPU time, internal size, how full the renderer's tables are, and what becomes of the pictures: `fps` counts how often macOS asks for one, **`shown` how many really appear in a second**, `lost` those that never did, `waits` how many refreshes a picture takes from the call to the display, `ahead` how many refreshes ahead macOS asks (2 in full screen, 3 or more in a window), `composed` whether the game has macOS put the screen together itself at the moment, `jams` and `slips` how often pictures queued up and how often the display slipped by half a refresh (ARCHITECTURE.md, "How macOS takes the pictures"). `strays`: calls of macOS on the wrong thread |
| `costs` | where the time of the game thread goes |
| `passes on\|off` | from then on `stats` also has the GPU time of each pass |
| `screenshot <file>` | picture from the renderer. The very first one can lack symbols, because they are loaded for its format at that moment |
| `problems` | everything that could not be loaded |
| `window [full]`, `window <width> <height>` | size and place of the window; with `full` it enters or leaves full screen, which test copies do not do by themselves; with two numbers it gets that size |
| `fault` | behaves as if the graphics chip had reported an error: drawing stops for good and the player is told |
| `quit` | ends the game |

## Several players on one Mac

Start the app several times, each with its own socket and its own `HF_SUPPORT`, and host from one of them. `Tests/HFNetTests/run.sh tool net-host --help` does the same without windows and with a bad network if you ask for one.
