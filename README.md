# HuskyFight

[Trailer](#trailer) · [Play](#play) · [Build](#build) · [Read more](#read-more) · [If something goes wrong](#if-something-goes-wrong)

## Trailer

[**▶ Watch the trailer on YouTube**](https://youtu.be/I6gwLJzHpWY)

A battle royale for the Mac, set on a 1:1 model of Northeastern University's Boston campus. Forty players jump from an airship with nothing, search real buildings for gear, and fight while a snowstorm closes in. Play against bots or with others on the same network.

Unofficial and fan-made. Not affiliated with Northeastern University.

## Play

Open `build/HuskyFight.app`. It needs macOS 27 on an Apple silicon Mac with ray tracing (M3 or later) and was made for an M3 Pro.

- **Against bots:** Play, pick the number of players and how good the bots are, start.
- **On the local network:** one player hosts, the others see the match in the list and join. macOS asks once for access to the local network; without it no match shows up. Everybody needs the same version of the game.
- **A second Mac:** copy `HuskyFight.app` over (1.5 GB), it needs nothing else. It is not signed by a registered developer, so macOS blocks the first start. Try to open it once, then go to System Settings, Privacy & Security, and click Open Anyway ([Apple's guide](https://support.apple.com/guide/mac-help/mh40616/mac)).
- **Skins:** hockey player, husky, President Aoun, and one student for each college.
- Season, time of day, graphics, sound and all keys are in Settings.

| Key | Does |
|---|---|
| W A S D | move |
| Space | jump, leave the airship, open the glider |
| Shift | sprint |
| C | crouch |
| Mouse, left button | look, use what is in the hand |
| Right button | aim |
| R | reload |
| E | pick up, open, call a lift. In a lift: tap for the next floor, hold for a list of floors |
| F | punch. Breaks glass |
| 1 to 5, wheel | choose a slot. In the airship the wheel zooms |
| G | drop |
| B | emote, hold and press 1 to 3 to choose |
| M | campus map |
| Q | mark a spot |
| X | camera over the other shoulder |
| Tab | scoreboard |
| Esc | menu |

Trains run on the Green and Orange Line tracks. They do not stop for you.

## Build

Only Apple's Command Line Tools are needed, no Xcode.

```sh
scripts/build_app.sh     # builds build/HuskyFight.app, checks it, then replaces the old one
Tests/run.sh             # tests of the world, the rules and the bots
Tests/HFNetTests/run.sh  # tests of the network code
Tests/HFRenderTests/run.sh  # tests that graphics memory is freed only when the chip is done with it
Tools/.venv/bin/python Tools/validate.py  # checks everything in Assets
```

The campus, characters, props, textures, sounds and music are made by scripts in `Tools/`. Blender 5.3 is needed only to change models.

## Read more

- `docs/ARCHITECTURE.md`: how the parts fit together, file formats, and the rules for running shaders safely
- `docs/FEEDBACK.md`: notes from playtests and what they mean for each part
- `docs/research/`: sources for buildings, rooms and people
- `docs/CREDITS.md`: map data, textures and other work by others, with licences

## If something goes wrong

- **"The graphics have stopped":** the game stops drawing after the first error of the graphics chip, so that nothing worse happens. Quit and start it again. If it comes back, choose lower graphics settings.
- **Choppy picture:** lower the quality in Settings, Graphics. Ray tracing costs the most.
- **Settings and pictures** are in `~/Library/Application Support/HuskyFight`. Deleting `settings.json` there brings back the defaults.
