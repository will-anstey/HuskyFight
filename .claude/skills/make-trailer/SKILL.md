---
name: make-trailer
description: How to make a trailer, teaser or promo film for HuskyFight from the real game - plan, music, filming one picture at a time, titles, edit, sound mix, 4K export and checks. Use this whenever somebody asks for a trailer, teaser, gameplay film, launch video, cinematic shots or a short clip of the game for YouTube or social media, wants to change or extend the existing trailer, or asks how it was made.
---

# Making a HuskyFight trailer

The first trailer (28 December 2026, 45 seconds, 43 shots, 4K at 60 pictures a second) is linked at the top of the project's `README.md`. Its folder
was removed afterwards on purpose and was never in git. This skill holds what it took to make it: the method, the design of the tools, the numbers that
work, and the mistakes that need not be made again. The tools have to be written again, in the size that the new film needs.

| Read | When |
|---|---|
| `references/example-45s.md` | first: the complete plan of the finished trailer, as a model for a new one |
| `references/film-tool.md` | before writing the program that films the game |
| `references/shots.md` | before staging a shot: format of a shot file, acting, camera, light |
| `references/spots.md` | when choosing places: tested cameras, sun table, trains, obstacles |
| `references/edit-and-titles.md` | before cutting and lettering |
| `references/music-and-sound.md` | before composing and mixing |
| `references/export-and-checks.md` | before the final render, and for the list of checks |
| `references/husky-paws.md` | if the Husky's hands or chest are seen close up |

## Rules that are not up for discussion

**The Mac comes first.** Faults in our GPU work have taken this machine down before.
1. One program draws at a time: film tool, editor, `hf-view`, Blender and the game together count. Nobody loads the campus while another program draws.
2. Check that nobody is playing (`pgrep -fl HuskyFight`) and that memory is free (`sysctl vm.swapusage`) before anything draws. If the game starts, wait.
3. A program whose memory has been compressed or swapped out must not go on drawing. It starts afresh.
4. At the first GPU error everything stops. Look for the cause, then go on in small steps. Never simply try again.
5. Read "GPU safety" in `docs/ARCHITECTURE.md` and run the tool's `--rehearse` before its first picture.
6. No debugger attached and nothing that puts a permission dialog on the screen.

**The game stays as it is.** Everything lives in one folder (`trailer/`) with a `build/` and an `out/` that git ignores. If a shot needs a change in the
game's code, patch a copy. `build/HuskyFight.app` is not replaced. If filming shows a fault of the game, note it and tell the user.

**What the film may show.** It is public advertising for a toy fight on the campus of a real university, and every single picture can be stopped and passed on.
- No picture on its own may look like real violence: no muzzle close to a body, no head hidden by a burst, no dark weapon large before the lens, no
  flat silhouette of somebody aiming. No blood. Hits make white or light blue clouds. Whoever is out freezes over with a comic touch.
- President Aoun is shown with respect: calm, never the butt of the joke, and nobody ever aims at him.
- No university logo or seal, no official husky mark, no real shop brands. Say "Unofficial and fan-made. Not affiliated with Northeastern University."
- Music, sounds and letters are our own, or CC0 and credited in `docs/CREDITS.md`. No existing tune, chant or fight song.
- At most three flashes within a second on a quarter of the picture. This is a health matter and is measured, see the checks.

**Publishing is the user's decision.** Do not upload, commit or push without being asked. GitHub refuses files over 100 MB, and the 4K film has about
350 MB: it belongs on YouTube, with a link in the README.

## What to ask, and what to decide yourself

Ask only for what cannot be guessed: length, where it will be shown (wide or upright), and anything that must or must not appear. Decide music, order of
shots, words and style yourself, tell the user in a few lines, and begin. What has to be installed: `ffmpeg` with libx265 and libx264, a `python3` with numpy
and Pillow, the Swift command line tools, and Blender only for new models. All of that was there in December 2026.

## The work, step by step

### 1. The plan
Write `trailer/DIRECTION.md` before any tool. It holds the idea in one paragraph, the grid of the music, a table of bars with music and picture, every word on
the screen, every shot with its name, the light of each part, and who owns which folder. Everybody who helps reads it first, and only the director changes it.
- **Start with the grid.** Choose bars and length so that a bar is a whole number of parts of the film: beats per minute = bars x 4 x 60 / seconds. 32 bars in 45 s are
  170.667, 16 bars in 30 s are 128. Cuts lie at picture `round(time x 60)`.
- **Give it an arc.** Quiet, build, silence, drop, breath, second drop, stop, title. A film that is loud from the first second has nowhere to go. The silence
  just before a drop and just before the title does more than any effect.
- **One idea per shot.** Half a second must be enough to read it. If a shot needs two sentences to explain, it is two shots.
- **Few words**, in the game's own voice. Take lines from the game where it has them.
- **One day of light** from the first to the last shot, so that forty places feel like one story.

### 2. Tools and music, side by side
These do not depend on each other and suit helpers: the film tool (director), the music (needs only the grid), the editor with titles (works with coloured slates
until takes arrive), the location scout. Settle the format of a take first (`film-tool.md`), because film tool, editor and sound all read it.

### 3. Rough versions of every shot
Film all shots badly before filming one well. Put them on the timeline with the music as soon as they exist: most weak shots are only seen there. Then always
improve the weakest one. Four rounds for a normal shot, more for the first, the title and the hero's.

### 4. Look, honestly
Look at every contact sheet and at single pictures in full size: hands, feet, faces, what stands behind a head, the first and the last picture. Judge like an
impatient viewer who sees it once. Compare with good trailers, not with the version before. If something floats, slides or pops up, it is not finished.

### 5. Titles, transitions, sound
Titles after the pictures, because they have to find calm places in them. The sound reads the takes' events (steps, shots, glass), so it is made again after
every change of the edit. Never move a moment on the timeline without running the mix again.

### 6. Freeze, film in 4K, export
When the draft film passes all checks: 4K takes of everything (about an hour for 43 shots), compare them with the drafts, mix, render, export, and run every check on
the finished files. Then look at pictures from the finished files, not from the master.

### 7. Report
Say what was made, where the files are, their size and length, which checks passed, and what was not checked. Nobody can listen inside a script: say that the
music was measured and not heard, and ask the user to listen. Name what `build/` weighs (21 GB last time) and that it can be deleted.

## Working with helpers

- One folder per helper, written into the plan. Shot files are one per shot, so nobody edits the same file.
- Helpers never draw by themselves. They send orders to the one film server and wait. Four or five shots per order, so that others get a turn.
- Give each of them the plan, the reference file for their craft and the exact list of their shots. Ask for a report with: what is seen, when the strongest moment is,
  direction of movement at both ends, where words fit, what they would still improve.
- Look at their pictures yourself. A report that a shot is good is not a look at the shot.
- A usage limit can stop helpers in the middle. Shot files and takes on the disk are the memory, so keep notes in the shot's `note`.

## What cost the most time

- **A second program that loads while the first one draws** hung the GPU twice. One film server for everybody ended that and made drafts 3 s long.
- **An editor that opened all 43 takes at once** took 20 GB and pushed the film server's memory to the disk: GPU timeout. Decode only the picture that is needed.
- **Random numbers in the renderer.** Draft and 4K take looked different until every source of chance was seeded by shot and place.
- **Flat light.** The presets are overcast. Clear sky with a low sun behind the actors changed more than any camera.
- **Words over faces and over flying snow.** Both need a check in the editor, the eye gets used to them.
- **Rapid cuts that also flash.** Entrances with light add up. Measure early, not after the final render.
- **Encoders that raise the peaks of the sound.** Measure true peak on the finished mp4, not on the wav.
