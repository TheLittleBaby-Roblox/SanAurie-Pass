# San Aurie heist puzzle catalog

One section per minigame. Record captures with:

```bash
python src/tools/record.py --puzzle <name>
```

`<name>` should match the solver's `name` and its `src/config/puzzles/<name>.yaml`.
Captures land in `src/data/captures/<name>/` (not in git); copy the few that tests need
into `src/tests/images/<name>/`.

## Index

| Name | Heist / location | Input | Time limit | Planned approach | Status |
|------|------------------|-------|------------|------------------|--------|
| `atm_hack` | ATM ("Hackeo de cajero automático") | Space | ~80 s | Brightness-only shape matching + highlight timing prediction | solved in game 2/2 (F1), 30 ms latency |

## `atm_hack` — ATM hack ("circuit")

- **Where it appears:** hacking an ATM. Title in game: "HAGA CLIC EN CUALQU…" / "Hackeo de cajero autom…".
- **Captures:** `src/tests/images/atm_hack/`:
  - `col<active column>_row<highlighted row>_t<game timer>.webp`: 9 full-window 1920×1080 frames,
    column 1 active, target `N7 ON LL`.
  - `rec_*.png`: frames from a recorded manual attempt (cropped to the panel): column 2 active with
    column 1 done, two wrong-press marks, and the "ACCESO RECHAZADO" screen.
  - The whole recorded attempt (76 frames at ~9 fps) is in `src/data/captures/circuit/` (not in git).
- **Layout (at 1920×1080):** panel at x 692–1228, y 223–853. Grid of 3 columns × 12 rows of
  two-character codes (A–Z, 0–9). Columns start at x 728 / 893 / 1058, 134 px wide; rows start at
  y ≈ 347 with a 37.3 px pitch, 33 px tall. **The colors change between attempts**, so nothing in
  the solver depends on hue.
- **Goal and rules:** the header box shows one target code per column (e.g. `N7 ON LL`).
  A highlight (filled cell) moves through the active column in a loop. Press **Space** while
  the highlight is on that column's target code. On success the cell stays filled (locked) and the
  next column starts. The highlight gets faster with every column.
- **Movement patterns:** the order of the rows changes between attempts and between columns.
  Seen so far (2026-10-30/31):
  - top to bottom: `0 1 2 … 11`;
  - zigzag from the ends to the middle: `0 11 1 10 2 9 3 8 4 7 5 6` (and the same pairs
    starting elsewhere: `1 10 2 9 …`). Timeline of one in `src/tests/data/atm_zigzag_timeline.csv`;
  - evens then odds: `0 2 4 6 8 10 1 3 5 7 9 11`;
  - two forward, one back: `0 2 1 3 2 4 3 5 …`. It visits every row twice per lap, so a row
    has two different successors: **PatternTracker cannot learn this one yet**;
  - short loops over a few rows, e.g. `1 2 0 1 2 3 0 1` (not fully understood).
- **Speed:** with the `DIFICULTAD` indicator at two squares, every column ran at ~8.6 steps/s
  (~116 ms per step) in both solved attempts; earlier recordings reached ~19–23 rows/s in column 2.
- **Input:** Space only; timing is everything.
- **Time limit / attempts:** a timer starts at ~80 s and counts down. A wrong press flashes the cell
  as a dim mark for ~0.4 s. **The 3rd wrong press ends the hack**: "ACCESO RECHAZADO" with a lock
  icon covers the middle of the grid, then a "SALIDA" (exit) button.
- **Visual cues (brightness only, 0–255 on the brightest channel):**
  - Cell borders ≥ 90; background ≤ ~70; usual cell interiors 68–88.
  - Filled cell (highlight or locked code): > 60 % of the interior ≥ 150; others ≤ 15 %.
  - Wrong-press mark: interior median ~102, clearly above the column's usual cells but not filled.
  - Header: box ~156; pending codes ~190; current and done codes ~255 (the current one glows).
  - "ACCESO RECHAZADO": cells with both borders visible drop from 100 % to ≤ 56 %.
- **Measured speed:** column 1 ≈ 9.3 rows/s; column 2 ≈ 19–23 rows/s. Column 2 sometimes pauses
  ~0.1 s and then catches up (seen in the recording). Column 3: not measured yet.
- **Variations:** `DIFICULTAD` indicator (two green squares). The number of rows/columns may change
  with difficulty, so the solver detects the grid instead of assuming 3 × 12.
- **Approach:**
  - Grid: vertical border lines give the columns; the runs along a left border give the rows.
  - Target row: compare the shape of each header code with the text of every cell in its column
    (binarize, crop, scale to a fixed height, IoU). Each header code gets its own threshold so the
    current code's glow is left out. On 76 frames it finds the right rows every time (worst score
    0.77 with a ≥ 0.30 lead at 1080p; 0.66 with a 0.16 lead at 720p). EasyOCR was tested and
    rejected: it confuses `5O`/`50`, `Z8`/`28`, `5X`/`SX`, drops `T1`/`VL` and takes ~700 ms.
  - Progress: the active column is the rightmost with a filled cell (it only moves forward); a
    filled cell that stays put for 0.3 s is a locked code.
  - Timing (`app.timing.PatternTracker`): each column's order and step period are learned
    before pressing. Changes one step apart teach "row A is followed by row B"; a link counts
    after being seen twice (about two laps). The period is the slope of change times against
    step counts (the path says how many steps happened when the capture misses one), and the
    motion is trusted only while the changes stay on that grid. Returns to the previous row
    and changes much shorter than a step are flickers. Reacting on sight lands late at 20+
    steps/s, so Space is pressed ahead of time, compensating the latency. On the real zigzag
    attempt it predicts every later step within −10/+30 ms.
  - End: the grid disappearing or being covered for 0.4 s ends the attempt; after 2 misses the
    solver stops by itself so the 3rd one (the lockout) never comes from it.
- **Solver:** `src/app/solvers/atm_hack.py`, config `src/config/puzzles/atm_hack.yaml`.
  ~4 ms of analysis per frame plus ~6 ms of capture. Real-time simulations in the tests solve all
  three columns (zigzag at 9/20/35 steps/s; sequential/zigzag/sequential at 9/25/45) with every
  press in the middle of the target's step.
- **Debugging an attempt:** `python src/main.py --debug` saves `src/debug/<timestamp>_atm_hack/` with
  `events.log` (every decision), `log.tsv` (every frame), a snapshot at each press and miss, and
  `last_frames/` (the last 200 frames, raw and annotated).
- **Calibrating `timing.latency_ms`:** if a press marks the row *after* the target, the press was
  late → raise it; the row *before* → lower it. The solver also does this by itself during an
  attempt (`auto_adjust_latency`) and logs the new value to copy into the config. A miss with no
  mark at all means the key did not reach the game.
- **In game (2026-10-31):** 2 attempts solved out of 2, 3 presses each, no misses, in 5.2 s and
  5.9 s, with the default 30 ms latency. Frames took ~12 ms (capture ~8 ms). After the last
  code the panel closes ~20 ms later. All six presses were "on sight": the highlight was already
  on the target and, with ~116 ms steps, the middle of that step was still reachable. That needs
  no learned path; at faster speeds (or the "two forward, one back" pattern) it would not be enough.
- **Still unknown:** behavior at higher difficulty (faster steps?). Record with
  `python src/tools/record.py --puzzle atm_hack --crop --fps 60` (F7 to start/stop) or run the
  solver with `--debug`.

<!-- Copy the template below for every minigame -->

## Template: `<name>`

- **Where it appears:** heist, object or NPC that opens it.
- **Captures:** `src/data/captures/<name>/` — note which files show the start, the middle and success/failure.
- **Goal and rules:** what the player has to do, step by step.
- **Input:** clicks, drags, keys (which ones), holds; does timing matter?
- **Time limit / attempts:** and what happens on failure (alarm, retry, cooldown).
- **Visual cues:**
  - Start: how you can tell the puzzle is open.
  - State: what changes on screen while playing (colors, positions, numbers, text).
  - Success / failure: messages or colors at the end.
- **Variations:** does it change between attempts (layout, speed, number of pieces)?
- **Planned approach:** OpenCV (color/shape/template), OCR (which text), YOLO (only if the above is not enough).
- **Notes:** UI scaling, animations, anything that may break detection.
