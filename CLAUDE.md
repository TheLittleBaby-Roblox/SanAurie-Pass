# Heist puzzle assistant — San Aurie (Roblox)

## What this project is

A Python desktop program that helps solve the heist minigames in the Roblox game San Aurie. The player picks the puzzle type on a floating panel (or with a hotkey) and the program:

1. Captures the puzzle region on screen.
2. Reads its state with computer vision (OpenCV, OCR and, if needed, YOLO).
3. Computes the solution.
4. Executes it with simulated clicks and key presses.

It is an academic AI project: use pretrained models from the internet, train nothing from scratch (only light YOLO fine-tuning if a puzzle requires it).

## Rules that are never broken

- Everything works FROM OUTSIDE the game: screen capture + simulated mouse/keyboard input only.
- Never inject code into Roblox, use executors, read/write process memory or modify client files.
- The assistant only acts when the user activates it from the panel or a hotkey. No automatic detection that clicks on its own.
- There must always be an immediate pause/stop key (default: F12).
- Testing only on a private server with an alt account.

## Stack

- Python 3.11, Windows
- Environment: Miniconda/Anaconda, local environment in `./env` (`environment.yml`); pip dependencies in `requirements.txt`
- GPU: RTX 3060 → PyTorch with CUDA (cu132 index) for EasyOCR and YOLO
- Panel UI: PyQt6 (always on top, frameless, semi-transparent, never takes focus)
- Global hotkeys: pynput
- Capture: mss (only the window/puzzle region)
- Vision: OpenCV + NumPy
- OCR: EasyOCR (alternative: PaddleOCR)
- Piece detection (optional, only if OpenCV is not enough): ultralytics YOLO11n fine-tuned from COCO weights
- Simulated input: pydirectinput (Roblox ignores part of pyautogui's input)
- Config: YAML/JSON files (colors, thresholds, regions, keys)

### Environment

```bash
conda env create -f environment.yml -p ./env
conda activate ./env
```

To update after changing `requirements.txt`: `conda env update -f environment.yml -p ./env --prune`.

### Running

```bash
python src/main.py                              # panel + hotkeys
python src/main.py --debug                      # same, saving src/debug/<timestamp>_<puzzle>/ per attempt
python src/tools/record.py --puzzle <name>      # record captures for the catalog (--crop --fps 60)
pytest                                          # tests (config in pytest.ini)
```

## Folder structure

Every folder lives under `src/`; the repo root only holds environment and tooling files.

```
SanAurie-Pass/
├── CLAUDE.md, environment.yml, requirements.txt, pytest.ini, .gitignore
├── env/                        # local conda environment (not in git)
└── src/
    ├── main.py                 # starts the panel and the hotkeys
    ├── config/
    │   ├── settings.yaml       # keys, window, FPS, debug mode
    │   └── puzzles/            # one .yaml per puzzle type (colors, thresholds, region)
    ├── app/
    │   ├── config.py           # YAML loading and path resolution
    │   ├── safety.py           # global stop signal
    │   ├── ui/panel.py         # floating PyQt6 panel
    │   ├── hotkeys.py          # hotkeys and panic key
    │   ├── capture.py          # capture with mss
    │   ├── input.py            # clicks/keys with pydirectinput
    │   ├── calibration.py      # find the Roblox window and its scale
    │   ├── debug.py            # debug dumps (capture + what the solver saw)
    │   ├── runner.py           # runs one solver at a time in a worker thread
    │   ├── vision.py           # shared OpenCV helpers (boxes, runs, shape matching)
    │   ├── timing.py           # speed estimate / prediction for looping highlights
    │   └── solvers/
    │       ├── __init__.py     # solver registry
    │       ├── base.py         # base class: detect_state() / solve() / execute()
    │       ├── atm_hack.py     # ATM hack ("circuit"), hotkey F1
    │       └── ...             # one file per puzzle type
    ├── models/                 # downloaded or fine-tuned weights (heavy ones stay out of git)
    ├── data/
    │   ├── captures/           # raw captures of each puzzle
    │   └── labeled/            # labeled captures for YOLO
    ├── tools/
    │   └── record.py           # records captures for the catalog
    ├── tests/                  # tests on saved captures (no Roblox needed)
    └── docs/
        └── puzzle_catalog.md   # rules and captures of each minigame
```

## Architecture

Panel/hotkey → chosen solver → loop: capture → read state → decide → act → verify (until solved or timeout). Each solver inherits from `BaseSolver` and is independent; adding a new puzzle = adding one file + its config.

## Phases

1. Catalog: record every heist minigame, document its rules in `src/docs/puzzle_catalog.md`.
2. Base: PyQt6 panel, hotkeys, panic key, capture and window calibration.
3. Solvers with OpenCV/OCR, starting with the simplest puzzle.
4. YOLO only for puzzles where OpenCV fails.
5. Testing: ≥ 90 % success over 20 attempts per puzzle; < 50 ms per frame on reflex puzzles.
6. Report, README and demo video.

## Conventions

- Everything in English: file and folder names, code, comments, docstrings, config, docs and UI text. Variables and functions in snake_case.
- Type hints and short docstrings.
- No magic values in code: colors, thresholds and coordinates go in `src/config/`.
- Puzzle colors change between attempts: detect with brightness (the brightest channel,
  `app.vision.brightness`), shapes and positions, never with hue.
- Debug mode that saves the capture and what the solver "saw" to review failures.
- Every solver must be testable with images from `src/tests/` without opening Roblox.
- Before big changes, propose the plan and wait for my approval.
