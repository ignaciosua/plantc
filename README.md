# Plant Growth Simulator (C + raylib)

Interactive 3D procedural tree simulator focused on live shape editing for trunk, branches, and leaves.

## Features

- Real-time tree generation and growth animation
- Live control panel (no forced regenerate for normal slider edits)
- Organized slider categories with scroll support:
  - Trunk
  - Branches
  - Leaves
  - Environment
- Manual snapshots and automatic preset sweep snapshots
- 5 quick presets (`1-5`)
- Wireframe toggle and random seed regeneration

## Requirements

- Linux
- GCC (C11)
- `raylib` development libraries

## Build and Run

```bash
make
./plant_sim
```

Or:

```bash
make run
```

Clean build artifact:

```bash
make clean
```

## Controls

- `LMB/RMB drag`: orbit camera
- `Mouse wheel`: zoom
- `SPACE`: start/stop growth (or restart growth when complete)
- `R`: regenerate with random seed
- `W`: toggle wireframe
- `P`: save user snapshot
- `1-5`: apply preset and regenerate
- Sliders and checkboxes are live from the right panel

## Output Files

- `plant_growth.log`: growth cycle summaries
- `plant_user_snapshots.log`: manual snapshots (`P`)
- `plant_param_snapshots.log`: automatic preset sweep snapshots

## Optional Automation

Run an automatic preset snapshot sweep:

```bash
PLANT_AUTO_PRESET_SNAPSHOTS=1 ./plant_sim
```

This runs each preset, waits for growth completion, and appends snapshot diagnostics to `plant_param_snapshots.log`.

## Project Files

- `plant_sim.c`: main simulator source
- `Makefile`: build/run/clean targets

