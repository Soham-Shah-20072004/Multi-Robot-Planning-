# Motion Planning Project: Multi-Robot UR5 Path Planning

## Overview

In this project you will implement motion planning algorithms for multiple UR5 robots operating in shared workspaces with obstacles. Your planner must find collision-free paths from start to goal configurations for all robots simultaneously, and you should exploit **parallel computation** to minimise planning time.

The robots use a **simplified primitive-shape URDF** (boxes, cylinders, spheres) for fast collision detection via PyBullet.

---

## Project Structure

```
project/
├── ur5_simplified.urdf          # Simplified UR5 robot description
├── motion_planning_env.py       # Environment setup (DO NOT MODIFY)
├── planner.py                   # ★ YOUR IMPLEMENTATION GOES HERE ★
├── evaluate.py                  # VPL auto-grader script (DO NOT MODIFY)
├── test_local.py                # Local testing script
├── vpl_run.sh                   # VPL build script (DO NOT MODIFY)
├── vpl_evaluate.sh              # VPL evaluation script (DO NOT MODIFY)
└── README.md                    # This file
```

---

## Environments

| Env | Robots | Description | Planning Challenge |
|-----|--------|-------------|-------------------|
| 1   | 1 UR5  | Single robot, 1 box obstacle | Baseline single-robot planning |
| 2   | 2 UR5  | Two robots, partial workspace overlap, 1 box wall between them | Pairwise coordination |
| 3   | 3 UR5  | Three robots in triangular layout, 1 central box | Multi-agent coordination |
| 4   | 5 UR5  | Five robots in cross pattern, 1 central box column | High-dimensional composite space (30 DOF) |

Each environment uses a fixed seed to generate **10 collision-free (start, goal) configuration pairs**. Your planner is evaluated on all 10 pairs per environment (40 total).

---

## What You Must Implement

Edit **`planner.py`** — specifically the `StudentPlanner.plan()` method.

### Input
- `env`: a `MotionPlanningEnv` object with collision checking methods
- `start_configs`: list of shape `(num_robots, 6)` — start joint angles
- `goal_configs`: list of shape `(num_robots, 6)` — goal joint angles

### Output
- `paths`: list of `num_robots` paths, where `paths[i]` is a list of waypoints (each a list of 6 joint values). The first waypoint must match `start_configs[i]`, the last must match `goal_configs[i]`.

### Key Constraints
- Consecutive waypoints must be close enough that linear interpolation is collision-free (recommended max step: 0.05 rad per joint).
- At every synchronised time-step, the composite configuration of **all robots** must be collision-free (including inter-robot collisions).
- Shorter paths holding at their goal while longer paths continue must remain collision-free.

---

## Parallelism Requirement

A major goal of this project is to **reduce wall-clock planning time through parallel computation**. Consider strategies such as:

- **Parallel per-robot planning**: Plan each robot's path in a separate thread/process, then coordinate.
- **Parallel tree/roadmap construction**: Build RRT trees or PRM roadmaps concurrently.
- **Parallel collision checking**: Distribute collision checks across workers.
- **Decomposition-based**: Split the composite C-space and search subspaces in parallel.
- **Priority-based with parallel refinement**: Sequentially assign priorities but refine in parallel.

You may use Python's `multiprocessing`, `threading`, `concurrent.futures`, or any other standard parallel library.

---

## Collision Checking API

```python
# Check one robot against obstacles and itself (True = collision)
env.check_collision_single_robot(robot_index, config)

# Check ALL robots simultaneously (self + obstacles + inter-robot)
env.check_collision_all(all_configs)   # all_configs: list of (num_robots, 6)
```

---

## Scoring (100 points total, 25 per environment)

Each environment is scored on three criteria:

| Criterion      | Weight | Description |
|----------------|--------|-------------|
| Correctness    | 40%    | Fraction of 10 pairs with valid collision-free paths |
| Planning Time  | 40%    | Wall-clock time (fast threshold → full marks, slow → 0) |
| Path Quality   | 20%    | Total C-space path length (shorter is better) |

### Time Thresholds (per pair, averaged)

| Env | Full Marks (≤) | Zero Marks (≥) |
|-----|---------------|----------------|
| 1   | 2 seconds     | 30 seconds     |
| 2   | 5 seconds     | 60 seconds     |
| 3   | 10 seconds    | 90 seconds     |
| 4   | 20 seconds    | 120 seconds    |

---

## Local Testing

```bash
# Install dependencies
pip install pybullet numpy

# Run all environments (headless)
python test_local.py

# Run with GUI visualisation
python test_local.py --gui

# Test only environment 2
python test_local.py --env 2

# Quick test with 3 pairs instead of 10
python test_local.py --env 1 --pairs 3

# Use a different seed
python test_local.py --seed 12345
```

---

## Submission

Submit **only `planner.py`** through the Moodle VPL activity. The auto-grader will:

1. Combine your `planner.py` with the provided framework files.
2. Run `evaluate.py` which tests all 4 environments × 10 pairs.
3. Report your grade (0–100) and per-environment breakdown.

---

## Rules

1. **Do NOT modify** `motion_planning_env.py`, `evaluate.py`, or the URDF files.
2. **Do NOT hard-code** solutions for specific seeds or configurations.
3. Your planner must work for **any** valid collision-free start/goal pair.
4. You may import any Python standard library module and `numpy`.
5. Do NOT use external planning libraries (e.g., OMPL). Implement your own algorithms.
6. Maximum evaluation time: **10 minutes** total across all environments.

---

## Suggested Approach (Hints)

1. **Start simple**: Get a basic single-robot RRT working for Env 1.
2. **Add multi-robot support**: Extend to the composite C-space or use decoupled planning.
3. **Add parallelism**: Use `multiprocessing.Pool` or `concurrent.futures.ProcessPoolExecutor` to plan for each robot in parallel.
4. **Optimise**: Consider bidirectional RRT, RRT*, PRM, or lazy collision checking.
5. **Coordinate**: For multi-robot, add a conflict resolution layer (e.g., CBS-style conflict-based search, priority planning, or velocity tuning).

---

## Dependencies

- Python 3.8+
- PyBullet (`pip install pybullet`)
- NumPy (`pip install numpy`)
