"""
hard_test.py — Test planner against harder environments
========================================================
Adds extra obstacles and/or uses adversarial start/goal configs
to stress-test inter-robot collision handling.

Usage:
    python hard_test.py                     # run all hard tests
    python hard_test.py --gui               # with visualization
    python hard_test.py --test walls        # specific test only
    python hard_test.py --test crowded --gui # watch the hard one
"""

import sys
import time
import argparse
import numpy as np
import pybullet as p

from motion_planning_env import make_env, create_box_obstacle
import planner as planner_module


def validate_path(env, paths, start_configs, goal_configs):
    """Same validation as evaluate.py"""
    num_robots = env.num_robots
    if paths is None:
        return False, "Planner returned None", 0.0
    if len(paths) != num_robots:
        return False, f"Expected {num_robots} paths, got {len(paths)}", 0.0

    for i, path in enumerate(paths):
        if path is None or len(path) < 2:
            return False, f"Robot {i}: path too short", 0.0
        if np.linalg.norm(np.array(path[0]) - np.array(start_configs[i])) > 1e-3:
            return False, f"Robot {i}: wrong start", 0.0
        if np.linalg.norm(np.array(path[-1]) - np.array(goal_configs[i])) > 1e-3:
            return False, f"Robot {i}: wrong goal", 0.0

    max_len = max(len(pp) for pp in paths)
    total_length = 0.0
    for step in range(max_len):
        composite = []
        for i, path in enumerate(paths):
            idx = min(step, len(path) - 1)
            composite.append(path[idx])
        if env.check_collision_all(composite):
            return False, f"Collision at step {step}", 0.0
        if step > 0:
            for i, path in enumerate(paths):
                pi = min(step - 1, len(path) - 1)
                ci = min(step, len(path) - 1)
                if pi != ci:
                    total_length += np.linalg.norm(
                        np.array(path[ci]) - np.array(path[pi]))
    return True, "", total_length


def add_box(env, pos, half_extents, color=(0.8, 0.2, 0.2, 0.9)):
    """Add an extra box obstacle to the environment."""
    obs_id = create_box_obstacle(pos, half_extents, color=color,
                                  physics_client=env.physics_client)
    env.obstacle_ids.append(obs_id)
    return obs_id


def find_collision_free_config(env, robot_idx, seed_config, max_attempts=2000):
    """
    Find a collision-free config near seed_config by small random perturbations.
    """
    cfg = np.array(seed_config, dtype=float)
    if not env.check_collision_single_robot(robot_idx, cfg.tolist()):
        return cfg.tolist()

    for _ in range(max_attempts):
        perturbed = cfg + np.random.uniform(-0.3, 0.3, 6)
        if not env.check_collision_single_robot(robot_idx, perturbed.tolist()):
            return perturbed.tolist()

    # Fallback: fully random
    for _ in range(max_attempts):
        rand_cfg = np.random.uniform(-np.pi, np.pi, 6)
        if not env.check_collision_single_robot(robot_idx, rand_cfg.tolist()):
            return rand_cfg.tolist()

    return None


def find_composite_free(env, configs, max_attempts=2000):
    """
    Given per-robot configs, perturb slightly until check_collision_all passes.
    """
    configs = [np.array(c, dtype=float) for c in configs]

    # Check if already free
    if not env.check_collision_all([c.tolist() for c in configs]):
        return [c.tolist() for c in configs]

    for _ in range(max_attempts):
        perturbed = []
        for c in configs:
            perturbed.append((c + np.random.uniform(-0.2, 0.2, 6)).tolist())
        # Check individual first
        all_ok = True
        for ri, pc in enumerate(perturbed):
            if env.check_collision_single_robot(ri, pc):
                all_ok = False
                break
        if all_ok and not env.check_collision_all(perturbed):
            return perturbed

    return None


# ======================================================================
# TEST SCENARIOS
# ======================================================================

def test_many_obstacles_1r(gui=False):
    """Env1 but with 5 extra box obstacles creating a maze-like workspace."""
    print("\n--- Test: 1R with many obstacles ---")
    env = make_env(1, gui=gui, seed=42)

    # Add extra obstacles scattered around the workspace
    add_box(env, [-0.3, 0.3, 0.3], [0.08, 0.08, 0.3], color=(0.2, 0.6, 0.2, 0.8))
    add_box(env, [0.2, -0.3, 0.25], [0.1, 0.06, 0.25], color=(0.2, 0.2, 0.8, 0.8))
    add_box(env, [0.0, 0.4, 0.2], [0.15, 0.05, 0.2], color=(0.8, 0.8, 0.2, 0.8))
    add_box(env, [-0.4, -0.2, 0.35], [0.06, 0.12, 0.35], color=(0.6, 0.2, 0.6, 0.8))
    add_box(env, [0.3, 0.0, 0.15], [0.05, 0.2, 0.15], color=(0.2, 0.8, 0.8, 0.8))

    return env, "1R_many_obstacles"


def test_walls_2r(gui=False):
    """Env2 with extra walls creating narrow passages."""
    print("\n--- Test: 2R with wall obstacles ---")
    env = make_env(2, gui=gui, seed=42)

    # Add walls that force robots through narrow gaps
    add_box(env, [-0.3, 0.2, 0.3], [0.02, 0.15, 0.3], color=(0.2, 0.6, 0.2, 0.8))
    add_box(env, [0.3, -0.2, 0.3], [0.02, 0.15, 0.3], color=(0.2, 0.2, 0.8, 0.8))
    add_box(env, [0.0, 0.3, 0.2], [0.3, 0.02, 0.2], color=(0.8, 0.8, 0.2, 0.8))

    return env, "2R_walls"


def test_crowded_2r(gui=False):
    """Env2 with many obstacles in the overlap zone between robots."""
    print("\n--- Test: 2R crowded overlap zone ---")
    env = make_env(2, gui=gui, seed=42)

    # Pack the center (overlap zone) with obstacles
    for y in [-0.2, 0.0, 0.2]:
        for z in [0.15, 0.35, 0.55]:
            add_box(env, [0.0, y, z], [0.04, 0.04, 0.04],
                    color=(0.9, 0.3, 0.1, 0.7))

    return env, "2R_crowded"


def test_corridor_3r(gui=False):
    """Env3 with walls creating corridors between robots."""
    print("\n--- Test: 3R corridor ---")
    env = make_env(3, gui=gui, seed=42)

    # Walls between each pair of robots
    add_box(env, [-0.3, 0.3, 0.3], [0.2, 0.02, 0.3], color=(0.2, 0.6, 0.2, 0.8))
    add_box(env, [0.3, 0.3, 0.3], [0.2, 0.02, 0.3], color=(0.2, 0.2, 0.8, 0.8))
    add_box(env, [0.0, -0.1, 0.25], [0.15, 0.15, 0.25], color=(0.8, 0.8, 0.2, 0.8))

    return env, "3R_corridor"


def test_dense_5r(gui=False):
    """Env4 with extra obstacles making the 5-robot case harder."""
    print("\n--- Test: 5R dense obstacles ---")
    env = make_env(4, gui=gui, seed=42)

    # Ring of obstacles around the center
    import math as m
    for angle_deg in range(0, 360, 60):
        angle = m.radians(angle_deg)
        x = 0.35 * m.cos(angle)
        y = 0.35 * m.sin(angle)
        add_box(env, [x, y, 0.3], [0.05, 0.05, 0.3],
                color=(0.9, 0.5, 0.1, 0.7))

    return env, "5R_dense"


# ======================================================================
# RUNNER
# ======================================================================

def run_test(env, test_name, num_pairs=5, gui=False):
    """Run planner on environment with random collision-free configs."""
    planner = planner_module.get_planner()
    nr = env.num_robots

    solved = 0
    times = []
    lengths = []
    failures = []

    for pair_idx in range(num_pairs):
        # Generate a collision-free config pair
        try:
            start = env.sample_collision_free_config()
            goal = env.sample_collision_free_config()
        except RuntimeError as e:
            print(f"  Pair {pair_idx+1}: Could not generate configs: {e}")
            failures.append((pair_idx, "config_gen_failed"))
            continue

        try:
            t0 = time.time()
            paths = planner.plan(env, start, goal)
            wall_time = time.time() - t0

            valid, reason, path_length = validate_path(env, paths, start, goal)

            if valid:
                solved += 1
                times.append(wall_time)
                lengths.append(path_length)
                print(f"  Pair {pair_idx+1}: OK  {wall_time:.3f}s  "
                      f"len={path_length:.1f}")

                # Visualize if GUI
                if gui and paths:
                    max_len = max(len(pp) for pp in paths)
                    for step in range(0, max_len, 3):
                        for ri in range(nr):
                            idx = min(step, len(paths[ri]) - 1)
                            env.set_joint_positions(ri, paths[ri][idx])
                        time.sleep(0.01)
                    time.sleep(1.0)
            else:
                failures.append((pair_idx, reason))
                print(f"  Pair {pair_idx+1}: FAIL  {reason}")

        except Exception as e:
            failures.append((pair_idx, str(e)))
            print(f"  Pair {pair_idx+1}: ERROR  {e}")

    # Summary
    print(f"\n  {test_name}: {solved}/{num_pairs} solved")
    if times:
        print(f"  Avg time: {sum(times)/len(times):.3f}s  "
              f"Max time: {max(times):.3f}s  "
              f"Avg length: {sum(lengths)/len(lengths):.1f}")
    if failures:
        print(f"  Failures:")
        for pair, reason in failures:
            print(f"    Pair {pair+1}: {reason}")

    env.close()
    return solved, num_pairs, failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--test", type=str, default=None,
                        help="Run specific test: many_obs, walls, crowded, "
                             "corridor, dense")
    parser.add_argument("--pairs", type=int, default=5)
    args = parser.parse_args()

    all_tests = {
        "many_obs": test_many_obstacles_1r,
        "walls": test_walls_2r,
        "crowded": test_crowded_2r,
        "corridor": test_corridor_3r,
        "dense": test_dense_5r,
    }

    if args.test:
        tests_to_run = {args.test: all_tests[args.test]}
    else:
        tests_to_run = all_tests

    total_solved = 0
    total_pairs = 0
    all_failures = []

    for name, test_fn in tests_to_run.items():
        env, label = test_fn(gui=args.gui)
        s, t, f = run_test(env, label, num_pairs=args.pairs, gui=args.gui)
        total_solved += s
        total_pairs += t
        all_failures.extend(f)

    print(f"\n{'='*60}")
    print(f"  HARD TEST SUMMARY: {total_solved}/{total_pairs} solved")
    if all_failures:
        print(f"  {len(all_failures)} failures — INVESTIGATE")
    else:
        print(f"  ALL HARD TESTS PASSED")
    print(f"{'='*60}")
