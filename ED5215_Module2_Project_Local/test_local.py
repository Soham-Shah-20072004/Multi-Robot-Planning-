"""
test_local.py — Local Testing Script
======================================

Run this script to test your planner locally before submitting.
It runs your planner on all 4 environments and shows results.

Usage:
    python test_local.py               # Run all envs (headless)
    python test_local.py --gui         # Run with GUI (visualise)
    python test_local.py --env 1       # Run only environment 1
    python test_local.py --env 2 --gui # Env 2 with GUI
    python test_local.py --pairs 3     # Only 3 pairs (faster testing)
"""

import argparse
import time
import sys
import numpy as np

from motion_planning_env import make_env
from planner import get_planner


def test_environment(env_id, gui=False, num_pairs=10, seed=2026):
    """Test planner on a single environment."""
    num_robots_map = {1: 1, 2: 2, 3: 3, 4: 5}
    num_robots = num_robots_map[env_id]

    print(f"\n{'='*60}")
    print(f"Environment {env_id}: {num_robots} UR5 robot(s)")
    print(f"{'='*60}")

    # Create environment
    env = make_env(env_id, gui=gui, seed=seed)
    print(f"  Robots loaded at: {env.robot_base_positions}")
    print(f"  Obstacles: {len(env.obstacle_ids)}")

    # Generate config pairs
    print(f"\nGenerating {num_pairs} collision-free (start, goal) pairs...")
    pairs = env.generate_config_pairs(num_pairs=num_pairs)

    # Create planner
    planner = get_planner()

    successes = 0
    total_time = 0.0
    total_length = 0.0

    for i, (start, goal) in enumerate(pairs):
        print(f"\n--- Pair {i+1}/{num_pairs} ---")

        # Print start/goal summary
        for r in range(num_robots):
            s = [f"{v:.2f}" for v in start[r]]
            g = [f"{v:.2f}" for v in goal[r]]
            print(f"  Robot {r}: start=[{', '.join(s)}]")
            print(f"           goal =[{', '.join(g)}]")

        # Plan
        t0 = time.time()
        try:
            # Show start/goal ghost robots in GUI
            if gui:
                env.visualize_start_goal(start, goal)
                env.set_all_joint_positions(start)
                time.sleep(0.5)

            paths = planner.plan(env, start, goal)
        except Exception as e:
            print(f"  PLANNER ERROR: {e}")
            paths = None
        t1 = time.time()
        wall_time = t1 - t0

        if paths is None:
            print(f"  Result: FAILED (planner returned None)")
            print(f"  Time: {wall_time:.3f}s")
            continue

        # Basic validation
        valid = True
        path_length = 0.0
        for r in range(num_robots):
            if paths[r] is None or len(paths[r]) < 2:
                print(f"  Robot {r}: invalid path (None or too short)")
                valid = False
                continue

            # Check start/goal match
            start_diff = np.linalg.norm(
                np.array(paths[r][0]) - np.array(start[r]))
            goal_diff = np.linalg.norm(
                np.array(paths[r][-1]) - np.array(goal[r]))

            if start_diff > 1e-3:
                print(f"  Robot {r}: start mismatch (diff={start_diff:.4f})")
                valid = False
            if goal_diff > 1e-3:
                print(f"  Robot {r}: goal mismatch (diff={goal_diff:.4f})")
                valid = False

            # Path length
            for j in range(1, len(paths[r])):
                path_length += np.linalg.norm(
                    np.array(paths[r][j]) - np.array(paths[r][j-1]))

        # Quick composite collision check (sample a few steps)
        if valid:
            max_len = max(len(p) for p in paths)
            check_steps = list(range(0, max_len, max(1, max_len // 20)))
            for step in check_steps:
                composite = []
                for r in range(num_robots):
                    idx = min(step, len(paths[r]) - 1)
                    composite.append(paths[r][idx])
                if env.check_collision_all(composite):
                    print(f"  COLLISION detected at step {step}!")
                    valid = False
                    break

        status = "PASS" if valid else "FAIL"
        print(f"  Result: {status}")
        print(f"  Time: {wall_time:.3f}s")
        print(f"  Path length: {path_length:.2f}")
        for r in range(num_robots):
            if paths[r] is not None:
                print(f"  Robot {r}: {len(paths[r])} waypoints")

        if valid:
            successes += 1
            total_time += wall_time
            total_length += path_length

        # Visualise if GUI
        if gui and paths is not None and valid:
            print("  Visualising path (press Ctrl+C to skip)...")
            try:
                env.visualize_multi_robot_paths(paths, dt=0.01)
                time.sleep(0.5)
            except KeyboardInterrupt:
                pass

        # Clear ghost robots before next pair
        if gui:
            env.clear_start_goal()

    # Summary
    print(f"\n{'='*60}")
    print(f"SUMMARY — Environment {env_id} ({num_robots} robot(s))")
    print(f"{'='*60}")
    print(f"  Pairs solved: {successes}/{num_pairs}")
    if successes > 0:
        print(f"  Avg planning time: {total_time/successes:.3f}s")
        print(f"  Avg path length:   {total_length/successes:.2f}")
    print()

    env.close()
    return successes, num_pairs


def main():
    parser = argparse.ArgumentParser(
        description="Test your motion planner locally")
    parser.add_argument("--gui", action="store_true",
                        help="Enable PyBullet GUI visualisation")
    parser.add_argument("--env", type=int, default=None,
                        help="Run only this environment (1-4)")
    parser.add_argument("--pairs", type=int, default=10,
                        help="Number of start/goal pairs (default: 10)")
    parser.add_argument("--seed", type=int, default=2026,
                        help="Random seed (default: 2026)")
    args = parser.parse_args()

    envs = [args.env] if args.env else [1, 2, 3, 4]
    overall_pass = 0
    overall_total = 0

    for env_id in envs:
        s, t = test_environment(env_id, gui=args.gui,
                                num_pairs=args.pairs, seed=args.seed)
        overall_pass += s
        overall_total += t

    print(f"\n{'#'*60}")
    print(f"OVERALL: {overall_pass}/{overall_total} pairs solved")
    print(f"{'#'*60}")


if __name__ == "__main__":
    main()
