"""
stress_test.py — Multi-seed stress testing for planner robustness
=================================================================
Run this locally to verify your planner works across different seeds,
not just the VPL seed (2026).

Usage:
    python stress_test.py                    # quick test: 5 seeds, 3 pairs, envs 1-2
    python stress_test.py --full             # thorough: 10 seeds, 5 pairs, all envs
    python stress_test.py --env 2 --seeds 20 # 20 seeds on env 2 only
    python stress_test.py --force-composite  # disable independent fast path
"""

import sys
import time
import argparse
import numpy as np

from motion_planning_env import make_env

# Import planner
import planner as planner_module

def validate_path_quick(env, paths, start_configs, goal_configs):
    """
    Quick path validation (same logic as evaluate.py).
    Returns (valid, reason, path_length).
    """
    num_robots = env.num_robots

    if paths is None:
        return False, "Planner returned None", 0.0

    if len(paths) != num_robots:
        return False, f"Expected {num_robots} paths, got {len(paths)}", 0.0

    for i, path in enumerate(paths):
        if path is None or len(path) < 2:
            return False, f"Robot {i}: path is None or too short", 0.0

        start_diff = np.linalg.norm(
            np.array(path[0]) - np.array(start_configs[i]))
        if start_diff > 1e-3:
            return False, f"Robot {i}: doesn't start at start (diff={start_diff:.6f})", 0.0

        goal_diff = np.linalg.norm(
            np.array(path[-1]) - np.array(goal_configs[i]))
        if goal_diff > 1e-3:
            return False, f"Robot {i}: doesn't end at goal (diff={goal_diff:.6f})", 0.0

    # Check composite collisions at every synchronized step
    max_path_len = max(len(p) for p in paths)
    total_length = 0.0

    for step in range(max_path_len):
        composite = []
        for i, path in enumerate(paths):
            idx = min(step, len(path) - 1)
            composite.append(path[idx])

        if env.check_collision_all(composite):
            return False, f"Collision at step {step}", 0.0

        if step > 0:
            for i, path in enumerate(paths):
                prev_idx = min(step - 1, len(path) - 1)
                curr_idx = min(step, len(path) - 1)
                if prev_idx == curr_idx:
                    continue
                q_prev = np.array(path[prev_idx])
                q_curr = np.array(path[curr_idx])
                total_length += np.linalg.norm(q_curr - q_prev)

    return True, "", total_length


def run_stress_test(envs, seeds, pairs_per_seed, force_composite=False):
    planner = planner_module.get_planner()

    # If forcing composite, monkey-patch to skip independent planning
    if force_composite:
        print("\n*** FORCE-COMPOSITE MODE: Disabling independent fast path ***\n")

    results = {}
    
    for env_id in envs:
        num_robots = {1: 1, 2: 2, 3: 3, 4: 5}[env_id]
        env_label = f"Env{env_id} ({num_robots}R)"
        print(f"\n{'='*60}")
        print(f"  {env_label}")
        print(f"{'='*60}")

        total_solved = 0
        total_pairs = 0
        total_time = 0.0
        total_length = 0.0
        failures = []

        for seed in seeds:
            try:
                env = make_env(env_id, gui=False, seed=seed)
            except Exception as e:
                print(f"  Seed {seed}: Failed to create env: {e}")
                continue

            try:
                config_pairs = env.generate_config_pairs(num_pairs=pairs_per_seed)
            except Exception as e:
                print(f"  Seed {seed}: Failed to generate configs: {e}")
                env.close()
                continue

            seed_solved = 0
            seed_times = []

            for pair_idx, (start_cfg, goal_cfg) in enumerate(config_pairs):
                total_pairs += 1

                try:
                    t0 = time.time()
                    
                    if force_composite:
                        # Call plan but we need to modify behavior
                        # We'll set a flag the planner can check
                        planner._force_composite = True
                    
                    paths = planner.plan(env, start_cfg, goal_cfg)
                    
                    if force_composite:
                        planner._force_composite = False
                    
                    wall_time = time.time() - t0

                    valid, reason, path_length = validate_path_quick(
                        env, paths, start_cfg, goal_cfg)

                    if valid:
                        seed_solved += 1
                        total_solved += 1
                        total_time += wall_time
                        total_length += path_length
                        seed_times.append(wall_time)
                        status = f"OK  {wall_time:.3f}s  len={path_length:.1f}"
                    else:
                        failures.append((seed, pair_idx, reason))
                        status = f"FAIL: {reason}"

                except Exception as e:
                    failures.append((seed, pair_idx, str(e)))
                    status = f"ERROR: {e}"

                print(f"  Seed {seed} pair {pair_idx+1}/{pairs_per_seed}: {status}")

            env.close()

            if seed_times:
                avg_t = sum(seed_times) / len(seed_times)
                print(f"  Seed {seed} summary: {seed_solved}/{pairs_per_seed} solved, "
                      f"avg={avg_t:.3f}s")
            else:
                print(f"  Seed {seed} summary: {seed_solved}/{pairs_per_seed} solved")

        # Environment summary
        results[env_id] = {
            "solved": total_solved,
            "total": total_pairs,
            "avg_time": total_time / max(1, total_solved),
            "avg_length": total_length / max(1, total_solved),
            "failures": failures,
        }

        print(f"\n  {env_label} TOTAL: {total_solved}/{total_pairs} solved")
        if total_solved > 0:
            print(f"  Avg time: {total_time/total_solved:.3f}s, "
                  f"Avg length: {total_length/total_solved:.1f}")
        if failures:
            print(f"  FAILURES ({len(failures)}):")
            for seed, pair, reason in failures[:5]:
                print(f"    Seed {seed} pair {pair}: {reason}")
            if len(failures) > 5:
                print(f"    ... and {len(failures)-5} more")

    # Final summary
    print(f"\n{'='*60}")
    print(f"  FINAL SUMMARY")
    print(f"{'='*60}")
    all_good = True
    for env_id in envs:
        r = results.get(env_id, {})
        s, t = r.get("solved", 0), r.get("total", 0)
        status = "PASS" if s == t else "*** FAIL ***"
        print(f"  Env{env_id}: {s}/{t} {status}")
        if s != t:
            all_good = False

    if all_good:
        print(f"\n  ALL TESTS PASSED")
    else:
        print(f"\n  *** SOME TESTS FAILED — FIX BEFORE SUBMITTING ***")

    return all_good


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stress test planner")
    parser.add_argument("--env", type=int, action="append", default=None,
                        help="Environment(s) to test (default: 1,2)")
    parser.add_argument("--seeds", type=int, default=5,
                        help="Number of random seeds to test (default: 5)")
    parser.add_argument("--pairs", type=int, default=3,
                        help="Pairs per seed (default: 3)")
    parser.add_argument("--full", action="store_true",
                        help="Full test: 10 seeds, 5 pairs, all envs")
    parser.add_argument("--force-composite", action="store_true",
                        help="Disable independent fast path, force composite RRT")
    args = parser.parse_args()

    if args.full:
        envs = [1, 2, 3, 4]
        n_seeds = 10
        n_pairs = 5
    else:
        envs = args.env if args.env else [1, 2]
        n_seeds = args.seeds
        n_pairs = args.pairs

    # Generate diverse seeds
    base_seeds = [2026, 42, 12345, 99999, 7, 2025, 314, 271828, 1337, 8675309,
                  11111, 22222, 33333, 44444, 55555, 66666, 77777, 88888, 99, 1]
    seeds = base_seeds[:n_seeds]

    print(f"Stress test: envs={envs}, seeds={seeds}, pairs={n_pairs}")
    print(f"Force composite: {args.force_composite}")

    run_stress_test(envs, seeds, n_pairs, force_composite=args.force_composite)
