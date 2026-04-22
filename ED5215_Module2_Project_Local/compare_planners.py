"""
compare_planners.py — Side-by-side algorithm comparison
========================================================
Runs the planner TWICE on identical configs with different ALGO settings,
reporting speed + quality for each.

Usage:
    python compare_planners.py                           # default compare
    python compare_planners.py --algos birrt hybrid      # pick algos
    python compare_planners.py --env 3 --pairs 10        # one env, more pairs
"""

import argparse
import time
import importlib
import numpy as np

from motion_planning_env import make_env
import planner as planner_module


def validate(env, paths, start, goal):
    if paths is None:
        return False, 0.0, "None"
    for i, p in enumerate(paths):
        if len(p) < 2:
            return False, 0.0, f"robot {i} path too short"
        if np.linalg.norm(np.array(p[0]) - np.array(start[i])) > 1e-3:
            return False, 0.0, f"robot {i} start mismatch"
        if np.linalg.norm(np.array(p[-1]) - np.array(goal[i])) > 1e-3:
            return False, 0.0, f"robot {i} goal mismatch"

    max_len = max(len(p) for p in paths)
    total = 0.0
    for step in range(max_len):
        if step > 0:
            for i, p in enumerate(paths):
                prev = min(step - 1, len(p) - 1)
                curr = min(step, len(p) - 1)
                if prev != curr:
                    total += np.linalg.norm(
                        np.array(p[curr]) - np.array(p[prev]))
        composite = [p[min(step, len(p)-1)] for p in paths]
        if env.check_collision_all(composite):
            return False, 0.0, f"collision at step {step}"
    return True, total, ""


def run_with_algo(algo, envs, num_pairs, seed):
    print(f"\n{'='*70}")
    print(f"  ALGO = {algo}")
    print(f"{'='*70}")

    # Switch ALGO in the planner module
    planner_module.ALGO = algo

    results = {}

    for env_id in envs:
        env = make_env(env_id, gui=False, seed=seed)
        planner = planner_module.get_planner()
        pairs = env.generate_config_pairs(num_pairs=num_pairs)

        times = []
        lengths = []
        failures = 0

        for idx, (start, goal) in enumerate(pairs):
            t0 = time.perf_counter()
            paths = planner.plan(env, start, goal)
            wall = time.perf_counter() - t0

            valid, length, reason = validate(env, paths, start, goal)
            if valid:
                times.append(wall)
                lengths.append(length)
            else:
                failures += 1
                print(f"  Env{env_id} pair {idx+1}: FAIL ({reason})")

        env.close()

        n = len(times)
        results[env_id] = {
            "solved": n, "total": num_pairs,
            "times": times, "lengths": lengths,
            "avg_time": sum(times)/n if n else 0,
            "avg_length": sum(lengths)/n if n else 0,
            "max_time": max(times) if n else 0,
            "min_time": min(times) if n else 0,
        }

        r = results[env_id]
        print(f"  Env{env_id}: {r['solved']}/{r['total']}  "
              f"avg={r['avg_time']:.3f}s (min={r['min_time']:.3f} "
              f"max={r['max_time']:.3f})  avgL={r['avg_length']:.1f}")

    return results


def compare(algo_a, algo_b, envs, num_pairs, seed):
    res_a = run_with_algo(algo_a, envs, num_pairs, seed)
    res_b = run_with_algo(algo_b, envs, num_pairs, seed)

    print(f"\n{'='*70}")
    print(f"  COMPARISON: {algo_a}  vs  {algo_b}")
    print(f"{'='*70}")
    print(f"  {'Env':<4} {'Algo':<10} {'solved':<8} {'avg_time':<12} "
          f"{'avg_len':<10}")
    for env_id in envs:
        ra = res_a[env_id]
        rb = res_b[env_id]
        print(f"  {env_id:<4} {algo_a:<10} {ra['solved']}/{ra['total']:<6} "
              f"{ra['avg_time']:<12.3f} {ra['avg_length']:<10.1f}")
        print(f"  {env_id:<4} {algo_b:<10} {rb['solved']}/{rb['total']:<6} "
              f"{rb['avg_time']:<12.3f} {rb['avg_length']:<10.1f}")
        # winner
        if ra['avg_time'] > 0 and rb['avg_time'] > 0:
            speedup = ra['avg_time'] / rb['avg_time']
            winner = algo_b if speedup > 1 else algo_a
            magnitude = max(speedup, 1/speedup)
            print(f"       -> {winner} is {magnitude:.2f}x faster")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--algos", nargs=2, default=["birrt", "hybrid"])
    parser.add_argument("--env", type=int, action="append", default=None)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    envs = args.env if args.env else [1, 2, 3, 4]
    compare(args.algos[0], args.algos[1], envs, args.pairs, args.seed)
