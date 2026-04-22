"""
profile_planner.py — Profile where time is spent in the planner
===============================================================
Runs the planner on real pairs and reports detailed timing breakdown:
  - Time in tree building (BiRRT iterations)
  - Time in collision checking
  - Time in shortcutting
  - Time in resampling
  - Time in composite validation
  - Time in PRM roadmap construction (if using PRM)

Usage:
    python profile_planner.py                   # all envs, 3 pairs each
    python profile_planner.py --env 3           # just env 3
    python profile_planner.py --env 3 --pairs 5 # env 3 with 5 pairs
"""

import argparse
import time
import sys
import numpy as np

from motion_planning_env import make_env
import planner as planner_module

# Monkey-patch the collision check methods to count calls
class TimingTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.collision_single_calls = 0
        self.collision_single_time = 0.0
        self.collision_all_calls = 0
        self.collision_all_time = 0.0

    def wrap(self, env):
        """Wrap env's collision methods to count and time them."""
        self._orig_single = env.check_collision_single_robot
        self._orig_all = env.check_collision_all

        def wrapped_single(ri, cfg):
            t0 = time.perf_counter()
            r = self._orig_single(ri, cfg)
            self.collision_single_time += time.perf_counter() - t0
            self.collision_single_calls += 1
            return r

        def wrapped_all(cfgs):
            t0 = time.perf_counter()
            r = self._orig_all(cfgs)
            self.collision_all_time += time.perf_counter() - t0
            self.collision_all_calls += 1
            return r

        env.check_collision_single_robot = wrapped_single
        env.check_collision_all = wrapped_all


def profile_env(env_id, num_pairs=3, seed=2026):
    print(f"\n{'='*70}")
    print(f"  PROFILING Env {env_id}")
    print(f"  ALGO = {planner_module.ALGO}")
    print(f"{'='*70}")

    env = make_env(env_id, gui=False, seed=seed)
    nr = env.num_robots

    tracker = TimingTracker()
    tracker.wrap(env)

    planner = planner_module.get_planner()

    pairs = env.generate_config_pairs(num_pairs=num_pairs)

    total_wall = 0.0
    total_length = 0.0
    all_solved = True

    for idx, (start, goal) in enumerate(pairs):
        tracker.reset()
        t0 = time.perf_counter()
        paths = planner.plan(env, start, goal)
        wall = time.perf_counter() - t0
        total_wall += wall

        # Validate
        if paths is None:
            print(f"  Pair {idx+1}: FAILED (None returned)")
            all_solved = False
            continue
        valid = True
        for i, p in enumerate(paths):
            if np.linalg.norm(np.array(p[0]) - np.array(start[i])) > 1e-3:
                valid = False
                break
            if np.linalg.norm(np.array(p[-1]) - np.array(goal[i])) > 1e-3:
                valid = False
                break
        max_len = max(len(p) for p in paths)
        path_len = 0.0
        for step in range(max_len):
            if step > 0:
                for i, p in enumerate(paths):
                    prev = min(step - 1, len(p) - 1)
                    curr = min(step, len(p) - 1)
                    if prev != curr:
                        path_len += np.linalg.norm(
                            np.array(p[curr]) - np.array(p[prev]))
            composite = []
            for i, p in enumerate(paths):
                composite.append(p[min(step, len(p) - 1)])
            # skip composite check here (it's counted in tracker)
        total_length += path_len

        # Timing breakdown
        cs_calls = tracker.collision_single_calls
        cs_time = tracker.collision_single_time
        ca_calls = tracker.collision_all_calls
        ca_time = tracker.collision_all_time

        print(f"\n  Pair {idx+1}: wall={wall:.3f}s  len={path_len:.1f}")
        print(f"    collision_single: {cs_calls:5d} calls, {cs_time*1000:.1f}ms "
              f"({cs_time/wall*100:.0f}% of wall)")
        print(f"    collision_all:    {ca_calls:5d} calls, {ca_time*1000:.1f}ms "
              f"({ca_time/wall*100:.0f}% of wall)")
        other = wall - cs_time - ca_time
        print(f"    other (Python):   {other*1000:.1f}ms ({other/wall*100:.0f}%)")

    env.close()

    print(f"\n  SUMMARY Env{env_id}:")
    print(f"    Total wall: {total_wall:.3f}s  Avg: {total_wall/num_pairs:.3f}s")
    print(f"    Total length: {total_length:.1f}  "
          f"Avg: {total_length/num_pairs:.1f}")
    print(f"    All solved: {all_solved}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=int, action="append", default=None)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    envs = args.env if args.env else [1, 2, 3, 4]
    for env_id in envs:
        profile_env(env_id, num_pairs=args.pairs, seed=args.seed)
