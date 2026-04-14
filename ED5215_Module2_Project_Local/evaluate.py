"""
evaluate.py — Local Evaluation Script for Motion Planning Project
==================================================================

Runs your planner on all active environments and measures:
  - Wall-clock planning time (seconds)
  - CPU time (seconds)
  - Path validity (collision-free, connects start to goal)
  - Path quality (total C-space path length)

Usage:
    python evaluate.py
"""

import os
import sys
import time
import math
import signal
import traceback
import resource
import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
NUM_PAIRS = 10          # Number of start/goal pairs per environment
SEED = 2026             # Fixed seed for reproducibility
TIMEOUT_PER_PAIR = 120  # Max seconds per (start, goal) pair
WAYPOINT_STEP = 0.05    # Max joint-space step for edge validation (rad)

# Scoring weights
WEIGHT_CORRECTNESS = 40   # Points for collision-free valid paths
WEIGHT_TIME        = 40   # Points for planning speed
WEIGHT_QUALITY     = 20   # Points for path quality

# Environment definitions
ENV_CONFIGS = [
    {"env_id": 1, "num_robots": 1, "label": "Env1 (1 robot)"},
    {"env_id": 2, "num_robots": 2, "label": "Env2 (2 robots)"},
    {"env_id": 3, "num_robots": 3, "label": "Env3 (3 robots)"},
    {"env_id": 4, "num_robots": 5, "label": "Env4 (5 robots)"},
]

# Time thresholds (seconds) — full marks if under 'fast', zero if over 'slow'
TIME_THRESHOLDS = {
    1: {"fast": 2.0,   "slow": 30.0},
    2: {"fast": 5.0,   "slow": 60.0},
    3: {"fast": 10.0,  "slow": 90.0},
    4: {"fast": 20.0,  "slow": 120.0},
}



# ---------------------------------------------------------------------------
# Timeout handler
# ---------------------------------------------------------------------------
class TimeoutError(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutError("Planning timed out")


# ---------------------------------------------------------------------------
# Path validation
# ---------------------------------------------------------------------------
def validate_path(env, paths, start_configs, goal_configs):
    """
    Validate that the planned paths are correct.

    Returns
    -------
    valid : bool
    reason : str
        Empty string if valid, error description otherwise.
    total_length : float
        Total C-space path length across all robots (0 if invalid).
    """
    num_robots = env.num_robots

    if paths is None:
        return False, "Planner returned None", 0.0

    if len(paths) != num_robots:
        return False, f"Expected {num_robots} paths, got {len(paths)}", 0.0

    for i, path in enumerate(paths):
        if path is None or len(path) < 2:
            return False, f"Robot {i}: path is None or too short", 0.0

        # Check start
        start_diff = np.linalg.norm(
            np.array(path[0]) - np.array(start_configs[i]))
        if start_diff > 1e-3:
            return False, f"Robot {i}: path doesn't start at start config " \
                          f"(diff={start_diff:.6f})", 0.0

        # Check goal
        goal_diff = np.linalg.norm(
            np.array(path[-1]) - np.array(goal_configs[i]))
        if goal_diff > 1e-3:
            return False, f"Robot {i}: path doesn't end at goal config " \
                          f"(diff={goal_diff:.6f})", 0.0

    # Check composite collisions along synchronised paths
    max_path_len = max(len(p) for p in paths)
    total_length = 0.0

    for step in range(max_path_len):
        # For each robot, pick current waypoint (clamp to last if shorter)
        composite = []
        for i, path in enumerate(paths):
            idx = min(step, len(path) - 1)
            composite.append(path[idx])

        # Check collision at this composite waypoint
        if env.check_collision_all(composite):
            return False, f"Collision at synchronised step {step}", 0.0

        # Also validate intermediate edges (between consecutive waypoints)
        if step > 0:
            for i, path in enumerate(paths):
                prev_idx = min(step - 1, len(path) - 1)
                curr_idx = min(step, len(path) - 1)
                if prev_idx == curr_idx:
                    continue
                q_prev = np.array(path[prev_idx])
                q_curr = np.array(path[curr_idx])
                edge_dist = np.linalg.norm(q_curr - q_prev)
                total_length += edge_dist

                # Check if edge step is too large (warn but don't fail)
                max_joint_step = np.max(np.abs(q_curr - q_prev))
                if max_joint_step > WAYPOINT_STEP * 5:
                    # Large step — do intermediate collision checks
                    num_checks = max(2, int(edge_dist / WAYPOINT_STEP))
                    for t_idx in range(1, num_checks):
                        t = t_idx / num_checks
                        q_interp_list = []
                        for ri, pth in enumerate(paths):
                            pi = min(step - 1, len(pth) - 1)
                            ci = min(step, len(pth) - 1)
                            q_p = np.array(pth[pi])
                            q_c = np.array(pth[ci])
                            q_interp_list.append((q_p + t * (q_c - q_p)).tolist())
                        if env.check_collision_all(q_interp_list):
                            return False, \
                                f"Edge collision between steps {step-1} " \
                                f"and {step} at t={t:.2f}", 0.0

    return True, "", total_length


# ---------------------------------------------------------------------------
# Scoring functions
# ---------------------------------------------------------------------------
def score_time(wall_time, env_id):
    """Score based on wall-clock planning time (0–1)."""
    thresholds = TIME_THRESHOLDS[env_id]
    if wall_time <= thresholds["fast"]:
        return 1.0
    elif wall_time >= thresholds["slow"]:
        return 0.0
    else:
        # Linear interpolation
        frac = (wall_time - thresholds["fast"]) / \
               (thresholds["slow"] - thresholds["fast"])
        return 1.0 - frac


def score_quality(path_length, env_id, num_robots):
    """
    Score path quality.  Lower total path length = higher score.
    We use a reference straight-line distance as the ideal (unachievable)
    lower bound and give full marks if within 3x of it.
    """
    # Heuristic: each robot's straight-line would be ~2 rad on average
    ideal = num_robots * 2.0
    if path_length <= ideal * 3:
        return 1.0
    elif path_length >= ideal * 20:
        return 0.0
    else:
        frac = (path_length - ideal * 3) / (ideal * 20 - ideal * 3)
        return 1.0 - frac


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------
def evaluate():
    """Run full evaluation and produce VPL-compatible output."""
    # Import student planner
    try:
        import planner as planner_module
        planner = planner_module.get_planner()
    except Exception as e:
        print(f"\nERROR: Failed to import planner: {e}")
        return

    from motion_planning_env import make_env

    # --- Check if student specified which environments to test ---
    # Students can add  TEST_ENVS = [1, 2]  in planner.py to only
    # evaluate those environments.  If not set, all 4 are evaluated.
    selected_envs = getattr(planner_module, 'TEST_ENVS', None)

    if selected_envs is not None:
        # Validate
        if not isinstance(selected_envs, (list, tuple)):
            selected_envs = None
        else:
            selected_envs = [e for e in selected_envs if e in (1, 2, 3, 4)]
            if not selected_envs:
                selected_envs = None

    if selected_envs is not None:
        active_envs = [c for c in ENV_CONFIGS if c["env_id"] in selected_envs]
        print(f"TEST_ENVS = {selected_envs} — evaluating only these "
              f"environments", file=sys.stderr)
    else:
        active_envs = ENV_CONFIGS
        print(f"TEST_ENVS not set — evaluating all 4 environments",
              file=sys.stderr)

    results = []
    total_score = 0.0
    max_possible = 0.0
    comments = []

    for env_cfg in active_envs:
        env_id = env_cfg["env_id"]
        label = env_cfg["label"]
        num_robots = env_cfg["num_robots"]

        print(f"\n{'='*60}", file=sys.stderr)
        print(f"Evaluating {label}", file=sys.stderr)
        print(f"{'='*60}", file=sys.stderr)

        try:
            env = make_env(env_id, gui=False, seed=SEED)
        except Exception as e:
            comments.append(f"{label}: Failed to create environment: {e}")
            continue

        # Generate random config pairs for local testing
        try:
            pairs = env.generate_config_pairs(num_pairs=NUM_PAIRS)
        except Exception as e:
            comments.append(f"{label}: Failed to generate configs: {e}")
            env.close()
            continue

        env_correct = 0
        env_times = []
        env_lengths = []
        env_cpu_times = []
        pair_results = []    # per-pair raw data for leaderboard

        for pair_idx, (start_cfg, goal_cfg) in enumerate(pairs):
            pair_label = f"{label} pair {pair_idx+1}/{NUM_PAIRS}"
            print(f"  {pair_label}...", end=" ", file=sys.stderr)

            # Set timeout
            signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(TIMEOUT_PER_PAIR)

            pair_data = {"pair": pair_idx + 1, "valid": False,
                         "wall_time": TIMEOUT_PER_PAIR,
                         "cpu_time": 0.0, "path_length": 0.0, "reason": ""}

            try:
                # Measure time
                t_start_wall = time.time()
                t_start_cpu = time.process_time()

                paths = planner.plan(env, start_cfg, goal_cfg)

                t_end_wall = time.time()
                t_end_cpu = time.process_time()

                wall_time = t_end_wall - t_start_wall
                cpu_time = t_end_cpu - t_start_cpu

                signal.alarm(0)  # Cancel timeout

                # Validate
                valid, reason, path_length = validate_path(
                    env, paths, start_cfg, goal_cfg)

                pair_data["wall_time"] = round(wall_time, 4)
                pair_data["cpu_time"] = round(cpu_time, 4)

                if valid:
                    env_correct += 1
                    env_times.append(wall_time)
                    env_cpu_times.append(cpu_time)
                    env_lengths.append(path_length)
                    pair_data["valid"] = True
                    pair_data["path_length"] = round(path_length, 2)
                    print(f"OK  wall={wall_time:.2f}s  cpu={cpu_time:.2f}s  "
                          f"len={path_length:.2f}", file=sys.stderr)
                else:
                    env_times.append(TIMEOUT_PER_PAIR)
                    pair_data["reason"] = reason
                    print(f"INVALID: {reason}", file=sys.stderr)

            except TimeoutError:
                signal.alarm(0)
                env_times.append(TIMEOUT_PER_PAIR)
                pair_data["reason"] = "timeout"
                print(f"TIMEOUT ({TIMEOUT_PER_PAIR}s)", file=sys.stderr)

            except Exception as e:
                signal.alarm(0)
                env_times.append(TIMEOUT_PER_PAIR)
                pair_data["reason"] = str(e)
                print(f"ERROR: {e}", file=sys.stderr)
                traceback.print_exc(file=sys.stderr)

            pair_results.append(pair_data)

        # Compute per-environment scores
        per_env_max = 100.0 / len(active_envs)  # scales to 100 total
        max_possible += per_env_max

        # Correctness sub-score
        correctness_frac = env_correct / NUM_PAIRS
        correctness_score = correctness_frac * (WEIGHT_CORRECTNESS / 100.0) \
                            * per_env_max

        # Time sub-score (average over valid pairs)
        if env_times:
            avg_time = np.mean(env_times)
            time_frac = score_time(avg_time, env_id)
        else:
            time_frac = 0.0
        time_score = time_frac * (WEIGHT_TIME / 100.0) * per_env_max

        # Quality sub-score
        if env_lengths:
            avg_length = np.mean(env_lengths)
            quality_frac = score_quality(avg_length, env_id, num_robots)
        else:
            quality_frac = 0.0
        quality_score = quality_frac * (WEIGHT_QUALITY / 100.0) * per_env_max

        env_score = correctness_score + time_score + quality_score
        total_score += env_score

        env_result = {
            "env_id": env_id,
            "num_robots": num_robots,
            "label": label,
            # --- Raw metrics (what students see on the leaderboard) ---
            "valid": env_correct,
            "total": NUM_PAIRS,
            "avg_time": round(float(np.mean(env_times)), 3),
            "min_time": round(float(np.min(env_times)), 3) if env_times else 0.0,
            "max_time": round(float(np.max(env_times)), 3) if env_times else 0.0,
            "median_time": round(float(np.median(env_times)), 3) if env_times else 0.0,
            "avg_cpu_time": round(float(np.mean(env_cpu_times)), 3) if env_cpu_times else 0.0,
            "avg_length": round(float(np.mean(env_lengths)), 2) if env_lengths else 0.0,
            "min_length": round(float(np.min(env_lengths)), 2) if env_lengths else 0.0,
            "max_length": round(float(np.max(env_lengths)), 2) if env_lengths else 0.0,
            "total_length": round(float(np.sum(env_lengths)), 2) if env_lengths else 0.0,
            # --- Computed scores (for grading) ---
            "score": round(env_score, 1),
            "sub_correct": round(correctness_score, 1),
            "sub_time": round(time_score, 1),
            "sub_quality": round(quality_score, 1),
            # --- Per-pair raw data ---
            "pairs": pair_results,
        }
        results.append(env_result)

        env_comment = (
            f"{label}: {env_correct}/{NUM_PAIRS} valid | "
            f"avg_time={np.mean(env_times):.2f}s | "
            f"score={env_score:.1f}/{per_env_max:.1f} "
            f"(correct={correctness_score:.1f} time={time_score:.1f} "
            f"quality={quality_score:.1f})"
        )
        comments.append(env_comment)
        print(f"\n  {env_comment}", file=sys.stderr)

        env.close()

    # ---------------------------------------------------------------------------
    # Output — readable table
    # ---------------------------------------------------------------------------
    final_grade = max(0, min(100, round(total_score, 1)))
    is_full_eval = (selected_envs is None)
    tested_ids = [c["env_id"] for c in active_envs]

    sep = "=" * 70
    print(f"\n{sep}")
    print(f"  EVALUATION RESULTS")
    print(f"{sep}")

    if not is_full_eval:
        print(f"  NOTE: Partial evaluation (envs {tested_ids} only)")
        print(f"        Set TEST_ENVS=None for full evaluation\n")

    print(f"  {'Env':<20} {'Solved':>8} {'AvgTime':>10} {'AvgLen':>10} {'Score':>10}")
    print(f"  {'-'*20} {'-'*8} {'-'*10} {'-'*10} {'-'*10}")

    for r in results:
        label = r.get("label", "?")
        v = r.get("valid", 0)
        t = r.get("total", NUM_PAIRS)
        at = r.get("avg_time", 0)
        al = r.get("avg_length", 0)
        sc = r.get("score", 0)
        print(f"  {label:<20} {v:>3}/{t:<4} {at:>9.2f}s {al:>9.1f} {sc:>9.1f}")

    print(f"  {'-'*20} {'-'*8} {'-'*10} {'-'*10} {'-'*10}")
    print(f"  {'TOTAL':<20} {'':>8} {'':>10} {'':>10} {final_grade:>9.1f}/100\n")

    for r in results:
        label = r.get("label", "?")
        print(f"  {label}:")
        print(f"    {'#':>4} {'Status':>8} {'Wall':>10} {'CPU':>10} {'PathLen':>10}")
        print(f"    {'----':>4} {'--------':>8} {'----------':>10} {'----------':>10} {'----------':>10}")
        for pr in r.get("pairs", []):
            st = "OK" if pr.get("valid") else pr.get("reason", "FAIL")[:8]
            wt = pr.get("wall_time", 0)
            ct = pr.get("cpu_time", 0)
            pl = pr.get("path_length", 0)
            pl_s = f"{pl:>9.1f}" if pr.get("valid") else f"{'---':>9}"
            print(f"    {pr['pair']:>4} {st:>8} {wt:>9.3f}s {ct:>9.3f}s {pl_s}")
        print()

    print(f"  Grade: {final_grade}/100")
    print(f"{sep}\n")


if __name__ == "__main__":
    evaluate()
