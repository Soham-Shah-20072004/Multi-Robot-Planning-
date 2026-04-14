"""
planner.py — Student Motion Planner Implementation
====================================================
Strategy: Bidirectional RRT-Connect + Greedy Shortcut + Greedy Connect
"""

import numpy as np
from motion_planning_env import UR5_JOINT_LOWER, UR5_JOINT_UPPER

# ============================================================================
# VPL EVALUATION CONTROL
# ============================================================================
TEST_ENVS = [1]   # Only Env 1 for this submission

DEBUG = False     # True for local debug prints; MUST be False for VPL


# ============================================================================
# Constants
# ============================================================================
JOINT_LOWER  = np.array(UR5_JOINT_LOWER)
JOINT_UPPER  = np.array(UR5_JOINT_UPPER)
JOINT_RANGE  = JOINT_UPPER - JOINT_LOWER

STEP_SIZE    = 0.20   # RRT extend step (rad) — larger = faster tree growth
INTERP_RES   = 0.05   # collision-check resolution (rad)
GOAL_BIAS    = 0.20   # probability of sampling the goal directly


# ============================================================================
# Core helpers
# ============================================================================

def _rand_config():
    return JOINT_LOWER + np.random.random(6) * JOINT_RANGE


def _nearest_idx(nodes, q):
    dists = np.linalg.norm(np.array(nodes) - q, axis=1)
    return int(np.argmin(dists))


def _steer(q_near, q_target, step):
    d = q_target - q_near
    dist = np.linalg.norm(d)
    if dist < 1e-9:
        return q_near.copy(), dist
    if dist <= step:
        return q_target.copy(), dist
    return q_near + (d / dist) * step, step


def _is_free(env, robot_idx, q_from, q_to):
    """
    True if the straight segment q_from -> q_to is entirely collision-free.
    Checks at INTERP_RES resolution.
    """
    d = q_to - q_from
    dist = np.linalg.norm(d)
    n = max(2, int(np.ceil(dist / INTERP_RES)))
    for t in np.linspace(0.0, 1.0, n):
        if env.check_collision_single_robot(robot_idx, (q_from + t * d).tolist()):
            return False
    return True


def _path_from_trees(nodes_a, parents_a, idx_a, nodes_b, parents_b, idx_b, start):
    """Reconstruct start->goal path from two bidirectional trees."""
    seg_a = []
    i = idx_a
    while i != -1:
        seg_a.append(nodes_a[i])
        i = parents_a[i]
    seg_a.reverse()

    seg_b = []
    i = idx_b
    while i != -1:
        seg_b.append(nodes_b[i])
        i = parents_b[i]

    path = seg_a + seg_b[1:]  # skip duplicate junction node

    # If trees were swapped, seg_a root = goal; reverse to get start->goal
    if np.linalg.norm(path[0] - start) > 1e-4:
        path.reverse()
    return path


# ============================================================================
# Greedy shortcut smoother
# ============================================================================

def _greedy_shortcut(env, robot_idx, path):
    """
    Single forward sweep: from each node, jump to the farthest reachable
    node via a collision-free straight line.  O(n^2) but very effective.
    Uses binary search to find the farthest reachable node quickly.
    """
    path = list(path)
    i = 0
    while i < len(path) - 1:
        lo, hi = i + 1, len(path) - 1
        best = i + 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if _is_free(env, robot_idx, path[i], path[mid]):
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        path = path[:i + 1] + path[best:]
        i += 1
    return path


def _random_shortcut(env, robot_idx, path, attempts=200):
    """Random pair shortcutting for further refinement."""
    path = list(path)
    for _ in range(attempts):
        n = len(path)
        if n <= 2:
            break
        i = np.random.randint(0, n - 1)
        j = np.random.randint(i + 2, n + 1)
        if j >= n:
            continue
        if _is_free(env, robot_idx, path[i], path[j]):
            path = path[:i + 1] + path[j:]
    return path


def _resample(path, res=INTERP_RES):
    """
    Resample the path so consecutive waypoints are at most `res` apart.
    Required by evaluator (max step 0.05 rad per joint).
    """
    out = [path[0].copy()]
    for k in range(1, len(path)):
        q0, q1 = path[k - 1], path[k]
        d = q1 - q0
        dist = np.linalg.norm(d)
        n = max(2, int(np.ceil(dist / res)))
        for t in np.linspace(0.0, 1.0, n)[1:]:
            out.append(q0 + t * d)
    return out


# ============================================================================
# Bidirectional RRT-Connect
# ============================================================================

def _rrt_connect(env, robot_idx, start, goal, max_iter=6000):
    """
    Bidirectional RRT-Connect.
    Returns a raw list of np.arrays (start -> goal), or None on failure.
    """
    nodes_a,  parents_a  = [start.copy()], [-1]
    nodes_b,  parents_b  = [goal.copy()],  [-1]

    def extend(nodes, parents, q_target):
        ni = _nearest_idx(nodes, q_target)
        q_new, _ = _steer(nodes[ni], q_target, STEP_SIZE)
        if not _is_free(env, robot_idx, nodes[ni], q_new):
            return 'trapped', None
        nodes.append(q_new)
        parents.append(ni)
        idx = len(nodes) - 1
        if np.linalg.norm(q_new - q_target) < 1e-6:
            return 'reached', idx
        return 'advanced', idx

    def connect(nodes, parents, q_target):
        status, idx = 'advanced', None
        while status == 'advanced':
            status, idx = extend(nodes, parents, q_target)
        return status, idx

    for _ in range(max_iter):
        q_rand = goal.copy() if np.random.random() < GOAL_BIAS else _rand_config()

        status_a, idx_a = extend(nodes_a, parents_a, q_rand)
        if status_a == 'trapped':
            nodes_a, nodes_b = nodes_b, nodes_a
            parents_a, parents_b = parents_b, parents_a
            continue

        status_b, idx_b = connect(nodes_b, parents_b, nodes_a[idx_a])

        if status_b == 'reached':
            path = _path_from_trees(nodes_a, parents_a, idx_a,
                                    nodes_b, parents_b, idx_b, start)
            if DEBUG:
                print(f"  [RRT] Robot {robot_idx}: raw {len(path)} nodes, "
                      f"tree sizes A={len(nodes_a)} B={len(nodes_b)}")
            return path

        nodes_a, nodes_b = nodes_b, nodes_a
        parents_a, parents_b = parents_b, parents_a

    return None


# ============================================================================
# StudentPlanner
# ============================================================================

class StudentPlanner:
    def __init__(self):
        pass

    def plan(self, env, start_configs, goal_configs):
        paths = []
        for r in range(env.num_robots):
            start = np.array(start_configs[r])
            goal  = np.array(goal_configs[r])

            raw = _rrt_connect(env, r, start, goal)
            if raw is None:
                return None

            # 1. Greedy sweep -- cuts most redundant nodes in one pass
            short = _greedy_shortcut(env, r, raw)

            # 2. Random shortcut -- mops up remaining zigzags
            short = _random_shortcut(env, r, short, attempts=200)

            # 3. One more greedy pass after random shortcut
            short = _greedy_shortcut(env, r, short)

            # 4. Resample to satisfy the 0.05-rad step constraint
            final = _resample(short, res=INTERP_RES)

            if DEBUG:
                raw_len   = sum(np.linalg.norm(raw[k] - raw[k-1])
                                for k in range(1, len(raw)))
                final_len = sum(np.linalg.norm(final[k] - final[k-1])
                                for k in range(1, len(final)))
                print(f"  [Plan] Robot {r}: "
                      f"raw={len(raw)}wp/{raw_len:.2f}rad -> "
                      f"smooth={len(short)}wp -> "
                      f"resampled={len(final)}wp/{final_len:.2f}rad")

            paths.append([wp.tolist() for wp in final])

        return paths


def get_planner():
    return StudentPlanner()
