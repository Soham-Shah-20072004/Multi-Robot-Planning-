"""
planner.py — Student Motion Planner Implementation
====================================================
Algorithm: Hybrid Independent + Composite C-Space BiRRT-Connect

Strategy (applied uniformly regardless of robot count):
  1. Plan each robot independently using BiRRT-Connect (fast, 6-DOF each)
  2. Lightweight greedy shortcut (no random pass - too costly)
  3. Validate ALL paths together using check_collision_all at every
     synchronized timestep (catches inter-robot collisions)
  4. If composite validation passes -> done (fast path)
  5. If conflicts exist -> re-plan ALL robots together in composite
     C-space (6N DOF) using BiRRT-Connect with check_collision_all

Speed optimizations:
  - STEP_SIZE = 0.5 (larger step = faster tree growth)
  - Greedy shortcut ONLY (random shortcut proved too expensive)
  - Lazy edge checking in shortcut: coarse-first then fine
  - Skip shortcut for 2-node direct-connect paths

Works uniformly for any number of robots — no env-specific logic.
"""

import math
import sys
import numpy as np
from motion_planning_env import UR5_JOINT_LOWER, UR5_JOINT_UPPER

# ============================================================================
# VPL EVALUATION CONTROL
# ============================================================================
TEST_ENVS = [1, 2, 3, 4]

# ============================================================================
# Constants
# ============================================================================
DEBUG = False
STEP_SIZE = 0.50
INTERP_RES = 0.05
GOAL_BIAS = 0.30
MAX_ITER_SINGLE = 6000
MAX_ITER_COMPOSITE = 20000
INDEPENDENT_RETRIES = 5

JOINT_LOWER_6 = np.array(UR5_JOINT_LOWER, dtype=float)
JOINT_UPPER_6 = np.array(UR5_JOINT_UPPER, dtype=float)


def _dbg(*args):
    if DEBUG:
        print("[PLANNER]", *args, file=sys.stderr)


class StudentPlanner:
    def __init__(self):
        self._force_composite = False

    def plan(self, env, start_configs, goal_configs):
        nr = env.num_robots
        starts = [np.array(s, dtype=float) for s in start_configs]
        goals = [np.array(g, dtype=float) for g in goal_configs]

        # ============================================================
        # FAST PATH: Independent planning + composite validation
        # ============================================================
        if nr == 1 or not getattr(self, '_force_composite', False):
            for attempt in range(INDEPENDENT_RETRIES + 1):
                indep_paths = []
                all_ok = True
                for r in range(nr):
                    path = self._birrt_single(env, r, starts[r], goals[r])
                    if path is None:
                        all_ok = False
                        break
                    if len(path) > 2:
                        path = self._greedy_shortcut_single(env, r, path)
                    indep_paths.append(path)

                if not all_ok:
                    continue

                resampled = [self._resample_single(p) for p in indep_paths]

                if nr == 1:
                    return resampled

                if not self._composite_has_collision(env, resampled):
                    return resampled

        # ============================================================
        # FALLBACK: Composite C-space planning
        # ============================================================
        dim = nr * 6
        q_start = np.concatenate(starts)
        q_goal = np.concatenate(goals)
        j_lo = np.tile(JOINT_LOWER_6, nr)
        j_hi = np.tile(JOINT_UPPER_6, nr)

        composite_path = self._birrt_composite(
            env, nr, dim, q_start, q_goal, j_lo, j_hi)

        if composite_path is None:
            composite_path = self._birrt_composite(
                env, nr, dim, q_start, q_goal, j_lo, j_hi,
                max_iter=MAX_ITER_COMPOSITE * 2,
                step=STEP_SIZE * math.sqrt(nr) * 0.5,
                goal_bias=0.20)

        if composite_path is None:
            return None

        if len(composite_path) > 2:
            composite_path = self._greedy_shortcut_composite(
                env, nr, composite_path)
        composite_path = self._resample_composite(composite_path)

        return self._split_paths(composite_path, nr)

    # ==================================================================
    # Single-robot BiRRT-Connect (6 DOF)
    # ==================================================================
    def _birrt_single(self, env, ri, start, goal):
        start = np.asarray(start, dtype=float)
        goal = np.asarray(goal, dtype=float)

        if self._edge_ok_single(env, ri, start, goal):
            return [start, goal]

        cap = MAX_ITER_SINGLE + 2
        ta = np.empty((cap, 6)); tb = np.empty((cap, 6))
        pa = [-1] * cap; ppb = [-1] * cap
        ta[0] = start; tb[0] = goal
        sa, sb = 1, 1
        swapped = False

        for it in range(MAX_ITER_SINGLE):
            if np.random.random() < GOAL_BIAS:
                qr = tb[np.random.randint(sb)].copy()
            else:
                qr = np.random.uniform(JOINT_LOWER_6, JOINT_UPPER_6)

            dists = np.linalg.norm(ta[:sa] - qr, axis=1)
            ni = int(np.argmin(dists))
            qnew = self._steer(ta[ni], qr, STEP_SIZE)
            if qnew is None or not self._edge_ok_single(env, ri, ta[ni], qnew):
                ta, tb = tb, ta; pa, ppb = ppb, pa
                sa, sb = sb, sa; swapped = not swapped
                continue

            ta[sa] = qnew; pa[sa] = ni; idx_a = sa; sa += 1

            dists_b = np.linalg.norm(tb[:sb] - qnew, axis=1)
            nj = int(np.argmin(dists_b))
            cur = tb[nj].copy(); last_b = nj

            while True:
                qs = self._steer(cur, qnew, STEP_SIZE)
                if qs is None or not self._edge_ok_single(env, ri, cur, qs):
                    break
                tb[sb] = qs; ppb[sb] = last_b; last_b = sb; sb += 1
                cur = qs.copy()
                if np.linalg.norm(qs - qnew) < 1e-3:
                    path_a = self._trace(ta, pa, idx_a)
                    path_b = self._trace(tb, ppb, sb - 1)
                    if not swapped:
                        path_b.reverse()
                        return path_a + path_b[1:]
                    else:
                        path_a.reverse()
                        return path_b + path_a[1:]

            ta, tb = tb, ta; pa, ppb = ppb, pa
            sa, sb = sb, sa; swapped = not swapped

        return None

    # ==================================================================
    # Composite C-Space BiRRT-Connect (6N DOF)
    # ==================================================================
    def _birrt_composite(self, env, nr, dim, start, goal, j_lo, j_hi,
                          max_iter=None, step=None, goal_bias=None):
        if max_iter is None:
            max_iter = MAX_ITER_COMPOSITE
        if step is None:
            step = STEP_SIZE * math.sqrt(nr)
        if goal_bias is None:
            goal_bias = GOAL_BIAS

        if self._edge_ok_composite(env, nr, start, goal):
            return [start, goal]

        cap = max_iter + 2
        ta = np.empty((cap, dim), dtype=float)
        tb = np.empty((cap, dim), dtype=float)
        pa = [-1] * cap; ppb = [-1] * cap
        ta[0] = start; tb[0] = goal
        sa, sb = 1, 1
        swapped = False

        for it in range(max_iter):
            if np.random.random() < goal_bias:
                qr = tb[np.random.randint(sb)].copy()
            else:
                qr = np.random.uniform(j_lo, j_hi)

            dists = np.linalg.norm(ta[:sa] - qr, axis=1)
            ni = int(np.argmin(dists))
            qnew = self._steer(ta[ni], qr, step)
            if qnew is None or not self._edge_ok_composite(env, nr, ta[ni], qnew):
                ta, tb = tb, ta; pa, ppb = ppb, pa
                sa, sb = sb, sa; swapped = not swapped
                continue

            ta[sa] = qnew; pa[sa] = ni; idx_a = sa; sa += 1

            dists_b = np.linalg.norm(tb[:sb] - qnew, axis=1)
            nj = int(np.argmin(dists_b))
            cur = tb[nj].copy(); last_b = nj

            while True:
                qs = self._steer(cur, qnew, step)
                if qs is None or not self._edge_ok_composite(env, nr, cur, qs):
                    break
                tb[sb] = qs; ppb[sb] = last_b; last_b = sb; sb += 1
                cur = qs.copy()
                if np.linalg.norm(qs - qnew) < 1e-3:
                    path_a = self._trace(ta, pa, idx_a)
                    path_b = self._trace(tb, ppb, sb - 1)
                    if not swapped:
                        path_b.reverse()
                        return path_a + path_b[1:]
                    else:
                        path_a.reverse()
                        return path_b + path_a[1:]

            ta, tb = tb, ta; pa, ppb = ppb, pa
            sa, sb = sb, sa; swapped = not swapped

        return None

    # ==================================================================
    # Edge collision checking
    # ==================================================================
    def _edge_ok_single(self, env, ri, q0, q1):
        diff = q1 - q0
        dist = np.linalg.norm(diff)
        if dist < 1e-6:
            return True
        n = max(2, int(math.ceil(dist / INTERP_RES)))
        for i in range(n + 1):
            q = q0 + (i / n) * diff
            if env.check_collision_single_robot(ri, q.tolist()):
                return False
        return True

    def _edge_ok_composite(self, env, nr, q0, q1):
        diff = q1 - q0
        dist = np.linalg.norm(diff)
        if dist < 1e-6:
            return True
        n = max(2, int(math.ceil(dist / INTERP_RES)))
        for i in range(n + 1):
            q = q0 + (i / n) * diff
            configs = [q[r*6:(r+1)*6].tolist() for r in range(nr)]
            if env.check_collision_all(configs):
                return False
        return True

    def _lazy_edge_ok_single(self, env, ri, q0, q1):
        diff = q1 - q0
        dist = np.linalg.norm(diff)
        if dist < 1e-6:
            return True
        for t in (0.5, 0.25, 0.75):
            q = q0 + t * diff
            if env.check_collision_single_robot(ri, q.tolist()):
                return False
        n = max(2, int(math.ceil(dist / INTERP_RES)))
        for i in range(n + 1):
            q = q0 + (i / n) * diff
            if env.check_collision_single_robot(ri, q.tolist()):
                return False
        return True

    def _lazy_edge_ok_composite(self, env, nr, q0, q1):
        diff = q1 - q0
        dist = np.linalg.norm(diff)
        if dist < 1e-6:
            return True
        for t in (0.5, 0.25, 0.75):
            q = q0 + t * diff
            configs = [q[r*6:(r+1)*6].tolist() for r in range(nr)]
            if env.check_collision_all(configs):
                return False
        n = max(2, int(math.ceil(dist / INTERP_RES)))
        for i in range(n + 1):
            q = q0 + (i / n) * diff
            configs = [q[r*6:(r+1)*6].tolist() for r in range(nr)]
            if env.check_collision_all(configs):
                return False
        return True

    # ==================================================================
    # Composite collision validation
    # ==================================================================
    def _composite_has_collision(self, env, paths):
        max_len = max(len(p) for p in paths)
        for step in range(max_len):
            composite = []
            for p in paths:
                idx = min(step, len(p) - 1)
                composite.append(p[idx])
            if env.check_collision_all(composite):
                return True
        return False

    # ==================================================================
    # Greedy shortcut with binary search and lazy edge check
    # ==================================================================
    def _greedy_shortcut_single(self, env, ri, path):
        if len(path) <= 2:
            return path
        short = [path[0]]
        i = 0
        while i < len(path) - 1:
            lo, hi = i + 1, len(path) - 1
            best = i + 1
            while lo <= hi:
                mid = (lo + hi) // 2
                if self._lazy_edge_ok_single(env, ri, path[i], path[mid]):
                    best = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            short.append(path[best])
            i = best
        return short

    def _greedy_shortcut_composite(self, env, nr, path):
        if len(path) <= 2:
            return path
        short = [path[0]]
        i = 0
        while i < len(path) - 1:
            lo, hi = i + 1, len(path) - 1
            best = i + 1
            while lo <= hi:
                mid = (lo + hi) // 2
                if self._lazy_edge_ok_composite(env, nr, path[i], path[mid]):
                    best = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            short.append(path[best])
            i = best
        return short

    # ==================================================================
    # Helpers
    # ==================================================================
    def _steer(self, q_from, q_to, step):
        diff = q_to - q_from
        d = np.linalg.norm(diff)
        if d < 1e-6:
            return None
        if d <= step:
            return q_to.copy()
        return q_from + diff * (step / d)

    def _trace(self, nodes, parents, idx):
        path = []
        while idx != -1:
            path.append(nodes[idx].copy())
            idx = parents[idx]
        path.reverse()
        return path

    def _resample_single(self, path):
        if len(path) <= 1:
            return [np.asarray(p).tolist() for p in path]
        result = []
        for i in range(len(path) - 1):
            q0 = np.asarray(path[i])
            q1 = np.asarray(path[i + 1])
            diff = q1 - q0
            dist = np.linalg.norm(diff)
            n = max(1, int(math.ceil(dist / INTERP_RES)))
            for j in range(n):
                result.append((q0 + (j / n) * diff).tolist())
        result.append(np.asarray(path[-1]).tolist())
        return result

    def _resample_composite(self, path):
        if len(path) <= 1:
            return path
        result = []
        for i in range(len(path) - 1):
            q0 = np.asarray(path[i])
            q1 = np.asarray(path[i + 1])
            diff = q1 - q0
            dist = np.linalg.norm(diff)
            n = max(1, int(math.ceil(dist / INTERP_RES)))
            for j in range(n):
                result.append(q0 + (j / n) * diff)
        result.append(np.asarray(path[-1]))
        return result

    def _split_paths(self, composite_path, nr):
        per_robot = [[] for _ in range(nr)]
        for q in composite_path:
            arr = np.asarray(q)
            for r in range(nr):
                per_robot[r].append(arr[r*6:(r+1)*6].tolist())
        return per_robot


def get_planner():
    return StudentPlanner()