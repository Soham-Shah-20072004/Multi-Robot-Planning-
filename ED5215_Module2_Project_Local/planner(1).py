"""
planner.py — Multi-Algorithm Motion Planner
============================================
This planner contains multiple algorithms that can be selected via ALGO flag.
The winner (best VPL score) is used for submission.

Algorithms:
  ALGO = "birrt"      : Bidirectional RRT-Connect (current 95.8 baseline)
  ALGO = "lazy_prm"   : Lazy PRM with RRT-Connect fallback (multi-query)
  ALGO = "hybrid"     : PRM first, BiRRT-Connect fallback per query

All algorithms share:
  - Composite C-space fallback for unresolvable inter-robot conflicts
  - Same collision checking + resampling infrastructure
  - Same input/output contract
"""

import math
import sys
import heapq
import numpy as np
from motion_planning_env import UR5_JOINT_LOWER, UR5_JOINT_UPPER

# ============================================================================
# CONFIGURATION
# ============================================================================
TEST_ENVS = [1, 2, 3, 4]
ALGO = "hybrid"        # "birrt" | "lazy_prm" | "hybrid"
DEBUG = False

# Tree / search parameters
STEP_SIZE = 0.50
INTERP_RES = 0.05
GOAL_BIAS = 0.30
MAX_ITER_SINGLE = 6000
MAX_ITER_COMPOSITE = 20000
INDEPENDENT_RETRIES = 5

# PRM parameters
PRM_NODES = 250           # samples per robot in roadmap
PRM_K = 8                 # edges per node (k-nearest)
PRM_MAX_BUILD_TIME = 0.3  # seconds: budget for roadmap construction

JOINT_LOWER_6 = np.array(UR5_JOINT_LOWER, dtype=float)
JOINT_UPPER_6 = np.array(UR5_JOINT_UPPER, dtype=float)


def _dbg(*args):
    if DEBUG:
        print("[PLANNER]", *args, file=sys.stderr)


# ============================================================================
# Lazy PRM data structure
# ============================================================================
class LazyPRM:
    """
    Lazy Probabilistic Roadmap for a single robot in a fixed environment.
    
    - Nodes are pre-validated (sampled in C_free)
    - Edges are NOT validated at build time (lazy)
    - Edge validation happens during query, only for edges on candidate paths
    - Failed edges are cached (blocklist) so they're not re-checked
    """
    def __init__(self, robot_idx, env, n_nodes=PRM_NODES, k=PRM_K,
                 build_budget=PRM_MAX_BUILD_TIME):
        self.robot_idx = robot_idx
        self.n_nodes = n_nodes
        self.k = k
        self.nodes = []              # list of 6D numpy arrays
        self.adj = []                # adj[i] = list of neighbor indices
        self.edge_valid = {}         # (i, j) with i<j -> True if checked & free
        self.edge_blocked = set()    # (i, j) with i<j -> blocked
        self._build(env, build_budget)

    def _build(self, env, budget):
        """Sample nodes and build k-nearest adjacency (no edge validation)."""
        import time
        t0 = time.time()

        # Sample N collision-free configs
        attempts = 0
        while len(self.nodes) < self.n_nodes and attempts < self.n_nodes * 10:
            attempts += 1
            q = np.random.uniform(JOINT_LOWER_6, JOINT_UPPER_6)
            if not env.check_collision_single_robot(self.robot_idx, q.tolist()):
                self.nodes.append(q)
            if time.time() - t0 > budget:
                break

        n = len(self.nodes)
        _dbg(f"  PRM robot {self.robot_idx}: sampled {n} nodes in "
             f"{time.time()-t0:.3f}s")

        if n < 10:
            # Roadmap too small to be useful
            self.adj = [[] for _ in range(n)]
            return

        # Build k-nearest neighbor graph
        nodes_arr = np.array(self.nodes)
        self.adj = [[] for _ in range(n)]
        k = min(self.k, n - 1)
        for i in range(n):
            dists = np.linalg.norm(nodes_arr - nodes_arr[i], axis=1)
            dists[i] = np.inf
            nn = np.argpartition(dists, k)[:k]
            self.adj[i] = list(map(int, nn))

    def _edge_ok(self, env, i, j):
        """Check if roadmap edge (i, j) is collision-free (with caching)."""
        key = (min(i, j), max(i, j))
        if key in self.edge_blocked:
            return False
        if key in self.edge_valid:
            return True
        # Check
        if _edge_free_single(env, self.robot_idx, self.nodes[i], self.nodes[j]):
            self.edge_valid[key] = True
            return True
        else:
            self.edge_blocked.add(key)
            return False

    def _connect_query(self, env, q, k_connect=10):
        """
        Find up to k_connect roadmap nodes that can be connected to q via a
        collision-free straight line. Returns list of (node_idx, distance).
        """
        if not self.nodes:
            return []
        nodes_arr = np.array(self.nodes)
        dists = np.linalg.norm(nodes_arr - q, axis=1)
        order = np.argsort(dists)
        connections = []
        for idx in order[:max(k_connect, 20)]:
            if len(connections) >= k_connect:
                break
            idx = int(idx)
            if _edge_free_single(env, self.robot_idx, q, self.nodes[idx]):
                connections.append((idx, float(dists[idx])))
        return connections

    def query(self, env, start, goal):
        """
        Query roadmap for a path from start to goal.
        Returns list of 6D waypoints (start ... goal) or None if no path.
        """
        if len(self.nodes) < 10:
            return None

        # Direct straight line?
        if _edge_free_single(env, self.robot_idx, start, goal):
            return [start, goal]

        # Connect start and goal to roadmap
        start_conns = self._connect_query(env, start, k_connect=5)
        goal_conns = self._connect_query(env, goal, k_connect=5)

        if not start_conns or not goal_conns:
            return None

        goal_set = {idx for idx, _ in goal_conns}
        goal_dist = {idx: d for idx, d in goal_conns}

        # Dijkstra from start (virtual node) to goal (virtual node)
        # Node indices: 0..n-1 are roadmap nodes; -1 is start, -2 is goal
        import heapq
        INF = float("inf")
        dist = {idx: d for idx, d in start_conns}
        parent = {idx: -1 for idx, _ in start_conns}  # -1 means came from start
        pq = [(d, idx) for idx, d in start_conns]
        heapq.heapify(pq)
        visited = set()

        while pq:
            d, u = heapq.heappop(pq)
            if u in visited:
                continue
            visited.add(u)

            if u in goal_set:
                # Reconstruct path: start -> ... -> u -> goal
                path_ids = []
                cur = u
                while cur != -1:
                    path_ids.append(cur)
                    cur = parent[cur]
                path_ids.reverse()
                result = [start]
                for nid in path_ids:
                    result.append(self.nodes[nid])
                result.append(goal)
                return result

            # Expand
            for v in self.adj[u]:
                if v in visited:
                    continue
                if not self._edge_ok(env, u, v):
                    continue
                new_d = d + np.linalg.norm(self.nodes[u] - self.nodes[v])
                if new_d < dist.get(v, INF):
                    dist[v] = new_d
                    parent[v] = u
                    heapq.heappush(pq, (new_d, v))

        return None


# ============================================================================
# Shared collision check / edge validation
# ============================================================================
def _edge_free_single(env, ri, q0, q1):
    """Check if straight-line edge from q0 to q1 is collision-free."""
    diff = np.asarray(q1) - np.asarray(q0)
    dist = np.linalg.norm(diff)
    if dist < 1e-6:
        return True
    n = max(2, int(math.ceil(dist / INTERP_RES)))
    for i in range(n + 1):
        q = np.asarray(q0) + (i / n) * diff
        if env.check_collision_single_robot(ri, q.tolist()):
            return False
    return True


def _edge_free_composite(env, nr, q0, q1):
    diff = np.asarray(q1) - np.asarray(q0)
    dist = np.linalg.norm(diff)
    if dist < 1e-6:
        return True
    n = max(2, int(math.ceil(dist / INTERP_RES)))
    for i in range(n + 1):
        q = np.asarray(q0) + (i / n) * diff
        configs = [q[r*6:(r+1)*6].tolist() for r in range(nr)]
        if env.check_collision_all(configs):
            return False
    return True


def _lazy_edge_free_single(env, ri, q0, q1):
    """Coarse-first edge check. Still safe (does full check if coarse passes)."""
    diff = np.asarray(q1) - np.asarray(q0)
    dist = np.linalg.norm(diff)
    if dist < 1e-6:
        return True
    for t in (0.5, 0.25, 0.75):
        q = np.asarray(q0) + t * diff
        if env.check_collision_single_robot(ri, q.tolist()):
            return False
    n = max(2, int(math.ceil(dist / INTERP_RES)))
    for i in range(n + 1):
        q = np.asarray(q0) + (i / n) * diff
        if env.check_collision_single_robot(ri, q.tolist()):
            return False
    return True


def _lazy_edge_free_composite(env, nr, q0, q1):
    diff = np.asarray(q1) - np.asarray(q0)
    dist = np.linalg.norm(diff)
    if dist < 1e-6:
        return True
    for t in (0.5, 0.25, 0.75):
        q = np.asarray(q0) + t * diff
        configs = [q[r*6:(r+1)*6].tolist() for r in range(nr)]
        if env.check_collision_all(configs):
            return False
    n = max(2, int(math.ceil(dist / INTERP_RES)))
    for i in range(n + 1):
        q = np.asarray(q0) + (i / n) * diff
        configs = [q[r*6:(r+1)*6].tolist() for r in range(nr)]
        if env.check_collision_all(configs):
            return False
    return True


# ============================================================================
# BiRRT-Connect (unchanged from 95.8 baseline)
# ============================================================================
def _birrt_single(env, ri, start, goal, max_iter=MAX_ITER_SINGLE, step=STEP_SIZE):
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)

    if _edge_free_single(env, ri, start, goal):
        return [start, goal]

    cap = max_iter + 2
    ta = np.empty((cap, 6)); tb = np.empty((cap, 6))
    pa = [-1] * cap; ppb = [-1] * cap
    ta[0] = start; tb[0] = goal
    sa, sb = 1, 1
    swapped = False

    for it in range(max_iter):
        if np.random.random() < GOAL_BIAS:
            qr = tb[np.random.randint(sb)].copy()
        else:
            qr = np.random.uniform(JOINT_LOWER_6, JOINT_UPPER_6)

        dists = np.linalg.norm(ta[:sa] - qr, axis=1)
        ni = int(np.argmin(dists))
        qnew = _steer(ta[ni], qr, step)
        if qnew is None or not _edge_free_single(env, ri, ta[ni], qnew):
            ta, tb = tb, ta; pa, ppb = ppb, pa
            sa, sb = sb, sa; swapped = not swapped
            continue

        ta[sa] = qnew; pa[sa] = ni; idx_a = sa; sa += 1

        dists_b = np.linalg.norm(tb[:sb] - qnew, axis=1)
        nj = int(np.argmin(dists_b))
        cur = tb[nj].copy(); last_b = nj

        while True:
            qs = _steer(cur, qnew, step)
            if qs is None or not _edge_free_single(env, ri, cur, qs):
                break
            tb[sb] = qs; ppb[sb] = last_b; last_b = sb; sb += 1
            cur = qs.copy()
            if np.linalg.norm(qs - qnew) < 1e-3:
                path_a = _trace(ta, pa, idx_a)
                path_b = _trace(tb, ppb, sb - 1)
                if not swapped:
                    path_b.reverse()
                    return path_a + path_b[1:]
                else:
                    path_a.reverse()
                    return path_b + path_a[1:]

        ta, tb = tb, ta; pa, ppb = ppb, pa
        sa, sb = sb, sa; swapped = not swapped

    return None


def _birrt_composite(env, nr, start, goal,
                     max_iter=MAX_ITER_COMPOSITE, step=None, goal_bias=None):
    if step is None:
        step = STEP_SIZE * math.sqrt(nr)
    if goal_bias is None:
        goal_bias = GOAL_BIAS

    dim = nr * 6
    j_lo = np.tile(JOINT_LOWER_6, nr)
    j_hi = np.tile(JOINT_UPPER_6, nr)

    if _edge_free_composite(env, nr, start, goal):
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
        qnew = _steer(ta[ni], qr, step)
        if qnew is None or not _edge_free_composite(env, nr, ta[ni], qnew):
            ta, tb = tb, ta; pa, ppb = ppb, pa
            sa, sb = sb, sa; swapped = not swapped
            continue

        ta[sa] = qnew; pa[sa] = ni; idx_a = sa; sa += 1

        dists_b = np.linalg.norm(tb[:sb] - qnew, axis=1)
        nj = int(np.argmin(dists_b))
        cur = tb[nj].copy(); last_b = nj

        while True:
            qs = _steer(cur, qnew, step)
            if qs is None or not _edge_free_composite(env, nr, cur, qs):
                break
            tb[sb] = qs; ppb[sb] = last_b; last_b = sb; sb += 1
            cur = qs.copy()
            if np.linalg.norm(qs - qnew) < 1e-3:
                path_a = _trace(ta, pa, idx_a)
                path_b = _trace(tb, ppb, sb - 1)
                if not swapped:
                    path_b.reverse()
                    return path_a + path_b[1:]
                else:
                    path_a.reverse()
                    return path_b + path_a[1:]

        ta, tb = tb, ta; pa, ppb = ppb, pa
        sa, sb = sb, sa; swapped = not swapped

    return None


# ============================================================================
# Helpers
# ============================================================================
def _steer(q_from, q_to, step):
    diff = q_to - q_from
    d = np.linalg.norm(diff)
    if d < 1e-6:
        return None
    if d <= step:
        return q_to.copy()
    return q_from + diff * (step / d)


def _trace(nodes, parents, idx):
    path = []
    while idx != -1:
        path.append(nodes[idx].copy())
        idx = parents[idx]
    path.reverse()
    return path


def _greedy_shortcut_single(env, ri, path):
    if len(path) <= 2:
        return path
    short = [path[0]]
    i = 0
    while i < len(path) - 1:
        lo, hi = i + 1, len(path) - 1
        best = i + 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if _lazy_edge_free_single(env, ri, path[i], path[mid]):
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        short.append(path[best])
        i = best
    return short


def _greedy_shortcut_composite(env, nr, path):
    if len(path) <= 2:
        return path
    short = [path[0]]
    i = 0
    while i < len(path) - 1:
        lo, hi = i + 1, len(path) - 1
        best = i + 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if _lazy_edge_free_composite(env, nr, path[i], path[mid]):
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        short.append(path[best])
        i = best
    return short


def _resample_single(path):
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


def _resample_composite(path):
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


def _split_paths(composite_path, nr):
    per_robot = [[] for _ in range(nr)]
    for q in composite_path:
        arr = np.asarray(q)
        for r in range(nr):
            per_robot[r].append(arr[r*6:(r+1)*6].tolist())
    return per_robot


def _composite_has_collision(env, paths):
    max_len = max(len(p) for p in paths)
    for step in range(max_len):
        composite = []
        for p in paths:
            idx = min(step, len(p) - 1)
            composite.append(p[idx])
        if env.check_collision_all(composite):
            return True
    return False


# ============================================================================
# Main Planner
# ============================================================================
class StudentPlanner:
    def __init__(self):
        self._force_composite = False
        # PRM cache: one roadmap per robot per num_robots env
        # Key: (num_robots, robot_idx), Value: LazyPRM instance
        self._prm_cache = {}
        # Also track env id (by num_robots) to invalidate if env changes
        self._current_nr = None

    def plan(self, env, start_configs, goal_configs):
        nr = env.num_robots
        starts = [np.array(s, dtype=float) for s in start_configs]
        goals = [np.array(g, dtype=float) for g in goal_configs]

        # Reset PRM cache if environment changed
        if self._current_nr != nr:
            self._prm_cache = {}
            self._current_nr = nr

        # ============================================================
        # INDEPENDENT PLANNING PATH
        # ============================================================
        if nr == 1 or not getattr(self, '_force_composite', False):
            for attempt in range(INDEPENDENT_RETRIES + 1):
                indep_paths = self._plan_all_independent(env, nr, starts, goals)

                if indep_paths is None:
                    continue

                resampled = [_resample_single(p) for p in indep_paths]

                if nr == 1:
                    return resampled

                if not _composite_has_collision(env, resampled):
                    return resampled

        # ============================================================
        # FALLBACK: Composite C-space planning
        # ============================================================
        q_start = np.concatenate(starts)
        q_goal = np.concatenate(goals)

        composite_path = _birrt_composite(env, nr, q_start, q_goal)

        if composite_path is None:
            composite_path = _birrt_composite(
                env, nr, q_start, q_goal,
                max_iter=MAX_ITER_COMPOSITE * 2,
                step=STEP_SIZE * math.sqrt(nr) * 0.5,
                goal_bias=0.20)

        if composite_path is None:
            return None

        if len(composite_path) > 2:
            composite_path = _greedy_shortcut_composite(
                env, nr, composite_path)
        composite_path = _resample_composite(composite_path)

        return _split_paths(composite_path, nr)

    def _plan_all_independent(self, env, nr, starts, goals):
        """Plan each robot independently, using configured algorithm."""
        paths = []
        for r in range(nr):
            path = self._plan_one(env, r, starts[r], goals[r])
            if path is None:
                return None
            if len(path) > 2:
                path = _greedy_shortcut_single(env, r, path)
            paths.append(path)
        return paths

    def _plan_one(self, env, ri, start, goal):
        """Plan for one robot using the configured algorithm."""
        if ALGO == "birrt":
            return _birrt_single(env, ri, start, goal)

        if ALGO == "lazy_prm":
            prm = self._get_prm(env, ri)
            p = prm.query(env, start, goal)
            if p is not None:
                return p
            return _birrt_single(env, ri, start, goal)

        if ALGO == "hybrid":
            # Try PRM first (cheap if cached); fall back to BiRRT
            prm = self._get_prm(env, ri)
            p = prm.query(env, start, goal)
            if p is not None:
                _dbg(f"  Robot {ri}: PRM hit")
                return p
            _dbg(f"  Robot {ri}: PRM miss, BiRRT fallback")
            return _birrt_single(env, ri, start, goal)

        raise ValueError(f"Unknown ALGO: {ALGO}")

    def _get_prm(self, env, ri):
        key = (self._current_nr, ri)
        if key not in self._prm_cache:
            _dbg(f"  Building PRM for env nr={self._current_nr}, robot {ri}")
            self._prm_cache[key] = LazyPRM(ri, env)
        return self._prm_cache[key]


def get_planner():
    return StudentPlanner()
