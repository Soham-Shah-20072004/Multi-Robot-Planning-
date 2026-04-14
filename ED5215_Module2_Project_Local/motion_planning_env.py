"""
motion_planning_env.py
======================
Core environment for multi-UR5 motion planning with PyBullet.

*** KINEMATICS-ONLY MODE ***
No dynamics are simulated.  Gravity is zero, solver iterations are zero,
stepSimulation() is never called.  Joint positions are set directly via
resetJointState() (pure forward kinematics).

Collision queries use:
    p.performCollisionDetection()   — broadphase + narrowphase only
    p.getContactPoints()            — returns actual penetrating pairs

performCollisionDetection() is NOT the dynamics solver.  It runs only
the collision detection pipeline (AABB broadphase → GJK/EPA narrowphase)
without any force computation, constraint solving, or velocity integration.
This is the standard, efficient way to do kinematic collision checking
in PyBullet.

Authors: Course Staff
"""

import os
import sys
import math
import time
import random
import numpy as np

try:
    import pybullet as p
except ImportError:
    raise ImportError(
        "PyBullet is required. Install with: pip install pybullet"
    )

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
URDF_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "ur5_simplified.urdf")

UR5_JOINT_INDICES = list(range(6))
UR5_NUM_JOINTS = 6

# Joint limits (radians) — real UR5 limits, all joints ±360°
UR5_JOINT_LOWER = [-2 * math.pi] * 6
UR5_JOINT_UPPER = [ 2 * math.pi] * 6


# ---------------------------------------------------------------------------
# Helper: Obstacle Creation
# ---------------------------------------------------------------------------
def create_box_obstacle(position, half_extents, color=(0.8, 0.2, 0.2, 1.0),
                        physics_client=0):
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents,
                                 physicsClientId=physics_client)
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents,
                              rgbaColor=color, physicsClientId=physics_client)
    return p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col,
                             baseVisualShapeIndex=vis, basePosition=position,
                             physicsClientId=physics_client)


def create_cylinder_obstacle(position, radius, height,
                             color=(0.2, 0.8, 0.2, 1.0), physics_client=0):
    col = p.createCollisionShape(p.GEOM_CYLINDER, radius=radius, height=height,
                                 physicsClientId=physics_client)
    vis = p.createVisualShape(p.GEOM_CYLINDER, radius=radius, length=height,
                              rgbaColor=color, physicsClientId=physics_client)
    return p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col,
                             baseVisualShapeIndex=vis, basePosition=position,
                             physicsClientId=physics_client)


def create_sphere_obstacle(position, radius, color=(0.2, 0.2, 0.8, 1.0),
                           physics_client=0):
    col = p.createCollisionShape(p.GEOM_SPHERE, radius=radius,
                                 physicsClientId=physics_client)
    vis = p.createVisualShape(p.GEOM_SPHERE, radius=radius, rgbaColor=color,
                              physicsClientId=physics_client)
    return p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col,
                             baseVisualShapeIndex=vis, basePosition=position,
                             physicsClientId=physics_client)


# ---------------------------------------------------------------------------
# Main Environment Class
# ---------------------------------------------------------------------------
class MotionPlanningEnv:
    """
    Multi-UR5 motion planning environment using PyBullet in kinematics-only
    mode.

    Collision checking uses::

        p.performCollisionDetection()   # broadphase + narrowphase
        p.getContactPoints(bodyA, bodyB) # query penetrating pairs

    No dynamics, no stepSimulation(), no gravity.

    Parameters
    ----------
    num_robots : int
        Number of UR5 robots (1, 2, 3, or 5).
    gui : bool
        If True, open a PyBullet GUI window for visualisation.
    seed : int or None
        Random seed for reproducibility.
    """

    def __init__(self, num_robots=1, gui=False, seed=42):
        self.num_robots = num_robots
        self.gui = gui
        self.seed = seed
        self.rng = random.Random(seed)
        self.np_rng = np.random.RandomState(seed)

        # --- Connect ---
        mode = p.GUI if gui else p.DIRECT
        self.physics_client = p.connect(mode)
        pc = self.physics_client

        # --- Disable dynamics completely ---
        p.setGravity(0, 0, 0, physicsClientId=pc)
        p.setPhysicsEngineParameter(
            numSolverIterations=0,
            numSubSteps=0,
            physicsClientId=pc)
        p.setRealTimeSimulation(0, physicsClientId=pc)

        # Disable rendering during setup for speed
        if not gui:
            p.configureDebugVisualizer(
                p.COV_ENABLE_RENDERING, 0, physicsClientId=pc)

        # --- Load robots ---
        self.robot_ids = []
        self.obstacle_ids = []
        self.robot_base_positions = []

        base_positions = self._get_base_positions(num_robots)
        for pos in base_positions:
            robot_id = p.loadURDF(
                URDF_PATH, basePosition=pos,
                useFixedBase=True,
                physicsClientId=pc)
            self.robot_ids.append(robot_id)
            self.robot_base_positions.append(pos)

            # Zero out masses so dynamics has nothing to integrate
            num_joints = p.getNumJoints(robot_id, physicsClientId=pc)
            p.changeDynamics(robot_id, -1, mass=0, physicsClientId=pc)
            for j in range(num_joints):
                p.changeDynamics(robot_id, j, mass=0, physicsClientId=pc)

        # --- Precompute self-collision skip set ---
        # In a serial chain, adjacent links touch at the joint, and
        # 2-hop neighbors (e.g. shoulder↔forearm) have compact offsets
        # that cause geometric contact without real self-collision.
        # Skip any link pair within 2 indices of each other.
        # Link -1 = base, 0 = shoulder, 1 = upper_arm, etc.
        self._self_collision_skip = []
        for robot_id in self.robot_ids:
            nj = p.getNumJoints(robot_id, physicsClientId=pc)
            skip = set()
            for a in range(-1, nj):
                for b in range(a, nj):
                    if abs(a - b) <= 2:
                        skip.add((min(a, b), max(a, b)))
            self._self_collision_skip.append(skip)

        # --- Place obstacles ---
        self._place_obstacles()

        # Re-enable rendering
        if gui:
            p.configureDebugVisualizer(
                p.COV_ENABLE_RENDERING, 1, physicsClientId=pc)

    # ------------------------------------------------------------------
    # Robot layout
    # ------------------------------------------------------------------
    def _get_base_positions(self, n):
        layouts = {
            1: [(0.0, 0.0, 0.0)],
            2: [(-0.5, 0.0, 0.0),
                ( 0.5, 0.0, 0.0)],
            3: [(-0.6,  0.0, 0.0),
                ( 0.6,  0.0, 0.0),
                ( 0.0,  0.6, 0.0)],
            5: [(-0.7, -0.4, 0.0),
                ( 0.7, -0.4, 0.0),
                (-0.7,  0.4, 0.0),
                ( 0.7,  0.4, 0.0),
                ( 0.0,  0.7, 0.0)],
        }
        if n not in layouts:
            raise ValueError(
                f"Unsupported number of robots: {n}. Use 1, 2, 3, or 5.")
        return layouts[n]

    # ------------------------------------------------------------------
    # Obstacle placement
    # ------------------------------------------------------------------
    def _place_obstacles(self):
        """Place one box obstacle per environment — positioned to require
        planning around it without making the problem infeasible."""
        pc = self.physics_client

        if self.num_robots == 1:
            # Box in front-right of the robot's workspace
            self.obstacle_ids.append(
                create_box_obstacle([0.4, 0.2, 0.3], [0.1, 0.1, 0.3],
                                    color=(0.8, 0.2, 0.2, 0.9),
                                    physics_client=pc))

        elif self.num_robots == 2:
            # Thin wall between the two robots
            self.obstacle_ids.append(
                create_box_obstacle([0.0, 0.0, 0.35], [0.02, 0.2, 0.35],
                                    color=(0.8, 0.2, 0.2, 0.9),
                                    physics_client=pc))

        elif self.num_robots == 3:
            # Central pillar between the three robots
            self.obstacle_ids.append(
                create_box_obstacle([0.0, 0.2, 0.3], [0.1, 0.1, 0.3],
                                    color=(0.8, 0.2, 0.2, 0.9),
                                    physics_client=pc))

        elif self.num_robots == 5:
            # Central column in the middle of the 5-robot arrangement
            self.obstacle_ids.append(
                create_box_obstacle([0.0, 0.0, 0.4], [0.1, 0.1, 0.4],
                                    color=(0.8, 0.2, 0.2, 0.9),
                                    physics_client=pc))

    # ------------------------------------------------------------------
    # Configuration helpers
    # ------------------------------------------------------------------
    def set_joint_positions(self, robot_index, joint_values):
        """Set joint positions for one robot (pure forward kinematics)."""
        rid = self.robot_ids[robot_index]
        for i, idx in enumerate(UR5_JOINT_INDICES):
            p.resetJointState(rid, idx, joint_values[i],
                              physicsClientId=self.physics_client)

    def set_all_joint_positions(self, all_joint_values):
        """Set joint positions for ALL robots at once."""
        for i, jv in enumerate(all_joint_values):
            self.set_joint_positions(i, jv)

    def get_joint_positions(self, robot_index):
        return [p.getJointState(self.robot_ids[robot_index], idx,
                                physicsClientId=self.physics_client)[0]
                for idx in UR5_JOINT_INDICES]

    def get_all_joint_positions(self):
        return [self.get_joint_positions(i) for i in range(self.num_robots)]

    # ------------------------------------------------------------------
    # Collision checking
    # ------------------------------------------------------------------
    def _has_self_collision(self, robot_index):
        """
        Check self-collision for one robot.
        Filters out link pairs within 2 indices of each other (these
        always touch due to compact joint geometry in serial chains).
        """
        rid = self.robot_ids[robot_index]
        pc = self.physics_client
        skip = self._self_collision_skip[robot_index]

        contacts = p.getContactPoints(bodyA=rid, bodyB=rid,
                                      physicsClientId=pc)
        for c in contacts:
            link_a, link_b = c[3], c[4]
            pair = (min(link_a, link_b), max(link_a, link_b))
            if pair not in skip:
                return True
        return False

    def _has_obstacle_collision(self, robot_index):
        """Check if robot collides with any obstacle."""
        rid = self.robot_ids[robot_index]
        pc = self.physics_client

        for obs_id in self.obstacle_ids:
            if len(p.getContactPoints(bodyA=rid, bodyB=obs_id,
                                      physicsClientId=pc)) > 0:
                return True
        return False

    def check_collision_single_robot(self, robot_index, config):
        """
        Check if a single robot at the given config is in collision.

        Sets joint positions, runs collision detection (broadphase +
        narrowphase only — no dynamics), and queries contact points.

        Returns True if in collision with obstacles or itself.
        Does NOT check inter-robot collisions.
        """
        self.set_joint_positions(robot_index, config)
        p.performCollisionDetection(physicsClientId=self.physics_client)

        return (self._has_self_collision(robot_index) or
                self._has_obstacle_collision(robot_index))

    def check_collision_all(self, all_configs):
        """
        Check collisions for the full multi-robot configuration.

        Checks self-collision and obstacle collision for each robot,
        plus inter-robot collisions for every pair.

        Returns True if ANY collision exists.
        """
        self.set_all_joint_positions(all_configs)
        p.performCollisionDetection(physicsClientId=self.physics_client)

        pc = self.physics_client

        for i in range(self.num_robots):
            if (self._has_self_collision(i) or
                    self._has_obstacle_collision(i)):
                return True

        # Inter-robot collision
        for i in range(self.num_robots):
            for j in range(i + 1, self.num_robots):
                if len(p.getContactPoints(
                        bodyA=self.robot_ids[i],
                        bodyB=self.robot_ids[j],
                        physicsClientId=pc)) > 0:
                    return True

        return False

    # ------------------------------------------------------------------
    # Random collision-free configuration generation
    # ------------------------------------------------------------------
    def _random_config(self):
        return [self.np_rng.uniform(lo, hi)
                for lo, hi in zip(UR5_JOINT_LOWER, UR5_JOINT_UPPER)]

    def sample_collision_free_config(self, max_attempts=5000):
        """
        Sample a collision-free configuration for ALL robots.

        Validates:
          1. Each robot individually (self + obstacle) via check_collision_single_robot
          2. All robots together (inter-robot) via check_collision_all

        This ensures the config is valid both for per-robot planning
        (which uses check_collision_single_robot) and for composite
        validation (which uses check_collision_all).
        """
        for _ in range(max_attempts):
            configs = [self._random_config() for _ in range(self.num_robots)]

            # First: check each robot individually (what the planner sees)
            individual_ok = True
            for ri in range(self.num_robots):
                if self.check_collision_single_robot(ri, configs[ri]):
                    individual_ok = False
                    break
            if not individual_ok:
                continue

            # Second: check all robots together (inter-robot collisions)
            if not self.check_collision_all(configs):
                return configs

        raise RuntimeError(
            f"Could not find collision-free config in {max_attempts} attempts")

    def generate_config_pairs(self, num_pairs=10, max_attempts_per=5000):
        """
        Generate collision-free (start, goal) pairs.

        Each config is verified to be collision-free for:
          - Each robot individually (self + obstacle)
          - All robots together (inter-robot)

        Pairs that fail the final verification are regenerated.
        """
        pairs = []
        for idx in range(num_pairs):
            # Try until we get a verified pair
            for attempt in range(3):
                start = self.sample_collision_free_config(max_attempts_per)
                goal  = self.sample_collision_free_config(max_attempts_per)

                # Final verification: check every robot at start AND goal
                verified = True
                for ri in range(self.num_robots):
                    if self.check_collision_single_robot(ri, start[ri]):
                        verified = False
                        print(f"  WARNING: start config robot {ri} has "
                              f"collision, regenerating...", file=sys.stderr)
                        break
                    if self.check_collision_single_robot(ri, goal[ri]):
                        verified = False
                        print(f"  WARNING: goal config robot {ri} has "
                              f"collision, regenerating...", file=sys.stderr)
                        break

                if verified and self.check_collision_all(start):
                    verified = False
                    print(f"  WARNING: start composite collision, "
                          f"regenerating...", file=sys.stderr)

                if verified and self.check_collision_all(goal):
                    verified = False
                    print(f"  WARNING: goal composite collision, "
                          f"regenerating...", file=sys.stderr)

                if verified:
                    break

            pairs.append((start, goal))
            print(f"  Generated pair {idx + 1}/{num_pairs}", file=sys.stderr)
        return pairs

    # ------------------------------------------------------------------
    # Visualisation
    # ------------------------------------------------------------------

    # Color palette: (R, G, B) per robot index
    # Start = solid (alpha=0.7), Goal = translucent (alpha=0.35)
    _ROBOT_COLORS = [
        (0.15, 0.55, 0.95),  # Robot 0 — Blue
        (0.20, 0.78, 0.35),  # Robot 1 — Green
        (0.95, 0.55, 0.10),  # Robot 2 — Orange
        (0.65, 0.30, 0.85),  # Robot 3 — Purple
        (0.90, 0.25, 0.35),  # Robot 4 — Red
    ]

    def visualize_start_goal(self, start_configs, goal_configs):
        """
        Show ghost robots at start and goal configurations.

        Start poses are shown as solid colored robots.
        Goal poses are shown as translucent robots of the same color.
        All ghost robots have collision COMPLETELY disabled so they
        do not interfere with planning or collision checks.

        Parameters
        ----------
        start_configs : list of list — shape (num_robots, 6)
        goal_configs  : list of list — shape (num_robots, 6)
        """
        if not self.gui:
            return

        pc = self.physics_client
        self._ghost_ids = []

        for ri in range(self.num_robots):
            base_pos = self.robot_base_positions[ri]
            rgb = self._ROBOT_COLORS[ri % len(self._ROBOT_COLORS)]

            for is_goal, config in enumerate([start_configs[ri], goal_configs[ri]]):
                alpha = 0.35 if is_goal else 0.7

                # Load a ghost copy of the UR5
                ghost_id = p.loadURDF(
                    URDF_PATH, basePosition=base_pos,
                    useFixedBase=True, physicsClientId=pc)
                self._ghost_ids.append(ghost_id)

                # Set joint positions to start or goal
                for j in range(UR5_NUM_JOINTS):
                    p.resetJointState(ghost_id, j, config[j],
                                      physicsClientId=pc)

                # Disable ALL collision on the ghost (base + every link)
                nj = p.getNumJoints(ghost_id, physicsClientId=pc)
                p.setCollisionFilterGroupMask(
                    ghost_id, -1, 0, 0, physicsClientId=pc)
                for j in range(nj):
                    p.setCollisionFilterGroupMask(
                        ghost_id, j, 0, 0, physicsClientId=pc)

                # Color the ghost — base link + all joint links
                rgba = (rgb[0], rgb[1], rgb[2], alpha)
                p.changeVisualShape(
                    ghost_id, -1, rgbaColor=rgba,
                    physicsClientId=pc)
                for j in range(nj):
                    p.changeVisualShape(
                        ghost_id, j, rgbaColor=rgba,
                        physicsClientId=pc)

                # Zero out mass (no dynamics)
                p.changeDynamics(ghost_id, -1, mass=0,
                                 physicsClientId=pc)
                for j in range(nj):
                    p.changeDynamics(ghost_id, j, mass=0,
                                     physicsClientId=pc)

        # Add a legend using debug text
        legend_x = -1.2
        for ri in range(self.num_robots):
            rgb = self._ROBOT_COLORS[ri % len(self._ROBOT_COLORS)]
            p.addUserDebugText(
                f"R{ri}: solid=start, faded=goal",
                [legend_x, -0.8 - 0.15 * ri, 0.1],
                textColorRGB=rgb, textSize=1.2,
                physicsClientId=pc)

    def clear_start_goal(self):
        """Remove ghost robots from the scene."""
        pc = self.physics_client
        if hasattr(self, '_ghost_ids'):
            for gid in self._ghost_ids:
                p.removeBody(gid, physicsClientId=pc)
            self._ghost_ids = []
        # Also clear debug text
        p.removeAllUserDebugItems(physicsClientId=pc)

    def visualize_config(self, all_configs, sleep_time=0.5):
        self.set_all_joint_positions(all_configs)
        if self.gui:
            time.sleep(sleep_time)

    def visualize_path(self, robot_index, path, dt=0.02):
        for config in path:
            self.set_joint_positions(robot_index, config)
            if self.gui:
                time.sleep(dt)

    def visualize_multi_robot_paths(self, paths, dt=0.02):
        max_len = max(len(pth) for pth in paths)
        for step in range(max_len):
            for i, pth in enumerate(paths):
                idx = min(step, len(pth) - 1)
                self.set_joint_positions(i, pth[idx])
            if self.gui:
                time.sleep(dt)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------
    def close(self):
        p.disconnect(physicsClientId=self.physics_client)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def make_env(env_id, gui=False, seed=42):
    num_robots_map = {1: 1, 2: 2, 3: 3, 4: 5}
    if env_id not in num_robots_map:
        raise ValueError(f"env_id must be 1–4, got {env_id}")
    return MotionPlanningEnv(
        num_robots=num_robots_map[env_id], gui=gui, seed=seed)
