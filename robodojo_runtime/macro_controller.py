# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Vectorized PEAR macro-action controller for a RoboDojo cohort.

Ports MIT PEAR's ``MotionController`` semantics (frame conventions, waypoint
stepping, elbow/jump IK filtering, stall detection, and gripper settling) to
execute across an entire ``CohortEnv`` of ``num_envs`` slots using batched
GPU cuRobo IK and ``active_mask`` stepping with zero intermediate renders.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from copy import deepcopy
import inspect
import logging
import math
import time
from typing import Any, ClassVar

import numpy as np

logger = logging.getLogger(__name__)


class BatchMotionController:
    """Drive all ARX X5 dual-arm robots in a RoboDojo cohort with PEAR macro actions."""

    SCHEMA: ClassVar[dict[str, tuple[str, ...]]] = {
        "left_arm": ("x", "y", "z", "roll", "pitch", "yaw"),
        "right_arm": ("x", "y", "z", "roll", "pitch", "yaw"),
        "left_gripper": ("width",),
        "right_gripper": ("width",),
    }
    ARMS = ("left", "right")
    DECIMAL_N_BY_QUANTITY: ClassVar[dict[str, int]] = {
        "x": 1,
        "y": 1,
        "z": 1,
        "roll": 2,
        "pitch": 2,
        "yaw": 2,
        "width": 1,
    }
    # Robot frame: +x forward (world +y), +y left (world -x), +z up.
    WORLD_TO_ROBOT = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    ORIGIN_CM = np.array([-45.0, 0.0, 76.5])
    GRIPPER_FRAME = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    TOOL_OFFSET_M = (0.155, 0.0, 0.0)

    STEP_M = 0.02
    STEP_RAD = math.radians(10)
    JOINT_STEP_RAD = 0.3
    POS_TOL_M = 0.003
    ROT_TOL_RAD = 0.02
    GRIP_TOL_M = 0.0025
    GRIP_STILL_M = 3e-4
    GRIP_STILL_STEP_N = 3
    PROGRESS_M = 0.001
    PROGRESS_RAD = 0.005
    STALL_STEP_N = 6
    MAX_ACTION_STEP_N = 100
    IK_JUMP_RAD = 1.0
    IK_SEED_N = 32
    ELBOW_INDEX = 2
    ELBOW_OFFSET_RAD = math.atan2(0.056, 0.245)
    ELBOW_RANGE_RAD = (-ELBOW_OFFSET_RAD, math.pi - ELBOW_OFFSET_RAD)
    STEP_ROUNDING = 1e-9
    SLERP_LINEAR_DOT = 0.9995
    GIMBAL_LOCK_TOL = 1e-9

    def __init__(
        self,
        env: Any,
        num_envs: int,
        max_episode_steps: int | None = None,
        *,
        use_batched_ik: bool = True,
    ) -> None:
        self.env = env
        self.num_envs = int(num_envs)
        self.all_env_ids = list(range(self.num_envs))
        self.use_batched_ik = bool(use_batched_ik)
        self.last_timing: dict[str, float | int] = {}
        self.step_limit = (
            min(env.step_lim, int(max_episode_steps))
            if max_episode_steps is not None
            else int(env.step_lim)
        )
        target_robots = [
            robot
            for robot in env.robot_manager.robot_list
            if getattr(robot, "type", None) == "target"
        ]
        if len(target_robots) < len(self.ARMS):
            target_robots = [
                robot for robot in env.robot_manager.robot_list if robot.robot_type == "arm"
            ]
        if len(target_robots) < len(self.ARMS):
            raise ValueError(
                f"BatchMotionController requires {len(self.ARMS)} target arms, "
                f"found {len(target_robots)}"
            )
        by_arm_name = {getattr(robot, "arm_name", None): robot for robot in target_robots}
        if all(f"{arm}_arm" in by_arm_name for arm in self.ARMS):
            self.robots = {arm: by_arm_name[f"{arm}_arm"] for arm in self.ARMS}
        else:
            self.robots = dict(zip(self.ARMS, target_robots))
        self._batched_ik_solvers: dict[str, Any] = {}
        self._ik_joint_indices_cache: dict[tuple[str, tuple[str, ...]], list[int]] = {}
        self._prewarmed_solvers: set[int] = set()
        self._ik_prewarmed = False
        self._reward_accepts_env_ids = self._supports_env_idx_list(
            getattr(getattr(env, "reward_manager", None), "get_reward", None)
        )
        self.grip_commands: dict[str, list[float]] = {
            arm: [1.0] * self.num_envs for arm in self.ARMS
        }
        self.joint_targets: dict[str, list[np.ndarray]] = {arm: [] for arm in self.ARMS}
        self.sync_from_sim()

    @staticmethod
    def _supports_env_idx_list(fn: Any) -> bool:
        if not callable(fn):
            return False
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False
        return "env_idx_list" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )

    def close(self) -> None:
        """Destroy any standalone batched cuRobo IK solvers owned by this controller."""
        for solver in self._batched_ik_solvers.values():
            if solver is None:
                continue
            try:
                solver.destroy()
            except Exception:  # noqa: BLE001
                pass
        self._batched_ik_solvers.clear()
        self._prewarmed_solvers.clear()
        self._ik_prewarmed = False

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    def prewarm_ik(self) -> None:
        """Build and prewarm cuRobo IK solvers for all arms once before rollout."""
        if self._ik_prewarmed:
            return
        seen_robot_names: set[str] = set()
        for robot in self.robots.values():
            if robot.robot_name in seen_robot_names:
                continue
            seen_robot_names.add(robot.robot_name)
            planner = self._ensure_planner(robot)
            batched_solver = self._get_batched_ik_solver(robot, planner)
            if batched_solver is not None:
                solver = batched_solver
                batch_size = self.num_envs
            else:
                solver = getattr(planner, "ik_solver", None)
                batch_size = 1
            if solver is None or not getattr(planner, "use_cuda_graph", True):
                continue
            spec = (batch_size, self.IK_SEED_N)
            if id(solver) in self._prewarmed_solvers or (
                solver is getattr(planner, "ik_solver", None)
                and getattr(planner, "_ik_prewarmed_spec", None) == spec
            ):
                self._prewarmed_solvers.add(id(solver))
                continue
            prewarm_fn = getattr(planner, "prewarm_ik_solver", None)
            if not callable(prewarm_fn):
                try:
                    from env.planner_manager.curobo_planner import CuroboPlanner

                    prewarm_fn = CuroboPlanner.prewarm_ik_solver
                except ImportError:
                    prewarm_fn = None
            if callable(prewarm_fn) and prewarm_fn(
                solver, batch_size=batch_size, return_seeds=self.IK_SEED_N
            ):
                self._prewarmed_solvers.add(id(solver))
                if solver is getattr(planner, "ik_solver", None):
                    planner._ik_prewarmed_spec = spec
        self._ik_prewarmed = True

    @staticmethod
    def _gripper_target_m(robot: Any, opening: float) -> float:
        """Convert normalized gripper opening in [0, 1] to physical joint target in meters."""
        val = float(np.clip(opening, 0.0, 1.0))
        lower, upper = float(robot.gripper_scale[0]), float(robot.gripper_scale[1])
        gripper_move = getattr(robot, "gripper_move", None) or {}
        sign = gripper_move.get("sign", 1)
        if sign == 1:
            return val * (upper - lower) + lower
        return (1.0 - val) * (upper - lower) + lower

    def sync_from_sim(self) -> None:
        """Synchronize held joint/gripper targets from current simulator state after reset."""
        manager = self.env.robot_manager
        for arm, robot in self.robots.items():
            joints_map = manager.get_joint(robot, self.all_env_ids)
            self.joint_targets[arm] = [
                np.asarray(joints_map[i], dtype=np.float32).copy() for i in self.all_env_ids
            ]
            fingers_map = manager.get_end_effector_real_val(robot, self.all_env_ids)
            lower, upper = float(robot.gripper_scale[0]), float(robot.gripper_scale[1])
            span = max(upper - lower, 1e-9)
            gripper_move = getattr(robot, "gripper_move", None) or {}
            sign = gripper_move.get("sign", 1)
            raw_open = []
            for i in self.all_env_ids:
                finger_val = float(fingers_map[i][0])
                if not math.isfinite(finger_val):
                    raw_open.append(1.0 if sign == 1 else 0.0)
                else:
                    raw_open.append(float(np.clip((finger_val - lower) / span, 0.0, 1.0)))
            self.grip_commands[arm] = raw_open if sign == 1 else [1.0 - v for v in raw_open]

    def states(self) -> list[dict[str, dict[str, float]] | None]:
        """Return PEAR-rounded state dicts per slot (``None`` for non-finite poses)."""
        poses, fingers, nonfinite = self._read_state_batch_checked(self.all_env_ids)
        out: list[dict[str, dict[str, float]] | None] = []
        for i in self.all_env_ids:
            if i in nonfinite:
                out.append(None)
                continue
            qty = self.quantities(
                {arm: poses[arm][i] for arm in self.ARMS},
                {arm: [float(x) for x in fingers[arm][i]] for arm in self.ARMS},
            )
            out.append(self.state_of_quantities(qty))
        return out

    def _ensure_planner(self, robot: Any) -> Any:
        manager = self.env.robot_manager
        if robot.robot_name not in manager.ik_solver:
            from env.planner_manager.curobo_planner import CuroboPlanner

            root_pose = deepcopy(robot.entity_origin_pose)
            ik_bs = self.num_envs if self.use_batched_ik else 1
            planner = CuroboPlanner(
                robot_origin_pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                active_joints_name=robot.arm_joints_name,
                all_joints=robot.arm_joints_name,
                dt=getattr(manager, "dt", None),
                yml_path=robot.curobo_yml_path,
                table_height=0.74 - root_pose[2],
                ik_only=True,
                ik_max_batch_size=ik_bs,
            )
            manager.ik_solver[robot.robot_name] = planner
        return manager.ik_solver[robot.robot_name]

    def _get_batched_ik_solver(self, robot: Any, planner: Any) -> Any:
        if not self.use_batched_ik or self.num_envs <= 1:
            return None
        if getattr(planner, "_ik_max_batch_size", 1) == self.num_envs:
            return planner.ik_solver
        solver = self._batched_ik_solvers.get(robot.robot_name)
        if solver is not None:
            return solver
        try:
            from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg

            cfg = InverseKinematicsCfg.create(
                robot=planner.robot_cfg,
                scene_model=planner.scene_model,
                device_cfg=planner.device_cfg,
                num_seeds=self.IK_SEED_N,
                seed_solver_num_seeds=self.IK_SEED_N,
                position_tolerance=0.001,
                orientation_tolerance=0.02,
                self_collision_check=True,
                use_cuda_graph=planner.use_cuda_graph,
                max_batch_size=self.num_envs,
                multi_env=False,
                max_goalset=1,
            )
            solver = InverseKinematics(cfg)
            self._batched_ik_solvers[robot.robot_name] = solver
            return solver
        except (ImportError, RuntimeError, ValueError, TypeError):
            self._batched_ik_solvers[robot.robot_name] = None
            return None

    def _solve_ik_batch(
        self,
        robot: Any,
        env_indices: list[int],
        link_poses: list[list[float]],
        current_joints_list: list[np.ndarray],
    ) -> dict[int, np.ndarray]:
        """Solve cuRobo IK for moving slots and filter 32 seeds on GPU."""
        if not env_indices:
            return {}
        import torch

        from utils.transformer import calculate_target_pose

        planner = self._ensure_planner(robot)
        ik_solver = self._get_batched_ik_solver(robot, planner)

        # Fallback to per-slot single-env solve_pose if batched IK is unavailable.
        if ik_solver is None or self.num_envs == 1:
            return self._solve_ik_serial(
                robot, planner, env_indices, link_poses, current_joints_list
            )

        from curobo.types import GoalToolPose, JointState, Pose

        world_base = np.asarray(planner.robot_origin_pose, dtype=np.float32)
        bias = np.asarray(planner.frame_bias, dtype=np.float32)
        base_positions = []
        base_quats = []
        cspace_rows = []
        for pose, curr_q in zip(link_poses, current_joints_list):
            target = calculate_target_pose(
                list(robot.entity_origin_pose), planner.robot_origin_pose, pose
            )
            pos, quat = planner._trans_from_world_to_base(
                world_base, np.asarray(target, dtype=np.float32)
            )
            base_positions.append(pos + bias)
            base_quats.append(quat)
            cspace_rows.append(planner._build_cspace_joint_values(curr_q))

        actual = len(env_indices)
        batch_size = self.num_envs
        while len(base_positions) < batch_size:
            base_positions.append(base_positions[0])
            base_quats.append(base_quats[0])
            cspace_rows.append(cspace_rows[0])

        device = planner.device_cfg.device
        pos_t = torch.as_tensor(np.asarray(base_positions, dtype=np.float32), device=device)
        quat_t = torch.as_tensor(np.asarray(base_quats, dtype=np.float32), device=device)
        goal_tool_poses = GoalToolPose.from_poses(
            {planner.ee_link: Pose(position=pos_t, quaternion=quat_t)},
            ordered_tool_frames=planner.tool_frames,
            num_goalset=1,
        )
        js_t = torch.as_tensor(np.asarray(cspace_rows, dtype=np.float32), device=device)
        current_state = JointState.from_position(js_t, joint_names=planner.cspace_joint_names)

        result = ik_solver.solve_pose(
            goal_tool_poses=goal_tool_poses,
            current_state=current_state,
            return_seeds=self.IK_SEED_N,
        )
        if result.success is None:
            return {}

        names = list(result.js_solution.joint_names)
        cache_key = (robot.robot_name, tuple(names))
        joint_indices = self._ik_joint_indices_cache.get(cache_key)
        if joint_indices is None:
            joint_indices = [names.index(name) for name in planner.active_joints_name]
            self._ik_joint_indices_cache[cache_key] = joint_indices
        # Shape normalized to (B, S, dof_active) on GPU.
        sol_pos = result.js_solution.position.detach().reshape(batch_size, -1, len(names))
        sol_active = sol_pos[:actual, :, joint_indices]
        succ = result.success.detach().reshape(batch_size, -1)[:actual].to(torch.bool)

        curr_t = torch.as_tensor(
            np.asarray(current_joints_list, dtype=np.float32), device=device
        )  # (actual, n_active)
        curr_exp = curr_t.unsqueeze(1)  # (actual, 1, n_active)

        two_pi = 2.0 * math.pi
        wrapped = sol_active - two_pi * torch.round((sol_active - curr_exp) / two_pi)
        finite_sol = torch.isfinite(wrapped).all(dim=-1)
        delta = wrapped - curr_exp
        jump = delta.abs().amax(dim=-1)  # (actual, S)
        elbow = wrapped[..., self.ELBOW_INDEX]
        lower_limit, upper_limit = self.ELBOW_RANGE_RAD
        valid = (
            succ
            & finite_sol
            & (elbow >= lower_limit)
            & (elbow <= upper_limit)
            & (jump <= self.IK_JUMP_RAD)
        )

        has_valid = valid.any(dim=-1)  # (actual,)
        first_idx = valid.to(torch.int64).argmax(dim=-1)  # (actual,)
        row_arange = torch.arange(actual, device=device)
        best_q = wrapped[row_arange, first_idx]  # (actual, n_active)
        best_jump = jump[row_arange, first_idx]  # (actual,)
        scale = torch.clamp(self.JOINT_STEP_RAD / best_jump.clamp_min(1e-9), max=1.0).unsqueeze(-1)
        stepped_q = curr_t + (best_q - curr_t) * scale

        has_valid_np = has_valid.cpu().numpy()
        stepped_np = stepped_q.cpu().numpy()
        return {
            env_idx: stepped_np[row].astype(np.float32, copy=True)
            for row, env_idx in enumerate(env_indices)
            if has_valid_np[row]
        }

    def _solve_ik_serial(
        self,
        robot: Any,
        planner: Any,
        env_indices: list[int],
        link_poses: list[list[float]],
        current_joints_list: list[np.ndarray],
    ) -> dict[int, np.ndarray]:
        from utils.transformer import calculate_target_pose

        world_base = np.asarray(planner.robot_origin_pose, dtype=np.float32)
        bias = np.asarray(planner.frame_bias, dtype=np.float32)
        lower_limit, upper_limit = self.ELBOW_RANGE_RAD
        solved: dict[int, np.ndarray] = {}
        for env_idx, pose, curr_q in zip(env_indices, link_poses, current_joints_list):
            target = calculate_target_pose(
                list(robot.entity_origin_pose), planner.robot_origin_pose, pose
            )
            pos, quat = planner._trans_from_world_to_base(
                world_base, np.asarray(target, dtype=np.float32)
            )
            result = planner.ik_solver.solve_pose(
                goal_tool_poses=planner._build_goal_pose(pos + bias, quat),
                current_state=planner._build_joint_state(curr_q),
                return_seeds=self.IK_SEED_N,
            )
            if result.success is None:
                continue
            names = list(result.js_solution.joint_names)
            positions = result.js_solution.position.detach().cpu().numpy().reshape(-1, len(names))
            joint_indices = [names.index(name) for name in planner.active_joints_name]
            succ_seeds = np.flatnonzero(result.success.detach().cpu().numpy().reshape(-1))
            for seed in succ_seeds:
                joints = positions[seed, joint_indices].astype(np.float32)
                if not np.all(np.isfinite(joints)):
                    continue
                joints = joints - np.float32(2 * np.pi) * np.round(
                    (joints - curr_q) / np.float32(2 * np.pi)
                )
                jump = float(np.max(np.abs(joints - curr_q)))
                if (
                    lower_limit <= float(joints[self.ELBOW_INDEX]) <= upper_limit
                    and jump <= self.IK_JUMP_RAD
                ):
                    if jump > self.JOINT_STEP_RAD:
                        joints = curr_q + (joints - curr_q) * np.float32(self.JOINT_STEP_RAD / jump)
                    solved[env_idx] = joints.astype(np.float32, copy=True)
                    break
        return solved

    def _evaluate_step_rewards(self, running: list[int]) -> list[float]:
        """Evaluate step rewards for ``running`` slots without mutating mid-episode slots."""
        reward_manager = self.env.reward_manager
        if self._reward_accepts_env_ids:
            step_rewards = list(reward_manager.get_reward(final_check=False, env_idx_list=running))
            final_envs = [
                i
                for i in running
                if int(self.env.take_action_cnt[i]) >= self.step_limit
                or not bool(self.env.success[i])
            ]
            if final_envs:
                final_rewards = reward_manager.get_reward(
                    final_check=True, env_idx_list=final_envs
                )
                for i in final_envs:
                    step_rewards[i] = final_rewards[i]
            return step_rewards

        step_rewards = list(reward_manager.get_reward(final_check=False))
        # Fallback for mock/legacy RewardManager without env_idx_list support:
        # evaluate final_check_list only for slots that reached timeout or task failure.
        final_check_list = getattr(reward_manager, "final_check_list", None)
        if final_check_list is not None:
            need_recheck = False
            for i in running:
                is_final = int(self.env.take_action_cnt[i]) >= self.step_limit or not bool(
                    self.env.success[i]
                )
                if (
                    is_final
                    and i < len(final_check_list)
                    and final_check_list[i]
                    and reward_manager.func_parser._check_env_success(i)
                    and all(reward_manager.check_once(chk, i) for chk in final_check_list[i][0])
                ):
                    final_check_list[i].pop(0)
                    need_recheck = True
            if need_recheck:
                step_rewards = list(reward_manager.get_reward(final_check=False))
        return step_rewards

    def _mark_slot_unstable(
        self,
        slot_idx: int,
        slot_results: list[dict[str, Any]],
        terminated_batch: list[bool],
        truncated_batch: list[bool],
    ) -> None:
        self.env.end_flag[slot_idx] = True
        self.env.success[slot_idx] = False
        terminated_batch[slot_idx] = False
        truncated_batch[slot_idx] = True
        slot_results[slot_idx].update(
            outcome="done",
            done=True,
            success=False,
            reward=0.0,
            env_end_reason="unstable",
        )

    def move_batch(
        self,
        actions: Sequence[dict[str, dict[str, float]] | None],
        terminated_batch: list[bool],
        truncated_batch: list[bool],
    ) -> list[dict[str, Any]]:
        """Execute one macro action per active slot with zero intermediate renders."""
        from src.collect_client.collect_env import _expand_control_info

        if len(actions) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} macro actions, got {len(actions)}")

        self.last_timing = {
            "ik_s": 0.0,
            "physx_s": 0.0,
            "state_s": 0.0,
            "control_steps": 0,
            "ik_calls": 0,
        }

        manager = self.env.robot_manager
        active_slots: list[int] = []
        slot_results: list[dict[str, Any]] = []
        for i in self.all_env_ids:
            already_done = bool(terminated_batch[i] or truncated_batch[i])
            if not already_done and actions[i] is not None:
                pre_exhausted = (
                    int(self.env.take_action_cnt[i]) >= self.step_limit
                    or bool(self.env.end_flag[i])
                    or not bool(self.env.success[i])
                )
                if pre_exhausted:
                    self.env.end_flag[i] = True
                    truncated_batch[i] = True
                    already_done = True
                else:
                    active_slots.append(i)
            slot_results.append(
                {
                    "outcome": "already_done" if already_done else "skipped",
                    "done": already_done,
                    "success": bool(terminated_batch[i]),
                    "reward": 0.0,
                    "native_steps": 0,
                    "env_end_reason": None,
                }
            )
        if not active_slots:
            return slot_results

        # Single checked state read at turn entry: isolate any already-unstable or
        # non-finite slot without crashing healthy sibling slots.
        t_init_state = time.perf_counter()
        tool_poses_all, fingers_all, nonfinite_init = self._read_state_batch_checked(active_slots)
        state_s = time.perf_counter() - t_init_state
        unstable_init = set(getattr(self.env, "unstable_envs", ()))

        goal_poses: dict[int, dict[str, list[float]]] = {}
        gripper_arms: dict[int, list[str]] = {}
        start_poses: dict[int, dict[str, list[float]]] = {}
        waypoints: dict[int, dict[str, list[float]]] = {}
        waypoint_numbers: dict[int, dict[str, int]] = {}
        waypoint_n: dict[int, int] = {}
        least_distances: dict[int, dict[str, tuple[float, float]]] = {}
        stall_steps: dict[int, dict[str, int]] = {}
        reached_arms: dict[int, set[str]] = {}
        stopped_arms: dict[int, set[str]] = {}
        finger_joints: dict[int, dict[str, np.ndarray]] = {}
        still_steps: dict[int, dict[str, int]] = {}

        running: list[int] = []
        for i in active_slots:
            if i in nonfinite_init or i in unstable_init:
                self._mark_slot_unstable(i, slot_results, terminated_batch, truncated_batch)
                continue
            exact_q = self.quantities(
                {arm: tool_poses_all[arm][i] for arm in self.ARMS},
                {arm: [float(x) for x in fingers_all[arm][i]] for arm in self.ARMS},
            )
            goals = self._goals_from_quantities(actions[i], exact_q)  # type: ignore[arg-type]
            g_poses = {arm: g["pose"] for arm, g in goals.items() if g["pose"] is not None}
            g_arms = [arm for arm, g in goals.items() if g["opening"] is not None]
            for arm in g_arms:
                self.grip_commands[arm][i] = goals[arm]["opening"]
            goal_poses[i] = g_poses
            gripper_arms[i] = g_arms
            tp_i = {arm: tool_poses_all[arm][i] for arm in g_poses}
            start_poses[i] = dict(tp_i)
            waypoints[i] = dict(tp_i)
            waypoint_numbers[i] = dict.fromkeys(g_poses, 0)
            dists = [self._distance(tp_i[arm], pose) for arm, pose in g_poses.items()]
            waypoint_n[i] = max(
                [1]
                + [
                    math.ceil(max(d_m / self.STEP_M, a_rad / self.STEP_RAD) - self.STEP_ROUNDING)
                    for d_m, a_rad in dists
                ]
            )
            least_distances[i] = dict.fromkeys(g_poses, (math.inf, math.inf))
            stall_steps[i] = dict.fromkeys(g_poses, 0)
            reached_arms[i] = set()
            stopped_arms[i] = set()
            finger_joints[i] = {arm: fingers_all[arm][i] for arm in g_arms}
            still_steps[i] = dict.fromkeys(g_arms, 0)
            running.append(i)

        ik_s = 0.0
        physx_s = 0.0
        control_steps = 0
        ik_calls = 0
        for _ in range(self.MAX_ACTION_STEP_N):
            if not running:
                break

            # Read current arm joints once; isolate any slot with non-finite joints before IK/PhysX.
            t_ik = time.perf_counter()
            curr_joints_by_arm: dict[str, dict[int, np.ndarray]] = {}
            prefetched_joints: dict[int, dict[int, Any]] = {}
            nonfinite_joints: set[int] = set()
            for arm, robot in self.robots.items():
                curr_map = manager.get_joint(robot, running)
                prefetched_joints[id(robot)] = curr_map
                curr_joints_by_arm[arm] = {}
                for i in running:
                    arr = np.asarray(curr_map[i], dtype=np.float32)
                    if not np.all(np.isfinite(arr)):
                        nonfinite_joints.add(i)
                    else:
                        curr_joints_by_arm[arm][i] = arr

            if nonfinite_joints:
                for i in running:
                    if i in nonfinite_joints:
                        self._mark_slot_unstable(i, slot_results, terminated_batch, truncated_batch)
                running = [i for i in running if i not in nonfinite_joints]
                if not running:
                    ik_s += time.perf_counter() - t_ik
                    break

            control_steps += 1

            # Advance waypoints for every still-moving arm in every running slot.
            moving_by_arm: dict[str, tuple[list[int], list[list[float]]]] = {
                arm: ([], []) for arm in self.ARMS
            }
            for i in running:
                for arm in goal_poses[i]:
                    if arm in reached_arms[i] or arm in stopped_arms[i]:
                        continue
                    d_m, a_rad = self._distance(tool_poses_all[arm][i], waypoints[i][arm])
                    if (
                        waypoint_numbers[i][arm] < waypoint_n[i]
                        and d_m <= self.STEP_M
                        and a_rad <= self.STEP_RAD
                    ):
                        waypoint_numbers[i][arm] += 1
                        waypoints[i][arm] = self.interpolate(
                            start_poses[i][arm],
                            goal_poses[i][arm],
                            waypoint_numbers[i][arm] / waypoint_n[i],
                        )
                    moving_by_arm[arm][0].append(i)
                    moving_by_arm[arm][1].append(self.link_pose_of_tool(waypoints[i][arm]))

            # Batched GPU IK per arm across all moving slots.
            for arm, robot in self.robots.items():
                slot_ids, link_poses = moving_by_arm[arm]
                if not slot_ids:
                    continue
                curr_list = [curr_joints_by_arm[arm][i] for i in slot_ids]
                solved = self._solve_ik_batch(robot, slot_ids, link_poses, curr_list)
                ik_calls += 1
                for i, joints in solved.items():
                    self.joint_targets[arm][i] = joints
            ik_s += time.perf_counter() - t_ik

            # Build per-slot native control sequences and advance PhysX for running slots only.
            t_physx = time.perf_counter()
            prefetched_grippers = {
                id(robot): fingers_all[arm] for arm, robot in self.robots.items()
            }
            seqs = []
            for i in running:
                ctrl_info = {}
                for arm, robot in self.robots.items():
                    arm_key = manager.process_name(robot.arm_name)
                    grip_key = manager.process_name(robot.gripper_name)
                    ctrl_info[arm_key] = {
                        "position": self.joint_targets[arm][i],
                        "velocity": 0,
                    }
                    ctrl_info[grip_key] = {
                        "position": [self._gripper_target_m(robot, self.grip_commands[arm][i])],
                        "velocity": 0,
                    }
                seqs.append(
                    _expand_control_info(
                        self.env,
                        ctrl_info,
                        i,
                        prefetched_joints=prefetched_joints,
                        prefetched_grippers=prefetched_grippers,
                    )
                )
                self.env.take_action_cnt[i] += 1
                slot_results[i]["native_steps"] += 1

            manager.control_manager.push(running, seqs)
            action_ctx_fn = getattr(self.env, "reward_action_context", None)
            with action_ctx_fn(running) if callable(action_ctx_fn) else nullcontext():
                while manager.control_manager.get_empty(running) != running:
                    self.env.step(running)
                self.env.reward_manager.step(running)

            step_rewards = self._evaluate_step_rewards(running)
            unstable_set = set(getattr(self.env, "unstable_envs", ()))
            physx_s += time.perf_counter() - t_physx

            # Read updated tool poses and fingers once across all running slots.
            t_state = time.perf_counter()
            tool_poses_all, fingers_all, nonfinite_slots = self._read_state_batch_checked(running)
            state_s += time.perf_counter() - t_state

            next_running: list[int] = []
            for i in running:
                r = float(step_rewards[i])
                scene_unstable = (i in unstable_set) or (i in nonfinite_slots)
                succeeded = (not scene_unstable) and bool(r > 1.0 - 1e-3)
                timed_out = int(self.env.take_action_cnt[i]) >= self.step_limit
                ended_flag = bool(self.env.end_flag[i])
                task_failed = not bool(self.env.success[i])
                ep_done = succeeded or timed_out or ended_flag or task_failed or scene_unstable

                if ep_done:
                    self.env.end_flag[i] = True
                    self.env.success[i] = succeeded
                    terminated_batch[i] = succeeded
                    truncated_batch[i] = not succeeded
                    if scene_unstable:
                        reason = "unstable"
                    elif succeeded:
                        reason = "success"
                    elif timed_out:
                        reason = "time_limit"
                    else:
                        reason = "task_failure"
                    slot_results[i].update(
                        outcome="done",
                        done=True,
                        success=succeeded,
                        reward=1.0 if succeeded else 0.0,
                        env_end_reason=reason,
                    )
                    continue

                for arm in goal_poses[i]:
                    if arm in reached_arms[i] or arm in stopped_arms[i]:
                        continue
                    d_m, a_rad = self._distance(tool_poses_all[arm][i], goal_poses[i][arm])
                    least_d, least_a = least_distances[i][arm]
                    if d_m <= self.POS_TOL_M and a_rad <= self.ROT_TOL_RAD:
                        reached_arms[i].add(arm)
                    elif d_m < least_d - self.PROGRESS_M or a_rad < least_a - self.PROGRESS_RAD:
                        stall_steps[i][arm] = 0
                    else:
                        stall_steps[i][arm] += 1
                        if stall_steps[i][arm] >= self.STALL_STEP_N:
                            stopped_arms[i].add(arm)
                            self._hold(arm, i)
                    least_distances[i][arm] = (min(least_d, d_m), min(least_a, a_rad))

                for arm in gripper_arms[i]:
                    measured_f = fingers_all[arm][i]
                    is_still = (
                        float(np.max(np.abs(measured_f - finger_joints[i][arm])))
                        < self.GRIP_STILL_M
                    )
                    still_steps[i][arm] = still_steps[i][arm] + 1 if is_still else 0
                    finger_joints[i][arm] = measured_f

                g_done = all(
                    self._gripper_done(arm, i, finger_joints[i][arm], still_steps[i][arm])
                    for arm in gripper_arms[i]
                )
                if len(reached_arms[i] | stopped_arms[i]) == len(goal_poses[i]) and g_done:
                    slot_results[i]["outcome"] = "reached" if not stopped_arms[i] else "stopped"
                    continue

                next_running.append(i)

            running = next_running

        # Slots that hit MAX_ACTION_STEP_N without finishing: hold their arms and mark stopped.
        for i in running:
            for arm in set(goal_poses[i]) - reached_arms[i] - stopped_arms[i]:
                stopped_arms[i].add(arm)
                self._hold(arm, i)
            slot_results[i]["outcome"] = "stopped"

        self.last_timing = {
            "ik_s": ik_s,
            "physx_s": physx_s,
            "state_s": state_s,
            "control_steps": control_steps,
            "ik_calls": ik_calls,
        }
        return slot_results

    def _hold(self, arm: str, env_idx: int) -> None:
        robot = self.robots[arm]
        q = np.asarray(self.env.robot_manager.get_joint(robot, [env_idx])[env_idx], dtype=np.float32)
        if np.all(np.isfinite(q)):
            self.joint_targets[arm][env_idx] = q.copy()

    def _gripper_done(
        self, arm: str, env_idx: int, finger_joints: np.ndarray, still_step_n: int
    ) -> bool:
        opening = self._gripper_target_m(self.robots[arm], self.grip_commands[arm][env_idx])
        return (
            still_step_n >= self.GRIP_STILL_STEP_N
            or abs(float(finger_joints[0]) - opening) <= self.GRIP_TOL_M
        )

    def _read_state_batch_checked(
        self, env_ids: list[int]
    ) -> tuple[dict[str, dict[int, list[float]]], dict[str, dict[int, np.ndarray]], set[int]]:
        manager = self.env.robot_manager
        poses: dict[str, dict[int, list[float]]] = {arm: {} for arm in self.robots}
        fingers: dict[str, dict[int, np.ndarray]] = {arm: {} for arm in self.robots}
        nonfinite: set[int] = set()
        for arm, robot in self.robots.items():
            raw_pose = manager.get_real_endpose(robot, env_ids)
            raw_finger = manager.get_end_effector_real_val(robot, env_ids)
            for i in env_ids:
                p_arr = np.asarray(raw_pose[i], dtype=np.float64)
                f_arr = np.asarray(raw_finger[i], dtype=np.float64)
                if (
                    not np.all(np.isfinite(p_arr))
                    or float(np.linalg.norm(p_arr[3:])) == 0.0
                    or not np.all(np.isfinite(f_arr))
                ):
                    nonfinite.add(i)
                else:
                    poses[arm][i] = self.tool_pose_of_link(p_arr)
                    fingers[arm][i] = f_arr
        return poses, fingers, nonfinite

    def _measured_tool_poses_batch_checked(
        self, env_ids: list[int]
    ) -> tuple[dict[str, dict[int, list[float]]], set[int]]:
        poses, _, nonfinite = self._read_state_batch_checked(env_ids)
        return poses, nonfinite

    def _measured_tool_poses_batch(self, env_ids: list[int]) -> dict[str, dict[int, list[float]]]:
        manager = self.env.robot_manager
        out: dict[str, dict[int, list[float]]] = {}
        for arm, robot in self.robots.items():
            raw = manager.get_real_endpose(robot, env_ids)
            out[arm] = {i: self.tool_pose_of_link(raw[i]) for i in env_ids}
        return out

    def _fingers_batch(self, env_ids: list[int]) -> dict[str, dict[int, np.ndarray]]:
        manager = self.env.robot_manager
        out: dict[str, dict[int, np.ndarray]] = {}
        for arm, robot in self.robots.items():
            raw = manager.get_end_effector_real_val(robot, env_ids)
            out[arm] = {i: np.asarray(raw[i], dtype=np.float64) for i in env_ids}
        return out

    def _measured_quantities_batch(self, env_ids: list[int]) -> list[dict[str, dict[str, float]]]:
        poses = self._measured_tool_poses_batch(env_ids)
        fingers = self._fingers_batch(env_ids)
        return [
            self.quantities(
                {arm: poses[arm][i] for arm in self.ARMS},
                {arm: [float(x) for x in fingers[arm][i]] for arm in self.ARMS},
            )
            for i in env_ids
        ]

    def _goals_from_quantities(
        self,
        action: dict[str, dict[str, float]],
        exact_quantities: dict[str, dict[str, float]],
    ) -> dict[str, Any]:
        goals: dict[str, Any] = {}
        for arm in self.ARMS:
            changes, qty = action[f"{arm}_arm"], exact_quantities[f"{arm}_arm"]
            parsed_changes: dict[str, float] = {}
            for k in qty:
                delta = float(changes[k])
                if not math.isfinite(delta):
                    raise ValueError(f"Macro action {arm}_arm.{k} must be finite, got {delta!r}")
                parsed_changes[k] = delta
            is_moved = any(v != 0.0 for v in parsed_changes.values())
            pose = (
                self.tool_pose_of_quantities({k: qty[k] + parsed_changes[k] for k in qty})
                if is_moved
                else None
            )
            width_change = float(action[f"{arm}_gripper"]["width"])
            if not math.isfinite(width_change):
                raise ValueError(
                    f"Macro action {arm}_gripper.width must be finite, got {width_change!r}"
                )
            opening = None if width_change == 0.0 else (1.0 if width_change > 0.0 else 0.0)
            if pose is not None or opening is not None:
                goals[arm] = {"pose": pose, "opening": opening}

        if not goals:
            goals = {
                arm: {
                    "pose": self.tool_pose_of_quantities(exact_quantities[f"{arm}_arm"]),
                    "opening": None,
                }
                for arm in self.ARMS
            }
        return goals

    @classmethod
    def quantities(
        cls, poses: dict[str, list[float]], fingers: dict[str, list[float]]
    ) -> dict[str, dict[str, float]]:
        exact: dict[str, dict[str, float]] = {}
        for arm in cls.ARMS:
            pos = (
                cls.WORLD_TO_ROBOT @ np.asarray(poses[arm][:3], dtype=np.float64) * 100.0
                - cls.ORIGIN_CM
            )
            frame = cls.WORLD_TO_ROBOT @ cls.quat_to_matrix(poses[arm][3:]) @ cls.GRIPPER_FRAME
            exact[f"{arm}_arm"] = dict(
                zip(cls.SCHEMA[f"{arm}_arm"], [*pos, *cls.matrix_to_rpy(frame)])
            )
            exact[f"{arm}_gripper"] = {"width": 100.0 * max(0.0, float(sum(fingers[arm][:2])))}
        return {part: {q: float(v) for q, v in exact[part].items()} for part in cls.SCHEMA}

    @classmethod
    def state_of_quantities(
        cls, exact_quantities: dict[str, dict[str, float]]
    ) -> dict[str, dict[str, float]]:
        return {
            part: {q: round(v, cls.DECIMAL_N_BY_QUANTITY[q]) + 0.0 for q, v in values.items()}
            for part, values in exact_quantities.items()
        }

    @classmethod
    def tool_pose_of_quantities(cls, values: dict[str, float]) -> list[float]:
        position = cls.WORLD_TO_ROBOT.T @ (
            (np.array([values["x"], values["y"], values["z"]]) + cls.ORIGIN_CM) / 100.0
        )
        link_rot = (
            cls.WORLD_TO_ROBOT.T
            @ cls.rpy_to_matrix([values["roll"], values["pitch"], values["yaw"]])
            @ cls.GRIPPER_FRAME.T
        )
        return [float(v) for v in position] + [
            float(v) for v in cls.quat_normalize(cls.matrix_to_quat(link_rot))
        ]

    @classmethod
    def tool_pose_of_link(cls, link_pose: Sequence[float]) -> list[float]:
        arr = np.asarray(link_pose, dtype=np.float64)
        position = arr[:3] + cls.quat_to_matrix(arr[3:]) @ np.asarray(cls.TOOL_OFFSET_M)
        return position.tolist() + cls.quat_normalize(arr[3:]).tolist()

    @classmethod
    def link_pose_of_tool(cls, tool_pose: Sequence[float]) -> list[float]:
        arr = np.asarray(tool_pose, dtype=np.float64)
        position = arr[:3] - cls.quat_to_matrix(arr[3:]) @ np.asarray(cls.TOOL_OFFSET_M)
        return position.tolist() + cls.quat_normalize(arr[3:]).tolist()

    @classmethod
    def quat_angle(cls, a: Sequence[float], b: Sequence[float]) -> float:
        dot = abs(float(np.dot(cls.quat_normalize(a), cls.quat_normalize(b))))
        return 2.0 * math.acos(min(1.0, dot))

    @classmethod
    def interpolate(cls, start: Sequence[float], goal: Sequence[float], t: float) -> list[float]:
        s, g = np.asarray(start, dtype=np.float64), np.asarray(goal, dtype=np.float64)
        return (s[:3] + t * (g[:3] - s[:3])).tolist() + cls.slerp(s[3:], g[3:], t).tolist()

    @classmethod
    def slerp(cls, a: Sequence[float], b: Sequence[float], t: float) -> np.ndarray:
        a_n, b_n = cls.quat_normalize(a), cls.quat_normalize(b)
        dot = float(np.dot(a_n, b_n))
        if dot < 0.0:
            b_n, dot = -b_n, -dot
        if dot > cls.SLERP_LINEAR_DOT:
            return cls.quat_normalize(a_n + t * (b_n - a_n))
        theta = math.acos(dot)
        return cls.quat_normalize(
            (math.sin((1.0 - t) * theta) * a_n + math.sin(t * theta) * b_n) / math.sin(theta)
        )

    @staticmethod
    def rpy_to_matrix(rpy: Sequence[float]) -> np.ndarray:
        cr, sr = math.cos(rpy[0]), math.sin(rpy[0])
        cp, sp = math.cos(rpy[1]), math.sin(rpy[1])
        cy, sy = math.cos(rpy[2]), math.sin(rpy[2])
        return np.array(
            [
                [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ]
        )

    @classmethod
    def matrix_to_rpy(cls, rot: np.ndarray) -> np.ndarray:
        sp = min(1.0, max(-1.0, -float(rot[2, 0])))
        if abs(sp) < 1.0 - cls.GIMBAL_LOCK_TOL:
            return np.array(
                [math.atan2(rot[2, 1], rot[2, 2]), math.asin(sp), math.atan2(rot[1, 0], rot[0, 0])]
            )
        return np.array([0.0, math.asin(sp), math.atan2(-rot[0, 1], rot[1, 1])])

    @staticmethod
    def matrix_to_quat(rot: np.ndarray) -> np.ndarray:
        trace = float(np.trace(rot))
        if trace > 0.0:
            s = 2.0 * math.sqrt(trace + 1.0)
            return np.array(
                [
                    s / 4.0,
                    (rot[2, 1] - rot[1, 2]) / s,
                    (rot[0, 2] - rot[2, 0]) / s,
                    (rot[1, 0] - rot[0, 1]) / s,
                ]
            )
        i = int(np.argmax(np.diag(rot)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * math.sqrt(1.0 + rot[i, i] - rot[j, j] - rot[k, k])
        q = np.empty(4)
        q[0] = (rot[k, j] - rot[j, k]) / s
        q[1 + i] = s / 4.0
        q[1 + j] = (rot[j, i] + rot[i, j]) / s
        q[1 + k] = (rot[k, i] + rot[i, k]) / s
        return q

    @classmethod
    def quat_to_matrix(cls, q: Sequence[float]) -> np.ndarray:
        w, x, y, z = cls.quat_normalize(q)
        return np.array(
            [
                [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
                [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
                [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
            ]
        )

    @staticmethod
    def quat_normalize(q: Sequence[float]) -> np.ndarray:
        arr = np.asarray(q, dtype=np.float64)
        norm = float(np.linalg.norm(arr))
        if not math.isfinite(norm) or norm == 0.0:
            raise ValueError("quaternion must be finite and nonzero")
        arr = arr / norm
        return -arr if arr[0] < 0.0 else arr

    @classmethod
    def _distance(cls, a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
        return float(np.linalg.norm(np.subtract(a[:3], b[:3]))), cls.quat_angle(a[3:], b[3:])
