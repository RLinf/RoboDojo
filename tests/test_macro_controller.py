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

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from robodojo_runtime import bridge
from robodojo_runtime.macro_controller import BatchMotionController


def test_macro_controller_frame_roundtrip_matches_pear():
    poses = {
        "left": [0.25, 0.15, 0.90, 0.5, -0.5, 0.5, 0.5],
        "right": [-0.25, 0.10, 0.85, 0.5, -0.5, 0.5, 0.5],
    }
    fingers = {"left": [0.04, 0.04], "right": [0.0, 0.0]}
    qty = BatchMotionController.quantities(poses, fingers)
    assert pytest.approx(qty["left_gripper"]["width"], abs=1e-6) == 8.0
    assert pytest.approx(qty["right_gripper"]["width"], abs=1e-6) == 0.0

    for arm in BatchMotionController.ARMS:
        reconstructed = BatchMotionController.tool_pose_of_quantities(qty[f"{arm}_arm"])
        d_m, d_rad = BatchMotionController._distance(poses[arm], reconstructed)
        assert d_m < 1e-6
        assert d_rad < 1e-6

    rounded = BatchMotionController.state_of_quantities(
        {
            "left_arm": {
                "x": -0.0001,
                "y": 1.26,
                "z": 0.0,
                "roll": 1.574,
                "pitch": 0.0,
                "yaw": -0.001,
            },
            "right_arm": {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
            "left_gripper": {"width": 7.96},
            "right_gripper": {"width": 0.0},
        }
    )
    assert rounded["left_arm"]["x"] == 0.0 and not np.signbit(rounded["left_arm"]["x"])
    assert rounded["left_arm"]["y"] == 1.3
    assert rounded["left_arm"]["roll"] == 1.57
    assert rounded["left_gripper"]["width"] == 8.0


def test_batch_motion_controller_move_batch_isolates_slots_and_skips_renders(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "src.collect_client.collect_env",
        SimpleNamespace(_expand_control_info=lambda env, ctrl, idx, **kw: [ctrl]),
    )
    n = 4
    render_calls = []
    step_calls = []

    class FakeRobot:
        def __init__(self, name, arm_name, grip_name):
            self.robot_name = name
            self.arm_name = arm_name
            self.gripper_name = grip_name
            self.type = "target"
            self.robot_type = "arm"
            self.gripper_scale = (0.0, 0.04)
            self.entity_origin_pose = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]

    left = FakeRobot("left_robot", "left_arm", "left_ee")
    right = FakeRobot("right_robot", "right_arm", "right_ee")

    # Initial poses for each slot.
    link_poses = {
        "left_robot": [[0.2, 0.1, 0.85, 1.0, 0.0, 0.0, 0.0] for _ in range(n)],
        "right_robot": [[-0.2, 0.1, 0.85, 1.0, 0.0, 0.0, 0.0] for _ in range(n)],
    }
    joints = {
        "left_robot": [np.zeros(6, dtype=np.float32) for _ in range(n)],
        "right_robot": [np.zeros(6, dtype=np.float32) for _ in range(n)],
    }
    fingers = {
        "left_robot": [[0.04, 0.04] for _ in range(n)],
        "right_robot": [[0.04, 0.04] for _ in range(n)],
    }

    class FakeControlManager:
        def __init__(self):
            self._queued = set()

        def push(self, active, seqs):
            assert len(active) == len(seqs)
            self._queued.update(active)

        def get_empty(self, active):
            return [i for i in active if i not in self._queued]

    ctrl_mgr = FakeControlManager()
    robot_mgr = SimpleNamespace(
        robot_list=[left, right],
        ik_solver={},
        control_manager=ctrl_mgr,
        process_name=lambda name: f"{name}_joint_state",
        get_joint=lambda robot, ids: {i: joints[robot.robot_name][i] for i in ids},
        get_real_endpose=lambda robot, ids: {i: link_poses[robot.robot_name][i] for i in ids},
        get_end_effector_real_val=lambda robot, ids: {i: fingers[robot.robot_name][i] for i in ids},
    )

    rewards = [0.0] * n

    def fake_step(active):
        step_calls.append(list(active))
        for i in active:
            ctrl_mgr._queued.discard(i)
            # Slot 0 reaches its +1 cm x goal immediately on step 1 (world +y = robot +x).
            if i == 0:
                link_poses["left_robot"][0][1] += 0.01
            # Slot 1 never moves -> stalls after STALL_STEP_N=6 steps.
            # Slot 2 succeeds via reward on step 2.
            if i == 2 and len([s for s in step_calls if 2 in s]) >= 2:
                rewards[2] = 1.0

    env = SimpleNamespace(
        num_envs=n,
        step_lim=50,
        end_flag=[False] * n,
        success=[True] * n,
        unstable_envs=[],
        take_action_cnt=[0] * n,
        robot_manager=robot_mgr,
        reward_manager=SimpleNamespace(
            step=lambda active: None,
            get_reward=lambda final_check=True: list(rewards),
        ),
        render=lambda: render_calls.append(1),
        step=fake_step,
        obs_manager=SimpleNamespace(
            get_obs=lambda env_idx_list: [
                {
                    "state": {
                        k: np.zeros(w, dtype=np.float32)
                        for k, w in zip(bridge.JOINT_KEYS, (6, 6, 1, 1))
                    },
                    "vision": {
                        "cam_head": {"color": np.zeros((4, 4, 3), dtype=np.uint8)},
                        "cam_left_wrist": {"color": np.zeros((4, 4, 3), dtype=np.uint8)},
                        "cam_right_wrist": {"color": np.zeros((4, 4, 3), dtype=np.uint8)},
                    },
                }
                for _ in env_idx_list
            ],
            desc_manager=SimpleNamespace(get_one_description=lambda: ["put bottles"] * n),
        ),
    )

    ctrl = BatchMotionController(env, num_envs=n)
    # Stub IK solver to return current joints slightly shifted (no Isaac/cuRobo needed).
    ctrl._solve_ik_batch = lambda robot, ids, poses, curr_list: {
        i: curr + np.float32(0.01) for i, curr in zip(ids, curr_list)
    }

    zero_arm = {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
    zero_grip = {"width": 0.0}
    move_x_1cm = {
        "left_arm": {**zero_arm, "x": 1.0},
        "right_arm": dict(zero_arm),
        "left_gripper": dict(zero_grip),
        "right_gripper": dict(zero_grip),
    }
    move_x_5cm = {
        "left_arm": {**zero_arm, "x": 5.0},
        "right_arm": dict(zero_arm),
        "left_gripper": dict(zero_grip),
        "right_gripper": dict(zero_grip),
    }

    terminated = [False] * n
    truncated = [False] * n
    results = ctrl.move_batch([move_x_1cm, move_x_5cm, move_x_5cm, None], terminated, truncated)

    # Zero renders inside move_batch.
    assert render_calls == []
    # Slot 0 reached in 1 step and stopped receiving control steps afterward.
    assert results[0]["outcome"] == "reached"
    assert results[0]["native_steps"] == 1
    assert not results[0]["done"]
    # Slot 1 records initial least_d on step 1, then stalls after STALL_STEP_N=6 non-progress steps.
    assert results[1]["outcome"] == "stopped"
    assert results[1]["native_steps"] == 1 + BatchMotionController.STALL_STEP_N
    assert not results[1]["done"]
    # Slot 2 succeeded on step 2 with sparse reward 1.0.
    assert results[2]["outcome"] == "done"
    assert results[2]["done"] is True
    assert results[2]["success"] is True
    assert results[2]["reward"] == 1.0
    assert results[2]["env_end_reason"] == "success"
    assert results[2]["native_steps"] == 2
    assert terminated[2] is True
    # Slot 3 (None) was untouched.
    assert results[3]["outcome"] == "skipped"
    assert results[3]["native_steps"] == 0
    assert env.take_action_cnt == [1, 1 + BatchMotionController.STALL_STEP_N, 2, 0]


def test_batch_motion_controller_final_check_and_task_failure(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "src.collect_client.collect_env",
        SimpleNamespace(_expand_control_info=lambda env, ctrl, idx, **kw: [ctrl]),
    )
    n = 3

    class FakeRobot:
        def __init__(self, name, arm_name, grip_name):
            self.robot_name = name
            self.arm_name = arm_name
            self.gripper_name = grip_name
            self.type = "target"
            self.robot_type = "arm"
            self.gripper_scale = (0.0, 0.04)
            self.entity_origin_pose = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]

    left = FakeRobot("left_robot", "left_arm", "left_ee")
    right = FakeRobot("right_robot", "right_arm", "right_ee")
    link_poses = {
        "left_robot": [[0.2, 0.1, 0.85, 1.0, 0.0, 0.0, 0.0] for _ in range(n)],
        "right_robot": [[-0.2, 0.1, 0.85, 1.0, 0.0, 0.0, 0.0] for _ in range(n)],
    }
    joints = {
        "left_robot": [np.zeros(6, dtype=np.float32) for _ in range(n)],
        "right_robot": [np.zeros(6, dtype=np.float32) for _ in range(n)],
    }
    fingers = {
        "left_robot": [[0.04, 0.04] for _ in range(n)],
        "right_robot": [[0.04, 0.04] for _ in range(n)],
    }

    class FakeControlManager:
        def __init__(self):
            self._queued = set()

        def push(self, active, seqs):
            self._queued.update(active)

        def get_empty(self, active):
            return [i for i in active if i not in self._queued]

    ctrl_mgr = FakeControlManager()
    robot_mgr = SimpleNamespace(
        robot_list=[left, right],
        ik_solver={},
        control_manager=ctrl_mgr,
        process_name=lambda name: f"{name}_joint_state",
        get_joint=lambda robot, ids: {i: joints[robot.robot_name][i] for i in ids},
        get_real_endpose=lambda robot, ids: {i: link_poses[robot.robot_name][i] for i in ids},
        get_end_effector_real_val=lambda robot, ids: {i: fingers[robot.robot_name][i] for i in ids},
    )

    final_check_calls = []

    class FakeRewardManager:
        def __init__(self, env_ref):
            self._env = env_ref
            self.final_check_list = [[["at_goal"]], [["at_goal"]], []]
            self.func_parser = SimpleNamespace(
                _check_env_success=lambda idx: bool(self._env.success[idx])
            )

        def step(self, active):
            pass

        def check_once(self, chk, idx):
            return chk == "at_goal"

        def get_reward(self, final_check=True):
            final_check_calls.append(final_check)
            # Slot 2 fails a query check (e.g. align_blocks cube lift violation).
            if self._env.take_action_cnt[2] >= 1:
                self._env.success[2] = False
            return [
                1.0 if (self._env.success[i] and not self.final_check_list[i]) else 0.0
                for i in range(n)
            ]

    env = SimpleNamespace(
        num_envs=n,
        step_lim=2,
        end_flag=[False] * n,
        success=[True] * n,
        unstable_envs=[],
        take_action_cnt=[1, 0, 0],  # Slot 0 hits step_lim=2 on step 1; slot 1 stays mid-episode.
        robot_manager=robot_mgr,
        reward_manager=None,
        render=lambda: None,
        step=lambda active: [ctrl_mgr._queued.discard(i) for i in active],
        obs_manager=SimpleNamespace(
            desc_manager=SimpleNamespace(get_one_description=lambda: ["align blocks"] * n)
        ),
    )
    env.reward_manager = FakeRewardManager(env)

    ctrl = BatchMotionController(env, num_envs=n)
    ctrl._solve_ik_batch = lambda robot, ids, poses, curr_list: {
        i: curr + np.float32(0.01) for i, curr in zip(ids, curr_list)
    }

    zero_arm = {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
    move_x_5cm = {
        "left_arm": {**zero_arm, "x": 5.0},
        "right_arm": dict(zero_arm),
        "left_gripper": {"width": 0.0},
        "right_gripper": {"width": 0.0},
    }
    # Slot 1 reaches immediately so move_batch finishes in 1 control step.
    move_x_0 = {
        "left_arm": dict(zero_arm),
        "right_arm": dict(zero_arm),
        "left_gripper": {"width": 0.0},
        "right_gripper": {"width": 0.0},
    }

    terminated = [False] * n
    truncated = [False] * n
    results = ctrl.move_batch([move_x_5cm, move_x_0, move_x_5cm], terminated, truncated)

    # Mid-episode calls never pass final_check=True globally.
    assert final_check_calls and all(fc is False for fc in final_check_calls)
    # Slot 0 evaluated its own final_check_list on timeout and succeeded.
    assert results[0]["done"] is True
    assert results[0]["success"] is True
    assert results[0]["reward"] == 1.0
    assert results[0]["env_end_reason"] == "success"
    assert env.reward_manager.final_check_list[0] == []
    # Slot 1 stayed mid-episode with its final_check_list untouched.
    assert results[1]["done"] is False
    assert env.reward_manager.final_check_list[1] == [["at_goal"]]
    # Slot 2 terminated immediately with task_failure when env.success[2] flipped False.
    assert results[2]["done"] is True
    assert results[2]["success"] is False
    assert results[2]["reward"] == 0.0
    assert results[2]["env_end_reason"] == "task_failure"
    assert truncated[2] is True
    assert env.end_flag[2] is True


def test_batch_motion_controller_scales_gripper_to_meters_and_isolates_nan(monkeypatch):
    seen_ctrl_infos = []

    def _capture_expand(env, ctrl, idx, **kw):
        seen_ctrl_infos.append((idx, ctrl))
        return [ctrl]

    monkeypatch.setitem(
        sys.modules,
        "src.collect_client.collect_env",
        SimpleNamespace(_expand_control_info=_capture_expand),
    )
    n = 2

    class FakeRobot:
        def __init__(self, name, arm_name, grip_name, sign):
            self.robot_name = name
            self.arm_name = arm_name
            self.gripper_name = grip_name
            self.type = "target"
            self.robot_type = "arm"
            self.gripper_scale = (0.0, 0.044)
            self.gripper_move = {"sign": sign, "mimic": [1, 1, 0]}
            self.entity_origin_pose = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]

    left = FakeRobot("left_robot", "left_arm", "left_ee", sign=1)
    right = FakeRobot("right_robot", "right_arm", "right_ee", sign=-1)
    link_poses = {
        "left_robot": [[0.2, 0.1, 0.85, 1.0, 0.0, 0.0, 0.0] for _ in range(n)],
        "right_robot": [[-0.2, 0.1, 0.85, 1.0, 0.0, 0.0, 0.0] for _ in range(n)],
    }
    joints = {
        "left_robot": [np.zeros(6, dtype=np.float32) for _ in range(n)],
        "right_robot": [np.zeros(6, dtype=np.float32) for _ in range(n)],
    }
    # Start closed: left (sign=1) at 0.0m, right (sign=-1) at 0.044m.
    fingers = {
        "left_robot": [[0.0, 0.0] for _ in range(n)],
        "right_robot": [[0.044, 0.044] for _ in range(n)],
    }

    class FakeControlManager:
        def __init__(self):
            self._queued = set()

        def push(self, active, seqs):
            self._queued.update(active)

        def get_empty(self, active):
            return [i for i in active if i not in self._queued]

    ctrl_mgr = FakeControlManager()
    robot_mgr = SimpleNamespace(
        robot_list=[left, right],
        ik_solver={},
        control_manager=ctrl_mgr,
        process_name=lambda name: f"{name}_joint_state",
        get_joint=lambda robot, ids: {i: joints[robot.robot_name][i] for i in ids},
        get_real_endpose=lambda robot, ids: {i: link_poses[robot.robot_name][i] for i in ids},
        get_end_effector_real_val=lambda robot, ids: {i: fingers[robot.robot_name][i] for i in ids},
    )

    def fake_step(active):
        for i in active:
            ctrl_mgr._queued.discard(i)
            if i == 0:
                # Slot 0 reaches target gripper opening immediately.
                fingers["left_robot"][0] = [0.044, 0.044]
                fingers["right_robot"][0] = [0.0, 0.0]
            if i == 1:
                # Slot 1 suffers PhysX NaN blowup.
                link_poses["left_robot"][1] = [float("nan")] * 7

    env = SimpleNamespace(
        num_envs=n,
        step_lim=50,
        end_flag=[False] * n,
        success=[True] * n,
        unstable_envs=[],
        take_action_cnt=[0] * n,
        robot_manager=robot_mgr,
        reward_manager=SimpleNamespace(
            step=lambda active: None,
            get_reward=lambda final_check=True: [0.0] * n,
        ),
        render=lambda: None,
        step=fake_step,
        obs_manager=SimpleNamespace(
            desc_manager=SimpleNamespace(get_one_description=lambda: ["pickup"] * n)
        ),
    )

    ctrl = BatchMotionController(env, num_envs=n)
    ctrl._solve_ik_batch = lambda robot, ids, poses, curr_list: {
        i: curr for i, curr in zip(ids, curr_list)
    }
    assert ctrl.grip_commands["left"] == [0.0, 0.0]
    assert ctrl.grip_commands["right"] == [0.0, 0.0]

    zero_arm = {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
    open_both = {
        "left_arm": dict(zero_arm),
        "right_arm": dict(zero_arm),
        "left_gripper": {"width": 1.0},
        "right_gripper": {"width": 1.0},
    }
    terminated = [False] * n
    truncated = [False] * n
    results = ctrl.move_batch([open_both, open_both], terminated, truncated)

    # Control info passed physical meters (0.044 / 0.0), NOT raw normalized 1.0.
    slot0_ctrl = next(c for idx, c in seen_ctrl_infos if idx == 0)
    assert pytest.approx(slot0_ctrl["left_ee_joint_state"]["position"][0], abs=1e-6) == 0.044
    assert pytest.approx(slot0_ctrl["right_ee_joint_state"]["position"][0], abs=1e-6) == 0.0
    assert results[0]["outcome"] == "reached"
    assert results[0]["done"] is False
    # Slot 1 NaN was isolated as unstable without crashing slot 0; states()[1] is None.
    assert results[1]["done"] is True
    assert results[1]["success"] is False
    assert results[1]["env_end_reason"] == "unstable"
    assert truncated[1] is True
    states = ctrl.states()
    assert states[0] is not None and states[1] is None
