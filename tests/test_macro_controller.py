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
