# Copyright 2026 The RPent Authors.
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

"""CPU bridge contracts; the simulator boundary is replaced by small fakes."""

import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from robodojo_runtime import assets_root, bridge, source_root


def native_scene():
    events = []
    robots = [
        SimpleNamespace(
            type="target",
            arm_name=f"{arm}_arm",
            gripper_name=f"{arm}_ee",
            ee_type="gripper",
            gripper_move={"sign": sign, "mimic": [0, -1, 0]},
            gripper_scale=[0.0, 0.04],
        )
        for arm, sign in (("left", 1), ("right", -1))
    ]
    camera = {
        "color": np.zeros((2, 3, 3), dtype=np.uint8),
        "intrinsic_matrix": np.eye(3),
        "extrinsic_matrix": np.eye(4),
    }
    raw = {
        "vision": {key: dict(camera) for key in ("cam_head", "cam_left_wrist", "cam_right_wrist")},
        "state": {key: np.zeros(width) for key, width in zip(bridge.JOINT_KEYS, (6, 6, 1, 1))},
    }

    class Task:
        def reset(self, seed):
            events.append(("task_reset", seed))

    class Collect(Task):
        def reset(self, seed):
            events.append(("official", seed))
            self.take_action_cnt = [0]
            self.end_flag = [False]

    env = Collect()
    env.num_envs = 1
    env.step_lim = 3
    env.take_action_cnt = [0]
    env.end_flag = [False]
    env.seed_manager = SimpleNamespace(
        seed_info={0: {}}, get_seed_scene_info=lambda seed: {"template": seed}
    )
    env.traj_recorder = SimpleNamespace(reset_all=lambda: events.append("recorder"))
    env.scene_manager = SimpleNamespace(
        layout_manager=SimpleNamespace(
            set_saved_layout=lambda i, value: events.append(("layout", i, value))
        )
    )
    env.robot_manager = SimpleNamespace(
        robot_list=robots,
        process_name=lambda name: name + "_joint_state",
        set_origin_endpose=lambda: events.append("origin"),
        set_robot_init_state=lambda: events.append("robot"),
    )
    env.obs_manager = SimpleNamespace(
        desc_manager=SimpleNamespace(get_one_description=lambda: ["Pick the object."]),
        reset=lambda: events.append("obs_reset"),
    )
    env.reward_manager = SimpleNamespace(
        get_reward=lambda **kw: [0.25],
        init_state=lambda: events.append("reward_init"),
    )
    env.get_score = lambda: events.append("score")
    env.run_reward = lambda: events.append("reward")
    env.setup_scene = lambda: events.append("setup")
    env.get_obs = lambda env_idx: raw
    env.apply_target = lambda control, index: events.append(("action", index, control))
    env.is_success = lambda env_idx: env.take_action_cnt[0] >= 2
    return env, events


@pytest.fixture
def native():
    obj = object.__new__(bridge.NativeEnv)
    obj.env, obj.events = native_scene()
    obj.app = None
    obj.task_config = {}
    obj.action_dims = (6, 6, 1, 1)
    obj.random = False
    obj._closed = False
    obj._terminated = obj._truncated = False
    obj._last_obs = None
    return obj


def test_import_without_isaac_and_asset_root(monkeypatch, tmp_path):
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['isaacsim']=None; sys.modules['isaaclab']=None; import robodojo_runtime.bridge",
        ],
        check=True,
    )
    monkeypatch.setenv("ROBODOJO_SOURCE_ROOT", str(tmp_path / "code"))
    monkeypatch.delenv("ROBODOJO_ASSETS_ROOT", raising=False)
    assert assets_root() == source_root()
    monkeypatch.setenv("ROBODOJO_ASSETS_ROOT", str(tmp_path / "data"))
    assert assets_root() == tmp_path / "data"


def test_reset_layout_and_random_template(native, monkeypatch):
    native.reset(0)
    assert native.events == [("official", 0), "score"]
    native.events.clear()
    native.random = True
    seeds = iter([0, 7654321])
    monkeypatch.setattr(bridge.random, "randrange", lambda *a: next(seeds))
    native.reset(99)
    assert native.env.env_seeds == [7654321]
    assert native.env.current_env_seed_map == {0: 7654321}
    assert native.env.take_action_cnt == [0]
    assert native.events == [
        "recorder",
        ("layout", 0, {"template": 0}),
        ("task_reset", [7654321]),
        "obs_reset",
        "setup",
        "origin",
        "robot",
        "reward_init",
        "reward",
        "score",
    ]


def test_observations_preserve_calibration(native):
    obs = native.get_obs()
    assert obs["full_image"].shape == (2, 3, 3)
    assert obs["state"].shape == (14,)
    assert obs["state"].dtype == np.float32
    assert obs["instruction"] == "Pick the object."
    for camera in obs["vision"].values():
        np.testing.assert_array_equal(camera["intrinsic_matrix"], np.eye(3))
        np.testing.assert_array_equal(camera["extrinsic_matrix"], np.eye(4))


def test_chunk_latches_terminal_and_scales_grippers(native):
    actions = np.zeros((50, 14))
    actions[:, 12:] = [1.0, 0.0]
    obs, reward, terminated, truncated, info = native.step(actions)
    assert reward == 0.5 and terminated and not truncated
    assert info["executed_steps"] == 2
    controls = [
        event[2] for event in native.events if isinstance(event, tuple) and event[0] == "action"
    ]
    assert len(controls) == 2
    assert controls[0]["left_ee_joint_state"]["position"] == [0.04, -0.04]
    assert controls[0]["right_ee_joint_state"]["position"] == [0.04, -0.04]
    result = native.step(actions)
    assert result[0] is obs and result[1] == 0 and result[-1]["executed_steps"] == 0
    native.reset(0)
    assert not native._terminated


def test_truncation_and_eval_fair_never_read_reward(native):
    native.env.is_success = lambda **kw: False
    assert native.step(np.zeros((50, 14)))[3]
    native.reset(0)
    native.env.reward_manager.get_reward = lambda **kw: pytest.fail("reward read")
    action = dict(zip(bridge.JOINT_KEYS, (np.zeros(6), np.zeros(6), [0], [1])))
    for _ in range(3):
        native.apply_action(action, eval_fair=True)
    with pytest.raises(RuntimeError, match="budget"):
        native.apply_action(action, eval_fair=True)


def test_close_order_even_if_capture_fails(native, monkeypatch):
    events = []
    native.app = SimpleNamespace(close=lambda: events.append("app"))
    monkeypatch.setattr(native, "_close_capture_manager", lambda: events.append("capture"))
    monkeypatch.setattr(native, "_stop_replicator", lambda: events.append("replicator"))
    native.close(False)
    native.close()
    assert events == ["capture", "replicator", "app"]


def test_launch_precedes_simulator_import(monkeypatch, tmp_path):
    events = []

    class Launcher:
        @staticmethod
        def add_app_launcher_args(parser):
            pass

        def __init__(self, args):
            assert args.enable_cameras and "isaacsim.sensors.camera" in args.kit_args
            events.append("launch")
            self.app = SimpleNamespace(close=lambda: None)

    monkeypatch.setitem(sys.modules, "isaaclab.app", SimpleNamespace(AppLauncher=Launcher))

    def create(config, app):
        assert events == ["launch", "config"]
        assert os.environ["ROBODOJO_ROOT"] == str(tmp_path)
        return native_scene()[0]

    monkeypatch.setitem(
        sys.modules, "src.collect_client.collect_env", SimpleNamespace(create_collect_env=create)
    )
    monkeypatch.setattr(bridge, "_build_env_cfg", lambda args: events.append("config"))
    monkeypatch.setenv("ROBODOJO_ASSETS_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("ROBODOJO_SOURCE_ROOT", str(tmp_path))
    bridge.NativeEnv({"task_name": "pick"})
    assert events == ["launch", "config"]


def test_vector_partial_reset_validation_and_global_seed_index(monkeypatch):
    class Slot:
        def __init__(self, cfg):
            self.native = object.__new__(bridge.NativeEnv)
            self.native.env, self.events = native_scene()
            self.native.task_config = {}
            self.native.action_dims = (6, 6, 1, 1)
            self.native.random = False
            self.native._terminated = self.native._truncated = False
            self.native._last_obs = None
            self.closed = []

        def call(self, method, *args):
            return getattr(self.native, method)(*args)

        def close(self, clear_cache):
            self.closed.append(clear_cache)

    monkeypatch.setattr(bridge, "_RemoteEnv", Slot)
    env = bridge.VectorEnv({"task_name": "pick"}, 2, [0, 1])
    env.reset()
    env.step(np.zeros((2, 1, 14)))
    env.reset(env_idx=[1], env_seeds=[7, 8])
    assert env.envs[0].native.env.take_action_cnt == [1]
    assert env.envs[1].native.env.take_action_cnt == [0]
    assert env.env_seeds == [0, 8]
    parts = {k: np.zeros((2, 1, w)) for k, w in zip(bridge.JOINT_KEYS, (6, 6, 1, 1))}
    obs, rewards, terminated, truncated, infos = env.step(parts)
    assert rewards.shape == terminated.shape == truncated.shape == (2,)
    assert len(obs) == len(infos) == 2
    for bad in (np.zeros((2, 0, 14)), np.zeros((1, 2, 14)), np.full((2, 1, 14), np.nan)):
        with pytest.raises(ValueError):
            env.step(bad)
    with pytest.raises(ValueError):
        env.reset(env_idx=[1], env_seeds=[9])
    with pytest.raises(IndexError):
        env.reset(env_idx=[2])
    env.close(False)
    env.close()
    assert [slot.closed for slot in env.envs] == [[False], [False]]


def test_config_keeps_native_camera_and_pipeline_settings(monkeypatch, tmp_path):
    from pathlib import Path

    import yaml

    from robodojo_runtime import VENDORED_SOURCE_ROOT

    root = VENDORED_SOURCE_ROOT
    monkeypatch.setitem(
        sys.modules,
        "env.global_configs",
        SimpleNamespace(
            BENCHMARK="RoboDojo",
            ROOT_DIR=str(root),
            ENV_CONFIG_PATH=str(root / "env_cfg"),
        ),
    )

    def load_yaml(path):
        with Path(path).open() as stream:
            return yaml.safe_load(stream) or {}

    monkeypatch.setitem(sys.modules, "utils.load_file", SimpleNamespace(load_yaml=load_yaml))
    calls = []

    def randomize(cfg):
        calls.append("randomization")
        return cfg

    def process(cfg, *, task_name):
        calls.append(task_name)
        return cfg, None

    monkeypatch.setitem(
        sys.modules,
        "utils.pipeline_utils",
        SimpleNamespace(
            process_config=process,
            process_randomization=randomize,
            resolve_random_task_num_envs=lambda task, count, sim: count,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "task.RoboDojo.task_registry",
        SimpleNamespace(
            task_config_path=lambda directory, name: Path(directory) / f"{name}.yml",
        ),
    )
    cfg = bridge._build_env_cfg(
        SimpleNamespace(
            task="fill_pen_holder",
            env_cfg_type="arx_x5",
            num_envs=1,
            cuda_device=0,
            save_dir=str(tmp_path),
        )
    )
    assert calls == ["randomization", "fill_pen_holder"]
    assert cfg.collect_cfg.save_dir == str(tmp_path)
    assert cfg.collect_cfg.num_envs == cfg.sim.scene.num_envs == 1
    assert cfg.sim.seed == [0]
    assert cfg.camera.default_frequency == 25
    assert cfg.collect_cfg.observation.vision.depth
    assert cfg.collect_cfg.observation.vision.intrinsic_matrix
    assert cfg.collect_cfg.observation.vision.extrinsic_matrix
    for name in ("common", "cam_head", "cam_left_wrist", "cam_right_wrist"):
        assert cfg.camera.annotator[name].distance_to_image_plane_capture.device == "cpu"


def test_seed_checks_and_optional_ee_grippers(native):
    def layout(seed):
        if seed != 2:
            raise ValueError("missing layout")
        return {}

    native.env.seed_manager.get_seed_scene_info = layout
    assert native.check_seeds([2, 1, -1]) == [True, False, False]
    native.random = True
    assert native.check_seeds([0, 999999999, -1, 1000000000]) == [True, True, False, False]
    poses = {f"{arm}_ee_pose": [0, 0, 1, 1, 0, 0, 0] for arm in ("left", "right")}
    native.env.robot_manager.solve_ik = lambda **kw: {"status": "Success", "joint_value": [0] * 6}
    native.apply_action(poses, "ee")
    control = native.events[-1][2]
    assert set(control) == {"left_arm_joint_state", "right_arm_joint_state"}
    with pytest.raises(ValueError, match="finite"):
        native.apply_action({**poses, "left_ee_pose": [float("nan")] * 7}, "ee")


def test_worker_reports_errors_and_closes_on_eof(monkeypatch):
    import multiprocessing
    import threading

    events = []

    class Native:
        def __init__(self, config):
            events.append(config)

        def reset(self, seed):
            raise ValueError("bad seed")

        def close(self, clear_cache):
            events.append(("close", clear_cache))

    monkeypatch.setattr(bridge, "NativeEnv", Native)
    owner, child = multiprocessing.Pipe()
    thread = threading.Thread(target=bridge._worker, args=(child, {"task_name": "pick"}))
    thread.start()
    try:
        assert owner.poll(5) and owner.recv() == (True, None)
        owner.send(("reset", (9,)))
        assert owner.poll(5)
        ok, error = owner.recv()
        assert not ok and "ValueError: bad seed" in error
    finally:
        owner.close()
        thread.join(5)
    assert not thread.is_alive()
    assert events == [{"task_name": "pick"}, ("close", False)]


def test_lean_config_flags_and_observation_payload(native, monkeypatch, tmp_path):
    from pathlib import Path

    import yaml

    from robodojo_runtime import VENDORED_SOURCE_ROOT

    native.task_config = {"include_vision_dict": False}
    obs = native.get_obs()
    assert "vision" not in obs
    assert obs["full_image"].shape == (2, 3, 3)
    assert obs["state"].shape == (14,)

    root = VENDORED_SOURCE_ROOT
    monkeypatch.setitem(
        sys.modules,
        "env.global_configs",
        SimpleNamespace(
            BENCHMARK="RoboDojo",
            ROOT_DIR=str(root),
            ENV_CONFIG_PATH=str(root / "env_cfg"),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "utils.load_file",
        SimpleNamespace(load_yaml=lambda p: yaml.safe_load(Path(p).read_text()) or {}),
    )
    monkeypatch.setitem(
        sys.modules,
        "utils.pipeline_utils",
        SimpleNamespace(
            process_config=lambda cfg, *, task_name: (cfg, None),
            process_randomization=lambda cfg: cfg,
            resolve_random_task_num_envs=lambda task, count, sim: count,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "task.RoboDojo.task_registry",
        SimpleNamespace(
            task_config_path=lambda directory, name: Path(directory) / f"{name}.yml",
        ),
    )
    cfg = bridge._build_env_cfg(
        SimpleNamespace(
            task="fill_pen_holder",
            env_cfg_type="arx_x5",
            num_envs=1,
            cuda_device=0,
            save_dir=str(tmp_path),
            include_depth=False,
            include_camera_calibration=False,
            lazy_planner=True,
        )
    )
    assert not cfg.collect_cfg.observation.vision.depth
    assert not cfg.collect_cfg.observation.vision.intrinsic_matrix
    assert not cfg.collect_cfg.observation.vision.extrinsic_matrix
    assert cfg.robot.lazy_planner is True
    assert cfg.sim.physx.gpu_max_rigid_contact_count == 524288
    assert cfg.sim.physx.gpu_max_soft_body_contacts == 1024
    for name in ("common", "cam_head", "cam_left_wrist", "cam_right_wrist"):
        assert "distance_to_image_plane_capture" not in cfg.camera.annotator[name]
    garment_cfg = bridge._build_env_cfg(
        SimpleNamespace(
            task="fold_clothes",
            env_cfg_type="arx_x5",
            num_envs=1,
            cuda_device=0,
            save_dir=str(tmp_path),
            slim_physx=True,
        )
    )
    assert "physx" not in garment_cfg.sim


def test_vector_env_pipelines_remote_calls_and_reset_and_get_obs(monkeypatch):
    order = []

    class ParallelSlot:
        def __init__(self, cfg, *, wait=True):
            self.idx = len(order)
            order.append(("spawn", wait))
            self.native = object.__new__(bridge.NativeEnv)
            self.native.env, _ = native_scene()
            self.native.task_config = {}
            self.native.action_dims = (6, 6, 1, 1)
            self.native.random = False
            self.native._terminated = self.native._truncated = False
            self.native._last_obs = None
            self._pending = None

        def wait_ready(self):
            order.append(("ready", self.idx))

        def send(self, method, *args):
            order.append(("send", self.idx, method))
            self._pending = getattr(self.native, method)(*args)

        def recv(self):
            order.append(("recv", self.idx))
            return self._pending

        def send_close(self, clear_cache):
            order.append(("send_close", self.idx, clear_cache))

        def finish_close(self, deadline=None):
            del deadline
            order.append(("finish_close", self.idx))

    monkeypatch.setattr(bridge, "_RemoteEnv", ParallelSlot)
    env = bridge.VectorEnv({"task_name": "pick"}, 2, [0, 1])
    assert order[:4] == [("spawn", False), ("spawn", False), ("ready", 0), ("ready", 1)]

    order.clear()
    obs = env.reset_and_get_obs(env_idx=[1], env_seeds=[0, 5])
    assert len(obs) == 2
    assert env.env_seeds == [0, 5]
    assert order == [
        ("send", 0, "get_obs"),
        ("send", 1, "reset_and_get_obs"),
        ("recv", 0),
        ("recv", 1),
    ]

    order.clear()
    env.step(np.zeros((2, 1, 14)))
    assert order == [
        ("send", 0, "step"),
        ("send", 1, "step"),
        ("recv", 0),
        ("recv", 1),
    ]

    order.clear()
    env.close(False)
    assert order == [
        ("send_close", 0, False),
        ("send_close", 1, False),
        ("finish_close", 0),
        ("finish_close", 1),
    ]


def test_vector_env_partial_reset_error_reports_failed_slots(monkeypatch):
    import pickle

    class FlakySlot:
        def __init__(self, cfg, *, wait=True):
            del cfg, wait
            self.native = object.__new__(bridge.NativeEnv)
            self.native.env, _ = native_scene()
            self.native.task_config = {}
            self.native.action_dims = (6, 6, 1, 1)
            self.native.random = False
            self.native._terminated = self.native._truncated = False
            self.native._last_obs = None
            self.fail_next = False
            self._pending = None
            self._error = None

        def wait_ready(self):
            pass

        def send(self, method, *args):
            self._error = None
            if method in ("reset", "reset_and_get_obs") and self.fail_next:
                self.fail_next = False
                self._error = RuntimeError("UnStableError: scene drifted")
                return
            self._pending = getattr(self.native, method)(*args)

        def recv(self):
            if self._error is not None:
                raise self._error
            return self._pending

        def send_close(self, clear_cache):
            del clear_cache

        def finish_close(self, deadline=None):
            del deadline

    monkeypatch.setattr(bridge, "_RemoteEnv", FlakySlot)
    env = bridge.VectorEnv({"task_name": "pick"}, 3, [0, 1, 2])
    env.envs[1].fail_next = True
    with pytest.raises(bridge.PartialResetError) as exc_info:
        env.reset_and_get_obs(env_seeds=[10, 11, 12])
    assert exc_info.value.failed_indices == [1]
    assert "UnStableError" in str(exc_info.value)
    # Slots 0 and 2 succeeded so their seeds updated; slot 1 stayed on old seed.
    assert env.env_seeds == [10, 1, 12]
    restored = pickle.loads(pickle.dumps(exc_info.value))
    assert restored.failed_indices == [1]
    obs = env.reset_and_get_obs(env_idx=[1], env_seeds=[10, 11, 12])
    assert len(obs) == 3
    assert env.env_seeds == [10, 11, 12]
    env.close(False)


def _cohort_native_scene(num_envs: int):
    events = []
    robots = [
        SimpleNamespace(
            type="target",
            arm_name=f"{arm}_arm",
            gripper_name=f"{arm}_ee",
            ee_type="gripper",
            gripper_move={"sign": sign, "mimic": [0, -1, 0]},
            gripper_scale=[0.0, 0.04],
        )
        for arm, sign in (("left", 1), ("right", -1))
    ]

    def _raw(idx):
        return {
            "vision": {
                key: {"color": np.full((2, 3, 3), idx, dtype=np.uint8)}
                for key in ("cam_head", "cam_left_wrist", "cam_right_wrist")
            },
            "state": {
                key: np.full(width, float(idx))
                for key, width in zip(bridge.JOINT_KEYS, (6, 6, 1, 1))
            },
        }

    class Collect:
        def reset(self, seed):
            events.append(("reset", list(seed)))
            self.take_action_cnt = [0] * num_envs
            self.end_flag = [False] * num_envs

    env = Collect()
    env.num_envs = num_envs
    env.step_lim = 4
    env.take_action_cnt = [0] * num_envs
    env.end_flag = [False] * num_envs
    pushed = []

    class ControlMgr:
        def __init__(self):
            self._q = {i: [] for i in range(num_envs)}

        def push(self, ids, seqs):
            pushed.append((list(ids), len(seqs)))
            for i, seq in zip(ids, seqs):
                self._q[i].extend(seq)

        def get_empty(self, ids):
            return [i for i in ids if not self._q[i]]

        def pop(self, ids):
            for i in ids:
                if self._q[i]:
                    self._q[i].pop(0)

    cm = ControlMgr()
    env.robot_manager = SimpleNamespace(
        robot_list=robots,
        process_name=lambda name: name + "_joint_state",
        control_manager=cm,
    )
    env.obs_manager = SimpleNamespace(
        desc_manager=SimpleNamespace(
            get_one_description=lambda: [f"Task {i}" for i in range(num_envs)]
        ),
        get_obs=lambda env_idx_list=None: [_raw(i) for i in (env_idx_list or range(num_envs))],
    )
    env.reward_manager = SimpleNamespace(
        step=lambda ids: events.append(("reward_step", list(ids))),
        get_reward=lambda **kw: [
            1.0 if env.take_action_cnt[i] >= 2 and i == 0 else 0.0 for i in range(num_envs)
        ],
    )
    env.render = lambda: events.append("render")
    env.step = lambda ids: cm.pop(ids)
    env.get_score = lambda: events.append("score")
    return env, events, pushed


def test_native_env_batch_step_and_unstable_cohort(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "src.collect_client.collect_env",
        SimpleNamespace(_expand_control_info=lambda env, ctrl, idx: [ctrl]),
    )
    obj = object.__new__(bridge.NativeEnv)
    obj.env, _events, pushed = _cohort_native_scene(3)
    obj.app = None
    obj.task_config = {"include_vision_dict": False}
    obj.action_dims = (6, 6, 1, 1)
    obj.random = False
    obj.num_envs = 3
    obj._closed = False
    obj._terminated_batch = [False] * 3
    obj._truncated_batch = [False] * 3
    obj._last_obs_batch = [None] * 3

    obs0 = obj.reset_and_get_obs_batch([10, 11, 12])
    assert len(obs0) == 3
    assert [o["instruction"] for o in obs0] == ["Task 0", "Task 1", "Task 2"]

    # Slot 0 succeeds at step 2, stays latched on step 3 while slots 1 & 2 keep stepping.
    obs, rewards, term, trunc, infos = obj.step_batch(np.zeros((3, 3, 14)))
    assert len(obs) == 3
    assert term.tolist() == [True, False, False]
    assert trunc.tolist() == [False, False, False]
    assert [info["executed_steps"] for info in infos] == [2, 3, 3]
    assert pushed[-1][0] == [1, 2]
    assert rewards.tolist() == [1.0, 0.0, 0.0]

    # Unstable cohort slot raises UnStableError (or RuntimeError fallback) on reset_batch.
    def _unstable_reset(seed):
        obj.env.end_flag = [False, True, False]

    obj.env.reset = _unstable_reset
    with pytest.raises(Exception, match="Unstable cohort slots") as exc_info:
        obj.reset_batch([10, 11, 12])
    assert type(exc_info.value).__name__ in ("UnStableError", "RuntimeError")


def test_vector_env_cohort_parallel_and_partial_reset_error(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "src.collect_client.collect_env",
        SimpleNamespace(_expand_control_info=lambda env, ctrl, idx: [ctrl]),
    )
    created = []

    class CohortWorker:
        def __init__(self, cfg, *, wait=True, num_envs=1):
            del wait
            n = num_envs
            created.append((n, cfg["save_dir"]))
            self.native = object.__new__(bridge.NativeEnv)
            self.native.env, _, _ = _cohort_native_scene(n)
            self.native.task_config = {"include_vision_dict": False}
            self.native.action_dims = (6, 6, 1, 1)
            self.native.random = False
            self.native.num_envs = n
            self.native._terminated_batch = [False] * n
            self.native._truncated_batch = [False] * n
            self.native._last_obs_batch = [None] * n
            self.fail_next = False
            self._pending = None
            self._error = None

        def wait_ready(self):
            pass

        def send(self, method, *args):
            self._error = None
            if method in ("reset_batch", "reset_and_get_obs_batch") and self.fail_next:
                self.fail_next = False
                self._error = RuntimeError("UnStableError: cohort drifted")
                return
            self._pending = getattr(self.native, method)(*args)

        def recv(self):
            if self._error is not None:
                raise self._error
            return self._pending

        def send_close(self, clear_cache):
            del clear_cache

        def finish_close(self, deadline=None):
            del deadline

    monkeypatch.setattr(bridge, "_RemoteEnv", CohortWorker)
    env = bridge.VectorEnv({"task_name": "pick", "cohort_size": 4}, 6, [0, 1, 2, 3, 4, 5])
    assert len(env.envs) == 2
    assert [c[0] for c in created] == [4, 2]

    # Partial slice inside cohort 0 is rejected.
    with pytest.raises(ValueError, match="whole cohort"):
        env.reset(env_idx=[0, 1])

    # Cohort 1 fails reset -> PartialResetError reports only cohort 1's global slots [4, 5].
    env.envs[1].fail_next = True
    with pytest.raises(bridge.PartialResetError) as exc_info:
        env.reset_and_get_obs(env_seeds=[10, 11, 12, 13, 14, 15])
    assert exc_info.value.failed_indices == [4, 5]
    assert env.env_seeds == [10, 11, 12, 13, 4, 5]

    # Retry only failed cohort [4, 5].
    obs = env.reset_and_get_obs(env_idx=[4, 5], env_seeds=[10, 11, 12, 13, 24, 25])
    assert len(obs) == 6
    assert env.env_seeds == [10, 11, 12, 13, 24, 25]

    obs, rewards, term, trunc, infos = env.step(np.zeros((6, 2, 14)))
    assert len(obs) == len(infos) == 6
    assert rewards.shape == term.shape == trunc.shape == (6,)
    assert term.tolist() == [True, False, False, False, True, False]
    env.close(False)


def test_slim_physx_caps_scaling():
    c1 = bridge._build_slim_physx_caps(1)
    c8 = bridge._build_slim_physx_caps(8)
    c16 = bridge._build_slim_physx_caps(16)
    assert c1["gpu_max_rigid_contact_count"] == 524288
    assert c8["gpu_max_rigid_contact_count"] == 4194304
    assert c16["gpu_max_rigid_contact_count"] == 8388608
    assert c8["gpu_max_rigid_patch_count"] == 524288
    assert c16["gpu_max_rigid_patch_count"] == 1048576


def test_single_cohort_uses_remote_worker_and_headless_kit_flags(monkeypatch, tmp_path):
    closed_events = []

    class SingleCohortWorker:
        def __init__(self, cfg, *, wait=True, num_envs=1):
            del cfg, wait
            assert num_envs == 4
            self.closed = False

        def wait_ready(self):
            pass

        def send_close(self, clear_cache):
            closed_events.append(("send_close", clear_cache))

        def finish_close(self, deadline=None):
            assert deadline is not None
            closed_events.append(("finish_close", True))

    monkeypatch.setattr(bridge, "_RemoteEnv", SingleCohortWorker)
    vec = bridge.VectorEnv({"task_name": "pick", "cohort_size": 4}, 4, [0, 1, 2, 3])
    assert len(vec.envs) == 1
    vec.close(False)
    assert closed_events == [("send_close", False), ("finish_close", True)]

    captured = {}

    class Launcher:
        @staticmethod
        def add_app_launcher_args(parser):
            pass

        def __init__(self, args):
            captured["kit_args"] = args.kit_args
            self.app = SimpleNamespace(close=lambda: None)

    monkeypatch.setitem(sys.modules, "isaaclab.app", SimpleNamespace(AppLauncher=Launcher))
    monkeypatch.setitem(
        sys.modules,
        "src.collect_client.collect_env",
        SimpleNamespace(create_collect_env=lambda cfg, app: native_scene()[0]),
    )
    monkeypatch.setattr(bridge, "_build_env_cfg", lambda args: None)
    monkeypatch.setenv("ROBODOJO_ASSETS_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("ROBODOJO_SOURCE_ROOT", str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5")
    bridge.NativeEnv({"task_name": "pick"})
    for flag in (
        "--/renderer/multiGpu/enabled=false",
        "--/renderer/multiGpu/autoEnable=false",
        "--/renderer/activeGpu=5",
        "--/app/livestream/enabled=false",
        "--/rtx-transient/resourcemanager/memoryBudget=0.04",
    ):
        assert flag in captured["kit_args"]


def test_cohort_env_in_process_and_remote_contract(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "src.collect_client.collect_env",
        SimpleNamespace(_expand_control_info=lambda env, ctrl, idx: [ctrl]),
    )
    closed = []

    native_cls = bridge.NativeEnv

    def _make_fake_native(cfg, *, num_envs=1):
        del cfg
        native = object.__new__(native_cls)
        native.env, _, _ = _cohort_native_scene(num_envs)
        native.task_config = {"include_vision_dict": False}
        native.action_dims = (6, 6, 1, 1)
        native.random = False
        native.num_envs = num_envs
        native._terminated_batch = [False] * num_envs
        native._truncated_batch = [False] * num_envs
        native._last_obs_batch = [None] * num_envs
        native.check_seeds = lambda seeds: [s >= 0 for s in seeds]
        native.close = lambda clear_cache=True: closed.append(("native", clear_cache))
        return native

    monkeypatch.setattr(bridge, "NativeEnv", _make_fake_native)

    cohort = bridge.CohortEnv({"task_name": "pick"}, num_envs=4, env_seeds=[1, 2, 3, 4])
    obs = cohort.reset_and_get_obs([10, 11, 12, 13])
    assert len(obs) == 4
    assert cohort.env_seeds == [10, 11, 12, 13]
    assert cohort.check_seeds([0, -1]) == [True, False]

    obs, rewards, term, trunc, infos = cohort.step(np.zeros((4, 2, 14)))
    assert len(obs) == len(infos) == 4
    assert rewards.shape == term.shape == trunc.shape == (4,)
    assert term.tolist() == [True, False, False, False]

    with pytest.raises(ValueError, match="Expected 4 seeds"):
        cohort.reset([1, 2])
    with pytest.raises(ValueError, match="actions must have shape"):
        cohort.step(np.zeros((3, 2, 14)))

    cohort.close(False)
    cohort.close(True)  # idempotent
    assert closed == [("native", False)]

    class FakeRemote:
        def __init__(self, cfg, *, wait=True, num_envs=1):
            del wait
            self.native = _make_fake_native(cfg, num_envs=num_envs)

        def call(self, method, *args):
            return getattr(self.native, method)(*args)

        def close(self, clear_cache):
            closed.append(("remote", clear_cache))

    monkeypatch.setattr(bridge, "_RemoteEnv", FakeRemote)
    remote_cohort = bridge.CohortEnv(
        {"task_name": "pick"}, num_envs=2, env_seeds=[5, 6], in_process=False
    )
    assert len(remote_cohort.reset_and_get_obs()) == 2
    remote_cohort.close(True)
    assert closed[-1] == ("remote", True)


def test_build_env_cfg_post_process_overrides_and_cpu_fabric_guard(monkeypatch, tmp_path):
    from pathlib import Path

    import yaml

    from robodojo_runtime import VENDORED_SOURCE_ROOT

    root = VENDORED_SOURCE_ROOT
    monkeypatch.setitem(
        sys.modules,
        "env.global_configs",
        SimpleNamespace(
            BENCHMARK="RoboDojo",
            ROOT_DIR=str(root),
            ENV_CONFIG_PATH=str(root / "env_cfg"),
        ),
    )

    def _load_yaml(path):
        return yaml.safe_load(Path(path).read_text()) or {}

    monkeypatch.setitem(sys.modules, "utils.load_file", SimpleNamespace(load_yaml=_load_yaml))

    def _process_config(cfg, *, task_name):
        if task_name == "play_tic_tac_toe":
            cfg.robot = _load_yaml(
                root / "env_cfg" / "robot" / "dual_x5_and_franka_competition.yml"
            )
            cfg.camera = _load_yaml(root / "env_cfg" / "camera" / "camera_config.yml")
        return cfg, None

    monkeypatch.setitem(
        sys.modules,
        "utils.pipeline_utils",
        SimpleNamespace(
            process_config=_process_config,
            process_randomization=lambda cfg: cfg,
            resolve_random_task_num_envs=lambda task, count, sim: count,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "task.RoboDojo.task_registry",
        SimpleNamespace(
            task_config_path=lambda directory, name: Path(directory) / f"{name}.yml",
        ),
    )

    # lazy_planner and include_depth must survive process_config replacing robot/camera YAMLs.
    ttt_cfg = bridge._build_env_cfg(
        SimpleNamespace(
            task="play_tic_tac_toe",
            env_cfg_type="arx_x5",
            num_envs=1,
            cuda_device=0,
            save_dir=str(tmp_path),
            include_depth=True,
            lazy_planner=True,
            use_fabric=True,
        )
    )
    assert ttt_cfg.robot.lazy_planner is True
    assert "distance_to_image_plane_capture" in ttt_cfg.camera.annotator.cam_head
    assert ttt_cfg.sim.use_fabric is True

    # CPU Fabric must automatically fall back to False on Articulation and Garment tasks.
    for incompatible_task in ("make_toast", "fold_clothes"):
        cfg = bridge._build_env_cfg(
            SimpleNamespace(
                task=incompatible_task,
                env_cfg_type="arx_x5",
                num_envs=1,
                cuda_device=0,
                save_dir=str(tmp_path),
                use_fabric=True,
            )
        )
        assert cfg.sim.use_fabric is False


def test_vector_env_drains_on_send_error_and_isolates_reset_errors(monkeypatch):
    drained = []

    class SendFailSlot(bridge._RemoteEnv):
        def __init__(self, idx, *, fail_send=False, fail_get_obs=False, interrupt=False):
            self.idx = idx
            self.fail_send = fail_send
            self.fail_get_obs = fail_get_obs
            self.interrupt = interrupt
            self._last_method = None

        def send(self, method, *args):
            del args
            self._last_method = method
            if self.fail_send:
                raise BrokenPipeError("worker pipe closed")

        def recv(self):
            drained.append(self.idx)
            if self.interrupt:
                raise KeyboardInterrupt("ctrl-c")
            if self.fail_get_obs and self._last_method == "get_obs":
                raise RuntimeError("camera timeout on active slot")
            return {"state": np.zeros(14)}

    vec = object.__new__(bridge.VectorEnv)
    vec.n_envs = 2
    vec._slices = [(0, 1), (1, 2)]
    vec._use_cohort_api = False
    vec.env_seeds = [0, 1]
    vec.envs = [SendFailSlot(0), SendFailSlot(1, fail_send=True)]

    results, errors = vec._call_many_collect([(0, "reset", (10,)), (1, "reset", (11,))])
    assert drained == [0]
    assert results[0] is not None and results[1] is None
    assert len(errors) == 1 and errors[0][0] == 1 and isinstance(errors[0][1], BrokenPipeError)

    # KeyboardInterrupt must propagate rather than being wrapped into PartialResetError.
    vec.envs = [SendFailSlot(0), SendFailSlot(1, interrupt=True)]
    with pytest.raises(KeyboardInterrupt):
        vec.reset()

    # Non-reset slot failing get_obs must NOT be reported in PartialResetError.failed_indices.
    vec.env_seeds = [0, 1]
    vec.envs = [SendFailSlot(0, fail_get_obs=True), SendFailSlot(1)]
    with pytest.raises(RuntimeError, match="camera timeout") as exc_info:
        vec.reset_and_get_obs(env_idx=[1], env_seeds=[0, 99])
    assert not isinstance(exc_info.value, bridge.PartialResetError)
    assert vec.env_seeds == [0, 99]


def test_cohort_env_close_thread_guard_and_step_batch_latching(monkeypatch):
    import threading

    monkeypatch.setitem(
        sys.modules,
        "src.collect_client.collect_env",
        SimpleNamespace(_expand_control_info=lambda env, ctrl, idx: [ctrl]),
    )
    app_closed = []
    native_obj = object.__new__(bridge.NativeEnv)
    native_obj._closed = False
    native_obj.env = None
    native_obj.app = SimpleNamespace(close=lambda: app_closed.append(True))
    native_obj._stop_replicator = staticmethod(lambda: None)

    cohort = object.__new__(bridge.CohortEnv)
    cohort._in_process = True
    cohort._closed = False
    cohort._backend = native_obj

    errors = []
    thread = threading.Thread(target=lambda: errors.append(_catch_error(cohort.close, False)))
    thread.start()
    thread.join(5)
    assert isinstance(errors[0], RuntimeError)
    assert not cohort._closed
    assert not native_obj._closed
    cohort.close(False)
    assert cohort._closed and native_obj._closed and app_closed == [True]

    # Mid-chunk termination must latch the observation AT the termination step, not after drift.
    obj = object.__new__(bridge.NativeEnv)
    obj.env, _, _ = _cohort_native_scene(2)
    obj.task_config = {"include_vision_dict": False, "max_episode_steps": None}
    obj.action_dims = (6, 6, 1, 1)
    obj.random = False
    obj.num_envs = 2
    obj._closed = False
    obj._terminated_batch = [False, False]
    obj._truncated_batch = [False, False]
    obj._last_obs_batch = [None, None]

    # Make slot 0's observable state equal its current take_action_cnt plus global step count.
    global_steps = [0]
    orig_step = obj.env.step

    def _counting_step(ids):
        global_steps[0] += 1
        return orig_step(ids)

    obj.env.step = _counting_step
    obj.env.obs_manager.get_obs = lambda env_idx_list=None: {
        i: {
            "vision": {"cam_head": {"color": np.full((2, 3, 3), global_steps[0], dtype=np.uint8)}},
            "state": {
                key: np.full(width, float(global_steps[0]))
                for key, width in zip(bridge.JOINT_KEYS, (6, 6, 1, 1))
            },
        }
        for i in (env_idx_list or range(2))
    }

    obs, _rewards, term, _trunc, infos = obj.step_batch(np.zeros((2, 4, 14)))
    assert term.tolist() == [True, False]
    assert [info["executed_steps"] for info in infos] == [2, 4]
    # Slot 0 terminated at global step 2; slot 1 continued to global step 4.
    assert obs[0]["state"][0] == pytest.approx(2.0)
    assert obs[1]["state"][0] == pytest.approx(4.0)

    # Pre-loop limit check respects max_episode_steps < step_lim.
    obj.reset_batch([0, 1])
    obj.task_config["max_episode_steps"] = 2
    obj.env.take_action_cnt = [2, 0]
    _, _, _, trunc2, infos2 = obj.step_batch(np.zeros((2, 1, 14)))
    assert infos2[0]["executed_steps"] == 0 and trunc2[0]
    assert infos2[1]["executed_steps"] == 1 and not trunc2[1]


def _catch_error(fn, *args):
    try:
        fn(*args)
    except Exception as exc:  # noqa: BLE001
        return exc
    return None


def test_random_reset_immune_to_global_seed_kit_args_none_and_worker_disconnect(
    native, monkeypatch, tmp_path
):
    import multiprocessing
    import random
    import threading
    import time

    native.random = True
    seen = []
    for _ in range(3):
        random.seed(0)
        native.reset()
        seen.append(native.env.env_seeds[0])
    assert len(set(seen)) > 1

    # _resolve_physical_gpu falls back to cuda_device when CUDA_VISIBLE_DEVICES is unset.
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert bridge._resolve_physical_gpu(0) is None
    assert bridge._resolve_physical_gpu(3) == 3

    # kit_args=None must not fail with TypeError.
    class Launcher:
        @staticmethod
        def add_app_launcher_args(parser):
            pass

        def __init__(self, args):
            assert "--enable isaacsim.sensors.camera" in args.kit_args
            self.app = SimpleNamespace(close=lambda: None)

    monkeypatch.setitem(sys.modules, "isaaclab.app", SimpleNamespace(AppLauncher=Launcher))
    monkeypatch.setitem(
        sys.modules,
        "src.collect_client.collect_env",
        SimpleNamespace(create_collect_env=lambda cfg, app: native_scene()[0]),
    )
    monkeypatch.setattr(bridge, "_build_env_cfg", lambda args: None)
    monkeypatch.setenv("ROBODOJO_ASSETS_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("ROBODOJO_SOURCE_ROOT", str(tmp_path))
    bridge.NativeEnv({"task_name": "pick", "kit_args": None})

    # _worker must swallow parent disconnect without raising secondary BrokenPipeError.
    worker_errors = []

    class SlowNative:
        def __init__(self, cfg):
            del cfg

        def slow(self):
            time.sleep(0.15)
            return "ok"

        def close(self, clear_cache):
            del clear_cache

    monkeypatch.setattr(bridge, "NativeEnv", SlowNative)
    owner, child = multiprocessing.Pipe()

    def _run():
        try:
            bridge._worker(child, {"task_name": "pick"})
        except BaseException as exc:  # noqa: BLE001
            worker_errors.append(exc)

    thread = threading.Thread(target=_run)
    thread.start()
    assert owner.poll(5) and owner.recv() == (True, None)
    owner.send(("slow", ()))
    time.sleep(0.03)
    owner.close()
    thread.join(5)
    assert not thread.is_alive()
    assert worker_errors == []
