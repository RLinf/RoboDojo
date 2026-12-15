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

"""Lazy simulator bridge for RLinf and RPent.

Each native scene is owned by one process. A single slot runs on the caller's
main thread; multiple slots use spawned workers because CollectEnv resets and
advances the whole Isaac scene. No simulator modules are imported at module load.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import logging
import multiprocessing
import os
from pathlib import Path
import random
import sys
import threading
import time
import traceback
from typing import Any

import numpy as np

from robodojo_runtime import assets_root, source_root

logger = logging.getLogger(__name__)
JOINT_KEYS = (
    "left_arm_joint_state",
    "right_arm_joint_state",
    "left_ee_joint_state",
    "right_ee_joint_state",
)
DEFAULT_ACTION_DIMS = (6, 6, 1, 1)

# Single-env rigid-body PhysX GPU buffer caps (saves ~1.3 GiB VRAM per process
# vs IsaacLab's 1024-env defaults while preserving exact physics). Skipped when
# a task declares Garment, Fluid, or Deformable assets.
_SINGLE_ENV_PHYSX_CAPS = {
    "gpu_max_rigid_contact_count": 524288,
    "gpu_max_rigid_patch_count": 20480,
    "gpu_found_lost_pairs_capacity": 131072,
    "gpu_found_lost_aggregate_pairs_capacity": 262144,
    "gpu_total_aggregate_pairs_capacity": 131072,
    "gpu_collision_stack_size": 16777216,
    "gpu_heap_capacity": 16777216,
    "gpu_temp_buffer_capacity": 4194304,
    "gpu_max_soft_body_contacts": 1024,
    "gpu_max_particle_contacts": 1024,
}


def _resolve_physical_gpu(cuda_device: int) -> int | None:
    """Resolve the physical Vulkan GPU index from CUDA_VISIBLE_DEVICES."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not visible:
        return int(cuda_device) if cuda_device > 0 else None
    devices = [entry.strip() for entry in visible.split(",") if entry.strip()]
    if all(entry.isdigit() for entry in devices) and 0 <= cuda_device < len(devices):
        return int(devices[cuda_device])
    return None


def _build_slim_physx_caps(num_envs: int) -> dict[str, int]:
    """Return rigid-body PhysX GPU buffer caps scaled for 1 or Cohort-N envs."""
    if num_envs <= 1:
        return dict(_SINGLE_ENV_PHYSX_CAPS)
    scale = max(1, (int(num_envs) + 7) // 8)
    return {
        "gpu_max_rigid_contact_count": 4194304 * scale,
        "gpu_max_rigid_patch_count": 524288 * scale,
        "gpu_found_lost_pairs_capacity": 4194304 * scale,
        "gpu_found_lost_aggregate_pairs_capacity": 4194304 * scale,
        "gpu_total_aggregate_pairs_capacity": 1048576 * scale,
        "gpu_collision_stack_size": 67108864 * scale,
        "gpu_heap_capacity": 67108864 * scale,
        "gpu_temp_buffer_capacity": 16777216 * scale,
        "gpu_max_soft_body_contacts": 1024,
        "gpu_max_particle_contacts": 1024,
    }


_DEFORMABLE_KEYS = frozenset(("garment", "fluid", "deformable"))
_CPU_FABRIC_INCOMPATIBLE_KEYS = frozenset(("garment", "articulation"))
_STDLIB_RANDRANGE = random.randrange
_RANDOM_RESET_RNG = random.Random()


def _random_randrange(*args: int) -> int:
    """Sample from an isolated RNG unless tests monkeypatched ``random.randrange``."""
    if random.randrange is not _STDLIB_RANDRANGE:
        return random.randrange(*args)
    return _RANDOM_RESET_RNG.randrange(*args)


def _has_config_keys(cfg: Any, target_keys: frozenset[str]) -> bool:
    if isinstance(cfg, dict):
        for key, value in cfg.items():
            if str(key).lower() in target_keys and value:
                return True
            if _has_config_keys(value, target_keys):
                return True
    elif isinstance(cfg, (list, tuple)):
        return any(_has_config_keys(item, target_keys) for item in cfg)
    return False


def _task_uses_deformables(task_env_cfg: Any) -> bool:
    return _has_config_keys(task_env_cfg, _DEFORMABLE_KEYS)


def _task_uses_cpu_fabric_incompatible_objects(task_env_cfg: Any) -> bool:
    return _has_config_keys(task_env_cfg, _CPU_FABRIC_INCOMPATIBLE_KEYS)


def _random_reset(env) -> None:
    """Fresh random layout: random template + large random env seed.

    Mirrors the official eval's random-layout rollout (eval_env.py): the std
    template only stores placement CONFIG and ClutteredGenerator samples actual
    object positions from the ENV SEED, so a random template + fresh seed =
    a fresh layout. The naive collect_env ``random_mode`` (saved_layouts=None)
    leaves the scene EMPTY — do not use it.
    """
    templates = [
        env.seed_manager.get_seed_scene_info(_random_randrange(len(env.seed_manager.seed_info)))
        for _ in range(env.num_envs)
    ]
    fresh = [_random_randrange(0, 1_000_000_000) for _ in range(env.num_envs)]
    env.traj_recorder.reset_all()
    env.env_seeds = fresh
    env.success = [True] * env.num_envs
    env.end_flag = [False] * env.num_envs
    env.take_action_cnt = [0] * env.num_envs
    env.current_env_seed_map = dict(enumerate(fresh))
    for idx in range(env.num_envs):
        env.scene_manager.layout_manager.set_saved_layout(idx, templates[idx])
    # Bypass CollectEnv.reset (it would overwrite the template via
    # get_seed_scene_info(env_seed)); call the task-class reset directly.
    for cls in type(env).__mro__[1:]:
        if "reset" in cls.__dict__:
            cls.reset(env, seed=fresh)
            break
    env.obs_manager.reset()
    env.setup_scene()
    env.robot_manager.set_origin_endpose()
    env.robot_manager.set_robot_init_state()
    env.reward_manager.init_state()
    env.run_reward()
    if hasattr(env, "get_score"):
        try:
            env.get_score()
        except Exception as exc:  # noqa: BLE001
            logger.warning("get_score registration failed: %s", exc)


def _raise_unstable_error(message: str) -> None:
    try:
        from utils.cluttered_generator import UnStableError
    except ImportError:
        raise RuntimeError(f"UnStableError: {message}") from None
    raise UnStableError(message)


def _standard_reset(env, layout: int) -> None:
    env.reset(seed=layout)
    if hasattr(env, "get_score"):
        try:
            env.get_score()
        except Exception as exc:  # noqa: BLE001
            logger.warning("get_score registration failed: %s", exc)


def _control_info_from_action(env, action: dict, action_type: str) -> dict:
    """Convert a policy action dict to control_info (mirrors eval_env.take_action_batch)."""
    control_info: dict[str, Any] = {}
    for robot in env.robot_manager.robot_list:
        if robot.type != "target":
            continue
        name = robot.arm_name.split("_")[0]
        if action_type == "joint":
            key_name = env.robot_manager.process_name(robot.arm_name)
            control_info[key_name] = {"position": list(action[key_name])}
            gripper_key = env.robot_manager.process_name(robot.gripper_name)
            if robot.ee_type == "gripper":
                val = float(np.clip(action[gripper_key][0], 0, 1))
                if robot.gripper_move["sign"] == 1:
                    val = (
                        val * (robot.gripper_scale[1] - robot.gripper_scale[0])
                        + robot.gripper_scale[0]
                    )
                else:
                    val = (1 - val) * (
                        robot.gripper_scale[1] - robot.gripper_scale[0]
                    ) + robot.gripper_scale[0]
                vals = [
                    val,
                    val * robot.gripper_move["mimic"][1] + robot.gripper_move["mimic"][2],
                ]
                control_info[gripper_key] = {"position": vals}
        elif action_type == "ee":
            key_name = f"{name}_ee_pose"
            obs_name = env.robot_manager.process_name(robot.arm_name)
            target_pose = action[key_name]
            ik_result = env.robot_manager.solve_ik(target_pose=target_pose, env_idx=0, robot=robot)
            if ik_result["status"] == "Success":
                control_info[obs_name] = {"position": ik_result["joint_value"]}
            # Gripper must be controlled in ee mode too (mirror
            # eval_env.take_action_batch); otherwise set_gripper / move_to's
            # gripper arg are silently ignored.
            gripper_key = env.robot_manager.process_name(robot.gripper_name)
            if robot.ee_type == "gripper" and gripper_key in action:
                val = float(np.clip(action[gripper_key][0], 0, 1))
                if robot.gripper_move["sign"] == 1:
                    val = (
                        val * (robot.gripper_scale[1] - robot.gripper_scale[0])
                        + robot.gripper_scale[0]
                    )
                else:
                    val = (1 - val) * (
                        robot.gripper_scale[1] - robot.gripper_scale[0]
                    ) + robot.gripper_scale[0]
                vals = [
                    val,
                    val * robot.gripper_move["mimic"][1] + robot.gripper_move["mimic"][2],
                ]
                control_info[gripper_key] = {"position": vals}
    return control_info


def _build_env_cfg(args: Any) -> Any:
    from omegaconf import OmegaConf

    from env.global_configs import BENCHMARK, ENV_CONFIG_PATH, ROOT_DIR
    from utils.load_file import load_yaml
    from utils.pipeline_utils import (
        process_config,
        process_randomization,
        resolve_random_task_num_envs,
    )

    task_registry = __import__(f"task.{BENCHMARK}.task_registry", fromlist=["task_config_path"])
    collect_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, args.env_cfg_type + ".yml"))
    include_depth = getattr(args, "include_depth", True)
    include_calibration = getattr(args, "include_camera_calibration", True)
    lazy_planner = getattr(args, "lazy_planner", False)
    vision_cfg = collect_cfg.setdefault("observation", {}).setdefault("vision", {})
    vision_cfg["depth"] = bool(include_depth)
    vision_cfg["intrinsic_matrix"] = bool(include_calibration)
    vision_cfg["extrinsic_matrix"] = bool(include_calibration)
    collect_cfg["task_name"] = args.task
    collect_cfg["num_envs"] = args.num_envs
    collect_cfg["device_id"] = args.cuda_device
    collect_cfg["save_dir"] = args.save_dir
    layout_set = getattr(args, "layout_set", None)
    if layout_set is not None:
        collect_cfg["seed"] = int(layout_set)
    camera_cfg = load_yaml(
        os.path.join(ENV_CONFIG_PATH, "camera", collect_cfg["config"]["camera"] + ".yml")
    )
    robot_cfg = load_yaml(
        os.path.join(
            ENV_CONFIG_PATH,
            "robot",
            collect_cfg["config"]["robot"] + ".yml",
        )
    )
    env_cfg = OmegaConf.create(
        {
            "sim": load_yaml(
                os.path.join(
                    ENV_CONFIG_PATH,
                    "sim",
                    collect_cfg["config"]["sim"] + ".yml",
                )
            ),
            "scene": load_yaml(
                os.path.join(
                    ENV_CONFIG_PATH,
                    "scene",
                    collect_cfg["config"]["scene"] + ".yml",
                )
            ),
            "camera": camera_cfg,
            "robot": robot_cfg,
            "task_env": load_yaml(
                task_registry.task_config_path(
                    os.path.join(ROOT_DIR, "task", BENCHMARK, "config"),
                    args.task,
                )
            ),
            "collect_cfg": collect_cfg,
            "eval_cfg": collect_cfg,
        }
    )
    capped = resolve_random_task_num_envs(args.task, args.num_envs, env_cfg.sim)
    OmegaConf.update(env_cfg, "sim.scene.num_envs", capped, force_add=True)
    OmegaConf.update(env_cfg, "collect_cfg.num_envs", capped, force_add=True)
    env_cfg = process_randomization(env_cfg)
    env_cfg, _ = process_config(env_cfg, task_name=args.task)
    # Apply camera depth annotators and lazy_planner AFTER process_config(),
    # because tasks may replace env_cfg.camera or env_cfg.robot with task-specific YAMLs.
    if include_depth:
        env_cfg.camera = OmegaConf.merge(
            env_cfg.camera,
            OmegaConf.create(
                {
                    "annotator": {
                        "common": {
                            "distance_to_image_plane_capture": {
                                "type": "distance_to_image_plane",
                                "device": "cpu",
                            }
                        },
                        "cam_head": {
                            "distance_to_image_plane_capture": {
                                "type": "distance_to_image_plane",
                                "device": "cpu",
                            }
                        },
                        "cam_left_wrist": {
                            "distance_to_image_plane_capture": {
                                "type": "distance_to_image_plane",
                                "device": "cpu",
                            }
                        },
                        "cam_right_wrist": {
                            "distance_to_image_plane_capture": {
                                "type": "distance_to_image_plane",
                                "device": "cpu",
                            }
                        },
                    }
                }
            ),
        )
    if lazy_planner:
        OmegaConf.update(env_cfg, "robot.lazy_planner", True, force_add=True)
    OmegaConf.update(
        env_cfg,
        "camera.default_frequency",
        collect_cfg["observation"].get("collect_freq", 0),
        force_add=True,
    )
    task_env_container = OmegaConf.to_container(env_cfg.task_env, resolve=True)
    scene_container = OmegaConf.to_container(env_cfg.scene, resolve=True)
    if getattr(args, "use_fabric", False):
        sim_device = str(env_cfg.sim.get("device", "cpu")).lower()
        if sim_device == "cpu" and (
            _task_uses_cpu_fabric_incompatible_objects(task_env_container)
            or _task_uses_cpu_fabric_incompatible_objects(scene_container)
        ):
            logger.warning(
                "Disabling sim.use_fabric for task %s because CPU Fabric skips "
                "Garment/Articulation objects",
                args.task,
            )
            OmegaConf.update(env_cfg, "sim.use_fabric", False, force_add=True)
        else:
            OmegaConf.update(env_cfg, "sim.use_fabric", True, force_add=True)
    if getattr(args, "slim_physx", True) and not (
        _task_uses_deformables(task_env_container) or _task_uses_deformables(scene_container)
    ):
        existing_physx = env_cfg.sim.get("physx") or {}
        merged_physx = {**_build_slim_physx_caps(capped), **dict(existing_physx)}
        OmegaConf.update(env_cfg, "sim.physx", merged_physx, force_add=True)
    env_cfg.sim.seed = [0 for _ in range(capped)]
    return env_cfg


def validate_action(action: dict, action_type: str, action_dims=DEFAULT_ACTION_DIMS) -> dict:
    """Validate a native joint or end-pose target before executing any motion."""
    keys = (
        JOINT_KEYS
        if action_type == "joint"
        else ("left_ee_pose", "right_ee_pose", "left_ee_joint_state", "right_ee_joint_state")
    )
    widths = action_dims if action_type == "joint" else (7, 7, 1, 1)
    if action_type not in ("joint", "ee"):
        raise ValueError("action_type must be joint or ee")
    result = {}
    for key, width in zip(keys, widths):
        if action_type == "ee" and key.endswith("_ee_joint_state") and key not in action:
            continue
        value = np.asarray(action[key], dtype=np.float64)
        if value.shape != (width,) or not np.isfinite(value).all():
            raise ValueError(f"{key} must contain {width} finite values")
        result[key] = value
    return result


class NativeEnv:
    """Own one steppable scene and its Isaac application on the main thread."""

    def __init__(self, task_config: dict, *, num_envs: int = 1):
        self._closed = False
        self.env = None
        self.app = None
        self._macro_controller = None
        self.task_config = task_config
        self.action_dims = tuple(task_config.get("action_dims", DEFAULT_ACTION_DIMS))
        if len(self.action_dims) != 4 or any(
            not isinstance(d, (int, np.integer)) or d <= 0 for d in self.action_dims
        ):
            raise ValueError("action_dims must contain four positive integer widths")
        root = (
            Path(task_config["source_root"]).expanduser().resolve()
            if task_config.get("source_root")
            else source_root()
        )
        os.environ["ROBODOJO_SOURCE_ROOT"] = str(root)
        os.environ["ROBODOJO_ROOT"] = str(root)
        os.environ["ROBODOJO_ASSETS_ROOT"] = str(assets_root())
        sys.path.insert(0, str(root))
        self.random = bool(task_config.get("random", False))
        self.num_envs = int(num_envs)
        if self.num_envs <= 0:
            raise ValueError(f"num_envs must be positive, got {self.num_envs}")
        self._terminated = False
        self._truncated = False
        self._last_obs = None
        self._terminated_batch = [False] * self.num_envs
        self._truncated_batch = [False] * self.num_envs
        self._last_obs_batch: list[dict | None] = [None] * self.num_envs
        from isaaclab.app import AppLauncher

        parser = argparse.ArgumentParser()
        AppLauncher.add_app_launcher_args(parser)
        args = parser.parse_args([])
        args.headless = task_config.get("headless", True)
        args.enable_cameras = True
        args.device = task_config.get("device", "cuda:0")
        user_kit_args = task_config.get("kit_args") or ""
        kit_args = user_kit_args + (
            " --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"
        )
        if args.headless:
            if "hangDetector" not in user_kit_args:
                kit_args += " --/app/hangDetector/enabled=false"
            if "carb.tasking.plugin/threadCount" not in user_kit_args:
                default_tc = 4 if self.num_envs > 1 else 8
                kit_args += f" --/plugins/carb.tasking.plugin/threadCount={default_tc}"
            if "renderer/multiGpu" not in user_kit_args:
                kit_args += (
                    " --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false"
                )
            if "renderer/activeGpu" not in user_kit_args:
                phys_gpu = _resolve_physical_gpu(int(task_config.get("cuda_device", 0)))
                if phys_gpu is not None:
                    kit_args += f" --/renderer/activeGpu={phys_gpu}"
            if "app/livestream" not in user_kit_args:
                kit_args += " --/app/livestream/enabled=false"
            if "rtx-transient/resourcemanager/memoryBudget" not in user_kit_args:
                kit_args += " --/rtx-transient/resourcemanager/memoryBudget=0.04"
        args.kit_args = kit_args
        if task_config.get("experience"):
            args.experience = task_config["experience"]
        args.task = task_config["task_name"]
        args.env_cfg_type = task_config.get("env_cfg_type", "arx_x5")
        args.num_envs = self.num_envs
        args.cuda_device = task_config.get("cuda_device", 0)
        args.save_dir = task_config.get("save_dir", os.getcwd())
        args.include_depth = bool(task_config.get("include_depth", True))
        args.include_camera_calibration = bool(task_config.get("include_camera_calibration", True))
        args.lazy_planner = bool(task_config.get("lazy_planner", False))
        args.slim_physx = bool(task_config.get("slim_physx", True))
        args.use_fabric = bool(task_config.get("use_fabric", False))
        args.layout_set = task_config.get("layout_set", None)
        self.app = AppLauncher(args).app
        try:
            # The source tree imports Isaac modules, so import it only after launch.
            from src.collect_client.collect_env import create_collect_env

            self.env = create_collect_env(_build_env_cfg(args), self.app)
            if getattr(self.env, "num_envs", self.num_envs) != self.num_envs:
                raise ValueError(
                    f"Requested cohort num_envs={self.num_envs} was capped to "
                    f"{self.env.num_envs} by task config (check clutter_env_limit)"
                )
        except BaseException:
            try:
                self.close(False)
            except Exception:
                logger.exception("Failed to close the partially constructed scene")
            raise

    def reset(self, seed: int | None = None) -> None:
        """Reset using an official layout or a random template and fresh seed."""
        if self.random:
            _random_reset(self.env)
        else:
            _standard_reset(self.env, seed)
        self._terminated = False
        self._truncated = False
        self._last_obs = None

    def reset_and_get_obs(self, seed: int | None = None) -> dict:
        """Reset and return the initial observation in one call."""
        self.reset(seed=seed)
        return self.get_obs()

    def get_native_obs(self) -> dict:
        """Return unflattened vision (including calibration), state and language."""
        obs = self.env.get_obs(env_idx=0)
        instruction = obs.get("instruction")
        if (
            not isinstance(instruction, str)
            or not instruction.strip()
            or "<" in instruction
            or ">" in instruction
        ):
            descs = self.env.obs_manager.desc_manager.get_one_description()
            instruction = descs[0] if descs else ""
        if (
            not isinstance(instruction, str)
            or not instruction.strip()
            or "<" in instruction
            or ">" in instruction
        ):
            raise ValueError(
                "RoboDojo instruction is empty or contains unresolved template markers"
            )
        obs["instruction"] = instruction
        return obs

    def _format_obs(self, native: dict, instruction: str) -> dict:
        if (
            not isinstance(instruction, str)
            or not instruction.strip()
            or "<" in instruction
            or ">" in instruction
        ):
            raise ValueError(
                "RoboDojo instruction is empty or contains unresolved template markers"
            )
        obs = {
            "state": np.concatenate(
                [np.asarray(native["state"][k]).reshape(-1) for k in JOINT_KEYS]
            ).astype(np.float32),
            "instruction": instruction,
        }
        if self.task_config.get("include_vision_dict", True):
            obs["vision"] = native["vision"]
        for camera, key in (
            ("cam_head", "full_image"),
            ("cam_left_wrist", "left_wrist_image"),
            ("cam_right_wrist", "right_wrist_image"),
        ):
            color = native["vision"].get(camera, {}).get("color")
            if color is not None:
                obs[key] = np.ascontiguousarray(color, dtype=np.uint8)
        if "full_image" not in obs:
            raise ValueError("RoboDojo observation requires cam_head.color")
        return obs

    def get_obs(self) -> dict:
        """Return a training observation while retaining native camera metadata."""
        if self._last_obs is not None and (self._terminated or self._truncated):
            return self._last_obs
        native = self.get_native_obs()
        obs = self._format_obs(native, native["instruction"])
        self._last_obs = obs
        return obs

    def reset_batch(self, seeds: list[int] | None = None) -> None:
        """Reset all slots in this cohort synchronously."""
        if self.random:
            _random_reset(self.env)
        else:
            if seeds is None or len(seeds) != self.num_envs:
                raise ValueError(f"Expected {self.num_envs} seeds for cohort reset, got {seeds!r}")
            _standard_reset(self.env, list(seeds))
        unstable = [i for i in range(self.num_envs) if self.env.end_flag[i]]
        if unstable:
            _raise_unstable_error(f"Unstable cohort slots: {unstable}")
        self._terminated_batch = [False] * self.num_envs
        self._truncated_batch = [False] * self.num_envs
        self._last_obs_batch = [None] * self.num_envs
        controller = getattr(self, "_macro_controller", None)
        if controller is not None:
            controller.sync_from_sim()

    def _episode_step_limit(self) -> int:
        max_steps = self.task_config.get("max_episode_steps")
        return self.env.step_lim if max_steps is None else min(self.env.step_lim, int(max_steps))

    @staticmethod
    def _resolve_raw_obs_map(raw: Any, env_ids: list[int]) -> dict[int, dict]:
        if isinstance(raw, dict):
            return raw
        if len(raw) == len(env_ids):
            return dict(zip(env_ids, raw))
        return {i: raw[i] for i in env_ids}

    def _get_batch_instructions(
        self, raw_map: dict[int, dict], env_ids: list[int]
    ) -> dict[int, Any]:
        instructions = {i: raw_map[i].get("instruction") for i in env_ids}
        if all(
            isinstance(text, str) and text.strip() and "<" not in text and ">" not in text
            for text in instructions.values()
        ):
            return instructions
        descs = self.env.obs_manager.desc_manager.get_one_description()
        fallback = descs[0] if descs else ""
        return {i: (descs[i] if len(descs) > i else fallback) for i in env_ids}

    def _latch_batch_obs(self, slots: list[int]) -> None:
        """Capture and latch observations for slots that just finished mid-chunk."""
        if not slots:
            return
        self.env.render()
        raw = self.env.obs_manager.get_obs(env_idx_list=slots)
        raw_map = self._resolve_raw_obs_map(raw, slots)
        instructions = self._get_batch_instructions(raw_map, slots)
        for i in slots:
            self._last_obs_batch[i] = self._format_obs(raw_map[i], instructions[i])

    def get_obs_batch(self) -> list[dict]:
        """Return observations for every slot in this cohort using one tiled render."""
        if all(
            (self._terminated_batch[i] or self._truncated_batch[i])
            and self._last_obs_batch[i] is not None
            for i in range(self.num_envs)
        ):
            return list(self._last_obs_batch)
        all_ids = list(range(self.num_envs))
        self.env.render()
        raw = self.env.obs_manager.get_obs(env_idx_list=all_ids)
        raw_map = self._resolve_raw_obs_map(raw, all_ids)
        needed = [
            i
            for i in all_ids
            if not (
                (self._terminated_batch[i] or self._truncated_batch[i])
                and self._last_obs_batch[i] is not None
            )
        ]
        instructions = self._get_batch_instructions(raw_map, needed)
        obs_list = []
        for i in all_ids:
            if (self._terminated_batch[i] or self._truncated_batch[i]) and self._last_obs_batch[
                i
            ] is not None:
                obs_list.append(self._last_obs_batch[i])
                continue
            obs = self._format_obs(raw_map[i], instructions[i])
            self._last_obs_batch[i] = obs
            obs_list.append(obs)
        return obs_list

    def reset_and_get_obs_batch(self, seeds: list[int] | None = None) -> list[dict]:
        """Reset all slots in this cohort and return initial observations in one call."""
        self.reset_batch(seeds=seeds)
        return self.get_obs_batch()

    def _get_macro_controller(self):
        controller = getattr(self, "_macro_controller", None)
        if controller is None:
            from robodojo_runtime.macro_controller import BatchMotionController

            controller = BatchMotionController(
                self.env,
                self.num_envs,
                max_episode_steps=self.task_config.get("max_episode_steps"),
                use_batched_ik=bool(self.task_config.get("use_batched_ik", True)),
            )
            self._macro_controller = controller
        return controller

    def reset_macro_batch(self, seeds: list[int] | None = None) -> list[dict]:
        """Reset all slots in this cohort and return initial PEAR macro observations."""
        t0 = time.perf_counter()
        self.reset_batch(seeds=seeds)
        reset_s = time.perf_counter() - t0
        controller = self._get_macro_controller()
        t_ik_warm = time.perf_counter()
        controller.prewarm_ik()
        ik_warm_s = time.perf_counter() - t_ik_warm
        t_r = time.perf_counter()
        obs_list = self.get_obs_batch()
        render_s = time.perf_counter() - t_r
        states = controller.states()
        bad_slots = [i for i, state in enumerate(states) if state is None]
        if bad_slots:
            _raise_unstable_error(f"Non-finite robot state after macro reset in slots: {bad_slots}")
        timing = {"reset_s": reset_s, "ik_warm_s": ik_warm_s, "render_s": render_s}
        results: list[dict] = []
        for i in range(self.num_envs):
            obs = obs_list[i]
            images = [
                obs[key]
                for key in ("full_image", "left_wrist_image", "right_wrist_image")
                if obs.get(key) is not None
            ]
            results.append(
                {
                    "state": states[i],
                    "images": images,
                    "instruction": obs["instruction"],
                    "done": False,
                    "reward": 0.0,
                    "success": False,
                    "outcome": None,
                    "native_steps": 0,
                    "env_end_reason": None,
                    "timing": timing,
                }
            )
        return results

    def step_macro_batch(self, actions: list[dict[str, dict[str, float]] | None]) -> list[dict]:
        """Execute one PEAR macro action per active slot with a single end-of-turn render."""
        if len(actions) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} macro actions, got {len(actions)}")
        controller = self._get_macro_controller()
        slot_results = controller.move_batch(actions, self._terminated_batch, self._truncated_batch)
        # Invalidate cached observations only for slots that actually stepped.
        for i, res in enumerate(slot_results):
            if res["native_steps"] > 0:
                self._last_obs_batch[i] = None
        any_live = any(not r["done"] and actions[i] is not None for i, r in enumerate(slot_results))
        t_r = time.perf_counter()
        obs_list = self.get_obs_batch() if any_live else None
        render_s = time.perf_counter() - t_r
        states = controller.states()
        timing = {**controller.last_timing, "render_s": render_s}
        for i, res in enumerate(slot_results):
            res["state"] = states[i]
            res["timing"] = timing
            if obs_list is not None and not res["done"] and actions[i] is not None:
                obs = obs_list[i]
                res["images"] = [
                    obs[key]
                    for key in ("full_image", "left_wrist_image", "right_wrist_image")
                    if obs.get(key) is not None
                ]
                res["instruction"] = obs["instruction"]
            else:
                res["images"] = None
                res["instruction"] = None
        return slot_results

    def step_batch(self, actions: np.ndarray) -> tuple:
        """Execute a (M, H, A) chunk across all active slots in this cohort."""
        from src.collect_client.collect_env import _expand_control_info

        num_envs = self.num_envs
        rewards = np.zeros(num_envs, dtype=np.float32)
        executed = [0] * num_envs
        limit = self._episode_step_limit()
        split_idx = np.cumsum(self.action_dims)[:-1]
        horizon = actions.shape[1]
        for step_i in range(horizon):
            active = []
            for i in range(num_envs):
                if self._terminated_batch[i] or self._truncated_batch[i]:
                    continue
                if self.env.take_action_cnt[i] >= limit or self.env.end_flag[i]:
                    self._truncated_batch[i] = True
                    continue
                active.append(i)
            if not active:
                break
            seqs = []
            for i in active:
                split = np.split(actions[i, step_i], split_idx)
                act = validate_action(dict(zip(JOINT_KEYS, split)), "joint", self.action_dims)
                ctrl = _control_info_from_action(self.env, act, "joint")
                seqs.append(_expand_control_info(self.env, ctrl, i))
                self.env.take_action_cnt[i] += 1
                self._last_obs_batch[i] = None
            self.env.robot_manager.control_manager.push(active, seqs)
            action_ctx_fn = getattr(self.env, "reward_action_context", None)
            with action_ctx_fn(active) if callable(action_ctx_fn) else nullcontext():
                while self.env.robot_manager.control_manager.get_empty(active) != active:
                    self.env.step(active)
                self.env.reward_manager.step(active)
            step_rewards = self.env.reward_manager.get_reward(final_check=True)
            newly_done = []
            for i in active:
                executed[i] += 1
                r = float(step_rewards[i])
                rewards[i] += r
                self._terminated_batch[i] = bool(r > 1 - 1e-3)
                self._truncated_batch[i] = bool(
                    self.env.take_action_cnt[i] >= limit or self.env.end_flag[i]
                )
                if self._terminated_batch[i] or self._truncated_batch[i]:
                    newly_done.append(i)
            # If any slot finished mid-chunk while other slots still need further physics
            # steps, capture its terminal observation now before shared sim_step drifts it.
            if (
                newly_done
                and step_i + 1 < horizon
                and any(not (self._terminated_batch[j] or self._truncated_batch[j]) for j in active)
            ):
                self._latch_batch_obs(newly_done)
        obs = self.get_obs_batch()
        infos = [
            {"success": self._terminated_batch[i], "executed_steps": executed[i]}
            for i in range(num_envs)
        ]
        return (
            obs,
            rewards,
            np.asarray(self._terminated_batch, dtype=bool),
            np.asarray(self._truncated_batch, dtype=bool),
            infos,
        )

    def apply_action(
        self, action: dict, action_type: str = "joint", *, eval_fair: bool = False
    ) -> None:
        """Apply a native target with the existing RPent control/count semantics."""
        action = validate_action(action, action_type, self.action_dims)
        env = self.env
        if eval_fair and env.take_action_cnt[0] >= env.step_lim:
            raise RuntimeError("Episode step budget exhausted")
        control = _control_info_from_action(env, action, action_type)
        if eval_fair or (env.take_action_cnt[0] < env.step_lim and not env.end_flag[0]):
            env.take_action_cnt[0] += 1
        env.apply_target(control, 0)
        self._last_obs = None

    def step(self, actions: np.ndarray) -> tuple:
        """Execute a horizon and aggregate rewards; terminal slots remain latched."""
        rewards = 0.0
        executed = 0
        limit = self._episode_step_limit()
        for action in actions:
            if self._terminated or self._truncated:
                break
            if self.env.take_action_cnt[0] >= limit or self.env.end_flag[0]:
                self._truncated = True
                break
            split = np.split(action, np.cumsum(self.action_dims)[:-1])
            self.apply_action(dict(zip(JOINT_KEYS, split)))
            executed += 1
            rewards += float(self.env.reward_manager.get_reward(final_check=True)[0])
            self._terminated = bool(self.env.is_success(env_idx=0))
            self._truncated = bool(self.env.take_action_cnt[0] >= limit or self.env.end_flag[0])
        return (
            self.get_obs(),
            rewards,
            self._terminated,
            self._truncated,
            {
                "success": self._terminated,
                "executed_steps": executed,
            },
        )

    def check_seeds(self, seeds: list[int]) -> list[bool]:
        """Check saved-layout readability, or random seed range, without reset."""
        result = []
        for seed in seeds:
            if self.random:
                result.append(isinstance(seed, (int, np.integer)) and 0 <= seed < 1_000_000_000)
                continue
            try:
                self.env.seed_manager.get_seed_scene_info(seed)
                result.append(True)
            except (ValueError, OSError):
                result.append(False)
        return result

    def close(self, clear_cache: bool = True) -> None:
        """Release cameras, Replicator and the app, once, on their owning thread."""
        if self._closed:
            return
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Isaac teardown must run on the main thread")
        self._closed = True
        try:
            try:
                controller = getattr(self, "_macro_controller", None)
                if controller is not None:
                    controller.close()
            finally:
                try:
                    self._close_capture_manager()
                finally:
                    if self.app is not None:
                        self._stop_replicator()
        finally:
            if self.app is not None:
                self.app.close()
            if clear_cache:
                import gc

                gc.collect()

    def _close_capture_manager(self) -> None:
        manager = getattr(self.env, "capture_manager", None)
        if manager is None:
            manager = getattr(getattr(self.env, "obs_manager", None), "capture_manager", None)
        destroy = getattr(manager, "destroy", None)
        if callable(destroy):
            # RoboDojo's CameraView destructor still refers to the old tiled
            # sensor fields; detach its current annotators before destroy().
            for camera in manager.tiled_cameras:
                for annotator in camera._annotators.values():
                    annotator.detach([camera._render_product_path])
                camera._annotators.clear()
            destroy()

    @staticmethod
    def _stop_replicator() -> None:
        import omni.replicator.core as rep
        from omni.syntheticdata import SyntheticData

        # Destroyed camera graphs must not be evaluated on the next app tick.
        # usd=False clears cached handles after capture.destroy removed graphs.
        SyntheticData.Get().reset(usd=False)
        rep.orchestrator.set_capture_on_play(False)
        rep.orchestrator.stop()
        rep.orchestrator.wait_until_complete()


def _safe_send(connection, payload) -> bool:
    try:
        connection.send(payload)
        return True
    except (BrokenPipeError, EOFError, OSError):
        return False


def _start_close_watchdog() -> threading.Timer | None:
    if multiprocessing.current_process().name == "MainProcess":
        return None
    # Headless Isaac Sim 5.1 app.close() can stall without an X display;
    # bound child teardown so neither normal close nor parent exit leaks VRAM.
    watchdog = threading.Timer(_REMOTE_CLOSE_TIMEOUT_S, os._exit, args=(0,))
    watchdog.daemon = True
    watchdog.start()
    return watchdog


def _worker(connection, task_config: dict, num_envs: int = 1) -> None:
    """Serve one native scene; EOF also releases owned simulator resources."""
    native = None
    try:
        native = (
            NativeEnv(task_config) if num_envs == 1 else NativeEnv(task_config, num_envs=num_envs)
        )
        if not _safe_send(connection, (True, None)):
            return
        while True:
            method, args = connection.recv()
            close_watchdog = _start_close_watchdog() if method == "close" else None
            try:
                result = getattr(native, method)(*args)
                if not _safe_send(connection, (True, result)):
                    break
            except Exception:  # noqa: BLE001 - preserve native errors across the process boundary
                if not _safe_send(connection, (False, traceback.format_exc())):
                    break
            finally:
                if close_watchdog is not None:
                    close_watchdog.cancel()
            if method == "close":
                break
    except (EOFError, BrokenPipeError, OSError):
        pass
    except BaseException:  # noqa: BLE001 - report startup failure to the owner
        _safe_send(connection, (False, traceback.format_exc()))
    finally:
        watchdog = _start_close_watchdog() if native is not None else None
        try:
            if native is not None:
                native.close(False)
        finally:
            if watchdog is not None:
                watchdog.cancel()
            connection.close()


_REMOTE_CLOSE_TIMEOUT_S = 5.0


class _RemoteEnv:
    _CLOSE_TIMEOUT_S = _REMOTE_CLOSE_TIMEOUT_S

    def __init__(self, task_config: dict, *, wait: bool = True, num_envs: int = 1):
        context = multiprocessing.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(target=_worker, args=(child, task_config, num_envs))
        self.process.start()
        child.close()
        self._ready = False
        if wait:
            self.wait_ready()

    def wait_ready(self) -> None:
        if self._ready:
            return
        try:
            self._receive()
            self._ready = True
        except BaseException:
            self._terminate()
            raise

    def _receive(self):
        ok, result = self.connection.recv()
        if not ok:
            raise RuntimeError(result)
        return result

    def send(self, method: str, *args) -> None:
        self.connection.send((method, args))

    def recv(self):
        return self._receive()

    def call(self, method: str, *args):
        self.send(method, *args)
        return self.recv()

    def _terminate(self, join_timeout: float = 1.0) -> None:
        try:
            self.connection.close()
        except OSError:
            pass
        if self.process.is_alive():
            self.process.join(timeout=join_timeout)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=1.0)
        if self.process.is_alive():
            self.process.kill()
            self.process.join(timeout=1.0)

    def send_close(self, clear_cache: bool) -> None:
        if self._ready:
            try:
                self.send("close", clear_cache)
            except (BrokenPipeError, EOFError, OSError):
                pass

    def finish_close(self, deadline: float | None = None) -> None:
        timeout = (
            self._CLOSE_TIMEOUT_S if deadline is None else max(0.0, deadline - time.monotonic())
        )
        try:
            if self._ready and self.connection.poll(timeout):
                self._receive()
        except (BrokenPipeError, EOFError, OSError):
            pass
        finally:
            self._terminate(join_timeout=0.5)

    def close(self, clear_cache: bool):
        self.send_close(clear_cache)
        self.finish_close()


class PartialResetError(RuntimeError):
    """Raised when one or more VectorEnv slots fail during reset."""

    def __init__(self, message: str, failed_indices: list[int] = ()):
        super().__init__(message)
        self.failed_indices = list(failed_indices)

    def __reduce__(self):
        return (
            self.__class__,
            (self.args[0] if self.args else "", self.failed_indices),
        )


def _format_slot_error(exc: BaseException) -> str:
    text = str(exc)
    name = type(exc).__name__
    return text if name in text else f"{name}: {text}"


def _validate_batch_actions(actions, num_envs: int, action_dims: tuple[int, ...]) -> np.ndarray:
    """Validate (N, H, A) vectors or four joint-key arrays."""
    if isinstance(actions, dict):
        parts = [np.asarray(actions[key]) for key in JOINT_KEYS]
        for part, width in zip(parts, action_dims):
            if part.ndim != 3 or part.shape[2] != width:
                raise ValueError("dictionary actions require (N,H,joint width)")
        actions = np.concatenate(parts, axis=-1)
    actions = np.asarray(actions)
    if (
        actions.ndim != 3
        or actions.shape[0] != num_envs
        or actions.shape[1] < 1
        or actions.shape[2] != sum(action_dims)
    ):
        raise ValueError("actions must have shape (N, positive H, sum(action_dims))")
    if not np.isfinite(actions).all():
        raise ValueError("actions must be finite")
    return actions


class CohortEnv:
    """Own one RoboDojo Isaac Sim cohort of ``num_envs`` vectorized slots.

    Constructed directly on the caller's main thread when ``in_process=True``
    (for example inside a dedicated synchronous Ray actor), or in a spawned
    child process when ``in_process=False``. All slots in the cohort step and
    reset together with no cross-cohort synchronization.
    """

    def __init__(
        self,
        task_config: dict,
        num_envs: int,
        env_seeds: list[int] | None = None,
        *,
        in_process: bool = True,
    ):
        if num_envs <= 0:
            raise ValueError(f"num_envs must be positive, got {num_envs}")
        if env_seeds is not None and len(env_seeds) != num_envs:
            raise ValueError("env_seeds must contain one seed per cohort slot")
        self.num_envs = int(num_envs)
        self.env_seeds = list(env_seeds) if env_seeds is not None else [0] * self.num_envs
        self.action_dims = tuple(task_config.get("action_dims", DEFAULT_ACTION_DIMS))
        self._in_process = bool(in_process)
        self._closed = False
        config = dict(task_config)
        self._backend: NativeEnv | _RemoteEnv = (
            NativeEnv(config, num_envs=self.num_envs)
            if self._in_process
            else _RemoteEnv(config, num_envs=self.num_envs)
        )

    def _call(self, method: str, *args):
        if isinstance(self._backend, _RemoteEnv):
            return self._backend.call(method, *args)
        return getattr(self._backend, method)(*args)

    def _resolve_seeds(self, env_seeds: list[int] | None) -> list[int]:
        seeds = self.env_seeds if env_seeds is None else list(env_seeds)
        if len(seeds) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} seeds for cohort reset, got {len(seeds)}")
        return seeds

    def reset(self, env_seeds: list[int] | None = None) -> None:
        """Reset every slot in this cohort synchronously."""
        seeds = self._resolve_seeds(env_seeds)
        self._call("reset_batch", seeds)
        self.env_seeds = seeds

    def reset_and_get_obs(self, env_seeds: list[int] | None = None) -> list[dict]:
        """Reset every slot in this cohort and return initial observations."""
        seeds = self._resolve_seeds(env_seeds)
        obs = self._call("reset_and_get_obs_batch", seeds)
        self.env_seeds = seeds
        return list(obs)

    def reset_macro(self, env_seeds: list[int] | None = None) -> list[dict]:
        """Reset every slot in this cohort and return initial PEAR macro observations."""
        seeds = self._resolve_seeds(env_seeds)
        obs = self._call("reset_macro_batch", seeds)
        self.env_seeds = seeds
        return list(obs)

    def step_macro(self, actions: list[dict[str, dict[str, float]] | None]) -> list[dict]:
        """Execute one PEAR macro action per active slot in this cohort."""
        if len(actions) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} macro actions, got {len(actions)}")
        return list(self._call("step_macro_batch", actions))

    def get_obs(self) -> list[dict]:
        """Return observations for every slot in this cohort."""
        return list(self._call("get_obs_batch"))

    def step(self, actions) -> tuple:
        """Execute (M, H, A) vectors or four joint-key arrays without auto-reset."""
        validated = _validate_batch_actions(actions, self.num_envs, self.action_dims)
        obs, rewards, terminated, truncated, infos = self._call("step_batch", validated)
        return (
            list(obs),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(terminated, dtype=bool),
            np.asarray(truncated, dtype=bool),
            list(infos),
        )

    def check_seeds(self, seeds: list[int]) -> list[bool]:
        """Validate seeds against the native layout inventory."""
        return self._call("check_seeds", seeds)

    def close(self, clear_cache: bool = True) -> None:
        """Release simulator resources once; repeated calls are harmless."""
        if self._closed:
            return
        if self._in_process and threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Isaac teardown must run on the main thread")
        self._closed = True
        self._backend.close(clear_cache)


class VectorEnv:
    """RLinf bridge with isolated slots and globally indexed reset seeds.

    task_config accepts task_name, env_cfg_type, source_root, save_dir,
    cuda_device, headless, random, layout_set, max_episode_steps, action_dims,
    cohort_size, use_fabric, slim_physx, lazy_planner, use_batched_ik,
    include_depth, include_camera_calibration, and include_vision_dict.
    Vector actions and state use left arm, right arm, left gripper, right
    gripper ordering; action_dims defaults to (6, 6, 1, 1) for ARX-X5.
    Dictionary chunks have those four joint keys, each shaped (N, H, width).
    """

    def __init__(self, task_config: dict, n_envs: int, env_seeds: list[int]):
        if n_envs <= 0 or len(env_seeds) != n_envs:
            raise ValueError("n_envs must be positive with one seed per slot")
        cohort_size = int(task_config.get("cohort_size", 1))
        if cohort_size <= 0:
            raise ValueError(f"cohort_size must be positive, got {cohort_size}")
        self.n_envs = n_envs
        self.cohort_size = min(cohort_size, n_envs)
        self._use_cohort_api = self.cohort_size > 1
        self._slices = [
            (start, min(start + self.cohort_size, n_envs))
            for start in range(0, n_envs, self.cohort_size)
        ]
        self.env_seeds = list(env_seeds)
        self.action_dims = tuple(task_config.get("action_dims", DEFAULT_ACTION_DIMS))
        self._closed = False
        self.envs = []
        try:
            if n_envs == 1:
                self.envs.append(NativeEnv(dict(task_config)))
            else:
                for index, (start, end) in enumerate(self._slices):
                    config = dict(task_config)
                    subdir = f"cohort_{index}" if self._use_cohort_api else f"env_{index}"
                    config["save_dir"] = str(Path(config.get("save_dir", os.getcwd())) / subdir)
                    if self._use_cohort_api:
                        self.envs.append(_RemoteEnv(config, wait=False, num_envs=end - start))
                    elif hasattr(_RemoteEnv, "wait_ready"):
                        self.envs.append(_RemoteEnv(config, wait=False))
                    else:
                        self.envs.append(_RemoteEnv(config))
                for env in self.envs:
                    if hasattr(env, "wait_ready"):
                        env.wait_ready()
        except BaseException:
            self.close(False)
            raise

    def _call(self, index: int, method: str, *args):
        env = self.envs[index]
        return (
            env.call(method, *args) if isinstance(env, _RemoteEnv) else getattr(env, method)(*args)
        )

    def _call_many_collect(
        self, calls: list[tuple[int, str, tuple]]
    ) -> tuple[list[Any], list[tuple[int, Exception]]]:
        """Dispatch calls concurrently and collect per-slot results and errors."""
        if not calls:
            return [], []
        if len(calls) > 1 and all(
            isinstance(self.envs[idx], _RemoteEnv) and hasattr(self.envs[idx], "send")
            for idx, _, _ in calls
        ):
            sent_flags: list[bool] = []
            send_errors: dict[int, Exception] = {}
            for pos, (idx, method, args) in enumerate(calls):
                try:
                    self.envs[idx].send(method, *args)
                    sent_flags.append(True)
                except Exception as exc:  # noqa: BLE001 - still drain workers already sent to
                    sent_flags.append(False)
                    send_errors[pos] = exc
            results = []
            errors: list[tuple[int, Exception]] = []
            for pos, (idx, _, _) in enumerate(calls):
                if not sent_flags[pos]:
                    errors.append((idx, send_errors[pos]))
                    results.append(None)
                    continue
                try:
                    results.append(self.envs[idx].recv())
                except Exception as exc:  # noqa: BLE001 - drain all workers before raising
                    errors.append((idx, exc))
                    results.append(None)
            return results, errors
        results = []
        errors = []
        for idx, method, args in calls:
            try:
                results.append(self._call(idx, method, *args))
            except Exception as exc:  # noqa: BLE001
                errors.append((idx, exc))
                results.append(None)
        return results, errors

    def _call_many(self, calls: list[tuple[int, str, tuple]]) -> list[Any]:
        """Dispatch calls concurrently across remote workers, preserving slot order."""
        results, errors = self._call_many_collect(calls)
        if errors:
            raise errors[0][1]
        return results

    def _resolve_reset_args(self, env_idx=None, env_seeds=None) -> tuple[list[int], list[int]]:
        seeds = self.env_seeds if env_seeds is None else list(env_seeds)
        if len(seeds) != self.n_envs:
            raise ValueError("env_seeds must contain one seed per global slot")
        indices = (
            list(range(self.n_envs))
            if env_idx is None
            else ([env_idx] if isinstance(env_idx, (int, np.integer)) else list(env_idx))
        )
        if len(set(indices)) != len(indices) or any(i < 0 or i >= self.n_envs for i in indices):
            raise IndexError("invalid or duplicate environment index")
        return indices, seeds

    def _cohort_reset_workers(self, indices: list[int]) -> list[int]:
        """Resolve which cohort workers are selected and reject partial cohort slices."""
        reset_set = set(indices)
        workers = []
        for w_idx, (start, end) in enumerate(self._slices):
            in_slice = [i for i in range(start, end) if i in reset_set]
            if not in_slice:
                continue
            if len(in_slice) != end - start:
                raise ValueError(
                    f"Cohort worker {w_idx} owns slots [{start}, {end}) and must be reset "
                    f"as a whole cohort; got partial indices {in_slice}"
                )
            workers.append(w_idx)
        return workers

    def _commit_reset_results(
        self,
        reset_workers: list[int] | set[int],
        seeds: list[int],
        errors: list[tuple[int, Exception]],
    ) -> None:
        reset_worker_set = set(reset_workers)
        failed_workers = {w_idx for w_idx, _ in errors}
        for w_idx in reset_workers:
            if w_idx not in failed_workers:
                start, end = self._slices[w_idx]
                self.env_seeds[start:end] = seeds[start:end]
        if errors:
            reset_errors = [(w_idx, exc) for w_idx, exc in errors if w_idx in reset_worker_set]
            if reset_errors:
                failed_slots = [
                    slot for w_idx, _ in reset_errors for slot in range(*self._slices[w_idx])
                ]
                raise PartialResetError(
                    _format_slot_error(reset_errors[0][1]),
                    failed_indices=failed_slots,
                ) from reset_errors[0][1]
            raise errors[0][1]

    def reset(self, env_idx=None, env_seeds=None) -> None:
        """Reset selected slots without changing the other scenes."""
        indices, seeds = self._resolve_reset_args(env_idx=env_idx, env_seeds=env_seeds)
        if not self._use_cohort_api:
            _, errors = self._call_many_collect(
                [(index, "reset", (seeds[index],)) for index in indices]
            )
            self._commit_reset_results(indices, seeds, errors)
            return
        workers = self._cohort_reset_workers(indices)
        _, errors = self._call_many_collect(
            [
                (w_idx, "reset_batch", (seeds[self._slices[w_idx][0] : self._slices[w_idx][1]],))
                for w_idx in workers
            ]
        )
        self._commit_reset_results(workers, seeds, errors)

    def reset_and_get_obs(self, env_idx=None, env_seeds=None) -> list[dict]:
        """Reset selected slots and return observations for every slot in one round-trip."""
        indices, seeds = self._resolve_reset_args(env_idx=env_idx, env_seeds=env_seeds)
        if not self._use_cohort_api:
            reset_set = set(indices)
            calls = [
                (i, "reset_and_get_obs", (seeds[i],)) if i in reset_set else (i, "get_obs", ())
                for i in range(self.n_envs)
            ]
            obs, errors = self._call_many_collect(calls)
            self._commit_reset_results(indices, seeds, errors)
            return obs
        reset_workers = set(self._cohort_reset_workers(indices))
        calls = [
            (
                w_idx,
                "reset_and_get_obs_batch",
                (seeds[start:end],),
            )
            if w_idx in reset_workers
            else (w_idx, "get_obs_batch", ())
            for w_idx, (start, end) in enumerate(self._slices)
        ]
        batches, errors = self._call_many_collect(calls)
        self._commit_reset_results(reset_workers, seeds, errors)
        return [item for batch in batches for item in batch]

    def get_obs(self) -> list[dict]:
        """Return observations for every slot in slot order."""
        if not self._use_cohort_api:
            return self._call_many([(i, "get_obs", ()) for i in range(self.n_envs)])
        batches = self._call_many(
            [(w_idx, "get_obs_batch", ()) for w_idx in range(len(self._slices))]
        )
        return [item for batch in batches for item in batch]

    def step(self, actions) -> tuple:
        """Execute (N,H,A) vectors or four joint-key arrays, without auto-reset."""
        actions = _validate_batch_actions(actions, self.n_envs, self.action_dims)
        if not self._use_cohort_api:
            results = self._call_many([(i, "step", (actions[i],)) for i in range(self.n_envs)])
            obs, rewards, terminated, truncated, infos = zip(*results)
            return (
                list(obs),
                np.asarray(rewards, dtype=np.float32),
                np.asarray(terminated, dtype=bool),
                np.asarray(truncated, dtype=bool),
                list(infos),
            )
        results = self._call_many(
            [
                (w_idx, "step_batch", (actions[start:end],))
                for w_idx, (start, end) in enumerate(self._slices)
            ]
        )
        obs_all, rewards_all, term_all, trunc_all, infos_all = [], [], [], [], []
        for obs, rewards, terminated, truncated, infos in results:
            obs_all.extend(obs)
            rewards_all.append(np.asarray(rewards, dtype=np.float32))
            term_all.append(np.asarray(terminated, dtype=bool))
            trunc_all.append(np.asarray(truncated, dtype=bool))
            infos_all.extend(infos)
        return (
            obs_all,
            np.concatenate(rewards_all, axis=0),
            np.concatenate(term_all, axis=0),
            np.concatenate(trunc_all, axis=0),
            infos_all,
        )

    def check_seeds(self, seeds: list[int]) -> list[bool]:
        """Validate seeds against the native layout inventory."""
        return self._call(0, "check_seeds", seeds)

    def close(self, clear_cache: bool = True) -> None:
        """Close every owned slot even if one slot reports a cleanup error."""
        if self._closed:
            return
        if self.n_envs == 1 and threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Isaac teardown must run on the main thread")
        self._closed = True
        errors = []
        if self.envs and all(
            isinstance(env, _RemoteEnv) and hasattr(env, "send_close") for env in self.envs
        ):
            for env in self.envs:
                env.send_close(clear_cache)
            deadline = time.monotonic() + _REMOTE_CLOSE_TIMEOUT_S
            for env in self.envs:
                try:
                    env.finish_close(deadline=deadline)
                except Exception as error:  # noqa: BLE001 - release the remaining slots too
                    errors.append(error)
        else:
            for env in self.envs:
                try:
                    env.close(clear_cache)
                except Exception as error:  # noqa: BLE001 - release the remaining slots too
                    errors.append(error)
        if errors:
            raise errors[0]
