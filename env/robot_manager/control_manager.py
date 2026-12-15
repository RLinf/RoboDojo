from collections import deque

import numpy as np


class MetaControl:  # Single control signal for one env step
    def __init__(self, control_info_dict=None, *, _resolved=False):
        self.gripper_velocity_constant = 1.0
        self.control_info_dict = control_info_dict if control_info_dict is not None else dict()
        self._resolved = _resolved

    def get_action(self, robot_manager, env_idx, prefetched_gripper=None):
        if self._resolved:
            return self.control_info_dict

        control_info_dict = self.control_info_dict

        def get_dict(control_info_key):
            entry = control_info_dict[control_info_key]
            return {
                "position": entry["position"],
                "velocity": entry["velocity"] if "velocity" in entry else 0,
            }

        def process_gripper_val(robot_manager, robot, position, gripper_eps=0.2, env_idx=None):
            prefetched = (
                prefetched_gripper[id(robot)].get(env_idx)
                if prefetched_gripper is not None and id(robot) in prefetched_gripper
                else None
            )
            if prefetched is not None:
                real_gripper_val = prefetched
            else:
                real_gripper_val = robot_manager.get_end_effector_real_val(robot, env_idx_list=[env_idx])[env_idx]
            real_gripper_val = real_gripper_val[0]
            scale = robot.gripper_scale
            span = scale[1] - scale[0]
            percentage = np.abs(position - real_gripper_val) / span
            if percentage < gripper_eps:
                val = position
            else:
                if position > real_gripper_val:
                    val = real_gripper_val + span * gripper_eps
                else:
                    val = real_gripper_val - span * gripper_eps
            mimic = robot.gripper_move["mimic"]
            return [val, val * mimic[1] + mimic[2]]

        res = dict()
        obs_list = robot_manager.get_robot_obs_name()
        for key in obs_list:
            if key in control_info_dict:
                if key.endswith("ee_joint_state"):
                    end_effector_name = robot_manager.restore_name(key)
                    robot = robot_manager.get_robot_by_gripper_name(end_effector_name)
                    if robot.ee_type == "gripper":
                        entry = get_dict(key)
                        gripper_val = process_gripper_val(
                            robot_manager, robot, entry["position"][0], gripper_eps=0.2, env_idx=env_idx
                        )
                        res[key] = {"position": gripper_val, "velocity": entry["velocity"]}
                    else:
                        res[key] = get_dict(key)
                else:
                    res[key] = get_dict(key)
            else:
                res[key] = None
        return res


class ControlSeq:  # Control sequence for one environment
    def __init__(self):
        self.control_seq = deque()

    def push(self, control_list):  # list
        append = self.control_seq.append
        for control_info in control_list:
            append(MetaControl(control_info))

    def pop(self):
        assert self.control_seq, "The Control Seq is Empty"
        return self.control_seq.popleft()

    def is_empty(self):
        return not self.control_seq


class ControlManager:  # Control sequences for all environments
    def __init__(self, num_envs, robot_manager):
        self.num_envs = num_envs
        self.robot_manager = robot_manager
        self.control_queue = [ControlSeq() for _ in range(self.num_envs)]  # create queue
        self.prev_control = [dict() for _ in range(self.num_envs)]
        self.last_commanded_gripper = [dict() for _ in range(self.num_envs)]

    def get_last_commanded_gripper(self, env_idx, gripper_key):
        """Return the last gripper command committed for an environment."""
        return self.last_commanded_gripper[env_idx].get(gripper_key)

    def _update_last_commanded_gripper(self, env_idx, control_dict):
        for robot in self.robot_manager.robot_list:
            if robot.ee_type != "gripper":
                continue
            gripper_key = self.robot_manager.process_name(robot.gripper_name)
            gripper_control = control_dict.get(gripper_key)
            if gripper_control is None:
                continue
            position = gripper_control.get("position")
            if position is not None and len(position) > 0:
                self.last_commanded_gripper[env_idx][gripper_key] = float(position[0])

    def update_prev_control(self, env_idx, new_meta_ctrl: MetaControl):
        meta_ctrl_dict = new_meta_ctrl.get_action(self.robot_manager, env_idx)
        obs_list = self.robot_manager.get_robot_obs_name()
        prev = self.prev_control[env_idx]
        for key in obs_list:
            val = meta_ctrl_dict[key]
            if val is not None:
                prev[key] = val
        self._update_last_commanded_gripper(env_idx, meta_ctrl_dict)

    def update_current_missing_ctrl_info(self, env_idx, new_meta_ctrl: MetaControl):
        meta_ctrl_dict = new_meta_ctrl.get_action(self.robot_manager, env_idx)
        obs_list = self.robot_manager.get_robot_obs_name()
        prev = self.prev_control[env_idx]
        for key in obs_list:
            if meta_ctrl_dict[key] is None:
                meta_ctrl_dict[key] = prev[key]
        return MetaControl(meta_ctrl_dict, _resolved=True)

    def get_empty(self, env_idx_list=None):
        if env_idx_list is None:
            env_idx_list = list(range(self.num_envs))
        result = []
        for i in range(self.num_envs):
            if i not in env_idx_list:
                self.control_queue[i].control_seq.clear()
            else:
                if self.control_queue[i].is_empty():
                    result.append(i)
        return result

    def push(self, env_idx_list, control_queue_list):
        assert len(env_idx_list) == len(control_queue_list), (
            f"[ERROR] Mismatching Input List Len: {len(env_idx_list)} != {len(control_queue_list)}"
        )
        for i_th in range(len(env_idx_list)):
            idx = env_idx_list[i_th]
            self.control_queue[idx].push(control_queue_list[i_th])

    def pop(self, env_idx_list=None):
        if env_idx_list is None:
            env_idx_list = list(range(self.num_envs))
        empty_queue_list = self.get_empty(env_idx_list)
        assert len(empty_queue_list) == 0, f"[ERROR] Empty Control Queue: {empty_queue_list}"
        obs_list = self.robot_manager.get_robot_obs_name()
        env_idx_set = set(env_idx_list)
        prefetched_gripper = {}
        if env_idx_set:
            for robot in self.robot_manager.robot_list:
                if getattr(robot, "ee_type", None) == "gripper":
                    prefetched_gripper[id(robot)] = self.robot_manager.get_end_effector_real_val(
                        robot, env_idx_list=env_idx_list
                    )
        res = []
        for env_idx in range(self.num_envs):
            if env_idx not in env_idx_set:
                meta_ctrl = []
            else:
                raw_ctrl = self.control_queue[env_idx].pop()
                meta_ctrl_dict = raw_ctrl.get_action(
                    self.robot_manager, env_idx, prefetched_gripper=prefetched_gripper
                )
                prev = self.prev_control[env_idx]
                for key in obs_list:
                    val = meta_ctrl_dict[key]
                    if val is None:
                        meta_ctrl_dict[key] = prev[key]
                    else:
                        prev[key] = val
                self._update_last_commanded_gripper(env_idx, meta_ctrl_dict)
                meta_ctrl = MetaControl(meta_ctrl_dict, _resolved=True)
            res.append(meta_ctrl)
        return res

    def reset(self):  # clean all queue
        self.control_queue = [ControlSeq() for _ in range(self.num_envs)]  # create queue
        self.prev_control = [dict() for _ in range(self.num_envs)]
        self.last_commanded_gripper = [dict() for _ in range(self.num_envs)]
