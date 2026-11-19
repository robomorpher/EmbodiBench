import sapien.core as sapien
from .planner import MplibPlanner
import numpy as np
import toppra as ta
import yaml
import os
import transforms3d as t3d
from copy import deepcopy
import sapien.core as sapien
import EmbodiBench._GLOBAL_CONFIGS as CONFIGS
from EmbodiBench.utils import transforms
from .planner import CuroboPlanner
import torch.multiprocessing as mp
from collections import deque
from .planner_process_worker import planner_process_worker
from .planner_rpc import recv_planner, send_planner
from .planner_lifecycle import PlannerPool

# cuRobo runs in a child process. The parent already owns a SAPIEN CUDA
# context, and a forked child cannot initialize CUDA again.
_planner_mp = mp.get_context("spawn")

class Robot:

    def __init__(self, scene, need_topp=False, skip_init_robot=False, **kwargs):
        super().__init__()
        ta.setup_logging("CRITICAL")  # hide logging
        self._init_robot_(scene, need_topp, skip_init_robot=skip_init_robot, **kwargs)
        self.left_conn = None
        self.right_conn = None
        self._planner_pool = None

    def _init_robot_(self, scene, need_topp=False, skip_init_robot=False, **kwargs):
        # self.dual_arm = dual_arm_tag
        # self.plan_success = True
        self.replay_data = bool(kwargs.get("replay_data", False))
        self.planner_arm_joints_only = bool(kwargs.get("planner_arm_joints_only", False))
        self.table_l = kwargs["table_l"]
        self.table_w = kwargs["table_w"]
        self.ep_num = kwargs.get("now_ep_num", 0)
        self.total_ep_num = kwargs.get("episode_num", 0)
        self.table_distance = 0.2
        self.random_embodiment_layout = kwargs["cross_embodiment"].get("random_embodiment_layout", False)
        self.random_embodiment = kwargs["cross_embodiment"].get("random_embodiment", False)
        if self.random_embodiment_layout == False:
            tmp = kwargs.get("embodiment_layout", 0.6) # TODO
            self.arm_distance = [tmp, tmp]
        else:
            self.arm_distance = kwargs.get("random_layout_dis", [0.6, 1.0])

        self.is_dual_arm = kwargs["dual_arm"]
        self.communication_flag = True
        self.left_js = None
        left_embodiment_args = kwargs["left_embodiment_config"]
        left_robot_file = kwargs["left_robot_file"]
        self.robot_layout_type = kwargs.get("robot_layout_type", "ss")
        self.is_first_time = True
        self.need_topp = need_topp

        self.planner_cache_len = kwargs.get("planner_cache_len", 3)    

        # left urdf
        self.left_urdf_path = os.path.join(left_robot_file, left_embodiment_args["urdf_path"])
        self.left_curobo_yml_path = os.path.join(left_robot_file, "curobo.yml")
        self.left_srdf_path = left_embodiment_args.get("srdf_path", None)
        if self.left_srdf_path is not None:
            self.left_srdf_path = os.path.join(left_robot_file, self.left_srdf_path)
        self.left_joint_stiffness = left_embodiment_args.get("joint_stiffness", 1000)
        self.left_joint_damping = left_embodiment_args.get("joint_damping", 200)
        self.left_gripper_stiffness = left_embodiment_args.get("gripper_stiffness", 1000)
        self.left_gripper_damping = left_embodiment_args.get("gripper_damping", 200)
        self.left_planner_type = left_embodiment_args.get("planner", "mplib_RRT")
        self.left_move_group = left_embodiment_args["move_group"][0]
        self.left_ee_name = left_embodiment_args["ee_joints"][0]
        self.left_arm_joints_name = left_embodiment_args["arm_joints_name"][0]
        self.left_gripper_name = left_embodiment_args["gripper_name"][0]
        self.left_gripper_bias = left_embodiment_args["gripper_bias"]
        self.left_gripper_scale = left_embodiment_args["gripper_scale"]
        self.left_homestate = left_embodiment_args.get("homestate", [[0] * len(self.left_arm_joints_name)])[0]
        self.left_fix_gripper_name = left_embodiment_args.get("fix_gripper_name", [])
        self.left_delta_matrix = np.array(left_embodiment_args.get("delta_matrix", [[1, 0, 0], [0, 1, 0], [0, 0, 1]]))
        self.left_inv_delta_matrix = np.linalg.inv(self.left_delta_matrix)
        self.left_global_trans_matrix = np.array(
            left_embodiment_args.get("global_trans_matrix", [[1, 0, 0], [0, 1, 0], [0, 0, 1]]))

        _entity_origion_pose = left_embodiment_args.get("robot_pose", [[0, -0.65, 0, 1, 0, 0, 1]])[0]
        _entity_origion_pose = sapien.Pose(_entity_origion_pose[:3], _entity_origion_pose[-4:])
        self.left_entity_origion_pose = deepcopy(_entity_origion_pose)

        self.left_rotate_lim = left_embodiment_args.get("rotate_lim", [0, 0])

        # self.left_perfect_direction = left_embodiment_args.get("grasp_perfect_direction",
        #                                                        ["front_right", "front_left"])[0]
        
        self.table_z_bias = kwargs.get("table_z_bias", 0.0)
        default_root_base_bias = kwargs.get("default_root_base_bias", 0.1)
        self.left_root_height = default_root_base_bias

        if self.is_dual_arm:
            self.right_root_height = self.left_root_height
            
        if self.is_dual_arm:
            self.right_js = None
            right_robot_file = kwargs["right_robot_file"]
            right_embodiment_args = kwargs["right_embodiment_config"]
            # right urdf
            self.right_urdf_path = os.path.join(right_robot_file, right_embodiment_args["urdf_path"])
            self.right_curobo_yml_path = os.path.join(right_robot_file, "curobo.yml")
            self.right_srdf_path = right_embodiment_args.get("srdf_path", None)
            if self.right_srdf_path is not None:
                self.right_srdf_path = os.path.join(right_robot_file, self.right_srdf_path)
            self.right_joint_stiffness = right_embodiment_args.get("joint_stiffness", 1000)
            self.right_joint_damping = right_embodiment_args.get("joint_damping", 200)
            self.right_gripper_stiffness = right_embodiment_args.get("gripper_stiffness", 1000)
            self.right_gripper_damping = right_embodiment_args.get("gripper_damping", 200)
            self.right_planner_type = right_embodiment_args.get("planner", "mplib_RRT")
            self.right_move_group = right_embodiment_args["move_group"][1]
            self.right_ee_name = right_embodiment_args["ee_joints"][1]
            self.right_arm_joints_name = right_embodiment_args["arm_joints_name"][1]
            self.right_gripper_name = right_embodiment_args["gripper_name"][1]
            self.right_gripper_bias = right_embodiment_args["gripper_bias"]
            self.right_gripper_scale = right_embodiment_args["gripper_scale"]
            self.right_homestate = right_embodiment_args.get("homestate", [[1] * len(self.right_arm_joints_name)])[1]
            self.right_fix_gripper_name = right_embodiment_args.get("fix_gripper_name", [])
            self.right_delta_matrix = np.array(right_embodiment_args.get("delta_matrix", [[1, 0, 0], [0, 1, 0], [0, 0, 1]]))
            self.right_inv_delta_matrix = np.linalg.inv(self.right_delta_matrix)
            self.right_global_trans_matrix = np.array(
                right_embodiment_args.get("global_trans_matrix", [[1, 0, 0], [0, 1, 0], [0, 0, 1]]))

            _entity_origion_pose = right_embodiment_args.get("robot_pose", [[0, -0.65, 0, 1, 0, 0, 1]])
            _entity_origion_pose = _entity_origion_pose[0 if len(_entity_origion_pose) == 1 else 1]
            _entity_origion_pose = sapien.Pose(_entity_origion_pose[:3], _entity_origion_pose[-4:])
            self.right_entity_origion_pose = deepcopy(_entity_origion_pose)
            self.right_rotate_lim = right_embodiment_args.get("rotate_lim", [0, 0])
            # self.right_perfect_direction = right_embodiment_args.get("grasp_perfect_direction",
            #                                                      ["front_right", "front_left"])[1]
        self.left_direction_dic = []
        
        if not skip_init_robot:

            if not self.is_dual_arm:
                loader: sapien.URDFLoader = scene.create_urdf_loader()
                loader.fix_root_link = True
                
                if hasattr(self, 'total_ep_num') and hasattr(self, 'ep_num') and self.total_ep_num > 1:
                    progress = self.ep_num / (self.total_ep_num - 1) 
                    progress = np.clip(progress, 0.0, 1.0) 
                    arm_dis = self.arm_distance[0] + progress * (self.arm_distance[1] - self.arm_distance[0])
                else:
                    arm_dis = np.random.uniform(self.arm_distance[0], self.arm_distance[1])

                self._entity = loader.load(self.left_urdf_path)
                self.left_entity = self._entity
                self.left_entity_origion_pose.p = [-arm_dis, -self.table_w / 2 - self.table_distance, self.left_root_height + 0.74]
                self.left_entity.set_root_pose(self.left_entity_origion_pose)
                self.left_perfect_direction = "front"
                self.left_direction_dic = CONFIGS.GRASP_DIRECTION_DIC["top_down_front_right"]
            else:
                leftpose = [0, 0, self.left_root_height + 0.74]
                rightpose = [0, 0, self.right_root_height + 0.74]
                leftqpose = [0, 0, 0, 0]
                rightqpose = [0, 0, 0, 0]

                if hasattr(self, 'total_ep_num') and hasattr(self, 'ep_num') and self.total_ep_num > 1:
                    progress = self.ep_num / (self.total_ep_num - 1) 
                    progress = np.clip(progress, 0.0, 1.0) 
                    arm_dis = self.arm_distance[0] + progress * (self.arm_distance[1] - self.arm_distance[0])
                else:
                    arm_dis = np.random.uniform(self.arm_distance[0], self.arm_distance[1])
                if self.robot_layout_type == "ss":
                    leftpose[1] = -(self.table_w / 2) - self.table_distance
                    rightpose[1] = -(self.table_w / 2) - self.table_distance

                    leftpose[0] = -arm_dis / 2
                    rightpose[0] = arm_dis / 2

                    leftqpose = [0.707, 0, 0, 0.707]
                    rightqpose = [0.707, 0, 0, 0.707]
                    self.left_perfect_direction = "front"
                    self.right_perfect_direction = "front"
                    self.left_direction_dic = CONFIGS.GRASP_DIRECTION_DIC["top_down_front_right"]
                    self.right_direction_dic = CONFIGS.GRASP_DIRECTION_DIC["top_down_front_left"]
                elif self.robot_layout_type == "os":
                    leftpose[1] = -(self.table_w / 2) - self.table_distance
                    rightpose[1] = +(self.table_w / 2) + self.table_distance

                    leftpose[0] = -arm_dis / 2
                    rightpose[0] = arm_dis / 2

                    leftqpose = [0.707, 0, 0, 0.707]
                    rightqpose = [0.707, 0, 0, -0.707]
                    self.left_perfect_direction = "front"
                    self.right_perfect_direction = "back"
                    self.left_direction_dic = CONFIGS.GRASP_DIRECTION_DIC["top_down_front_right"]
                    self.right_direction_dic = CONFIGS.GRASP_DIRECTION_DIC["top_down_back_left"]
                else:
                    raise ValueError(f"Unsupported dual-arm layout: {self.robot_layout_type}")

                self.left_entity_origion_pose.p = leftpose
                self.right_entity_origion_pose.p = rightpose
                self.left_entity_origion_pose.q = leftqpose
                self.right_entity_origion_pose.q = rightqpose  
                left_loader: sapien.URDFLoader = scene.create_urdf_loader()
                left_loader.fix_root_link = True
                right_loader: sapien.URDFLoader = scene.create_urdf_loader()
                right_loader.fix_root_link = True
                self.left_entity = left_loader.load(self.left_urdf_path)
                self.right_entity = right_loader.load(self.right_urdf_path)
                self.left_entity.set_root_pose(self.left_entity_origion_pose)
                self.right_entity.set_root_pose(self.right_entity_origion_pose)

    def reset(self, scene, need_topp=False, **kwargs):
        # Rebuild scene-specific entities; only the planner processes are reused.
        self._init_robot_(scene, need_topp, **kwargs)
        self.set_planner(scene=scene)
        self.init_joints()

    def get_grasp_perfect_direction(self, arm_tag):
        if arm_tag == "left":
            return self.left_perfect_direction
        elif arm_tag == "right":
            return self.right_perfect_direction

    def create_target_pose_list(self, origin_pose, center_pose, arm_tag=None):
        res_lst = []
        rotate_lim = (self.left_rotate_lim if arm_tag == "left" else self.right_rotate_lim)
        rotate_step = (rotate_lim[1] - rotate_lim[0]) / CONFIGS.ROTATE_NUM
        for i in range(CONFIGS.ROTATE_NUM):
            now_pose = transforms.rotate_along_axis(
                origin_pose,
                center_pose,
                [0, 1, 0],
                rotate_step * i + rotate_lim[0],
                axis_type="target",
                towards=[0, -1, 0],
            )
            res_lst.append(now_pose)
        return res_lst

    def get_constraint_pose(self, ori_vec: list, arm_tag=None):
        inv_delta_matrix = (self.left_inv_delta_matrix if arm_tag == "left" else self.right_inv_delta_matrix)
        return ori_vec[:3] + (ori_vec[-3:] @ np.linalg.inv(inv_delta_matrix)).tolist()

    def init_joints(self):
        if self.left_entity is None :
            raise ValueError("Robote entity is None")
        if self.is_dual_arm and self.right_entity is None:
            raise ValueError("Robote entity is None")
        
        self.left_active_joints = self.left_entity.get_active_joints()
        self.left_ee = self.left_entity.find_joint_by_name(self.left_ee_name)
        self.left_gripper_val = 0.0
        self.left_arm_joints = [self.left_entity.find_joint_by_name(i) for i in self.left_arm_joints_name]

        def get_gripper_joints(find, gripper_name: str):
            gripper = [(find(gripper_name["base"]), 1.0, 0.0)]
            for g in gripper_name["mimic"]:
                gripper.append((find(g[0]), g[1], g[2]))
            return gripper

        self.left_gripper = get_gripper_joints(self.left_entity.find_joint_by_name, self.left_gripper_name)

        # camera link id
        self.left_camera = self.left_entity.find_link_by_name("left_camera")
        if self.left_camera is None:
            self.left_camera = self.left_entity.find_link_by_name("camera")
            if self.left_camera is None:
                print("No left camera link")
                self.left_camera = self.left_entity.get_links()[0]

        for i, joint in enumerate(self.left_active_joints):
            if joint not in self.left_gripper:
                joint.set_drive_property(stiffness=self.left_joint_stiffness, damping=self.left_joint_damping)

        for joint in self.left_gripper:
            joint[0].set_drive_property(stiffness=self.left_gripper_stiffness, damping=self.left_gripper_damping)

        if self.is_dual_arm:
            self.right_active_joints = self.right_entity.get_active_joints()
            self.right_ee = self.right_entity.find_joint_by_name(self.right_ee_name)
            self.right_gripper_val = 0.0
            self.right_arm_joints = [self.right_entity.find_joint_by_name(i) for i in self.right_arm_joints_name]
            self.right_gripper = get_gripper_joints(self.right_entity.find_joint_by_name, self.right_gripper_name)
            self.right_camera = self.right_entity.find_link_by_name("right_camera")
            if self.right_camera is None:
                self.right_camera = self.right_entity.find_link_by_name("camera")
                if self.right_camera is None:
                    print("No right camera link")
                    self.right_camera = self.right_entity.get_links()[0]
            for i, joint in enumerate(self.right_active_joints):
                if joint not in self.right_gripper:
                    joint.set_drive_property(
                        stiffness=self.right_joint_stiffness,
                        damping=self.right_joint_damping,
                    )
            for joint in self.right_gripper:
                joint[0].set_drive_property(
                    stiffness=self.right_gripper_stiffness,
                    damping=self.right_gripper_damping,
                )

    def move_to_homestate(self):
        for i, joint in enumerate(self.left_arm_joints):
            joint.set_drive_target(self.left_homestate[i])
        if self.is_dual_arm:
            for i, joint in enumerate(self.right_arm_joints):
                joint.set_drive_target(self.right_homestate[i])

    def set_origin_endpose(self):
        self.left_original_pose = self.get_left_ee_pose()
        if self.is_dual_arm:
            self.right_original_pose = self.get_right_ee_pose()

    def print_info(self):
        print(
            "active joints: ",
            [joint.get_name() for joint in self.left_active_joints + self.right_active_joints] if self.is_dual_arm else [joint.get_name() for joint in self.left_active_joints],
        )
        print("left arm joints: ", [joint.get_name() for joint in self.left_arm_joints])
        print("left gripper: ", [joint[0].get_name() for joint in self.left_gripper])
        print("left ee: ", self.left_ee.get_name())
        if self.is_dual_arm:
            print(
                "all links: ",
                [link.get_name() for link in self.left_entity.get_links() + self.right_entity.get_links()] if self.is_dual_arm else [link.get_name() for link in self.left_entity.get_links()],
            )
            print("right arm joints: ", [joint.get_name() for joint in self.right_arm_joints])
            print("right gripper: ", [joint[0].get_name() for joint in self.right_gripper])
            print("right ee: ", self.right_ee.get_name())
    
    def close_planners(self):
        pool = getattr(self, "_planner_pool", None)
        if pool is not None:
            pool.close()
        self.left_conn = None
        self.right_conn = None

    def set_planner(self, scene=None):
        if self._planner_pool is None:
            self._planner_pool = PlannerPool(_planner_mp, planner_process_worker)
        specs = {}
        for side in (["left", "right"] if self.is_dual_arm else ["left"]):
            joint_names = getattr(self, f"{side}_arm_joints_name")
            entity = getattr(self, f"{side}_entity")
            specs[side] = {
                "origin_pose": getattr(self, f"{side}_entity_origion_pose"),
                "joints_name": joint_names,
                # Preserve the generated-robot path's original joint mapping.
                "all_joints": joint_names if self.planner_arm_joints_only else [j.get_name() for j in entity.get_active_joints()],
                "yml_path": os.path.join(CONFIGS.ROOT_PATH, getattr(self, f"{side}_curobo_yml_path")),
                "urdf_path": getattr(self, f"{side}_urdf_path"),
                "replay_data": self.replay_data,
            }
        endpoints = self._planner_pool.ensure(specs)
        self.communication_flag = True
        for side, endpoint in endpoints.items():
            setattr(self, f"{side}_conn", endpoint["conn"])
            setattr(self, f"{side}_proc", endpoint["proc"])
        if self.need_topp:
            self.set_topp_planner(scene)

    def set_topp_planner(self, scene):
        self.left_mplib_planner = MplibPlanner(
            self.left_urdf_path,
            self.left_srdf_path,
            self.left_move_group,
            self.left_entity_origion_pose,
            self.left_entity,
            self.left_planner_type,
            scene,
        )
        if self.is_dual_arm:
            self.right_mplib_planner = MplibPlanner(
                self.right_urdf_path,
                self.right_srdf_path,
                self.right_move_group,
                self.right_entity_origion_pose,
                self.right_entity,
                self.right_planner_type,
                scene,
            )

    def update_world_pcd(self, world_pcd):
        try:
            self.left_planner.update_point_cloud(world_pcd, resolution=0.02)
            if self.is_dual_arm:self.right_planner.update_point_cloud(world_pcd, resolution=0.02)
        except:
            print("Update world pointcloud wrong!")

    def _trans_from_end_link_to_gripper(self, target_pose, arm_tag=None):
        # transform from last joint pose to gripper pose
        # target_pose: np.array([x, y, z, qx, qy, qz, qw])
        # gripper_pose_pos: np.array([x, y, z])
        # gripper_pose_quat: np.array([qx, qy, qz, qw])
        gripper_bias = (self.left_gripper_bias if arm_tag == "left" else self.right_gripper_bias)
        inv_delta_matrix = (self.left_inv_delta_matrix if arm_tag == "left" else self.right_inv_delta_matrix)
        target_pose_arr = np.array(target_pose)
        gripper_pose_pos, gripper_pose_quat = deepcopy(target_pose_arr[0:3]), deepcopy(target_pose_arr[-4:])
        gripper_pose_mat = t3d.quaternions.quat2mat(gripper_pose_quat)
        gripper_pose_pos += gripper_pose_mat @ np.array([0.12 - gripper_bias, 0, 0]).T
        gripper_pose_mat = gripper_pose_mat @ inv_delta_matrix
        gripper_pose_quat = t3d.quaternions.mat2quat(gripper_pose_mat)
        return sapien.Pose(gripper_pose_pos, gripper_pose_quat)

    def left_plan_grippers(self, now_val, target_val):
        if self.communication_flag:
            send_planner(self.left_conn, self.left_proc, {"cmd": "plan_grippers", "now_val": now_val, "target_val": target_val})
            return recv_planner(self.left_conn, self.left_proc)
        else:
            return self.left_planner.plan_grippers(now_val, target_val)

    def right_plan_grippers(self, now_val, target_val):
        if self.communication_flag:
            send_planner(self.right_conn, self.right_proc, {"cmd": "plan_grippers", "now_val": now_val, "target_val": target_val})
            return recv_planner(self.right_conn, self.right_proc)
        else:
            return self.right_planner.plan_grippers(now_val, target_val)

    def left_plan_multi_path(
        self,
        target_lst,
        constraint_pose=None,
        use_point_cloud=False,
        use_attach=False,
        last_qpos=None,
    ):
        if constraint_pose is not None:
            constraint_pose = self.get_constraint_pose(constraint_pose, arm_tag="left")
        if last_qpos is None:
            now_qpos = self.left_entity.get_qpos()
        else:
            now_qpos = deepcopy(last_qpos)
        target_lst_copy = deepcopy(target_lst)
        for i in range(len(target_lst_copy)):
            target_lst_copy[i] = self._trans_from_end_link_to_gripper(target_lst_copy[i], arm_tag="left")

        if self.communication_flag:
            send_planner(self.left_conn, self.left_proc, {
                "cmd": "plan_batch",
                "qpos": now_qpos,
                "target_pose_list": target_lst_copy,
                "constraint_pose": constraint_pose,
                "arms_tag": "left",
            })
            return recv_planner(self.left_conn, self.left_proc)
        else:
            return self.left_planner.plan_batch(
                now_qpos,
                target_lst_copy,
                constraint_pose=constraint_pose,
                arms_tag="left",
            )

    def right_plan_multi_path(
        self,
        target_lst,
        constraint_pose=None,
        use_point_cloud=False,
        use_attach=False,
        last_qpos=None,
    ):
        if constraint_pose is not None:
            constraint_pose = self.get_constraint_pose(constraint_pose, arm_tag="right")
        if last_qpos is None:
            now_qpos = self.right_entity.get_qpos()
        else:
            now_qpos = deepcopy(last_qpos)
        target_lst_copy = deepcopy(target_lst)
        for i in range(len(target_lst_copy)):
            target_lst_copy[i] = self._trans_from_end_link_to_gripper(target_lst_copy[i], arm_tag="right")

        if self.communication_flag:
            send_planner(self.right_conn, self.right_proc, {
                "cmd": "plan_batch",
                "qpos": now_qpos,
                "target_pose_list": target_lst_copy,
                "constraint_pose": constraint_pose,
                "arms_tag": "right",
            })
            return recv_planner(self.right_conn, self.right_proc)
        else:
            return self.right_planner.plan_batch(
                now_qpos,
                target_lst_copy,
                constraint_pose=constraint_pose,
                arms_tag="right",
            )

    def left_plan_path(
        self,
        target_pose,
        constraint_pose=None,
        use_point_cloud=False,
        use_attach=False,
        last_qpos=None,
    ):
        if constraint_pose is not None:
            constraint_pose = self.get_constraint_pose(constraint_pose, arm_tag="left")
        if last_qpos is None:
            now_qpos = self.left_entity.get_qpos()
        else:
            now_qpos = deepcopy(last_qpos)

        trans_target_pose = self._trans_from_end_link_to_gripper(target_pose, arm_tag="left")

        if self.communication_flag:
            send_planner(self.left_conn, self.left_proc, {
                "cmd": "plan_path",
                "qpos": now_qpos,
                "target_pose": trans_target_pose,
                "constraint_pose": constraint_pose,
                "arms_tag": "left",
            })
            return recv_planner(self.left_conn, self.left_proc)
        else:
            return self.left_planner.plan_path(
                now_qpos,
                trans_target_pose,
                constraint_pose=constraint_pose,
                arms_tag="left",
            )

    def right_plan_path(
        self,
        target_pose,
        constraint_pose=None,
        use_point_cloud=False,
        use_attach=False,
        last_qpos=None,
    ):
        if constraint_pose is not None:
            constraint_pose = self.get_constraint_pose(constraint_pose, arm_tag="right")
        if last_qpos is None:
            now_qpos = self.right_entity.get_qpos()
        else:
            now_qpos = deepcopy(last_qpos)
        trans_target_pose = self._trans_from_end_link_to_gripper(target_pose, arm_tag="right")

        if self.communication_flag:
            send_planner(self.right_conn, self.right_proc, {
                "cmd": "plan_path",
                "qpos": now_qpos,
                "target_pose": trans_target_pose,
                "constraint_pose": constraint_pose,
                "arms_tag": "right",
            })
            return recv_planner(self.right_conn, self.right_proc)
        else:
            return self.right_planner.plan_path(
                now_qpos,
                trans_target_pose,
                constraint_pose=constraint_pose,
                arms_tag="right",
            )

    # The data of gripper has been normalized
    def get_left_arm_jointState(self) -> list:
        jointState_list = []
        for joint in self.left_arm_joints:
            jointState_list.append(joint.get_drive_target()[0].astype(float))
        jointState_list.append(self.get_left_gripper_val())
        return jointState_list

    def get_right_arm_jointState(self) -> list:
        jointState_list = []
        for joint in self.right_arm_joints:
            jointState_list.append(joint.get_drive_target()[0].astype(float))
        jointState_list.append(self.get_right_gripper_val())
        return jointState_list

    def get_left_arm_real_jointState(self) -> list:
        jointState_list = []
        left_joints_qpos = self.left_entity.get_qpos()
        left_active_joints = self.left_entity.get_active_joints()
        for joint in self.left_arm_joints:
            jointState_list.append(left_joints_qpos[left_active_joints.index(joint)])
        jointState_list.append(self.get_left_gripper_val())
        return jointState_list

    def get_right_arm_real_jointState(self) -> list:
        jointState_list = []
        right_joints_qpos = self.right_entity.get_qpos()
        right_active_joints = self.right_entity.get_active_joints()
        for joint in self.right_arm_joints:
            jointState_list.append(right_joints_qpos[right_active_joints.index(joint)])
        jointState_list.append(self.get_right_gripper_val())
        return jointState_list

    def get_left_gripper_val(self):
        if None in self.left_gripper:
            print("No gripper")
            return 0
        return self.left_gripper_val

    def get_right_gripper_val(self):
        if None in self.right_gripper:
            print("No gripper")
            return 0
        return self.right_gripper_val

    def is_left_gripper_open(self):
        return self.left_gripper_val > 0.8

    def is_right_gripper_open(self):
        return self.right_gripper_val > 0.8

    def is_left_gripper_open_half(self):
        return self.left_gripper_val > 0.45

    def is_right_gripper_open_half(self):
        return self.right_gripper_val > 0.45

    def is_left_gripper_close(self):
        return self.left_gripper_val < 0.2

    def is_right_gripper_close(self):
        return self.right_gripper_val < 0.2

    # get move group joint pose
    def get_left_ee_pose(self):
        return self._trans_endpose(arm_tag="left", is_endpose=False)

    def get_right_ee_pose(self):
        return self._trans_endpose(arm_tag="right", is_endpose=False)

    # get gripper centor pose
    def get_left_tcp_pose(self):
        return self._trans_endpose(arm_tag="left", is_endpose=True)

    def get_right_tcp_pose(self):
        return self._trans_endpose(arm_tag="right", is_endpose=True)

    def get_left_root_pose(self):
        return self.left_entity_origion_pose

    def get_right_root_pose(self):
        return self.right_entity_origion_pose
    
    def get_left_orig_endpose(self):
        pose = self.left_ee.global_pose
        global_trans_matrix = self.left_global_trans_matrix
        pose.p = pose.p - self.left_entity_origion_pose.p
        pose.p = t3d.quaternions.quat2mat(self.left_entity_origion_pose.q).T @ pose.p
        return (pose.p.tolist() + t3d.quaternions.mat2quat(
            t3d.quaternions.quat2mat(self.left_entity_origion_pose.q).T @ t3d.quaternions.quat2mat(pose.q)
            @ global_trans_matrix).tolist())

    def get_right_orig_endpose(self):
        pose = self.right_ee.global_pose
        global_trans_matrix = self.right_global_trans_matrix
        pose.p = pose.p - self.right_entity_origion_pose.p
        pose.p = t3d.quaternions.quat2mat(self.right_entity_origion_pose.q).T @ pose.p
        return (pose.p.tolist() + t3d.quaternions.mat2quat(
            t3d.quaternions.quat2mat(self.right_entity_origion_pose.q).T @ t3d.quaternions.quat2mat(pose.q)
            @ global_trans_matrix).tolist())

    def _trans_endpose(self, arm_tag=None, is_endpose=False):
        if arm_tag is None:
            print("No arm tag")
            return
        gripper_bias = (self.left_gripper_bias if arm_tag == "left" else self.right_gripper_bias)
        global_trans_matrix = (self.left_global_trans_matrix if arm_tag == "left" else self.right_global_trans_matrix)
        delta_matrix = (self.left_delta_matrix if arm_tag == "left" else self.right_delta_matrix)
        ee_pose = (self.left_ee.global_pose if arm_tag == "left" else self.right_ee.global_pose)
        endpose_arr = np.eye(4)
        endpose_arr[:3, :3] = (t3d.quaternions.quat2mat(ee_pose.q) @ global_trans_matrix @ delta_matrix)
        dis = gripper_bias
        if is_endpose == False:
            dis -= 0.12
        endpose_arr[:3, 3] = ee_pose.p + endpose_arr[:3, :3] @ np.array([dis, 0, 0]).T
        res = (endpose_arr[:3, 3].tolist() + t3d.quaternions.mat2quat(endpose_arr[:3, :3]).tolist())
        return res

    def _entity_qf(self, entity):
        qf = entity.compute_passive_force(gravity=True, coriolis_and_centrifugal=True)
        entity.set_qf(qf)

    def set_arm_joints(self, target_position, target_velocity, arm_tag):
        self._entity_qf(self.left_entity)
        if self.is_dual_arm: self._entity_qf(self.right_entity)

        joint_lst = self.left_arm_joints if arm_tag == "left" else self.right_arm_joints
        for j in range(len(joint_lst)):
            joint = joint_lst[j]
            joint.set_drive_target(target_position[j])
            joint.set_drive_velocity_target(target_velocity[j])

    def get_normal_real_gripper_val(self, arm_tag='left'):
        if arm_tag == 'left':
            normal_left_gripper_val = (self.left_gripper[0][0].get_drive_target()[0] - self.left_gripper_scale[0]) / (
                self.left_gripper_scale[1] - self.left_gripper_scale[0])
            normal_left_gripper_val = np.clip(normal_left_gripper_val, 0, 1)
            return normal_left_gripper_val
        else:
            normal_right_gripper_val = (self.right_gripper[0][0].get_drive_target()[0] - self.right_gripper_scale[0]) / (
                self.right_gripper_scale[1] - self.right_gripper_scale[0])
            normal_right_gripper_val = np.clip(normal_right_gripper_val, 0, 1)
            return normal_right_gripper_val

    def set_gripper(self, gripper_val, arm_tag, gripper_eps=0.1):  # gripper_val in [0,1]
        self._entity_qf(self.left_entity)
        if self.is_dual_arm: self._entity_qf(self.right_entity)
        gripper_val = np.clip(gripper_val, 0, 1)

        if arm_tag == "left":
            joints = self.left_gripper
            self.left_gripper_val = gripper_val
            gripper_scale = self.left_gripper_scale
            real_gripper_val = self.get_normal_real_gripper_val(arm_tag)
        else:
            joints = self.right_gripper
            self.right_gripper_val = gripper_val
            gripper_scale = self.right_gripper_scale
            real_gripper_val = self.get_normal_real_gripper_val(arm_tag)

        if not joints:
            print("No gripper")
            return

        if (gripper_val - real_gripper_val > gripper_eps
                and gripper_eps > 0) or (gripper_val - real_gripper_val < gripper_eps and gripper_eps < 0):
            gripper_val = real_gripper_val + gripper_eps  # TODO

        real_gripper_val = gripper_scale[0] + gripper_val * (gripper_scale[1] - gripper_scale[0])

        for joint in joints:
            real_joint: sapien.physx.PhysxArticulationJoint = joint[0]
            drive_target = real_gripper_val * joint[1] + joint[2]
            drive_velocity_target = (np.clip(drive_target - real_joint.drive_target, -1.0, 1.0) * 0.05)
            real_joint.set_drive_target(drive_target)
            real_joint.set_drive_velocity_target(drive_velocity_target)


