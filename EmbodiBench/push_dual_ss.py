from ._base_task import Base_Task
from .utils import *
import sapien
import math


class push_dual_ss(Base_Task):

    def setup_demo(self, **kwags):
        super()._init_task_env_(**kwags)

    def load_actors(self):
        block_half_size = 0.04
        block_pose = rand_pose(
            xlim=[-0.05, 0.05],
            ylim=[-0.1, 0.0],
            zlim=[0.741 + block_half_size + self.table_z_bias],
            qpos=[1, 0, 0, 0],
            ylim_prop=True,
            rotate_rand=True,
            rotate_lim=[0, 0, math.pi/20],
        )
        def create_block(block_pose, color):
            return create_box(
                scene=self,
                pose=block_pose,
                half_size=(0.14, 0.06, block_half_size),
                color=color,
                name="box",
                boxtype="push_block",
            )
        
        rand_pos = rand_pose(
            xlim=[0.0, 0.0],
            ylim=[0.05, 0.05],
        )
        self.pad = create_box(
            scene=self.scene,
            pose=rand_pos,
            half_size=(0.15, 0.07, 0.0005),
            color=(0, 0, 1),
            name="box",
            is_static=True,
        )

        self.block = create_block(block_pose, (1, 0, 0))

    def play_once(self):
        arms = [ArmTag("left"), ArmTag("right")]
        self.move(
            self.grasp_actor(self.block, arms[0], pre_grasp_dis=0.07, grasp_dis=0.05, contact_point_id=5, gripper_pos=0.5),
            self.grasp_actor(self.block, arms[1], pre_grasp_dis=0.07, grasp_dis=0.05, contact_point_id=4, gripper_pos=0.5),
        )
        left_current_pose = self.robot.get_left_ee_pose()
        right_current_pose = self.robot.get_right_ee_pose()
        left_dis = np.array([-0.14, -0.015]) - np.array(left_current_pose[:2])
        right_dis = np.array([0.14, -0.015]) - np.array(right_current_pose[:2])
        self.move(
            self.move_by_displacement(arm_tag = arms[0], x = left_dis[0], y = left_dis[1]),
            self.move_by_displacement(arm_tag = arms[1], x = right_dis[0], y = right_dis[1])
        )
        self.info["info"] = {
            "{A}": "red block",
            "{B}": "blue pad",
            "{a}": "dual_arm",
        }
        return self.info
    
    def check_success(self):
        block_pose = self.block.get_pose().p
        block_qpose = self.block.get_pose().q
        dis = cal_quat_dis(block_qpose, [1, 0, 0, 0])
        return np.all(abs(block_pose[:2] - [0, 0.05]) < np.array([0.03, 0.03])) and dis < 0.05
