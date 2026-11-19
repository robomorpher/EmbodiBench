from ._base_task import Base_Task
from .utils import *

class pick_single(Base_Task):

    def setup_demo(self, **kwags):
        super()._init_task_env_(**kwags)

    def load_actors(self):
        block_half_size = 0.025
        block_pose = rand_pose(
            xlim=[-0.1, 0.1],
            ylim=[-0.1, 0.1],
            zlim=[0.741 + block_half_size + self.table_z_bias],
            qpos=[1, 0, 0, 0],
            ylim_prop=True,
            rotate_rand=True,
            rotate_lim=[0, 0, 0.75],
        )
        def create_block(block_pose, color):
            return create_box(
                scene=self,
                pose=block_pose,
                half_size=(block_half_size, block_half_size, block_half_size),
                color=color,
                name="box",
            )

        self.block = create_block(block_pose, (1, 0, 0))
        # Recorded here so policy eval can score without running the expert script.
        self.origin_z = float(self.block.get_pose().p[2])

    def play_once(self):
        arm_tag = ArmTag("left")
        self.origin_z = self.block.get_pose().p[2]
        self.move(self.grasp_actor(self.block, arm_tag=arm_tag, pre_grasp_dis=0.09, grasp_dis=0.03)) 
        self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.09)) 
        self.info["info"] = {
            "{A}": "red block",
            "{a}": "left",
        }
        return self.info
    
    def check_success(self):
        block_pose = self.block.get_pose().p
        return block_pose[2] - self.origin_z > 0.07
