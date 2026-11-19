from ._base_task import Base_Task
from .utils import *


class lift_dual_ss(Base_Task):

    def setup_demo(self, **kwags):
        super()._init_task_env_(**kwags)

    def load_actors(self):
        x, y = np.random.uniform(-0.05, 0.05, 2)
        
        # Create 4 small blue blocks at corners
        positions = [(-0.05, -0.1), (-0.05, -0.0), (0.05, -0.1), (0.05, -0.0)]
        for i, (dx, dy) in enumerate(positions, 1):
            block = self._create_small_block(x + dx, y + dy)
            setattr(self, f'block{i}', block)
        
        # Create main lift block
        self.block = self._create_lift_block(x, y - 0.05)

    def _create_small_block(self, x_pos, y_pos):
        """Create a small green block at specified position"""
        pose = rand_pose(
            xlim=[x_pos, x_pos], ylim=[y_pos, y_pos], zlim=[0.81 + self.table_z_bias],
            qpos=[1, 0, 0, 0], rotate_rand=False
        )
        block = create_box(
            scene=self, pose=pose, half_size=(0.015, 0.015, 0.07),
            color=(0, 0, 1), name="box",
            is_static=True,
        )
        return block

    def _create_lift_block(self, x_pos, y_pos):
        """Create the main red lift block"""
        pose = rand_pose(
            xlim=[x_pos, x_pos], ylim=[y_pos, y_pos], zlim=[0.82 + self.table_z_bias],
            qpos=[1, 0, 0, 0], rotate_rand=False
        )
        block = create_box(
            scene=self, pose=pose, half_size=(0.12, 0.12, 0.02),
            color=(1, 0, 0), name="lift_block", boxtype="lift_block"
        )
        return block

    def play_once(self):
        arms = [ArmTag("left"), ArmTag("right")]
        # Grasp block with both arms
        self.move(
            self.grasp_actor(self.block, arms[0], pre_grasp_dis=0.15, grasp_dis=0.01, contact_point_id=1),
            self.grasp_actor(self.block, arms[1], pre_grasp_dis=0.15, grasp_dis=0.01, contact_point_id=0),
        )
        
        # Lift block
        lift_height = 1 - self.block.get_pose().p[2]
        self.move(
            self.move_by_displacement(arms[0], z=lift_height),
            self.move_by_displacement(arms[1], z=lift_height),
        )

        self.info["info"] = {
            "{A}": "red block",
            "{a}": "dual_arm",
        }
        self.finish_lift_expert_check()
        return self.info

    def check_success(self):
        return self._lift_latched
