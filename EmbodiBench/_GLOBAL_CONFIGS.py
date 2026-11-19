# global configs
import os

ROOT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "")

DATA_PATH = os.path.join(ROOT_PATH, "data/")
ASSETS_PATH = os.path.join(ROOT_PATH, "assets/")
EMBODIMENTS_PATH = os.path.join(ASSETS_PATH, "embodiments/")
TEXTURES_PATH = os.path.join(ASSETS_PATH, "background_texture/")
CONFIGS_PATH = os.path.join(ROOT_PATH, "env_cfg/task_config/")
SCRIPT_PATH = os.path.join(ROOT_PATH, "scripts/")
DESCRIPTION_PATH = os.path.join(ROOT_PATH, "description/")
MORPHGEN_RANDOM_ROBOT_PATH = os.path.join(ROOT_PATH, "MorphGen/embodiments")

# Task instructions used for demonstration collection and fixed-task evaluation.
TRAINING_TASK_INSTRUCTIONS = {
    "lift_dual_ss": "Use both arms to lift the red block.",
    "lift_dual_os": "Use both arms to lift the red block.",
    "lift_single": "Use one arm to lift the red block.",
    "pick_dual_ss": "Use the closer arm to pick up the red block.",
    "pick_dual_os": "Use the closer arm to pick up the red block.",
    "pick_single": "Use one arm to pick up the red block.",
    "push_dual_ss": "Use both arms to push the red block onto the blue pad.",
    "stack_dual_ss": "Place the red block at the center, then stack the green block on it.",
    "stack_dual_os": "Place the red block at the center, then stack the green block on it.",
    "stack_single": "Use one arm to place the red block at the center, then stack the green block on it.",
}


def get_task_instruction(task_name, overrides=None):
    default = TRAINING_TASK_INSTRUCTIONS.get(task_name)
    text = (overrides or {}).get(task_name, default)
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Missing task instruction for {task_name!r}")
    return text.strip()


# Euler angles in world coordinates
# t3d.euler.quat2euler(quat) returns (theta_x, theta_y, theta_z)
# theta_y controls the pitch, and theta_z controls rotation around the axis perpendicular to the tabletop plane
GRASP_DIRECTION_DIC = {
    "left": [0, 0, 0, -1],
    "front_left": [-0.383, 0, 0, -0.924],
    "front": [-0.707, 0, 0, -0.707],
    "front_right": [-0.924, 0, 0, -0.383],
    "right": [-1, 0, 0, 0],
    "back": [-0.707, 0, 0, 0.707],
    "top_down": [-0.5, 0.5, -0.5, -0.5],
    "down_right": [-0.707, 0, -0.707, 0],
    "down_left": [0, 0.707, 0, -0.707],
    "top_down_front_left": [-0.353523, 0.61239, -0.353524, -0.61239],
    "top_down_front_right": [-0.61239, 0.353523, -0.61239, -0.353524],
    "top_down_back_left": [0.353524, 0.61239, 0.353524, -0.61239],
    "top_down_back_right": [0.61239, 0.353523, 0.61239, -0.353524],
    "left_arm_perf": [-0.853532, 0.146484, -0.353542, -0.3536],
    "right_arm_perf": [-0.353518, 0.353564, -0.14642, -0.853568],
}

WORLD_DIRECTION_DIC = {
    "left": [0, -0.707, 0, 0.707],  # -z  -y  -x
    "front": [0.5, -0.5, 0.5, 0.5],  # y   z   -x
    "right": [0.707, 0, 0.707, 0],  # z   y   -x
    "top_down": [0, 0.707, -0.707, 0],  # -x  -y  -z
}

ROTATE_NUM = 10