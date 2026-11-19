"""Read-only stack rollout diagnostics, stored in job logs and episodes.jsonl."""
import json
import numpy as np
from pathlib import Path


def _safe_value(value):
    if isinstance(value, np.ndarray):
        return _safe_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_safe_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _safe_value(v) for k, v in value.items()}
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else str(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def snapshot(env, event, **extra):
    out = dict(event=event, task=getattr(env, "task_name", type(env).__name__),
               seed=getattr(env, "seed", None), robot_id=getattr(env, "_eval_diagnostic_robot_id", None),
               action_index=getattr(env, "take_action_cnt", None),
               last_targets=getattr(env, "_eval_last_joint_targets", None),
               topp_counts=getattr(env, "_eval_topp_counts", {}), **extra)
    errors = {}
    for arm in (["left", "right"] if env.is_dual_arm else ["left"]):
        try:
            robot = env.robot
            entity = getattr(robot, f"{arm}_entity")
            active_joints = entity.get_active_joints()
            positions = entity.get_qpos()
            fingers = [j[0] for j in getattr(robot, f"{arm}_gripper") if j[0] is not None]
            scale = getattr(robot, f"{arm}_gripper_scale")
            measured_openness = (positions[active_joints.index(fingers[0])] - scale[0]) / (scale[1] - scale[0])
            out[arm] = dict(joint_state=getattr(robot, f"get_{arm}_arm_real_jointState")(),
                            gripper_command_value=getattr(robot, f"get_{arm}_gripper_val")(),
                            gripper_command_open=bool(getattr(robot, f"is_{arm}_gripper_open")()),
                            gripper_measured_normalized=measured_openness,
                            gripper_measured_open=bool(measured_openness > .8),
                            gripper_joint_positions=[positions[active_joints.index(j)] for j in fingers],
                            gripper_drive_targets=[j.get_drive_target() for j in fingers])
        except Exception as error:
            errors[arm] = f"{type(error).__name__}: {error}"
    for name in ("block1", "block2"):
        try:
            pose = getattr(env, name).get_pose()
            out[name] = dict(position=pose.p, quaternion=pose.q)
        except Exception as error:
            errors[name] = f"{type(error).__name__}: {error}"
    if "block1" in out and "block2" in out:
        target = np.asarray(out["block1"]["position"]) + [0, 0, .05]
        error = np.asarray(out["block2"]["position"]) - target
        out["stack_geometry"] = dict(target_green_position=target, position_error=error,
                                     tolerance=[.025, .025, .012], within_tolerance=bool(np.all(abs(error) < [.025, .025, .012])))
    if errors:
        out["diagnostic_errors"] = errors
    return _safe_value(out)


def emit(env, event, **extra):
    # Logging is observational: a disk/serialization error must never turn a
    # successfully parameterized arm trajectory into an execution failure.
    encoded = None
    try:
        value = snapshot(env, event, **extra)
        encoded = json.dumps(value, allow_nan=False)
        destination = getattr(env, "_eval_diagnostic_path", None)
        if destination is None:
            raise ValueError("Task diagnostic output path is not configured")
        with Path(destination).open("a", encoding="utf-8") as stream:
            stream.write(encoded + "\n")
    except Exception as error:
        message = f"{type(error).__name__}: {error}"
        value = value if encoded is not None else dict(event=event)
        value["diagnostic_log_error"] = message
        if not getattr(env, "_eval_diagnostic_warning_printed", False):
            env._eval_diagnostic_warning_printed = True
            try:
                print("[STACK_DIAGNOSTIC_ERROR] " + message, flush=True)
            except Exception:
                pass
    return value
