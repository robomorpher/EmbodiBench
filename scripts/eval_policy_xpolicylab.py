from __future__ import annotations

import argparse
import ast
import copy
import importlib
import json
import multiprocessing as mp
import os
import queue
import random
import subprocess
import sys
import traceback
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml


# SIGUSR1 prints thread stacks for diagnosing a stalled simulator.
import faulthandler as _faulthandler
import signal as _signal

_faulthandler.enable()
try:
    _faulthandler.register(_signal.SIGUSR1, all_threads=True)
except Exception:
    pass

EMBODIBENCH_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_XPOLICYLAB_ROOT = Path(
    os.environ.get("XPOLICYLAB_ROOT", str(EMBODIBENCH_ROOT / "XPolicyLab"))
)
TASK_CONFIG_ROOT = EMBODIBENCH_ROOT / "env_cfg" / "task_config"

for path in (EMBODIBENCH_ROOT, EMBODIBENCH_ROOT / "scripts", EMBODIBENCH_ROOT / "description" / "utils"):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from EmbodiBench import CONFIGS_PATH, get_task_instruction
from EmbodiBench.utils.create_actor import UnStableError
from EmbodiBench.utils import lift_success_stable
from generate_episode_instructions import generate_episode_descriptions


CAMERA_NAME_MAP = {
    "head_camera": "cam_head",
    "left_camera": "cam_left_wrist",
    "right_camera": "cam_right_wrist",
}

_instruction_trace_seen: set[tuple[str, str]] = set()


def add_xpolicylab_paths(xpolicylab_root: str | os.PathLike[str] | None) -> None:
    if not xpolicylab_root:
        return
    root = os.path.abspath(os.fspath(xpolicylab_root))
    for path in (root, os.path.join(root, "integrations")):
        if path not in sys.path:
            sys.path.insert(0, path)


def class_decorator(task_name: str):
    # RoboTwin tasks live under envs; the native EmbodiBench tasks are
    # packaged under EmbodiBench.<task>.  Support both benchmark families.
    last_error = None
    for module_name in (f"envs.{task_name}", f"EmbodiBench.{task_name}"):
        try:
            envs_module = importlib.import_module(module_name)
            env_class = getattr(envs_module, task_name)
            return env_class()
        except Exception as exc:
            last_error = exc
    raise SystemExit(f"No Task: {task_name}") from last_error


def get_camera_config(camera_type: str) -> dict[str, Any]:
    camera_config_path = TASK_CONFIG_ROOT / "_camera_config.yml"
    if not camera_config_path.is_file():
        raise FileNotFoundError("task config file is missing")

    with open(camera_config_path, "r", encoding="utf-8") as f:
        args = yaml.safe_load(f)

    if camera_type not in args:
        raise KeyError(f"camera {camera_type} is not defined")
    return args[camera_type]


def get_embodiment_config(robot_file: str) -> dict[str, Any]:
    robot_path = Path(robot_file)
    if not robot_path.is_absolute():
        robot_path = EMBODIBENCH_ROOT / robot_path
    robot_config_file = robot_path / "config.yml"
    with open(robot_config_file, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_policy_client(usr_args: dict[str, Any]):
    protocol = usr_args.get("protocol", "ws")
    xpolicylab_root = usr_args.get("xpolicylab_root") or os.environ.get("XPOLICYLAB_ROOT") or DEFAULT_XPOLICYLAB_ROOT
    add_xpolicylab_paths(xpolicylab_root)

    host = usr_args.get("host") or usr_args.get("policy_server_host") or "localhost"
    port = usr_args.get("port") or usr_args.get("policy_server_port")

    if protocol == "ws":
        from client_server.ws import WsModelClient

        policy_server_url = usr_args.get("policy_server_url")
        if policy_server_url is None:
            if port is None:
                raise ValueError("port or policy_server_url must be set for websocket policy eval")
            policy_server_url = f"ws://{host}:{int(port)}"

        client = WsModelClient(
            url=policy_server_url,
            evaluation_id=str(usr_args.get("evaluation_id", "robotwin-eval")),
            trial_id=str(usr_args.get("trial_id", "robotwin-trial")),
            action_case_id=usr_args.get("action_case_id", "robotwin-case"),
            repeat_index=usr_args.get("repeat_index"),
        )
        client._robotwin_protocol = "ws"
        return client

    if protocol == "legacy_tcp":
        if port is None:
            raise ValueError("port must be set for legacy_tcp")
        from client_server.tcp.model_client import ModelClient

        client = ModelClient(host=host, port=int(port))
        client._robotwin_protocol = protocol
        return client

    raise ValueError(f"unsupported protocol: {protocol}")


def close_policy_client(model_client) -> None:
    close = getattr(model_client, "close", None)
    if callable(close):
        close()


def checkpoint_result_subdir(ckpt_setting: Any) -> Path:
    parts = list(Path(str(ckpt_setting or "default")).parts)
    checkpoint_indexes = [
        index for index, part in enumerate(parts) if part == "checkpoints"
    ]
    if checkpoint_indexes:
        parts = parts[checkpoint_indexes[-1] + 1 :]
    elif parts and Path(str(ckpt_setting)).is_absolute():
        parts = parts[-1:]

    safe_parts = []
    for part in parts:
        if part in {"", os.sep, ".", ".."}:
            continue
        safe_part = "".join(
            character if character.isalnum() or character in "._-" else "_"
            for character in part
        )
        if safe_part:
            safe_parts.append(safe_part)
    return Path(*safe_parts) if safe_parts else Path("default")


def build_eval_save_dir(
    task_name: str,
    policy_name: str,
    task_config: str,
    ckpt_setting: Any,
    current_time: str,
) -> Path:
    return (
        EMBODIBENCH_ROOT
        / "eval_result"
        / task_name
        / policy_name
        / task_config
        / checkpoint_result_subdir(ckpt_setting)
        / current_time
    )


def load_task_args(usr_args: dict[str, Any]) -> tuple[dict[str, Any], str]:
    task_name = usr_args["task_name"]
    task_config = usr_args.get("task_config", "default")
    ckpt_setting = usr_args.get("ckpt_setting") or usr_args.get("ckpt_name") or "default"

    with open(TASK_CONFIG_ROOT / f"{task_config}.yml", "r", encoding="utf-8") as f:
        args = yaml.safe_load(f)
    # 未设置时默认录评测视频；只有显式 0/false/no 才关闭。
    video_env = str(os.environ.get("ROBOMORPHER_EVAL_VIDEO", "true")).strip().lower()
    args["eval_video_log"] = video_env not in {"0", "false", "no"}

    # XPolicyLab supplies the concrete RoboTwin embodiment per runner.
    # Override the generic EmbodiBench config so each batch trial uses the
    # requested dual-arm body instead of random/single-arm defaults.
    env_cfg_type = str(usr_args.get("env_cfg_type") or "").strip()
    embodiment_key = {
        "aloha_agilex": "aloha-agilex",
        "arx_x5": "ARX-X5",
        "franka_panda": "franka-panda",
        "piper": "piper",
        "ur5_wsg": "ur5-wsg",
    }.get(env_cfg_type)
    if embodiment_key:
        args["embodiment"] = [embodiment_key, embodiment_key]
        cross = args.setdefault("cross_embodiment", {})
        cross["random_embodiment"] = False
        cross["random_embodiment_layout"] = False
        # RoboTwin task cameras register D435; WideView is an EmbodiBench-only name.
        camera = args.setdefault("camera", {})
        if camera.get("head_camera_type") == "WideView":
            camera["head_camera_type"] = "D435"

    args["task_name"] = task_name
    args["bench_name"] = str(usr_args.get("bench_name", "EmbodiBench"))
    args["task_config"] = task_config
    args["ckpt_setting"] = ckpt_setting
    args["policy_name"] = usr_args["policy_name"]
    ensure_xpolicylab_observation_flags(args)

    embodiment_type = args.get("embodiment")
    embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")

    with open(embodiment_config_path, "r", encoding="utf-8") as f:
        embodiment_types = yaml.safe_load(f)

    def get_embodiment_file(embodiment: str) -> str:
        robot_file = embodiment_types[embodiment]["file_path"]
        if robot_file is None:
            raise RuntimeError("No embodiment files")
        robot_path = Path(robot_file)
        if not robot_path.is_absolute():
            robot_path = EMBODIBENCH_ROOT / robot_path
        return str(robot_path.resolve())

    with open(CONFIGS_PATH + "_camera_config.yml", "r", encoding="utf-8") as f:
        camera_config = yaml.safe_load(f)

    head_camera_type = args["camera"]["head_camera_type"]
    args["head_camera_h"] = camera_config[head_camera_type]["h"]
    args["head_camera_w"] = camera_config[head_camera_type]["w"]

    if len(embodiment_type) == 1:
        # The task suffix (for example *_single) decides whether the
        # simulator exposes one arm; keep a symmetric right-robot reference
        # for policies that require the XPolicyLab state schema.
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["dual_arm_embodied"] = False
        embodiment_name = str(embodiment_type[0])
    elif len(embodiment_type) == 2:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[1])
        args["dual_arm_embodied"] = True
        embodiment_name = str(embodiment_type[0]) + "+" + str(embodiment_type[1])
    elif len(embodiment_type) == 3:
        # Also accept XPolicyLab's [left, right, distance] form.
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[1])
        args["embodiment_dis"] = embodiment_type[2]
        args["dual_arm_embodied"] = True
        embodiment_name = str(embodiment_type[0]) + "+" + str(embodiment_type[1])
    else:
        raise ValueError("embodiment must contain one, two, or three items")

    args["left_embodiment_config"] = get_embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = get_embodiment_config(args["right_robot_file"])
    return args, embodiment_name


def ensure_xpolicylab_observation_flags(args: dict[str, Any]) -> None:
    data_type = args.setdefault("data_type", {})
    data_type["rgb"] = True
    data_type["qpos"] = True
    # EmbodiBench names this field world_endpose; qpos is the state used by
    # the EAT/XPolicyLab adapter.
    data_type["world_endpose"] = True


def resolve_instruction_mode(usr_args: Mapping[str, Any]) -> str:
    mode = usr_args.get("instruction_mode")
    if mode is None:
        mode = os.environ.get("EMBODIBENCH_INSTRUCTION_MODE", "fixed_task")
    mode = str(mode).strip().lower()
    aliases = {"fixed": "fixed_task", "generated": "episode_generated"}
    mode = aliases.get(mode, mode)
    if mode not in {"fixed_task", "episode_generated"}:
        raise ValueError(
            "instruction_mode must be 'fixed_task' or 'episode_generated', "
            f"got {mode!r}"
        )
    return mode


def resolve_eval_instruction(
    usr_args: Mapping[str, Any], task_args: Mapping[str, Any]
) -> str:
    instruction_type = usr_args.get("instruction_type")
    if not instruction_type:
        # EmbodiBench task configs predating XPolicyLab do not carry this
        # optional field; their default evaluation stream is seen.
        instruction_type = task_args.get("eval_instruction", "seen")
    instruction_type = str(instruction_type).strip().lower()
    if instruction_type not in {"seen", "unseen"}:
        raise ValueError(
            "eval instruction must be 'seen' or 'unseen', got "
            f"{instruction_type!r}"
        )
    return instruction_type


def print_config(args: dict[str, Any], embodiment_name: str) -> None:
    print("============= Config =============\n")
    print("\033[95mRandom Background:\033[0m " + str(args["domain_randomization"]["random_background"]))
    if args["domain_randomization"]["random_background"]:
        print(" - Clean Background Rate: " + str(args["domain_randomization"]["clean_background_rate"]))
    print("\033[95mRandom Light:\033[0m " + str(args["domain_randomization"]["random_light"]))
    if args["domain_randomization"]["random_light"]:
        print(" - Crazy Random Light Rate: " + str(args["domain_randomization"]["crazy_random_light_rate"]))
    print("\033[95mRandom Table Height:\033[0m " + str(args["domain_randomization"]["random_table_height"]))
    print("\033[95mRandom Head Camera Distance:\033[0m " + str(args["domain_randomization"]["random_head_camera_dis"]))
    print(
        "\033[94mHead Camera Config:\033[0m "
        + str(args["camera"]["head_camera_type"])
        + f", {args['camera']['collect_head_camera']}"
    )
    print(
        "\033[94mWrist Camera Config:\033[0m "
        + str(args["camera"]["wrist_camera_type"])
        + f", {args['camera']['collect_wrist_camera']}"
    )
    print("\033[94mEmbodiment Config:\033[0m " + embodiment_name)
    print("\033[96mEval Instruction:\033[0m " + str(args["eval_instruction"]))
    print("\n==================================")


def main(usr_args: dict[str, Any]) -> None:
    current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    task_name = usr_args["task_name"]
    task_config = usr_args.get("task_config", "default")
    ckpt_setting = usr_args.get("ckpt_setting") or usr_args.get("ckpt_name") or "default"
    policy_name = usr_args["policy_name"]
    usr_args["task_config"] = task_config
    usr_args["ckpt_setting"] = ckpt_setting
    usr_args.setdefault("evaluation_id", f"robotwin-{task_name}-{policy_name}-{current_time}")
    usr_args.setdefault("trial_id", f"{task_name}-{usr_args.get('seed', 0)}")
    usr_args.setdefault("action_case_id", f"{task_name}-case")

    args, embodiment_name = load_task_args(usr_args)
    test_num = evaluation_episode_count(usr_args, args)
    configured_robot_schedule(args, test_num)
    instruction_type = resolve_eval_instruction(usr_args, args)
    instruction_mode = resolve_instruction_mode(usr_args)
    args["eval_instruction"] = instruction_type
    args["instruction_mode"] = instruction_mode
    usr_args["instruction_type"] = instruction_type
    usr_args["instruction_mode"] = instruction_mode

    save_dir = build_eval_save_dir(
        task_name, policy_name, task_config, ckpt_setting, current_time
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    args["eval_result_dir"] = save_dir
    video_size = None

    if args["eval_video_log"]:
        camera_config = get_camera_config(args["camera"]["head_camera_type"])
        video_size = str(camera_config["w"]) + "x" + str(camera_config["h"])
        args["eval_video_save_dir"] = save_dir

    if os.environ.get("ROBOTWIN_SUPPRESS_EVAL_CONFIG") != "1":
        print_config(args, embodiment_name)

    task_env = class_decorator(args["task_name"])
    usr_args["left_arm_dim"] = len(args["left_embodiment_config"]["arm_joints_name"][0])
    usr_args["right_arm_dim"] = len(args["right_embodiment_config"]["arm_joints_name"][1])

    seed = int(usr_args["seed"])
    st_seed = 100000 * (1 + seed)

    model_client = build_policy_client(usr_args)
    try:
        _, suc_num = eval_remote_policy(
            task_name,
            task_env,
            args,
            model_client,
            st_seed,
            usr_args=usr_args,
            test_num=test_num,
            video_size=video_size,
            instruction_type=instruction_type,
        )
    finally:
        close_policy_client(model_client)

    file_path = os.path.join(save_dir, "_result.txt")
    with open(file_path, "w", encoding="utf-8") as file:
        file.write(f"Timestamp: {current_time}\n\n")
        file.write(f"Instruction Type: {instruction_type}\n\n")
        file.write(str(suc_num / test_num))

    print(f"Data has been saved to {file_path}")
    print(f"Final success rate: {suc_num}/{test_num} = {round(suc_num / test_num * 100, 1)}%")


def main_batch(usr_args: dict[str, Any]) -> None:
    current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    task_name = usr_args["task_name"]
    task_config = usr_args.get("task_config", "default")
    ckpt_setting = usr_args.get("ckpt_setting") or usr_args.get("ckpt_name") or "default"
    policy_name = usr_args["policy_name"]
    usr_args["task_config"] = task_config
    usr_args["ckpt_setting"] = ckpt_setting
    usr_args.setdefault("evaluation_id", f"robotwin-{task_name}-{policy_name}-{current_time}")
    usr_args.setdefault("action_case_id", f"{task_name}-case")

    args, embodiment_name = load_task_args(usr_args)
    if configured_robot_schedule(args, evaluation_episode_count(usr_args, args)) is not None:
        raise ValueError("Per-URDF consecutive evaluation requires eval_batch=false.")
    instruction_type = resolve_eval_instruction(usr_args, args)
    instruction_mode = resolve_instruction_mode(usr_args)
    args["eval_instruction"] = instruction_type
    args["instruction_mode"] = instruction_mode
    usr_args["instruction_type"] = instruction_type
    usr_args["instruction_mode"] = instruction_mode

    save_dir = build_eval_save_dir(
        task_name, policy_name, task_config, ckpt_setting, current_time
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    video_size = None

    if args["eval_video_log"]:
        camera_config = get_camera_config(args["camera"]["head_camera_type"])
        video_size = str(camera_config["w"]) + "x" + str(camera_config["h"])
        args["eval_video_save_dir"] = save_dir

    if os.environ.get("ROBOTWIN_SUPPRESS_EVAL_CONFIG") != "1":
        print_config(args, embodiment_name)

    seed = int(usr_args["seed"])
    st_seed = 100000 * (1 + seed)
    test_num = int(usr_args.get("test_num") or 100)
    requested_workers = int(usr_args.get("num_workers") or 1)
    worker_num = max(1, min(requested_workers, test_num))
    max_seed_attempts = int(
        usr_args.get("max_seed_attempts") or max(test_num * 50, worker_num * 20)
    )

    print(
        f"\033[34mBatch Eval:\033[0m workers={worker_num}, "
        f"target_episodes={test_num}, seed_start={st_seed}, max_seed_attempts={max_seed_attempts}"
    )
    print(
        "\033[33m[Batch Eval]\033[0m Each worker owns one RoboTwin simulation and one "
        "policy-server websocket client. This mode is intended for stateless or "
        "batch-safe policies such as Abot_M0."
    )

    ctx = mp.get_context("spawn")
    seed_queue = ctx.Queue()
    result_queue = ctx.Queue()
    stop_event = ctx.Event()
    episode_counter = ctx.Value("i", 0)

    for seed_value in range(st_seed, st_seed + max_seed_attempts):
        seed_queue.put(seed_value)
    for _ in range(worker_num):
        seed_queue.put(None)

    worker_args = []
    for worker_id in range(worker_num):
        per_worker_usr_args = copy.deepcopy(usr_args)
        per_worker_usr_args["evaluation_id"] = f"{usr_args['evaluation_id']}-worker{worker_id}"
        per_worker_usr_args["trial_id"] = f"{task_name}-worker{worker_id}"
        per_worker_usr_args["action_case_id"] = f"{task_name}-case-worker{worker_id}"
        worker_args.append(
            (
                worker_id,
                per_worker_usr_args,
                copy.deepcopy(args),
                str(save_dir),
                video_size,
                instruction_type,
                test_num,
                seed_queue,
                result_queue,
                stop_event,
                episode_counter,
            )
        )

    workers = [
        ctx.Process(target=batch_eval_worker, args=worker_arg, daemon=False)
        for worker_arg in worker_args
    ]
    for worker in workers:
        worker.start()

    completed = 0
    success_num = 0
    skipped = 0
    worker_done = 0

    try:
        while worker_done < worker_num:
            try:
                message = result_queue.get(timeout=1.0)
            except queue.Empty:
                if all(not worker.is_alive() for worker in workers):
                    break
                continue

            msg_type = message.get("type")
            if msg_type == "seed_skipped":
                skipped += 1
                continue
            if msg_type == "episode_done":
                if completed < test_num:
                    completed += 1
                    success_num += int(bool(message.get("success")))
                    print(
                        f"\033[93m{task_name}\033[0m | episode={message.get('episode_id')} | "
                        f"worker={message.get('worker_id')} | seed={message.get('seed')} | "
                        f"success={message.get('success')} | "
                        f"batch success: \033[96m{success_num}/{completed}\033[0m => "
                        f"\033[95m{round(success_num / completed * 100, 1)}%\033[0m"
                    )
                if completed >= test_num:
                    stop_event.set()
                continue
            if msg_type == "episode_slot_exhausted":
                stop_event.set()
                continue
            if msg_type == "worker_error":
                raise RuntimeError(f"Batch worker {message.get('worker_id')} failed: {message.get('traceback', '')}")
            if msg_type == "worker_done":
                worker_done += 1
                continue

        stop_event.set()
    finally:
        for _ in range(worker_num):
            try:
                seed_queue.put_nowait(None)
            except Exception:
                pass
        for worker in workers:
            worker.join(timeout=20)
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)
            if worker.is_alive():
                worker.kill()
                worker.join(timeout=2)
        # Avoid interpreter-shutdown deadlock on Queue feeder / resource_tracker.
        for q in (seed_queue, result_queue):
            try:
                q.close()
            except Exception:
                pass
            try:
                q.cancel_join_thread()
            except Exception:
                pass

    if completed != test_num:
        raise RuntimeError(
            f"Batch eval completed {completed}/{test_num} episodes. skipped_seeds={skipped}, "
            f"max_seed_attempts={max_seed_attempts}"
        )

    file_path = os.path.join(save_dir, "_result.txt")
    with open(file_path, "w", encoding="utf-8") as file:
        file.write(f"Timestamp: {current_time}\n\n")
        file.write(f"Instruction Type: {instruction_type}\n\n")
        file.write(f"Batch Workers: {worker_num}\n")
        file.write(f"Skipped Seeds: {skipped}\n")
        file.write(str(success_num / completed))

    print(f"Data has been saved to {file_path}")
    print(f"Final batch success rate: {success_num}/{completed} = {round(success_num / completed * 100, 1)}%")
    # Batch workers pull in Sapien/CUDA/websocket state that routinely deadlocks
    # during normal Python multiprocessing teardown. Results are already on disk.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def batch_eval_worker(
    worker_id: int,
    usr_args: dict[str, Any],
    args: dict[str, Any],
    save_dir: str,
    video_size: str | None,
    instruction_type: str | None,
    test_num: int,
    seed_queue,
    result_queue,
    stop_event,
    episode_counter,
) -> None:
    task_name = usr_args["task_name"]
    action_type = str(usr_args.get("action_type", "joint"))
    frequency = int(usr_args.get("frequency", usr_args.get("ctrl_freq", 30)))
    expert_check = parse_bool(usr_args.get("expert_check", True))

    args = copy.deepcopy(args)
    args["eval_mode"] = True
    if args.get("eval_video_log"):
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        args["eval_video_save_dir"] = save_dir

    model_client = None
    task_env = None
    local_episode_id = 0

    try:
        task_env = class_decorator(args["task_name"])
        model_client = build_policy_client(usr_args)

        while not stop_event.is_set():
            try:
                seed_value = seed_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            if seed_value is None or stop_event.is_set():
                break

            result = run_one_batch_episode(
                worker_id,
                local_episode_id,
                int(seed_value),
                task_name,
                task_env,
                args,
                model_client,
                action_type=action_type,
                frequency=frequency,
                expert_check=expert_check,
                video_size=video_size,
                instruction_type=instruction_type,
                test_num=test_num,
                episode_counter=episode_counter,
            )
            local_episode_id += 1
            if result.get("type") == "episode_slot_exhausted":
                result_queue.put(result)
                stop_event.set()
                break
            result_queue.put(result)
    except Exception:
        result_queue.put(
            {
                "type": "worker_error",
                "worker_id": worker_id,
                "traceback": traceback.format_exc(),
            }
        )
    finally:
        if task_env is not None:
            try:
                task_env.close_env()
            except Exception:
                pass
        if model_client is not None:
            close_policy_client(model_client)
        result_queue.put({"type": "worker_done", "worker_id": worker_id})


def allocate_batch_episode_id(episode_counter, test_num: int) -> int | None:
    with episode_counter.get_lock():
        episode_id = int(episode_counter.value)
        if episode_id >= test_num:
            return None
        episode_counter.value = episode_id + 1
        return episode_id


def episode_video_temp_path(directory, episode_index):
    """Prepare a unique attempt path and refuse existing episode outcomes."""
    if type(episode_index) is not int or episode_index < 0:
        raise ValueError("Invalid video episode index")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for outcome in ("success", "failed"):
        if os.path.lexists(directory / f"episode{episode_index}_{outcome}.mp4"):
            raise FileExistsError("A completed video already exists for this episode")
    incomplete = directory / ".incomplete"
    incomplete.mkdir(exist_ok=True)
    return incomplete / f"episode{episode_index}_{uuid.uuid4().hex}.partial.mp4"


def finish_episode_video(task_env, temp_path, episode_index, *, success, completed):
    """Close ffmpeg and publish completed MP4 without replacing existing files."""
    encoder = task_env.eval_video_ffmpeg
    task_env._del_eval_video_ffmpeg()
    if encoder.returncode != 0:
        raise RuntimeError(f"Episode video encoder failed with exit {encoder.returncode}; partial retained: {temp_path}")
    temp_path = Path(temp_path)
    if not temp_path.is_file() or temp_path.stat().st_size == 0:
        raise RuntimeError(f"Episode video is missing or empty; partial retained: {temp_path}")
    if not completed:
        return None
    directory = Path(task_env.eval_video_path)
    target = directory / f"episode{episode_index}_{'success' if success else 'failed'}.mp4"
    other = directory / f"episode{episode_index}_{'failed' if success else 'success'}.mp4"
    if os.path.lexists(other):
        raise FileExistsError("An opposite-outcome video already exists for this episode")
    os.link(temp_path, target)
    temp_path.unlink()
    return target


def run_one_batch_episode(
    worker_id: int,
    local_episode_id: int,
    seed_value: int,
    task_name: str,
    task_env,
    args: dict[str, Any],
    model_client,
    *,
    action_type: str,
    frequency: int,
    expert_check: bool,
    video_size: str | None,
    instruction_type: str | None,
    test_num: int,
    episode_counter,
) -> dict[str, Any]:
    render_freq = args["render_freq"]
    args["render_freq"] = 0
    episode_info = {"info": {}}

    if expert_check:
        try:
            task_env.setup_demo(now_ep_num=local_episode_id, seed=seed_value, is_test=True, **args)
            episode_info = task_env.play_once()
            expert_succeeded = task_env.plan_success and task_env.check_success()
            task_env.close_env()
        except UnStableError:
            task_env.close_env()
            args["render_freq"] = render_freq
            return {"type": "seed_skipped", "worker_id": worker_id, "seed": seed_value, "reason": "unstable"}
        except Exception as e:
            task_env.close_env()
            args["render_freq"] = render_freq
            print(f"error occurs during expert check! seed={seed_value} err={type(e).__name__}: {e}")
            return {"type": "seed_skipped", "worker_id": worker_id, "seed": seed_value, "reason": "expert_error"}

    if expert_check and not expert_succeeded:
        args["render_freq"] = render_freq
        return {"type": "seed_skipped", "worker_id": worker_id, "seed": seed_value, "reason": "expert_failed"}

    episode_id = allocate_batch_episode_id(episode_counter, test_num)
    if episode_id is None:
        args["render_freq"] = render_freq
        return {"type": "episode_slot_exhausted", "worker_id": worker_id}

    args["render_freq"] = render_freq
    try:
        task_env.setup_demo(now_ep_num=episode_id, seed=seed_value, is_test=True, **args)
    except UnStableError:
        safe_close_env(task_env)
        print(f"skip unstable seed={seed_value} (eval setup)")
        return {"type": "seed_skipped", "worker_id": worker_id, "seed": seed_value, "reason": "unstable"}

    instruction = build_instruction(args, episode_info, instruction_type, test_num, seed_value)
    task_env.set_instruction(instruction=instruction)

    video_temp_path = None
    if task_env.eval_video_path is not None:
        video_temp_path = episode_video_temp_path(task_env.eval_video_path, episode_id)
        ffmpeg = subprocess.Popen(
            [
                "ffmpeg",
                "-n",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                video_size,
                "-framerate",
                "10",
                "-i",
                "-",
                "-pix_fmt",
                "yuv420p",
                "-vcodec",
                "libx264",
                "-crf",
                "23",
                str(video_temp_path),
            ],
            stdin=subprocess.PIPE,
        )
        task_env._set_eval_video_ffmpeg(ffmpeg)

    succ = False
    rollout_failed = False
    try:
        prepare_policy_case(model_client, task_name, seed_value, instruction, action_type)
        reset_policy(model_client)
        while not is_episode_end(task_env):
            observation = task_env.get_obs()
            xpl_obs = robotwin_obs_to_xpolicylab(
                observation,
                instruction=task_env.get_instruction(),
                env_idx=worker_id,
                frequency=frequency,
                task_env=task_env,
            )
            model_client.call(func_name="update_obs", obs=xpl_obs)
            action_chunk = normalize_action_chunk(model_client.call(func_name="get_action"))
            if len(action_chunk) == 0:
                raise RuntimeError("Policy returned an empty action chunk.")

            for action_idx, action in enumerate(action_chunk):
                flat_action, robotwin_action_type = xpolicylab_action_to_robotwin(
                    action,
                    action_type=action_type,
                    current_observation=observation,
                )
                task_env.take_action(flat_action, action_type=robotwin_action_type)

                if task_env.eval_success:
                    succ = True
                    break
                if is_episode_end(task_env) or action_idx + 1 == len(action_chunk):
                    break

                observation = task_env.get_obs()
                xpl_obs = robotwin_obs_to_xpolicylab(
                    observation,
                    instruction=task_env.get_instruction(),
                    env_idx=worker_id,
                    frequency=frequency,
                    task_env=task_env,
                )
                model_client.call(func_name="update_obs", obs=xpl_obs)

            if succ:
                break
    except Exception:
        rollout_failed = True
        print(f"\n\033[91mPolicy rollout error in worker {worker_id}:\033[0m")
        print(traceback.format_exc())

    video_complete = False
    try:
        success_snapshot = capture_lift_success_snapshot(
            task_env, success=succ, episode_index=episode_id, task_name=task_name,
            seed=seed_value, robot_id=args.get("pinned_robot_id"),
        )
        video_complete = not rollout_failed
    finally:
        if task_env.eval_video_path is not None:
            finish_episode_video(task_env, video_temp_path, episode_id, success=succ, completed=video_complete)
    if rollout_failed:
        raise RuntimeError(f"Policy rollout failed in worker {worker_id}; incomplete video retained")

    notify_trial_end(model_client, task_name, seed_value, succ)

    task_env.close_env()
    if task_env.render_freq:
        task_env.viewer.close()

    return {
        "type": "episode_done",
        "episode_id": episode_id,
        "worker_id": worker_id,
        "seed": seed_value,
        "success": bool(succ),
        "lift_success_snapshot": success_snapshot,
    }


def capture_lift_success_snapshot(
    task_env, *, success: bool, episode_index: int, task_name: str,
    seed: int, robot_id: int | None = None,
) -> dict[str, Any] | None:
    """Record the exact successful physics state, without advancing the scene."""
    if (not success or not getattr(task_env, "eval_mode", False)
            or task_name not in lift_success_stable.LIFT_TASKS
            or task_env.eval_video_path is None):
        return None
    evidence = copy.deepcopy(task_env.lift_success_evidence)
    if (not isinstance(evidence, dict) or evidence.get("success") is not True
            or evidence.get("contact_mode") != lift_success_stable.MODE
            or evidence.get("task_name") != task_name
            or not task_env.eval_success or not task_env._lift_latched):
        raise RuntimeError("Cannot capture inconsistent lift success evidence")
    tick = evidence["physics_tick"]
    if type(tick) is not int or tick != task_env._lift_tick:
        raise RuntimeError("Lift success snapshot does not match current physics tick")
    episode_index, seed = int(episode_index), int(seed)
    action_steps = int(task_env.take_action_cnt)
    if episode_index < 0 or action_steps < 1:
        raise ValueError("Invalid lift success episode/action index")
    directory = Path(task_env.eval_video_path)
    key = (str(directory), task_name, episode_index, seed, tick)
    previous = getattr(task_env, "_lift_success_snapshot_cache", None)
    if previous is not None and previous[0] == key:
        return copy.deepcopy(previous[1])

    stream = getattr(getattr(task_env, "eval_video_ffmpeg", None), "stdin", None)
    if stream is None:
        raise RuntimeError("Lift success snapshot requires the active episode video stream")
    before_pose = task_env.block.get_pose()
    before = dict(p=[float(v) for v in before_pose.p], q=[float(v) for v in before_pose.q])
    if abs(before["p"][2] - float(evidence["height"])) > 1e-7:
        raise RuntimeError("Lift block moved after the successful physics tick")

    # get_obs refreshes render/cameras only. Do not step physics or query the policy.
    observation = task_env.get_obs()
    after_pose = task_env.block.get_pose()
    after = dict(p=[float(v) for v in after_pose.p], q=[float(v) for v in after_pose.q])
    if task_env._lift_tick != tick or before != after:
        raise RuntimeError("Lift success capture changed the physical state")
    frame = np.asarray(observation["observation"]["head_camera"]["rgb"])
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise RuntimeError("Invalid success RGB frame: head_camera")
    head_frame = np.ascontiguousarray(frame)
    summary = dict(episode_index=episode_index, physics_tick=tick,
                   physics_dt=evidence["physics_dt"], action_steps=action_steps,
                   video_frame_index=action_steps, images={}, evidence_path=None)
    # Append the exact successful head frame; get_obs above does not step physics.
    # The complete physical evidence is already retained in the episode record;
    # do not create one JSON file (or image file) for each successful episode.
    stream.write(head_frame.tobytes())
    task_env._lift_success_snapshot_cache = (key, copy.deepcopy(summary))
    return summary


def safe_close_env(task_env, clear_cache: bool = False) -> None:
    """Close the sim env without tearing down the policy websocket client."""
    try:
        task_env.close_env(clear_cache=clear_cache)
    except Exception:
        pass
    try:
        if getattr(task_env, "render_freq", 0) and getattr(task_env, "viewer", None) is not None:
            task_env.viewer.close()
    except Exception:
        pass


def collection_fixed_instruction(args: Mapping[str, Any]) -> str | None:
    """Instruction saved with the dataset. Eval uses this before the built-in table."""
    task_name = str(args.get("task_name") or "")
    task_config = str(args.get("task_config") or "")
    if not task_name or not task_config:
        return None
    path = EMBODIBENCH_ROOT / "data" / task_name / task_config / "instruction.txt"
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8").strip()
    return text or None


def collection_arm_span(task_name: str, task_config: str) -> tuple[float, float]:
    """Same arm-distance rule the simulator applies while replaying a collection episode."""
    with (TASK_CONFIG_ROOT / f"{task_config}.yml").open(encoding="utf-8") as stream:
        task_cfg = yaml.safe_load(stream) or {}
    cross = task_cfg.get("cross_embodiment") or {}
    with (TASK_CONFIG_ROOT / "_default_cross_embodiment_config.yml").open(encoding="utf-8") as stream:
        defaults = yaml.safe_load(stream) or {}
    task_defaults = defaults.get(task_name) or {}
    settings_path = EMBODIBENCH_ROOT / "data" / task_name / task_config / "collection_settings.json"
    settings = {}
    if settings_path.is_file():
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
    has_fixed = settings.get("fixed_arm_dis") is not None or cross.get("fixed_arm_dis") is not None
    # Single-arm collection keeps the task default pose. Dual arms use 0.8.
    if has_fixed and task_name.split("_")[-1] == "single":
        fixed = float(task_defaults.get("embodiment_layout", 0.6))
        return fixed, fixed
    if settings.get("sim_arm_dis") is not None:
        fixed = float(settings["sim_arm_dis"])
        return fixed, fixed
    if has_fixed:
        raw = settings.get("fixed_arm_dis")
        if raw is None:
            raw = cross.get("fixed_arm_dis")
        fixed = float(raw)
        return fixed, fixed
    random_layout = bool(cross.get("random_embodiment_layout", False))
    if random_layout:
        span = task_defaults.get("random_layout_dis")
        if not span:
            span = (task_cfg.get("cross_embodiment") or {}).get("random_layout_dis", [0.6, 1.0])
        return float(span[0]), float(span[1])
    fixed = float(task_defaults.get("embodiment_layout", 0.6))
    return fixed, fixed


def collapse_consecutive_robot_rows(pairs: Sequence[tuple[int, int]]) -> list[int]:
    """First row of each run of the same robot pair. Ten consecutive 0,0 rows become one 0."""
    kept: list[int] = []
    previous: tuple[int, int] | None = None
    for index, pair in enumerate(pairs):
        if pair == previous:
            continue
        kept.append(index)
        previous = pair
    return kept


def training_aligned_pool(
    task_name: str,
    task_config: str,
) -> list[dict[str, Any]] | None:
    """Collection rows used for eval, with the recorded seed, robot, and arm spacing.

    robot100x10_same08 collapses consecutive identical robots into one queue entry.
    The caller walks that queue for test_num episodes and wraps with modulo when
    the queue is shorter than the configured count.
    """
    data_dir = EMBODIBENCH_ROOT / "data" / task_name / task_config
    seed_path = data_dir / "seed.txt"
    embodiment_path = data_dir / "seen_embodiment.txt"
    if not seed_path.is_file() or not embodiment_path.is_file():
        return None
    seeds = [int(part) for part in seed_path.read_text(encoding="utf-8").split()]
    pairs = []
    for line in embodiment_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            left, right = (int(part.strip()) for part in line.split(","))
            pairs.append((left, right))
    if len(seeds) != len(pairs):
        raise RuntimeError(f"{task_name}: {len(seeds)} seeds vs {len(pairs)} embodiment rows")
    # same08 stores many episodes per robot in a row. Eval uses one entry per run.
    collapse_runs = task_config == "robot100x10_same08"
    row_indices = collapse_consecutive_robot_rows(pairs) if collapse_runs else range(len(seeds))
    low, high = collection_arm_span(task_name, task_config)
    total = len(seeds)
    pool = []
    for index in row_indices:
        progress = index / (total - 1) if total > 1 else 0.0
        pool.append(
            {
                "episode_index": index,
                "seed": seeds[index],
                "left": pairs[index][0],
                "right": pairs[index][1],
                "arm_dis": low + progress * (high - low),
            }
        )
    return pool


def evaluation_episode_count(usr_args: Mapping[str, Any], args: Mapping[str, Any]) -> int:
    settings = args.get("evaluation") or {}
    default = int(settings["robot_count"]) * int(settings["episodes_per_robot"]) if settings else 100
    requested = usr_args.get("test_num")
    return default if requested is None else int(requested)


def configured_robot_schedule(args: Mapping[str, Any], test_num: int) -> list[int] | None:
    """Explicit eval URDFs; no dependency on collection seeds, episodes or checkpoints."""
    settings = args.get("evaluation") or {}
    if not settings or str(args.get("bench_name", "")).lower() != "embodibench":
        return None
    cross = args.get("cross_embodiment") or {}
    count = int(settings["robot_count"])
    repeats = int(settings["episodes_per_robot"])
    raw_ids = (cross.get("robot_ids_by_task") or {}).get(args["task_name"], [])
    if any(type(robot_id) is not int or robot_id < 0 for robot_id in raw_ids):
        raise ValueError("Evaluation URDF IDs must be nonnegative integers.")
    robot_ids = list(raw_ids)
    if count <= 0 or repeats <= 0 or len(robot_ids) != count or len(set(robot_ids)) != count:
        raise ValueError(f"Expected {count} distinct eval URDFs for {args['task_name']}, got {robot_ids}.")
    if not cross.get("random_embodiment") or not cross.get("same_robot"):
        raise ValueError("Configured eval URDFs require generated same_robot embodiments.")
    if test_num != count * repeats:
        raise ValueError(f"Evaluation requires {count} URDFs x {repeats} episodes = {count * repeats}, got {test_num}.")
    return [robot_id for robot_id in robot_ids for _ in range(repeats)]


def eval_remote_policy(
    task_name: str,
    task_env,
    args: dict[str, Any],
    model_client,
    st_seed: int,
    *,
    usr_args: dict[str, Any],
    test_num: int = 100,
    video_size: str | None = None,
    instruction_type: str | None = None,
) -> tuple[int, int]:
    print(f"\033[34mTask Name: {args['task_name']}\033[0m")
    print(f"\033[34mPolicy Name: {args['policy_name']}\033[0m")

    execution_horizon_raw = usr_args.get("execution_horizon", os.environ.get("ROBOMORPHER_EXECUTION_HORIZON"))
    execution_horizon = None if execution_horizon_raw is None else int(execution_horizon_raw)
    if execution_horizon is not None and execution_horizon < 1:
        raise ValueError("execution_horizon must be a positive integer")
    expert_check = parse_bool(usr_args.get("expert_check", True))
    frequency = int(usr_args.get("frequency", usr_args.get("ctrl_freq", 30)))
    action_type = str(usr_args.get("action_type", "joint"))

    task_env.suc = 0
    task_env.test_num = 0

    if str(args.get("bench_name", "")).lower() == "embodibench":
        st_seed = int(usr_args.get("seed", 0))
    now_id = 0
    succ_seed = 0
    now_seed = st_seed
    clear_cache_freq = args["clear_cache_freq"]
    args["eval_mode"] = True
    consecutive_env_errors = 0
    aligned_pool = None
    aligned_cursor = 0
    aligned_attempts = 0
    robot_schedule = configured_robot_schedule(args, test_num)
    robot_trials: list[dict[str, Any]] = []
    seed_start = st_seed
    seed_mode = "continuous"
    lift_settings = {}
    if task_name in lift_success_stable.LIFT_TASKS:
        lift_settings = {
            "lift_success_height": lift_success_stable.HEIGHT_THRESHOLD,
            "lift_success_min_rise": lift_success_stable.MIN_RISE,
            "lift_success_hold_steps": lift_success_stable.HOLD_STEPS,
        }
    active_robot_id = None
    if robot_schedule is not None:
        settings = args["evaluation"]
        seed_start = st_seed
        seed_mode = "continuous"
        if type(seed_start) is not int or not 0 <= seed_start < 2**32:
            raise ValueError("evaluation.seed_start must be an integer in [0, 2**32).")
        if settings.get("seed_mode") != seed_mode:
            raise ValueError("evaluation.seed_mode must be continuous")
        now_seed = seed_start
        args.pop("train_episode_index", None)
        print(f"[RoboMorpher] eval URDFs={len(set(robot_schedule))} "
              f"episodes_per_URDF={args['evaluation']['episodes_per_robot']} "
              f"target={test_num} seed_start={seed_start} seed_mode={seed_mode}")
    # Expert-check misses are skipped. Cap the attempts so a task whose
    # planner never produces a valid demo cannot hold the client open.
    max_seed_attempts = int(
        usr_args.get("max_seed_attempts") or max(test_num * 50, 100)
    )
    seed_attempts = 0
    if robot_schedule is None and str(args.get("bench_name", "")).strip().lower() == "embodibench":
        aligned_pool = training_aligned_pool(
            task_name,
            str(args.get("task_config") or "default"),
        )
        if aligned_pool is not None:
            print(
                f"[RoboMorpher] robot queue: {len(aligned_pool)} "
                f"target={test_num} "
                f"cycle={'yes' if len(aligned_pool) < test_num else 'no'}"
            )

    while succ_seed < test_num and seed_attempts < max_seed_attempts:
        seed_attempts += 1
        if robot_schedule is not None:
            # Only completed policy trials advance the quota. Expert/setup
            # skips and zero-action errors retry the same URDF with a new seed.
            robot_id = robot_schedule[succ_seed]
            if active_robot_id != robot_id:
                active_robot_id = robot_id
                print(f"[RoboMorpher] eval URDF=robo{robot_id} start_seed={now_seed}")
            args["pinned_robot_id"] = robot_id
            now_id = succ_seed
        if aligned_pool is not None:
            if not aligned_pool:
                break
            # test_num is the configured episode count. A shorter robot queue
            # wraps, so episode i uses queue[i % len(queue)].
            if aligned_attempts >= max(test_num * 5, len(aligned_pool)):
                break
            trial = aligned_pool[aligned_cursor % len(aligned_pool)]
            aligned_cursor += 1
            aligned_attempts += 1
            now_seed = int(trial["seed"])
            now_id = int(trial["episode_index"])
            args["train_episode_index"] = now_id
            print(
                f"[RoboMorpher] aligned episode={now_id} seed={now_seed} "
                f"arm_dis={trial['arm_dis']:.4f} robots={trial['left']},{trial['right']}"
            )
        render_freq = args["render_freq"]
        args["render_freq"] = 0
        episode_info = {"info": {}}

        if expert_check:
            try:
                task_env.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
                episode_info = task_env.play_once()
                expert_succeeded = task_env.plan_success and task_env.check_success()
                task_env.close_env()
            except UnStableError:
                safe_close_env(task_env)
                print(f"skip unstable seed={now_seed} (expert check)")
                now_seed += 1
                args["render_freq"] = render_freq
                continue
            except Exception as e:
                safe_close_env(task_env)
                now_seed += 1
                args["render_freq"] = render_freq
                print(f"error occurs during expert check! seed={now_seed - 1} err={type(e).__name__}: {e}")
                continue

        if expert_check and not expert_succeeded:
            now_seed += 1
            args["render_freq"] = render_freq
            continue

        args["render_freq"] = render_freq
        try:
            task_env.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
        except UnStableError:
            safe_close_env(task_env)
            print(f"skip unstable seed={now_seed} (eval setup)")
            now_seed += 1
            continue
        except Exception as e:
            safe_close_env(task_env)
            print(f"skip seed={now_seed} setup error: {type(e).__name__}: {e}")
            now_seed += 1
            continue

        succ_seed += 1

        episode_info = instruction_episode_info(episode_info, task_env)
        instruction = build_instruction(args, episode_info, instruction_type, test_num, now_seed)
        task_env.set_instruction(instruction=instruction)

        video_temp_path = None
        if task_env.eval_video_path is not None:
            video_temp_path = episode_video_temp_path(task_env.eval_video_path, task_env.test_num)
            ffmpeg = subprocess.Popen(
                [
                    "ffmpeg",
                    "-n",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "rgb24",
                    "-video_size",
                    video_size,
                    "-framerate",
                    "10",
                    "-i",
                    "-",
                    "-pix_fmt",
                    "yuv420p",
                    "-vcodec",
                    "libx264",
                    "-crf",
                    "23",
                    str(video_temp_path),
                ],
                stdin=subprocess.PIPE,
            )
            task_env._set_eval_video_ffmpeg(ffmpeg)

        task_env._eval_quiet_output = True
        task_env._eval_diagnostic_path = str(Path(args["eval_result_dir"]) / "diagnostics.jsonl") if args.get("eval_result_dir") else None
        task_env._eval_diagnostic_robot_id = robot_id if robot_schedule is not None else args.get("pinned_robot_id")
        task_env._eval_topp_counts = {}
        task_env._eval_last_joint_targets = None
        succ = False
        rollout_steps = 0
        rollout_failed = False
        try:
            prepare_policy_case(model_client, task_name, now_seed, instruction, action_type)
            reset_policy(model_client)
            while not is_episode_end(task_env):
                observation = task_env.get_obs()
                xpl_obs = robotwin_obs_to_xpolicylab(
                    observation,
                    instruction=task_env.get_instruction(),
                    env_idx=0,
                    frequency=frequency,
                    task_env=task_env,
                )
                model_client.call(func_name="update_obs", obs=xpl_obs)
                action_chunk = normalize_action_chunk(model_client.call(func_name="get_action"))
                if len(action_chunk) == 0:
                    raise RuntimeError("Policy returned an empty action chunk.")

                predicted_length = len(action_chunk)
                if execution_horizon is not None:
                    action_chunk = action_chunk[:execution_horizon]
                if not getattr(task_env, "_eval_horizon_reported", False):
                    print(f"[RoboMorpher] receding horizon: predicted={predicted_length} execute={len(action_chunk)}")
                    task_env._eval_horizon_reported = True
                for action_idx, action in enumerate(action_chunk):
                    flat_action, robotwin_action_type = xpolicylab_action_to_robotwin(
                        action,
                        action_type=action_type,
                        current_observation=observation,
                    )
                    task_env.take_action(flat_action, action_type=robotwin_action_type)
                    rollout_steps += 1

                    if task_env.eval_success:
                        succ = True
                        break
                    if is_episode_end(task_env) or action_idx + 1 == len(action_chunk):
                        break

                    observation = task_env.get_obs()
                    xpl_obs = robotwin_obs_to_xpolicylab(
                        observation,
                        instruction=task_env.get_instruction(),
                        env_idx=0,
                        frequency=frequency,
                        task_env=task_env,
                    )
                    model_client.call(func_name="update_obs", obs=xpl_obs)

                if succ:
                    break
        except Exception:
            rollout_failed = True
            print("\n\033[91mPolicy rollout error:\033[0m")
            print(traceback.format_exc())

        video_complete = False
        try:
            success_snapshot = capture_lift_success_snapshot(
                task_env, success=succ, episode_index=task_env.test_num, task_name=task_name,
                seed=now_seed, robot_id=args.get("pinned_robot_id"),
            )
            video_complete = not rollout_failed
        finally:
            if task_env.eval_video_path is not None:
                finish_episode_video(task_env, video_temp_path, task_env.test_num, success=succ, completed=video_complete)

        stack_failure_diagnostics = None
        if task_name in ("stack_single", "stack_dual_ss", "stack_dual_os") and not succ:
            from EmbodiBench.utils.stack_failure_diagnostics import emit
            stack_failure_diagnostics = emit(task_env, "episode_failed", rollout_steps=rollout_steps,
                                             rollout_error=rollout_failed, timeout=task_env.take_action_cnt >= task_env.step_lim)

        notify_trial_end(model_client, task_name, now_seed, succ)

        if rollout_failed and not succ:
            # The per-URDF quota counts completed rollouts, never interrupted ones.
            # Clear caches and retry the same URDF with the next seed. Keep the
            # legacy zero-action rule for older evaluation configurations.
            consecutive_env_errors += 1
            succ_seed -= 1
            safe_close_env(task_env, clear_cache=True)
            print(
                f"rollout error after {rollout_steps} actions at seed={now_seed}; episode not counted "
                f"(consecutive={consecutive_env_errors})"
            )
            if consecutive_env_errors >= 5:
                raise RuntimeError(
                    "Aborting task: 5 consecutive rollout errors "
                    "(simulator/renderer is likely wedged)."
                )
            now_seed += 1
            continue
        consecutive_env_errors = 0

        if robot_schedule is not None:
            trial_record = {"task_name": task_name, "episode_index": len(robot_trials), "robot_id": robot_id,
                            "seed": now_seed, "success": bool(succ),
                            "seed_start": seed_start, "seed_mode": seed_mode,
                            **lift_settings}
            if stack_failure_diagnostics is not None:
                trial_record["stack_failure_diagnostics"] = stack_failure_diagnostics
            trial_record["topp_execution_revision"] = "two_point_numerical_recovery_v2"
            if success_snapshot is not None:
                trial_record["lift_success_snapshot"] = success_snapshot
            if task_name in lift_success_stable.LIFT_TASKS:
                evidence = getattr(task_env, "lift_success_evidence", None)
                if not isinstance(evidence, dict) or evidence.get("success") is not bool(succ):
                    raise RuntimeError("Missing or inconsistent per-finger lift success evidence")
                trial_record["lift_success_evidence"] = evidence
            robot_trials.append(trial_record)
            if args.get("eval_result_dir"):
                with (Path(args["eval_result_dir"]) / "episodes.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(trial_record) + "\n")

        if succ:
            task_env.suc += 1
            print("\033[92mSuccess!\033[0m")
        else:
            print("\033[91mFail!\033[0m")

        now_id += 1
        task_env.close_env(clear_cache=((succ_seed + 1) % clear_cache_freq == 0))

        if task_env.render_freq:
            task_env.viewer.close()

        task_env.test_num += 1
        print(
            f"\033[93m{task_name}\033[0m | \033[94m{args['policy_name']}\033[0m | "
            f"\033[92m{args['task_config']}\033[0m | \033[91m{args['ckpt_setting']}\033[0m\n"
            f"Success rate: \033[96m{task_env.suc}/{task_env.test_num}\033[0m => "
            f"\033[95m{round(task_env.suc / task_env.test_num * 100, 1)}%\033[0m, "
            f"current seed: \033[90m{now_seed}\033[0m\n"
        )
        now_seed += 1

    if succ_seed < test_num:
        raise RuntimeError(
            "Evaluation could not produce the requested number of episodes: "
            f"completed={succ_seed}/{test_num}, seed_attempts={seed_attempts}, "
            f"max_seed_attempts={max_seed_attempts}. "
            "Expert-check/setup failures were skipped; inspect the per-seed "
            "diagnostics instead of waiting indefinitely."
        )

    if robot_schedule is not None:
        per_robot = []
        for robot_id in dict.fromkeys(robot_schedule):
            trials = [row for row in robot_trials if row["robot_id"] == robot_id]
            per_robot.append({"robot_id": robot_id, "episodes": len(trials),
                              "successes": sum(row["success"] for row in trials),
                              "seeds": [row["seed"] for row in trials]})
        report = {"task": task_name, "seed_start": seed_start, "seed_mode": seed_mode,
                  **lift_settings,
                  "episodes": len(robot_trials), "per_robot": per_robot}
        if args.get("eval_result_dir"):
            (Path(args["eval_result_dir"]) / "embodiment_results.json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return now_seed, task_env.suc


def instruction_episode_info(episode_info: dict[str, Any], task_env) -> dict[str, Any]:
    """Use the expert record when it exists, otherwise the scene setup record."""
    info = episode_info.get("info") if isinstance(episode_info, Mapping) else None
    if info:
        return episode_info
    env_info = getattr(task_env, "info", None)
    if isinstance(env_info, Mapping) and env_info.get("info"):
        return env_info
    return episode_info if isinstance(episode_info, dict) else {"info": {}}


def build_instruction(args: dict[str, Any], episode_info: dict[str, Any], instruction_type: str | None, test_num: int, seed: int) -> str:
    task_name = str(args["task_name"])
    instruction_mode = str(args.get("instruction_mode", "fixed_task")).strip().lower()

    bench_name = str(args.get("bench_name", "EmbodiBench")).strip().lower()

    # RoboTwin training stores natural-language task strings generated from
    # RoboTwin/description/task_instruction/*.json. The old shared evaluator
    # imported EmbodiBench's generator, which has no RoboTwin task files;
    # generation then returned no candidates and silently sent the Python task
    # name (e.g. beat_block_hammer) to the policy. Keep the exact RoboTwin
    # generator on the RoboTwin path even when the common default mode is
    # fixed_task, so evaluation matches the converted training task column.
    if bench_name == "robotwin":
        robotwin_root = Path(os.environ.get("ROBOTWIN_ROOT") or Path(DEFAULT_XPOLICYLAB_ROOT).resolve().parent)
        generator_path = robotwin_root / "description" / "utils" / "generate_episode_instructions.py"
        if not generator_path.is_file():
            raise FileNotFoundError(f"RoboTwin instruction generator missing: {generator_path}")
        import importlib.util as _importlib_util
        spec = _importlib_util.spec_from_file_location("robotwin_episode_instructions", generator_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load RoboTwin instruction generator: {generator_path}")
        generator = _importlib_util.module_from_spec(spec)
        spec.loader.exec_module(generator)
        info = episode_info.get("info", {}) if isinstance(episode_info, Mapping) else {}
        try:
            generated = generator.generate_episode_descriptions(
                task_name,
                [info],
                max_descriptions=max(1, int(os.environ.get("ROBOMORPHER_MAX_INSTRUCTIONS", "1"))),
            )
            candidates = generated[0].get(instruction_type or "seen", []) if generated else []
        except Exception as exc:
            raise RuntimeError(
                f"Could not generate RoboTwin {instruction_type or 'seen'} instruction "
                f"for task {task_name!r}; refusing task-name fallback"
            ) from exc
        if not candidates:
            raise RuntimeError(
                f"No RoboTwin {instruction_type or 'seen'} instruction for task {task_name!r} "
                f"with episode info keys={sorted(info)}"
            )
        instruction = str(candidates[0])
        trace_key = (task_name, instruction)
        if trace_key not in _instruction_trace_seen:
            print(f"[Instruction] mode=robotwin_training task={task_name!r} text={instruction!r}")
            _instruction_trace_seen.add(trace_key)
        return instruction

    # This default exactly matches the strings used to build the EmbodiBench
    # LeRobot task table. It is independent of episode metadata and worker count.
    # A collection instruction.txt wins, so later eval repeats the saved sentence.
    if instruction_mode == "fixed_task":
        fixed_instruction = collection_fixed_instruction(args) or get_task_instruction(
            task_name, args.get("task_instruction")
        )
        trace_key = (task_name, fixed_instruction)
        if trace_key not in _instruction_trace_seen:
            print(f"[Instruction] mode=fixed_task task={task_name!r} text={fixed_instruction!r}")
            _instruction_trace_seen.add(trace_key)
        return fixed_instruction

    if not instruction_type:
        return task_name

    if instruction_mode not in {"episode_generated", "generated"}:
        raise ValueError(
            f"Unsupported instruction_mode={instruction_mode!r} for task {task_name!r}; "
            "use fixed_task or episode_generated"
        )

    # The deployed generator accepts only (task_name, episodes, max_descriptions).
    # The previous seed= keyword raised TypeError on every episode and was
    # silently converted to the task name. Keep generated mode explicit and
    # refuse to hide generation failures.
    try:
        episode_info_list = [episode_info.get("info", {})]
        results = generate_episode_descriptions(task_name, episode_info_list, test_num)
        candidates = results[0].get(instruction_type) if results else None
    except Exception as exc:
        raise RuntimeError(
            f"Could not generate {instruction_type} instruction for task {task_name!r}; "
            "refusing to fall back to the task name"
        ) from exc

    if not candidates:
        raise RuntimeError(
            f"No generated {instruction_type} instruction for task {task_name!r}; "
            "refusing to fall back to the task name"
        )
    selected = random.Random(f"{seed}:select").choice(candidates)
    trace_key = (task_name, selected)
    if trace_key not in _instruction_trace_seen:
        print(f"[Instruction] mode=episode_generated task={task_name!r} text={selected!r}")
        _instruction_trace_seen.add(trace_key)
    return selected


def reset_policy(model_client) -> None:
    # Case meta goes through prepare_case; model.reset() takes no args.
    model_client.call(func_name="reset")


def prepare_policy_case(model_client, task_name: str, seed: int, instruction: str, action_type: str) -> None:
    if getattr(model_client, "_robotwin_protocol", None) != "ws":
        return
    try:
        model_client.call(
            func_name="prepare_case",
            obs={
                "task_name": task_name,
                "seed": int(seed),
                "instruction": instruction,
                "action_type": action_type,
            },
        )
    except Exception:
        pass


def notify_trial_end(model_client, task_name: str, seed: int, success: bool) -> None:
    if getattr(model_client, "_robotwin_protocol", None) != "ws":
        return
    try:
        model_client.call(
            func_name="trial_end",
            obs={
                "task_name": task_name,
                "seed": int(seed),
                "success": bool(success),
            },
        )
    except NotImplementedError:
        pass
    except Exception:
        pass


def is_episode_end(task_env) -> bool:
    return task_env.eval_success or task_env.take_action_cnt >= task_env.step_lim


def robotwin_obs_to_xpolicylab(
    observation: Mapping[str, Any],
    *,
    instruction: str | None = None,
    env_idx: int = 0,
    frequency: int = 30,
    task_env: Any | None = None,
) -> dict[str, Any]:
    instruction_text = instruction or observation.get("language") or ""
    payload = {
        "data_format_version": "v1.0",
        "instruction": instruction_text,
        "instructions": [instruction_text] if instruction_text else [],
        "env_idx": int(env_idx),
        "vision": convert_vision(observation),
        "state": convert_state(observation, task_env=task_env),
        "additional_info": {"frequency": int(frequency)},
    }
    # Forward the episode's generated robot so EAT can refresh URDF context.
    robot = getattr(task_env, "robot", None) if task_env is not None else None
    if robot is not None:
        left_path = getattr(robot, "left_urdf_path", None)
        right_path = getattr(robot, "right_urdf_path", None) or left_path
        left_names = getattr(robot, "left_arm_joints_name", None)
        right_names = getattr(robot, "right_arm_joints_name", None) or left_names
        # The simulator observation determines whether the right arm exists.
        # A mirrored camera is a visual placeholder, never a second valid arm.
        if "right_arm" not in observation.get("joint_action", {}):
            right_names = []
        if left_path and right_path and left_names and right_names is not None:
            payload["robot_context"] = {
                "urdf_paths": [str(left_path), str(right_path)],
                "joint_names": [list(left_names), list(right_names)],
            }
    return payload

def normalize_action_chunk(actions: Any) -> list[Any]:
    if actions is None:
        return []

    if isinstance(actions, Mapping) and "actions" in actions:
        return normalize_action_chunk(actions["actions"])

    if isinstance(actions, Mapping):
        return [actions]

    if isinstance(actions, np.ndarray):
        if actions.ndim == 0:
            raise ValueError("Scalar actions are not supported.")
        if actions.ndim == 1:
            return [actions]
        return [row for row in actions]

    if isinstance(actions, Sequence) and not isinstance(actions, (str, bytes, bytearray)):
        if len(actions) == 0:
            return []
        arr = np.asarray(actions)
        if arr.dtype != object and arr.ndim == 1:
            return [arr]
        return list(actions)

    raise TypeError(f"Unsupported action response type: {type(actions)!r}")


def xpolicylab_action_to_robotwin(
    action: Any,
    *,
    action_type: str,
    current_observation: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, str]:
    robotwin_action_type = normalize_robotwin_action_type(action_type)
    if not isinstance(action, Mapping):
        return np.asarray(action, dtype=np.float32).reshape(-1), robotwin_action_type

    resolved_action_type = action.get("action_type", action_type)
    robotwin_action_type = normalize_robotwin_action_type(str(resolved_action_type))

    if robotwin_action_type == "qpos":
        left_arm = action_array(
            action,
            ("left_arm_joint_state", "left_arm_joint", "left_joint_state", "arm_joint_state", "joint_state"),
            fallback=current_joint_arm(current_observation, "left"),
            name="left arm joint action",
        )
        right_arm = action_array(
            action,
            ("right_arm_joint_state", "right_arm_joint", "right_joint_state"),
            fallback=current_joint_arm(current_observation, "right"),
            name="right arm joint action",
        )
        left_gripper = action_gripper(
            action,
            ("left_ee_joint_state", "left_gripper", "left_gripper_pos", "ee_joint_state"),
            fallback=current_gripper(current_observation, "left"),
            name="left gripper action",
        )
        right_gripper = action_gripper(
            action,
            ("right_ee_joint_state", "right_gripper", "right_gripper_pos"),
            fallback=current_gripper(current_observation, "right"),
            name="right gripper action",
        )
    else:
        left_arm = action_array(
            action,
            ("left_ee_pose", "left_endpose", "ee_pose"),
            fallback=current_ee_pose(current_observation, "left"),
            name="left ee action",
            expected_dim=7,
        )
        right_arm = action_array(
            action,
            ("right_ee_pose", "right_endpose"),
            fallback=current_ee_pose(current_observation, "right"),
            name="right ee action",
            expected_dim=7,
        )
        left_gripper = action_gripper(
            action,
            ("left_ee_joint_state", "left_gripper", "left_gripper_pos", "ee_joint_state"),
            fallback=current_gripper(current_observation, "left"),
            name="left gripper action",
        )
        right_gripper = action_gripper(
            action,
            ("right_ee_joint_state", "right_gripper", "right_gripper_pos"),
            fallback=current_gripper(current_observation, "right"),
            name="right gripper action",
        )

    # A single-arm simulator consumes exactly its active arm and gripper.
    observed_joints = (current_observation or {}).get("joint_action", {})
    if "left_arm" in observed_joints and "right_arm" not in observed_joints:
        return np.concatenate([left_arm.astype(np.float32), np.asarray([left_gripper], dtype=np.float32)]), robotwin_action_type
    flat_action = np.concatenate(
        [
            left_arm.astype(np.float32),
            np.asarray([left_gripper], dtype=np.float32),
            right_arm.astype(np.float32),
            np.asarray([right_gripper], dtype=np.float32),
        ]
    )
    return flat_action, robotwin_action_type


def convert_vision(observation: Mapping[str, Any]) -> dict[str, Any]:
    source = observation.get("observation", {})
    vision = {}

    for robotwin_name, xpolicylab_name in CAMERA_NAME_MAP.items():
        if robotwin_name in source:
            vision[xpolicylab_name] = convert_camera(source[robotwin_name])

    # A single-arm scene has no right wrist camera. Keep the XPolicyLab camera
    # key stable by mirroring the left wrist frame; dual-arm scenes use the
    # actual right frame above.
    if "cam_right_wrist" not in vision and "cam_left_wrist" in vision:
        vision["cam_right_wrist"] = vision["cam_left_wrist"]

    if "third_view_rgb" in observation:
        color = np.asarray(observation["third_view_rgb"])
        vision["cam_third_view"] = {
            "color": color,
            "shape": tuple(color.shape[:2]),
        }

    return vision


def convert_camera(camera: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}

    if "rgb" in camera:
        color = np.asarray(camera["rgb"])
        result["color"] = color
        result["shape"] = tuple(color.shape[:2])
    if "depth" in camera:
        result["depth"] = np.asarray(camera["depth"])

    if "intrinsic_cv" in camera:
        result["intrinsic_matrix"] = np.asarray(camera["intrinsic_cv"], dtype=np.float32)
    elif "intrinsic_matrix" in camera:
        result["intrinsic_matrix"] = np.asarray(camera["intrinsic_matrix"], dtype=np.float32)

    if "cam2world_gl" in camera:
        result["extrinsics_matrix"] = np.asarray(camera["cam2world_gl"], dtype=np.float32)
    elif "extrinsic_cv" in camera:
        result["extrinsics_matrix"] = np.asarray(camera["extrinsic_cv"], dtype=np.float32)
    elif "extrinsics_matrix" in camera:
        result["extrinsics_matrix"] = np.asarray(camera["extrinsics_matrix"], dtype=np.float32)

    if "shape" in camera:
        result["shape"] = tuple(camera["shape"])

    return result


def convert_state(observation: Mapping[str, Any], *, task_env: Any | None = None) -> dict[str, Any]:
    state: dict[str, Any] = {}
    joint_action = observation.get("joint_action", {})
    endpose = observation.get("endpose") or observation.get("world_endpose", {})

    if "left_arm" in joint_action:
        state["left_arm_joint_state"] = np.asarray(joint_action["left_arm"], dtype=np.float32)
    if "left_gripper" in joint_action:
        state["left_ee_joint_state"] = np.asarray([joint_action["left_gripper"]], dtype=np.float32)
    elif "left_gripper" in endpose:
        state["left_ee_joint_state"] = np.asarray([endpose["left_gripper"]], dtype=np.float32)

    if "right_arm" in joint_action:
        state["right_arm_joint_state"] = np.asarray(joint_action["right_arm"], dtype=np.float32)
    if "right_gripper" in joint_action:
        state["right_ee_joint_state"] = np.asarray([joint_action["right_gripper"]], dtype=np.float32)
    elif "right_gripper" in endpose:
        state["right_ee_joint_state"] = np.asarray([endpose["right_gripper"]], dtype=np.float32)
    elif "left_arm" in joint_action:
        # Single-arm EmbodiBench tasks still use the two-arm XPolicyLab
        # schema. The absent right branch is explicitly zero padded;
        # only the active left arm is sent back to the simulator.
        state["right_arm_joint_state"] = np.empty(0, dtype=np.float32)
        state["right_ee_joint_state"] = np.zeros(1, dtype=np.float32)

    if "left_endpose" in endpose:
        state["left_ee_pose"] = np.asarray(endpose["left_endpose"], dtype=np.float32)
    if "right_endpose" in endpose:
        state["right_ee_pose"] = np.asarray(endpose["right_endpose"], dtype=np.float32)

    if task_env is not None and hasattr(task_env, "robot"):
        robot = task_env.robot
        if hasattr(robot, "get_left_tcp_pose"):
            state["left_tcp_pose"] = np.asarray(robot.get_left_tcp_pose(), dtype=np.float32)
        if "right_arm" in joint_action and hasattr(robot, "get_right_tcp_pose"):
            state["right_tcp_pose"] = np.asarray(robot.get_right_tcp_pose(), dtype=np.float32)

    return state


def normalize_robotwin_action_type(action_type: str) -> str:
    normalized = action_type.lower()
    if normalized in {"joint", "qpos"}:
        return "qpos"
    if normalized in {"ee", "endpose"}:
        return "ee"
    raise ValueError(f"Unsupported action_type: {action_type!r}. Use 'joint' or 'ee'.")


def action_array(
    action: Mapping[str, Any],
    keys: tuple[str, ...],
    *,
    fallback: np.ndarray | None,
    name: str,
    expected_dim: int | None = None,
) -> np.ndarray:
    value = first_present(action, keys)
    if value is None:
        if fallback is None:
            raise KeyError(f"Missing {name}; tried keys: {keys}")
        arr = fallback
    else:
        arr = np.asarray(value, dtype=np.float32).reshape(-1)

    if expected_dim is not None and arr.shape[0] != expected_dim:
        raise ValueError(f"{name} must have dim {expected_dim}, got {arr.shape[0]}")
    return arr


def action_gripper(
    action: Mapping[str, Any],
    keys: tuple[str, ...],
    *,
    fallback: float | None,
    name: str,
) -> float:
    value = first_present(action, keys)
    if value is None:
        if fallback is None:
            raise KeyError(f"Missing {name}; tried keys: {keys}")
        return float(fallback)

    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if arr.shape[0] != 1:
        raise ValueError(f"{name} must be scalar for RoboTwin, got shape {arr.shape}")
    return float(arr[0])


def first_present(data: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in data:
            return data[key]
    return None


def current_joint_arm(observation: Mapping[str, Any] | None, side: str) -> np.ndarray | None:
    if observation is None:
        return None
    joint_action = observation.get("joint_action", {})
    key = f"{side}_arm"
    if key not in joint_action:
        return None
    return np.asarray(joint_action[key], dtype=np.float32).reshape(-1)


def current_gripper(observation: Mapping[str, Any] | None, side: str) -> float | None:
    if observation is None:
        return None
    joint_action = observation.get("joint_action", {})
    key = f"{side}_gripper"
    if key in joint_action:
        return float(np.asarray(joint_action[key]).reshape(-1)[0])
    endpose = observation.get("endpose") or observation.get("world_endpose", {})
    if key in endpose:
        return float(np.asarray(endpose[key]).reshape(-1)[0])
    return None


def current_ee_pose(observation: Mapping[str, Any] | None, side: str) -> np.ndarray | None:
    if observation is None:
        return None
    endpose = observation.get("endpose") or observation.get("world_endpose", {})
    key = f"{side}_endpose"
    if key not in endpose:
        return None
    return np.asarray(endpose[key], dtype=np.float32).reshape(-1)


def parse_args() -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="EmbodiBench eval entry called by XPolicyLab.")
    parser.add_argument("--bench_name", default="EmbodiBench")
    parser.add_argument("--task_name", required=True)
    parser.add_argument("--env_cfg_type", default="")
    parser.add_argument("--policy_name", required=True)
    parser.add_argument("--action_type", default="joint", choices=("joint", "qpos", "ee"))
    parser.add_argument("--ckpt_name", default=None)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", required=True)
    parser.add_argument("--protocol", default="ws", choices=("ws", "legacy_tcp"))
    parser.add_argument("--eval_batch", default="false")
    parser.add_argument("--root_dir", default=str(EMBODIBENCH_ROOT))
    parser.add_argument("--device_id", default="0")
    parser.add_argument("--additional_info", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--task_config", default="default")
    parser.add_argument("--test_num", type=int, default=None)
    parser.add_argument("--instruction_type", choices=("seen", "unseen"))
    parser.add_argument(
        "--instruction_mode",
        choices=("fixed_task", "episode_generated"),
        default=None,
        help="EmbodiBench language source; fixed_task matches training task strings",
    )
    parser.add_argument("--expert_check", default=None)
    parser.add_argument("--frequency", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--max_seed_attempts", type=int, default=None)
    args = parser.parse_args()

    usr_args: dict[str, Any] = {
        "bench_name": args.bench_name,
        "task_name": args.task_name,
        "env_cfg_type": args.env_cfg_type,
        "policy_name": args.policy_name,
        "action_type": args.action_type,
        "host": args.host,
        "port": args.port,
        "protocol": args.protocol,
        "root_dir": args.root_dir,
        "device_id": args.device_id,
        "seed": args.seed,
        "task_config": args.task_config,
        "instruction_type": args.instruction_type,
        "instruction_mode": args.instruction_mode,
        "xpolicylab_root": str(
            os.environ.get("XPOLICYLAB_ROOT", DEFAULT_XPOLICYLAB_ROOT)
        ),
        "eval_batch": parse_bool(args.eval_batch),
    }
    if args.ckpt_name:
        usr_args["ckpt_name"] = args.ckpt_name

    if args.test_num is not None:
        usr_args["test_num"] = args.test_num
    if args.expert_check is not None:
        usr_args["expert_check"] = parse_bool(args.expert_check)
    if args.frequency is not None:
        usr_args["frequency"] = args.frequency
    if args.num_workers is not None:
        usr_args["num_workers"] = args.num_workers
    if args.max_seed_attempts is not None:
        usr_args["max_seed_attempts"] = args.max_seed_attempts

    usr_args.update(parse_additional_info(args.additional_info))
    usr_args.setdefault("ckpt_setting", usr_args.get("ckpt_name"))
    usr_args.setdefault("action_type", "joint")
    return usr_args


def parse_additional_info(additional_info: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    if not additional_info:
        return result
    for item in additional_info.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            result[item] = True
            continue
        key, value = item.split("=", 1)
        result[key.strip()] = parse_value(value.strip())
    return result


def parse_value(value: str) -> Any:
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"none", "null"}:
        return None
    try:
        return ast.literal_eval(value)
    except Exception:
        return value


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.lower()
        if lowered in {"true", "1", "yes", "y"}:
            return True
        if lowered in {"false", "0", "no", "n"}:
            return False
    return bool(value)


if __name__ == "__main__":
    # Run from any working directory, like the XPolicyLab entrypoint.
    os.chdir(EMBODIBENCH_ROOT)
    from test_render import Sapien_TEST

    parsed_args = parse_args()
    Sapien_TEST()
    if parse_bool(parsed_args.get("eval_batch", False)):
        if parsed_args["bench_name"].casefold() == "robotwin":
            # RoboTwin workers load task modules and assets from its own checkout.
            robotwin_root = Path(os.environ.get("ROBOTWIN_ROOT") or DEFAULT_XPOLICYLAB_ROOT.resolve().parent).resolve()
            os.chdir(robotwin_root)
            if str(robotwin_root) not in sys.path:
                sys.path.insert(0, str(robotwin_root))
        main_batch(parsed_args)
    else:
        main(parsed_args)
