from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from EmbodiBench import *
from EmbodiBench.utils import lift_success_stable
from EmbodiBench.robot.planner_rpc import PlannerProcessError
import yaml
import importlib
import json
import os
import time
from argparse import ArgumentParser

current_file_path = os.path.abspath(__file__)
parent_directory = os.path.dirname(current_file_path)


def class_decorator(task_name):
    envs_module = importlib.import_module(f"EmbodiBench.{task_name}")
    try:
        env_class = getattr(envs_module, task_name)
        env_instance = env_class()
    except:
        raise SystemExit("No such task")
    return env_instance


def get_embodiment_config(robot_file):
    robot_config_file = os.path.join(robot_file, "config.yml")
    with open(robot_config_file, "r", encoding="utf-8") as f:
        embodiment_args = yaml.load(f.read(), Loader=yaml.FullLoader)
    return embodiment_args

def embodiment_schedule(args):
    """100 robots x N episodes. None means the old seed-indexed embodiment path."""
    cross = args.get("cross_embodiment") or {}
    embodiment_num = int(cross.get("embodiment_num") or 0)
    per = int(cross.get("episodes_per_embodiment") or 0)
    if embodiment_num <= 0 or per <= 0:
        return None
    robot_ids = (cross.get("robot_ids_by_task") or {}).get(args["task_name"]) or cross.get("robot_ids") or list(range(embodiment_num))
    robot_ids = [int(item) for item in robot_ids]
    if len(set(robot_ids)) != len(robot_ids):
        raise ValueError("robot_ids contains duplicate embodiments")
    if len(robot_ids) != embodiment_num:
        raise ValueError(
            f"robot_ids has {len(robot_ids)} entries, embodiment_num is {embodiment_num}"
        )
    robot_root = os.path.join(MORPHGEN_RANDOM_ROBOT_PATH, str(args["project_name"]))
    missing = [
        rid for rid in robot_ids
        if not os.path.isdir(os.path.join(robot_root, f"robo{rid}"))
    ]
    if missing:
        raise FileNotFoundError(f"missing robot directories: {missing[:8]}")
    args["episode_num"] = embodiment_num * per
    return robot_ids, per


def recorded_sim_arm_dis(args):
    """Distance the simulator will actually use. Single arms keep the task default."""
    task_name = str(args.get("task_name") or "")
    cross = args.get("cross_embodiment") or {}
    if task_name.split("_")[-1] == "single":
        default_path = os.path.join(CONFIGS_PATH, "_default_cross_embodiment_config.yml")
        with open(default_path, "r", encoding="utf-8") as file:
            cfg = yaml.load(file.read(), Loader=yaml.FullLoader) or {}
        return float((cfg.get(task_name) or {}).get("embodiment_layout", 0.6))
    if cross.get("fixed_arm_dis") is not None:
        return float(cross["fixed_arm_dis"])
    return None


def write_fixed_instruction_files(save_path, instruction, episode_num):
    text_path = os.path.join(save_path, "instruction.txt")
    if not os.path.exists(text_path):
        with open(text_path, "w", encoding="utf-8") as file:
            file.write(instruction + "\n")
    inst_dir = os.path.join(save_path, "instructions")
    os.makedirs(inst_dir, exist_ok=True)
    payload = json.dumps({"seen": [instruction], "unseen": [instruction]}, indent=2) + "\n"
    for index in range(int(episode_num)):
        path = os.path.join(inst_dir, f"episode{index}.json")
        if os.path.exists(path):
            continue
        with open(path, "w", encoding="utf-8") as file:
            file.write(payload)


def write_seed_and_embodiment(args, seed_list, robot_ids, per, robot_per_episode=None):
    with open(os.path.join(args["save_path"], "seed.txt"), "w", encoding="utf-8") as file:
        for sed in seed_list:
            file.write("%s " % sed)
    seen_path = os.path.join(args["save_path"], "seen_embodiment.txt")
    if robot_ids is None:
        embodiment_group = load_pairs(
            os.path.join(MORPHGEN_RANDOM_ROBOT_PATH, str(args["project_name"]), "embodiment_group.txt")
        )
        same_robot = bool((args.get("cross_embodiment") or {}).get("same_robot", False))
        with open(seen_path, "w", encoding="utf-8") as file:
            for sed in seed_list:
                vals = embodiment_group[sed]
                if same_robot:
                    vals = [vals[0], vals[0]]
                file.write(",".join(map(str, list(vals))) + "\n")
        return
    if robot_per_episode is None:
        robot_per_episode = [robot_ids[index // per] for index in range(len(seed_list))]
    with open(seen_path, "w", encoding="utf-8") as file:
        for rid in robot_per_episode:
            file.write(f"{int(rid)},{int(rid)}\n")


def load_saved_robot_ids(args, seed_list, robot_ids, per):
    seen_path = os.path.join(args["save_path"], "seen_embodiment.txt")
    strict = bool((args.get("cross_embodiment") or {}).get("strict_robot_quota", False))
    if strict and len(set(seed_list)) != len(seed_list):
        raise ValueError("Duplicate successful seeds in strict quota manifest")
    if os.path.exists(seen_path):
        ids = []
        with open(seen_path, "r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    pair = [int(value) for value in line.strip().split(",")]
                    if strict and (len(pair) != 2 or pair[0] != pair[1] or pair[0] not in robot_ids):
                        raise ValueError(f"Invalid embodiment pair in strict quota manifest: {pair}")
                    ids.append(pair[0])
        if len(ids) == len(seed_list):
            return ids
        if strict:
            raise ValueError("Successful seed and embodiment manifest lengths differ")
    if strict:
        if seed_list:
            raise ValueError("Missing embodiment manifest for existing successful seeds")
        return []
    return [robot_ids[index // per] for index in range(len(seed_list))]


def robot_cursor_state(robot_ids, robot_per_episode, per):
    if not robot_per_episode:
        return 0, 0
    last = robot_per_episode[-1]
    got = 0
    for rid in reversed(robot_per_episode):
        if rid != last:
            break
        got += 1
    cursor = robot_ids.index(last)
    if got >= per:
        return cursor + 1, 0
    return cursor, got


def note_skipped_robot(args, robot_id, successes, consecutive_fails):
    path = os.path.join(args["save_path"], "skipped_robots.txt")
    with open(path, "a", encoding="utf-8") as file:
        file.write(
            f"{int(robot_id)} successes={int(successes)} consecutive_fails={int(consecutive_fails)}\n"
        )


def cursor_state_path(args):
    return os.path.join(args["save_path"], "collect_cursor.json")


def write_collect_cursor(args, robot_cursor, got_on_robot, pass_start_suc):
    path = cursor_state_path(args)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            {
                "robot_cursor": int(robot_cursor),
                "got_on_robot": int(got_on_robot),
                "pass_start_suc": int(pass_start_suc),
            },
            file,
            indent=2,
        )
        file.write("\n")


def load_collect_cursor(args):
    path = cursor_state_path(args)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_pairs(txt_path):
            import csv
            out = []
            with open(txt_path, "r", newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                for row in reader:
                    if not row:
                        continue
                    if len(row) < 2:
                        raise ValueError(f": {row}")
                    out.append([row[0], row[1]])
            return out

def main(task_name=None, task_config=None):

    task = class_decorator(task_name)
    config_path = f"./env_cfg/task_config/{task_config}.yml"

    with open(config_path, "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    assert args['project_name'] is not None, "Please fill project_name"
    args['task_name'] = task_name

    embodiment_type = args.get("embodiment")
    embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")

    with open(embodiment_config_path, "r", encoding="utf-8") as f:
        _embodiment_types = yaml.load(f.read(), Loader=yaml.FullLoader)

    def get_embodiment_file(embodiment_type):
        if embodiment_type in _embodiment_types:
            robot_file = _embodiment_types[embodiment_type].get("file_path", None)
            if robot_file is not None:
                return robot_file
        
        try:
            manifest = os.path.join(MORPHGEN_RANDOM_ROBOT_PATH, str(args['project_name']), 'random_urdf_config.json')
            with open(manifest, 'r', encoding='utf-8') as file:
                data = json.load(file)
            
            if embodiment_type in data:
                urdf_path = data[embodiment_type].get("urdf_path", None)
                if urdf_path is not None:
                    robot_file = os.path.dirname(urdf_path)
                    return robot_file
            
            raise ValueError(f"Embodiment type '{embodiment_type}' not found in either _embodiment_types or random_urdf_config.json")
            
        except FileNotFoundError:
            raise ValueError(f"Embodiment type '{embodiment_type}' not found in _embodiment_types and random_urdf_config.json file not found")

    if len(embodiment_type) == 1:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["dual_arm"] = False
    elif len(embodiment_type) == 2:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[1])
        args["dual_arm"] = True
    else:
        raise "number of embodiment config parameters should be 1 or 2"

    args["left_embodiment_config"] = get_embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = get_embodiment_config(args["right_robot_file"])

    if args["cross_embodiment"]["random_embodiment"] == True:
        embodiment_name = "random"
    else:
        if len(embodiment_type) == 1:
            embodiment_name = str(embodiment_type[0])
        else:
            embodiment_name = str(embodiment_type[0]) + "+" + str(embodiment_type[1])

    # show config
    print("============= Config =============\n")
    print("\033[95mRandom Background:\033[0m " + str(args["domain_randomization"]["random_background"]))
    if args["domain_randomization"]["random_background"]:
        print(" - Clean Background Rate: " + str(args["domain_randomization"]["clean_background_rate"]))
    print("\033[95mRandom Light:\033[0m " + str(args["domain_randomization"]["random_light"]))
    if args["domain_randomization"]["random_light"]:
        print(" - Crazy Random Light Rate: " + str(args["domain_randomization"]["crazy_random_light_rate"]))
    print("\033[95mRandom Table Height:\033[0m " + str(args["domain_randomization"]["random_table_height"]))

    print("\033[94mHead Camera Config:\033[0m " + str(args["camera"]["head_camera_type"]) + f", " +
          str(args["camera"]["collect_head_camera"]))
    print("\033[94mWrist Camera Config:\033[0m " + str(args["camera"]["wrist_camera_type"]) + f", " +
          str(args["camera"]["collect_wrist_camera"]))
    print("\033[94mEmbodiment Config:\033[0m " + embodiment_name)
    print("\n==================================")

    args["embodiment_name"] = embodiment_name
    args['task_config'] = task_config
    args["save_path"] = os.path.join(args["save_path"], str(args["task_name"]), args["task_config"])
    run(task, args)


def run(TASK_ENV, args):
    try:
        return _run_collection(TASK_ENV, args)
    finally:
        # close_env is per episode; planners must survive that call for reuse.
        # Reap them at collection completion, exceptions and graceful signals.
        TASK_ENV.close_planners()


def _run_collection(TASK_ENV, args):
    args["eval_mode"] = False
    epid, suc_num, fail_num, seed_list = 0, 0, 0, []
    schedule = embodiment_schedule(args)
    robot_ids, per = (None, None) if schedule is None else schedule
    instruction = get_task_instruction(args["task_name"], args.get("task_instruction"))

    print(f"Task Name: \033[34m{args['task_name']}\033[0m")

    # =========== Collect Seed ===========
    os.makedirs(args["save_path"], exist_ok=True)
    cross = args.get("cross_embodiment") or {}
    sim_arm_dis = recorded_sim_arm_dis(args)
    settings_path = os.path.join(args["save_path"], "collection_settings.json")
    if not os.path.exists(settings_path):
        with open(settings_path, "w", encoding="utf-8") as file:
            json.dump(
                {
                    "task_name": args.get("task_name"),
                    "task_config": args.get("task_config"),
                    "project_name": args.get("project_name"),
                    "episode_num": args.get("episode_num"),
                    "embodiment_num": None if robot_ids is None else len(robot_ids),
                    "episodes_per_embodiment": per,
                    "robot_ids": robot_ids,
                    "same_robot": bool(cross.get("same_robot", False)) and not str(args.get("task_name", "")).endswith("single"),
                    "fixed_arm_dis": cross.get("fixed_arm_dis"),
                    "sim_arm_dis": sim_arm_dis,
                    "instruction": instruction,
                    "max_consecutive_fails": None if robot_ids is None else int(cross.get("max_consecutive_fails", 5)),
                    "max_consecutive_fails_after_success": None if robot_ids is None else int(cross.get("max_consecutive_fails_after_success", 10)),
                },
                file,
                indent=2,
            )
            file.write("\n")
    write_fixed_instruction_files(args["save_path"], instruction, args["episode_num"])
    args["fixed_instruction"] = instruction

    fail_streak_limit = None
    later_fail_limit = None
    robot_per_episode = None
    if robot_ids is not None:
        fail_streak_limit = int(cross.get("max_consecutive_fails", 5))
        later_fail_limit = int(cross.get("max_consecutive_fails_after_success", 10))
        if os.path.exists(settings_path):
            with open(settings_path, "r", encoding="utf-8") as file:
                saved_settings = json.load(file)
            changed = False
            if saved_settings.get("max_consecutive_fails") != fail_streak_limit:
                saved_settings["max_consecutive_fails"] = fail_streak_limit
                changed = True
            if saved_settings.get("max_consecutive_fails_after_success") != later_fail_limit:
                saved_settings["max_consecutive_fails_after_success"] = later_fail_limit
                changed = True
            if changed:
                with open(settings_path, "w", encoding="utf-8") as file:
                    json.dump(saved_settings, file, indent=2)
                    file.write("\n")

    if not args["use_seed"]:
        print("\033[93m" + "[Start Seed and Pre Motion Data Collection]" + "\033[0m")
        args["need_plan"] = True

        if os.path.exists(os.path.join(args["save_path"], "seed.txt")):
            with open(os.path.join(args["save_path"], "seed.txt"), "r") as file:
                seed_list = file.read().split()
                if len(seed_list) != 0:
                    seed_list = [int(i) for i in seed_list]
                    suc_num = len(seed_list)
                    epid = seed_list[-1] + 1
            print(f"Exist seed file, Start from: {epid} / {suc_num}")

        robot_cursor, got_on_robot, fail_streak = 0, 0, 0
        pass_start_suc = 0
        if robot_ids is not None:
            robot_per_episode = load_saved_robot_ids(args, seed_list, robot_ids, per)
            saved_cursor = load_collect_cursor(args)
            if saved_cursor is not None:
                robot_cursor = int(saved_cursor["robot_cursor"])
                got_on_robot = int(saved_cursor["got_on_robot"])
                pass_start_suc = int(saved_cursor["pass_start_suc"])
            else:
                robot_cursor, got_on_robot = robot_cursor_state(robot_ids, robot_per_episode, per)
            print(
                f"Robot schedule: next={robot_cursor}/{len(robot_ids)} "
                f"kept={got_on_robot}/{per} first_fail_limit={fail_streak_limit} "
                f"later_fail_limit={later_fail_limit} pass_start={pass_start_suc}"
            )

        strict_quota = bool((args.get("cross_embodiment") or {}).get("strict_robot_quota", False))
        if strict_quota:
            from collections import Counter
            quota_counts = Counter(robot_per_episode)
            if robot_ids is None or len(set(robot_ids)) != len(robot_ids):
                raise ValueError("Strict quota requires a unique scheduled embodiment list")
            if set(quota_counts) - set(robot_ids):
                raise ValueError("Existing data contains an unscheduled embodiment")
            if any(quota_counts[rid] > per for rid in robot_ids):
                raise ValueError("Existing data exceeds per-robot quota")
            robot_cursor, got_on_robot = 0, 0
            pass_start_suc = suc_num

        while suc_num < args["episode_num"]:
            if robot_ids is not None and robot_cursor >= len(robot_ids):
                if suc_num == pass_start_suc:
                    if not strict_quota:
                        print(
                            f"One full pass added no episodes. Stop at {suc_num}, "
                            f"short of {args['episode_num']}."
                        )
                        break
                    print(
                        f"One full pass added no episodes at {suc_num}/{args['episode_num']}; "
                        "strict quota: continue with new seeds for the remaining embodiments.",
                        flush=True,
                    )
                print(
                    f"Pass finished with {suc_num}/{args['episode_num']} episodes. "
                    "Start the next pass from the first robot."
                )
                robot_cursor = 0
                got_on_robot = 0
                fail_streak = 0
                pass_start_suc = suc_num
                write_collect_cursor(args, robot_cursor, got_on_robot, pass_start_suc)
            if robot_ids is not None:
                if strict_quota:
                    got_on_robot = quota_counts[int(robot_ids[robot_cursor])]
                    if got_on_robot >= per:
                        robot_cursor += 1
                        continue
                args["pinned_robot_id"] = int(robot_ids[robot_cursor])
            robot_tag = "" if robot_ids is None else f" robot={int(robot_ids[robot_cursor])}"

            failed = False
            try:
                TASK_ENV.setup_demo(now_ep_num=suc_num, seed=epid, **args)
                TASK_ENV.play_once()

                if TASK_ENV.plan_success and TASK_ENV.check_success():
                    print(f"simulate data episode {suc_num} success! (seed = {epid}{robot_tag})")
                    seed_list.append(epid)
                    if robot_per_episode is not None:
                        robot_per_episode.append(int(robot_ids[robot_cursor]))
                    TASK_ENV.save_traj_data(suc_num)
                    suc_num += 1
                    got_on_robot += 1
                    if strict_quota:
                        quota_counts[int(robot_ids[robot_cursor])] += 1
                        got_on_robot = quota_counts[int(robot_ids[robot_cursor])]
                    fail_streak = 0
                    if robot_ids is not None and got_on_robot >= per:
                        print(
                            f"Robot {robot_ids[robot_cursor]} collected {per} episodes"
                        )
                        robot_cursor += 1
                        got_on_robot = 0
                else:
                    print(f"simulate data episode {suc_num} fail! (seed = {epid}{robot_tag})")
                    fail_num += 1
                    failed = True

                TASK_ENV.close_env()

                if args["render_freq"]:
                    TASK_ENV.viewer.close()
            except PlannerProcessError:
                # Infrastructure failure: preserve this seed and let the queue recover.
                raise
            except (OSError, ImportError):
                # A file/runtime failure must not become an endless task-failure loop.
                raise
            except UnStableError as e:
                print(" -------------")
                print(f"simulate data episode {suc_num} fail! (seed = {epid}{robot_tag})")
                print("Error: ", e)
                print(" -------------")
                fail_num += 1
                failed = True
                TASK_ENV.close_env()

                if args["render_freq"]:
                    TASK_ENV.viewer.close()
                time.sleep(0.3)
            except Exception as e:
                if any(text in str(e).lower() for text in ("cuda driver initialization", "no cuda gpus", "curoboplanner import failed", "cuda error")):
                    # GPU/runtime faults must not consume task-failure quota or seeds.
                    raise
                # stack_trace = traceback.format_exc()
                print(" -------------")
                print(f"simulate data episode {suc_num} fail! (seed = {epid}{robot_tag})")
                print("Error: ", e)
                print(" -------------")
                fail_num += 1
                failed = True
                TASK_ENV.close_env()

                if args["render_freq"]:
                    TASK_ENV.viewer.close()
                time.sleep(1)

            if failed and robot_ids is not None:
                fail_streak += 1
                # First of this 10: skip after 5 consecutive failures.
                # Any later slot, including the last, skips after 10 consecutive
                # failures. Episodes already saved stay on disk.
                if got_on_robot == 0:
                    skip_limit = fail_streak_limit
                    skip_where = f"before the first of {per} episodes"
                else:
                    skip_limit = later_fail_limit
                    skip_where = f"after {got_on_robot}/{per} episodes already saved"
                if fail_streak >= skip_limit:
                    current_robot = int(robot_ids[robot_cursor])
                    note_skipped_robot(args, current_robot, got_on_robot, fail_streak)
                    print(
                        f"Skip robot {current_robot}: {fail_streak} consecutive failures "
                        f"{skip_where} (limit {skip_limit})"
                    )
                    robot_cursor += 1
                    got_on_robot = 0
                    fail_streak = 0

            epid += 1
            write_seed_and_embodiment(args, seed_list, robot_ids, per, robot_per_episode)
            if robot_ids is not None:
                write_collect_cursor(args, robot_cursor, got_on_robot, pass_start_suc)

        print(f"\nComplete simulation, failed \033[91m{fail_num}\033[0m times / {epid} tries \n")
    else:
        print("\033[93m" + "Use Saved Seeds List".center(30, "-") + "\033[0m")
        with open(os.path.join(args["save_path"], "seed.txt"), "r") as file:
            seed_list = file.read().split()
            seed_list = [int(i) for i in seed_list]

    # =========== Collect Data ===========

    TASK_ENV.close_planners()
    args['replay_data'] = True
    
    if args["collect_data"]:
        print("\033[93m" + "[Start Data Collection]" + "\033[0m")

        args["need_plan"] = False
        args["render_freq"] = 0
        args["save_data"] = True

        clear_cache_freq = args["clear_cache_freq"]

        st_idx = 0

        def exist_hdf5(idx):
            file_path = os.path.join(args["save_path"], 'data', f'episode{idx}.hdf5')
            return os.path.exists(file_path)

        while exist_hdf5(st_idx):
            st_idx += 1

        for episode_idx in range(st_idx, len(seed_list)):
            print(f"\033[34mTask name: {args['task_name']}\033[0m")
            if robot_ids is not None:
                if robot_per_episode is None:
                    robot_per_episode = load_saved_robot_ids(args, seed_list, robot_ids, per)
                args["pinned_robot_id"] = int(robot_per_episode[episode_idx])

            TASK_ENV.setup_demo(now_ep_num=episode_idx, seed=seed_list[episode_idx], **args)

            try:
                traj_data = TASK_ENV.load_tran_data(episode_idx)
                args["left_joint_path"] = traj_data["left_joint_path"]
                args["right_joint_path"] = traj_data["right_joint_path"]
                TASK_ENV.set_path_lst(args)
                info = TASK_ENV.play_once()
                if not (TASK_ENV.plan_success and TASK_ENV.check_success()):
                    raise RuntimeError(
                        f"Replay failed the task success check for episode {episode_idx}, "
                        f"seed {seed_list[episode_idx]}. Regenerate this demonstration."
                    )
                if args["task_name"] in lift_success_stable.LIFT_TASKS:
                    info["lift_arm_policy"] = TASK_ENV.lift_success_evidence["arm_policy"]
            except BaseException:
                if TASK_ENV.FRAME_IDX:
                    TASK_ENV.remove_data_cache()
                raise
            finally:
                TASK_ENV.close_env(clear_cache=((episode_idx + 1) % clear_cache_freq == 0))

            info_file_path = Path(args["save_path"]) / "scene_info.json"
            info_db = {}
            if info_file_path.exists():
                with info_file_path.open(encoding="utf-8") as file:
                    info_db = json.load(file)
            info_db[f"episode_{episode_idx}"] = info
            with info_file_path.open("w", encoding="utf-8") as file:
                json.dump(info_db, file, ensure_ascii=False, indent=4)

            TASK_ENV.merge_pkl_to_hdf5_video()
            TASK_ENV.remove_data_cache()


if __name__ == "__main__":
    import signal
    def _stop_collection(signum, _frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, _stop_collection)

    from scripts.test_render import Sapien_TEST
    Sapien_TEST()

    import torch.multiprocessing as mp
    mp.set_start_method("spawn", force=True)

    parser = ArgumentParser()
    parser.add_argument("task_name", type=str)
    parser.add_argument("task_config", type=str)
    parser = parser.parse_args()
    task_name = parser.task_name
    task_config = parser.task_config

    main(task_name=task_name, task_config=task_config)
