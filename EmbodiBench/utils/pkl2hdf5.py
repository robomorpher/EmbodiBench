from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import json
import h5py
import pickle
import numpy as np
import os
from .images_to_video import images_to_video

CAMERA_MAP = {
    "head_camera": "cam_head",
    "left_camera": "cam_left_wrist",
    "right_camera": "cam_right_wrist",
    "front_camera": "cam_third_view",
}

def _ensure_2d(values):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 1:
        values = values[:, None]
    return values


def _to_4x4(values):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 2 and values.shape == (3, 4):
        result = np.eye(4, dtype=np.float32)
        result[:3, :4] = values
        return result
    if values.ndim == 3 and values.shape[1:] == (3, 4):
        result = np.repeat(np.eye(4, dtype=np.float32)[None], len(values), axis=0)
        result[:, :3, :4] = values
        return result
    return values


def parse_dict_structure(data):
    if isinstance(data, dict):
        parsed = {}
        for key, value in data.items():
            if isinstance(value, dict):
                parsed[key] = parse_dict_structure(value)
            elif isinstance(value, np.ndarray):
                parsed[key] = []
            else:
                parsed[key] = []
        return parsed
    else:
        return []


def append_data_to_structure(data_structure, data):
    for key in data_structure:
        if key in data:
            if isinstance(data_structure[key], list):
                # 如果是叶子节点，直接追加数据
                data_structure[key].append(data[key])
            elif isinstance(data_structure[key], dict):
                # 如果是嵌套字典，递归处理
                append_data_to_structure(data_structure[key], data[key])


def load_pkl_file(pkl_path):
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    return data


@contextmanager
def _atomic_episode_file(path):
    """Expose the episode to resume checks only after HDF5 closes successfully."""
    destination = Path(path)
    with TemporaryDirectory(dir=destination.parent, prefix=".episode-") as staging:
        temporary = Path(staging) / destination.name
        with h5py.File(temporary, "w") as handle:
            yield handle
        os.replace(temporary, destination)


def write_native_hdf5(hdf5_path, data_list, *, instructions, frequency):
    """Write one episode from the in-memory frames, using the RoboTwin key layout.

    state drops the last frame. action drops the first frame.
    """
    from XPolicyLab.utils.process_data import images_encoding

    joints = data_list["joint_action"]
    endposes = data_list.get("world_endpose") or data_list.get("endpose") or {}
    observations = data_list["observation"]
    if "left_arm" not in joints:
        raise ValueError("joint_action is missing left_arm")
    count = len(joints["left_arm"])
    if count < 2:
        raise ValueError("At least two frames are required to create state/action pairs")
    instruction_values = [str(value) for value in (instructions or []) if str(value)]
    if not instruction_values:
        raise ValueError("instructions is empty")
    if frequency is None:
        raise ValueError("frequency is missing")

    with _atomic_episode_file(hdf5_path) as handle:
        string_dtype = h5py.string_dtype(encoding="utf-8")
        handle.attrs["source_format"] = "EmbodiBench"
        handle.attrs["source_path"] = "native_collection"
        handle.create_dataset("data_format_version", data="v1.0", dtype=string_dtype)
        handle.create_dataset(
            "instructions",
            data=json.dumps(instruction_values, ensure_ascii=False),
            dtype=string_dtype,
        )
        handle.create_group("additional_info").create_dataset(
            "frequency", data=np.asarray(int(frequency), dtype=np.int32)
        )

        state = handle.create_group("state")
        action = handle.create_group("action")
        for source_name, target_name in (
            ("left_arm", "left_arm_joint_states"),
            ("left_gripper", "left_ee_joint_states"),
            ("right_arm", "right_arm_joint_states"),
            ("right_gripper", "right_ee_joint_states"),
        ):
            if source_name not in joints:
                continue
            values = _ensure_2d(joints[source_name])
            if len(values) != count:
                raise ValueError(f"{source_name} has {len(values)} frames, expected {count}")
            state.create_dataset(target_name, data=values[:-1])
            action.create_dataset(target_name, data=values[1:])

        for source_name, target_name in (
            ("left_endpose", "left_ee_poses"),
            ("right_endpose", "right_ee_poses"),
        ):
            if source_name not in endposes:
                continue
            values = _ensure_2d(endposes[source_name])
            if len(values) != count:
                raise ValueError(f"{source_name} has {len(values)} frames, expected {count}")
            state.create_dataset(target_name, data=values[:-1])
            action.create_dataset(target_name, data=values[1:])

        vision = handle.create_group("vision")
        for source_name, target_name in CAMERA_MAP.items():
            if source_name not in observations or "rgb" not in observations[source_name]:
                continue
            source_camera = observations[source_name]
            colors = source_camera["rgb"][:-1]
            if len(source_camera["rgb"]) != count:
                raise ValueError(f"{source_name} rgb has {len(source_camera['rgb'])} frames, expected {count}")
            raw = np.asarray(colors)
            encoded, max_len = images_encoding(raw)
            target_camera = vision.create_group(target_name)
            target_camera.create_dataset("colors", data=np.asarray(encoded, dtype=f"S{max_len}"))
            target_camera.create_dataset("shape", data=np.asarray(raw[0].shape, dtype=np.int32))

            intrinsic = source_camera.get("intrinsic_cv", source_camera.get("intrinsic_matrix"))
            if intrinsic is not None:
                intrinsic = np.asarray(intrinsic)
                if len(intrinsic) != count:
                    raise ValueError(f"{source_name} intrinsics have {len(intrinsic)} frames, expected {count}")
                target_camera.create_dataset("intrinsic_matrix", data=intrinsic[:-1])

            extrinsic = source_camera.get("cam2world_gl")
            if extrinsic is None:
                extrinsic = source_camera.get("extrinsics_matrix")
            if extrinsic is not None:
                extrinsic = _to_4x4(extrinsic)
                if len(extrinsic) != count:
                    raise ValueError(f"{source_name} extrinsics have {len(extrinsic)} frames, expected {count}")
                target_camera.create_dataset("extrinsics_matrix", data=extrinsic[:-1])
    return count - 1


def pkl_files_to_hdf5_and_video(pkl_files, hdf5_path, video_path, *, instructions=None, frequency=15):
    data_list = parse_dict_structure(load_pkl_file(pkl_files[0]))
    for pkl_file_path in pkl_files:
        pkl_file = load_pkl_file(pkl_file_path)
        append_data_to_structure(data_list, pkl_file)

    images_to_video(np.array(data_list["observation"]["head_camera"]["rgb"]), out_path=video_path)
    write_native_hdf5(
        hdf5_path,
        data_list,
        instructions=instructions,
        frequency=frequency,
    )


def process_folder_to_hdf5_video(folder_path, hdf5_path, video_path, *, instructions=None, frequency=15):
    pkl_files = []
    for fname in os.listdir(folder_path):
        if fname.endswith(".pkl") and fname[:-4].isdigit():
            pkl_files.append((int(fname[:-4]), os.path.join(folder_path, fname)))

    if not pkl_files:
        raise FileNotFoundError(f"No valid .pkl files found in {folder_path}")

    pkl_files.sort()
    pkl_files = [f[1] for f in pkl_files]

    expected = 0
    for f in pkl_files:
        num = int(os.path.basename(f)[:-4])
        if num != expected:
            raise ValueError(f"Missing file {expected}.pkl")
        expected += 1

    pkl_files_to_hdf5_and_video(
        pkl_files,
        hdf5_path,
        video_path,
        instructions=instructions,
        frequency=frequency,
    )
