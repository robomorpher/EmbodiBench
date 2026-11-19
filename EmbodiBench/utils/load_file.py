import yaml
import json
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np
import io
import pickle
from typing import Iterable, List, Union, Tuple

def list_index_dirs(project_root: str | Path, numeric_only: bool = True) -> List[Path]:
    root = Path(project_root).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"{root} is not a directory")

    index_dirs: list[Path] = []
    for category_dir in root.iterdir():
        if not category_dir.is_dir():
            continue
        for idx_dir in category_dir.iterdir():
            if not idx_dir.is_dir():
                continue
            name = idx_dir.name
            if (not numeric_only) or name.isdigit():
                index_dirs.append(idx_dir.resolve())

    index_dirs = sorted(set(index_dirs), key=lambda p: str(p))
    return index_dirs

def file_exists(file_path):
    return Path(file_path).is_file()

def load_yaml(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

def load_txt(file_path):
    p = Path(file_path)
    with p.open("r", encoding="utf-8") as f:
        return f.read()

def load_json(file_path):
    p = Path(file_path)
    with p.open("r", encoding="utf-8") as f:
        s = f.read().strip()
        if s == "":
            return {}
        return json.loads(s)

def load_img(file, mode: str = "RGB", as_array: bool = False, dtype=None, normalize: bool = False):
    need_close = False
    if isinstance(file, (str, Path)):
        f = open(file, "rb")
        need_close = True
    elif isinstance(file, (bytes, bytearray)):
        f = io.BytesIO(file)
    else:
        f = file

    try:
        img = Image.open(f)
        img.load()
        img = ImageOps.exif_transpose(img)
        if mode:
            img = img.convert(mode)

        if as_array:
            arr = np.array(img, dtype=dtype)
            if normalize:
                if dtype is None or np.issubdtype(arr.dtype, np.integer):
                    arr = arr.astype(np.float32)
                arr = arr / 255.0
            return arr
        else:
            return img
    finally:
        if need_close:
            f.close()

def load_pkl(file_path):
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"No such file: {path}")

    with open(path, "rb") as f:
        try:
            return pickle.load(f) 
        except TypeError:
            f.seek(0)
            return pickle.load(f, encoding="latin1")  