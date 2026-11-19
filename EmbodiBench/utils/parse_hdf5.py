import h5py


def parse_img_array(data):
    """Decode an image sequence to RGB using the benchmark codec."""
    from XPolicyLab.utils.process_data import decode_image_bit
    return decode_image_bit(data)


def h5_to_dict(node):
    result = {}
    for name, item in node.items():
        if isinstance(item, h5py.Dataset):
            data = item[()]
            if "rgb" in name or (name == "colors" and node.parent.name.rsplit("/", 1)[-1] == "vision"):
                result[name] = parse_img_array(data)
            else:
                result[name] = data
        elif isinstance(item, h5py.Group):
            # 递归处理子 group
            result[name] = h5_to_dict(item)
    # 如果你还想把 attributes 一并读进来，可以：
    if hasattr(node, "attrs") and len(node.attrs) > 0:
        result["_attrs"] = dict(node.attrs)
    return result


def read_hdf5(file_path):
    with h5py.File(file_path, "r") as f:
        data_dict = h5_to_dict(f)
    return data_dict
