import json
import re
from typing import List, Dict, Any
from pathlib import Path
import argparse
import random
import yaml

DESCRIPTION_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DESCRIPTION_DIR.parent


def extract_placeholders(instruction: str) -> List[str]:
    """Extract all placeholders of the form {X} from an instruction."""
    placeholders = re.findall(r"{([^}]+)}", instruction)
    return placeholders

def filter_instructions(instructions: List[str], episode_params: Dict[str, str]) -> List[str]:
    """
    Filter instructions to only include those that have all placeholders
    matching the available episode parameters. No more, no less.
    Also accept instructions that don't contain arm placeholder {[a-z]}.
    """
    filtered_instructions = []
    random.shuffle(instructions)

    for instruction in instructions:
        placeholders = extract_placeholders(instruction)
        # Remove {} from episode_params keys for comparison
        stripped_episode_params = {key.strip("{}"): value for key, value in episode_params.items()}

        # Get all arm-related parameters (single lowercase letters)
        arm_params = {key for key in stripped_episode_params.keys() if len(key) == 1 and "a" <= key <= "z"}
        non_arm_params = set(stripped_episode_params.keys()) - arm_params

        # Accept if we have exact match OR if the only missing parameters are arm parameters
        if set(placeholders) == set(stripped_episode_params.keys()) or (
                # Special case: accept if the only difference is missing arm parameters
                arm_params and set(placeholders).union(arm_params) == set(stripped_episode_params.keys()) and
                not arm_params.intersection(set(placeholders))):
            filtered_instructions.append(instruction)

    return filtered_instructions


def _replace_placeholders(instruction: str, episode_params: Dict[str, str], split: str) -> str:
    for raw_key, value in episode_params.items():
        key = raw_key.strip("{}")
        placeholder = "{" + key + "}"
        if placeholder not in instruction:
            continue

        reference = value.replace("\\", "/")
        json_path = DESCRIPTION_DIR / "objects_description" / (reference + ".json")
        if json_path.is_file():
            with json_path.open(encoding="utf-8") as stream:
                data = json.load(stream)
            descriptions = data.get(split) or data.get("seen")
            if not descriptions:
                raise ValueError(f"No {split} descriptions in {json_path}")
            value = "the " + random.choice(descriptions)
        elif "/" in reference:
            raise FileNotFoundError(f"Missing object description: {json_path}")
        elif len(key) == 1 and "a" <= key <= "z":
            value = f"the {value} arm"
        instruction = instruction.replace(placeholder, value)
    return instruction


def replace_placeholders(instruction: str, episode_params: Dict[str, str]) -> str:
    return _replace_placeholders(instruction, episode_params, "seen")


def replace_placeholders_unseen(instruction: str, episode_params: Dict[str, str]) -> str:
    return _replace_placeholders(instruction, episode_params, "unseen")


def load_task_instructions(task_name: str) -> Dict[str, Any]:
    path = DESCRIPTION_DIR / "task_instruction" / f"{task_name}.json"
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def load_scene_info(task_name: str, setting: str, scene_info_path: str) -> Dict[str, Dict]:
    path = REPO_ROOT / scene_info_path / task_name / setting / "scene_info.json"
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def extract_episodes_from_scene_info(scene_info: Dict) -> List[Dict[str, str]]:
    """Extract episode parameters from scene_info."""
    episodes = []
    for episode_data in scene_info.values():
        if "info" in episode_data:
            episodes.append(episode_data["info"])
        else:
            episodes.append(dict())
    return episodes


def save_episode_descriptions(task_name: str, setting: str, generated_descriptions: List[Dict], data_root="data"):
    """Save generated descriptions to output files."""
    output_dir = REPO_ROOT / data_root / task_name / setting / "instructions"
    output_dir.mkdir(parents=True, exist_ok=True)

    for episode_desc in generated_descriptions:
        episode_index = episode_desc["episode_index"]
        output_file = output_dir / f"episode{episode_index}.json"

        with output_file.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "seen": episode_desc.get("seen", []),
                    "unseen": episode_desc.get("unseen", []),
                },
                f,
                indent=2,
            )

def generate_episode_descriptions(task_name: str, episodes: List[Dict[str, str]], max_descriptions: int = 1000000):
    """
    Generate descriptions for episodes by replacing placeholders in instructions with parameter values.
    For each episode, filter instructions that have matching placeholders and generate up to
    max_descriptions by replacing placeholders with parameter values.
    Now also generates unseen descriptions.
    """
    # Load task instructions
    task_data = load_task_instructions(task_name)
    seen_instructions = task_data.get("seen", [])
    unseen_instructions = task_data.get("unseen", [])

    # Store generated descriptions for each episode
    all_generated_descriptions = []

    # Process each episode
    for i, episode in enumerate(episodes):
        # Filter instructions that have all placeholders matching episode parameters
        filtered_seen_instructions = filter_instructions(seen_instructions, episode)
        filtered_unseen_instructions = filter_instructions(unseen_instructions, episode)

        if filtered_seen_instructions == [] and filtered_unseen_instructions == []:
            print(f"Episode {i}: No valid instructions found")
            continue

        # Generate seen descriptions by replacing placeholders
        seen_episode_descriptions = []
        flag_seen = True
        while (len(seen_episode_descriptions) < max_descriptions and flag_seen and filtered_seen_instructions):
            
            for instruction in filtered_seen_instructions:
                if len(seen_episode_descriptions) >= max_descriptions:
                    flag_seen = False
                    break
                description = replace_placeholders(instruction, episode)
                seen_episode_descriptions.append(description)

        # Generate unseen descriptions by replacing placeholders
        unseen_episode_descriptions = []
        flag_unseen = True
        while (len(unseen_episode_descriptions) < max_descriptions and flag_unseen and filtered_unseen_instructions):
            for instruction in filtered_unseen_instructions:
                if len(unseen_episode_descriptions) >= max_descriptions:
                    flag_unseen = False
                    break
                description = replace_placeholders_unseen(instruction, episode)
                unseen_episode_descriptions.append(description)

        all_generated_descriptions.append({
            "episode_index": i,
            "seen": seen_episode_descriptions,
            "unseen": unseen_episode_descriptions,
        })

    return all_generated_descriptions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate episode descriptions by replacing placeholders")
    parser.add_argument(
        "task_name",
        type=str,
        help="Name of the task (JSON file name without extension)",
    )
    parser.add_argument(
        "setting",
        type=str,
        help="Setting name used to construct the data directory path",
    )
    parser.add_argument(
        "max_num",
        type=int,
        default=100,
        help="Maximum number of descriptions per episode",
    )

    args = parser.parse_args()
    setting_file = REPO_ROOT / "env_cfg" / "task_config" / f"{args.setting}.yml"
    with setting_file.open(encoding="utf-8") as f:
        data_root = yaml.safe_load(f).get("save_path", "data")

    scene_info = load_scene_info(args.task_name, args.setting, data_root)
    episodes = extract_episodes_from_scene_info(scene_info)

    # Generate descriptions
    results = generate_episode_descriptions(args.task_name, episodes, args.max_num)

    # Save results to output files
    save_episode_descriptions(args.task_name, args.setting, results, data_root)
    print("Successfully Saved Instructions")
