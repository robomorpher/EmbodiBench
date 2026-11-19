# EmbodiBench

EmbodiBench is a simulation benchmark for collecting demonstrations and evaluating manipulation policies across robot arm designs. MorphGen generates the arms, and XPolicyLab connects policies to the simulator. [Paper](https://arxiv.org/abs/2611.24816) · [MorphGen](https://github.com/robomorpher/MorphGen) · [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab)

## Tasks

| Task | Single arm | Two arms on the same side | Two arms on opposite sides |
| --- | --- | --- | --- |
| Lift | `lift_single` | `lift_dual_ss` | `lift_dual_os` |
| Pick | `pick_single` | `pick_dual_ss` | `pick_dual_os` |
| Stack | `stack_single` | `stack_dual_ss` | `stack_dual_os` |
| Push | — | `push_dual_ss` | — |

## Installation

Use Linux with an NVIDIA GPU, a CUDA toolkit with `nvcc`, and working Vulkan and EGL drivers. The installer uses the active Python 3.10 Conda environment named `EmbodiBench`.

```bash
git clone --recurse-submodules https://github.com/robomorpher/EmbodiBench.git
cd EmbodiBench
conda create -n EmbodiBench --override-channels -c conda-forge python=3.10 pip ffmpeg
conda activate EmbodiBench
bash scripts/_install.sh
python -m pip install -e .
bash scripts/_download_assets.sh
```

If you cloned the repository without its submodules, run `git submodule update --init --recursive` before installing.

## Collect demonstrations

From the EmbodiBench root, generate ten arms with six or seven joints and sample 100 arm pairs. This example uses two CPU workers and GPU 0. Choose an unused project name for each new set of arms.

```bash
bash gen_pipeline.sh demo 10 6 7 2 100 0
bash env_cfg/task_config/create_task_config.sh demo
```

Set the following two fields in `env_cfg/task_config/demo.yml` to collect one demonstration using the generated arms.

```yaml
project_name: demo
episode_num: 1
```

Run the same-side dual-arm Lift task on GPU 0. The first demonstration is saved to `data/lift_dual_ss/demo/data/episode0.hdf5`.

```bash
bash collect_data.sh lift_dual_ss demo 0
```

## Evaluate a policy

Launch evaluation from `XPolicyLab/policy/<policy_name>/`. Choose a policy that accepts the URDFs and joint names for each episode. [XPolicyLab policies](https://github.com/XPolicyLab/XPolicyLab/tree/main/policy)

For RoboMorpher, install the adapter under `XPolicyLab/policy/RoboMorpher/` and follow its README to set up the `RoboMorpher` Conda environment and the `vla_robomorpher` checkpoint for seed 42. From the EmbodiBench root, run one episode on the `demo` collection with the policy on GPU 0 and the simulator on GPU 1.

```bash
cd XPolicyLab/policy/RoboMorpher
ROBOMORPHER_TEST_NUM=1 bash eval.sh EmbodiBench lift_dual_ss vla_robomorpher demo joint 42 \
  0 1 RoboMorpher EmbodiBench demo
```

The first `demo` is the adapter’s environment label. The final `demo` tells the simulator to load `env_cfg/task_config/demo.yml`.

## License

EmbodiBench is released under the [MIT License](LICENSE). External assets and dependencies retain their original licenses.
