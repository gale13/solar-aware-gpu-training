# Sustainable AI Operations

Train TinyStories-260K on an NVIDIA GPU, measure how batch size affects training, and compare five ways to supply electricity to the same workload. The project also includes a simulator calibrated from GPU measurements for studying batch-size policies across 240 days of solar generation.

## Set up

Run the commands below from the repository root with Python 3.11. The policy experiments use a C++17 compiler.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python setup_inputs.py
```

For GPU training and profiling, use Linux with an available NVIDIA GPU, `nvidia-smi`, and `curl` or `aria2c`. Install [PyTorch with CUDA support](https://pytorch.org/get-started/locally/) in this environment. The experiments used GeForce RTX 5090 GPUs with 32 GB of memory.

```bash
python -m pip install sentencepiece nvidia-ml-py
export PYTHONPATH="$PWD/training${PYTHONPATH:+:$PYTHONPATH}"
python -m stories260k.prepare energy_sourcing/corpus
```

This downloads [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) and packs it with the bundled 512-token vocabulary. Both GPU experiments use the same prepared corpus. Repeat the `export` command in each training shell.

## Train under an electricity sourcing policy

Each policy trains 180 jobs from scratch, four epochs per job. The training program records loss, elapsed time and GPU energy use. It matches measured demand to a common historical OpenCEM solar trace and applies the electricity prices and emissions factors for each source.

Compile the controller once, then run one policy. This example runs Co-location on GPU 0.

```bash
c++ -O3 -std=c++17 -shared -fPIC energy_sourcing/field.cpp energy_sourcing/native/controller.cpp -o energy_sourcing/field.so
gpu_uuid=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
CUDA_VISIBLE_DEVICES="$gpu_uuid" python energy_sourcing/train_field.py 4 "$gpu_uuid"
```

The first argument selects the policy. Use `0` for Grid, `1` for Market, `2` for Market+DR (PV), `3` for Market+DR (firm), or `4` for Co-location (LYA). The UUID selects the physical GPU. See the [five-policy run instructions](energy_sourcing/README.md) for parallel execution and output files.

## Profile training from scratch

Run the following example on an idle GPU. It trains 30 jobs at batch size 128. Repeat with 32, 64, 256 and 512 to collect all 600 epoch records. The same job number uses the same seed across batch sizes.

```bash
gpu_uuid=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
CUDA_VISIBLE_DEVICES="$gpu_uuid" python -m stories260k.train energy_sourcing/corpus 128 "$gpu_uuid"
```

The example writes `epochs.csv`, power samples and per-job checkpoints to `energy_sourcing/corpus/results/batch_128/`. Rerun the same command to resume an interrupted profile. The [training configuration](training/stories260k/config.json) defines the model, seeds and optimizer.

## Rerun the policy comparisons on CPU

After the base setup, use the supplied training models and noise samples. Each command reruns the policies and compares the outcomes with the archived records.

| Experiment | Command |
|---|---|
| Five sourcing policies, 180 jobs and 1,024 paired runs on the same solar trace | `python energy_sourcing/replay.py` |
| Batch-size policies and parameter sweeps for one day | `python training_intensity/replay.py --date 2026-01-01 --workers 1` |
| All 240 days, 30 jobs per day | `python training_intensity/replay.py --workers 4` |

## Data and results

| Experiment | Inputs and measurements | Results |
|---|---|---|
| GPU electricity sourcing | [Power and epoch logs](energy_sourcing/raw/) · [Protocol](energy_sourcing/protocol.json) · [Tariffs and emissions factors](energy_sourcing/tariff/parameters.json) | [GPU runs by policy](energy_sourcing/totals.csv) · [Simulator runs](energy_sourcing/simulator_runs.csv.gz) |
| GPU profiling | [Epoch measurements](gpu_calibration/raw/epochs.csv) · [Initial losses](gpu_calibration/raw/baselines.json) | [Predictors](gpu_calibration/models.json) · [Joint noise samples](gpu_calibration/noise_library.csv) · [Held-out results](gpu_calibration/heldout/) |
| Batch-size policies | [PV records](pv/opencem_pv/data/) · [Dates, seeds and policy settings](training_intensity/protocol.json) | [Daily results](training_intensity/days/) · [Summary tables](training_intensity/tables/) |
| Rooftop testbed | [PV and grid measurements](pv_testbed/inverter2_2025-09-05.csv) | [Testbed and power curves](plots/rooftop_solar_testbed.png) |

[Figures](plots/) · [OpenCEM data and attribution](pv/UPSTREAM_NOTICE.md) · [llama2.c model license](training/stories260k/upstream/LICENSE)
