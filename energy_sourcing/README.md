# Electricity sourcing for GPU training

Each policy runs 180 TinyStories-260K jobs on one GPU. Each job starts with new weights and trains for four epochs. Seeds 1337–1516 pair the initial weights and data order across policies.

## Run the five policies

Complete the [GPU setup and corpus preparation](../README.md#set-up) first. Run the following commands from the repository root. The example uses five idle GPUs, one per policy.

| Policy ID | Policy | Batch size | Electricity source |
|---|---|---|---|
| 0 | Grid | 128 | Utility grid |
| 1 | Market | 128 | 30% renewable power under a fixed-price agreement, 70% grid |
| 2 | Market+DR (PV) | Adaptive | Renewable purchases limited by available PV, plus grid power |
| 3 | Market+DR (firm) | Adaptive | Renewable purchases available on demand, plus grid power |
| 4 | Co-location (LYA) | Adaptive | On-site PV with grid backup |

```bash
export PYTHONPATH="$PWD/training${PYTHONPATH:+:$PYTHONPATH}"
c++ -O3 -std=c++17 -shared -fPIC energy_sourcing/field.cpp energy_sourcing/native/controller.cpp -o energy_sourcing/field.so
for policy in 0 1 2 3 4; do
    uuid=$(nvidia-smi -i "$policy" --query-gpu=uuid --format=csv,noheader) || break
    CUDA_VISIBLE_DEVICES="$uuid" python energy_sourcing/train_field.py "$policy" "$uuid" &
done
wait
```

For a single GPU, follow the [one-policy example](../README.md#train-under-an-electricity-sourcing-policy) and run the policy IDs sequentially. Each policy needs a fresh `energy_sourcing/results/gpu<ID>/` directory. The directory number is the policy ID. The physical device UUID is in `run.json`.

## Read the measurements

| File in each run directory | Contents |
|---|---|
| `status.json` | Current progress and final totals after 720 epochs |
| `epochs.jsonl` | Batch sizes, losses, durations, energy use, electricity cost and emissions by epoch |
| `power.csv` | Timestamped GPU power, energy readings and interval accounting |
| `task_001/` through `task_180/` | Initial evaluations, checkpoints and completion records |

The [archived GPU runs](raw/) contain epoch logs and compressed power records. [Policy totals](totals.csv) cover each run through the end of its last epoch.

## Match GPU use to electricity supply

The training program reads GPU power and energy through the NVIDIA Management Library (NVML) every 0.5 seconds and at training phase boundaries. The energy totals cover the GPU alone.

Each run aligns its first reading with 08:00 Shenzhen time on March 14, 2026 in the [historical OpenCEM series](protocol.json). Measured elapsed time advances the series continuously across jobs. For each interval, the program allocates demand by source and calculates cost and market-based emissions using the [source rates](tariff/parameters.json).

Both Market+DR policies use the same renewable procurement budget, a duration-weighted average error target of 0.24 and a time target of 160 hours. The [controller](environment.py) updates the three multipliers after each epoch.
