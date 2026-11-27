# CATT-ASD Reproduction

The student model, training scripts and evaluation scripts are in `proposed/`. This directory also preserves the MSSG baseline and feature-extraction code used by the study. See the [upstream README](MSSG_UPSTREAM.md) for the original MSSG attribution and the [experiment plan](CATT_ASD_EXPERIMENT_PLAN.md) for the run order.

## Set up the lab environment

The manuscript runs used Python 3.10, PyTorch `2.1.2+cu121` and an RTX 4080 SUPER. [requirements-lab.txt](requirements-lab.txt) records the observed packages. Install the corresponding PyTorch and torchvision builds for your platform, then use the lab package snapshot to match the other dependencies. `requirements.txt` records the upstream MSSG requirements.

## Restore the feature caches

Download the study's CATT-ASD caches from the Hugging Face dataset with authorized access and place them under this directory as follows:

| Relative path | Use |
| --- | --- |
| `realtime/cached_chunks/` | AVA training windows, including the teacher targets |
| `realtime/val_cached_chunks/` | AVA validation windows and decision-threshold calibration |
| `realtime/columbia_cached_chunks/` | Held-out Columbia evaluation windows |

Keep the original chunk filenames. Run the checks from `catt-asd/`:

```bash
bash run_catt_plan.sh audit-caches
bash run_catt_plan.sh audit-columbia-cache
```

The private dataset identifier and revision can be recorded separately for authorized users. The three restored caches let you run the student pipeline without re-extracting features from video.

## Train or evaluate a saved student

For fresh runs, `multi-selected` trains the final and cross-entropy-only variants with seeds 42, 123 and 2026. `required-experiments` evaluates those runs, trains the two reported architecture ablations and produces the causality and synchronization reports. The summary step also uses the baseline prediction CSVs. Recreate the baselines using the instructions below or restore the original baseline predictions before running it.

To restore the baseline predictions from the study's MSSG checkout:

```bash
git -C /path/to/MSSG archive 2210ecc198d979e99d9f2bd33885867aef53a89e realtime/baseline_runs \
  | tar -x -f -
```

```bash
bash run_catt_plan.sh multi-selected
bash run_catt_plan.sh required-experiments
```

To use the exact trained weights, restore `realtime/experiments/` from an authorized checkout of the study's MSSG fork. The following command also restores the weights needed for the MSSG baseline and feature extraction. Run it from `catt-asd/`:

```bash
git -C /path/to/MSSG archive 2210ecc198d979e99d9f2bd33885867aef53a89e \
  realtime/experiments predata/pretrain_model \
  exps/graph_training/graph_2000/chckpoint_best.pt model/faceDetector/s3fd/sfd_face.pth \
  | tar -x -f -
```

The reported runs use `best_ava.pt` and the corresponding `run_manifest.json` in each run folder. Compare each checkpoint's SHA-256 hash with the saved AVA evaluation summaries under [`reference-results/realtime/catt_results/`](reference-results/realtime/catt_results/). To evaluate a saved run directly:

```bash
python3 proposed/evaluate_student_checkpoint.py --run-name ce_mse_alpha_08_seed_42 --dataset ava
python3 proposed/evaluate_student_checkpoint.py --run-name ce_mse_alpha_08_seed_42 --dataset columbia
```

## Baselines and frozen results

- **MSSG** uses the restored AVA validation and Columbia caches with the pretrained models and graph checkpoint. Run `bash run_catt_plan.sh evaluate-mssg-ava` and `bash run_catt_plan.sh evaluate-mssg-columbia`.
- **LR-ASD** uses a separate `LR-ASD` checkout at `1b6dcd2d8fc2895683de6508ec6294ec47d388ca`, its `weight/pretrain_AVA.model`, and the prepared AVA and Columbia face and audio clips. See `resolve_inputs` in [evaluate_lrasd_streaming.py](proposed/evaluate_lrasd_streaming.py) for the expected locations. The published run records include the baseline checkpoint hashes.
- [Frozen CATT-ASD summary](reference-results/realtime/analysis/catt_remaining_experiments_summary.json), [baseline summaries](reference-results/realtime/baseline_runs/), and [training manifests and logs](reference-results/realtime/revision_evidence/) provide the manuscript reference results. New runs write under `realtime/`.
