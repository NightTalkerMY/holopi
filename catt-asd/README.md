# CATT-ASD Reproduction

The student model, training scripts and evaluation scripts are in `proposed/`. This directory also preserves the MSSG baseline and feature-extraction code used by the study. See the [upstream README](MSSG_UPSTREAM.md) for the original MSSG attribution and the [experiment plan](CATT_ASD_EXPERIMENT_PLAN.md) for the run order.

## Set up the lab environment

The manuscript runs used Python 3.10, PyTorch `2.1.2+cu121` and an RTX 4080 SUPER. [requirements-lab.txt](requirements-lab.txt) records the observed packages. Install the corresponding PyTorch and torchvision builds for your platform, then use the lab package snapshot to match the other dependencies. `requirements.txt` records the upstream MSSG requirements.

## Restore the feature caches

Request the study's feature caches from the corresponding HoloPi author. With authorized access, download them from the study's Hugging Face dataset and place them under this directory as follows:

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

## Reproduce the MSSG baseline

For the reported 50-frame evaluation, request the **AVA validation** cache (`realtime/val_cached_chunks/`) and **Columbia** cache (`realtime/columbia_cached_chunks/`) from the corresponding HoloPi author. Restore `predata/pretrain_model/` and `exps/graph_training/graph_2000/chckpoint_best.pt` using the archive command above. These caches and weights are sufficient to rerun MSSG on both datasets.

```bash
bash run_catt_plan.sh evaluate-mssg-ava
bash run_catt_plan.sh evaluate-mssg-columbia
```

## Reproduce the LR-ASD baseline

Clone the [original LR-ASD GitHub repository](https://github.com/Junhua-Liao/LR-ASD) as a sibling of `catt-asd/`. The pinned checkout includes the pretrained `weight/pretrain_AVA.model` used in this study.

```bash
git clone https://github.com/Junhua-Liao/LR-ASD.git ../LR-ASD
git -C ../LR-ASD checkout --detach 1b6dcd2d8fc2895683de6508ec6294ec47d388ca
```

The checkpoint SHA-256 is `85e6c77fc981595234790d1e128ebb60352d37726b2445e0ef8891e2512fe9e3`.

LR-ASD runs its own audio and visual encoders. Regenerate the face crops and matching audio from the original AVA and Columbia inputs using the MSSG-derived preprocessing included in `catt-asd/`. Run these commands from that directory. The lab workflow used Windows Git Bash with FFmpeg and `gdown`. The Columbia downloader also needs `yt-dlp`.

```bash
bash data_prep.sh 0
bash run_catt_plan.sh download-columbia
bash columbia/data_prep_columbia.sh 0
bash columbia/data_prep_columbia.sh 1
```

AVA stage 0 downloads and prepares the face and audio clips. The Columbia commands download the recording and labels, apply the study's label corrections, and build the clips and loader CSV. The LR-ASD evaluation consumes these paths:

| Dataset | Face crops | Audio clips | Loader |
| --- | --- | --- | --- |
| AVA validation | `data/AVA/clips_videos/val/` | `data/AVA/clips_audios/val/` | `data/AVA/csv/val_loader.csv` |
| Columbia | `data/Columbia/clips_videos/train/` | `data/Columbia/clips_audios/train/` | `data/Columbia/csv/train_loader.csv` |

`train` is the Columbia preprocessing folder name. Columbia is held out for evaluation in this protocol. The later multiscale feature-extraction stages are unnecessary for LR-ASD.

```bash
bash run_catt_plan.sh evaluate-lrasd-ava
bash run_catt_plan.sh evaluate-lrasd-columbia
```

## Frozen results

The [CATT-ASD summary](reference-results/realtime/analysis/catt_remaining_experiments_summary.json), [baseline summaries](reference-results/realtime/baseline_runs/), and [training manifests and logs](reference-results/realtime/revision_evidence/) provide the manuscript reference results. New runs write under `realtime/`.
