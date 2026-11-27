# DART Experiment Code

## Implemented

- `record_continuous_session.py`: records raw video, timestamps, hand-presence flags, bounding boxes and MediaPipe landmarks without using any trigger to select frames.
- `hand_tracker.py`: minimal tracker adapted from the retained HoloPi implementation.
- `gates.py`: configurable legacy-compatible DART and fixed-anchor ablation.
- `literature_baselines.py`: adapted time-series difference and unsupervised Simão motion-segmentation mechanisms. The unused Machete implementation is retained only for development traceability.
- `tune_dart.py`: development-only selection of the existing DART activation and boundary parameters.
- `replay_triggers.py`: replays the same immutable landmarks through every automatic method.
- `annotate_boundaries.py`: frame-level manual ground-truth annotation without modifying the raw session.
- `annotate_participant_videos.py`: sequential annotation of `p1_v1.mp4` through `p10_v4.mp4`, automatically advancing after 12 boundaries.
- `run_final_study.py`: one-command landmark extraction, synthetic transformations, replay, evaluation and aggregation for all annotated final videos.

## Setup

```bash
python3 -m pip install -r requirements.txt
python3 download_models.py
```

MediaPipe 0.10.31 and later use the Tasks API and require the downloaded official `hand_landmarker.task` model. Earlier releases using `mp.solutions.hands` remain supported by the same tracker wrapper.

## Record a Session

Run from this directory:

```bash
python3 record_continuous_session.py --participant P001 --condition normal
```

Press `SPACE` once to begin the complete continuous session and again to finish. The key does not mark gesture boundaries.

## Replay Automatic Methods

```bash
python3 replay_triggers.py ../raw-data/P001/normal/SESSION_ID
```

## Annotate Ground-Truth Boundaries

```bash
python3 annotate_boundaries.py \
  ../raw-data/P001/normal/SESSION_ID \
  --annotator A01
```

Controls:

- `1`–`6`: select gesture class.
- `S`: mark the start frame.
- `E`: mark the end frame and save the gesture.
- `A`/`D`: move one frame; `J`/`L`: move ten frames.
- `P`: play or pause.
- `X`: cancel a pending start; `U`: undo the last annotation.
- `Q`: save and close.

## Evaluate One Session

After annotation and replay:

```bash
python3 evaluate_session.py ../raw-data/P001/normal/SESSION_ID
```

This creates `event_matches.csv`, `session_summary.csv` and `session_summary.json` under `results/intermediate/evaluations/`.

The evaluator reports detection recall separately from activation reliability. A correctly detected gesture with an additional overlapping activation contributes to detection recall but not to reliable single activation; the extra event is counted as repeated.

## Annotate Final Participant Videos

Place videos in `participant-videos/` and run:

```bash
python3 code/annotate_participant_videos.py --annotator A01
```

The display identifies the current `pN_vM` video and its position among the 40 expected recordings. Gesture selection follows the fixed six-gesture order automatically. After 12 saved boundaries, the next available video opens automatically. Press `Q` to stop the batch safely and resume later.

After all 40 videos have been annotated, run the complete derived-data and evaluation workflow:

```bash
python3 code/run_final_study.py
```

This command requires all `p1_v1.mp4` through `p10_v4.mp4` files and 12 saved boundaries for each. It does not copy raw video pixels into `raw-data/`. It extracts original landmark streams, produces all six configured synthetic variants from each `v1`, replays the four frozen methods, evaluates every session and writes participant-level and aggregate CSVs under `results/final/`.

Use `--allow-partial` only for workflow testing before all 40 videos are available. Use `--overwrite` only when deliberately regenerating derived landmark streams with the same frozen software and configuration.

## Literature Baselines

Tune the two literature baselines using development sessions only. Never include a final test session:

```bash
python3 tune_literature_baselines.py \
  ../raw-data/PDEV01/normal/DEV_SESSION_1 \
  ../raw-data/PDEV02/normal/DEV_SESSION_2 \
  --apply
```

`replay_triggers.py` evaluates adapted time-series difference segmentation, adapted Simão motion segmentation, fixed-anchor DART and full DART on the same immutable stream. Replay events are saved under `results/intermediate/replays/`.

## DART Tuning

Tune DART only on designated development sessions, then freeze the resulting configuration before recording the held-out pilot:

```bash
python3 tune_dart.py \
  ../raw-data/PDEV01/normal/DEV_SESSION_1 \
  ../raw-data/PDEV02/normal/DEV_SESSION_2 \
  --apply
```

The complete search record is saved as `results/intermediate/tuning/dart_parameters.json`.

## Still Required

1. held-out participant recordings under the planned conditions,
2. participant-level confidence intervals and final tables,
3. guided complete-session schedule for each participant.

Every later run must record its configuration and inputs in `RUN_LOG.csv`.

