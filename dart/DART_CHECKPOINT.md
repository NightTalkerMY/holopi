# DART Revision Checkpoint

**Checkpoint date:** 20 November 2026

## Current Decision

DART data collection, replay evaluation and participant-level statistical analysis are complete. Do not tune any method using the ten final participants. The remaining work is manuscript and response-letter reporting.

The active comparison contains:

1. adapted Wi-GC time-series difference segmentation (`10.3390/app122010425`),
2. adapted Simão unsupervised motion segmentation (`10.1109/TII.2016.2613683`),
3. fixed-anchor DART as the architectural ablation, and
4. full adaptive DART.

Machete was rejected during development because it detected only 5 of 12 gestures and could not produce valid SwipeD or swipeR boundaries. Its code and diagnostic artifacts are archived but it is not part of the final comparison.

Manual boundaries are evaluation ground truth, not a competing method.

## Frozen Parameters

Literature-baseline parameters were selected using PDEV01–PDEV03. DART was selected using PDEV01–PDEV04, comprising 20 annotated development gestures.

Frozen DART values:

| Parameter | Value |
|---|---:|
| Minimum segment length | 10 frames |
| Wrist activation radius | 0.06 |
| Scale activation threshold | 0.008 |
| Wrist stability threshold | 0.0075 |
| Scale stability threshold | 0.001 |
| Required stable frames | 2 |
| Prebuffer | 6 frames |

The complete configuration is in `configs/dart_experiment.json`. The historical search record is in `legacy-development/results-intermediate/tuning/dart_parameters.json`.

If tracking disappears during an active segment, a segment containing at least
10 active frames is completed at the final tracked frame with status
`FINISHED_HAND_LOSS`. A shorter segment remains `INTERRUPTED_HAND_LOSS`. This
termination rule changes no activation or stability threshold.

## Completed Evidence

### Development: PDEV01–PDEV04

- 20/20 DART gesture matches
- 1 false completed activation
- development F1: 0.9756
- mean session temporal IoU: 0.8592

These values are development results and must not be presented as held-out performance.

### Frozen Unseen Pilot: PDEV05

PDEV05 was evaluated after parameter freezing and must never be added to tuning.

| Method | Correct | Recall | Reliability | Mean temporal IoU |
|---|---:|---:|---:|---:|
| DART | 6/6 | 100% | 100% | 0.7148 |
| Fixed-anchor DART | 6/6 | 100% | 100% | 0.7301 |
| Adapted time-series difference | 5/6 | 83.3% | 45.5% | 0.7585 |
| Adapted Simão motion | 6/6 | 100% | 50.0% | 0.8070 |

DART detected each pilot gesture exactly once with no false or repeated completed activation. One pilot is not sufficient for a final statistical claim.

## Agreed Final Participant Protocol

Target 10 participants. Use pseudonymous final IDs `P001`–`P010`; do not relabel development recordings as final participants.

Each participant supplies four continuous recordings. Every recording contains the six gesture classes in the configured order, repeated twice, for 12 gestures per recording.

| Session | Background | Pace | Gestures |
|---|---|---|---:|
| 1 | Plain white wall | Natural | 12 |
| 2 | Furnished room | Natural | 12 |
| 3 | Plain white wall | Fast | 12 |
| 4 | Plain white wall | Slow | 12 |

All real gestures are performed near the centre of the frame. Total collection is 48 unique gesture performances per participant and 480 across 10 participants.

Use the same guidance video, spoken prompts, gesture order, phone orientation and rest instructions for everyone. Record dominant hand, approximate height, approximate arm span, phone model, approximate camera distance and protocol deviations.

All gesture boundaries will be labelled frame by frame by one consistent annotator using the fixed annotation interface and boundary rules. No inter-annotator study is planned or claimed.

## Synthetic Paired Stress Tests

Generate these only from Session 1 before MediaPipe landmark extraction:

- illumination: gamma 1.5 and gamma 2.0,
- reduced apparent scale: 75% and 50%, and
- spatial translation: 15% of frame width left and right.

Transform decoded frames in memory and avoid video re-encoding where possible. Preserve frame count and indexes so the original manual boundaries remain valid. Process the transformed frames through MediaPipe again, then replay every method on the resulting stream.

These are repeated transformations of the same recordings, not new participants or independent gesture performances. Describe them as synthetic photometric degradation, reduced apparent scale and synthetic frame-position tests. They do not establish real low-light, physical-distance or physical-position performance.

## Reviewer-Factor Coverage

| Requested factor | Planned evidence |
|---|---|
| Illumination levels | Synthetic gamma stress test |
| Backgrounds | Real white-wall versus furnished-room recordings |
| Camera-to-user distances | Synthetic reduced apparent-scale stress test |
| Gesture speeds | Real natural, slow and fast recordings |
| Spatial positions | Synthetic horizontal frame translation |
| Occlusions | Excluded because it confounds MediaPipe tracking, DART segmentation and downstream recognition; retain as a limitation |

## Privacy and Retention

Confirm ethics and data-retention requirements with the supervisor before recruiting participants. The consent and approved data-management plan must describe video transfer, temporary storage, derived landmark data, external sharing and deletion.

The intended privacy-preserving package retains pseudonymous landmarks, timestamps, manual boundaries, configurations, replay events and aggregate results. Raw identifiable videos must not be placed in the supplement. Delete raw videos only when the approved retention plan permits it and only after extraction and boundary verification.

## Final Study Results

The final dataset contains 10 participants, 40 original videos, four real
conditions, 480 manually annotated real gestures and 60 derived synthetic
sessions. Including the 40 real sessions, all four methods were evaluated on
100 sessions and produced 400 method-session result rows. Every session
contains 12 boundary annotations.

### Main real-condition comparison

| Method | Recall (%) | Reliability (%) | False activations | Repeated activations | Temporal IoU | Activation latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Adapted Simão motion | 25.63 | 34.21 | 171 | 1 | 0.703 | 809.56 |
| Adapted time-series difference | 52.08 | 38.54 | 281 | 13 | 0.704 | 862.07 |
| Fixed-anchor ablation | 76.67 | 70.74 | 141 | 10 | 0.725 | 52.16 |
| DART | 76.25 | 71.14 | 137 | 9 | 0.732 | 64.53 |

Values are participant-session metric means across the four real conditions.
False and repeated activations are totals across the 480 intended gestures.
Latency is activation latency relative to the annotated gesture start, not
algorithm execution time.

### Participant-level statistics

Participant means across the four real conditions form the analysis unit.
Friedman tests compare all four methods. Planned exact two-sided Wilcoxon
signed-rank tests compare DART with each comparator, with Holm correction
within each metric.

| DART comparator | Recall Holm p | Reliability Holm p | Temporal IoU Holm p |
|---|---:|---:|---:|
| Fixed-anchor ablation | 0.500 | 0.313 | 0.00586 |
| Adapted time-series difference | 0.00586 | 0.00586 | 0.00586 |
| Adapted Simão motion | 0.00586 | 0.00586 | 0.00586 |

Adaptive anchoring does not significantly improve recall or reliability over
fixed anchoring. It produces a small, consistent temporal-boundary benefit:
DART has higher participant-level temporal IoU for 9 of 10 participants, with
a median difference of 0.0081 and Holm-adjusted p=0.00586. DART significantly
outperforms both literature-derived baselines on recall, reliability and
temporal IoU.

### Final table plan

1. Main manuscript table: four-method comparison on the real recordings.
2. Main manuscript table: DART performance across natural white, natural furnished, fast and slow conditions, with the fixed-anchor statistical result in the note or discussion.
3. Supplementary table: six paired synthetic robustness transformations.

Do not restore the archival MKT/SlideWin tables or their unsupported
Segmentation Purity, Recognition Efficiency and classifier Inference Accuracy
values. The required legacy FastAI classifier checkpoint was not recovered.

Final outputs are stored in `results/final/`. The inferential-analysis policy
is recorded in `results/final/STATISTICAL_ANALYSIS.json`.

## Next Actions

- [ ] Confirm that ethics/consent covers remote video recording and the intended deletion schedule.
- [ ] Produce one fixed guidance video or audio prompt for all four sessions.
- [x] Add the four final session labels and `p1_v1`--`p10_v4` intake structure.
- [x] Add sequential 12-boundary video annotation with automatic advancement.
- [x] Build one-command phone-video processing without a separate import step.
- [x] Build deterministic gamma, scale and translation preprocessing before MediaPipe.
- [x] Pilot the complete remote workflow with one non-development recording.
- [x] Recruit 10 participants and collect four recordings per participant.
- [x] Verify and annotate 12 boundaries per recording.
- [x] Replay the frozen methods without further parameter selection.
- [x] Aggregate by participant and condition; report confidence intervals and paired tests.
- [x] Verify one-command reproduction of all four methods from the 100 retained derived sessions.
- [x] Build a portable, video-free release package with tuning evidence, environment lock and checksums.
- [ ] Generate the two final manuscript tables and supplementary robustness table.
- [ ] Replace the archival DART pilot text and values in the manuscript and response letter.

## Resume Point

DART is parked. Do not change `dart_legacy`, the hand-loss completion rule,
adapted time-series parameters, adapted Simão parameters, annotations or final
participant set. Resume only for table generation and manuscript reporting.
Existing development material remains preserved under `legacy-development/`.
