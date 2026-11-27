# DART Revision Experiment

## Purpose

Evaluate automatic gesture-boundary triggering across participants and operating conditions.

## Evaluated Methods

- Adapted time-series difference segmentation: overlapping landmark windows with separate start and end thresholds, following Wi-GC (DOI `10.3390/app122010425`).
- Adapted Simão motion segmentation: unsupervised separation of dynamic and static stream regions, following Simão et al. (DOI `10.1109/TII.2016.2613683`).
- Fixed-anchor trigger: DART without adaptive anchor updates, reported only as an ablation.
- DART: complete adaptive trigger.

Manual annotations are evaluation ground truth, not a competing method. The literature baselines retain their published segmentation mechanisms but replace their original sensor representations with the common MediaPipe landmark stream. They are locally executed adaptations, not reproduced published scores.

Machete was examined during development but was excluded before participant testing because it did not produce valid boundaries for all gesture classes. Its code and diagnostic development artifacts remain archived for traceability.

## Folder Layout

- `code/`: recording, annotation, replay and evaluation scripts.
- `configs/`: gesture, condition and threshold settings.
- `protocol/`: participant instructions, consent requirements and annotation rules.
- `raw-data/`: landmark streams, timestamps, session metadata and provenance, restored separately for replay.
- `annotations/`: manually labelled gesture boundaries, restored alongside the landmark streams.
- `participant-videos/`: private intake location for final MP4 or MOV videos named `p1_v1` through `p10_v4`.
- `legacy-development/`: preserved P000/PDEV01--PDEV05 recordings, annotations, tuning and pilot outputs.
- `results/intermediate/`: replay events, development models, tuning outputs and per-session evaluations.
- `results/final/`: frozen condition summaries and the statistical comparison table. Replays regenerate the session and participant summaries.

See [DART_CHECKPOINT.md](DART_CHECKPOINT.md) for the frozen protocol, results and interpretation.

## Reproduce from retained data

The existing restricted DART archive contains derived inputs and boundary
annotations for all 100 evaluation sessions, including 40 recorded sessions
from 10 participants and 60 synthetic variants. From the `dart/` directory,
restore `raw-data/` and `annotations/` from the study's saved package:

```bash
unzip /path/to/dart-reproducibility.zip 'raw-data/*' 'annotations/*' -d .
```

The same folders can be exported from an authorized checkout of
`CNEE_full_submission` at the commit recorded in the [root README](../README.md):

```bash
git -C /path/to/CNEE_full_submission archive 107980727aa3f057e08734387aca57e17767faa1 revision-experiments/dart/raw-data revision-experiments/dart/annotations \
  | tar -x -f - --strip-components=2
```

Once restored, `raw-data/p1/natural_white/p1_v1/` illustrates the landmark
and timing format. Its manual labels are in
`annotations/p1/natural_white/p1_v1/boundaries.csv`. The complete set is used
to reproduce the study totals.

Run the following from the DART directory in a fresh checkout or a working copy.
Replay uses the provided landmark streams and annotations without accessing the
original recordings.

```bash
python3 -m pip install -r code/requirements-lock.txt
python3 code/run_final_study.py --from-derived --overwrite --final-root ../dart-rerun-results
```

This regenerates the four methods' replay events, session evaluations,
condition summaries and participant-level statistical tests. Compare the
outputs with the retained [condition summaries](results/final/condition_method_summary.csv) and
[statistical tests](results/final/statistical_tests.csv). The manuscript's
overall result for DART across the recorded conditions is 76.25% detection
recall, 71.14% activation reliability and 0.732 mean temporal intersection over
union. The 60 synthetic variants are summarized separately. Omit `--overwrite`
to reuse existing session evaluations and rebuild the summaries from them.

The 40 original participant videos are kept privately by the study team. The
replay starts after landmark extraction. Repeating landmark extraction and the
synthetic video transformations requires access to the original recordings.
The release builder packages the derived inputs, annotations, code and results:

```bash
python3 code/build_release_package.py
```

Sharing any participant-derived artifact remains subject to the applicable consent and institutional requirements.
