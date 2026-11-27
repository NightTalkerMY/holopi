# DART Results

All generated experimental outputs are stored under this directory.

## `intermediate/`

- `replays/`: unmodified event outputs produced by each method.
- `evaluations/`: per-session matches and summary metrics.
- `tuning/`: reserved for final-study processing metadata; model parameters are already frozen.

Intermediate outputs may be regenerated and must not be quoted as final test results.

Development replays, tuning searches and the excluded Machete artifacts are preserved under `../legacy-development/results-intermediate/`.

## `final/`

Only place outputs here after baseline parameters have been frozen and the held-out participant evaluation has been completed.

- `participant_session_results.csv`: session-level results for every method.
- `condition_method_summary.csv`: condition-level estimates and confidence intervals.
- `participant_method_summary.csv`: participant means across the four real conditions used for confirmatory tests.
- `statistical_tests.csv`: Friedman and planned paired Wilcoxon results.
- `STATISTICAL_ANALYSIS.json`: analysis-unit, missing-value and multiplicity decisions.
- `STUDY_STATUS.json`: dataset and output completeness counts.

Synthetic conditions are reported as robustness analyses and are excluded from
confirmatory tests. Temporal IoU is assigned zero when a session contains no
correct activation, preventing complete detection failures from being omitted.
Latency remains descriptive because it is undefined when no event is detected.
