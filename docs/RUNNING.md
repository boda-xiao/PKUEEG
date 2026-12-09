# Running the code with a separately downloaded dataset

All examples start in the repository root and use a Linux shell. Use Python 3.10
and separate task environments. Set `PKUEEG_DATA` to the root containing
`dataset_description.json`, `sub-01/`, `stimuli/`, and `derivatives/`.
Set `PKUEEG_OUT` to a new writable directory outside both the data and code.
Do not rely on the preserved package-relative defaults in a standalone checkout.

## Analysis environment

```bash
python -m venv ../pkueeg-analysis-env
source ../pkueeg-analysis-env/bin/activate
python -m pip install -r requirements/analysis.txt
export PKUEEG_DATA="/path/to/downloaded/PKUEEG"
export PKUEEG_OUT="/path/to/new/PKUEEG-results"
mkdir -p "$PKUEEG_OUT"
```

The supplied requirement lists describe direct dependencies, not a complete
cross-platform lock. Record the resolved environment for each run. Feature
extraction requires additional packages/models: see [FEATURES.md](FEATURES.md).
The original root `code/requirements.txt` is intentionally preserved as provenance,
not presented as a sufficient environment for every task.

## Retrieval: input check, training and plotting

Download [OpenNeuro ds008834 1.0.4](https://doi.org/10.18112/openneuro.ds008834.v1.0.4).
The manuscript analysis uses the stored 100-Hz envelope, 50-Hz wav2vec2
and 50-Hz frame-level BERT. The two 50-Hz inputs are linearly interpolated
within each story. Download the actual files rather than git-annex pointers.

```bash
# Read-only input and code check; does not train.
python -B code/speech_retrieval/run_experiment.py \
  --dataset "$PKUEEG_DATA" --check-only

# Full 25-participant experiment; retrieval-run must be a new directory.
python -B code/speech_retrieval/run_experiment.py \
  --dataset "$PKUEEG_DATA" --work "$PKUEEG_OUT/retrieval-run"

python -B code/speech_retrieval/analyze_results.py \
  --output-dir "$PKUEEG_OUT/retrieval-run/output"
```

See the [retrieval README](../code/speech_retrieval/README.md) for the input
layout, scoring, parallelism, output tables and reference comparison. The old
external-config helper is for custom or historical analyses, not section 4.4.

## Completeness and timing

```bash
python -B code/technical_validation/pkueeg_completeness_temporal.py \
  --eeg-dir "$PKUEEG_DATA/derivatives/preproc_40hz" \
  --envelope-dir "$PKUEEG_DATA/derivatives/stimulus_features/envelope/envelope_100hz" \
  --output-dir "$PKUEEG_OUT/completeness"
```

This reads real EEG arrays across the dataset. It is not merely a fast filename
check and is not part of the data-free test suite.

## Forward speech-envelope prediction

```bash
python -B code/technical_validation/pkueeg_trf_prediction.py \
  --formal-dir "$PKUEEG_DATA/derivatives/preproc_40hz" \
  --envelope-dir "$PKUEEG_DATA/derivatives/stimulus_features/envelope/envelope_100hz" \
  --output-dir "$PKUEEG_OUT/prediction-sub01-day1" \
  --subjects sub-01 --days day1 --n-jobs 1
```

This fits the full Day-1 story set for one subject. The imported protocol uses
-300 to 600 ms delays, 250-Hz analysis, and nested story-disjoint cross-validation.
Remove the subject/day restrictions for the full analysis and choose a new output
directory. Synthetic `--self-test` does not use real recordings.

## Listening/rest ISC and descriptive TRF waveforms

```bash
python -B code/technical_validation/pkueeg_validation_recheck.py \
  --formal-dir "$PKUEEG_DATA/derivatives/preproc_40hz" \
  --envelope-dir "$PKUEEG_DATA/derivatives/stimulus_features/envelope/envelope_100hz" \
  --results-dir "$PKUEEG_OUT/isc-trf" --analyses isc,trf --n-jobs 1
```

Consult `--help` and the task README for statistical definitions. Descriptive
TRF waveform fits and held-out EEG prediction are different analyses.

## Behavior-neural analysis (section 4.3)

**Reproduce the four-panel Figure 6.** The two inputs are the repository's
[comprehension summary](../reference/pkueeg_comprehension_accuracy.tsv)
and the `subject_day_summary.csv` written by forward EEG prediction. No
workbooks, wide-format score tables or manual conversions are needed.

1. If you already have the full TRF output, skip to step 2. Otherwise install
   the analysis environment above, download OpenNeuro
   [ds008834 v1.0.4](https://openneuro.org/datasets/ds008834/versions/1.0.4),
   and run the full prediction (not the one-participant smoke test):

```bash
python -B code/technical_validation/pkueeg_trf_prediction.py \
  --formal-dir "$PKUEEG_DATA/derivatives/preproc_40hz" \
  --envelope-dir "$PKUEEG_DATA/derivatives/stimulus_features/envelope/envelope_100hz" \
  --subjects all --days all --output-dir "$PKUEEG_OUT/prediction"
```

2. From the repository root, install the figure dependencies and point the
   figure command at the TRF output. Choose a new output directory:

```bash
python -m pip install -r requirements/figure6.txt
python -B code/technical_validation/figure6/analyze.py \
  --behavior reference/pkueeg_comprehension_accuracy.tsv \
  --neural-summary "$PKUEEG_OUT/prediction/subject_day_summary.csv" \
  --out "$PKUEEG_OUT/figure6"
```

The script matches `participant_id` and `session_id` in the TSV to `subject`
and `day` in the CSV. It uses the TRF column `fisher_mean_pooled_channel_r`
and requires all 75 distinct participant-day pairs. Outputs include
`Figure6_behavior_neural.pdf`, `Figure6_behavior_neural.png`, the paired
data, day-wise statistics and input checksums. For the manuscript data, the
three within-day correlations round to **0.800, 0.768 and 0.806**.

The plotting requirements include NumPy, Pillow, ReportLab and pypdfium2.
No system font or external PDF converter is required: the renderer can use
ReportLab's bundled font and pypdfium2. It prefers Windows Arial and
`pdftoppm` (Poppler) when available. For the original font on another system,
set `PKUEEG_FONT_DIR` to a directory containing both `arial.ttf` and
`arialbd.ttf`. Fonts and PDF renderers can change pixels, not the statistics.
Only the legacy Excel input mode requires the optional `openpyxl` package.

**Alternative: three-panel diagnostic plot.** The earlier association command
uses the same two tables, but produces a different plot and output filenames:

```bash
python -B code/technical_validation/pkueeg_behavior_analysis.py \
  --behavior reference/pkueeg_comprehension_accuracy.tsv \
  --neural-summary "$PKUEEG_OUT/prediction/subject_day_summary.csv" \
  --output-dir "$PKUEEG_OUT/behavior"
```

## Legacy EEG preprocessing

```bash
python -B code/preprocessing/preprocess_pkueeg.py \
  --bids-root "$PKUEEG_DATA" --output-root "$PKUEEG_OUT/preprocessing" \
  --participants sub-01 --sessions day1 --n-jobs 1
```

The outputs are separate `preproc_40hz` (250 Hz) and `preproc_8hz` (128 Hz)
directories. This is the preserved legacy implementation: it has case-sensitive
montage/bad-channel handling, does not explicitly remove bad time segments, and
does not save per-session ICA objects. Do not describe it as the later repair
pipeline or claim it reproduces every published sample exactly. MNE reads raw
BrainVision data in volts; the script saves EEG arrays in microvolts. Do not
apply another historical Day-3 scale correction to already unified derivatives.

## Raw quality checks and structural validation

For raw QC, copy `code/technical_validation/data_quality/config.yaml` to an
external workspace and set its `raw_bids_dir`, `preprocessed_dir`,
`stimulus_audio_dir`, `stimulus_envelope_dir`, and `output_dir` under `paths`
to the intended data and a fresh external output.
Paths resolve relative to that YAML file. Consult the actual configuration keys
before editing. Then run:

```bash
python -B code/technical_validation/data_quality/code/analyze_raw.py \
  --config /path/to/external/quality.yaml --subjects sub-01
python -B code/technical_validation/data_quality/code/aggregate_quality.py \
  --config /path/to/external/quality.yaml

python -B code/validate_layout.py --root "$PKUEEG_DATA" \
  --report "$PKUEEG_OUT/layout.json"
python -B code/run_bids_validation.py --root "$PKUEEG_DATA" \
  --output-dir "$PKUEEG_OUT/bids" --validator bids-validator-deno
```

The BIDS validator is an external prerequisite; this repository does not install
it. Layout/BIDS checks, signal-quality summaries, and scientific validation have
different scopes. The original data package can retain historical status files;
do not take a status-only folder as completed processing evidence.
