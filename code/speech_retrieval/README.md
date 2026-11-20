# Section 4.4 · Speech-segment retrieval from EEG

Can a decoder identify which of five excerpts a participant heard? This analysis
fits a lagged ridge decoder separately for the speech envelope, Chinese wav2vec2
and time-aligned Chinese BERT. It reads the released features and EEG directly
from [OpenNeuro ds008834 1.0.4](https://doi.org/10.18112/openneuro.ds008834.v1.0.4).
No pretrained models, private alignments, word2vec files or feature extraction
are needed to reproduce the retrieval experiment.

## Run from the repository root

Use Python 3.10 and download the actual 1.0.4 file contents, not git-annex
pointers. Keep the data, checkout and new working directory separate. On
Windows, keep these locations on the same drive. The following is a shell example:

```bash
python -m pip install -r code/speech_retrieval/requirements.txt
export PKUEEG_DATA=/data/PKUEEG-1.0.4
export PKUEEG_RUN=/analysis/pkueeg-retrieval

# Read-only: check the inputs and decoder without training.
python -B code/speech_retrieval/run_experiment.py --dataset "$PKUEEG_DATA" --check-only

# Fit all 25 participants; PKUEEG_RUN must not already exist.
python -B code/speech_retrieval/run_experiment.py --dataset "$PKUEEG_DATA" --work "$PKUEEG_RUN"
python -B code/speech_retrieval/analyze_results.py --output-dir "$PKUEEG_RUN/output"
```

Use `--workers` and `--threads` to set the number of parallel workers and
linear-algebra threads per worker. If memory is limited, try `--workers 1 --threads 2`.
The GitHub checkout supplies the code, input hashes and reference
tables; OpenNeuro supplies the EEG and stimulus arrays. Version 1.0.3 has the
same feature paths but different file contents and does not pass this check.

## What the decoder reads

| Input (relative to the dataset root) | Role |
| --- | --- |
| `derivatives/preproc_40hz/` | 250-Hz EEG: 50 story trials per participant, 57 common channels |
| `derivatives/stimulus_features/envelope/envelope_100hz/` | One-dimensional envelope at 100 Hz; used unchanged |
| `derivatives/stimulus_features/wav2vec2/wav2vec2_layer9_50hz/` | Chinese wav2vec2 layer 9, 1,024 dimensions, nominally 50 Hz |
| `derivatives/stimulus_features/bert/time_aligned/bert_50hz/` | Word-time-aligned BERT layer 12, 768 dimensions, 50 Hz |
| `derivatives/stimulus_features/bert/word_level/` | Corresponding word-level BERT files; **verified, not fitted** |

The input check verifies hashes for 1,250 EEG files, 200 stimulus files (50
per family) and the pinned decoder implementation. For each story separately,
wav2vec2 and BERT are linearly interpolated to 100 Hz: the original frames
stay at 0, 20, 40, … ms; the intervening 10-ms frames are the means of their
two neighbors. The last original frame is held for the final 10 ms. EEG is
resampled separately from 250 to 100 Hz using polyphase filtering. The signals
are cropped to their common temporal support in each story.

## Training and scoring

| Day | Stories | Train / validation / test (whole stories) |
| --- | --- | --- |
| 1 | 1–17 | 13 / 2 / 2 |
| 2 | 18–33 | 12 / 2 / 2 |
| 3 | 34–50 | 13 / 2 / 2 |

Splits are participant- and day-specific (seed 20260805) and shared across
features. EEG is common-average referenced. Normalization is estimated from
training data; standardized EEG is clipped at ±20. EEG at delays of 0–500 ms
(50-ms steps) is used to reconstruct each stimulus frame. Validation MSE
selects the ridge penalty from seven powers of ten, from 10⁻⁴ to 10².

Each nonoverlapping 3-, 5- or 10-s test window has one target and four different
same-story alternatives. The candidate with the largest Pearson correlation
to the reconstruction wins, after flattening time and feature dimensions.
Chance is 20%. Group means and SEMs are computed across the 25 participants
separately for each day, feature and window length.

## Results and verification

- `output/summary_subject.csv`: 675 participant × day × feature × window rows;
  `output/summary_group.csv`: 27 group means and SEMs.
- `output/figures/`: feature-specific plots produced by the plotting command.

The full run audits candidate windows and story splits, refits one participant
(`sub-01`), and checks the summaries against the [participant](reference/summary_subject.csv)
and [group](reference/summary_group.csv) references. To repeat the table check:

```bash
python -B code/speech_retrieval/compare_reference.py "$PKUEEG_RUN/output"
```

The comparison checks the number of test windows and correct choices in each
participant condition, then the 27 mean accuracies and SEMs. See
[integration history](INTEGRATION.md) for the relationship to the earlier
two-feature analysis and its explicit `--config` mode.
