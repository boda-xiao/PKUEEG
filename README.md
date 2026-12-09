# PKUEEG: processing and analysis code

Code accompanying **PKUEEG**, a continuous Mandarin speech-perception EEG
dataset with 25 participants, three recording days, and 50 stories (17/16/17
stories by day).

- **Data:** [PKUEEG on OpenNeuro](https://openneuro.org/datasets/ds008834)
- **Data snapshot for sections 4.3 and 4.4:** [ds008834, version 1.0.4](https://openneuro.org/datasets/ds008834/versions/1.0.4) ([DOI](https://doi.org/10.18112/openneuro.ds008834.v1.0.4))
- **Code:** [boda-xiao/PKUEEG](https://github.com/boda-xiao/PKUEEG)
- **Behavioral summary:** [Comprehension accuracy by participant and recording day](reference/pkueeg_comprehension_accuracy.tsv)
- **Instructions:** [running the analyses](docs/RUNNING.md),
  [feature extraction](docs/FEATURES.md), and
  [OpenNeuro cross-link text](docs/OPENNEURO_LINKING.md).

## Scope and version compatibility

This is a **companion-code repository**, originally prepared from the locally maintained
`PKUEEG_release_20260909` code as inspected on 2026-09-20. It includes later
2026-09-19 code imports from an earlier candidate. The local package name is not
an OpenNeuro version identifier: these additions do not retroactively change
the already published OpenNeuro 1.0.0 snapshot.

The repository provides a
[participant-by-recording-day comprehension summary](reference/pkueeg_comprehension_accuracy.tsv)
with 75 rows (25 participants × 3 days). It is a session-level table, not a record
of individual responses. Download the EEG, audio, transcripts and time-series
stimulus features separately from OpenNeuro. Pretrained neural-model weights and
fitted models are not included. Two small
[retrieval reference tables](code/speech_retrieval/reference/) are included to check reruns.
A small frozen fastText lexical subset is included as an explicitly licensed
exception; it is not an EEG/feature-time-series dataset.

| Component | Location | Important qualification |
| --- | --- | --- |
| EEG preprocessing | `code/preprocessing/` | Legacy entry point with documented limitations; not a byte-exact reproduction guarantee. |
| Envelope, Mel, Chinese wav2vec2, word2vec and BERT extraction | `code/feature_extraction/stimulus_features/` | New recipes may differ from stored legacy arrays; neural models are external. |
| ISC, envelope TRF, EEG prediction and signal QC | `code/technical_validation/` | Supply explicit paths to the OpenNeuro derivatives. |
| Behavior-neural association (section 4.3) | [Reproduce Figure 6](docs/RUNNING.md#behavior-neural-analysis-section-43) | The four-panel figure uses the included comprehension TSV and the TRF output `subject_day_summary.csv`. |
| Five-candidate speech retrieval (section 4.4) | [code/speech_retrieval/](code/speech_retrieval/README.md) | Uses the 1.0.4 envelope, Chinese wav2vec2 and time-aligned BERT features. |
| BIDS/layout checks | `code/validate_layout.py`, `code/run_bids_validation.py` | Structural validation is not scientific validation. |
| Historical packaging code | `code/provenance/legacy_layout/` | Provenance only; not entry points for the current layout. |

**MFA is not bundled as an executable alignment workflow in this checkout.**
Time-aligned BERT v3 consumes separately obtained, validated MFA-v3 alignment
outputs. Existing legacy annotations cannot silently replace those inputs.

Section 4.4 reads the released derivatives directly. Static word2vec is a
separate extraction recipe and is **not** an input to this analysis.

## Quick start

Examples use a Linux shell and Python 3.10. Keep three separate directories:
the code checkout, the downloaded dataset, and new analysis outputs. None should
contain another. Do not write results or generated features into the dataset.

```bash
git clone https://github.com/boda-xiao/PKUEEG.git
cd PKUEEG
python -m venv ../pkueeg-analysis-env
source ../pkueeg-analysis-env/bin/activate
python -m pip install -r requirements/analysis.txt

# Edit these two paths for your machine.
export PKUEEG_DATA="/path/to/downloaded/PKUEEG"
export PKUEEG_OUT="/path/to/new/PKUEEG-results"
mkdir -p "$PKUEEG_OUT"

# Section 4.4: verify the 1.0.4 inputs, then train in a fresh external directory.
python -B code/speech_retrieval/run_experiment.py \
  --dataset "$PKUEEG_DATA" --check-only
python -B code/speech_retrieval/run_experiment.py \
  --dataset "$PKUEEG_DATA" --work "$PKUEEG_OUT/retrieval-run"
```

The retrieval input check is read-only. Plotting, TRF, preprocessing, and feature-extraction
commands are documented in [RUNNING.md](docs/RUNNING.md) and
[FEATURES.md](docs/FEATURES.md). Read the task-specific dependencies before
running a different task: the legacy `code/requirements.txt` is not a complete
environment, and neural feature extraction needs a separate environment.

The preserved shell launchers assume code embedded inside the dataset. For a
separate GitHub checkout, use the explicit-path commands in these documents.

## Tests and reproducibility boundaries

Run the data-free unit tests and the synthetic TRF recovery check:

```bash
python -B -m unittest discover -s tests -v
python -B -m unittest discover -s code/technical_validation -p 'test_*.py' -v
python -B code/technical_validation/pkueeg_trf_prediction.py --self-test
(cd code/speech_retrieval && python -B -m unittest discover -s tests -v)
```

Feature-recipe tests require that recipe's environment. Test results are summarized
in the [initial publication checks](docs/PUBLICATION_CHECKS.md). Synthetic tests, model-file
hash checks and successful imports do **not** establish reproduction of all
released arrays or manuscript results. Section 4.4 has its own
[real-data reference and comparison instructions](code/speech_retrieval/README.md).
Preserve the exact dataset snapshot, code
commit, runtime environment, input hashes, split files, and resolved configuration
when reporting new analyses.

Known limitations include legacy preprocessing channel-name matching, no explicit
bad-segment rejection or saved per-session ICA records in that entry point,
differences between legacy and refreshed feature recipes, incomplete model-download
automation, and external MFA inputs. Some legacy output guards protect
the checkout and specified input directories, not every sibling directory in an
external dataset. Always choose an output location outside the entire dataset
and checkout; do not override it to an input location.

## Licensing

The existing release's CC0 declaration is retained for PKUEEG-authored material;
see [LICENSE](LICENSE). **It does not override third-party licenses.** In particular,
`word2vec_lexicon.npz` contains fastText-derived vectors under **CC BY-SA 3.0**.
Model-specific terms and attribution are described in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Neural model weights are not
redistributed here. This repository does not grant new rights to separately
downloaded stimulus recordings or texts.

## Citation and support

For the data, copy the citation and DOI from the exact
[OpenNeuro snapshot](https://openneuro.org/datasets/ds008834)
you actually used. For code, cite this repository together with its commit hash
or a subsequently published code release. The code and dataset have independent
version histories. No code DOI or paper DOI is asserted here.

Report software issues through [GitHub Issues](https://github.com/boda-xiao/PKUEEG/issues),
including the code commit, dataset snapshot, command, environment, and a minimal
error message. Do not attach credentials, participant identifiers, or restricted
behavioral records.
