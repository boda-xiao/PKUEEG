# Speech-retrieval version history

| Analysis | Inputs and alignment | How to run |
| --- | --- | --- |
| Section 4.4, OpenNeuro **1.0.4** | Envelope at 100 Hz; wav2vec2 and frame-level BERT at 50 Hz, linearly interpolated to 100 Hz within each story. | `run_experiment.py --dataset DATA --work NEW_WORK`. See the [task README](README.md). |
| Earlier companion code | Envelope at 100 Hz and wav2vec2 at 50 Hz by default. The legacy loader used polyphase resampling for wav2vec2; optional local static word2vec was not BERT. | The [September implementation](https://github.com/boda-xiao/PKUEEG/tree/9cafde22dac729457f2f76ee1deffe76a41a8be5/code/speech_retrieval) records this protocol. The current entry point accepts an explicit `--config` for custom/legacy runs. |

The original lagged ridge decoder, story splitting, candidate scoring and
across-participant SEM calculations are retained. Input preparation is different,
so passing the old YAML to the new entry point does **not** reproduce section 4.4.
The default route checks the 1.0.4 input bytes before training; it never rewrites
the OpenNeuro data. The [reference tables](reference/) summarize the 25-participant
run on the refreshed inputs distributed in 1.0.4.
