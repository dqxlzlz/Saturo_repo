# Prepared workload inputs

Provide separate RT and BE CSV files for the serving model. Set
`rt_workload_csv` and `be_workload_csv` in the
[end-to-end configuration](../e2e/README.md).

Set these columns for tokenized serving inputs:

| Column | Value |
| --- | --- |
| `request_id` | A unique identifier within the CSV. |
| `prompt_token_ids` | A JSON array of integer IDs from the serving model's tokenizer. |
| `prompt_len` | The number of prompt token IDs. |
| `output_len` | The generation budget in tokens. |
| `arrival_offset_s` | The RT request's arrival offset in seconds. BE requests are ready immediately. |

If supplied, `output_token_ids` must contain exactly `output_len` reference IDs.
Workers use the requested generation budget and generate their own responses.
Choose a context limit that covers the prompt and output lengths. Keep any
existing `.manifest.json` file beside the CSV with the same filename prefix.
Saturo checks the CSV and tokenizer fingerprints when a manifest is present.

Use a content QRF artifact built with the same tokenizer. To train a predictor
from independent tokenized history, see the options for
`python -m saturo.experiments.setup.train_qrf --help`. To plot arrival rates
and length CDFs from prepared inputs, see the
[experiment launchers](../README.md).
