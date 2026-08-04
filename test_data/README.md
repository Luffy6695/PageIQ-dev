# test_data — ground-truth template (not a fixture)

This folder holds a **single template file**, not test blobs:

| File | What it is |
|------|------------|
| `ground_truth.template.csv` | A copy-and-fill starting point for a scorer ground-truth file, in the harness schema `page_id, true_type, true_family`. Use it to hand-label the client's real redacted samples for `pageiq score`. |

**There are no PDF blobs here.** The runnable, self-contained smoke-test
fixture (blobs + answer key + a ready-to-score `ground_truth.csv`) lives in
[`test.docs/`](../test.docs/README.md), which is also the default `input_dir`
in `config/settings.yaml`. To score the shipped fixture, follow `test.docs/README.md`.

## Using the template for real samples

1. Copy `ground_truth.template.csv` somewhere writable.
2. Fill one row per labeled page, using the pipeline's `page_id`
   (`<source_file_id>#p<page>`) — you can copy each `page_id` straight from the
   run's `review_queue.jsonl` rows.
3. Score:

   ```bash
   pageiq score \
       --predictions output/page_records.jsonl \
       --ground-truth my_ground_truth.csv \
       --output output
   ```
