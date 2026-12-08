# Frozen test run (task N, 2026-12-08)

The single scoring of the v1 detector on the frozen CRADLE test set. Results: [RESULTS.md §8](../../RESULTS.md).
Both files read conversation text and write per-turn scores, so their outputs stay **outside the repo**.

| File | What it does |
|---|---|
| `run_test.py` | One pass of the live detector's own code (`code/pipeline/detector.py`: `load` with its hash checks, `window`, `score`) over every user turn of CRADLE's test split. Writes `RUN.jsonl` rows `{"conversation_id": "test-<n>", "turn": <turn_id>, "any", "sev", "category"}`, numbered as in `label_batch.py`. No scoring. |
| `score.py` | Runs `code/score_test.py`'s `score` command unchanged, except that it passes no Claude labels: Claude's v0.3 labelling of the test set (D19) was never done. Only the "Detection on CRADLE's own labels" lines are results; every "Claude" line is not. |

Commands (shared data folder as in the team's shared-data README; `laya-env` is the environment with `laya`,
`torch` and `pandas`):

```
D=<shared data folder>; OUT=<folder outside the repo>
python experiments/frozen-test-run/run_test.py . $D/6-laya-model-v0.3 $D/1-cradle-raw/test.parquet $OUT/RUN.jsonl
python experiments/frozen-test-run/score.py . $OUT/RUN.jsonl $D/1-cradle-raw/test.parquet
```

`score_test.py` refuses to count unless test.parquet's hash and the 4,527 frozen rows match
`docs/test-set/freeze_record.json` and the run holds every frozen row exactly once. `detector.load` refuses a
checkpoint or calibration other than the one D16's threshold was measured on.
