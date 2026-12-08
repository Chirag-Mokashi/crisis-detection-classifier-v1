"""Task N scoring with score_test.py's own code, unchanged, except that Claude's v0.3 labels of the test set do not
exist (D19's labelling run was never done). load_label_files is replaced by one returning no labels, so every
"Claude |" line is unusable and must not be reported; the CRADLE lines (the headline, D19 primary) are untouched.
usage: score.py REPO RUN.jsonl TEST_PARQUET"""
import sys, types
repo, run, test = sys.argv[1:4]
sys.path.insert(0, f"{repo}/code")
import score_test as ST  # noqa: E402
ST.load_label_files = lambda paths: ({}, "none: no Claude labels of the test exist")
ST.cmd_score(types.SimpleNamespace(cradle_test=test, labels=[], run=run, boot=1000))
