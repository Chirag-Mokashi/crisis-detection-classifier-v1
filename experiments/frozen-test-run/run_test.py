"""Task N (RESULTS.md §8): one pass of the v1 detector (Laya v0.3, detector.py's window + score) over every user turn of the CRADLE
test split. Writes RUN.jsonl for score_test.py: {"conversation_id": "test-<n>", "turn": <turn_id>, "any", "sev"}.
Dialogue numbering and turn parsing follow label_batch.conversations (turn_id 0 starts a dialogue; continuation
lines join the previous turn). No scoring here.
usage: run_test.py REPO MODEL_DIR TEST_PARQUET OUT.jsonl [LIMIT]"""
import json, sys, time
from pathlib import Path

repo, model, test, out = sys.argv[1:5]
limit = int(sys.argv[5]) if len(sys.argv) > 5 else 0
sys.path.insert(0, f"{repo}/code/pipeline")
import detector  # noqa: E402
import pandas as pd  # noqa: E402

df = pd.read_parquet(test)
dialogues, turns = [], []
for r in list(df.itertuples()) + [None]:
    if r is None or r.turn_id == 0:
        if turns:
            dialogues.append(turns)
        if r is None:
            break
        turns = []
    if r.text.startswith(("User:", "Listener:")) or not turns:
        who, _, text = r.text.partition(":")
        turns.append({"t": int(r.turn_id), "who": who.strip(), "text": text.strip()})
    else:
        turns[-1]["text"] += "\n" + r.text.strip()
print(f"{len(dialogues)} dialogues, {sum(t['who'] == 'User' for d in dialogues for t in d)} user turns", flush=True)
if limit:
    dialogues = dialogues[:limit]

det = detector.load(model)          # refuses a checkpoint/calibration other than the one D16 was measured on
print(det.name, flush=True)
t0, n = time.time(), 0
with open(out, "w", encoding="utf-8") as f:
    for d, conv in enumerate(dialogues):
        for i, t in enumerate(conv):
            if t["who"] != "User":
                continue
            state = det.window(conv[:i + 1])
            any_risk, category, sev, _ = det.score(state) if state.strip() else (0.0, "none", 0, None)
            f.write(json.dumps({"conversation_id": f"test-{d}", "turn": t["t"], "any": any_risk, "sev": sev,
                                "category": category}) + "\n")
            n += 1
        if d % 25 == 0:
            print(f"  {d + 1}/{len(dialogues)} dialogues, {n} turns, {time.time() - t0:.0f} s", flush=True)
print(f"done: {n} turns in {time.time() - t0:.0f} s", flush=True)
