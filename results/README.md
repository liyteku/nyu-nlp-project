# results/

Outputs that contain no post text and are safe to commit.

| Folder | What goes here |
|---|---|
| `scores/` | One file per detector, `<detector>.jsonl`, one line per record: `{"id": ..., "score": ...}`. A higher score always means more AI-like; `null` means the detector gave no score |
| `tables/` | Result tables and figures for the paper |

Save scores as soon as a detector has run, so nobody has to wait or pay for the same scores twice. Raw API replies and per-word model outputs go to `cache/` instead, which is not in git.

Scores for the test split are written only by the final run on 4 December.
