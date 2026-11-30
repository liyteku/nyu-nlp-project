"""The one run on the test split of each run of the project, after its freeze (docs/research_plan.md, section 9).

    python scripts/final_run.py --check     # what would run, and whether this run's test texts are still unscored
    python scripts/final_run.py             # the run itself

Steps and tables are listed in configs/final_run.json, with the number of the run. Run 1
(26 Nov) used the AI texts of local models; run 2 (29 Nov, Lewis's decision to redo the
project with DeepSeek) uses new AI texts for the same human posts and splits. Before the
first step this script writes results/final_run_manifest.json: the run, the time, the
SHA-256 of every frozen file (code, configs, processed data, the language model) and the
score files that existed, so that the test numbers can be traced to exact code and data.
An earlier run's manifest is kept as results/final_run_manifest_run<N>.json. The script
refuses to start if this run's test split was used already: for run 1, any test result;
for later runs, any score of this run's AI test texts (the human test posts were scored in
run 1, which the paper says).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPO_ROOT / "configs" / "final_run.json"
MANIFEST = REPO_ROOT / "results" / "final_run_manifest.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_already_used(run: int) -> list[str]:
    """Signs that this run's test split was evaluated or scored before."""
    if run == 1:
        signs = [p.name for p in (REPO_ROOT / "results" / "tables").glob("test_*")]
        test_ids = set()
        for path in (REPO_ROOT / "data" / "processed").glob("*_test.jsonl"):
            with open(path, encoding="utf-8") as f:
                test_ids.update(json.loads(line)["id"] for line in f if line.strip())
    else:  # the AI test texts of this run's generators
        signs = []
        generators = set(json.loads((REPO_ROOT / "configs" / "generation.json").read_text(encoding="utf-8"))["generators"])
        test_ids = set()
        for path in (REPO_ROOT / "data" / "processed").glob("ai_*_test.jsonl"):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip() and json.loads(line)["meta"]["model"] in generators:
                        test_ids.add(json.loads(line)["id"])
    for path in (REPO_ROOT / "results" / "scores").glob("*.jsonl"):
        with open(path, encoding="utf-8") as f:
            if any(json.loads(line)["id"] in test_ids for line in f if line.strip()):
                signs.append(path.name)
    return sorted(signs)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="show the plan and stop")
    args = parser.parse_args(argv)
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    run = config.get("run", 1)
    used = test_already_used(run)
    print(f"run {run}; steps:\n" + "\n".join("  python " + " ".join(step) for step in config["steps"]))
    print("test split of this run:", "already used by " + ", ".join(used) if used else "closed")
    previous = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else None
    if previous is not None and previous.get("run", 1) >= run:
        used.append(MANIFEST.name)
    if args.check:
        return 0
    if used:
        raise SystemExit(f"the test split of run {run} has been used already; the final run happens once")
    if previous is not None:  # keep the earlier run's manifest next to this one
        MANIFEST.rename(MANIFEST.with_name(f"final_run_manifest_run{previous.get('run', 1)}.json"))
    files = sorted({p for pattern in config["frozen"] for p in REPO_ROOT.glob(pattern) if p.is_file()})
    manifest = {
        "run": run,
        "started": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "frozen_files": {str(p.relative_to(REPO_ROOT)).replace("\\", "/"): sha256(p) for p in files},
        "score_files_before": sorted(p.name for p in (REPO_ROOT / "results" / "scores").glob("*.jsonl")),
        "steps": config["steps"],
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"manifest: {len(files)} frozen files -> {MANIFEST}")
    for step in config["steps"]:
        print("\n>>> python " + " ".join(step), flush=True)
        subprocess.run([sys.executable, *step], cwd=REPO_ROOT, check=True)
    manifest["finished"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    manifest["tables"] = {t: sha256(REPO_ROOT / t) for t in config["tables"] if (REPO_ROOT / t).exists()}
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\ndone; tables and their hashes in {MANIFEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
