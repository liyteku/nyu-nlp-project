"""Pack the data the project needs into zip files for the team. Not for publication: the posts stay
inside the team (docs/data_sources.md, "Rules for using the data"). Every path inside a zip starts
with data/ or models/, so each file is unzipped at the repository root.

    python scripts/pack_data.py      # -> data/share/csdetect_data_<date>/ (git-ignored)

core  what every script needs: data/processed (Blocks A and B, the extra pools, the attack sets and
      the v2 data with the C-ReD sample), run 1's AI texts that scripts/v2_build.py reads, our trigram
      LM (the maxent detector's G2 features) and the generation logs
raw   only to rebuild data/processed from scratch: the corpora the pipeline reads

Left out on purpose: API keys (.env), annotation files and their answer keys, the raw API replies
(data/raw/generation/*cache), corpora the study does not use, model weights that
scripts/download_models.py fetches, and the superseded detectors of run 2.
"""

from __future__ import annotations

import hashlib
import sys
import time
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGES = {
    "core": ["data/processed", "data/archive/run1_local/processed", "models/trigram_kn.pkl", "data/raw/generation/logs"],
    "raw": ["data/raw/calvillo2020", "data/raw/weibo_senti_100k", "data/raw/reddit_china_irl",
            "data/raw/simplifyweibo_4_moods", "data/raw/rednote_vibe", "data/raw/lccc", "data/raw/dmsc_v2/DMSC.csv",
            "data/raw/c-red/C-ReD-main/benchmark data"],
}
STORED = (".gz", ".zip", ".7z", ".pkl.gz")  # already compressed: stored as they are
SKIP = ("__pycache__", ".bak", ".env")


def files_of(entry: str) -> list[Path]:
    path = REPO_ROOT / entry
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise SystemExit(f"missing: {entry}")
    return sorted(p for p in path.rglob("*") if p.is_file() and not any(s in p.as_posix() for s in SKIP))


def pack(name: str, entries: list[str], out_dir: Path, stamp: str) -> tuple[Path, list[tuple[str, int, str]]]:
    zip_path = out_dir / f"csdetect_{name}_{stamp}.zip"
    manifest = []
    with zipfile.ZipFile(zip_path, "w", allowZip64=True) as zf:
        for entry in entries:
            for path in files_of(entry):
                arcname = path.relative_to(REPO_ROOT).as_posix()
                method = zipfile.ZIP_STORED if path.name.endswith(STORED) else zipfile.ZIP_DEFLATED
                info = zipfile.ZipInfo.from_file(path, arcname)
                info.compress_type = method
                digest = hashlib.sha256()
                with open(path, "rb") as src, zf.open(info, "w", force_zip64=True) as dst:
                    for chunk in iter(lambda: src.read(1 << 20), b""):
                        digest.update(chunk)
                        dst.write(chunk)
                manifest.append((arcname, path.stat().st_size, digest.hexdigest()))
    return zip_path, manifest


README = """# Group 32 data package ({stamp})

For the four of us only. These are real people's posts, from corpora whose licenses or terms do not
allow republishing them: please do not upload them anywhere public, pass them outside the team, or
commit them to the repository (`data/` and `models/` are git-ignored for this reason).

## What to download

| File | Size | Who needs it | What is in it |
|---|---|---|---|
| `{core}` | {core_mb} MB | everyone who runs code | `data/processed/` (Blocks A and B, the extra pools, the attack sets, and `v2/`: every v2 record with its split, the OpenRouter texts and the C-ReD sample), run 1's AI texts that the v2 build reads, our trigram LM (`models/trigram_kn.pkl`, needed by the maxent detector), the generation logs |
| `{raw}` | {raw_mb} MB | only to rebuild `data/processed/` from scratch | the corpora the pipeline reads: Weibo (weibo_senti_100k, simplifyweibo_4_moods), r/China_irl, the Calvillo et al. forum sentences, RedNote-Vibe, LCCC, DMSC v2, C-ReD |

Unzip both at the root of the repository (the folder with `README.md`): every path inside starts
with `data/` or `models/`.

## Not included

- API keys: never shared. Nothing needs one unless you generate new texts.
- Model weights you can download: `python scripts/download_models.py` (the released detectors and
  the Qwen scoring models, about 10 GB).
- The v2 detectors: not trained yet; shared after training if you need them (for the demo).
- Annotation files, the raw API replies, and corpora we do not use (the Korean sources, ASCEND).

## Rules

- **The v2 test split is scored once**, by `python scripts/v2_lab.py --final`. Do not score test texts
  with any detector, model or script of your own; experiment on the train and dev splits. Every
  analysis after the final run uses the saved scores in `results/v2/scores/`.
- Licenses (details in `docs/data_sources.md`): weibo_senti_100k and simplifyweibo_4_moods state none,
  and Weibo's terms forbid republishing posts; r/China_irl comments come through Arctic Shift under
  Reddit's terms; RedNote-Vibe is CC BY-NC 4.0; LCCC is MIT; DMSC v2 is CC0; the forum sentences of
  Calvillo et al. have no license file; **C-ReD has no license: research use only, never redistributed**.
- Before showing a post outside the team (slides, paper), replace user names and links
  (`csdetect.data.normalize.anonymize`) and keep excerpts short.

## Check the download

`SHA256SUMS.txt` has the SHA-256 of each zip (`Get-FileHash <file>` in PowerShell, `sha256sum` elsewhere);
`MANIFEST_core.tsv` and `MANIFEST_raw.tsv` list every file with its size and SHA-256.

## Quick start

```
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
python scripts/download_models.py
python -m pytest
python scripts/v2_report.py --data
```
"""


def write_readme(out_dir: Path, stamp: str) -> None:
    names = {k: f"csdetect_{k}_{stamp}.zip" for k in PACKAGES}
    mb = {k: round((out_dir / n).stat().st_size / 1e6) for k, n in names.items()}
    (out_dir / "README.md").write_text(README.format(stamp=stamp, core=names["core"], raw=names["raw"],
                                                     core_mb=mb["core"], raw_mb=mb["raw"]), encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    stamp = time.strftime("%Y-%m-%d")
    out_dir = REPO_ROOT / "data" / "share" / f"csdetect_data_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    sums = []
    for name, entries in PACKAGES.items():
        t0 = time.time()
        zip_path, manifest = pack(name, entries, out_dir, stamp)
        (out_dir / f"MANIFEST_{name}.tsv").write_text(
            "path\tbytes\tsha256\n" + "".join(f"{a}\t{b}\t{c}\n" for a, b, c in manifest), encoding="utf-8")
        with zipfile.ZipFile(zip_path) as zf:
            bad = zf.testzip()
        if bad:
            raise SystemExit(f"{zip_path.name}: damaged member {bad}")
        sums.append(f"{sha256(zip_path)}  {zip_path.name}")
        raw = sum(b for _, b, _ in manifest)
        print(f"{zip_path.name}: {len(manifest)} files, {raw / 1e6:.0f} MB -> {zip_path.stat().st_size / 1e6:.0f} MB "
              f"in {time.time() - t0:.0f}s", flush=True)
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    write_readme(out_dir, stamp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
