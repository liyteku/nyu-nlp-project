# data/

| Folder | What goes here | In git? |
|---|---|---|
| `raw/` | Downloads, unchanged, one folder per source (`raw/weibo_senti_100k/`, `raw/calvillo2020/`, ...), and raw LLM replies (`raw/generation/`) | No |
| `processed/` | Our JSONL files in the shared format ([../docs/data_format.md](../docs/data_format.md)); the test split in its own file | No |
| `annotation/` | Screening, blind-test and tag-check files ([../docs/annotation_guidelines.md](../docs/annotation_guidelines.md)) | No |
| `samples/` | Small made-up examples for testing code | Yes |

Raw, processed and annotation files stay out of git (see `.gitignore`): several sources have no license or do not allow their text to be republished, and the files hold posts by real people. Share them privately within the team. Where each source comes from is in [../docs/data_sources.md](../docs/data_sources.md).

To get `raw/`: unzip the team's shared copy so that each source sits directly in its own folder, e.g. `data/raw/weibo_senti_100k/weibo_senti_100k.csv`. Then run `python scripts/fetch_all.py` from the repository root: it skips every file already in place and downloads whatever is missing. It checks only that a file exists, not its contents, so to replace a damaged file, delete it first or pass `--force`.

`samples/sample.jsonl` holds invented toy records (`"source": "toy"`, generator `example-llm`, placeholder dates) that show every kind of record: all three blocks, all six versions, stored tokens and language tags, and one AI text that was asked to code-switch but stayed in Chinese, which the checker marks. Use them to test code only, never in experiments.
