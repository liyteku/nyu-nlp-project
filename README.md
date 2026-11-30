# Can AI-Text Detectors Handle Code-Switching Between English and Asian Languages?

Final project for NYU CSCI-UA 0469 Natural Language Processing (Fall 2026), Group 32: James Shin, Lewis Zhao, Gunn Sukhum and Levi Zhu.

People who speak two languages often mix them in one message. This is called code-switching: 我今天 meeting 太多了, or 오늘 deadline이라서 너무 바빠. Social-media platforms need AI-text detectors to tell posts written by people from posts written by machines, but to our knowledge nobody has tested these detectors on code-switched posts. We test them on casual Chinese–English and Korean–English posts, measure whether code-switching itself changes their scores, and build our own detector for such text.

**Status (29 November 2026).** The revised plan replaces our proposal. Shared helpers and Levi’s feature extraction, maxent classifier, and train/dev experiment runner are implemented. Other components still contain stubs; no real-data experiment results have been produced. See [Levi’s implementation and handoff](docs/levi_implementation.md). The full plan is in [docs/research_plan.md](docs/research_plan.md).

**Raw-data audit (29 November).** The shared archive has been audited locally; see [counts, caveats and screening handoff](docs/raw_data_audit_2026-11-29.md). Candidate counts are not validated code-switching counts. No dataset split or real classifier result has been produced.

## The task and its answer key

Input: one post. Output: human-written or AI-generated.

The answer key is each text's **provenance**, and it is fixed before any system runs:

- **human**: the text comes from a public corpus and is dated before 30 November 2022, the day ChatGPT was released;
- **ai**: we generated the text ourselves with an LLM and logged the model and the date.

No model, rule or annotator decides the provenance. Detectors see only the text and output a score; the evaluation then compares the scores with the provenance.

We also mark the language of each word (Chinese, Korean or English) with a fixed rule based on writing systems. These **language tags** are only used to compute features. They are never the answer key.

## Three questions

| | Question | How we answer it |
|---|---|---|
| 1 | Do existing detectors work on code-switched posts? | Run about ten off-the-shelf detectors on human and AI code-switched posts, and on monolingual posts from the same sources for comparison |
| 2 | Does code-switching itself change a detector's score? | Compare the scores of the same content written with and without code-switching, for human text and for AI text |
| 3 | Can we build a detector for code-switched posts? | Our own trigram language model and maximum-entropy classifier, adding n-gram, language-model and code-switching features one group at a time |

## Data

| Block | Human side (provenance = human) | AI side (provenance = ai) | Used for |
|---|---|---|---|
| A: Chinese–English, main | 1,500 code-switched posts from Weibo and Reddit, plus 1,500 Chinese-only posts from the same sources | A matched text per post, written by an LLM from a description of the post's topic; for code-switched posts also a paraphrase | Questions 1 and 3; train/dev/test |
| B: Chinese–English, paired | 1,476 code-switched forum sentences, each with a human Chinese translation and a matched Chinese-only sentence (Calvillo et al., 2020) | A code-switched sentence per group and the same model's Chinese-only rewrite of it | Question 2; dev/test only |
| C: Korean–English, small | 600 code-switched and 600 Korean-only comments, only if enough usable posts exist by 22 November | A matched text per post | Question 1; dev/test only |

Raw and processed data are not in this repository (see [data/README.md](data/README.md)). `data/samples/sample.jsonl` has made-up examples of every kind of record.

## Repository layout

| Path | What it is | Owner |
|---|---|---|
| `csdetect/io.py`, `schema.py`, `codeswitch.py` | Shared helpers: JSONL files, record checks, language tags and switch points (written) | shared |
| `csdetect/data/` | Tokenizer and candidate filter (written); loaders, cleaning, block building (stubs) | Lewis |
| `csdetect/generation/` | Prompt templates (draft); generation and output cleaning (stubs) | James |
| `csdetect/lm/` | Our trigram language model (stub); surprisal at switch points (written) | Lewis |
| `csdetect/detector/` | Features, maxent classifier, four ablations and three probes (implemented) | Levi |
| `csdetect/offtheshelf/` | The existing detectors we evaluate (stubs) | Gunn |
| `csdetect/evaluation/` | Splits, metrics, statistics, agreement (stubs); simple baselines (written) | Gunn |
| `scripts/check_samples.py` | Validate a data file and show where each text switches | shared |
| `scripts/fetch_all.py`, `scripts/fetch/` | Download every raw source (one script per source) | shared |
| `tests/` | pytest tests | everyone |
| `data/` | `raw/`, `processed/` and `annotation/` stay out of git; `samples/` has toy examples | |
| `results/` | Detector scores by record id, and result tables | Gunn |
| `docs/` | Plan, data format, data sources, annotation guidelines, detectors, related work | |
| `proposal/` | The proposal as submitted, kept for the record | |

A stub raises `NotImplementedError` and its docstring says what to build. The signatures are suggestions: change them if you need to, but tell the team when you change something other parts use.

## Setup

Python 3.10 or newer.

```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt

python -m pytest                       # run the tests
python scripts/check_samples.py        # check the toy data
python scripts/fetch_all.py            # download any raw data you are missing
```

Run commands from the repository root. The trigram-LM tests are skipped until `TrigramLM.fit` is written.

## Working together

- Pull before you start, and commit small changes often with clear messages.
- For bigger changes, work on a branch (`git switch -c levi/cs-features`) and open a pull request.
- Run `python -m pytest` before you push.
- Never commit data from `data/raw/`, `data/processed/` or `data/annotation/`, API keys (keep them in a `.env` file) or model files. `.gitignore` already excludes them.
- If you change the data format, update [docs/data_format.md](docs/data_format.md) and `csdetect/schema.py` in the same commit.
- Do not open the test split before the final run on 4 December.
- Write meeting notes in [docs/meeting_notes.md](docs/meeting_notes.md).

## Schedule

| Date | Milestone |
|---|---|
| 18–24 Nov | Collect and screen human posts; decide on Korean–English (22 Nov); generate the AI texts |
| 25 Nov – 1 Dec | All detectors scored on the dev split; our detector and its ablation; optional first draft (1 Dec) |
| 3 Dec | Freeze code, thresholds and the final-run configuration |
| 4 Dec | The one run on the test split |
| 3, 8, 10 Dec | Class presentations |
| 10 Dec | Final paper (6 to 10 pages, ACL format) and code |

The day-by-day version is in [docs/research_plan.md](docs/research_plan.md#14-schedule).

## Documents

- [docs/research_plan.md](docs/research_plan.md): goals, questions, design, evaluation, roles, schedule, risks
- [docs/data_format.md](docs/data_format.md): the record format every stage reads and writes
- [docs/data_sources.md](docs/data_sources.md): where the human posts come from and how to get them
- [docs/annotation_guidelines.md](docs/annotation_guidelines.md): what we label by hand and how we report agreement
- [docs/detectors.md](docs/detectors.md): the existing detectors we run, with access and cost
- [docs/related_work.md](docs/related_work.md): papers to cite, and what we can and cannot claim
- [docs/meeting_notes.md](docs/meeting_notes.md): notes from team and mentor meetings
