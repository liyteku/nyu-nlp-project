# Shared data format

Every stage reads and writes JSON Lines (`.jsonl`): one JSON object per line, UTF-8. Use `read_jsonl` and `write_jsonl` from `csdetect/io.py`, and check a file with:

```
python scripts/check_samples.py path/to/file.jsonl
```

`data/samples/sample.jsonl` has a made-up example of every kind of record.

## The two fields not to confuse

- **`provenance`** (`human` or `ai`) is the answer key. It is written once, when the text is collected or generated, from where the text came from. Nothing in the pipeline predicts or changes it.
- **`lang_tags`** are language tags for single tokens (`zh`, `ko`, `en`, `mixed`, `other`), given by the script rule in `csdetect/codeswitch.py`. They are only used to compute features.

A detector may read only `text`, `tokens` and `pair`. Pass records to detectors through `csdetect.schema.detector_input`, which drops everything else, including the id.

## Groups

A group is one original human post plus every text made from it: its AI versions, and in Block B its translation and control sentence. All records of a group have the same `group_id`, which is the `id` of the original post. Splits are made by group.

## Fields

| Field | Required | Values | Meaning |
|---|---|---|---|
| `id` | yes | string | Unique id. Original posts: `<source>-<number>`, e.g. `weibo-000123`. Other records: `<group_id>.<version>` plus a short generator name for AI texts, e.g. `weibo-000123.topic.gpt` |
| `group_id` | yes | string | The `id` of the group's original human post (for the original itself, its own `id`) |
| `block` | yes | `A`, `B`, `C` | Data block: A = Chinese–English main, B = Chinese–English paired, C = Korean–English |
| `pair` | yes | `zh-en`, `ko-en` | Language pair of the block, also for the monolingual texts in it |
| `source` | yes | string | Where the group's human post comes from: `weibo_senti_100k`, `reddit_china_irl`, `calvillo2020`, `beep`, `nsmc`, `kote` or `toy` (see [data_sources.md](data_sources.md)) |
| `provenance` | yes | `human`, `ai` | **The answer key** |
| `condition` | yes | `cs`, `mono` | Code-switched, or written in the main language only |
| `version` | yes | see below | What this text is within its group |
| `date` | yes | `YYYY`, `YYYY-MM` or `YYYY-MM-DD` | Human: the day the text was posted or, if the source has no dates for single posts, the date by which the corpus was public. Must be before 2022-11-30. AI: the day it was generated |
| `text` | yes | string | The normalized text (`csdetect.data.normalize`). This is what detectors see |
| `generator` | AI only | string | Exact model name and version |
| `cs_level` | no | `0`, `1`, `2` | Code-switching level from screening by hand ([annotation_guidelines.md](annotation_guidelines.md)); code-switched posts have 1 or 2 |
| `split` | no | `train`, `dev`, `test` | Set by the split code. Blocks B and C have no `train` |
| `text_raw` | no | string | The text before `normalize`, with only user names and links replaced by `@USER` and `HTTPURL`: for a human text, the post as published; for an AI text, the model's reply after the wrappers were stripped (`csdetect.generation.clean`) |
| `tokens` | no | list of strings | Tokens from `csdetect.data.tokenizer.tokenize`, stored once so that every stage uses the same ones |
| `lang_tags` | no | list of strings | One language tag per token. Needs `tokens` |
| `meta` | no | object | Anything else: prompt version, the topic description, notes |

### Values of `version`

| `version` | `provenance` | Meaning |
|---|---|---|
| `original` | human | The post as published; the text its group is built around |
| `translation` | human | A person's translation of the original into Chinese only (Block B) |
| `control` | human | A Chinese-only sentence by another writer, matched to the original (Block B) |
| `topic` | ai | Written by a model from a one-sentence description of the original |
| `paraphrase` | ai | A model's rewording of the original |
| `mono_rewrite` | ai | The model's Chinese-only rewrite of its own `topic` text (Block B) |

To add a field, either put it in `meta` or add it to this table and to `OPTIONAL_FIELDS` in `csdetect/schema.py` in the same commit. The checker rejects fields it does not know.

## Rules the checker enforces

- Ids are unique within a file.
- `version` fits `provenance`, AI records have a `generator`, and human records have none.
- Human records are dated before 2022-11-30. A partial date must be safe as a whole: `2022` is rejected, `2022-10` is accepted.
- `translation`, `control` and `mono_rewrite` are monolingual.
- Within a group, all records share `block`, `pair`, `source` and `split`, and `topic` and `paraphrase` texts have the same `condition` as the original post.
- `lang_tags` has one allowed tag per token.

## Example

A human post and the two AI texts made from it:

```json
{"id": "toy-a-001", "group_id": "toy-a-001", "block": "A", "pair": "zh-en", "source": "toy", "provenance": "human", "condition": "cs", "version": "original", "date": "2020-01-01", "split": "train", "text": "我今天 meeting 太多了，晚上还要赶 deadline", "cs_level": 1, "text_raw": "@USER 我今天 meeting 太多了，晚上还要赶 deadline😭 HTTPURL", "tokens": ["我", "今天", "meeting", "太多", "了", "，", "晚上", "还要", "赶", "deadline"], "lang_tags": ["zh", "zh", "en", "zh", "zh", "other", "zh", "zh", "zh", "en"]}
{"id": "toy-a-001.topic.example", "group_id": "toy-a-001", "block": "A", "pair": "zh-en", "source": "toy", "provenance": "ai", "condition": "cs", "version": "topic", "date": "2026-11-18", "generator": "example-llm", "split": "train", "text": "今天的会议特别多，晚上我还得赶一个 deadline。", "meta": {"prompt": "v1-draft", "topic": "抱怨今天会议太多，晚上还要赶截止日期"}}
{"id": "toy-a-001.paraphrase.example", "group_id": "toy-a-001", "block": "A", "pair": "zh-en", "source": "toy", "provenance": "ai", "condition": "cs", "version": "paraphrase", "date": "2026-11-18", "generator": "example-llm", "split": "train", "text": "今天 meeting 多到不行，晚上还得赶 deadline", "meta": {"prompt": "v1-draft"}}
```

## Other files

- **Scores** go to `results/scores/<detector>.jsonl`, one line per record: `{"id": ..., "score": ...}`. A higher score always means more AI-like; `null` means the detector gave no score. Score files hold no text, so they can be committed.
- **Annotation files** hold post text, so they stay in `data/annotation/`, outside git.

## Q4 files (code-switching as an evasion attack)

Made by `scripts/attack.py` (docs/research_plan.md, section 19), all outside git except the score files:

- `data/processed/attack/contexts.jsonl`: the human posts the comments reply to, `{id, source, text, tokens, set, fold, target_chars}`; `set` is `pilot` or `main`.
- `data/processed/attack/ai_attack_<set>.jsonl`: the AI comments. They are not Block A, B or C records and are not checked by `validate_records`: `version` is replaced by `attack_condition` (`plain`, `cs`, `syn`, `swap`), and `group_id` is the context. Other fields as above (`provenance` is always `ai`), plus `generator`, `fold`, `cs_level`, `n_english` and the generation details in `meta`.
- `data/processed/attack/attack_back_main.jsonl`: the defense that translates English words back into Chinese, one record per translated text, with `source_id` (the comment or the Block A dev human post it came from) and the original's `provenance`.
- `data/processed/attack/token_stats_<kind>_<scoring>.jsonl`: per-token values of the zero-shot scores (`csdetect/offtheshelf/token_stats.py`), no text.
- Scores: `results/scores/attack/` (comments), `attack_back/` (translations) and `attack_pilot/`, in the format above.
