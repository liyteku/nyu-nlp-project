# Raw-data readiness audit — 29 November 2026

This audit uses the shared raw.zip, SHA-256
`cb3df2434520ac65b1ffd553d97f5c35b0ae5e680bf69ac31a3c3f31e687c579`.
No sources were fetched again, no final data split was made, no AI text was
generated and no test set was evaluated. All counts below are raw-data diagnostics,
not detector results or human-validated code-switching counts.

## Main findings

| Measure | Reddit China_irl | Weibo |
|---|---:|---:|
| Raw records | 263,861 | 119,988 |
| Empty/deleted records after diagnostic cleaning | 502 | 3 |
| Duplicate diagnostic texts, excluding empty/deleted | 8,447 | 2,572 |
| B candidates before deduplication | 32,267 | 11,298 |
| B candidates after diagnostic deduplication | 31,833 | 11,121 |
| C candidates after diagnostic deduplication | 9,418 | 2,725 |
| B candidates remaining after additionally stripping bracket codes | 31,644 | 8,505 |
| B candidates after additionally cutting repost chains | 31,644 | 5,610 |
| B candidate median length, characters | 47 | 74 |
| B candidate 95th percentile length, characters | 323 | 144 |
| Original records containing a repost marker | 0 | 56,326 |

The diagnostic deduplication key removes URLs and @mentions, collapses whitespace,
and retains case. It is **not** the final shared normalize() implementation.
Sensitivity counts use that same original set of distinct texts; texts can become
identical after bracket/repost removal, so 5,610 is not a final unique usable count.
Bracket stripping removes any square-bracketed span of 1–40 characters: it can
remove legitimate content as well as emoticon codes. Treat it as a diagnostic.
No exact overlap was found between the two sources' B-candidate diagnostic keys;
near-duplicate, thread and author overlap remain unchecked.

Reddit timestamps in this archive range from 2020-01-01 to 2022-11-03 UTC;
all 263,861 records have parseable dates before the project's cutoff. This supports
source eligibility but does not prove that every comment was written by a human.
Its exported fields are only body, created_utc and id: author/thread grouping
cannot be checked from these files. Weibo has label/review only, without per-post
dates, so historical provenance must rely on corpus documentation.

## Interpretation and decisions needed

1. **Use Reddit and Weibo as candidate pools, pending bilingual screening.**
   Candidate supply appears large enough to attempt the planned balanced-source
   pilot. Whether 750 usable items per source (or the minimum 450) survive is not
   established. Do not equate a Latin-letter match with a valid language switch.
2. **Weibo formatting needs attention before freezing.** Bracket codes such as
   `[good]` and English in quoted/reposted content inflate the candidate count.
   About half of initial unique B candidates fail the bracket/repost sensitivity
   check. Apply the eventual shared cleaning policy consistently to human and AI.
3. **Agree on length and quotation policies.** Reddit has a long tail up to
   7,584 characters, whereas this Weibo candidate pool tops out at 248. A 20–500
   character diagnostic window leaves 25,979 Reddit and 10,839 Weibo B candidates
   before bracket/repost sensitivity filtering; this is not a recommended frozen
   threshold. Match lengths within source and inspect long quotations.
4. **The old plan's Weibo count of 8,297 is not reproduced.** The unchanged current
   candidate function finds 11,298 B matches in this archive. Reconcile data version
   and preprocessing before reusing the old number in a paper.
5. **C is not strictly a subset of B.** B excludes all-uppercase words and requires
   a word of length three; C permits three words of length two. There are 523 Reddit
   and 244 Weibo raw C matches that fail B. Do not subtract C from B as disjoint levels;
   neither predicate is a human annotation of level 1 or level 2.

An assistant-assisted qualitative look at 20 calibration examples found ordinary
English insertions alongside brands, romanization, acronyms, quoted material,
reposts and advertising. This is exploratory inspection, not independent human
annotation and not an acceptance-rate estimate. No gold labels were filled in.

## Other supplied data

Calvillo contains 2,952 rows: 1,476 code-switch and 1,476 non-code-switch. Keep it in
Block B. Alignment and translation integrity still need checking during block
construction. Its existing surprisal columns are not outputs of our own trigram LM.
KOTE has 40,000 headerless rows; NSMC has 200,000 rows; BEEP has 2,033,893 nonempty
lines. These are inventories only. Korean inclusion still needs the Korean-speaking
member's screening gate; dataset size is not evidence that the gate passed.

## Ready for the team

`scripts/audit_raw_data.py` reproduces the main-source counts, input hashes and
sample selection with seed 4692026. Run from the repository root:

```sh
.venv/bin/python scripts/audit_raw_data.py --output cache/raw-audit-new-run
```

The prepared local folder is `cache/raw-audit-2026-11-29-v2/` (ignored by git):

- summary.json: machine-readable source counts and input hashes.
- calibration_A.tsv / calibration_B.tsv: the same 50 posts, 25 per source.
- screening_A.tsv / screening_B.tsv: a separate 300 posts, 150 per source.
- sample_locations.json: mapping back to original file/record locations.

Both annotators get identical blank rows, label independently, then compare the
50 calibration judgments before labeling the 300 screening posts. Follow
[annotation_guidelines.md](annotation_guidelines.md). The sheets replace @mentions
and URLs but are not guaranteed free of every personal detail. Keep them inside the
team; do not commit their text. If final candidate preprocessing changes, regenerate
and record a new screening population rather than claiming these estimate its yield.
There are no trained/test labels and no dataset split assignments in these files.
The initial 50 include examples inspected by the assistant; they cannot be counted
as an independent assistant-versus-human agreement study.

## Levi deliverable status

Features, maxent, seven experiment configurations and train/dev guards are ready
locally. A Unicode bug was fixed: × and ÷ are no longer treated as Latin letters.
No empirical name/acronym exceptions were fitted without annotations. The full
human-versus-AI language-tag audit still requires real dev AI samples.

Next dependencies: team agreement on sources/cleaning; Lewis's frozen tokens and
group splits plus trained LM; James's matching cleaned AI examples; bilingual
screening. Then run development experiments and deliver the real ablation table.
This implementation has been integrated with the verified main snapshot 9f9adaa
(25 November), preserving the team's added fetch scripts and documentation. Raw corpora and screening text are excluded from the patch.
