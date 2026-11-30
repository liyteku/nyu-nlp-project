# Annotation guidelines

We label three things by hand ([research_plan.md](research_plan.md), section 11). None of them decides whether a text is human or AI: that is fixed by where the text came from.

| Task | What is labeled | Who | Double-annotated |
|---|---|---|---|
| 1. Screening | The code-switching level of each candidate human post | A fixed rule decides; independent judges (Claude subagents) label samples to check and correct it (see below) | Rule against judge on 3 × 300 tuning posts and 200 fresh posts |
| 2. Blind test | Human or AI? How natural is the code-switching? | Lewis Zhao, the one Chinese–English bilingual annotator | No (one annotator) |
| 3. Language tags | What each Latin-letter word really is | Lewis Zhao | No (one annotator) |

General rules:

- Annotators work alone and do not see each other's answers until both have finished.
- Annotation files contain post text, so they live in `data/annotation/`, outside git.
- Agreement is Cohen's kappa (`csdetect.evaluation.agreement.cohen_kappa`), reported next to the plain share of items on which the two agree. Published agreement on similar judgments is moderate (Yong et al., 2023, report a Fleiss' kappa of 0.64 for the naturalness of English–Chinese text), so a middling value is normal and is reported as it is.
- When a case is unclear, choose the most likely answer, write a note, and bring it to the next meeting. Every decision we make is added to this file.

Filling in the files:

- Do task 2 (blind test) first: 4 of its human posts are also in the human anchor of task 1, which shows only human posts, and so would give their answer away.
- The files are Excel workbooks: open them with a double click. Fill in only the shaded answer columns; where the answers are fixed (H/A, 1–3, E/N/O, 0–2) the cell has a drop-down list. The second sheet repeats the instructions in short. Do not change the item numbers, ids or texts; sorting and filtering are fine. Save as .xlsx under the same name.
- `csdetect.io.read_table` also reads the same tables as .tsv, .csv or .txt, and `python scripts/annotation_files.py to-xlsx --annotators <name>` turns such text tables into workbooks, keeping the answers already in them (the old file is kept as `.bak`). Changed 28 November: the first files were tab-separated text, which Excel did not open well.
- Never upload the files to an online spreadsheet (Google Sheets, Tencent Docs, Feishu): they contain the post texts, which stay on this computer.

## Task 1: screening candidate posts

The candidate rule (`csdetect/data/candidates.py`) only finds posts with Chinese (or Korean) text and Latin-letter words. The annotator decides whether the post really code-switches, by giving it a level.

| Level | Meaning | Chinese–English | Korean–English |
|---|---|---|---|
| 0 | Not code-switched: the only Latin-letter items are names, brands, acronyms, titles or links | 今天去看 NBA 了; iPhone 又涨价了 | tvn 드라마 재밌다 |
| 1 | Insertion: one or two ordinary English words, each on its own | 我今天 meeting 太多了 | 오늘 meeting 너무 길었어 |
| 2 | Phrase level or more: an English phrase of two or more words, three or more English words in the post, or an English word with a Korean ending attached | 房间还在，still available | 오늘 deadline이라서 너무 바빠 |

What counts as an English word:

- **Counts:** ordinary English words written in Latin letters, however common they are in Chinese or Korean (ok, bye, sorry, meeting).
- **Does not count:** names of people, places, brands, products, shows and songs; acronyms (NBA, KTV, sns, ost); user names, links and file names; laughter and emoticons written in letters (haha, lol, XD, orz); romanized Chinese or Korean (jiayou, yyds, daebak); quoted lyrics, titles and slogans.
- An English word with a Korean ending attached (meeting하고, cute하다) makes the post level 2.

Leave a post out, with a reason in the `drop` column, if it is:

- mostly English (the main language must be Chinese or Korean);
- not a message by a person: spam, a list of ads, lyrics only, automatic text;
- mostly a quote or repost of someone else's text;
- a duplicate of a post already seen;
- impossible to understand, or full of personal details that cannot be removed.

Decisions made while screening (they apply to the rule and to every judge):

- Clipped and Reddit words count like "app": sub, mod, edit. So do nationality and language words (Chinese, English, Asian), days, months and holidays.
- The suffix in 傻笑ing counts as an English insertion. "via" counts as a word, but a post that uses it as an attribution ("图via网络", "via@name") is a share post and stays out of Block A.
- A word used as part of a name does not count, even if it is an ordinary word on its own ("Range Rover", "singapore river", "steam deck").
- Single advertising, prize and sales posts by brand accounts are not casual messages: they stay out of Block A (filter `promo`).

### Procedure (HANDOVER.md, decision 4)

Screening is no longer done by two people by hand. A fixed rule assigns the level (`cs_level` in `csdetect/data/candidates.py`), independent judges label samples, and the rule is corrected where they disagree. The judges are Claude subagents that see only the post id and the normalized text, read the post texts as data, label them with the instructions of this section, and never see the rule's level. Their labels decide nothing about provenance.

1. Draw about 300 posts that could enter Block A and contain Latin letters, stratified by source (Weibo, Reddit) and rule level (50 per cell), never reusing a post from an earlier round (`python scripts/screening.py sample --round N`).
2. Three judges label 100 posts each and write `judge<k>.jsonl` with `id`, `cs_level`, `drop` and `note`.
3. Compare (`python scripts/screening.py compare --round N`): confusion matrix, Cohen's kappa for the three levels and for yes/no (level 0 against 1–2), and the list of disagreements.
4. Fix the rule (stoplist, capitals, titles, filters for the drops) and repeat on a new sample. Stop at a yes/no kappa of 0.8 or after three rounds.
5. Freeze the rule and check it once on posts never used for tuning: 100 code-switched posts drawn from the Block A train and dev splits and 100 rule-level-0 posts with Latin letters, two judges (`python scripts/screening.py sample-final --round 4`).

Results, from `data/annotation/screening/round<N>/agreement.json` (posts that neither the rule nor the judge dropped):

| Round | Rule | Posts | Kappa, yes/no | Kappa, levels | Agreement, yes/no | Weibo yes/no | Reddit yes/no |
|---|---|---|---|---|---|---|---|
| 1 | v1 | 290 | 0.593 | 0.659 | 80.3% | 0.406 | 0.785 |
| 2 | v2 | 286 | 0.717 | 0.759 | 86.4% | 0.683 | 0.751 |
| 3 | v3 | 281 | 0.733 | 0.749 | 87.5% | 0.705 | 0.761 |

The rule did not reach 0.8, so it was frozen after the third round (version v4: v3 plus two small fixes from round 3). Most remaining disagreements are names written in lower case (galaxy tab, all blacks), titles and slogans without quotation marks, and words the judges read as part of a brand; the rule errs towards calling such posts code-switched (in round 3, 28 posts rule 1–2 against judge 0, and 7 posts rule 0 against judge 1–2).

**Final check of the frozen rule (round 4).** 200 posts never used for tuning: 100 code-switched posts of Block A (train and dev splits only, 50 per source) and 100 rule-level-0 posts with Latin letters (50 per source), two judges. On the 192 posts that neither side dropped: yes/no kappa 0.635, kappa for the levels 0.642, yes/no agreement 81.8%. The judges called 78 of the 97 Block A code-switched posts code-switched (80.4%), and dropped 3 more as advertising or quotations. Every post at rule level 2 was confirmed (20 of 20); the errors are at level 1, where the one English word is often a name in lower case (bing, outlook, wong), a capitalized name at the start of a sentence (Springer) or a product name (Galaxy note). The paper reports this precision as a limitation of the code-switched human side.

**Human anchor (optional).** One bilingual member labels 100 of the 200 final-check posts (half of them code-switched by the rule) with the instructions of this section, alone and without the rule's or the judges' answers: `python scripts/screening.py hand-sample --annotator <name>` writes `data/annotation/screening/round4/hand_<name>.xlsx` (fill in `cs_level`, and `drop` with a reason if the post should not be used), and `python scripts/screening.py hand-compare --annotator <name>` writes the kappa against the rule and against the judges, and the Block A precision by this person, to `agreement_hand_<name>.json` in the same folder.

Known issue, left in the frozen rule: the dictionary of proper nouns (Webster's Second International, 1934) lacks some modern words and lists them with a capital only, so "mod" (moderator) does not count. This lowers recall (such posts stay out of Block A), not precision.

Files: `data/annotation/screening/round<N>/` (`batch*.jsonl`, `judge*.jsonl`, `key.jsonl`, `agreement.json`, `disagreements.tsv`), outside git.

The length limits for Block A were set from the length distribution of the candidates: 15 to 200 characters after normalizing (`csdetect/data/blocks.py`).

## Task 2: blind test

Purpose: to check that the AI posts are not obviously fake, and to get a human baseline for the detectors.

- Material: 100 human and 100 AI code-switched posts of Block A, taken from 200 different groups so that no post appears next to its own AI version. They are shuffled and shown as normalized text with no id and no other information. The member who built the AI side prepares the file. Since run 2 (29 November; [research_plan.md](research_plan.md), section 20) the AI posts are DeepSeek-V4.1-Flash's and all 200 posts come from the test split, which the annotator had not seen; the run-1 file, with local-model posts from the dev split and the answers given so far, is kept in `data/archive/run1_local/annotation/`.
- For each post the annotator answers:
  1. Human-written or AI-generated?
  2. How natural is the code-switching? 1 = not natural at all; 2 = I can imagine someone from another region or background writing this; 3 = I can imagine writing this myself. (The scale of Yong et al., 2023.)
  3. Tick "seen before" if you remember the post from screening. Such posts are left out of that annotator's scores.
- Do the blind test several days after screening.
- We report the annotator's accuracy on question 1 (and how many AI posts were taken for human) and the mean naturalness of human posts and of AI posts by generator. With one annotator (decided 26 November) there is no kappa; `score` reports it only when two annotators' files exist.

Human judges are not expected to do well: in XDAC, reviewers took 67.1% of LLM-written Korean comments for human ones. Whatever the result, it is reported.

File: `data/annotation/blind_<annotator>.xlsx` with columns `item`, `text`, `guess`, `natural`, `seen`, made by `python scripts/annotation_files.py make --annotators <a> <b>` (together with the task 3 files). Choose `H` or `A` in `guess` and 1, 2 or 3 in `natural`, and `x` in `seen` for a post you remember. Items are numbered (`b001`, ...) because a record id would give the answer away. The key that maps items to record ids is `data/annotation/blind_key.json`: annotators must not open it until both have finished. `python scripts/annotation_files.py score --annotators <a> <b>` then writes the numbers to `results/tables/annotation_blind.json`.

## Task 3: spot check of the language tags

Purpose: to measure how often the script rule is right when it tags a Latin-letter word as English.

- Material: 100 posts from the dev split of Block A, half human and half AI, tokenized with our tokenizer. In run 2 each AI post was replaced by DeepSeek's post of the same group; the human posts and the answers on them stayed (`python scripts/annotation_files.py run2 --annotators <a>`).
- For each token that the rule tags `en` or `mixed`, the annotator chooses one of:
  - **E**: an ordinary English word;
  - **N**: a name, brand, acronym or title;
  - **O**: something else (romanized Chinese or Korean, laughter, leftover code or user name).
- We report the share of `en` tags that are really English words, separately for human and AI posts (with two annotators, also kappa over the tokens, after which disagreements are settled). If the rule is much less accurate on one side, the code-switching features could leak the provenance, and we say so.
- Tokenization mistakes are noted in a separate column, not fixed.

File: `data/annotation/tags_<annotator>.xlsx` with columns `item`, `token_index`, `token`, `context`, `choice`, `note`, one row per tagged token; `context` is the post with the token in 【】. Choose `E`, `N` or `O` in `choice`. The posts are not those of task 2 and, where there are enough, come from other groups. The key is `data/annotation/tags_key.json`; the scores go to `results/tables/annotation_tags.json`.

## Korean

Only one of us reads Korean, so the Korean screening cannot be double-annotated inside the team. We try to find a second Korean–English bilingual to label 150 posts. If we cannot, the paper says that the Korean posts were screened by one person.
