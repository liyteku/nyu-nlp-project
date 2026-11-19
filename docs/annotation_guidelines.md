# Annotation guidelines

We label three things by hand ([research_plan.md](research_plan.md), section 11). None of them decides whether a text is human or AI: that is fixed by where the text came from.

| Task | What is labeled | Who | Double-annotated |
|---|---|---|---|
| 1. Screening | The code-switching level of each candidate human post | The two Chinese–English bilinguals; the Korean–English bilingual for Korean | 300 Chinese posts (150 Korean posts if we find a second annotator) |
| 2. Blind test | Human or AI? How natural is the code-switching? | The two Chinese–English bilinguals | 200 posts |
| 3. Language tags | What each Latin-letter word really is | The two Chinese–English bilinguals | 100 posts |

General rules:

- Annotators work alone and do not see each other's answers until both have finished.
- Annotation files contain post text, so they live in `data/annotation/`, outside git.
- Agreement is Cohen's kappa (`csdetect.evaluation.agreement.cohen_kappa`), reported next to the plain share of items on which the two agree. Published agreement on similar judgments is moderate (Yong et al., 2023, report a Fleiss' kappa of 0.64 for the naturalness of English–Chinese text), so a middling value is normal and is reported as it is.
- When a case is unclear, choose the most likely answer, write a note, and bring it to the next meeting. Every decision we make is added to this file.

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

Procedure:

1. Both annotators label the same 50 posts, compare, and fix the guidelines where they disagreed.
2. Both label the same 300 posts without consulting. We report kappa for the three levels and for the yes/no decision (level 0 against levels 1 and 2), then settle each disagreement by discussion.
3. The remaining candidates are split between the two annotators and labeled once.

File: `data/annotation/screening_<pair>_<annotator>.tsv` with columns `id`, `text`, `cs_level`, `drop`, `note`. The `text` column shows the post with user names and links already replaced.

Still to decide: length limits for posts (set after looking at the lengths of the candidates).

## Task 2: blind test

Purpose: to check that the AI posts are not obviously fake, and to get a human baseline for the detectors.

- Material: 100 human and 100 AI code-switched posts from the dev split of Block A, taken from 200 different groups so that no post appears next to its own AI version. They are shuffled and shown as normalized text with no id and no other information. The member who built the AI side prepares the file.
- For each post the annotator answers:
  1. Human-written or AI-generated?
  2. How natural is the code-switching? 1 = not natural at all; 2 = I can imagine someone from another region or background writing this; 3 = I can imagine writing this myself. (The scale of Yong et al., 2023.)
  3. Tick "seen before" if you remember the post from screening. Such posts are left out of that annotator's scores.
- Do the blind test several days after screening.
- We report each annotator's accuracy on question 1, kappa for questions 1 and 2, and the mean naturalness of human posts and of AI posts by generator.

Human judges are not expected to do well: in XDAC, reviewers took 67.1% of LLM-written Korean comments for human ones. Whatever the result, it is reported.

File: `data/annotation/blind_<annotator>.tsv` with columns `item`, `text`, `guess`, `natural`, `seen`. The key that maps `item` to record ids stays with the member who prepared the file until both annotators are done.

## Task 3: spot check of the language tags

Purpose: to measure how often the script rule is right when it tags a Latin-letter word as English.

- Material: 100 posts from the dev split of Block A, half human and half AI, tokenized with our tokenizer.
- For each token that the rule tags `en` or `mixed`, the annotator chooses one of:
  - **E**: an ordinary English word;
  - **N**: a name, brand, acronym or title;
  - **O**: something else (romanized Chinese or Korean, laughter, leftover code or user name).
- We report kappa over the tokens, settle disagreements, and then report the share of `en` tags that are really English words, separately for human and AI posts. If the rule is much less accurate on one side, the code-switching features could leak the provenance, and we say so.
- Tokenization mistakes are noted in a separate column, not fixed.

File: `data/annotation/tags_<annotator>.tsv` with columns `id`, `token_index`, `token`, `choice`, `note`.

## Korean

Only one of us reads Korean, so the Korean screening cannot be double-annotated inside the team. We try to find a second Korean–English bilingual to label 150 posts. If we cannot, the paper says that the Korean posts were screened by one person.
