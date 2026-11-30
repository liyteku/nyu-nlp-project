# Data sources

Human text must be older than ChatGPT, so every human post needs a date before 30 November 2022: the day it was posted or, when a source has no dates for single posts, the date by which the corpus was already public. Raw files go in `data/raw/<source>/` and are never committed (see [../data/README.md](../data/README.md)).

`python scripts/fetch_all.py` downloads every source below with one script per source (`scripts/fetch/`), skipping files already on disk. The GitHub files are fetched from pinned commits, so a fresh download is byte-identical to the team's copy. The Reddit comments come from a live archive and may differ when fetched again, so the usual way to get the data is to unzip the team's shared copy of `data/raw/`.

Availability was checked on 18 November 2026. "Downloaded" means the file was fetched and inspected that day; "page seen" means the hosting page listed the files but we still have to download them ourselves.

## The shared snapshot (raw data, version 1)

All results use one frozen copy of `data/raw/`: `raw.zip`, 134,838,297 bytes, SHA-256 `cb3df2434520ac65b1ffd553d97f5c35b0ae5e680bf69ac31a3c3f31e687c579`. Its top folder is `raw/`, so it is unzipped into `data/` and holds 44 files. Check the hash before unzipping. The GitHub sources can be fetched again byte-identically with `scripts/fetch_all.py`; the Reddit part cannot, so the zip is the reference copy.

## Candidate counts

The counts below come from one fixed rule, implemented in `csdetect/data/candidates.py` (`is_candidate`), and are computed by `scripts/source_stats.py` (written to `results/tables/source_stats.json`). After links and @mentions are removed, a post is

- a **B candidate** if it has at least 4 Chinese characters (Hangul syllables for Korean) and at least one Latin-letter word of 3 or more letters that is not all capitals;
- a **C candidate** if it has at least 4 Chinese characters (Hangul syllables) and at least 3 Latin-letter words.

These are candidates only. Which posts enter the data as code-switched is decided by the level rule (`cs_level`, rule version v4), which was tuned against independent judgments in three rounds and then frozen ([annotation_guidelines.md](annotation_guidelines.md), task 1).

| Source | Posts | B / C on the raw text | B / C on the normalized text | Pass every Block A filter | of which level 1 / 2 | of which no Latin letter |
|---|---|---|---|---|---|---|
| weibo_senti_100k | 119,988 | 11,311 / 2,783 | 5,204 / 1,297 | 48,789 | 1,338 / 520 | 41,746 |
| reddit_china_irl | 263,860 | 32,845 / 10,257 | 31,843 / 9,196 | 148,142 | 8,695 / 4,050 | 114,331 |

Normalizing halves the Weibo candidates: repost chains (`//@...`), Latin emoticon codes such as `[good]` and `[ok]`, and hashtags carry many of the Latin words. The earlier figure of 8,297 Weibo B candidates was counted differently and is replaced by these.

Block A filters, by number of posts they remove (a post can fail several; computed by the same script):

| Reason | Weibo | Reddit |
|---|---|---|
| length outside 15–200 characters after normalizing | 45,377 | 98,669 |
| nothing left after normalizing (pure repost) | 16,303 | 2,047 |
| fewer than 4 Chinese characters | 8,626 | 16,089 |
| share, repost or check-in boilerplate | 5,234 | 15 |
| characters lost to the encoding ("?" between Chinese characters) | 3,935 | 475 |
| a 【...】 title | 3,345 | 386 |
| advertising or prize post | 1,422 | 179 |
| hashtag inside a sentence | 1,008 | 9 |
| mostly English | 711 | 4,295 |
| Traditional script | 197 | 17,247 |
| bot or moderator message | 0 | 1,946 |

## Chinese–English

### Sources we use

| `source` | What it is | Posts; B / C candidates | Date evidence | License | Block |
|---|---|---|---|---|---|
| `weibo_senti_100k` | Sina Weibo posts (downloaded) | 119,988; 5,204 / 1,297 after normalizing (table above) | No dates for single posts; years mentioned in the texts cluster in 2012–2014; the corpus list that includes it was last changed in January 2019 | None stated | A |
| `reddit_china_irl` | Reddit r/China_irl comments, through Arctic Shift: the first 3 days of each month, January 2020 to November 2022 | 263,860 comments; 31,843 / 9,196 after normalizing | A timestamp on every comment; the latest is 2022-11-03 | Reddit's terms not checked | A |
| `calvillo2020` | Code-switched sentences from the forums of Chinese student associations at three US universities (downloaded) | 1,476 curated sentences, each with a human Chinese translation and a matched Chinese-only control sentence | File names show September–November 2018 | No LICENSE file; only the Penn State forum states CC BY-SA 4.0 | B |

**weibo_senti_100k**

- Get it: clone <https://github.com/WAng91An/sentiment_classification_pytorch> and read column `review` of `data/weibo_senti_100k.csv`. The same 119,988 rows are on Hugging Face as [dirtycomputer/weibo_senti_100k](https://huggingface.co/datasets/dirtycomputer/weibo_senti_100k).
- The maintainers of the list it comes from ([SophonPlus/ChineseNlpCorpus](https://github.com/SophonPlus/ChineseNlpCorpus)) describe it as collected from the web, "author and source unknown". This is its weak point: we argue that it is older than ChatGPT from the 2019 listing and the years in the text, not from dates on the posts.
- The posts contain user names, `//@` repost chains and `[...]` emoticon codes; `normalize` removes them.
- It is a sentiment corpus. We use only the text column and discard the sentiment labels, and the paper should say so, since the course does not allow sentiment analysis.

**Reddit r/China_irl**

- Get it: the Arctic Shift download tool (<https://arctic-shift.photon-reddit.com/download-tool>) with subreddit `China_irl` and end date 2022-11-29, or page through the API, for example `https://arctic-shift.photon-reddit.com/api/comments/search?subreddit=China_irl&after=2021-06-01&before=2021-06-03&limit=100&fields=body,created_utc`, moving `after` to the last `created_utc` each time. Code: <https://github.com/ArthurHeitmann/arctic_shift>.
- Drop `[deleted]` and `[removed]`.
- The 11% and the 1,500 a day both come from one sample of 100 comments: treat them as rough sizes only.
- This source gives the strongest evidence of age, because the cut-off is applied comment by comment.

**Calvillo et al. (2020)**

- Get it: `11152019_two_entropies_appended_input_R_v4.csv` from <https://github.com/lfang1/CodeSwitchingResearch>. It has 2,952 rows: 1,476 with `sent_type` = `code-switch` (text in `original_sentence`, human translation in `translation`) and 1,476 matched `non-code-switch` control sentences (linked by `aligned_to`).
- The text is word-segmented and lower-cased: remove the spaces between Chinese words, and lower-case everything it is compared with.
- Measured on the file: 11.7 tokens per sentence on average; 57.5% of the sentences have exactly one English word; most are housing and second-hand ads.
- The repository also holds Mechanical Turk worker information and payment records. Do not copy the repository into ours.

### In reserve

Use these if too few posts pass screening.

| Source | What it is | Size; B / C candidates | Notes |
|---|---|---|---|
| [COLDataset](https://github.com/thu-coai/COLDataset) | Chinese social-media comments (paper submitted January 2022) | Train 25,726; 1,483 / 280 | Apache-2.0. An offensive-language corpus: use only `label == 0` |
| [CED rumor dataset](https://github.com/thunlp/Chinese_Rumor_Dataset) | Weibo reposts and comments, timestamps 2011–2015 | 1,008 / 183 in a sample of 38,116 texts (150 of 1,851 files) | No license |
| [NUS SMS Corpus](https://github.com/kite1988/nus-sms-corpus), Chinese part | Text messages from Singapore, 2010–2015 | About 31,500; 423 / 65 | License not stated; the authors ask to be cited and told by email |
| [LIHKG titles](https://github.com/voidful/lihkg_dataset) | Thread titles from a Hong Kong forum (Cantonese), up to July 2020 | 698,752; 144,242 / 31,058 | Titles of about 20 characters; Cantonese–English, to be reported separately; only if someone reads written Cantonese |
| [PTT Gossiping](https://github.com/zake7749/Gossiping-Chinese-Corpus) | Taiwan forum, 2015–2019 | 56,926 B candidates | Apache-2.0; very short texts |
| [ASCEND](https://huggingface.co/datasets/CAiRE/ASCEND) | Transcripts of spoken Hong Kong conversations (page seen) | 2,739 mixed utterances in the training part | CC BY-SA 4.0; speech, so only as an extra comparison |

The share of mixed posts differs a lot between communities (about 20% on the Hong Kong forum, 7% on Weibo, 2.5–5% on PTT), so Cantonese–English and Mandarin–English must not be pooled.

### Added for the detector lab (run 2, 29 November 2026; approved by Lewis)

None of these changes Blocks A or B: they enlarge training, or test the detector outside our blocks. Each goes through the same normalize, level rule and filters as Block A and must not repeat a text we already have. They are in `data/raw/<source>/` and `data/processed/extra/`, outside git; [detector_iterations.md](detector_iterations.md) has the counts.

| Source | What it is | Used for | License |
|---|---|---|---|
| `simplifyweibo_4_moods` | 361,744 Sina Weibo posts, public by 2018 (Hugging Face mirror `dirtycomputer/simplifyweibo_4_moods`) | Training: 3,000 code-switched and 3,000 Chinese-only posts with DeepSeek posts written for them; 10,223 more human code-switched posts | None stated (SophonPlus list); text only, emotion labels discarded |
| `lccc` | LCCC-base, Weibo comment dialogues (Wang et al., 2020; mirror `silver/lccc`) | Human Chinese-only replies: 1,500 for the comment checks, 3,000 for comment training | MIT |
| `ascend` | ASCEND, spontaneous Chinese–English conversation (Lovenia et al., 2022), transcripts only | False positives on natural bilingual speech | CC BY-SA 4.0 |
| `rednote_vibe` | RedNote-Vibe (<https://github.com/ydli-ai/RedNote-Vibe>): Xiaohongshu notes, human from 2020–2022 and AI by 17 LLMs | Chunks of notes: 40% train, 30% dev, 30% test by note; Claude and Gemini notes never trained on | CC BY-NC 4.0 (research use) |
| `dmsc_v2` | Douban Movie Short Comments v2 (<https://www.kaggle.com/datasets/utmhikari/doubanmovieshortcomments>): 2,125,056 short reviews | Human only, so evaluation only: code-switched and length-matched Chinese-only reviews, half dev, half test | CC0 |

- Get RedNote-Vibe: `training_set_human.jsonl` and `training_set_aigc.jsonl` from the repository's release, into `data/raw/rednote_vibe/`; then `python scripts/extra_corpora.py rednote`. The human file's text is in `desc`, the AI file's in `note_content`.
- Get DMSC v2: the Kaggle archive, unzipped to `data/raw/dmsc_v2/DMSC.csv`; then `python scripts/extra_corpora.py dmsc`. Only `Comment` and `Date` are read; user names, movie names and counts are not kept.

## Korean–English

**Block C was not built**: the study is Chinese–English only. These notes on Korean sources are kept for future work. We found no ready corpus of Korean–English code-switched text; Block C would have been filtered from open Korean comment datasets ([research_plan.md](research_plan.md), section 5.6):

| `source` | What it is | Size; B / C candidates (share of B) | Date evidence | License |
|---|---|---|---|---|
| `beep` | [BEEP!](https://github.com/kocohub/korean-hate-speech) unlabeled comments on entertainment news | First 500,000 of 2,033,893: 6,296 / 1,490 (1.26%) | Repository last changed 2020-07-18 | CC BY-SA 4.0 |
| `nsmc` | [NSMC](https://github.com/e9t/nsmc): Naver film reviews, up to 140 characters | 199,992; 2,457 / 469 (1.23%) | Repository last changed 2016-06-28 | CC0 |
| `kote` | [KOTE](https://github.com/searle-j/KOTE): comments from several platforms | Train 40,000; 814 / 239 (2.04%) | Paper from May 2022 | MIT |

- BEEP!: read `unlabeled/unlabeled_comments_1.txt` to `_5.txt`, one comment per line. Extended to all 2.03 million comments, the rates give roughly 25,000 B and 6,000 C candidates.
- NSMC: fetch only `ratings.txt` (column `document`); a full clone pulls thousands of raw files.
- KOTE: `train.tsv`, text in the second column.
- Most hits are single inserted items such as "ost도 좋네요" or "tvn 드라마". Real switches inside a sentence exist but are rare, for example "저들의 way to express는 좀 seriously 문제가 있다고 생각한다". Many C candidates are quoted song and film titles.
- In reserve: [K-MHaS](https://github.com/adlnlp/K-MHaS) (762 B in 78,977), [KOLD](https://github.com/boychaboy/KOLD) (502 B in 40,429, with dates; its authors forbid using it to generate offensive language), Reddit r/hanguk through Arctic Shift (about 7 of 100 sampled comments mixed, about 50 comments a day).
- Not recommended: two small tweet sets (`kor_sarcasm`, a K-pop set) whose high candidate rates come from leftover link fragments, English hashtags and retweets.

## Sources we ruled out

| Source | Why |
|---|---|
| Solorio et al. (2014) Mandarin–English tweets (in our proposal) | Released as character offsets to be crawled from Twitter; the data links on the [task page](http://emnlp2014.org/workshops/CodeSwitch/call.html) now lead to the site's front page, and the LinCE benchmark has no Chinese or Korean pair. Re-crawling would need the paid X API |
| Lee and Wang (2015) Weibo corpus (in our proposal) | No download address in the paper; the [NLPCC 2018 data page](http://tcci.ccf.org.cn/conference/2018/taskdata.php) has no links; no mirror found. We have not written to the authors |
| HiKE (in our proposal) | A 2025 speech benchmark: each of its 575 human-written scripts was imitated once by an LLM and then reviewed, so it is neither purely human nor older than ChatGPT, and it is read speech |
| μtopia Weibo and Twitter corpus | IDs only |
| Archive Team Twitter Stream Grab | Access-restricted on archive.org |
| SEAME | Needs an LDC license; speech |
| ChiEngMixBench | The released sentence pairs are LLM-assisted; the raw corpus is not released |
| MultiSocial (human Chinese part) | Request-only and no re-sharing; an estimated 1,400 human Chinese texts, and its language filter works against mixed posts |
| AI Hub; NIKL corpora (Korean) | AI Hub is open to Korean nationals only; NIKL applications were unavailable when checked |

## Rules for using the data

- Raw text stays inside the team. For reproducibility we publish code and row numbers into the public files, not the posts.
- Before showing an example outside the team, replace user names and links with `@USER` and `HTTPURL` (`csdetect.data.normalize.anonymize`).
- From hate-speech and offensive-language corpora, take only items labeled non-offensive where labels exist. If a model refuses a post, drop the whole group.
- Send human posts only to paid API tiers.
- Tweets may be shared only as IDs, and Weibo's terms restrict republishing post text; weibo_senti_100k, the LIHKG titles and CED carry no license at all.

## Status

Update this table as the work goes on.

| Source | Downloaded | Loader written | Filtered | Level rule checked | In the data |
|---|---|---|---|---|---|
| weibo_senti_100k | 20 Nov (snapshot v1) | 26 Nov | 26 Nov | 26 Nov (rule v4) | Block A: 750 code-switched, 750 monolingual posts |
| reddit_china_irl | 20 Nov: first 3 days of each month, Jan 2020 – Nov 2022, 263,861 comments, one of them empty (`scripts/fetch/reddit.py`) | 26 Nov | 26 Nov | 26 Nov (rule v4) | Block A: 750 code-switched, 750 monolingual posts |
| calvillo2020 | 20 Nov | 26 Nov | n/a | n/a | Block B: 1,305 groups (261 dev, 1,044 test); 171 of 1,476 left out |
| beep, nsmc, kote | 20 Nov | not used (Block C was not built; their fetchers were retired) | | | |

Block A is split 60/20/20 by group within each source and condition (450/150/150 groups per cell); the code-switched posts and their length-matched monolingual posts have the same mean length (Weibo 57.5 and 57.4 characters, Reddit 63.9 and 63.9). Block B leaves out the groups whose translation or control sentence still has Latin letters after normalizing (contact placeholders such as `em@26`, names, units) and those whose sentence has rule level 0. Everything else from Weibo and Reddit that is not a Block A text forms the language-model pool: 349,127 texts and 8,324,023 tokens when it was built (`data/processed/build_summary.json`, written by `scripts/build_data.py`). After the typography step was added to `normalize`, `scripts/renormalize.py` rebuilt it; the trigram LM was trained on the rebuilt pool of 346,593 texts and 8,169,224 tokens (`results/tables/lm_perplexity.json`), the numbers the paper gives.
