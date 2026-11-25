# Data sources

Human text must be older than ChatGPT, so every human post needs a date before 30 November 2022: the day it was posted or, when a source has no dates for single posts, the date by which the corpus was already public. Raw files go in `data/raw/<source>/` and are never committed (see [../data/README.md](../data/README.md)).

`python scripts/fetch_all.py` downloads every source below with one script per source (`scripts/fetch/`), skipping files already on disk. The GitHub files are fetched from pinned commits, so a fresh download is byte-identical to the team's copy. The Reddit comments come from a live archive and may differ when fetched again, so the usual way to get the data is to unzip the team's shared copy of `data/raw/`.

Availability was checked on 18 November 2026. "Downloaded" means the file was fetched and inspected that day; "page seen" means the hosting page listed the files but we still have to download them ourselves.

## Candidate counts

The counts below come from one fixed rule, implemented in `csdetect/data/candidates.py`. After links and @mentions are removed, a post is

- a **B candidate** if it has at least 4 Chinese characters (Hangul syllables for Korean) and at least one Latin-letter word of 3 or more letters that is not all capitals;
- a **C candidate** if it has at least 4 Chinese characters (Hangul syllables) and at least 3 Latin-letter words.

These are candidates only. The rule's precision has not been measured; which posts really code-switch is decided by hand ([annotation_guidelines.md](annotation_guidelines.md), task 1).

## Chinese–English

### Sources we use

| `source` | What it is | Posts; B / C candidates | Date evidence | License | Block |
|---|---|---|---|---|---|
| `weibo_senti_100k` | Sina Weibo posts (downloaded) | 119,988; 8,297 / 2,292 | No dates for single posts; years mentioned in the texts cluster in 2012–2014; the corpus list that includes it was last changed in January 2019 | None stated | A |
| `reddit_china_irl` | Reddit r/China_irl comments in Simplified Chinese, through Arctic Shift (the API returned comment text; not yet saved to files) | About 11 of 100 sampled comments mix Chinese and English; roughly 1,500 comments a day in mid-2021 | A timestamp on every comment | Reddit's terms not checked | A |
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

## Korean–English

We found no ready corpus of Korean–English code-switched text. Block C, if it passes its gate ([research_plan.md](research_plan.md), section 5.6), is filtered from open Korean comment datasets:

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

| Source | Downloaded | Loader written | Candidates filtered | Screened | Owner |
|---|---|---|---|---|---|
| weibo_senti_100k | 20 Nov | | | | Lewis |
| reddit_china_irl | 20 Nov: first 3 days of each month, Jan 2020 – Nov 2022, 263,861 comments (`scripts/fetch/reddit.py`) | | | | Lewis |
| calvillo2020 | 20 Nov | | n/a | n/a | Lewis |
| beep, nsmc, kote | 20 Nov | | | | Lewis, with the Korean-speaking member |
