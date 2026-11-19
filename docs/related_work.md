# Related work and positioning

What already exists, which papers we can cite, and what we may and may not claim. Based on a literature survey done on 18 November 2026.

**Before quoting any number:** the numbers here and in [research_plan.md](research_plan.md) were read from the papers by automated tools. Check each one against the paper's own table first.

## Where our project sits

- **AI-text detection on social media exists, but for single languages.** MultiSocial (ACL 2025) is the only peer-reviewed benchmark that covers many languages and several platforms; it includes Chinese but not Korean. XDAC (ACL 2025) covers short Korean news comments, and RedNote-Vibe covers Chinese Xiaohongshu notes but removes notes under 100 characters.
- **Code-switching has been used only as an attack, with dictionary substitution.** GREATER (ACL 2025) and TASTE (ICLR 2026) replace words in AI-written English with dictionary or machine translations into other languages. They change AI text only, word by word, on long formal text, and they report attack success, not how scores move. Neither tests code-switched text written by people.
- **Other benchmarks filter mixed text out.** The shared task on AI-generated reviews in Dravidian languages (2025) kept only reviews in Tamil and Malayalam script; other datasets drop samples with too many words in another script. MULTITuDE lists bias against code-switching as an untested risk.
- **LLMs code-switch worse than people.** Raters prefer real code-switched sentences to LLM output (Heredia et al., 2026), and models often answer in one language. The overall amount of mixing can match human text (Potter and Yuan, 2024), so differences are more likely in where the switches are than in how many there are.
- **Not found:** any dataset, benchmark or shared task for human-versus-AI detection on naturally code-switched text; any false-positive rate of a detector on human code-switched text; any paired comparison of the same content with and without code-switching; any detector with code-switching features; any test of a commercial detector on code-switched input.

Limits of the search: it was cut short before a few planned queries; De-Factify, ICON and DravidianLangTech 2026 were not checked one by one; the Chinese- and Korean-language literature was searched only once; papers that call the phenomenon "translanguaging" or "mixed-script" may have been missed. So every novelty claim carries "to our knowledge".

## What we can and cannot claim

Can, with "to our knowledge, as of November 2026":

- the first evaluation of existing AI-text detectors on naturally code-switched Chinese–English and Korean–English social-media posts;
- the first paired comparison of the same content with and without code-switching;
- the first detector for this setting that uses code-switching features.

Cannot:

- that code-switching was never studied in AI-text detection (GREATER, TASTE);
- that multilingual or social-media detection is new (MULTITuDE, MultiSocial, RedNote-Vibe);
- that detectors are biased against non-standard writers: Liang et al. (2023) found it for essays by non-native writers, later work found no such effect for Binoculars or for Czech essays, and other work found that proficiency does matter;
- that our classifier beating zero-shot detectors on matching test data is a finding (MultiSocial already shows this).

## Peer-reviewed papers we can cite

The course asks for at least five peer-reviewed papers. All of these appeared at a peer-reviewed conference, workshop or journal; three are workshop papers and are marked.

| Paper | Venue | How it relates to our project |
|---|---|---|
| [Macko et al. (2025), MultiSocial: Multilingual Benchmark of Machine-Generated Text Detection of Social-Media Texts](https://aclanthology.org/2025.acl-long.36) | ACL 2025 | Our closest model: short social-media posts, AI texts made by paraphrasing, AUROC plus a 5% false-positive threshold. Gives reference results for ready-made detectors on Chinese posts |
| [Go et al. (2025), XDAC](https://aclanthology.org/2025.acl-long.1108) | ACL 2025 | Shows zero-shot detectors failing on short Korean comments, and measures format differences between human and LLM comments. Source of the Korean model we run |
| [Li et al. (2025), Iron Sharpens Iron: Defending Against Attacks in Machine-Generated Text Detection with Adversarial Training](https://aclanthology.org/2025.acl-long.155.pdf) (GREATER) | ACL 2025 | Uses dictionary-based "code-switching" as an attack on detectors. We differ: natural code-switching, human text tested too, and score changes instead of attack success |
| [Li, Zhou and Xie (2026), Learning From Dictionary: Enhancing Robustness of Machine-Generated Text Detection in Zero-Shot Language via Adversarial Training](https://iclr.cc/virtual/2026/poster/10008607) (TASTE) | ICLR 2026 | Trains detectors with code-switched adversarial examples. We could read only the abstract: cite it at that level |
| [Calvillo et al. (2020), Surprisal Predicts Code-Switching in Chinese-English Bilingual Text](https://aclanthology.org/2020.emnlp-main.330) | EMNLP 2020 | Source of our paired data (Block B). Its finding that people switch at surprising words is the basis of our switch-point surprisal feature |
| [Hans et al. (2024), Spotting LLMs With Binoculars: Zero-Shot Detection of Machine-Generated Text](https://proceedings.mlr.press/v235/hans24a.html) | ICML 2024 | One of the zero-shot detectors we run. Its authors note low recall in low-resource languages |
| [Macko et al. (2023), MULTITuDE](https://aclanthology.org/2023.emnlp-main.616) | EMNLP 2023 | Detectors trained on English fail on other languages; names code-switching as an untested risk |
| [Dugan et al. (2024), RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors](https://aclanthology.org/2024.acl-long.674) | ACL 2024 | Basis for evaluating at a fixed false-positive rate and for setting thresholds ourselves: default thresholds are not comparable across detectors |
| [Dawkins et al. (2025), When Detection Fails: The Power of Fine-Tuned Models to Generate Human-Like Social Media Text](https://aclanthology.org/2025.findings-acl.695) | Findings of ACL 2025 | Compares ways of generating AI tweets and shows which are hardest to detect; source of our topic-based method and cleaning steps; human judges at 61.2% |
| [Heredia et al. (2026), Conditioning LLMs to Generate Code-Switched Text](https://aclanthology.org/2026.lrec-1.703/) | LREC 2026 | People prefer real code-switched sentences; LLMs often fall back to one language, which is why we log that rate |
| [Potter and Yuan (2024), LLM-based Code-Switched Text Generation for Grammatical Error Correction](https://aclanthology.org/2024.emnlp-main.942) | EMNLP 2024 | Human and LLM code-switching can match in overall amount (CMI 15.52 against 16.14). We can repeat this comparison on our data |
| [Park et al. (2025), KatFishNet: Detecting LLM-Generated Korean Text through Linguistic Feature Analysis](https://aclanthology.org/2025.acl-long.1030) | ACL 2025 | Detects Korean AI text with linguistic features and logistic regression: the same idea as our maxent detector |
| [Li et al. (2026), RedNote-Vibe](https://aclanthology.org/2026.emnlp-main.1077/) | EMNLP 2026 (confirm the venue before citing) | Chinese social-media detection with human text from before November 2022; drops short notes, which are exactly what we study |
| [Sun et al. (2025), Are We in the AI-Generated Text World Already? Quantifying and Monitoring AIGT on Social Media](https://aclanthology.org/2025.acl-long.1120) | ACL 2025 | Motivation: estimated share of AI text on Medium, Quora and Reddit over time. These are detector-based estimates |
| [Tian et al. (2024), Multiscale Positive-Unlabeled Detection of AI-Generated Texts](https://arxiv.org/pdf/2305.18149.pdf) | ICLR 2024 | Detection gets much harder on short text; one formatting rule alone reaches 82% F1 on a common dataset, which is why we control for shortcuts |
| [Liang et al. (2023), GPT detectors are biased against non-native English writers](https://arxiv.org/html/2304.02819v3) | Patterns | Start of the debate on detector bias; cite together with the later mixed evidence |
| [Das and Gambäck (2014), Identifying Languages at the Word Level in Code-Mixed Indian Social Media Text](https://aclanthology.org/W14-5152/) | ICON 2014 | Defines the Code-Mixing Index we use as a feature |
| [Solorio et al. (2014), Overview for the First Shared Task on Language Identification in Code-Switched Data](https://aclanthology.org/W14-3907.pdf) | Workshop at EMNLP 2014 | Word-level language identification for Mandarin–English; explains why we use a script rule (the hard cases are the ones scripts cannot decide, and no training data is available) |
| [Yong et al. (2023), Prompting Multilingual Large Language Models to Generate Code-Mixed Texts: The Case of South East Asian Languages](https://aclanthology.org/2023.calcs-1.5) | CALCS workshop 2023 | Source of our prompt design (define code-switching in the prompt), our naturalness scale and reference agreement values |
| [Premjith et al. (2025), Overview of the Shared Task on Detecting AI Generated Product Reviews in Dravidian Languages](https://aclanthology.org/2025.dravidianlangtech-1.21) | Workshop at NAACL 2025 | The closest shared task; it kept only native-script text, so it is not a code-mixing benchmark |

Also peer-reviewed and used in the plan: [Yang and Menczer (2024)](https://journalqd.org/article/view/5848) on an LLM-driven botnet; [Pratapa et al. (ACL 2018)](https://aclanthology.org/P18-1143/) for the switch-point fraction, and for the finding that rule-generated mixing switches about three times as often as people do; [Tarunesh et al. (ACL 2021)](https://ar5iv.labs.arxiv.org/html/2107.06483) showing that word-substitution "code-switching" is rated unnatural and is easy for a classifier to spot, which is why we do not use it as evidence.

## Preprints and reports

These can be mentioned but do not count toward the five: the Kazakh detector study (Ozaman, 2026), ChiEngMixBench, CS-Sum, IndicDetect, Kodali et al. on acceptability, the NBER working paper by Jabarian and Imas on commercial detectors, and HC3.

## Details that still need checking

- TASTE: the full paper could not be opened; any per-detector number we saw comes from a second-hand summary.
- RedNote-Vibe: one source showed the venue only on the project's GitHub page.
- Liang et al.: author list and volume not checked.
- Fast-DetectGPT is usually cited as ICLR 2024; we only opened the arXiv version.
- The Solorio et al. test set has 316 tweets on the task page and 313 in the overview paper.
- The link for Pratapa et al. was written from the paper's ACL Anthology ID, not opened.
