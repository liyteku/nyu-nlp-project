"""Build the human side of Blocks A and B and the language-model pool (owner: Lewis).

See docs/research_plan.md, section 5, for what each block is for, and
docs/data_format.md for the record format. Every record made here has
``provenance`` "human": the posts come from sources older than ChatGPT.

Pipeline for Block A (HANDOVER.md, step 4):

1. ``prepare_post`` normalizes and tokenizes each post and computes its
   code-switching level with the fixed rule (``csdetect.data.candidates``).
2. ``block_a_reasons`` says why a post cannot enter Block A at all
   (format filters, length, too little Chinese, mostly English).
3. Code-switched posts: rule level 1 or 2. Monolingual posts: no Latin
   letters at all, length-matched to the code-switched posts within each
   source (``length_matched_sample``). Level-0 posts with some Latin
   letters (a brand, an acronym) are used on neither side.
4. ``cap_sources`` keeps any source from having more than half of a block.

Everything that is not in Block A, and is not a duplicate of a Block A
text, goes into the language-model pool (``lm_pool``).
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Iterable, Sequence

from csdetect.codeswitch import char_script, script_tags
from csdetect.data.candidates import cs_level, is_mostly_english
from csdetect.data.filters import format_reasons
from csdetect.data.normalize import anonymize, normalize
from csdetect.data.tokenizer import tokenize

MIN_HAN = 4          # at least 4 Chinese characters
MIN_CHARS = 15       # normalized length limits for Block A, in characters
MAX_CHARS = 200

PLATFORM = {"weibo_senti_100k": "微博", "reddit_china_irl": "Reddit", "calvillo2020": "论坛"}


def prepare_post(post: dict, lowercase: bool = False) -> dict:
    """Return a copy of a loaded post with its normalized text, tokens,
    language tags, rule level and the reasons it cannot enter Block A."""
    text = normalize(post["raw"], lowercase=lowercase)
    tokens = tokenize(text)
    prepared = dict(post)
    prepared.update(
        text=text,
        tokens=tokens,
        lang_tags=script_tags(tokens),
        n_chars=len(text),
        n_han=sum(1 for ch in text if char_script(ch) == "han"),
        has_latin=any(char_script(ch) == "latin" for ch in text),
        level=cs_level(tokens),
        mostly_english=is_mostly_english(tokens),
    )
    prepared["reasons"] = block_a_reasons(prepared)
    return prepared


def block_a_reasons(prepared: dict) -> list[str]:
    """Every reason why a prepared post cannot enter Block A (empty = it can)."""
    reasons = format_reasons(prepared["raw"], prepared["text"])
    if prepared["text"]:
        if prepared["n_han"] < MIN_HAN:
            reasons.append("few_chinese")
        if not MIN_CHARS <= prepared["n_chars"] <= MAX_CHARS:
            reasons.append("length")
        if prepared["mostly_english"]:
            reasons.append("mostly_english")
    return reasons


def make_human_record(post: dict, block: str, condition: str, cs_level: int | None = None) -> dict:
    """Turn one post (see ``csdetect.data.loaders``) into an original human record.

    Sets ``group_id`` to the post's own id, ``version`` to "original",
    ``text_raw`` to the anonymized text and ``text`` to the normalized text
    (lower-cased in Block B), with its tokens and language tags.
    """
    text = normalize(post["raw"], lowercase=(block == "B"))
    tokens = tokenize(text)
    record = {
        "id": post["id"], "group_id": post["id"], "block": block, "pair": post["pair"],
        "source": post["source"], "provenance": "human", "condition": condition,
        "version": "original", "date": post["date"], "text": text,
    }
    if cs_level is not None:
        record["cs_level"] = cs_level
    record["text_raw"] = anonymize(post["raw"])
    record["tokens"] = tokens
    record["lang_tags"] = script_tags(tokens)
    return record


def _derived_record(original: dict, version: str, raw: str, extra_meta: dict | None = None) -> dict:
    text = normalize(raw, lowercase=(original["block"] == "B"))
    tokens = tokenize(text)
    record = {
        "id": f"{original['id']}.{version}", "group_id": original["id"],
        "block": original["block"], "pair": original["pair"], "source": original["source"],
        "provenance": "human", "condition": "mono", "version": version,
        "date": original["date"], "text": text, "text_raw": anonymize(raw),
        "tokens": tokens, "lang_tags": script_tags(tokens),
    }
    if extra_meta:
        record["meta"] = extra_meta
    return record


def length_matched_sample(cs_records: Sequence[dict], mono_posts: Sequence[dict], seed: int = 0) -> list[dict]:
    """Pick monolingual posts whose lengths match the code-switched posts.

    For each source, takes as many monolingual posts as there are
    code-switched records: each code-switched record, in random order, gets
    an unused monolingual post of the same source with the same normalized
    length in characters, or the nearest length if none is left. Returns
    the chosen monolingual posts (prepared posts, not records).
    """
    rng = random.Random(seed)
    by_source_length: dict[str, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for post in mono_posts:
        by_source_length[post["source"]][post["n_chars"]].append(post)
    for lengths in by_source_length.values():
        for bucket in lengths.values():
            rng.shuffle(bucket)
    chosen = []
    order = list(cs_records)
    rng.shuffle(order)
    for record in order:
        lengths = by_source_length[record["source"]]
        target = len(record["text"])
        available = [n for n, bucket in lengths.items() if bucket]
        if not available:
            raise ValueError(f"no monolingual posts left for source {record['source']}")
        best = min(available, key=lambda n: (abs(n - target), n))
        chosen.append(lengths[best].pop())
    return chosen


def cap_sources(records: Sequence[dict], max_share: float = 0.5, seed: int = 0) -> list[dict]:
    """Drop posts at random so that no source has more than ``max_share`` of a block.

    With two sources and ``max_share`` 0.5 this makes them equal in size.
    The order of the kept records is the order of ``records``.
    """
    rng = random.Random(seed)
    by_source: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_source[record["source"]].append(record)
    sizes = {source: len(items) for source, items in by_source.items()}
    # Largest sizes such that every source is at most max_share of the total.
    while True:
        total = sum(sizes.values())
        over = {s: n for s, n in sizes.items() if n > max_share * total + 1e-9}
        if not over:
            break
        for source in over:
            others = total - sizes[source]
            sizes[source] = int(max_share * others / (1 - max_share)) if max_share < 1 else sizes[source]
    keep = set()
    for source, items in by_source.items():
        keep.update(id(item) for item in rng.sample(items, sizes[source]))
    return [record for record in records if id(record) in keep]


def calvillo_triples(posts: Sequence[dict]) -> list[dict]:
    """Block B: three human records per group (versions "original",
    "translation" and "control"), all with the same ``group_id``.

    Every text is lower-cased. Groups whose translation or control sentence
    still contains Latin letters after normalizing (placeholders such as
    "em@26", names, units) are left out, as are groups whose original has
    rule level 0: Block B compares a code-switched sentence with Chinese-only
    ones.
    """
    records = []
    for post in posts:
        original = make_human_record(post, block="B", condition="cs")
        level = cs_level(original["tokens"])
        translation = _derived_record(original, "translation", post["translation"])
        control = _derived_record(original, "control", post["control"], {"control_key": post["control_key"]})
        if level == 0 or _has_latin(translation["text"]) or _has_latin(control["text"]):
            continue
        original["cs_level"] = level
        records.extend([original, translation, control])
    return records


def lm_pool(prepared_posts: Iterable[dict], block_texts: set[str]) -> list[dict]:
    """Training texts for the trigram LM: every normalized post that is not
    empty and whose text is not a Block A text (of any split), once each."""
    seen = set(block_texts)
    pool = []
    for post in prepared_posts:
        text = post["text"]
        if not text or text in seen:
            continue
        seen.add(text)
        pool.append({"id": post["id"], "source": post["source"], "tokens": post["tokens"]})
    return pool


def _has_latin(text: str) -> bool:
    return any(char_script(ch) == "latin" for ch in text)
