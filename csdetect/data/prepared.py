"""All Weibo and Reddit posts, prepared once (normalized and tokenized).

Normalizing and tokenizing the 380,000 posts takes a few minutes, so the
result is cached in cache/ (git-ignored), keyed by the source code of
``normalize`` and the tokenizer and by the jieba version: change either and
the cache is rebuilt. The rule level and the Block A reasons are computed
fresh on every load, because the level rule changes during screening.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from csdetect.codeswitch import char_script, script_tags
from csdetect.data import normalize as normalize_module
from csdetect.data import tokenizer as tokenizer_module
from csdetect.data.blocks import block_a_reasons
from csdetect.data.candidates import cs_level, is_mostly_english
from csdetect.data.loaders import load_reddit, load_weibo_senti_100k

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
CACHE_DIR = REPO_ROOT / "cache"


def _cache_key() -> str:
    import jieba

    h = hashlib.sha256()
    for module in (normalize_module, tokenizer_module):
        h.update(Path(module.__file__).read_bytes())
    h.update(jieba.__version__.encode())
    return h.hexdigest()[:16]


def load_posts(raw_dir: Path = RAW_DIR) -> list[dict]:
    """Every loaded Weibo and Reddit post, in a fixed order."""
    return load_weibo_senti_100k(raw_dir) + load_reddit(raw_dir)


def load_prepared(raw_dir: Path = RAW_DIR, verbose: bool = True) -> list[dict]:
    """Every Weibo and Reddit post with ``text``, ``tokens``, ``lang_tags``,
    ``n_chars``, ``n_han``, ``has_latin``, ``level``, ``mostly_english`` and
    ``reasons`` (see ``csdetect.data.blocks.prepare_post``)."""
    posts = load_posts(raw_dir)
    cache = CACHE_DIR / f"prepared_{_cache_key()}.jsonl"
    if cache.exists():
        with open(cache, encoding="utf-8") as f:
            cached = [json.loads(line) for line in f]
        if len(cached) != len(posts) or any(c["id"] != p["id"] for c, p in zip(cached, posts)):
            raise ValueError(f"{cache} does not match the raw data; delete it")
    else:
        if verbose:
            print(f"normalizing and tokenizing {len(posts):,} posts (cached afterwards in {cache.name})", flush=True)
        cached = []
        for n, post in enumerate(posts, start=1):
            text = normalize_module.normalize(post["raw"])
            cached.append({"id": post["id"], "text": text, "tokens": tokenizer_module.tokenize(text)})
            if verbose and n % 50_000 == 0:
                print(f"  {n:,}", flush=True)
        CACHE_DIR.mkdir(exist_ok=True)
        tmp = cache.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            for c in cached:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        tmp.replace(cache)
    prepared = []
    for post, c in zip(posts, cached):
        text, tokens = c["text"], c["tokens"]
        p = dict(post)
        p.update(
            text=text,
            tokens=tokens,
            lang_tags=script_tags(tokens),
            n_chars=len(text),
            n_han=sum(1 for ch in text if char_script(ch) == "han"),
            has_latin=any(char_script(ch) == "latin" for ch in text),
            level=cs_level(tokens),
            mostly_english=is_mostly_english(tokens),
        )
        p["reasons"] = block_a_reasons(p)
        prepared.append(p)
    return prepared
