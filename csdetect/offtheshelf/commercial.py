"""Commercial detectors with an API (owner: Gunn; docs/detectors.md).

Rules for both tools:

* Send only dev and test texts, to keep the cost down.
* Keep API keys in the local .env file and every raw reply in cache/
  (both git-ignored); record the date and the model version of each run,
  because these services change their models without notice.
* Try 20 texts first and look at what comes back before sending the rest.

Both functions are still to be written.
"""

from __future__ import annotations

from typing import Sequence


def sapling_scores(texts: Sequence[str], api_key: str) -> list[float | None]:
    """Sapling AI detector score per text (https://sapling.ai/docs/api/detector/).

    Sapling scores short texts too, with a low-confidence flag below 500
    characters: keep the flag in the cache. Pin the model version.
    """
    raise NotImplementedError


def pangram_scores(texts: Sequence[str], api_key: str) -> list[float | None]:
    """Pangram score per text, for a sample of at most 500 posts.

    Pangram asks for at least 50 words and does not say how it counts words
    in Chinese. Return None where it gives no score; if most short posts
    get none, report coverage only and stop spending.
    """
    raise NotImplementedError
