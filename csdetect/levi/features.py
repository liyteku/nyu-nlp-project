"""Text-only features. G1 returns counts; the classifier fits TF-IDF on train.

Script tags are proxies, not linguistic ground truth. Mixed tokens form a
separate CMI category; punctuation breaks English spans but not switch points.
"""
from __future__ import annotations
from collections import Counter
from itertools import groupby
import json
import math
import unicodedata
from typing import Sequence
from csdetect.codeswitch import TAGS, LANGUAGE_TAGS, script_tags, switch_points, switch_rate
from csdetect.lm.surprisal import switch_point_surprisal, non_switch_surprisal

FEATURE_GROUPS = ('G1', 'G2', 'G3')
PROBES = ('length', 'format', 'english_share')


def _check(tokens, tags):
    if len(tokens) != len(tags) or any(t not in TAGS for t in tags):
        raise ValueError('Expected one valid language tag per token')


def _surprisals(values):
    values = [float(v) for v in values]
    if any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError('Surprisals must be finite and nonnegative')
    return values


def ngram_features(text: str, tokens: Sequence[str]) -> dict[str, float]:
    """Raw, case-sensitive char 1–3 and token 1–2 counts; retain whitespace.

    JSON encoding keeps token boundaries unambiguous. TF-IDF is fitted later.
    """
    out = Counter()
    for kind, seq, maximum in [('char', text, 3), ('word', list(tokens), 2)]:
        for n in range(1, maximum + 1):
            for i in range(len(seq) - n + 1):
                key = json.dumps(seq[i:i+n], ensure_ascii=False)
                out[f'G1:{kind}:{n}:{key}'] += 1.0
    return dict(out)


def lm_features(surprisals: Sequence[float]) -> dict[str, float]:
    values = _surprisals(surprisals)
    mean = sum(values) / len(values) if values else 0.0
    return {'G2:mean': mean, 'G2:max': max(values, default=0.0),
            'G2:variance': sum((v-mean)**2 for v in values)/len(values) if values else 0.0}


def codeswitch_features(tokens: Sequence[str], tags: Sequence[str],
                        surprisals: Sequence[float] | None = None) -> dict[str, float]:
    """Switch features; first position is zero-based / token count, -1 if absent.

    English share excludes 'other'. Start/end refer to language tokens.
    Optional gap is 0 when either side is absent, with an availability flag.
    """
    _check(tokens, tags)
    languages = [t for t in tags if t in LANGUAGE_TAGS]
    n = len(languages)
    counts = Counter(languages)
    points = switch_points(tags)
    spans = [len(list(g)) for tag, g in groupby(tags) if tag == 'en']
    english = [w for w, t in zip(tokens, tags) if t == 'en']
    out = {
        'english_share': counts['en']/n if n else 0.0,
        'cmi': 100*(1-max(counts.values())/n) if n else 0.0,
        'switch_count': len(points), 'switch_rate': switch_rate(tags),
        'english_spans': len(spans),
        'span_mean': sum(spans)/len(spans) if spans else 0.0,
        'span_max': max(spans, default=0),
        'single_word_share': spans.count(1)/len(spans) if spans else 0.0,
        'first_switch_position': points[0]/len(tokens) if points else -1.0,
        'starts_english': float(bool(languages) and languages[0] == 'en'),
        'ends_english': float(bool(languages) and languages[-1] == 'en'),
        'mixed_count': counts['mixed'],
        'english_word_length': sum(map(len, english))/len(english) if english else 0.0,
    }
    if surprisals is not None:
        values = _surprisals(surprisals)
        a, b = switch_point_surprisal(values, tags), non_switch_surprisal(values, tags)
        available = a is not None and b is not None
        out['surprisal_gap'] = a-b if available else 0.0
        out['surprisal_gap_available'] = float(available)
    return {f'G3:{k}': float(v) for k, v in out.items()}


def probe_features(text: str, tokens: Sequence[str], tags: Sequence[str], kind: str) -> dict[str, float]:
    _check(tokens, tags)
    if kind == 'length':
        out = {'characters': len(text), 'tokens': len(tokens)}
    elif kind == 'format':
        out = {'punctuation': sum(unicodedata.category(c).startswith('P') for c in text),
               'whitespace': sum(c.isspace() for c in text),
               'repeated_characters': sum(a == b for a, b in zip(text, text[1:]))}
    elif kind == 'english_share':
        out = {'share': codeswitch_features(tokens, tags)['G3:english_share']}
    else:
        raise ValueError(f'Unknown probe: {kind}')
    return {f'probe:{kind}:{k}': float(v) for k, v in out.items()}


def extract_features(text: str, tokens: Sequence[str], lm=None,
                     groups: Sequence[str] = ('G1',)) -> dict[str, float]:
    """Full G2/G3 require a frozen LM exposing one surprisal per input token."""
    if not groups or len(set(groups)) != len(groups) or set(groups)-set(FEATURE_GROUPS):
        raise ValueError('Choose nonempty, unique groups from G1/G2/G3')
    values = None
    if set(groups) & {'G2', 'G3'}:
        if lm is None:
            raise ValueError('Full G2/G3 need a frozen LM; no silent partial ablation')
        values = _surprisals(lm.surprisals(tokens))
        if len(values) != len(tokens):
            raise ValueError('Expected one surprisal per input token (without EOS)')
    out = {}
    if 'G1' in groups:
        out.update(ngram_features(text, tokens))
    if 'G2' in groups:
        out.update(lm_features(values))
    if 'G3' in groups:
        out.update(codeswitch_features(tokens, script_tags(tokens), values))
    return out
