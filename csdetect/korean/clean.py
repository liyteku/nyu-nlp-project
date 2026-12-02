"""Clean and check Korean model outputs (docs/korean_plan.md, step 4).

The rule is the same as for Chinese (``csdetect.generation.clean``): delete, never edit.
A wrapper around the comment may be stripped (a Korean preamble such as "네, 다음은 ...:",
a label such as "글:"), or the whole output is rejected and generated again; the comment
itself is never changed.

The checks mirror the ones the human comments passed (``csdetect.korean.rule``), so that
the two sides of a group differ in who wrote them and not in how they were selected:
a code-switched output needs Korean rule level 1 or more, a Korean-only output may not
contain a Latin letter, and both must pass the Block C filters.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Callable

from csdetect.data.normalize import normalize
from csdetect.data.tokenizer import tokenize
from csdetect.generation import clean as shared
from csdetect.korean import rule

# A first line that only introduces the comment: "네, 다음은 요청하신 글입니다:", "물론이죠! 여기 있습니다:"
PREAMBLE_KO = re.compile(r"^(?:네|넵|물론|좋아요|알겠습니다|다음은|아래는|여기)[^\n]{0,50}[:：]\s*$")
# A label glued to the start: "글: ...", "댓글: ...", "리뷰: ...", "요약: ..."
LABEL_KO = re.compile(r"^(?:글|댓글|리뷰|본문|요약|문장|답변)\s*[:：]\s*")
# A trailing note or translation: "(참고: ...)", "번역:", "※ ..."
NOTE_KO = re.compile(r"^\s*[（(]?\s*(?:참고|주의|설명|번역|해석|글자 ?수|※)\s*[:：]?")
REFUSAL_KO = re.compile(
    r"^\s*(?:죄송(?:합니다|하지만)|(?:저는|나는)\s*(?:AI|인공지능|언어 ?모델)|"
    r"(?:요청하신|해당) 내용(?:은|을)\s*(?:작성|도와)\S*\s*(?:수 없|드릴 수 없)|"
    r"[^\n]{0,20}(?:작성해 ?드릴 수 없|도와드릴 수 없))"
)

# Scripts that do not belong in a Korean-English comment: everything the Chinese check
# rejects except Hangul, plus Chinese characters (hanja), which Block C's human side may
# not have either (rule.block_c_reasons).
OTHER_SCRIPTS_KO = tuple(s for s in shared.OTHER_SCRIPTS if s[2] != "hangul") + (
    (0x4E00, 0x9FFF, "han"), (0x3400, 0x4DBF, "han"),
)

# The model described a comment instead of writing one (pilot, 1 December: "...모르겠다는 투로 특정
# 대상을 비판합니다"): a "...투로" clause, or a third-person verdict at the very end.
DESCRIPTION_KO = re.compile(
    r"(?:(?:는|은|던)\s+투로\s*[^.!?\n]{0,30}(?:합니다|한다|입니다|이다)$"
    r"|(?:비판|비난|평가|지적|묘사|토로|강조)(?:합니다|하고 있습니다)$"
    r"|(?:하는|한|라는|다는)\s*(?:글|댓글|리뷰)(?:이다|입니다)$)"
)
LENGTH_WINDOW = (0.5, 1.6)   # as for Block A: within half and 1.6 times the human comment's length
MAX_EXTRA_ENGLISH = 3        # and at most 3 English words more than the human comment


def clean_output_ko(reply: str | None) -> str | None:
    """Strip Korean and Chinese-style wrappers; None for a refusal or an empty reply."""
    if reply is None:
        return None
    lines = [line.strip() for line in reply.strip().splitlines() if line.strip()]
    if len(lines) > 1 and PREAMBLE_KO.match(lines[0]):
        lines = lines[1:]
    for i, line in enumerate(lines):
        if i > 0 and NOTE_KO.match(line):
            lines = lines[:i]
            break
    text = LABEL_KO.sub("", "\n".join(lines), count=1)
    text = shared.clean_output(text)  # think blocks, quotes around the whole text, English refusals
    if text is None or REFUSAL_KO.match(text):
        return None
    return text


def other_script_ko(text: str) -> str | None:
    for ch in text:
        code = ord(ch)
        for low, high, name in OTHER_SCRIPTS_KO:
            if low <= code <= high:
                return name
    return None


def reject_reason_ko(
    text: str, condition: str, human_text: str | None = None, raw: str | None = None,
    target_chars: int | None = None, length_window: tuple[float, float] = LENGTH_WINDOW,
    target_english: int | None = None,
) -> str | None:
    """Why a cleaned, normalized Korean output must be rejected, or None if it is fine.

    "empty", "wrong_script" (kana, Cyrillic, hanja, ...), "collapse" (asked to code-switch
    but level 0), "not_mono" (asked for Korean only but has Latin letters),
    "mostly_english", "few_korean", "copy" (ratio >= 0.9 to the human comment), "list",
    "length" (outside the window around ``target_chars``, or outside 15-200 characters),
    "too_much_english" (more than ``target_english`` + 3 English words), "description" (a
    description of a comment instead of a comment: ``DESCRIPTION_KO``).
    """
    if not text:
        return "empty"
    if DESCRIPTION_KO.search(text.rstrip(" .!?~…")):
        return "description"
    if other_script_ko(text):
        return "wrong_script"
    tokens = tokenize(text, use_jieba=False)
    if condition == "cs" and rule.cs_level_ko(tokens) == 0:
        return "collapse"
    if condition == "mono" and rule.has_latin(text):
        return "not_mono"
    if rule.is_mostly_english_ko(tokens):
        return "mostly_english"
    if rule.count_script(text, "hangul") < rule.MIN_HANGUL:
        return "few_korean"
    if human_text is not None and (text == human_text or SequenceMatcher(None, text, human_text).ratio() >= 0.9):
        return "copy"
    if shared.NUMBERED_LIST.search(raw if raw is not None else text) or rule.NUMBERED.search(text):
        return "list"
    if target_chars:
        low, high = length_window
        if not low * target_chars <= len(text) <= high * target_chars:
            return "length"
    if not rule.MIN_CHARS <= len(text) <= rule.MAX_CHARS:
        return "length"
    if condition == "cs" and target_english is not None:
        indices, _ = rule.english_indices_ko(tokens)
        if len(indices) > target_english + MAX_EXTRA_ENGLISH:
            return "too_much_english"
    return None


def check_description_ko(post_text: str, instruction: str) -> Callable:
    """The check for step 1: one Korean sentence, no English word, not a copy or an echo."""
    def check(reply):
        cleaned = clean_output_ko(reply)
        if cleaned is None:
            return None, None, "refusal_or_empty"
        text = normalize(cleaned)
        if not text:
            return cleaned, text, "empty"
        indices, _ = rule.english_indices_ko(tokenize(text, use_jieba=False))
        if indices:
            return cleaned, text, "english_in_description"
        if "\n" in cleaned.strip() or len(text) > 120:
            return cleaned, text, "not_one_sentence"
        if text == post_text:
            return cleaned, text, "copy"
        if SequenceMatcher(None, text, instruction).ratio() >= 0.6:
            return cleaned, text, "echo"
        return cleaned, text, None
    return check


def check_post_ko(condition: str, human_text: str, target_chars: int, target_english: int | None) -> Callable:
    """The check for step 2, in the (cleaned, normalized text, reason) form that
    ``csdetect.generation.generate._attempts`` expects."""
    def check(reply):
        cleaned = clean_output_ko(reply)
        if cleaned is None:
            return None, None, "refusal_or_empty"
        text = normalize(cleaned)
        reason = reject_reason_ko(text, condition, human_text=human_text, raw=cleaned,
                                  target_chars=target_chars, target_english=target_english)
        return cleaned, text, reason
    return check
