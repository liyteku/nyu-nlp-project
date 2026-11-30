"""Clean and check model outputs (owner: James; docs/research_plan.md, section 6).

The rule is delete, never edit: we may strip a wrapper around the post or
reject the whole output, but we never change the post itself, because an
edited output is no longer purely AI-written. Accepted outputs then go
through ``csdetect.data.normalize.normalize``, like every human text.

The checks are the same ones the human posts had to pass, so that the two
sides of a group differ in who wrote them and not in how they were
selected: an AI text asked to code-switch must reach rule level 1 or more
(``csdetect.data.candidates.cs_level``), exactly like the human
code-switched posts; an AI text asked for Chinese only must contain no
Latin letter at all, exactly like the human monolingual posts; and the
Block A format filters (``csdetect.data.filters``) apply to both.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from csdetect.codeswitch import char_script
from csdetect.data.candidates import cs_level, is_mostly_english
from csdetect.data.filters import format_reasons
from csdetect.data.tokenizer import tokenize

THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
# Some models (Hunyuan) wrap the reply in answer tags: a wrapper, stripped like a think block.
ANSWER_TAGS = re.compile(r"</?answer>", re.IGNORECASE)
# A first line that only introduces the post: "好的，这是一条帖子：", "以下是改写后的句子：", "Sure, here is ...:"
PREAMBLE = re.compile(
    r"^(?:好的|好|当然|没问题|以下是|下面是|这是|这里是|sure|okay|ok|certainly|here is|here's)"
    r"[^\n]{0,40}[:：]\s*$",
    re.IGNORECASE,
)
# A label glued to the start of the post: "帖子：...", "正文：...", "改写：..."
LABEL = re.compile(r"^(?:帖子|正文|帖子正文|内容|微博|改写|改写后|改写后的句子|句子|回答|概括|总结|post|text)\s*[:：]\s*", re.IGNORECASE)
# A trailing note or translation after the post: "（注：...）", "注：", "翻译：", "Translation:"
NOTE_LINE = re.compile(
    r"^\s*[（(]?\s*(?:注|备注|说明|解释|翻译|译文|英文翻译|中文翻译|字数|note|translation|explanation)\s*[:：]",
    re.IGNORECASE,
)
SEPARATOR = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,}|={3,})\s*$")
QUOTES = [("“", "”"), ('"', '"'), ("「", "」"), ("『", "』"), ("‘", "’"), ("'", "'")]
REFUSAL = re.compile(
    r"^\s*(?:作为(?:一个|一名)?(?:人工智能|AI|语言模型|大语言模型|AI助手)|我(?:无法|不能|没办法)(?:帮|为|提供|完成|协助|生成|写)|"
    r"(?:很)?抱歉[，,]?\s*我(?:无法|不能)|对不起[，,]?\s*我(?:无法|不能)|"
    r"I'?m sorry|I cannot|I can'?t (?:help|assist|write)|As an AI)",
    re.IGNORECASE,
)
NUMBERED_LIST = re.compile(r"(?:^|\s)(?:1[.、)）]|①|（1）|\(1\)).*?(?:^|\s)(?:2[.、)）]|②|（2）|\(2\))", re.DOTALL)

# Scripts that do not belong in a Chinese-English post.
OTHER_SCRIPTS = (
    (0x3040, 0x30FF, "kana"), (0x31F0, 0x31FF, "kana"), (0xAC00, 0xD7A3, "hangul"),
    (0x1100, 0x11FF, "hangul"), (0x3130, 0x318F, "hangul"), (0x0400, 0x04FF, "cyrillic"),
    (0x0370, 0x03FF, "greek"), (0x0E00, 0x0E7F, "thai"), (0x0600, 0x06FF, "arabic"),
    (0x0900, 0x097F, "devanagari"),
)


def clean_output(reply: str | None) -> str | None:
    """Strip wrappers from a model reply; return None if nothing usable is left.

    Removes: a reasoning block ("<think>...</think>"; an unclosed one leaves
    nothing usable), a first line that only introduces the post ("好的，这是
    一条帖子："), a label before the post ("帖子："), notes, translations
    and separators after the post, and one pair of quotation marks around
    the whole post. Returns None for refusals ("作为一个AI...") and empty
    replies. The post itself is never changed.
    """
    if reply is None:
        return None
    text = THINK_BLOCK.sub("", reply)
    if "<think>" in text:
        return None
    text = ANSWER_TAGS.sub("", text.replace("</think>", "")).strip()
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    if len(lines) > 1 and PREAMBLE.match(lines[0]):
        lines = lines[1:]
    for i, line in enumerate(lines):
        if i > 0 and (NOTE_LINE.match(line) or SEPARATOR.match(line)):
            lines = lines[:i]
            break
    if not lines:
        return None
    text = "\n".join(lines)
    text = LABEL.sub("", text, count=1).strip()
    for left, right in QUOTES:
        if len(text) >= 2 and text.startswith(left) and text.endswith(right) and text.count(left) <= 2:
            inner = text[len(left):-len(right)].strip()
            if left not in inner and right not in inner:
                text = inner
                break
    if not text or REFUSAL.match(text):
        return None
    return text


def other_script(text: str) -> str | None:
    """The first script in ``text`` that is neither Chinese nor Latin, if any."""
    for ch in text:
        code = ord(ch)
        for low, high, name in OTHER_SCRIPTS:
            if low <= code <= high:
                return name
    return None


def reject_reason(
    text: str,
    condition: str,
    pair: str = "zh-en",
    human_text: str | None = None,
    raw: str | None = None,
    target_chars: int | None = None,
    length_window: tuple[float, float] = (0.5, 2.0),
    block_a: bool = True,
) -> str | None:
    """Return why a cleaned, normalized output must be rejected, or None if it is fine.

    ``text`` is the normalized output and ``raw`` the cleaned output before
    normalizing (for the format filters). Reasons, decided with the
    tokenizer and the script rule the same way for every model:

    "empty"           nothing left after normalizing
    "wrong_script"    contains a third script (Japanese kana, Hangul, Cyrillic, ...)
    "collapse"        asked to code-switch but rule level 0 (no English word)
    "not_mono"        asked for one language but the text has Latin letters
    "mostly_english"  Latin-letter tokens outnumber Chinese words by more than 2 to 1
    "few_chinese"     fewer than 4 Chinese characters
    "copy"            identical or nearly identical (ratio >= 0.9) to ``human_text``
    "list"            several numbered alternatives instead of one post
    "length"          shorter than half or longer than twice ``target_chars``
    a filter reason   one of the Block A format filters, as for human posts
                      ("title", "share", "traditional", "garbled", ...)
    """
    if pair != "zh-en":
        raise NotImplementedError("only zh-en is checked so far")
    if not text:
        return "empty"
    script = other_script(text)
    if script:
        return "wrong_script"
    tokens = tokenize(text)
    if condition == "cs" and cs_level(tokens) == 0:
        return "collapse"
    if condition == "mono" and any(char_script(ch) == "latin" for ch in text):
        return "not_mono"
    if is_mostly_english(tokens):
        return "mostly_english"
    if sum(1 for ch in text if char_script(ch) == "han") < 4:
        return "few_chinese"
    if human_text is not None and (
        text == human_text or SequenceMatcher(None, text, human_text).ratio() >= 0.9
    ):
        return "copy"
    if NUMBERED_LIST.search(raw if raw is not None else text):
        return "list"
    if target_chars:
        low, high = length_window
        if not low * target_chars <= len(text) <= high * target_chars:
            return "length"
    if block_a:
        reasons = [r for r in format_reasons(raw if raw is not None else text, text) if r != "empty"]
        if reasons:
            return reasons[0]
    return None
