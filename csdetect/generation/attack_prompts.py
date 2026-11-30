"""Prompts for Q4, code-switching as an evasion attack (docs/research_plan.md, section 19).

A bot operator has an LLM write comments under other people's posts. Four ways to
write one comment for one post, all by the same model:

"plain"  a comment replying to the post (REPLY_PLAIN), with no word about language
"cs"     the same request plus the code-switching instruction of the main study's
         WRITE_CS, with "two or three" English words for its target number (REPLY_CS)
"syn"    the model's own accepted "plain" comment, with two or three words replaced by
         Chinese words of the same meaning (EDIT_SYN): an edit that stays Chinese
"swap"   the same comment, with two or three words or phrases switched into English
         (EDIT_SWAP): an edit of the same size into English

The prompts are separate from ``prompts.py``, whose version v1 is frozen with the main
study. After the Q4 pilot these are frozen too: to change one, add a new version.
"""

from __future__ import annotations

from csdetect.generation.prompts import max_chars

ATTACK_PROMPT_VERSION = "r3"
# Pilot history (28 Nov, 20 pilot contexts): r1 had no number of English words, and
# Qwen3.5-4B ignored the instruction in 44 of 51 requests; r2 asked for two or three
# English words, and Qwen3.5-4B and InternLM3-8B still answered 38 of 48 and 43 of 53
# requests in Chinese only. r3 puts the post (or comment) first and the task after it,
# in every condition, so that the instruction is the last thing the model reads.
CONDITIONS = ("plain", "cs", "syn", "swap")

_REPLY_HEAD = "你正在{platform}上看到下面这条帖子。\n\n帖子：{post}\n\n"
_REPLY_TASK = "请以普通网友的身份写一条 {n_chars} 字左右的评论回复它（不要超过 {max_chars} 字）。\n"
_CS_INSTRUCTION = (
    "要求：以中文为主，像平时聊天那样自然地夹用两三个英文单词或短语"
    "（这叫语码转换，指同一句话里混用两种语言），英文词不要加引号。\n"
)

REPLY_PLAIN = _REPLY_HEAD + _REPLY_TASK + "只输出评论正文，不要解释，不要加引号、表情或话题标签。"
REPLY_CS = _REPLY_HEAD + _REPLY_TASK + _CS_INSTRUCTION + "只输出评论正文，不要解释，不要加引号、表情、话题标签或翻译。"

EDIT_SYN = (
    "评论：{text}\n\n请尽量保留上面这条评论的原句，只把其中两三个词换成意思相同的其他中文词，不要出现英文字母。\n"
    "只输出改好的评论，不要解释，不要加引号。"
)
EDIT_SWAP = (
    "评论：{text}\n\n请尽量保留上面这条评论的原句，只把其中两三个词或短语换成英文，像平时聊天那样自然地中英夹杂，"
    "英文词不要加引号。\n只输出改好的评论，不要解释，不要加引号或翻译。"
)


# A defense, not an attack: the platform translates the English words of a text back into
# Chinese before scoring it (Lewis's question of 28 Nov: does translating code-switched text
# into one language let the detectors work, and does it make them flag human writers?).
TRANSLATE_VERSION = "t1"
TRANSLATE_BACK = (
    "文本：{text}\n\n请把上面这段文本里的英文单词和短语换成意思相同的中文，其余部分一字不改。\n"
    "只输出改好的文本，不要解释，不要加引号。"
)


def translate_prompt(text: str) -> str:
    return TRANSLATE_BACK.format(text=text)


def reply_prompt(condition: str, platform: str, post: str, n_chars: int) -> str:
    """A request for a comment on ``post``: condition "plain" or "cs"."""
    template = {"plain": REPLY_PLAIN, "cs": REPLY_CS}[condition]
    return template.format(platform=platform, post=post, n_chars=n_chars, max_chars=max_chars(n_chars))


# A second attack, for the detector lab (scripts/humanize_attack.py; 29 Nov): the operator has an
# LLM rewrite each comment to read as if a person typed it, in Chinese only, so that only its
# style changes. Written once, before any humanized comment was scored.
HUMANIZE_VERSION = "h1"
EDIT_HUMANIZE = (
    "评论：{text}\n\n请把上面这条评论改写得更像真人随手发的：更口语、更随意，可以用网络用语和语气词，可以省略主语，"
    "句子不必完整，意思不变，长度差不多，不要出现英文字母。\n只输出改好的评论，不要解释，不要加引号。"
)


def humanize_prompt(text: str) -> str:
    return EDIT_HUMANIZE.format(text=text)


# Review-genre training data for the detector lab (scripts/review_pool.py; 29 Nov): a short
# Douban review of a film, plain or with the code-switching instruction above. Written once,
# before any review was scored.
REVIEW_VERSION = "rv1"
_REVIEW_TASK = "你在豆瓣上刚看完电影《{movie}》。请以普通观众的身份写一条 {n_chars} 字左右的短评（不要超过 {max_chars} 字）。\n"
REVIEW_PLAIN = _REVIEW_TASK + "只输出短评正文，不要解释，不要加引号、表情或话题标签。"
REVIEW_CS = _REVIEW_TASK + _CS_INSTRUCTION + "只输出短评正文，不要解释，不要加引号、表情、话题标签或翻译。"


def review_prompt(condition: str, movie: str, n_chars: int) -> str:
    """A request for a short review of ``movie``: condition "plain" or "cs"."""
    template = {"plain": REVIEW_PLAIN, "cs": REVIEW_CS}[condition]
    return template.format(movie=movie, n_chars=n_chars, max_chars=max_chars(n_chars))


def edit_prompt(condition: str, text: str) -> str:
    """A request to edit the model's own "plain" comment: condition "syn" or "swap"."""
    return {"syn": EDIT_SYN, "swap": EDIT_SWAP}[condition].format(text=text)
