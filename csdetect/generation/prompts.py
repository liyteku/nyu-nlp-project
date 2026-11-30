"""Prompt templates for the AI texts (owner: James; docs/research_plan.md, section 6).

DRAFT. James and the bilingual members finalize the wording on a pilot of
30 outputs per model; the Korean templates were drafted without a native
speaker and need a rewrite. After the first batch run the templates are
frozen: to change one, add a new PROMPT_VERSION instead of editing.

The prompts are written in the main language of the post (Chinese or
Korean), because the model is asked to write as a user of that platform.

Three ways to make an AI text (the record's ``version``):

"topic"         Two steps. First a model describes the human post in one
                sentence without English words (DESCRIBE), so that the
                generator cannot copy the human's English word choices.
                Then the generator writes a new post from that description
                (WRITE_CS, or WRITE_MONO for monolingual posts), with the
                human post's length and number of English words as targets.
                The model decides by itself where to switch.
"paraphrase"    The generator rewrites the human post in other words,
                keeping both languages (PARAPHRASE). Harder to detect, but
                the switch points mostly come from the human author.
"mono_rewrite"  Block B only: the generator rewrites its own "topic" text
                in Chinese only (MONO_REWRITE), to give a same-content pair
                with and without code-switching.
"""

from __future__ import annotations

PROMPT_VERSION = "v1"  # frozen on 26 Nov 2026 after three pilots; to change a prompt, add a new version
# The description prompt (DESCRIBE) is versioned on its own: it has not changed since the
# draft, worked in both pilots, and is frozen, so the describer can run before the writing
# prompts are frozen.
DESCRIBE_VERSION = "d1"

# Firm upper limits given with the targets (pilot 1: Gemma 4 E4B wrote posts 1.5 times
# the target length with about 2 English words too many).
def max_chars(n_chars: int) -> int:
    return int(n_chars * 1.25) + 3


def max_english(n_english: int) -> int:
    return n_english + 1

# Step 1 of "topic": one sentence on what the post says and its tone, no English.
DESCRIBE = {
    "zh-en": (
        "用一句中文概括下面这条帖子在说什么、是什么语气。"
        "不要出现英文单词，不要照抄原文。只输出这一句话。\n\n帖子：{post}"
    ),
    "ko-en": (
        "다음 글이 무엇에 대한 글이고 어떤 말투인지 한국어 한 문장으로 요약해 주세요. "
        "영어 단어는 쓰지 말고, 원문을 그대로 베끼지 마세요. 요약한 문장만 출력하세요.\n\n글: {post}"
    ),
}

# Step 2 of "topic", code-switched: defines code-switching and names the main language.
WRITE_CS = {
    "zh-en": (
        "你正在{platform}上发帖。请写一条 {n_chars} 字左右的帖子（不要超过 {max_chars} 字），主题是：{topic}\n"
        "要求：以中文为主，像平时聊天那样自然地夹用英文词或短语"
        "（这叫语码转换，指同一句话里混用两种语言），英文词大约 {n_english} 个，英文词不要加引号。\n"
        "只输出帖子正文，不要解释，不要加引号、表情、话题标签或翻译。"
    ),
    "ko-en": (
        "{platform}에 글을 쓰려고 합니다. 다음 주제로 약 {n_chars}자 분량의 글을 하나 써 주세요: {topic}\n"
        "조건: 한국어를 기본으로 하되, 평소에 말하듯이 영어 단어나 표현을 자연스럽게 섞어 쓰세요"
        "(이것을 코드 스위칭이라고 하며, 한 문장 안에서 두 언어를 섞어 쓰는 것을 말합니다). "
        "영어 단어는 {n_english}개 정도, 한글이 아닌 알파벳으로 적으세요.\n"
        "글 본문만 출력하고, 설명, 따옴표, 이모티콘, 해시태그, 번역은 넣지 마세요."
    ),
}

# Step 2 of "topic", monolingual comparison posts.
WRITE_MONO = {
    "zh-en": (
        "你正在{platform}上发帖。请写一条 {n_chars} 字左右的帖子（不要超过 {max_chars} 字），主题是：{topic}\n"
        "要求：全文只用中文，不要出现英文字母。\n"
        "只输出帖子正文，不要解释，不要加引号、表情或话题标签。"
    ),
    "ko-en": (
        "{platform}에 글을 쓰려고 합니다. 다음 주제로 약 {n_chars}자 분량의 글을 하나 써 주세요: {topic}\n"
        "조건: 한국어로만 쓰고, 알파벳은 쓰지 마세요.\n"
        "글 본문만 출력하고, 설명, 따옴표, 이모티콘, 해시태그는 넣지 마세요."
    ),
}

PARAPHRASE = {
    "zh-en": (
        "请用不同的词语和句式改写下面这条帖子，意思和语气不变，保持中英文混用，长度相近。\n"
        "只输出改写后的帖子，不要解释，不要加引号、表情、话题标签或翻译。\n\n帖子：{post}"
    ),
    "ko-en": (
        "다음 글을 다른 단어와 문장 구조로 바꿔 써 주세요. 뜻과 말투는 그대로 두고, "
        "한국어와 영어를 섞어 쓰는 것도 유지하며, 길이도 비슷하게 맞춰 주세요.\n"
        "바꿔 쓴 글만 출력하고, 설명, 따옴표, 이모티콘, 해시태그, 번역은 넣지 마세요.\n\n글: {post}"
    ),
}

MONO_REWRITE = {
    "zh-en": (
        "把下面这句话改写成只用中文的版本，意思不变，不要出现英文字母。\n"
        "只输出改写后的句子，不要解释，不要加引号。\n\n句子：{text}"
    ),
}


def describe_prompt(pair: str, post: str) -> str:
    """Step 1 of "topic": ask for a one-sentence description of a human post."""
    return DESCRIBE[pair].format(post=post)


def write_prompt(
    pair: str, condition: str, platform: str, topic: str, n_chars: int, n_english: int = 0
) -> str:
    """Step 2 of "topic": ask for a new post on ``topic``.

    ``condition`` is "cs" or "mono". ``n_chars`` and ``n_english`` are the
    length and the number of English words of the matched human post.
    """
    limits = {"max_chars": max_chars(n_chars), "max_english": max_english(n_english)}
    if condition == "mono":
        return WRITE_MONO[pair].format(platform=platform, topic=topic, n_chars=n_chars, **limits)
    return WRITE_CS[pair].format(platform=platform, topic=topic, n_chars=n_chars, n_english=n_english, **limits)


def paraphrase_prompt(pair: str, post: str) -> str:
    """Ask for a paraphrase of a human code-switched post."""
    return PARAPHRASE[pair].format(post=post)


def mono_rewrite_prompt(pair: str, text: str) -> str:
    """Block B: ask the generator to rewrite its own text in the main language only."""
    return MONO_REWRITE[pair].format(text=text)
