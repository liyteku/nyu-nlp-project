"""Korean generation prompts, version k1 (docs/korean_plan.md, step 4).

The two-step ``topic`` method of the Chinese blocks (research plan, section 6): a model
describes the human comment in one Korean sentence without English, then a generator
writes a new comment from that description, given the platform, the human comment's
length and its number of English words.

The describe prompt is the shared one (``csdetect.generation.prompts.DESCRIBE["ko-en"]``).
The write prompts here add what the shared Korean drafts lacked and the Chinese v1 prompts
have: an upper length limit, and (code-switched) Latin letters for the English words, no
translation. They are new prompts, so they get their own version; the frozen v1 prompts
are not changed.
"""

from __future__ import annotations

from csdetect.generation import prompts as shared

PROMPT_VERSION = "k1"
DESCRIBE_VERSION = shared.DESCRIBE_VERSION  # the shared describe prompt, unchanged

# What each source is, in the words a Korean user would use.
PLATFORM = {
    "beep": "연예 뉴스 기사 댓글",
    "nsmc": "네이버 영화 리뷰",
    "kote": "온라인 커뮤니티 댓글",
}

WRITE_CS = (
    "{platform}에 글을 쓰려고 합니다. 다음 주제로 약 {n_chars}자 분량(최대 {max_chars}자)의 글을 하나 써 주세요: {topic}\n"
    "조건: 한국어를 기본으로 하되, 평소에 말하듯이 영어 단어나 표현을 자연스럽게 섞어 쓰세요"
    "(이것을 코드 스위칭이라고 하며, 한 문장 안에서 두 언어를 섞어 쓰는 것을 말합니다). "
    "영어 단어는 {n_english}개 정도, 한글이 아닌 알파벳으로 적고, 따옴표로 감싸지 마세요.\n"
    "글 본문만 출력하고, 설명, 따옴표, 이모티콘, 해시태그, 번역은 넣지 마세요."
)

WRITE_MONO = (
    "{platform}에 글을 쓰려고 합니다. 다음 주제로 약 {n_chars}자 분량(최대 {max_chars}자)의 글을 하나 써 주세요: {topic}\n"
    "조건: 한국어로만 쓰고, 알파벳과 한자는 쓰지 마세요.\n"
    "글 본문만 출력하고, 설명, 따옴표, 이모티콘, 해시태그는 넣지 마세요."
)


def describe_prompt(post: str) -> str:
    """Step 1: a one-sentence Korean description of a human comment, without English."""
    return shared.describe_prompt("ko-en", post)


def write_prompt(condition: str, source: str, topic: str, n_chars: int, n_english: int = 0) -> str:
    """Step 2: a new comment on ``topic``, code-switched ("cs") or Korean-only ("mono")."""
    limits = {"platform": PLATFORM[source], "topic": topic, "n_chars": n_chars,
              "max_chars": shared.max_chars(n_chars)}
    if condition == "mono":
        return WRITE_MONO.format(**limits)
    return WRITE_CS.format(n_english=n_english, **limits)
