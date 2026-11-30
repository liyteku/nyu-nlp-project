"""Filters that keep a human post out of Block A (owner: Lewis).

Each filter looks only at the text of one post. None of them reads, or
decides, the provenance: every post here is human, because it comes from a
corpus older than ChatGPT. The filters remove posts whose format would let
a detector tell human from AI text without reading the content (news and
share posts, bot messages, encoding damage), and posts that are not
Simplified Chinese. Posts that fail a filter can still go into the
language-model pool (HANDOVER.md, sections 4 and 5, step 4).

``format_reasons`` returns every reason that applies to one post, so that
the counts of dropped posts can be reported per reason.
"""

from __future__ import annotations

import re

from csdetect.codeswitch import char_script

HAN = r"\U00004E00-\U00009FFF\U00003400-\U00004DBF\U0000F900-\U0000FAFF"

# Raw-text patterns (before normalize).
INLINE_HASHTAG = re.compile(rf"(?<=[{HAN}])#[^#\n]{{1,40}}#(?=[{HAN}])")  # 今天看了#某节目#太好看了
TITLE = re.compile(r"【[^】\n]+】")                                          # 【十二星座犯贱指数】
SHARE = re.compile(
    r"分享自|转发微博|我在(?:这里)?\s*[:：#]|I(?:'m| am) (?:here|at)\s*[:：]|[（(]\s*来自|我转发了|我发现了一篇|快来测测|"
    r"(?i:(?<![A-Za-z])via)\s*[:：@]|(?i:(?<![A-Za-z])via)\s*[" + HAN + r"]"  # via@name, 图via网络
)
# Advertising, prize and sales posts (the screening judges dropped these as
# "not a message by a person"). Only strong markers, so that casual posts
# that mention a price or an event stay in.
PROMO = re.compile(
    r"私信(?:我们|小编|给我们|联系)|中奖|恭喜.{0,20}获得|包邮|现价|原价|元起|超低价|下单|"
    r"欢迎.{0,6}(?:入住|光临|预订|预定|选购|咨询|订购|来电)|联系方式|抽奖|转发.{0,8}(?:抽|送|赢)|"
    r"折起|团购价|优惠券|限时(?:优惠|特价|抢购)|加盟|咨询电话|预订电话|订购热线|有奖|赢取|免费领|"
    r"精美礼品|新品上市|活动详情|详情请|敬请(?:期待|关注|留意)"
)
BOT = re.compile(
    r"(?i)\bi am a bot\b|\bi'm a bot\b|performed automatically|automoderator|beep\.?\s*boop|"
    r"redditsave|savevideo|reddit\.tube|\[view link\]|tl;dr i could make|linkifybot|botrank|"
    r"您的帖文违反了以下板规|您的帖文已经被移除|机器人自动移除|发帖人将本贴标记为|请仔细阅读板规|联系板务组|"
    r"submission link \(posted"
)

# Normalized-text patterns.
# weibo_senti_100k lost characters outside its encoding, mostly in posts
# written in Traditional script, and wrote "?" for each ("九?年???").
GARBLED = re.compile(rf"[{HAN}]\?+[{HAN}]|^\?+[{HAN}]")

_opencc = None


def traditional_share(text: str) -> tuple[int, int]:
    """(Chinese characters that OpenCC's Traditional-to-Simplified conversion
    changes, Chinese characters in the text)."""
    global _opencc
    if _opencc is None:
        from opencc import OpenCC
        _opencc = OpenCC("t2s")
    han = sum(1 for ch in text if char_script(ch) == "han")
    converted = _opencc.convert(text)
    if len(converted) != len(text):  # should not happen with t2s; count conservatively
        return han, han
    changed = sum(1 for a, b in zip(text, converted) if a != b and char_script(a) == "han")
    return changed, han


def looks_traditional(text: str) -> bool:
    """True if the text is written, wholly or partly, in Traditional script.

    Strict on purpose: AI texts are prompted in Simplified Chinese, so even a
    few Traditional characters would be a cue that only human posts have.
    A post passes with at most one changed character, and only if that is
    under 2% of its Chinese characters.
    """
    changed, han = traditional_share(text)
    return changed >= 2 or (changed == 1 and changed / max(han, 1) >= 0.02)


def format_reasons(raw: str, text: str) -> list[str]:
    """Why a post must stay out of Block A, from its raw and normalized text.

    Reasons: "empty" (nothing left after normalize, e.g. a pure repost),
    "bot", "inline_hashtag", "title", "share", "promo", "garbled",
    "traditional".
    The length, Chinese-character, level and duplicate filters are applied
    in ``csdetect.data.blocks``.
    """
    reasons = []
    if not text:
        reasons.append("empty")
    if BOT.search(raw):
        reasons.append("bot")
    if INLINE_HASHTAG.search(raw):
        reasons.append("inline_hashtag")
    if TITLE.search(raw):
        reasons.append("title")
    if SHARE.search(raw):
        reasons.append("share")
    if PROMO.search(raw):
        reasons.append("promo")
    if GARBLED.search(text):
        reasons.append("garbled")
    if text and looks_traditional(text):
        reasons.append("traditional")
    return reasons
