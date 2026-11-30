"""Text cleaning shared by human and AI texts (owner: Lewis).

The human posts are years old and come from Weibo, Reddit or news sites;
the AI texts are written today by a model. Left alone, a detector could
tell them apart by format (emoticon codes, repost chains, spacing) without
learning anything about who wrote the text. So every text, human or AI,
goes through the same ``normalize`` before any detector sees it
(docs/research_plan.md, section 10).

A record stores both versions: ``text`` is the normalized text that all
main results use, and ``text_raw`` is the text as published with only user
names and links replaced (``anonymize``).

``normalize`` only removes or shortens things; it never rewrites words.
Posts whose format marks them as news, shares or reposts are not repaired
here but kept out of Block A by the filters in ``csdetect.data.filters``.
"""

from __future__ import annotations

import html
import re

# A link ends at the first character that cannot be part of a URL, so that
# Chinese text glued to a link ("http://t.cn/zl9zHkj太好看了") is kept.
URL = re.compile(r"(?:https?://|(?<![A-Za-z0-9.])www\.)[A-Za-z0-9\-._~:/?#!$&*+,;=%]+")
# A bare domain is a link too ("cr.net", "sohu.com/a/412021145_260616").
DOMAIN = re.compile(
    r"(?<![\w.@/\-])(?:[A-Za-z0-9\-]+\.)+"
    r"(?:com|net|org|cn|cc|me|io|tv|co|uk|jp|hk|tw|info|edu|gov|ru|vn|de|fr|kr|sg|au|ca|us|eu|nl|ch|my|th|ph)"
    r"(?:/[A-Za-z0-9\-._~:/?#!$&*+,;=%]*)?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
# What is left of a broken link's query string: "...&unique_k=860PsAk", "ru/armiya-i-opk/13949789".
LINK_RESIDUE = re.compile(
    r"[A-Za-z0-9_×&%.\-]*=[A-Za-z0-9_%.\-]*&[A-Za-z0-9_&=%.\-]+"
    r"|(?<![A-Za-z0-9/])[a-z]{2}/[a-z0-9\-]+(?:/[A-Za-z0-9\-_.]+)+"
)
MENTION = re.compile(r"@[\w\-]+")
REDDIT_USER = re.compile(r"(?<![\w/])/?u/[\w\-]+")
EMAIL = re.compile(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+")

# Invisible characters: soft hyphen, Arabic letter mark, Mongolian vowel
# separator, zero-width space and joiners, direction marks, word joiners, BOM.
INVISIBLE = re.compile(
    r"[\U000000AD\U0000061C\U0000180E\U0000200B-\U0000200F\U0000202A-\U0000202E"
    r"\U00002060-\U00002064\U0000FEFF]"
)

# Emoji and other pictographs, with their modifiers (skin tones, variation
# selectors, keycaps, tags). Letters, digits, arrows (used in kaomoji such
# as →_→) and CJK punctuation are untouched.
EMOJI = re.compile(
    r"["
    r"\U0001F000-\U0001FAFF"  # mahjong, cards, enclosed letters, pictographs, emoticons, transport
    r"\U00002600-\U000027BF"  # miscellaneous symbols and dingbats: ★ ☆ ♀ ❤ ✔ ❗
    r"\U00002B00-\U00002BFF"  # stars and heavy arrows: ⭐ ⬆
    r"\U00002300-\U000023FF"  # technical symbols: ⌚ ⏰
    r"\U000025A0-\U000025FF"  # geometric shapes: ▶ ◆
    r"\U00003030\U0000303D\U00003297\U00003299"
    r"\U0000FE00-\U0000FE0F"  # variation selectors
    r"\U000020E3"             # combining keycap
    r"\U000E0020-\U000E007F"  # tags
    r"]"
)

# Reddit markdown.
MD_IMAGE = re.compile(r"!\[[^\]\n]*\]\([^)\n]*\)")
MD_LINK = re.compile(r"\[([^\[\]\n]*)\]\(([^()\s]*(?:\([^()\s]*\)[^()\s]*)*)\)")
MD_ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!>~|^])")
MD_SPOILER = re.compile(r">!(.+?)!<", re.DOTALL)
MD_QUOTE_LINE = re.compile(r"^[ \t]*>.*$", re.MULTILINE)
MD_HEADING = re.compile(r"^[ \t]*#{1,6}[ \t]+", re.MULTILINE)
MD_RULE = re.compile(r"^[ \t]*([-*_])(?:[ \t]*\1){2,}[ \t]*$", re.MULTILINE)
MD_BULLET = re.compile(r"^[ \t]*[*+\-][ \t]+", re.MULTILINE)
MD_FENCE = re.compile(r"```")
MD_CODE = re.compile(r"`([^`\n]*)`")
MD_BOLD = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1")
MD_ITALIC = re.compile(r"(?<![\w*])\*(?=[^\s*])([^*\n]+?)(?<=[^\s*])\*(?![\w*])")
MD_STRIKE = re.compile(r"~~(?=[^\s~])([^~\n]+?)(?<=[^\s~])~~")
MD_SUPERSCRIPT = re.compile(r"\^\(([^()\n]*)\)")  # "^(text)"; a bare "^" stays, for kaomoji like ^_^

# Weibo.
REPOST_CHAIN = re.compile(r"//\s*@")                    # "...//@name: earlier post"
REPLY_PREFIX = re.compile(r"回[复覆]\s*@[\w\-]+\s*[:：]?")  # "回复@name:", "回覆@name:"
MENTION_COLON = re.compile(r"@[\w\-]+\s*[:：]")          # "@name: quoted words" keeps the words
EMOTICON = re.compile(r"\[[^\[\]\n]{0,10}\]")            # [哈哈] [good] [江南style]
HASHTAG = re.compile(r"#[^#\n]{1,40}#")                  # #话题#, removed with its words
SHARE = re.compile(r"[（(]?\s*分享自[^）)\n]*[）)]?")      # "（分享自 @蚂蜂窝旅游攻略）"
CLIENT = re.compile(r"[（(]\s*来自[^）)\n]{0,40}[）)]")    # "（来自@微美食客户端）"
REPOST_TEXT = re.compile(r"转发微博[。.!！~～]*")
CHECK_IN = re.compile(r"我在(?:这里)?\s*(?:[:：]|(?=\s*#))|I(?:'m| am) (?:here|at)\s*[:：]")  # 我在: / I am here:

WHITESPACE = re.compile(r"\s+")
# Full-width CJK punctuation needs no space next to it; such spaces are
# mostly left over from removed mentions, emoticon codes or line breaks.
SPACE_AT_CJK_PUNCT = re.compile(r"\s+(?=[，。！？；：、）》」』】〉…])|(?<=[，。！？；：、（《「『【〈…])\s+")
LEADING_PUNCT = re.compile(r"^[\s，。、；：,.;:]+")
REPEAT = re.compile(r"(\D)\1{3,}")  # a character (not a digit) repeated 4+ times

# Typography that separated human from AI posts in the first probe check (26 Nov 2026):
# spaces between Chinese and Latin letters (AI texts put them around every English word)
# and the width of punctuation (AI texts use full-width marks only). Both are unified.
_HAN = r"\U00004E00-\U00009FFF\U00003400-\U00004DBF\U0000F900-\U0000FAFF"
SPACE_HAN_LATIN = re.compile(rf"(?<=[{_HAN}])[ \t]+(?=[A-Za-z0-9])|(?<=[A-Za-z0-9])[ \t]+(?=[{_HAN}])")
HALF_WIDTH = str.maketrans({",": "，", "!": "！", "?": "？", ":": "：", ";": "；", "~": "～"})
HALF_AFTER_HAN = re.compile(rf"(?<=[{_HAN}])[,!?:;~]+")
HALF_BEFORE_HAN = re.compile(rf"[,!?:;~]+(?=[{_HAN}])")
PAREN_HALF = re.compile(rf"\(([^()\n]*[{_HAN}][^()\n]*)\)")       # (含中文) -> （含中文）
PERIOD_AFTER_HAN = re.compile(rf"(?<=[{_HAN}])\.(?![.\w])")       # 好的. -> 好的。
ELLIPSIS = re.compile(r"\.{2,}|。{2,}|[…⋯]+")                    # ... 。。。 … -> ……
# Punctuation at the very end of a text. Removed from every text: in the first probe check
# AI posts ended in a mark 98% of the time, human posts about half of the time, and on
# Weibo most human posts without a final mark had ended in an emoticon, emoji, hashtag or
# link that normalize removes, while the AI was told not to use them.
TRAILING_PUNCT = re.compile(r"[\s。！？…～，、；：.!?~,;:]+$")


def _with_spaces(pattern: re.Pattern) -> re.Pattern:
    """The same pattern, also matching the spaces right after it: the space
    that ended a removed mention goes with it ("感谢@某人 帮忙" -> "感谢帮忙")."""
    return re.compile(r"(?:" + pattern.pattern + r")[ \t]*", pattern.flags)


_REMOVE_WITH_SPACES = {
    "mention_colon": _with_spaces(MENTION_COLON),
    "mention": _with_spaces(MENTION),
    "reddit_user": _with_spaces(REDDIT_USER),
}

# Full-width A-Z, a-z and 0-9 -> ASCII.
_FULLWIDTH_ALNUM = {
    **{0xFF21 + i: ord("A") + i for i in range(26)},
    **{0xFF41 + i: ord("a") + i for i in range(26)},
    **{0xFF10 + i: ord("0") + i for i in range(10)},
}


def anonymize(text: str) -> str:
    """Replace links with HTTPURL and user mentions with @USER (as BERTweet does)."""
    return MENTION.sub("@USER", URL.sub("HTTPURL", text))


def normalize(text: str, lowercase: bool = False, typography: bool = True) -> str:
    """Return the cleaned text that detectors see.

    Steps, applied in this order to every text, human or AI:

    1. Decode HTML entities ("&amp;", "&gt;", "&#x200B;") and drop invisible
       characters (BOM, zero-width characters). Full-width Latin letters and
       digits become ASCII ("ＯＫ" -> "OK"); punctuation keeps its width.
    2. Reddit markdown: keep the text of links ("[text](url)") and spoilers;
       drop images, quote lines ("> someone else's words"), rules, code
       marks, emphasis, strikethrough and superscript marks, and backslash
       escapes.
    3. Weibo: cut the repost chain (everything from the first "//@"); drop
       "回复@name:" prefixes, "[...]" emoticon codes, share and client
       boilerplate ("分享自 ...", "（来自 ...）", "转发微博") and check-in
       prefixes ("我在:").
    4. Remove hashtags "#...#" together with their words (decided 26 Nov
       2026: hashtag words sit outside the sentence); then markdown heading
       and bullet marks at the start of a line.
    5. Remove links (bare domains such as "cr.net" too), e-mail addresses,
       @mentions (with a colon after the mention, if any) and Reddit user
       names ("u/name").
    6. Remove emoji and other pictographs.
    7. Turn line breaks and runs of spaces into one space; drop spaces next
       to full-width punctuation and punctuation left at the start; strip
       the ends. The space right after a removed mention goes with it.
       Then unify typography (decided after the first shortcut probe, 26 Nov
       2026, where spacing and punctuation width alone separated human from
       AI posts): no space between a Chinese character and a Latin letter or
       digit ("赶 deadline 了" -> "赶deadline了"); half-width , ! ? : ; ~ ( )
       and a final "." next to Chinese characters become full-width; every
       ellipsis ("...", "。。。", "…") becomes "……"; and punctuation at the
       very end of the text is removed (on Weibo it mostly marks where an
       emoticon or emoji was cut, while AI posts end in "。" almost always).
    8. Shorten a character (other than a digit) repeated more than three
       times to three ("哈哈哈哈哈" -> "哈哈哈", "!!!!!" -> "!!!").
    9. With ``lowercase=True`` (Block B only, because the Calvillo sentences
       are lower-cased), lower-case Latin letters.

    The steps are repeated until the text stops changing, so the function is
    idempotent: normalize(normalize(x)) == normalize(x). An empty result
    means nothing is left (for example a pure repost).

    The typography step settles the question left open in the plan (whether
    to unify full-width and half-width punctuation). ``typography=False``
    skips it; only scripts/shortcut_probes.py uses that, to measure what the
    step removes.
    """
    for _ in range(20):
        cleaned = _normalize_once(text, lowercase, typography)
        if cleaned == text:
            break
        text = cleaned
    return text


def _normalize_once(text: str, lowercase: bool, typography: bool = True) -> str:
    # 1. Entities, invisible characters, full-width letters and digits.
    text = html.unescape(text)
    text = INVISIBLE.sub("", text)
    text = text.translate(_FULLWIDTH_ALNUM)

    # 2. Reddit markdown. Line-based steps come before whitespace is collapsed.
    text = MD_IMAGE.sub("", text)
    text = MD_LINK.sub(r"\1", text)
    text = MD_ESCAPE.sub(r"\1", text)
    text = MD_SPOILER.sub(r"\1", text)
    text = MD_QUOTE_LINE.sub("", text)
    text = MD_RULE.sub("", text)
    text = MD_FENCE.sub("", text)
    text = MD_CODE.sub(r"\1", text)
    text = MD_BOLD.sub(r"\2", text)
    text = MD_ITALIC.sub(r"\1", text)
    text = MD_STRIKE.sub(r"\1", text)
    text = MD_SUPERSCRIPT.sub(r"\1", text)

    # 3. Weibo repost chains, replies, emoticon codes and boilerplate.
    match = REPOST_CHAIN.search(text)
    if match:
        text = text[: match.start()]
    text = REPLY_PREFIX.sub("", text)
    text = EMOTICON.sub("", text)
    text = SHARE.sub("", text)
    text = CLIENT.sub("", text)
    text = REPOST_TEXT.sub("", text)
    text = CHECK_IN.sub("", text)

    # 4. Hashtags with their words (before headings, which also start with "#").
    text = HASHTAG.sub("", text)
    text = MD_HEADING.sub("", text)
    text = MD_BULLET.sub("", text)

    # 5. Links, e-mail addresses and mentions.
    text = URL.sub("", text)
    text = EMAIL.sub("", text)
    text = DOMAIN.sub("", text)
    text = LINK_RESIDUE.sub("", text)
    text = _REMOVE_WITH_SPACES["mention_colon"].sub("", text)
    text = _REMOVE_WITH_SPACES["mention"].sub("", text)
    text = _REMOVE_WITH_SPACES["reddit_user"].sub("", text)

    # 6. Emoji.
    text = EMOJI.sub("", text)

    # 7. Whitespace, and punctuation left dangling at the start.
    text = WHITESPACE.sub(" ", text).strip()
    text = SPACE_AT_CJK_PUNCT.sub("", text)
    text = LEADING_PUNCT.sub("", text)

    # 7b. Typography: no space between Chinese and Latin letters or digits; punctuation next
    # to Chinese characters in its full-width form; one form of ellipsis.
    if typography:
        text = SPACE_HAN_LATIN.sub("", text)
        text = ELLIPSIS.sub("……", text)
        text = HALF_AFTER_HAN.sub(lambda m: m.group(0).translate(HALF_WIDTH), text)
        text = HALF_BEFORE_HAN.sub(lambda m: m.group(0).translate(HALF_WIDTH), text)
        text = PAREN_HALF.sub(r"（\1）", text)
        text = PERIOD_AFTER_HAN.sub("。", text)
        text = SPACE_AT_CJK_PUNCT.sub("", text)
        text = TRAILING_PUNCT.sub("", text)

    # 8. Long repeats.
    text = REPEAT.sub(lambda m: m.group(1) * 3, text)

    # 9. Lower case (Block B only).
    if lowercase:
        text = text.lower()
    return text
