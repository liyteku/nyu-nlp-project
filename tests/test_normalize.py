"""Tests for csdetect.data.normalize: one test per pattern found in the raw
sources (HANDOVER.md, sections 4.1 and 4.3), plus idempotence."""

import pytest

from csdetect.data.normalize import anonymize, normalize

BOM = chr(0xFEFF)
ZWSP = chr(0x200B)


# Weibo

def test_bom_and_zero_width_characters_are_removed():
    assert normalize(BOM + "更博了，爆照了") == "更博了，爆照了"
    assert normalize("你" + ZWSP + "好") == "你好"


def test_repost_chain_is_cut_at_the_first_double_slash_mention():
    raw = "姑娘都羡慕你呢…还有招财猫高兴……//@爱在蔓延-JC:[哈哈]小学徒一枚//@李欣芸SharonLee:大佬范儿"
    assert normalize(raw) == "姑娘都羡慕你呢……还有招财猫高兴"
    assert normalize("好看 // @徐小平 : 美死了") == "好看"


def test_pure_repost_leaves_nothing():
    assert normalize("//@陆亚明: 绕道紧急挂失，太出离愤怒了！[怒]") == ""
    assert normalize("[泪][晕]//@王朔有话说:转发微博") == ""


def test_emoticon_codes_are_removed_including_latin_ones():
    assert normalize("生快傻缺[爱你][爱你][爱你]") == "生快傻缺"
    assert normalize("爱乐把文集都整出来了[good]胡同啥时候[嘻嘻]") == "爱乐把文集都整出来了胡同啥时候"
    assert normalize("很近耶[ok] 下次一定[doge]") == "很近耶 下次一定"
    assert normalize("红红火火[江南style]") == "红红火火"


def test_mentions_with_mixed_scripts_and_reply_prefixes_are_removed():
    assert normalize("@张晓鹏jonathan 土耳其的事要认真对待") == "土耳其的事要认真对待"
    assert normalize("感谢@王利芬 利芬老师转载") == "感谢利芬老师转载"
    assert normalize("回复@龙双丰:留点遗憾，生命才完整。") == "留点遗憾，生命才完整"
    assert normalize("回复 @SCNU-羽刃-佳文：绝世唐门和我们没任何关系。") == "绝世唐门和我们没任何关系"
    assert normalize("酒店都全部OK啦。@丁丁看世界 很是细心") == "酒店都全部OK啦。很是细心"


def test_hashtags_are_removed_with_their_words():
    assert normalize("#天马国际旅游节# 在水帘洞外的山坡上") == "在水帘洞外的山坡上"
    assert normalize("#聊天贴#假期结束上班第一天") == "假期结束上班第一天"
    assert normalize("好美啊 #lets burger #") == "好美啊"


def test_share_and_check_in_boilerplate_is_cut():
    assert normalize("就当娱乐新闻吧！[哈哈](分享自 Weico频道 http://t.cn/zW7FyLw )") == "就当娱乐新闻吧"
    assert normalize("德国人和意大利人的差别 [哈哈] http://t.cn/hbwSe2 （分享自 @优酷网）") == "德国人和意大利人的差别"
    assert normalize("房东儿子带我们采购今晚美食[太开心] 我在:http://t.cn/zW98t8j") == "房东儿子带我们采购今晚美食"
    assert normalize("好堵车！[怒]  我在这里：#广州市-越秀区#") == "好堵车"
    assert normalize("奶茶蛮香 http://t.cn/zllTT17（来自@微美食客户端）") == "奶茶蛮香"
    assert normalize("可怕又可敬的亚马逊!!![抓狂] 转发微博。") == "可怕又可敬的亚马逊"


def test_a_link_glued_to_chinese_keeps_the_chinese():
    assert normalize("太可怕了http://t.cn/8s5V0x6吓人！") == "太可怕了吓人"
    assert normalize("看这里 https://www.youtube.com/watch?v=KJ7RpFhJaSw 太好笑了") == "看这里 太好笑了"


# Reddit

def test_html_entities_are_decoded():
    assert normalize("喜欢&lt;只能想念你&gt;，AT&amp;T 也行") == "喜欢<只能想念你>，AT&T也行"
    assert normalize("层层转义 &amp;gt; 也能解开") == "层层转义 > 也能解开"


def test_quote_lines_are_removed():
    assert normalize(">Save\n\n绝大多数州的候选人登记都结束了") == "绝大多数州的候选人登记都结束了"
    assert normalize("&gt;别人的话\n\n我觉得不对") == "我觉得不对"
    assert normalize("> 引用\n> 第二行") == ""


def test_markdown_links_keep_their_text():
    raw = "有[学术调查](https://www.timesnownews.com/health/article/130117)说是这样"
    assert normalize(raw) == "有学术调查说是这样"
    assert normalize("[维基](https://zh.wikipedia.org/wiki/A_(b))里写了") == "维基里写了"
    assert normalize("被删原文：[https://www.zaobao.com.sg/x](https://www.zaobao.com.sg/x)") == "被删原文"


def test_markdown_emphasis_and_other_marks_are_removed():
    assert normalize("目前主要疫情爆发中心**南京和张家界**之前") == "目前主要疫情爆发中心南京和张家界之前"
    assert normalize("*beep. boop.* 我是谁") == "beep. boop. 我是谁"
    assert normalize("他们又不是~~共产党~~中国人执政的") == "他们又不是共产党中国人执政的"
    assert normalize("# 联合国不是世界政府") == "联合国不是世界政府"
    assert normalize("什么 `timestamp = 0`") == "什么timestamp = 0"
    assert normalize("这种戏没啥意义老实说。\n\n&#x200B;\n\n不过还是谢谢") == "这种戏没啥意义老实说。不过还是谢谢"
    assert normalize("链接 sohu.com/a/412021145\\_260616 呢") == "链接 呢"
    assert normalize("你还有挽回的机会！cr.net") == "你还有挽回的机会"
    assert normalize("e.g. 3.5 分 a.m. Node.js") == "e.g. 3.5分a.m. Node.js"  # not taken for domains
    assert normalize("脱亚入欧>!但是超四又变回来了!<") == "脱亚入欧但是超四又变回来了"


def test_censoring_asterisks_and_weibo_tildes_are_kept():
    assert normalize("习*平说了") == "习*平说了"
    assert normalize("美~~~~~[爱你]好看") == "美～～～好看"


def test_reddit_user_names_are_removed():
    assert normalize("你好，有的 u/savevideo 谢谢") == "你好，有的 谢谢"
    assert normalize("您好 /u/Will_Flash，您的帖文") == "您好，您的帖文"


# Shared steps

def test_emoji_are_removed_but_kaomoji_stay():
    assert normalize("感谢🙏") == "感谢"
    assert normalize("派出所👮🏼‍♂️都会知道") == "派出所都会知道"
    assert normalize("好开心^_^ 宫斗能力★★★★★") == "好开心^_^ 宫斗能力"


def test_whitespace_is_collapsed_and_spaces_at_cjk_punctuation_dropped():
    assert normalize("  第一行\n\n第二行\t 第三行 ") == "第一行 第二行 第三行"
    assert normalize("好的 。 明天 ， 见") == "好的。明天，见"
    assert normalize("I am so tired today") == "I am so tired today"


def test_long_repeats_are_shortened_but_numbers_are_not():
    assert normalize("哈哈哈哈哈哈") == "哈哈哈"
    assert normalize("太好了！！！！！真的") == "太好了！！！真的"
    assert normalize("sooooo good") == "sooo good"
    assert normalize("一共100000元") == "一共100000元"


def test_full_width_letters_and_digits_become_ascii():
    assert normalize("印度大哥眼中的ＣＨＩＮＥＳＥ　ｏｋ １２３") == "印度大哥眼中的CHINESE ok 123"


def test_lowercase_is_only_applied_when_asked():
    assert normalize("House 一共有两层") == "House一共有两层"
    assert normalize("House 一共有两层", lowercase=True) == "house一共有两层"


def test_typography_is_unified():
    assert normalize("晚上还得赶 deadline 了,累死!!") == "晚上还得赶deadline了，累死"
    assert normalize("好的...明天见。。。") == "好的……明天见"
    assert normalize("真的。。。好累") == "真的……好累"
    assert normalize("我觉得(其实)还行. ok, fine") == "我觉得（其实）还行。ok, fine"
    assert normalize("parking is free, ok?") == "parking is free, ok"


def test_ai_style_text_passes_through_unchanged():
    text = "今天的会议特别多，晚上我还得赶一个deadline"
    assert normalize(text) == text


TRICKY = [
    "&amp;amp;gt;引用&amp;lt;",
    "[[哈哈]]嗯",
    "#a#b#c#d",
    "哈[哈哈]哈哈哈",
    "**粗体里有[链接](http://x.com)**",
    "@甲 @乙 @丙 你们好",
    "//@甲:// @乙 : // @丙 :",
    "》 。 ， 好",
    "u/a u/b /u/c 嗯 r/China_irl",
    BOM + "  [good][ok]  ",
    "转发微博转发微博",
    "我在这里:我在:http://t.cn/x",
    "\\*\\*不是粗体\\*\\*",
    "~~~~~~删除~~~~~~",
    ">!剧透!<\n> 引用",
]


@pytest.mark.parametrize("text", TRICKY)
def test_normalize_is_idempotent(text):
    once = normalize(text)
    assert normalize(once) == once
    once_lower = normalize(text, lowercase=True)
    assert normalize(once_lower, lowercase=True) == once_lower


def test_anonymize_keeps_text_glued_to_a_link():
    assert anonymize("看@john 这个https://t.co/x哈哈") == "看@USER 这个HTTPURL哈哈"
