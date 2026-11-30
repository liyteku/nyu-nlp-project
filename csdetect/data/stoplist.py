"""Latin-letter words that do not count as English words for the
code-switching level (csdetect.data.candidates.cs_level).

The annotation guidelines (docs/annotation_guidelines.md, task 1) say that
names of people, places, brands, products and shows, acronyms, laughter
and romanized Chinese do not make a post code-switched. Many such words
are also in the wordfreq list of common English words, so they are listed
here. All entries are lower case; the test lower-cases the token and drops
a possessive "'s" first. All-capital acronyms (NBA, KTV) are already
excluded by the rule itself, so this list mostly holds lower-case forms.

Words whose ordinary English sense is common in casual posts (mark, show,
fan, bug, keep, switch, who) are deliberately NOT listed, even though they
can also be names.

The list was started from the most frequent Latin-letter tokens in the
normalized Weibo and Reddit posts and is extended in the rounds of the
screening loop (scripts/screening.py). Every change must be re-checked on a
new screening sample.
"""

from __future__ import annotations

PLACES = {
    "china", "beijing", "shanghai", "shenzhen", "guangzhou", "hangzhou", "wuhan", "chengdu",
    "hong", "kong", "hk", "macau", "taiwan", "taipei", "tibet", "xinjiang", "japan", "tokyo",
    "korea", "seoul", "usa", "america", "york", "california", "texas", "boston", "chicago",
    "seattle", "vegas", "hawaii", "canada", "toronto", "vancouver", "uk", "london", "britain",
    "england", "paris", "france", "germany", "berlin", "italy", "milan", "rome", "spain",
    "russia", "moscow", "ukraine", "kiev", "kyiv", "india", "singapore", "malaysia",
    "thailand", "bangkok", "vietnam", "philippines", "indonesia", "bali", "australia",
    "sydney", "melbourne", "nepal", "dubai", "israel", "iran", "iraq", "syria",
    "afghanistan", "pakistan", "europe", "asia", "africa", "chinatown", "manhattan",
    "brooklyn", "soho", "costa", "rica", "maldives", "phuket", "okinawa", "osaka", "kyoto",
    "hokkaido", "harvard", "stanford", "yale", "berkeley", "cambridge", "oxford", "mit",
    "nyu", "ucla", "usc", "cmu", "psu", "pitt",
}

PEOPLE = {
    "trump", "biden", "obama", "clinton", "hillary", "bush", "reagan", "pelosi", "putin",
    "xi", "jinping", "musk", "elon", "zuckerberg", "kim", "abe", "modi", "zelensky",
    "merkel", "macron", "boris", "johnson", "fauci", "lincoln", "taylor", "bieber",
    "jackson", "beyonce", "gaga", "adele", "rihanna", "kobe", "jordan", "lebron", "messi",
    "ronaldo", "beckham", "federer", "nadal", "harry", "potter", "sherlock", "batman",
    "superman", "spiderman", "ironman", "hulk", "thor", "marvel", "mickey", "kitty",
    "snoopy", "pikachu", "doraemon", "naruto", "conan", "jesus", "christ", "buddha",
    "allah", "santa", "claus", "mr", "mrs", "ms", "dr",
    # given names and Chinese surnames that are in the wordfreq list
    "john", "paul", "peter", "michael", "david", "james", "tom", "tony", "andy", "jimmy",
    "kevin", "jason", "eric", "steve", "marc", "bob", "mike", "joe", "ben", "sam", "alex",
    "alexander", "daniel", "william", "george", "henry", "charles", "louis", "lewis", "leo",
    "ryan", "justin", "simon", "jerry", "larry", "gary", "roy", "lee", "li", "wang",
    "zhang", "liu", "chen", "yang", "huang", "zhao", "wu", "zhou", "xu", "hu", "zhu",
    "gao", "lin", "guo", "luo", "zheng", "han", "tang", "feng", "yu", "dong", "cheng",
    "cao", "yuan", "fu", "shen", "lu", "su", "jiang", "cai", "jia", "wei", "ye", "yan",
    "du", "xia", "zhong", "tian", "ren", "fang", "yao", "jin", "hao", "bai", "kang", "mao",
    "qin", "gu", "hou", "meng", "lei", "yin", "yi", "chang", "ming", "ling", "jun", "hui",
    "hua", "xin", "ying", "jie", "lan", "mei", "fei", "bo", "tao", "bin", "jian", "mary",
    "anna", "anne", "kate", "jane", "lucy", "emma", "emily", "amy", "linda", "susan",
    "lisa", "nancy", "helen", "alice", "julia", "sophia", "mia", "bella", "maggie", "coco",
    "vivian", "cindy", "sandy", "tiffany", "jennifer", "jessica", "angela", "shana",
    "lauren", "perry", "juan", "carlos", "jose", "maria", "kelly", "sally", "judy", "eva",
    "ella", "nina", "tina", "jenny", "molly", "betty", "momo", "lulu", "nana",
}

BRANDS = {
    # platforms, apps and products
    "google", "youtube", "youtuber", "twitter", "facebook", "fb", "instagram", "ins",
    "tiktok", "douyin", "wechat", "weixin", "weibo", "qq", "taobao", "tmall", "alipay", "jd",
    "baidu", "bilibili", "zhihu", "douban", "reddit", "subreddit", "telegram", "whatsapp",
    "skype", "discord", "github", "wiki", "wikipedia", "netflix", "hulu", "disney",
    "spotify", "amazon", "ebay", "uber", "airbnb", "paypal", "apple", "iphone", "ipad",
    "ipod", "itunes", "ios", "mac", "macbook", "imac", "airpods", "android", "windows",
    "microsoft", "xbox", "ppt", "chrome", "firefox", "safari", "kindle", "samsung",
    "huawei", "xiaomi", "oppo", "vivo", "lenovo", "sony", "playstation", "ps", "nintendo",
    "steam", "tesla", "bmw", "benz", "audi", "toyota", "honda", "nissan", "porsche",
    "ferrari", "lamborghini", "volvo", "nike", "adidas", "puma", "gucci", "prada", "chanel",
    "dior", "lv", "vuitton", "hermes", "cartier", "armani", "valentino", "versace", "dolce",
    "gabbana", "burberry", "celine", "fendi", "givenchy", "miu", "choo", "jacobs", "mcqueen",
    "zara", "uniqlo", "muji", "ikea", "costco", "walmart", "starbucks", "kfc", "mcdonald",
    "mcdonalds", "coca", "cola", "pepsi", "nobu", "fairmont", "hilton", "marriott",
    "sheraton", "hyatt", "ritz", "vogue", "elle", "lego", "barbie", "nokia", "motorola",
    "intel", "amd", "nvidia", "cisco", "ibm", "hp", "dell", "acer", "asus", "canon", "nikon",
    "leica", "gopro", "dyson", "philips", "wifi", "gmail", "hotmail", "yahoo", "msn",
    "chatgpt", "openai", "python", "java", "linux", "unix", "photoshop", "nga", "tg",
    "lofter", "spar",
    # media and organizations
    "bbc", "cnn", "nyt", "wsj", "cctv", "cgtn", "nhk", "abc", "nbc", "cbs", "msnbc",
    "reuters", "bloomberg", "voa", "rfa", "dw", "nba", "nfl", "nhl", "mlb", "fifa", "uefa",
    "ccp", "cpc", "prc", "roc", "kmt", "dpp", "pla", "cia", "fbi", "nsa", "nato", "wto",
    "imf", "un", "eu", "asean", "cdc",
}

ACRONYMS_AND_UNITS = {
    "btw", "imo", "imho", "tbh", "idk", "fyi", "asap", "aka", "diy", "faq", "etc", "vs",
    "op", "irl", "tl", "dr", "tldr", "nsfw", "afaik", "ama", "eli", "gdp", "cpi",
    "ppi", "ipo", "ceo", "cfo", "cto", "hr", "pr", "ui", "ux", "api", "sql", "html", "css",
    "js", "ai", "vr", "ar", "pc", "tv", "dvd", "cd", "mv", "mp", "usb", "gps", "atm", "dna",
    "rna", "mrna", "covid", "sars", "hiv", "aids", "icu", "ptsd", "adhd", "lgbt", "lgbtq",
    "vpn", "ip", "id", "pdf", "jpg", "jpeg", "png", "gif", "com", "org", "www", "http",
    "https", "rmb", "usd", "hkd", "ntd", "gb", "mb", "kb", "tb", "hz", "cm", "mm", "km",
    "kg", "ml", "lb", "lbs", "ft", "oz", "pm", "mba", "phd", "gpa", "gre", "gmat", "ielts",
    "toefl", "ap", "ib", "vip", "pk", "kpi", "ktv", "sns", "ost", "tvb", "nb", "yyds",
    "xswl", "awsl", "plmm", "ddl", "cp", "pua", "cs", "dota", "gg", "mvp", "fps", "rpg",
    "npc", "cg", "pv", "ova",
}

LAUGHTER_AND_FILLERS = {
    "haha", "hahaha", "hahahaha", "hah", "hehe", "hehehe", "hiahia", "hhh", "hh", "hhhh",
    "lol", "lmao", "lmfao", "rofl", "xd", "orz", "omg", "wtf", "emm", "emmm", "em", "hmm",
    "hmmm", "mmm", "ah", "ahh", "ahhh", "aha", "ha", "ugh", "zz", "zzz", "xx", "xxx", "kk",
    "pia", "biu", "duang", "mua", "muah", "yo", "yoyo", "la", "lalala", "en", "eh", "er",
}

PINYIN_AND_SLANG = {
    # romanized Chinese, abbreviations of Chinese words, vulgar initials
    "shi", "de", "ta", "le", "ni", "wo", "hen", "ma", "ba", "ne", "ya", "zhe", "na", "mi",
    "di", "sha", "jiu", "dou", "zai", "bu", "gei", "ge", "jiayou", "niubi", "niu", "tm",
    "md", "sb", "nm", "jb", "cnm", "nmsl", "tmd", "mmp", "ri", "gou", "xiao", "da", "lao",
    "po", "lz", "bon", "san", "wan", "shuai", "mama", "baba", "gege", "jiejie",
    "meimei", "didi", "bao", "bei", "yue",
}

# Added after screening round 1: names, brands and abbreviations that the
# judges did not count and that the other rules miss (written in lower case).
ROUND_1 = {
    "masha", "lilly", "tulsa", "murano", "burano", "topshop", "abs", "wapo", "isp", "dlc", "blm",
    "kao", "lo", "les", "evisu", "edwin",
}
# Added after screening round 2.
ROUND_2 = {"excel", "ralph", "lauren", "laura", "sputnik", "spacex", "pornhub", "nono", "epoch", "sauvignon"}
# Added after screening round 3, the last tuning round; the rule is frozen after this.
ROUND_3 = {"aaa", "aaaa"}

STOPLIST = frozenset(
    PLACES | PEOPLE | BRANDS | ACRONYMS_AND_UNITS | LAUGHTER_AND_FILLERS | PINYIN_AND_SLANG | ROUND_1 | ROUND_2 | ROUND_3
)

# Proper words that are nevertheless ordinary vocabulary for this task:
# languages and nationalities, days, months and holidays. A dictionary
# lists them with a capital only, but they are not names of a person,
# place or brand, so they count as English words.
COMMON_PROPER = frozenset({
    "ok", "english", "chinese", "american", "asian", "british", "french", "german", "japanese",
    "korean", "russian", "european", "african", "indian", "western", "eastern", "christian",
    "muslim", "jewish", "catholic", "spanish", "italian", "latin", "mandarin", "cantonese",
    "australian", "canadian", "scottish", "irish", "greek", "roman", "mexican", "israeli",
    "arab", "arabic", "turkish", "brazilian", "egyptian", "swedish", "ukrainian", "thai",
    "iranian", "syrian", "palestinian", "islamic", "islam", "christianity", "nazi", "lesbian",
    "victorian", "bible",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "june", "july", "august", "september",
    "october", "november", "december", "christmas", "easter", "halloween", "thanksgiving",
    "valentine", "god", "internet",
})

# Names written as several ordinary words. When the tokens occur in this
# order (ignoring case), none of them counts as an English word.
MULTIWORD_NAMES = (
    ("united", "states"), ("united", "kingdom"), ("united", "nations"), ("new", "york"),
    ("new", "zealand"), ("new", "jersey"), ("new", "balance"), ("los", "angeles"),
    ("san", "francisco"), ("san", "diego"), ("hong", "kong"), ("white", "house"),
    ("wall", "street"), ("silicon", "valley"), ("taylor", "swift"), ("lady", "gaga"),
    ("harry", "potter"), ("star", "wars"), ("hello", "kitty"), ("north", "face"),
    ("big", "bang"), ("south", "park"), ("game", "of", "thrones"), ("the", "economist"),
    ("long", "beach"), ("orange", "county"), ("key", "west"), ("movie", "maker"),
    ("british", "national", "overseas"), ("silicon", "valley"), ("bay", "area"),
    ("new", "york", "times"), ("wall", "street", "journal"), ("washington", "post"),
)
