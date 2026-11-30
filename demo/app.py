"""A local web demo of our frozen detector (ensemble_balanced_reviews, paper section 7): paste one
text, or many comments one per line, and see how likely each is to be AI-written, the comments
sorted from most to least likely.

    python demo/app.py                # then open http://127.0.0.1:8000
    python demo/app.py --port 8080

It needs what the detector lab needs (scripts/detector_lab.py): the two saved members in
models/lab/, the Block A dev posts in data/processed/ (both outside git) and a CUDA GPU. It reads
the dev split only; nothing here touches the test split.

For each text, after the same normalization as the study's data, the page shows:

- AI probability: the detector's score mapped to a probability by logistic (Platt) calibration on
  the Block A dev posts, about half of which are AI-written. It assumes that half-and-half prior;
  where AI comments are rarer, the chance that a flagged comment is AI is lower.
- A verdict from the study's thresholds, set on the human Chinese-only dev posts: "likely AI" at or
  above the score that flags 1% of them, "possibly AI" at or above the one that flags 5% (the
  paper's threshold). Below that, "uncertain" while the AI probability is still 30% or more (a
  display band of this demo, not of the paper), and "likely human" under 30%.
- Where the score falls among the human dev posts, and notes for short, truncated and
  code-switched texts.

"Try an example" draws real texts at random, two of each kind (human and AI-written, code-switched
and Chinese-only), each from a different source: human Weibo posts, r/China_irl comments,
Xiaohongshu notes, Douban reviews, Weibo replies and student-forum sentences; AI posts and comments
by DeepSeek-V4.1-Flash, Qwen3.5-4B, InternLM3-8B and Gemma 4 E4B, comments rewritten to sound
human, and Xiaohongshu notes by GPT, Claude, Gemini, Qwen, GLM and DeepSeek-R1 models. They come
from the dev halves only (Q4's fold 0), are 40 to 160 characters long, skip texts with a few
political terms so that a classroom demo stays on everyday topics, and the page shows each one's
true source and model beside the verdict (Claude, Gemini and Gemma are models the detector never
saw in training). The texts stay on this computer: they are read from data/, never written into
the repository.

The detector was trained and checked on short Weibo/Reddit-style posts and comments, most of the
AI ones by DeepSeek-V4.1-Flash; on other kinds of text its numbers mean less.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).with_name("index.html")
VARIANT = "ensemble_balanced_reviews"
MAX_TEXTS = 200      # comments per request
MAX_CHARS = 2000     # characters kept of each text
MAX_BODY = 1_000_000  # bytes of a request
SHORT = 15           # characters: the study's posts are at least this long
MAX_TOKENS = 160     # what the detector reads (FineTuned.max_len)
UNSURE = 0.30        # below the 5% threshold, an AI probability from here up is "uncertain"
EXAMPLE_CHARS = (40, 160)  # example length: none too short to judge, none past what the detector reads
POLITICAL = ("共产党", "中共", "习近平", "政府", "民主", "专制", "独裁", "六四", "台独", "台湾", "香港", "新疆",
             "西藏", "政治", "政权", "抗议", "游行", "选举", "毛泽东", "国安", "党员", "人权", "审查", "维稳", "镇压")
UNSEEN = ("claude", "gemini", "gemma")  # model families in no training data of the frozen detector
MODEL_NAMES = (("deepseek-flash", "DeepSeek-V4.1-Flash"), ("qwen3.5-4b", "Qwen3.5-4B"),
               ("internlm3-8b", "InternLM3-8B"), ("gemma-4-e4b", "Gemma 4 E4B"),
               ("claude-sonnet-4", "Claude Sonnet 4"), ("claude-3-7-sonnet", "Claude 3.7 Sonnet"),
               ("gemini-2.5", "Gemini 2.5"), ("gemini-2.0", "Gemini 2.0"), ("gemini-1.5", "Gemini 1.5"),
               ("deepseek-r1", "DeepSeek-R1"), ("deepseek-v3", "DeepSeek-V3"), ("qwen2.5", "Qwen2.5"),
               ("qwen2", "Qwen2"), ("qwen3", "Qwen3"), ("gpt-", "GPT-"), ("glm-", "GLM-"))


def model_name(raw: str) -> str:
    """A readable model name from a record's generator or meta.model."""
    low = (raw or "").lower()
    for key, name in MODEL_NAMES:
        if key in low:
            return name + low.split(key, 1)[1] if key.endswith("-") else name
    return raw or "unknown model"


def draw_examples(pools: dict, n: int, rng: random.Random) -> list[dict]:
    """``n`` examples from ``pools`` ({(provenance, condition): {group: {model: [(text, kind), ...]}}}):
    one from a random category when n is 1, else n // (number of categories) of every category.
    Within a category a pick takes a group (a source or genre) not yet used if there is one, then a
    model of it, then a text, so that two picks rarely come from the same place or model."""
    cats = sorted(c for c, groups in pools.items() if groups)
    if not cats:
        return []

    def pick(cat, group):
        model = rng.choice(sorted(pools[cat][group]))
        text, kind = rng.choice(pools[cat][group][model])
        return {"text": text, "provenance": cat[0], "condition": cat[1], "kind": kind, "model": model,
                "unseen": any(u in model.lower() for u in UNSEEN)}

    if n <= 1:
        cat = rng.choice(cats)
        return [pick(cat, rng.choice(sorted(pools[cat])))]
    per = max(1, n // len(cats))
    picks = []
    for cat in cats:
        groups = sorted(pools[cat])
        order = rng.sample(groups, len(groups))
        chosen = (order * (per // len(order) + 1))[:per]
        texts = set()
        for group in chosen:
            for _ in range(5):  # avoid drawing the same text twice
                p = pick(cat, group)
                if p["text"] not in texts:
                    break
            texts.add(p["text"])
            picks.append(p)
    rng.shuffle(picks)
    return picks


def load_example_pools(lab) -> dict:
    """The demo's examples by category, kind and model, from the dev halves only."""
    from csdetect.data.candidates import cs_level
    from csdetect.data.tokenizer import tokenize

    def rows(path, keep=lambda r: True):
        return [r for r in lab.read_jsonl(path) if keep(r)] if path.exists() else []

    dev = lambda r: r.get("split") == "dev"  # noqa: E731
    fold0 = lambda r: r.get("fold") == 0  # noqa: E731
    where = {"weibo_senti_100k": "Weibo", "reddit_china_irl": "Reddit"}
    generator = lambda r: model_name((r.get("meta") or {}).get("model") or r.get("generator"))  # noqa: E731
    sources = [  # (records, provenance, group, kind of each record, model of each record)
        (rows(lab.PROCESSED / "block_a_dev.jsonl", lambda r: r["source"] == "weibo_senti_100k"), "human",
         "weibo", lambda r: "Weibo post", None),
        (rows(lab.PROCESSED / "block_a_dev.jsonl", lambda r: r["source"] == "reddit_china_irl"), "human",
         "reddit", lambda r: "Reddit comment (r/China_irl)", None),
        (rows(lab.PROCESSED / "block_b_dev.jsonl", lambda r: r["version"] in ("original", "control")), "human",
         "forum", lambda r: "student-forum sentence", None),
        (rows(lab.EXTRA / "rednote_human.jsonl", dev), "human", "xhs", lambda r: "Xiaohongshu note", None),
        (rows(lab.EXTRA / "dmsc_human.jsonl", dev), "human", "douban", lambda r: "Douban movie review", None),
        (rows(lab.EXTRA / "lccc_comments.jsonl"), "human", "reply", lambda r: "Weibo reply", None),  # dev replies
        (rows(lab.PROCESSED / "ai_block_a_dev.jsonl") + rows(lab.RUN1 / "ai_block_a_dev.jsonl"), "ai", "post",
         lambda r: where.get(r["source"], "forum") + "-style post", generator),
        (rows(lab.PROCESSED / "attack" / "ai_attack_main.jsonl", fold0), "ai", "comment",
         lambda r: "comment under a " + where.get(r["source"], "forum") + " post", generator),
        (rows(lab.EXTRA / "attack_humanize.jsonl", fold0), "ai", "humanized",
         lambda r: "comment rewritten to sound human", lambda r: "DeepSeek-V4.1-Flash"),
        (rows(lab.EXTRA / "attack_humanize_gemma4.jsonl", fold0), "ai", "humanized",
         lambda r: "comment rewritten to sound human", lambda r: "Gemma 4 E4B"),
        (rows(lab.EXTRA / "rednote_ai.jsonl", dev), "ai", "xhs", lambda r: "Xiaohongshu note", generator),
    ]
    pools: dict = {}
    for records, provenance, group, kind_of, model_of in sources:
        for r in records:
            text = " ".join(r["text"].split())
            if not EXAMPLE_CHARS[0] <= len(text) <= EXAMPLE_CHARS[1] or any(w in text for w in POLITICAL):
                continue
            if cs_level(r.get("tokens") or tokenize(text)) >= 1:
                condition = "cs"
            elif not any("a" <= ch.lower() <= "z" for ch in text):
                condition = "mono"
            else:
                continue  # Latin letters that are not English words (names, codes): neither kind
            model = model_of(r) if model_of else ""
            (pools.setdefault((provenance, condition), {}).setdefault(group, {}).setdefault(model, [])
             .append((text, kind_of(r))))
    return pools


def split_texts(text: str, batch: bool) -> list[str]:
    """The texts to score: the whole input, or one comment per non-empty line."""
    if batch:
        return [line.strip() for line in text.splitlines() if line.strip()][:MAX_TEXTS]
    text = text.strip()
    return [text] if text else []


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def platt(z, y, iters: int = 100) -> tuple[float, float]:
    """Logistic calibration, P(AI) = 1 / (1 + exp(-(a*z + b))), fitted by Newton's method with a
    tiny ridge so that perfectly separated data still gives finite weights."""
    z, y = np.asarray(z, dtype=float), np.asarray(y, dtype=float)
    x = np.stack([z, np.ones_like(z)], axis=1)
    w = np.array([1.0, 0.0])
    ridge = 1e-3 * np.eye(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(x @ w)))
        grad = x.T @ (p - y) + ridge @ w
        hess = x.T @ (x * (p * (1 - p))[:, None]) + ridge
        step = np.linalg.solve(hess, grad)
        w = w - step
        if np.abs(step).max() < 1e-10:
            break
    return float(w[0]), float(w[1])


def verdict(score: float, t5: float, t1: float, probability: float) -> str:
    """'ai' at or above the 1% threshold, 'maybe' at or above the 5% one; below it 'unsure' while
    the AI probability is at least UNSURE, else 'human'."""
    if score >= t1:
        return "ai"
    if score >= t5:
        return "maybe"
    return "unsure" if probability >= UNSURE else "human"


class Detector:
    """The frozen ensemble, its two thresholds and its calibration, all from the Block A dev posts."""

    def __init__(self) -> None:
        sys.path.insert(0, str(REPO_ROOT))
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        import detector_lab as lab
        from csdetect.evaluation.metrics import threshold_at_fpr

        dev = [r for r in lab.block("block", "a", "dev") + lab.block("ai_block", "a", "dev") if lab.main_ai(r)]
        if not dev:
            raise SystemExit("No Block A dev posts in data/processed/: build the data first (README).")
        self.model = lab.VARIANTS[VARIANT]()
        self.model.fit(None, dev)  # loads both members and standardizes each on these posts
        scores = np.array(self.model.score(dev, None))
        human = np.array([r["provenance"] == "human" for r in dev])
        mono = np.array([r["condition"] == "mono" for r in dev])
        self.t5 = threshold_at_fpr(scores[human & mono], 0.05)
        self.t1 = threshold_at_fpr(scores[human & mono], 0.01)
        self.human_scores = np.sort(scores[human])
        self.a, self.b = platt(logit(scores), (~human).astype(float))
        self.n_dev = {"human": int(human.sum()), "ai": int((~human).sum())}
        self.tok = self.model.models[0].tok
        self.lock = threading.Lock()
        self.pools = load_example_pools(lab)
        self.rng = random.Random()

    def examples(self, n: int) -> list[dict]:
        return draw_examples(self.pools, n, self.rng)

    def probability(self, score: float) -> float:
        return float(1 / (1 + np.exp(-(self.a * logit(score) + self.b))))

    def info(self) -> dict:
        return {"variant": VARIANT, "dev_posts": self.n_dev,
                "thresholds": {"possibly_ai": {"score": self.t5, "probability": self.probability(self.t5)},
                               "likely_ai": {"score": self.t1, "probability": self.probability(self.t1)},
                               "uncertain": {"probability": UNSURE}}}

    def analyze(self, texts: list[str]) -> list[dict]:
        from csdetect.data.candidates import cs_level
        from csdetect.data.normalize import normalize
        from csdetect.data.tokenizer import tokenize

        items = []
        for i, text in enumerate(texts):
            norm = normalize(text[:MAX_CHARS]).strip()
            items.append({"index": i, "text": text, "normalized": norm})
        todo = [it for it in items if it["normalized"]]
        records = [{"id": str(it["index"]), "text": it["normalized"], "tokens": tokenize(it["normalized"]),
                    "pair": "zh-en"} for it in todo]
        with self.lock:
            scores = self.model.score(records, None) if records else []
        for it, rec, score in zip(todo, records, scores):
            n_tokens = len(self.tok(rec["text"])["input_ids"])
            prob = self.probability(score)
            it.update({
                "score": round(float(score), 4),
                "ai_probability": round(prob, 4),
                "verdict": verdict(score, self.t5, self.t1, prob),
                "human_percentile": round(float(np.searchsorted(self.human_scores, score) / len(self.human_scores)), 4),
                "chars": len(rec["text"]),
                "short": len(rec["text"]) < SHORT,
                "truncated": n_tokens > MAX_TOKENS,
                "code_switched": cs_level(rec["tokens"]) >= 1,
            })
        for it in items:
            if not it["normalized"]:
                it["verdict"] = "empty"  # nothing left once links, mentions and emoji are removed
        return items


class Handler(BaseHTTPRequestHandler):
    detector: Detector | None = None

    def _send(self, status: int, body: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, data: dict) -> None:
        self._send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802 (http.server's name)
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif url.path == "/api/info":
            self._json(200, self.detector.info())
        elif url.path == "/api/examples":
            try:
                n = min(max(int(parse_qs(url.query).get("n", ["8"])[0]), 1), 40)
            except ValueError:
                n = 8
            self._json(200, {"examples": self.detector.examples(n)})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/analyze":
            self._json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            self._json(413, {"error": "request too large"})
            return
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            self._json(400, {"error": "not JSON"})
            return
        batch = bool(data.get("batch"))
        texts = split_texts(str(data.get("text") or ""), batch)
        if not texts:
            self._json(400, {"error": "no text"})
            return
        self._json(200, {"batch": batch, "results": self.detector.analyze(texts)})

    def log_message(self, fmt, *args) -> None:  # keep the console quiet; texts are never logged
        pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", default="127.0.0.1", help="address to listen on (default: this computer only)")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)
    print("Loading the detector (both members, and the Block A dev posts for its thresholds) ...", flush=True)
    Handler.detector = Detector()
    print(f"Ready: http://{args.host}:{args.port}", flush=True)
    HTTPServer((args.host, args.port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
