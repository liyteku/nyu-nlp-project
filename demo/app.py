"""A local web demo of our v2 detector (the variant chosen on dev, results/v2/choice.json): paste one
text, or many comments one per line, and see how likely each is to be AI-written, the comments
sorted from most to least likely.

    python demo/app.py                # then open http://127.0.0.1:8000
    python demo/app.py --port 8080

It needs what scripts/v2_lab.py needs: the saved model in models/v2/<variant>/ and the v2 data in
data/processed/v2/ (both outside git), and the dev scores that `v2_lab.py --dev` caches in
results/v2/scores/. A CUDA GPU makes it fast; it also runs on the CPU.

For each text, after the same normalization as the study's data, the page shows:

- AI probability: the detector's score (its logit margin) mapped to a probability by logistic
  (Platt) calibration on the v2 dev texts of the four training platforms, human and AI texts
  weighted equally, as if half of all texts were AI-written; where AI comments are rarer, the
  chance that a flagged comment is AI is lower.
- A verdict from the study's thresholds, set on the human dev texts with the four platforms
  weighted equally: "likely AI" at or above the score that flags 1% of them, "possibly AI" at or
  above the one that flags 5% (the paper's threshold). Below that, "uncertain" while the AI
  probability is still 30% or more (a display band of this demo, not of the paper), and "likely
  human" under 30%.
- Where the score falls among the human dev texts, and notes for short, truncated and
  code-switched texts.

"Try an example" draws real texts at random, two of each kind (human and AI-written, code-switched
and Chinese-only), each from a different source: Weibo posts, r/China_irl comments, Xiaohongshu
notes and Weibo replies by people and by more than twenty models. Before the one v2 test run they
come from the dev split only; after it, also from the test sets: AI texts by Claude and Seed
(families the detector never saw in training), Douban film reviews and student-forum sentences
(a platform and a genre it was never trained on), C-ReD's film reviews, and comments that an LLM
was told to code-switch or to rewrite so that they sound human. They are 40 to 160 characters
long and skip texts with a few political terms, so that a classroom demo stays on everyday
topics; the page shows each one's true source and model beside the verdict. The texts stay on
this computer: they are read from data/, never written into the repository.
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
MAX_TEXTS = 200      # comments per request
MAX_CHARS = 2000     # characters kept of each text
MAX_BODY = 1_000_000  # bytes of a request
SHORT = 15           # characters: the study's posts are at least this long
MAX_TOKENS = 160     # what the detector reads
UNSURE = 0.30        # below the 5% threshold, an AI probability from here up is "uncertain"
EXAMPLE_CHARS = (40, 160)  # example length: none too short to judge, none past what the detector reads
POLITICAL = ("共产党", "中共", "习近平", "政府", "民主", "专制", "独裁", "六四", "台独", "台湾", "香港", "新疆",
             "西藏", "政治", "政权", "抗议", "游行", "选举", "毛泽东", "国安", "党员", "人权", "审查", "维稳", "镇压")
# (source key, readable name); the first key found in a model string wins, so specific names come first
MODEL_NAMES = (("deepseek-v4.1-flash", "DeepSeek-V4.1-Flash"), ("deepseek-flash", "DeepSeek-V4.1-Flash"),
               ("qwen3.8-flash", "Qwen3.8-Flash"), ("glm-5.3-flash", "GLM-5.3-Flash"), ("kimi-k2.5", "Kimi K2.5"),
               ("minimax-m3.1-flash", "MiniMax-M3.1-Flash"), ("hy4-flash", "Hunyuan HY4-Flash"),
               ("gpt-6-luna", "GPT-6 Luna"), ("gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite"),
               ("llama-4-scout", "Llama 4 Scout"), ("mistral-small-2603", "Mistral Small 2603"),
               ("claude-haiku-5.5", "Claude Haiku 5.5"), ("seed-2.0-mini", "Seed 2.0 Mini (Doubao)"),
               ("claude-3.5-haiku", "Claude 3.5 Haiku"), ("doubao-1.5-pro", "Doubao 1.5 Pro"),
               ("qwen3.5-4b", "Qwen3.5-4B"), ("internlm3-8b", "InternLM3-8B"), ("gemma-4-e4b", "Gemma 4 E4B"),
               ("claude-sonnet-4", "Claude Sonnet 4"), ("claude-3-7-sonnet", "Claude 3.7 Sonnet"),
               ("gemini-2.5", "Gemini 2.5"), ("gemini-2.0", "Gemini 2.0"), ("gemini-1.5", "Gemini 1.5"),
               ("deepseek-r1", "DeepSeek-R1"), ("deepseek-v3", "DeepSeek-V3"), ("qwen-2.5", "Qwen2.5"),
               ("qwen-3", "Qwen3"), ("qwen2.5", "Qwen2.5"), ("qwen2", "Qwen2"), ("qwen3", "Qwen3"), ("gpt-", "GPT-"),
               ("glm-", "GLM-"))
# platform -> (kind of a human text, kind of an AI text)
KINDS = {"weibo": ("Weibo post", "Weibo-style post"), "reddit": ("comment on r/China_irl", "Reddit-style comment"),
         "xhs": ("Xiaohongshu note", "Xiaohongshu note"), "lccc": ("Weibo reply", "reply to a Weibo post"),
         "douban": ("Douban film review", "Douban film review"),
         "forum": ("student-forum sentence", "forum-style sentence"),
         "cred": ("film review from the C-ReD benchmark", "film review from the C-ReD benchmark")}
ATTACKS = {"plain": "comment under a post", "cs": "comment told to mix in English",
           "humanize": "comment rewritten to sound human", "humanize_gemma4": "comment rewritten to sound human"}
NEVER_TRAINED = ("douban", "forum", "cred")  # platforms and genres no v2 variant was trained on


def model_name(raw: str) -> str:
    """A readable model name from a record's generator or meta.model."""
    low = (raw or "").lower()
    for key, name in MODEL_NAMES:
        if key in low:
            return name + low.split(key, 1)[1] if key.endswith("-") else name
    return raw or "unknown model"


def draw_examples(pools: dict, n: int, rng: random.Random) -> list[dict]:
    """``n`` examples from ``pools`` ({(provenance, condition): {group: {model: [(text, kind, unseen), ...]}}}):
    one from a random category when n is 1, else n // (number of categories) of every category.
    Within a category a pick takes a group (a source or genre) not yet used if there is one, then a
    model of it, then a text, so that two picks rarely come from the same place or model."""
    cats = sorted(c for c, groups in pools.items() if groups)
    if not cats:
        return []

    def pick(cat, group):
        model = rng.choice(sorted(pools[cat][group]))
        text, kind, unseen = rng.choice(pools[cat][group][model])
        return {"text": text, "provenance": cat[0], "condition": cat[1], "kind": kind, "model": model,
                "unseen": bool(unseen)}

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


def example_condition(text: str, tokens) -> str | None:
    from csdetect.data.candidates import cs_level

    if cs_level(tokens) >= 1:
        return "cs"
    if not any("a" <= ch.lower() <= "z" for ch in text):
        return "mono"
    return None  # Latin letters that are not English words (names, codes): neither kind


def load_example_pools(L, include_test: bool) -> dict:
    """The demo's examples by category, source and model: the dev split, and the test sets once the
    one v2 test run has been done (``include_test``)."""
    from csdetect.data.tokenizer import tokenize

    splits = {"dev", "test"} if include_test else {"dev"}
    pools: dict = {}
    for r in L.load():
        p = L.platform(r)
        if r["split"] not in splits:
            continue
        human = r["provenance"] == "human"
        if p == "attack":
            if r.get("attack_condition") not in ATTACKS:
                continue
            group, kind = "attack-" + r["attack_condition"], ATTACKS[r["attack_condition"]]
        elif p == "cred":
            if r["meta"].get("domain") != "film review":
                continue
            group, kind = p, KINDS[p][0 if human else 1]
        elif p in KINDS:
            if p == "forum" and r.get("version") == "translation":
                continue  # translations of people's sentences, not written as they stand
            group, kind = p, KINDS[p][0 if human else 1]
        else:
            continue
        if p in NEVER_TRAINED:
            kind += " (never trained on)"
        text = " ".join(r["text"].split())
        if not EXAMPLE_CHARS[0] <= len(text) <= EXAMPLE_CHARS[1] or any(w in text for w in POLITICAL):
            continue
        condition = example_condition(text, r.get("tokens") or tokenize(text))
        if condition is None:
            continue
        meta = r.get("meta") or {}
        model = "" if human else model_name(meta.get("model") or meta.get("generator") or r.get("generator") or "")
        unseen = not human and L.family(r) in L.HELD_OUT
        (pools.setdefault((r["provenance"], condition), {}).setdefault(group, {}).setdefault(model, [])
         .append((text, kind, unseen)))
    return pools


def split_texts(text: str, batch: bool) -> list[str]:
    """The texts to score: the whole input, or one comment per non-empty line."""
    if batch:
        return [line.strip() for line in text.splitlines() if line.strip()][:MAX_TEXTS]
    text = text.strip()
    return [text] if text else []


def platt(z, y, weights=None, iters: int = 100) -> tuple[float, float]:
    """Logistic calibration, P(AI) = 1 / (1 + exp(-(a*z + b))), fitted by Newton's method on
    standardized scores, from zero and with step halving, so that it converges for scores of any
    scale (the v2 margins run from about -8 to 11); a tiny ridge keeps perfectly separated data
    finite. ``weights`` per text (for example to weight the classes equally)."""
    z, y = np.asarray(z, dtype=float), np.asarray(y, dtype=float)
    s = np.ones_like(z) if weights is None else np.asarray(weights, dtype=float)
    mu, sd = float(z.mean()), float(z.std()) or 1.0
    x = np.stack([(z - mu) / sd, np.ones_like(z)], axis=1)
    ridge = 1e-3 * np.eye(2)

    def loss(w):
        eta = x @ w
        return float(s @ (np.logaddexp(0.0, eta) - y * eta) + 0.5 * w @ ridge @ w)

    w = np.zeros(2)
    current = loss(w)
    for _ in range(iters):
        p = 0.5 * (1 + np.tanh(0.5 * (x @ w)))  # the logistic function, without overflow
        grad = x.T @ (s * (p - y)) + ridge @ w
        hess = x.T @ (x * (s * p * (1 - p))[:, None]) + ridge
        step = np.linalg.solve(hess, grad)
        t = 1.0
        while loss(w - t * step) > current and t > 1e-8:
            t /= 2
        w = w - t * step
        current = loss(w)
        if np.abs(t * step).max() < 1e-10:
            break
    return float(w[0] / sd), float(w[1] - w[0] * mu / sd)


def verdict(score: float, t5: float, t1: float, probability: float) -> str:
    """'ai' at or above the 1% threshold, 'maybe' at or above the 5% one; below it 'unsure' while
    the AI probability is at least UNSURE, else 'human'."""
    if score >= t1:
        return "ai"
    if score >= t5:
        return "maybe"
    return "unsure" if probability >= UNSURE else "human"


class Detector:
    """The chosen v2 detector, its two thresholds and its calibration, all from the v2 dev split."""

    def __init__(self) -> None:
        sys.path.insert(0, str(REPO_ROOT))
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        import v2_lab as L

        choice = L.RESULTS / "choice.json"
        if not choice.exists():
            raise SystemExit("No v2 detector chosen yet: train the variants and run scripts/v2_lab.py --dev (README).")
        self.variant = json.loads(choice.read_text(encoding="utf-8"))["chosen"]
        dev = [r for r in L.load("dev") if L.platform(r) in L.IN_DOMAIN]
        s = L.scores(self.variant, "dev", dev)  # cached by v2_lab.py --dev
        ok = ~np.isnan(s)
        human = np.array([L.is_human(r) for r in dev])
        platform = np.array([L.platform(r) for r in dev])
        by_platform = {p: s[ok & human & (platform == p)] for p in L.IN_DOMAIN}
        self.t5 = L.balanced_threshold(by_platform, 0.05)
        self.t1 = L.balanced_threshold(by_platform, 0.01)
        self.human_scores = np.sort(s[ok & human])
        n_h, n_a = int((ok & human).sum()), int((ok & ~human).sum())
        weights = np.where(human, (n_h + n_a) / (2 * n_h), (n_h + n_a) / (2 * n_a))
        self.a, self.b = platt(s[ok], (~human[ok]).astype(float), weights[ok])
        self.n_dev = {"human": n_h, "ai": n_a}
        self.score_texts = L.finetuned_scorer(L.MODELS / self.variant)
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(str(L.MODELS / self.variant))
        self.lock = threading.Lock()
        tested = (L.RESULTS / "test.json").exists()
        self.pools = load_example_pools(L, include_test=tested)
        self.results = self._results(L, tested)
        self.rng = random.Random()

    def _results(self, L, tested: bool) -> dict:
        dev = json.loads((L.RESULTS / f"dev_{self.variant}.json").read_text(encoding="utf-8"))
        out = {"dev_mean_family_auroc": dev["mean_family_auroc"], "dev_auroc_by_platform": dev["auroc_by_platform"]}
        if tested:
            t = json.loads((L.RESULTS / "test.json").read_text(encoding="utf-8"))["detectors"][self.variant]
            forum = [x for x in (t["forum"].get("auroc_cs"), t["forum"].get("auroc_mono")) if x is not None]
            out.update({"test_auroc": t["in_domain"]["auroc"], "test_auroc_held_out": t["in_domain"].get("auroc_held_out"),
                        "test_douban_auroc": t["douban"]["auroc"], "test_cred_auroc": t["cred"]["auroc"],
                        "test_forum_auroc": [min(forum), max(forum)] if forum else None})
        return out

    def examples(self, n: int) -> list[dict]:
        return draw_examples(self.pools, n, self.rng)

    def probability(self, score: float) -> float:
        return float(1 / (1 + np.exp(-(self.a * score + self.b))))

    def info(self) -> dict:
        return {"variant": self.variant, "dev_texts": self.n_dev, "results": self.results,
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
        with self.lock:
            scores = self.score_texts([it["normalized"] for it in todo]) if todo else []
        for it, score in zip(todo, scores):
            norm = it["normalized"]
            n_tokens = len(self.tok(norm)["input_ids"])
            prob = self.probability(score)
            it.update({
                "score": round(float(score), 4),
                "ai_probability": round(prob, 4),
                "verdict": verdict(score, self.t5, self.t1, prob),
                "human_percentile": round(float(np.searchsorted(self.human_scores, score) / len(self.human_scores)), 4),
                "chars": len(norm),
                "short": len(norm) < SHORT,
                "truncated": n_tokens > MAX_TOKENS,
                "code_switched": cs_level(tokenize(norm)) >= 1,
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
    print("Loading the v2 detector, its dev thresholds and the examples ...", flush=True)
    Handler.detector = Detector()
    print(f"Ready: http://{args.host}:{args.port}", flush=True)
    HTTPServer((args.host, args.port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
