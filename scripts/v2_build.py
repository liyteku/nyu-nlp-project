"""v2 data (docs/v2_plan.md): every text we hold, in groups, split 60/20/20, and the plan of the
new AI texts to request through OpenRouter.

A group is one human post (or RedNote note) and every AI text written from it, or one RedNote AI
note. Groups are split within each platform and stratum (the human text's condition, or the AI
note's model family): a fifth goes to test, drawn only from groups that no earlier run ever
evaluated (the training splits and pools of runs 1 and 2), and the rest is split 3 to 1 into
train and dev. Texts that earlier runs evaluated therefore only ever train or tune v2.

In-domain platforms (train/dev/test): weibo (Block A and the simplifyweibo pool), reddit (Block A),
xhs (RedNote-Vibe; its Claude notes are left out, Claude being a held-out family) and lccc (Weibo
replies, Chinese-only on both sides). Test only: douban (the review pool of run 2, never
evaluated; the Douban halves that run 2 evaluated are left out), forum (Block B) and attack (Q4's
comments and the humanized rewrites). C-ReD is sampled by scripts/v2_cred.py.

    python scripts/v2_build.py                 # writes data/processed/v2/{records,plan}.jsonl and summary.json
    python scripts/v2_build.py --supplement    # + plan_supplement.jsonl (training-only DeepSeek texts)
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from csdetect.data.candidates import english_word_indices  # noqa: E402
from csdetect.data.tokenizer import tokenize  # noqa: E402
from csdetect.io import read_jsonl, write_jsonl  # noqa: E402

CONFIG = json.loads((REPO_ROOT / "configs" / "v2.json").read_text(encoding="utf-8"))
P = REPO_ROOT / "data" / "processed"
X = P / "extra"
RUN1 = REPO_ROOT / "data" / "archive" / "run1_local" / "processed"
OUT = P / "v2"
IN_DOMAIN = ("weibo", "reddit", "xhs", "lccc")
TEST_ONLY = ("douban", "forum", "attack")


def rows(path: Path, keep=lambda r: True) -> list[dict]:
    return [r for r in read_jsonl(path) if keep(r)] if path.exists() else []


def family(r: dict) -> str:
    meta = r.get("meta") or {}
    return (meta.get("model_family") or meta.get("family") or meta.get("model") or r.get("generator") or "").lower()


def tag(r: dict, platform: str, group: str, evaluated: bool, pool: str) -> dict:
    """A copy of ``r`` with its v2 bookkeeping in meta; ``split`` is set later."""
    r = dict(r)
    meta = dict(r.get("meta") or {})
    meta.update({"v2_platform": platform, "v2_group": group, "v1_split": r.get("split"),
                 "v1_evaluated": evaluated, "v2_pool": pool})
    r["meta"] = meta
    return r


def load_records() -> list[dict]:
    out = []
    seen = set()

    def add(record):
        key = (record["id"], record["text"])
        if key not in seen:
            seen.add(key)
            out.append(record)

    platform_of = {"weibo_senti_100k": "weibo", "reddit_china_irl": "reddit"}
    # Block A: human posts, run 2's DeepSeek texts (and the held-out Gemma texts kept from run 1),
    # and run 1's Qwen3.5-4B and InternLM3-8B texts of the same groups.
    for s in ("train", "dev", "test"):
        evaluated = s != "train"
        for r in rows(P / f"block_a_{s}.jsonl") + rows(P / f"ai_block_a_{s}.jsonl") + \
                rows(RUN1 / f"ai_block_a_{s}.jsonl", lambda r: r.get("version") == "topic"):
            add(tag(r, platform_of[r["source"]], "A:" + r["group_id"], evaluated, "block_a"))
    # The simplifyweibo pool (training only in run 2): human posts with DeepSeek posts.
    for r in rows(X / "block_a_extra.jsonl") + rows(X / "ai_block_a_extra.jsonl"):
        add(tag(r, "weibo", "X:" + r["group_id"], False, "extra"))
    # More human code-switched Weibo posts, without AI partners: training only (English on the
    # human side, beside the AI side's English).
    for r in rows(X / "human_cs_rest.jsonl"):
        add(tag(r, "weibo", "H:" + r["group_id"], False, "human_cs"))
    # LCCC: human Chinese-only replies; run 2's DeepSeek plain replies to the same posts.
    for r in rows(X / "comments_train.jsonl", lambda r: r["provenance"] == "human"
                  or (r.get("meta") or {}).get("step") == "comment_plain"):
        add(tag(r, "lccc", "L:" + r["group_id"], False, "lccc_pool"))
    for name in ("lccc_comments.jsonl", "lccc_comments_test.jsonl"):
        for r in rows(X / name):
            add(tag(r, "lccc", "L:" + r["group_id"], True, "lccc_checks"))
    # RedNote-Vibe: human chunks grouped by note; AI chunks by AI note, without Claude's.
    for r in rows(X / "rednote_human.jsonl"):
        add(tag(r, "xhs", "R:" + r["meta"]["note"], r["split"] != "train", "rednote"))
    for r in rows(X / "rednote_ai.jsonl", lambda r: family(r) != "anthropic"):
        add(tag(r, "xhs", "RA:" + r["group_id"], r["split"] != "train", "rednote"))
    # Test only. Douban: the review pool (never evaluated). Forum: Block B. Attack: Q4's comments
    # and the rewrites.
    for r in rows(X / "reviews_train.jsonl"):
        add(tag(r, "douban", "D:" + r["group_id"], False, "reviews"))
    for s in ("dev", "test"):
        for r in rows(P / f"block_b_{s}.jsonl") + rows(P / f"ai_block_b_{s}.jsonl"):
            add(tag(r, "forum", "B:" + r["group_id"], True, "block_b"))
    for path in (P / "attack" / "ai_attack_main.jsonl", X / "attack_humanize.jsonl", X / "attack_humanize_gemma4.jsonl"):
        for r in rows(path):
            add(tag(r, "attack", "Q:" + r["group_id"], True, path.stem))
    return out


def stratum(group_records: list[dict]) -> str:
    human = [r for r in group_records if r["provenance"] == "human"]
    if human:
        return human[0]["condition"]
    return "ai-" + family(group_records[0])


def assign_splits(records: list[dict], rng: random.Random) -> dict[str, str]:
    groups = defaultdict(list)
    for r in records:
        groups[r["meta"]["v2_group"]].append(r)
    split = {}
    cells = defaultdict(list)
    for g, rs in groups.items():
        platform = rs[0]["meta"]["v2_platform"]
        if platform in TEST_ONLY:
            split[g] = "test"
        elif rs[0]["meta"]["v2_pool"] == "human_cs":
            split[g] = "train"
        else:
            cells[(platform, stratum(rs))].append(g)
    for cell in sorted(cells):
        gs = sorted(cells[cell])
        fresh = [g for g in gs if not any(r["meta"]["v1_evaluated"] for r in groups[g])]
        n_test = min(round(CONFIG["split"]["test"] * len(gs)), len(fresh))
        test = set(rng.sample(fresh, n_test))
        rest = [g for g in gs if g not in test]
        rng.shuffle(rest)
        n_dev = round(len(rest) * CONFIG["split"]["dev"] / (CONFIG["split"]["train"] + CONFIG["split"]["dev"]))
        for i, g in enumerate(rest):
            split[g] = "dev" if i < n_dev else "train"
        for g in test:
            split[g] = "test"
    return split


def n_english(text: str) -> int:
    return len(english_word_indices(tokenize(text)))


def plan(records: list[dict], split: dict[str, str], rng: random.Random) -> list[dict]:
    """New AI texts: for sampled human-anchored groups of each platform, ``models_per_group``
    different models, balanced over the models; held-out models only for test groups."""
    gen = CONFIG["generation"]
    models = CONFIG["models"]
    train_models = sorted(m for m, c in models.items() if c["role"] == "train")
    all_models = sorted(models)
    topic_of = {}  # group -> a description written by DeepSeek in run 2 (meta.topic)
    for r in records:
        t = (r.get("meta") or {}).get("topic")
        if r["provenance"] == "ai" and t:
            topic_of.setdefault(r["meta"]["v2_group"], t)
    human_of = defaultdict(list)
    for r in records:
        if r["provenance"] == "human" and r["meta"]["v2_pool"] not in ("human_cs",):
            human_of[r["meta"]["v2_group"]].append(r)
    items = []
    for platform, n_groups in gen["groups"].items():
        candidates = defaultdict(list)  # (split, condition) -> groups
        for g, hs in human_of.items():
            h = hs[0]
            if h["meta"]["v2_platform"] != platform:
                continue
            if platform == "xhs" and len(h["text"]) > 200:
                continue
            candidates[(split[g], h["condition"])].append(g)
        total = sum(len(v) for v in candidates.values())
        for (s, cond), gs in sorted(candidates.items()):
            k = min(len(gs), round(n_groups * len(gs) / total)) if total else 0
            chosen = rng.sample(sorted(gs), k)
            pool = all_models if s == "test" else train_models
            per = gen["models_per_group"][platform]
            order = []  # a shuffled queue of the models, refilled when empty: balanced counts
            for g in chosen:
                picks = []
                while len(picks) < per:
                    if not order:
                        order = rng.sample(pool, len(pool))
                    m = order.pop()
                    if m in picks:  # the same model twice for one group: try it on the next group
                        order.insert(0, m)
                        continue
                    picks.append(m)
                h = human_of[g][0]
                kind = {"lccc": "reply", "douban": "review"}.get(platform, "post")
                for m in picks:
                    items.append({
                        "plan_id": f"{g}|{m}", "group": g, "platform": platform, "split": s, "condition": cond,
                        "kind": kind, "model": m, "human_id": h["id"], "human_text": h["text"],
                        "target_chars": len(h["text"]), "n_english": n_english(h["text"]) if cond == "cs" else 0,
                        "source": h["source"], "topic": topic_of.get(g), "post": h.get("post"),
                        "movie": (h.get("meta") or {}).get("movie"),
                    })
    return items


def supplement(records: list[dict], items: list[dict], rng: random.Random) -> list[dict]:
    """Training-only DeepSeek texts (configs/v2.json "supplement"): for sampled training groups of
    each listed platform that the plan does not use and that hold no DeepSeek text yet."""
    sup = CONFIG["supplement"]
    used = {i["group"] for i in items}
    has_deepseek = {r["meta"]["v2_group"] for r in records if r["provenance"] == "ai" and "deepseek" in family(r)}
    topic_of, human_of = {}, defaultdict(list)
    for r in records:
        g = r["meta"]["v2_group"]
        if r["provenance"] == "ai" and (r.get("meta") or {}).get("topic"):
            topic_of.setdefault(g, r["meta"]["topic"])
        if r["provenance"] == "human" and r["meta"]["v2_pool"] != "human_cs":
            human_of[g].append(r)
    m = sup["model"]

    def item(g, model=m):
        h = human_of[g][0]
        cond = h["condition"]
        return {"plan_id": f"{g}|{model}|supplement", "group": g, "platform": h["meta"]["v2_platform"],
                "split": h["split"], "condition": cond,
                "kind": {"lccc": "reply", "douban": "review"}.get(h["meta"]["v2_platform"], "post"), "model": model,
                "human_id": h["id"], "human_text": h["text"], "target_chars": len(h["text"]),
                "n_english": n_english(h["text"]) if cond == "cs" else 0, "source": h["source"],
                "topic": topic_of.get(g), "post": h.get("post"), "movie": (h.get("meta") or {}).get("movie"),
                "supplement": True}

    def candidates(platform, extra=lambda h: True, skip=()):
        return sorted(g for g, hs in human_of.items() if hs[0]["meta"]["v2_platform"] == platform
                      and hs[0]["split"] == sup["split"] and g not in skip and g not in has_deepseek
                      and not (platform == "xhs" and len(hs[0]["text"]) > 200) and extra(hs[0]))

    out = []
    for platform, n_groups in sorted(sup["groups"].items()):
        free = candidates(platform, skip=used)
        out += [item(g) for g in rng.sample(free, min(n_groups, len(free)))]
    # Code-switched groups are few on some platforms: every code-switched training group that still
    # has no DeepSeek text gets one, the plan's groups included.
    taken = {i["group"] for i in items if i["model"] == m} | {i["group"] for i in out}
    for platform, n_groups in sorted(sup.get("cs_groups", {}).items()):
        free = candidates(platform, lambda h: h["condition"] == "cs", skip=taken)
        out += [item(g) for g in rng.sample(free, min(n_groups, len(free)))]
    # More groups where the checks reject many replies (LCCC's short replies), the plan's included.
    taken = {i["group"] for i in items if i["model"] == m} | {i["group"] for i in out}
    for platform, n_groups in sorted(sup.get("more_groups", {}).items()):
        free = candidates(platform, skip=taken)
        out += [item(g) for g in rng.sample(free, min(n_groups, len(free)))]
    # And more texts by the other training models there, two different models per group, the
    # models in a balanced queue as in the plan.
    others = sorted(k for k, c in CONFIG["models"].items() if c["role"] == "train" and k != m)
    for platform, n_groups in sorted(sup.get("more_models", {}).items()):
        free = sorted(g for g, hs in human_of.items() if hs[0]["meta"]["v2_platform"] == platform
                      and hs[0]["split"] == sup["split"] and g not in used)
        order = []
        for g in rng.sample(free, min(n_groups, len(free))):
            picks = []
            while len(picks) < 2:
                if not order:
                    order = rng.sample(others, len(others))
                x = order.pop()
                if x in picks:
                    order.insert(0, x)
                    continue
                picks.append(x)
            out += [item(g, x) for x in picks]
    return out


def main(argv=None) -> int:
    if "--supplement" in (argv if argv is not None else sys.argv[1:]):
        records = read_jsonl(OUT / "records.jsonl")
        items = supplement(records, read_jsonl(OUT / "plan.jsonl"), random.Random(CONFIG["supplement"]["seed"]))
        write_jsonl(items, OUT / "plan_supplement.jsonl")
        print("supplement:", dict(Counter(f"{i['platform']}/{i['split']}/{i['model']}" for i in items)),
              "needs description:", sum(1 for i in items if i["kind"] == "post" and not i["topic"]))
        return 0
    rng = random.Random(CONFIG["split"]["seed"])
    records = load_records()
    split = assign_splits(records, rng)
    for r in records:
        r["split"] = split[r["meta"]["v2_group"]]
    items = plan(records, split, random.Random(CONFIG["generation"]["seed"]))
    OUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(records, OUT / "records.jsonl")
    write_jsonl(items, OUT / "plan.jsonl")
    evaluated = defaultdict(bool)
    platform_of = {}
    for r in records:
        evaluated[r["meta"]["v2_group"]] |= r["meta"]["v1_evaluated"]
        platform_of[r["meta"]["v2_group"]] = r["meta"]["v2_platform"]
    summary = {
        "records": Counter(f"{r['meta']['v2_platform']}/{r['split']}/{r['provenance']}" for r in records),
        "groups": Counter(f"{r['meta']['v2_platform']}/{split[r['meta']['v2_group']]}" for r in
                          {r["meta"]["v2_group"]: r for r in records}.values()),
        # must be 0: in-domain test groups come only from groups no earlier run evaluated
        "in_domain_test_groups_evaluated_before": sum(
            1 for g, s in split.items() if s == "test" and evaluated[g] and platform_of[g] in IN_DOMAIN),
        "plan": Counter(f"{i['platform']}/{i['split']}/{i['model']}" for i in items),
        "plan_total": len(items),
        "plan_needs_description": sum(1 for i in items if i["kind"] == "post" and not i["topic"]),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps({k: (dict(sorted(v.items())) if isinstance(v, Counter) else v) for k, v in summary.items()
                      if k != "plan"}, ensure_ascii=False, indent=1))
    by_model = Counter(i["model"] for i in items)
    print("plan by model:", dict(sorted(by_model.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
