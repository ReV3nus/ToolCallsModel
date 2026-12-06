"""Rank and filter each request's candidate tools (Extension 1: inference-time filtering).

For every request the ranker scores the supplied candidate tools against the
request text, orders them, and can keep only the most relevant ones. The
filtered splits have the same JSONL format as data/xlam_full_v1, so the
unchanged SFT generator (strong_baseline.py predict) can run on them through
a config that points `data_dir` at the filtered directory.

Rankers (lexical, no training; IDF statistics come from training tools only):
  original / random  reference orderings (dataset order; seeded shuffle).
  overlap  IDF-weighted word overlap between request and tool text
           (the tool-scoring rule of simple-baseline.py).
  bm25     Okapi BM25 over tool text (name, description, parameter names and
           parameter descriptions).
  clause   BM25 per request clause; a tool's score is its best clause score
           normalized by that clause's top score, so the best tool for every
           sub-request ranks near the top (helps multi-call requests).

Filters (which ranked tools are passed on):
  all              keep every candidate (no filtering; reference setting)
  topk:K           keep the K highest-ranked tools
  rel:T            keep tools scoring at least T * (top score); always keep >= 1
  safe:T           rel:T, but keep every tool when some clause of the request
                   matches no tool at all (the ranker has no evidence there)

The ranker reads only `query` and `tools`. Gold `answers` are used only by the
evaluation code to compute ranking metrics and are never passed to a ranker.

Commands (run from the repository root; Python standard library only):
  python rank_tools.py evaluate --split dev
  python rank_tools.py sweep --split dev
  python rank_tools.py filter --split dev test --ranker clause --keep safe:0.1 \
      --output data/filtered/clause_safe0.1
  Add --add-random 24 to any command to first crowd every request with 24
  random training tools (the stress test from the M3 experiments).
"""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
import importlib.util
import json
import math
from pathlib import Path
import random
import shutil

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "xlam_full_v1"

# Reuse the simple baseline's tokenizer and clause splitter so both systems
# read text the same way. (Its filename has a hyphen, so load it by path.)
_spec = importlib.util.spec_from_file_location("simple_baseline", ROOT / "simple-baseline.py")
sb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sb)
from score import strict_json  # noqa: E402  (exact JSON parsing shared with the scorer)


# --------------------------------------------------------------------------
# Tool text
# --------------------------------------------------------------------------


def tool_words(tool, param_descriptions=True):
    """Token list (with repeats) describing a tool. Name and parameter names
    are repeated twice because they are short and highly specific."""
    params = tool.get("parameters") or {}
    if isinstance(params, dict) and params.get("type") == "object" and isinstance(params.get("properties"), dict):
        params = params["properties"]  # tolerate JSON-schema style definitions
    words = sb.tokens(tool["name"]) * 2 + sb.tokens(tool.get("description", ""))
    for name, spec in params.items() if isinstance(params, dict) else []:
        words += sb.tokens(name) * 2
        if param_descriptions and isinstance(spec, dict):
            words += sb.tokens(str(spec.get("description", "")))
    return words


def read_jsonl(path):
    """Parse exactly as score.py and strong_baseline.py do: decimals stay Decimal,
    so numeric literals such as 3e9 or 1.50 are written back unchanged."""
    with open(path, encoding="utf-8") as stream:
        return [strict_json(line) for line in stream if line.strip()]


def json_text(value):
    """Compact JSON without rounding decimals through floats (same rule as
    strong_baseline.json_text)."""
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("Non-finite decimal")
        return str(value)
    if isinstance(value, dict):
        return "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + json_text(v) for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ",".join(map(json_text, value)) + "]"
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


# --------------------------------------------------------------------------
# Rankers
# --------------------------------------------------------------------------


class Ranker:
    """Lexical tool ranker. Statistics are fitted on the training tool inventory."""

    def __init__(self, train_rows, kind="clause", k1=1.2, b=0.75):
        self.kind, self.k1, self.b = kind, k1, b
        self.overlap_idf = sb.IDF(train_rows)  # used by the `overlap` ranker
        seen, df, lengths = set(), Counter(), []
        for row in train_rows:
            for tool in row["tools"]:
                key = json.dumps(tool, sort_keys=True)
                if key in seen:
                    continue
                seen.add(key)
                words = tool_words(tool)
                df.update(set(words))
                lengths.append(len(words))
        self.n, self.df = len(seen), df
        self.avgdl = sum(lengths) / len(lengths)

    def idf(self, word):
        # BM25 IDF with +1 inside the log so it is never negative.
        n_t = self.df[word]
        return math.log(1 + (self.n - n_t + 0.5) / (n_t + 0.5))

    def bm25(self, query_words, tool_counts, length):
        score = 0.0
        for w in set(query_words):
            tf = tool_counts.get(w, 0)
            if tf:
                norm = tf + self.k1 * (1 - self.b + self.b * length / self.avgdl)
                score += self.idf(w) * tf * (self.k1 + 1) / norm
        return score

    def scores(self, query, tools):
        """One relevance score per candidate tool (higher = more relevant)."""
        if self.kind == "original":  # reference: keep the dataset's order
            return [-i for i in range(len(tools))]
        if self.kind == "random":  # reference: seeded shuffle, same for every run
            rng = random.Random(f"5300:{query}")
            return [rng.random() for _ in tools]
        if self.kind == "overlap":
            words = sb.tokens(query)
            return [sb.score_tool(words, t, self.overlap_idf) for t in tools]
        docs = []
        for t in tools:
            words = tool_words(t)
            docs.append((Counter(words), len(words)))
        whole = [self.bm25(sb.tokens(query), c, n) for c, n in docs]
        if self.kind == "bm25":
            return whole
        # clause: best normalized score over clauses, plus a small share of the
        # whole-request score to break ties between tools that win no clause.
        best = [0.0] * len(tools)
        for part in sb.clauses(query):
            s = [self.bm25(sb.tokens(part), c, n) for c, n in docs]
            top = max(s)
            if top > 0:
                best = [max(x, y / top) for x, y in zip(best, s)]
        top_whole = max(whole) or 1.0
        return [x + 0.1 * w / top_whole for x, w in zip(best, whole)]

    def rank(self, query, tools):
        """Candidate indices, best first. Ties keep the original candidate order."""
        s = self.scores(query, tools)
        order = sorted(range(len(tools)), key=lambda i: (-s[i], i))
        return order, s

    def unmatched_clause(self, query, tools):
        """True if some clause of the request shares no word with any tool,
        i.e. the ranker has no evidence for what that part of the request needs."""
        docs = [set(tool_words(t)) for t in tools]
        for part in sb.clauses(query) or [query]:
            words = set(sb.tokens(part))
            if words and not any(words & d for d in docs):
                return True
        return False


# --------------------------------------------------------------------------
# Filtering policies
# --------------------------------------------------------------------------


def parse_keep(spec):
    if spec == "all":
        return ("all", None)
    kind, _, value = spec.partition(":")
    if kind == "topk":
        return ("topk", int(value))
    if kind in ("rel", "safe"):
        return (kind, float(value))
    raise argparse.ArgumentTypeError("keep must be all, topk:K, rel:T or safe:T")


def select(order, scores, keep, unmatched=False):
    """Indices of the tools to keep, in ranked order. `unmatched` comes from
    Ranker.unmatched_clause and only matters for the `safe` policy."""
    kind, value = keep
    if kind == "all" or (kind == "safe" and unmatched):
        return list(order)
    if kind == "topk":
        return list(order[:value])
    top = scores[order[0]]
    kept = [i for i in order if top > 0 and scores[i] >= value * top]
    return kept or [order[0]]


# --------------------------------------------------------------------------
# Evaluation (the only place gold answers are read)
# --------------------------------------------------------------------------

K_VALUES = (1, 2, 3, 5, 8, 10)


def required_names(row):
    return {call["name"] for call in row["answers"]}


def first_ranks(order, tools, names):
    """1-based rank at which each required tool name first appears."""
    ranks = {}
    for position, i in enumerate(order, 1):
        ranks.setdefault(tools[i]["name"], position)
    return {n: ranks.get(n) for n in names}


def tool_chars(tools):
    return len(json_text(tools))


def evaluate(rows, ranker, keeps=()):
    """Ranking metrics over all requests, plus filter metrics for each policy."""
    req = Counter()
    rec_hits, comp_hits = Counter(), Counter()
    rr, ndcg = 0.0, 0.0
    filt = {k: Counter() for k in keeps}
    for row in rows:
        tools = row["tools"]
        order, scores = ranker.rank(row["query"], tools)  # answers not passed
        unmatched = ranker.unmatched_clause(row["query"], tools)
        names = required_names(row)
        ranks = first_ranks(order, tools, names)
        req["requests"] += 1
        req["required"] += len(names)
        for k in K_VALUES:
            hits = sum(r is not None and r <= k for r in ranks.values())
            rec_hits[k] += hits
            comp_hits[k] += hits == len(names)
        rr += 1 / min(ranks.values())
        dcg = sum(1 / math.log2(r + 1) for r in ranks.values())
        ideal = sum(1 / math.log2(r + 1) for r in range(1, len(names) + 1))
        ndcg += dcg / ideal
        for keep in keeps:
            kept = select(order, scores, keep, unmatched)
            kept_names = {tools[i]["name"] for i in kept}
            f = filt[keep]
            f["complete"] += names <= kept_names
            f["required_kept"] += len(names & kept_names)
            f["tools_before"] += len(tools)
            f["tools_after"] += len(kept)
            f["chars_before"] += tool_chars(tools)
            f["chars_after"] += tool_chars([tools[i] for i in sorted(kept)])
    n = req["requests"]
    result = {
        "requests": n,
        "required_tools": req["required"],
        "recall_at_k": {k: rec_hits[k] / req["required"] for k in K_VALUES},
        "completeness_at_k": {k: comp_hits[k] / n for k in K_VALUES},
        "mrr": rr / n,
        "ndcg": ndcg / n,
        "filters": {},
    }
    for keep, f in filt.items():
        result["filters"][format_keep(keep)] = {
            "completeness": f["complete"] / n,
            "required_tool_recall": f["required_kept"] / req["required"],
            "retrieval_misses": n - f["complete"],
            "mean_tools_before": f["tools_before"] / n,
            "mean_tools_after": f["tools_after"] / n,
            "tools_removed": 1 - f["tools_after"] / f["tools_before"],
            "tool_chars_removed": 1 - f["chars_after"] / f["chars_before"],
        }
    return result


def format_keep(keep):
    kind, value = keep
    return "all" if kind == "all" else f"{kind}:{value:g}"


def tool_inventory(train_path):
    """Distinct training tool definitions, parsed exactly (decimals kept)."""
    seen, inventory = set(), []
    for row in read_jsonl(train_path):
        for tool in row["tools"]:
            key = json_text(tool)
            if key not in seen:
                seen.add(key)
                inventory.append(tool)
    return inventory


def add_random_tools(rows, inventory, n, seed=5300):
    """Crowded-pool stress test: insert n random *training* tools into each
    request's candidate list at random positions. Tools whose name is already a
    candidate are skipped, so the reference tools stay the only exact-name
    matches. Seeded per request ID, so every run builds the same pools."""
    if n <= 0:
        return rows
    out = []
    for row in rows:
        rng = random.Random(f"{seed}:{row['id']}")
        names = {t["name"] for t in row["tools"]}
        tools = list(row["tools"])
        added = 0
        while added < n:
            tool = inventory[rng.randrange(len(inventory))]
            if tool["name"] in names:
                continue
            names.add(tool["name"])
            tools.insert(rng.randrange(len(tools) + 1), tool)
            added += 1
        out.append({**row, "tools": tools})
    return out


def subsets(rows):
    """All requests, and the requests where ranking can matter (2+ candidates)."""
    return {"all": rows, "multi_candidate": [r for r in rows if len(r["tools"]) > 1]}


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------


DEFAULT_KEEPS = ["all", "topk:1", "topk:2", "topk:3", "rel:0.1", "rel:0.3", "safe:0.1", "safe:0.3", "safe:0.5"]


def print_table(name, res):
    print(f"\n[{name}] requests={res['requests']}  MRR={res['mrr']:.4f}  nDCG={res['ndcg']:.4f}")
    print("  k:            " + "  ".join(f"{k:>6}" for k in K_VALUES))
    print("  Recall@k      " + "  ".join(f"{res['recall_at_k'][k]:6.4f}" for k in K_VALUES))
    print("  Complete@k    " + "  ".join(f"{res['completeness_at_k'][k]:6.4f}" for k in K_VALUES))
    if res["filters"]:
        print(f"  {'filter':<10} {'complete':>9} {'misses':>7} {'tools/req':>12} {'removed':>8} {'chars-':>7}")
        for keep, f in res["filters"].items():
            print(f"  {keep:<10} {f['completeness']:9.4f} {f['retrieval_misses']:7d} "
                  f"{f['mean_tools_before']:5.2f}->{f['mean_tools_after']:5.2f} {f['tools_removed']:8.1%} {f['tool_chars_removed']:7.1%}")


def load_split(args, split):
    rows = read_jsonl(args.data / f"{split}.jsonl")
    if args.add_random:
        rows = add_random_tools(rows, tool_inventory(args.data / "train.jsonl"), args.add_random, args.seed)
    return rows


def cmd_evaluate(args, ranker):
    report = {"ranker": args.ranker, "split": args.split[0], "added_random_tools": args.add_random, "results": {}}
    rows = load_split(args, args.split[0])
    keeps = [parse_keep(k) for k in args.keep]
    for name, subset in subsets(rows).items():
        res = evaluate(subset, ranker, keeps)
        report["results"][name] = res
        print_table(f"{args.ranker} / {args.split[0]} / {name}", res)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def cmd_sweep(args, train_rows):
    """Compare rankers on one split (use dev for choices)."""
    rows = load_split(args, args.split[0])
    multi = subsets(rows)["multi_candidate"]
    print(f"{'ranker':<8} {'MRR':>7} {'nDCG':>7} {'R@1':>7} {'C@2':>7} {'C@3':>7} {'C@5':>7} {'C@8':>7}   (multi-candidate {args.split[0]}, +{args.add_random} random tools)")
    for kind in ("original", "random", "overlap", "bm25", "clause"):
        res = evaluate(multi, Ranker(train_rows, kind))
        c = res["completeness_at_k"]
        print(f"{kind:<8} {res['mrr']:7.4f} {res['ndcg']:7.4f} {res['recall_at_k'][1]:7.4f} {c[2]:7.4f} {c[3]:7.4f} {c[5]:7.4f} {c[8]:7.4f}")


def cmd_filter(args, ranker):
    """Write filtered splits that strong_baseline.py can read unchanged."""
    keep = parse_keep(args.keep[0])
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    summary = {"ranker": args.ranker, "keep": format_keep(keep), "source": str(args.data),
               "added_random_tools": args.add_random, "seed": args.seed, "splits": {}}
    for split in args.split:
        rows = load_split(args, split)
        with (out / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                order, scores = ranker.rank(row["query"], row["tools"])
                unmatched = ranker.unmatched_clause(row["query"], row["tools"])
                kept = sorted(select(order, scores, keep, unmatched))  # keep original relative order
                filtered = {"id": row["id"], "query": row["query"],
                            "tools": [row["tools"][i] for i in kept], "answers": row["answers"]}
                stream.write(json_text(filtered) + "\n")
        summary["splits"][split] = evaluate(rows, ranker, [keep])["filters"][format_keep(keep)]
    # The scorer and strong_baseline.py look for metadata.jsonl next to the splits.
    shutil.copyfile(args.data / "metadata.jsonl", out / "metadata.jsonl")
    (out / "filter_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    config_path = ROOT / "configs" / "strong-baseline.json"
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["data_dir"] = out.as_posix()
        (out / "strong-baseline.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("evaluate", "sweep", "filter"))
    parser.add_argument("--data", type=Path, default=DATA, help="directory with train/dev/test.jsonl")
    parser.add_argument("--split", nargs="+", default=["dev"], choices=("train", "dev", "test"))
    parser.add_argument("--ranker", default="clause", choices=("original", "random", "overlap", "bm25", "clause"))
    parser.add_argument("--keep", nargs="+", help="filter policies: all, topk:K, rel:T")
    parser.add_argument("--output", type=Path, help="evaluate: JSON report; filter: output directory")
    parser.add_argument("--add-random", type=int, default=0, metavar="N",
                        help="crowded-pool test: add N random training tools to every request first")
    parser.add_argument("--seed", type=int, default=5300, help="seed for --add-random")
    args = parser.parse_args()

    # Word statistics only need text, so training rows are read the plain way.
    train_rows = sb.read_jsonl(args.data / "train.jsonl")
    if args.command == "sweep":
        return cmd_sweep(args, train_rows)
    ranker = Ranker(train_rows, args.ranker)
    if args.command == "evaluate":
        args.keep = args.keep or DEFAULT_KEEPS
        return cmd_evaluate(args, ranker)
    if not args.keep or len(args.keep) != 1 or not args.output:
        parser.error("filter needs exactly one --keep policy and --output")
    return cmd_filter(args, ranker)


if __name__ == "__main__":
    main()
