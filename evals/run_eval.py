"""Eval CLI. Run each pipeline once, save raw outputs keyed by document id, then score offline.

  python evals/run_eval.py ocr --engine paddle --split cord-dev        # GPU session, before pipeline A
  python evals/run_eval.py throughput --stage paddle --split cord-dev --concurrency 8   # GPU session
  python evals/run_eval.py run --split cord-dev --pipeline C --model haiku --budget 1
  python evals/run_eval.py score --gpu-usd-per-hour 0.80
  python evals/run_eval.py calibrate --split cord-dev
  python evals/run_eval.py curve --split cord-test --primary B-opus
"""

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from receipt_extract import data, metrics, pipelines, review
from receipt_extract.llm_budget import BudgetExceeded
from receipt_extract.schema import Receipt

RESULTS = Path(__file__).resolve().parent / "results"


def read_jsonl(path: Path) -> dict[str, dict]:
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:  # a line cut off by a crash: that doc is simply run again
                continue
            rows[row["id"]] = row
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def ocr_path(engine: str, split: str) -> Path:
    return RESULTS / "ocr" / f"{engine}__{split}.jsonl"


def run_ocr(engine: str, split: str, doc) -> dict:
    start = time.perf_counter()
    text = pipelines.ocr(engine, doc.image)
    row = {"id": doc.id, "text": text, "latency_s": time.perf_counter() - start}
    append_jsonl(ocr_path(engine, split), row)
    return row


def cmd_ocr(args) -> None:
    done = read_jsonl(ocr_path(args.engine, args.split))
    new = [run_ocr(args.engine, args.split, doc)
           for doc in data.load_split(args.split, args.limit) if doc.id not in done]
    print(f"OCR {args.engine}: {len(new)} new pages saved to {ocr_path(args.engine, args.split)}")


def cmd_run(args) -> None:
    path = RESULTS / "raw" / f"{args.split}__{args.pipeline}-{args.model}.jsonl"
    done = read_jsonl(path)
    config = pipelines.config_id(args.model)
    if any(r.get("config") != config for r in done.values()):
        sys.exit(f"{path} holds rows made with other settings (prompt, model, effort, max tokens, schema).\n"
                 f"Delete {path} or restore the old settings.")
    engine = pipelines.OCR_ENGINE.get(args.pipeline)
    ocr_rows = read_jsonl(ocr_path(engine, args.split)) if engine else {}
    llm = pipelines.make_llm(args.model, args.budget, str(RESULTS / "llm_cache"))
    n = 0
    try:
        for doc in data.load_split(args.split, args.limit):  # one page at a time: that is what p50/p95 mean
            if doc.id in done:
                continue
            ocr = None
            if engine:
                if doc.id not in ocr_rows and engine == "paddle":
                    sys.exit(f"No PaddleOCR text for {doc.id}. In the GPU session run first:\n"
                             f"  python evals/run_eval.py ocr --engine paddle --split {args.split}")
                ocr = ocr_rows.get(doc.id) or run_ocr(engine, args.split, doc)
            ex = pipelines.extract(args.pipeline, doc.image, llm, ocr_text=ocr["text"] if ocr else None)
            ocr_s = ocr["latency_s"] if ocr else 0.0
            append_jsonl(path, {
                "id": doc.id, "receipt": ex.receipt.model_dump() if ex.receipt is not None else None,
                "error": ex.error, "cost_usd": ex.cost_usd, "latency_s": ex.latency_s + ocr_s,
                "ocr_latency_s": ocr_s, "tokens_in": ex.tokens_in, "tokens_out": ex.tokens_out,
                "prompt_version": pipelines.PROMPT_VERSION, "config": config,
            })
            n += 1
    except BudgetExceeded as e:
        print(f"Budget reached ({e}). {n} new docs saved to {path}; re-run with a larger --budget to resume.")
        return
    print(f"{n} new docs saved to {path} ({len(done)} were already there).")


def to_receipt(row: dict) -> Receipt | None:
    return Receipt.model_validate(row["receipt"]) if row["receipt"] is not None else None


def score_doc(split: str, row: dict, gold: dict) -> dict[str, float]:
    """Same fields and date order as data.load_split gives each Doc, without loading images."""
    if split == "own":
        fields, dayfirst = tuple(f for f in data.FIELDS["own"] if f in gold), data.OWN_DAYFIRST
    else:
        fields, dayfirst = data.FIELDS[split.split("-")[0]], True
    return metrics.score_document(to_receipt(row), gold, fields, dayfirst)


def best_throughput() -> dict[str, dict]:
    """Fastest measured row per GPU stage ("paddle", "open") from `throughput` runs."""
    path = RESULTS / "throughput.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return {r["stage"]: r for r in sorted(rows, key=lambda r: r["pages_per_hour"])}


def run_stats(pipeline: str, model: str, rows: list[dict], scores: list[dict], gpu_usd_per_hour, best=None):
    """Means of every score column plus cost per 1,000 pages and latency percentiles."""
    stats = {"n": len(rows), "errors": sum(bool(r["error"]) for r in rows)}
    for key in dict.fromkeys(k for s in scores for k in s):
        stats[key] = statistics.mean(s[key] for s in scores if key in s)
    stats["usd_per_1k_hosted"] = 1000 * statistics.mean(r["cost_usd"] for r in rows)
    # GPU stages: PaddleOCR (pipeline A) and the self-hosted model, each with its GPU-seconds per page.
    stages = {"paddle": [r["ocr_latency_s"] for r in rows]} if pipeline == "A" else {}
    if model == "open":
        stages["open"] = [r["latency_s"] - r["ocr_latency_s"] for r in rows]
    best = best or {}
    if stages and gpu_usd_per_hour is None:
        gpu = None  # unknown price: show n/a rather than a made-up number
    else:
        # Best measured batch throughput when there is one, else pages timed one at a time (batch-1).
        # shortcut: "open" throughput is timed on image->JSON calls (pipeline B) and also applied to A/C's
        # shorter text mapping, which overstates their GPU cost; time per pipeline if A/C-open matter.
        gpu = sum(gpu_usd_per_hour / best[s]["pages_per_hour"] * 1000 if s in best
                  else statistics.mean(secs) * gpu_usd_per_hour / 3600 * 1000 for s, secs in stages.items())
    stats["usd_per_1k_gpu"] = gpu
    stats["usd_per_1k_total"] = None if gpu is None else stats["usd_per_1k_hosted"] + gpu
    latencies = [r["latency_s"] for r in rows]
    stats["p50_latency_s"], stats["p95_latency_s"] = np.percentile(latencies, [50, 95]).tolist()
    return stats


def fmt(value, scale=1.0, digits=2) -> str:
    return "n/a" if value is None else f"{value * scale:.{digits}f}"


def log_mlflow(name: str, split: str, pipeline: str, model: str, rows, stats, csv_path: Path) -> None:
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return
    try:
        import mlflow
    except ImportError:
        return
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            cwd=Path(__file__).parent).stdout.strip()
    mlflow.set_experiment("receipt-extract")
    with mlflow.start_run(run_name=name):
        mlflow.log_params({"git_commit": commit, "split": split, "pipeline": pipeline, "model": model,
                           "prompt_version": ",".join(sorted({r["prompt_version"] for r in rows}))})
        mlflow.log_metrics({k: v for k, v in stats.items() if v is not None})
        mlflow.log_artifact(str(csv_path))


def cmd_score(args) -> None:
    tables: dict[str, list[str]] = {}
    incomplete: dict[str, list[str]] = {}
    runs = []
    best = best_throughput()
    for path in sorted((RESULTS / "raw").glob("*.jsonl")):
        split, run = path.stem.split("__")
        pipeline, model = run.split("-", 1)
        gold = dict(data.load_gold(split))
        rows = list(read_jsonl(path).values())
        if not rows:
            continue
        if len({r.get("config") for r in rows}) > 1:
            sys.exit(f"{path} mixes rows made with different settings; delete it and run it again.")
        scores = [score_doc(split, r, gold[r["id"]]) for r in rows]
        columns = list(dict.fromkeys(k for s in scores for k in s))
        csv_path = RESULTS / f"{path.stem}.csv"
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, ["id", "error", "cost_usd", "latency_s", "tokens_in", "tokens_out",
                                        *columns], extrasaction="ignore")
            writer.writeheader()
            writer.writerows({**r, **s} for r, s in zip(rows, scores, strict=True))
        stats = run_stats(pipeline, model, rows, scores, args.gpu_usd_per_hour, best)
        coverage = f"{len(rows)}/{len(gold)}"
        if len(rows) < len(gold):
            incomplete.setdefault(split, []).append(f"{run} ({coverage})")
        if split not in tables:
            tables[split] = [f"\n## {split}\n",
                             "| run | n | errors | " + " | ".join(f"{c} %" for c in columns)
                             + " | $/1k hosted | $/1k GPU | $/1k total | p50 s | p95 s |",
                             "|---" * (len(columns) + 8) + "|"]
        tables[split].append(
            f"| {run} | {coverage} | {stats['errors']} | "
            + " | ".join(fmt(stats.get(c), 100, 1) for c in columns)
            + f" | {fmt(stats['usd_per_1k_hosted'])} | {fmt(stats['usd_per_1k_gpu'])}"
            + f" | {fmt(stats['usd_per_1k_total'])} | {fmt(stats['p50_latency_s'])}"
            + f" | {fmt(stats['p95_latency_s'])} |")
        runs.append((path.stem, split, pipeline, model, rows, stats, csv_path))
    for split, names in incomplete.items():
        tables[split] += ["", f"Incomplete, so their numbers are not final: {', '.join(names)}."]
    gpu = "not given, so GPU cost is n/a" if args.gpu_usd_per_hour is None else f"${args.gpu_usd_per_hour}/h"
    basis = ", ".join(f"{s} at best batch {best[s]['concurrency']}" if s in best else f"{s} at batch-1"
                      for s in ("paddle", "open"))
    header = ["# Eval summary", "", "Scores are % of documents (line items: mean F1 x 100); n is documents "
              f"done / in the split. Latency includes OCR. GPU price: {gpu}; GPU throughput: {basis}."]
    lines = header + [line for table in tables.values() for line in table]
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {RESULTS / 'summary.md'}")
    for run in runs:  # after summary.md, so a tracking-server outage loses no results
        log_mlflow(*run)


def cmd_throughput(args) -> None:
    """Pages per hour at one concurrency, uncached. GPU cost per 1,000 pages uses the best one."""
    docs = list(data.load_split(args.split, args.limit))  # images loaded before the clock starts
    open_id = pipelines.MODELS["open"]["id"]
    page = {"paddle": lambda doc: pipelines.ocr("paddle", doc.image),
            # the call extract() makes for pipeline B, minus the cache (a cache hit would time nothing)
            "open": lambda doc: pipelines._open_call(open_id, pipelines.IMAGE_PROMPT,
                                                     pipelines.encode_image(doc.image), pipelines.SCHEMA,
                                                     pipelines.EFFORT, pipelines.MAX_TOKENS)}[args.stage]
    start = time.perf_counter()
    with ThreadPoolExecutor(args.concurrency) as pool:
        list(pool.map(page, docs))
    seconds = time.perf_counter() - start
    row = {"stage": args.stage, "concurrency": args.concurrency, "pages": len(docs), "seconds": seconds,
           "pages_per_hour": len(docs) / seconds * 3600}
    append_jsonl(RESULTS / "throughput.jsonl", row)
    print(f"{args.stage} at concurrency {args.concurrency}: {row['pages_per_hour']:.0f} pages/hour")


def gold_receipts(split: str) -> list[Receipt]:
    return [Receipt.model_validate(g) for _, g in data.load_gold(split)]


def cmd_calibrate(args) -> None:
    gold = gold_receipts(args.split)
    rates = review.calibrate_rules(gold)
    kept = review.kept_rules(rates)
    lines = [f"# Rule calibration on {args.split} gold ({len(gold)} receipts)", "",
             f"A rule is kept if at most {review.MAX_GOLD_FAIL_RATE:.0%} of correct receipts fail it.", "",
             "| rule | gold fail rate | kept? |", "|---|---|---|"]
    lines += [f"| {rule} | {rate:.1%} | {'yes' if rule in kept else 'no'} |" for rule, rate in rates.items()]
    (RESULTS / "rule_calibration.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {RESULTS / 'rule_calibration.md'}")


def cmd_curve(args) -> None:
    runs = {p.stem.split("__")[1]: read_jsonl(p) for p in (RESULTS / "raw").glob(f"{args.split}__*.jsonl")}
    if args.primary not in runs:
        found = ", ".join(sorted(runs)) or "none"
        sys.exit(f"No raw results for {args.split}__{args.primary}; found: {found}")
    primary = runs.pop(args.primary)
    # rules are always calibrated on cord-dev gold, never on the split being measured
    rules = review.kept_rules(review.calibrate_rules(gold_receipts("cord-dev")))
    gold = dict(data.load_gold(args.split))
    risks, correct = [], []
    for doc_id, row in primary.items():
        others = [to_receipt(run[doc_id]) for run in runs.values() if doc_id in run]
        risks.append(review.risk_score(to_receipt(row), others, rules))
        correct.append(score_doc(args.split, row, gold[doc_id])["all_correct"] == 1.0)
    points = review.review_curve(risks, correct)
    out = RESULTS / f"review_curve_{args.split}__{args.primary}"
    with out.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, ["threshold", "review_rate", "n_auto", "auto_accuracy"])
        writer.writeheader()
        writer.writerows(points)
    try:
        from matplotlib.figure import Figure
    except ImportError:
        print(f"Wrote {out}.csv (no matplotlib, so no plot)")
        return
    pts = [p for p in points if p["auto_accuracy"] is not None]
    fig = Figure(figsize=(6, 4))
    ax = fig.subplots()
    ax.plot([100 * p["review_rate"] for p in pts], [100 * p["auto_accuracy"] for p in pts], marker="o")
    ax.set(xlabel="% of documents sent to review", ylabel="% all fields correct (auto-accepted)",
           title=f"{args.primary} on {args.split} ({len(runs)} other runs)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=150)
    print(f"Wrote {out}.csv and {out}.png")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("run", help="extract every document of a split with one pipeline and model")
    p.add_argument("--split", required=True, choices=data.SPLITS)
    p.add_argument("--pipeline", required=True, choices=["A", "B", "C"])
    p.add_argument("--model", required=True, choices=list(pipelines.MODELS))
    p.add_argument("--limit", type=int)
    p.add_argument("--budget", type=float, default=1.0, help="hard USD cap for this run (default 1.0)")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("ocr", help="OCR a split once and save the text (paddle: the GPU step for pipeline A)")
    p.add_argument("--engine", required=True, choices=["paddle", "tesseract"])
    p.add_argument("--split", required=True, choices=data.SPLITS)
    p.add_argument("--limit", type=int)
    p.set_defaults(func=cmd_ocr)
    p = sub.add_parser("throughput", help="GPU pages per hour at a given concurrency (GPU session)")
    p.add_argument("--stage", required=True, choices=["paddle", "open"])
    p.add_argument("--split", required=True, choices=data.SPLITS)
    p.add_argument("--concurrency", required=True, type=int)
    p.add_argument("--limit", type=int)
    p.set_defaults(func=cmd_throughput)
    p = sub.add_parser("score", help="score every raw file; write CSVs and summary.md")
    p.add_argument("--gpu-usd-per-hour", type=float, help="GPU rental price, for self-hosted $/1k pages")
    p.set_defaults(func=cmd_score)
    p = sub.add_parser("calibrate", help="how often correct (gold) receipts fail each validation rule")
    p.add_argument("--split", default="cord-dev", choices=data.SPLITS)
    p.set_defaults(func=cmd_calibrate)
    p = sub.add_parser("curve", help="accuracy on auto-accepted docs vs share sent to review")
    p.add_argument("--split", required=True, choices=data.SPLITS)
    p.add_argument("--primary", required=True, help="the run whose output is accepted, e.g. B-opus")
    p.set_defaults(func=cmd_curve)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
