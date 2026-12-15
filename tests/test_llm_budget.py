import threading

import pytest

from receipt_extract.llm_budget import BudgetExceeded, TrackedLLM


def tracked(tmp_path, call, budget=10.0):
    return TrackedLLM(call, 1.0, 2.0, budget, str(tmp_path / "cache"))  # $1 / $2 per 1M tokens


def test_cache_hit_returns_the_same_result_without_calling(tmp_path):
    calls = []
    llm = tracked(tmp_path, lambda **req: calls.append(req) or ("hi", 1_000_000, 500_000))
    first = llm(prompt="x")
    assert first["text"] == "hi" and first["cost_usd"] == 2.0
    assert llm(prompt="x") == first
    assert len(calls) == 1 and llm.spent == 2.0


def test_budget_stops_new_calls_but_not_cache_hits(tmp_path):
    llm = tracked(tmp_path, lambda **req: ("hi", 1_000_000, 0), budget=1.0)
    first = llm(prompt="x")
    with pytest.raises(BudgetExceeded):
        llm(prompt="y")
    assert llm(prompt="x") == first and llm.spent == 1.0


def test_concurrent_calls_run_at_the_same_time_and_both_are_cached(tmp_path):
    both_inside = threading.Barrier(2, timeout=5)  # breaks if the cache stayed locked during a call

    def call(**req):
        both_inside.wait()
        return req["prompt"], 1_000_000, 0

    llm = tracked(tmp_path, call)
    results = {}
    threads = [threading.Thread(target=lambda p=p: results.update({p: llm(prompt=p)})) for p in "xy"]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert {p: r["text"] for p, r in results.items()} == {"x": "x", "y": "y"}
    assert llm.spent == 2.0

    def no_call(**req):
        raise AssertionError("should be cached")

    cached = tracked(tmp_path, no_call)
    assert cached(prompt="x") == results["x"] and cached(prompt="y") == results["y"]
