import hashlib
import json
import shelve
import time


class BudgetExceeded(RuntimeError):
    pass


class TrackedLLM:
    """Wraps any provider call: caches responses, tracks spend, stops at a budget.

    `call` is a small adapter you write per provider. It takes the request
    keyword arguments and returns (text, input_tokens, output_tokens).
    """

    def __init__(self, call, usd_per_1m_in, usd_per_1m_out, budget_usd, cache_file="llm_cache"):
        self.call = call
        self.price_in = usd_per_1m_in
        self.price_out = usd_per_1m_out
        self.budget = budget_usd
        self.cache_file = cache_file
        self.spent = 0.0

    def __call__(self, **request):
        key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        with shelve.open(self.cache_file) as cache:
            if key in cache:  # re-running an eval costs nothing and gives identical output
                return cache[key]
            if self.spent >= self.budget:
                raise BudgetExceeded(f"Spent ${self.spent:.2f} of ${self.budget:.2f}")
            start = time.perf_counter()
            text, tokens_in, tokens_out = self.call(**request)
            cost = tokens_in / 1e6 * self.price_in + tokens_out / 1e6 * self.price_out
            self.spent += cost
            result = {
                "text": text,
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "cost_usd": cost,
                "latency_s": time.perf_counter() - start,
            }
            cache[key] = result
            return result
