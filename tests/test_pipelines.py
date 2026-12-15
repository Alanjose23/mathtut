import base64
import hashlib
import io
import json
import time
from types import SimpleNamespace

import pytest
from PIL import Image

from receipt_extract import pipelines
from receipt_extract.llm_budget import BudgetExceeded

GOOD = json.dumps({"total": "10.00", "line_items": [{"description": "Tea", "amount": "10.00"}]})


class FakeClaude:
    def __init__(self, text=GOOD, stop_reason="end_turn"):
        self.calls, self.text, self.stop_reason = [], text, stop_reason
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            usage=SimpleNamespace(input_tokens=1_000, output_tokens=500),
            content=[SimpleNamespace(type="thinking", thinking=""),
                     SimpleNamespace(type="text", text=self.text)],
        )


@pytest.fixture
def claude(monkeypatch):
    fake = FakeClaude()
    monkeypatch.setattr(pipelines, "_anthropic", lambda: fake)
    return fake


@pytest.fixture
def cache(tmp_path):
    return str(tmp_path / "cache")


def image(size=(400, 800)):
    return Image.new("RGB", size, "white")


def test_claude_request_shape_and_cost(claude, cache):
    out = pipelines.extract("B", image(), pipelines.make_llm("opus", 1.0, cache))
    (kwargs,) = claude.calls
    assert kwargs["model"] == "claude-opus-5-5" and kwargs["max_tokens"] == 4096
    assert not {"temperature", "top_p", "top_k", "thinking"} & kwargs.keys()
    assert kwargs["output_config"] == {
        "effort": "low", "format": {"type": "json_schema", "schema": pipelines.SCHEMA}}
    image_block, text_block = kwargs["messages"][0]["content"]
    assert image_block["type"] == "image" and image_block["source"]["media_type"] == "image/jpeg"
    assert text_block == {"type": "text", "text": pipelines.IMAGE_PROMPT}
    assert out.error is None and out.receipt.total == "10.00"
    assert out.receipt.line_items[0].description == "Tea"
    assert out.cost_usd == pytest.approx(1_000 / 1e6 * 4 + 500 / 1e6 * 20)
    assert (out.tokens_in, out.tokens_out) == (1_000, 500)


def test_open_request_shape(monkeypatch, cache):
    sent = []

    def fake_post(base_url, body):
        sent.append((base_url, body))
        return {"choices": [{"message": {"content": GOOD}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 300, "completion_tokens": 40}}

    monkeypatch.setattr(pipelines, "_chat_completion", fake_post)
    monkeypatch.setenv("OPEN_BASE_URL", "http://gpu:8000")
    out = pipelines.extract("B", image(), pipelines.make_llm("open", 1.0, cache))
    ((base_url, body),) = sent
    assert base_url == "http://gpu:8000" and body["temperature"] == 0
    assert body["response_format"] == {
        "type": "json_schema", "json_schema": {"name": "receipt", "schema": pipelines.SCHEMA}}
    image_block, text_block = body["messages"][0]["content"]
    assert image_block["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert text_block["text"] == pipelines.IMAGE_PROMPT
    assert out.receipt.total == "10.00" and out.cost_usd == 0 and (out.tokens_in, out.tokens_out) == (300, 40)


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_stop_reason_is_an_error(claude, cache, stop_reason):
    claude.stop_reason, claude.text = stop_reason, '{"total": "1'
    out = pipelines.extract("C", image(), pipelines.make_llm("haiku", 1.0, cache), ocr_text="TOTAL 1.00")
    assert out.receipt is None and stop_reason in out.error
    assert out.cost_usd > 0  # the tokens were still billed


def test_open_length_is_an_error(monkeypatch, cache):
    monkeypatch.setattr(pipelines, "_chat_completion", lambda base_url, body: {
        "choices": [{"message": {"content": '{"total"'}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1}})
    monkeypatch.setenv("OPEN_BASE_URL", "http://gpu:8000")
    out = pipelines.extract("C", image(), pipelines.make_llm("open", 1.0, cache), ocr_text="x")
    assert out.receipt is None and "length" in out.error


@pytest.mark.parametrize("text", ["not json", '{"line_items": [{"amount": "1"}]}'])
def test_invalid_output_is_an_error(claude, cache, text):
    claude.text = text
    out = pipelines.extract("C", image(), pipelines.make_llm("haiku", 1.0, cache), ocr_text="x")
    assert out.receipt is None and out.error.startswith("invalid JSON")


@pytest.mark.parametrize("pipeline, engine", [("A", "paddle"), ("C", "tesseract")])
def test_ocr_runs_only_when_text_missing(monkeypatch, claude, cache, pipeline, engine):
    calls = []

    def fake_ocr(name, img):
        calls.append(name)
        time.sleep(0.05)
        return "MILK 2.50"

    monkeypatch.setattr(pipelines, "ocr", fake_ocr)
    llm = pipelines.make_llm("haiku", 1.0, cache)

    pipelines.extract(pipeline, image(), llm, ocr_text="BREAD 1.00")
    assert calls == []
    assert "BREAD 1.00" in claude.calls[-1]["messages"][0]["content"][0]["text"]

    ran = pipelines.extract(pipeline, image(), llm)
    assert calls == [engine] and ran.latency_s >= 0.05
    content = claude.calls[-1]["messages"][0]["content"]
    assert content == [{"type": "text", "text": pipelines.MAPPER_PROMPT.format(ocr_text="MILK 2.50")}]


def test_encode_image_downsizes_and_is_deterministic():
    big = Image.new("RGBA", (1000, 3000), (200, 10, 10, 255))
    first = pipelines.encode_image(big)
    assert first == pipelines.encode_image(big) and big.size == (1000, 3000)
    out = Image.open(io.BytesIO(base64.b64decode(first)))
    assert out.format == "JPEG" and out.mode == "RGB" and max(out.size) == 1568
    small = Image.open(io.BytesIO(base64.b64decode(pipelines.encode_image(image((300, 500))))))
    assert small.size == (300, 500)


def test_identical_request_hits_cache(claude, cache):
    first = pipelines.extract("B", image(), pipelines.make_llm("opus", 1.0, cache))
    again = pipelines.extract("B", image(), pipelines.make_llm("opus", 1.0, cache))
    assert len(claude.calls) == 1 and again.receipt == first.receipt
    pipelines.extract("B", image(), pipelines.make_llm("haiku", 1.0, cache))
    assert len(claude.calls) == 2  # same prompt, other model: a different cache key


def test_budget_exceeded_propagates(claude, cache):
    with pytest.raises(BudgetExceeded):
        pipelines.extract("B", image(), pipelines.make_llm("opus", 0.0, cache))
    assert claude.calls == []


def test_paddle_ocr_request(monkeypatch):
    sent = []
    reply = {"choices": [{"message": {"content": "TOTAL 9.99"}}]}
    monkeypatch.setattr(pipelines, "_chat_completion", lambda url, body: sent.append((url, body)) or reply)
    monkeypatch.setenv("PADDLE_BASE_URL", "http://gpu:8080")
    assert pipelines.ocr("paddle", image()) == "TOTAL 9.99"
    ((base_url, body),) = sent
    image_block, text_block = body["messages"][0]["content"]
    assert base_url == "http://gpu:8080" and body["model"] == "PaddlePaddle/PaddleOCR-VL-1.6"
    assert body["max_tokens"] == 4096  # a stuck 0.9B model must not run to the context limit
    assert image_block["type"] == "image_url" and text_block == {"type": "text", "text": "OCR:"}


def test_tesseract_ocr(monkeypatch):
    monkeypatch.setattr(pipelines.pytesseract, "image_to_string", lambda img: "TOTAL 1.00")
    assert pipelines.ocr("tesseract", image()) == "TOTAL 1.00"
    with pytest.raises(ValueError):
        pipelines.ocr("easyocr", image())


def test_chat_completion_posts_json(monkeypatch):
    seen = []

    def fake_urlopen(request, timeout):
        seen.append(request)
        return io.BytesIO(b'{"ok": true}')

    monkeypatch.setattr(pipelines.urllib.request, "urlopen", fake_urlopen)
    assert pipelines._chat_completion("http://gpu:8000/", {"a": 1}) == {"ok": True}
    (request,) = seen
    assert request.full_url == "http://gpu:8000/v1/chat/completions" and json.loads(request.data) == {"a": 1}


def test_config_id_changes_with_prompt_and_model(monkeypatch):
    base = pipelines.config_id("opus")
    assert len(base) == 12 and base != pipelines.config_id("haiku")
    monkeypatch.setitem(pipelines.MODELS["opus"], "id", "claude-opus-6")
    assert pipelines.config_id("opus") != base
    monkeypatch.undo()
    monkeypatch.setattr(pipelines, "MAPPER_PROMPT", pipelines.MAPPER_PROMPT + " ")
    assert pipelines.config_id("opus") != base


def test_cache_inputs_are_pinned():
    # The LLM cache key hashes the schema and the encoded image. If a pydantic, anthropic or Pillow upgrade
    # changes either, every cache key changes and the next eval re-pays a whole pass: fail here first.
    schema = json.dumps(pipelines.SCHEMA, sort_keys=True).encode()
    assert hashlib.sha256(schema).hexdigest() == (
        "df1e528f6fb6b5ef4fbeeafd9127b898b3a5909b01aff66c06c086cd10e0474e")
    gradient = Image.linear_gradient("L").resize((1600, 40))  # wider than 1568: takes the downsize path
    assert hashlib.sha256(pipelines.encode_image(gradient).encode()).hexdigest() == (
        "4486a39f70098d41585ace3adc8480df7e41e853d3840db521e6624f008d13b3")
