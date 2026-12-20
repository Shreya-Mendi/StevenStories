"""
The story stages' one door to Claude: model, effort, structured output, refusal fallback, stop checks
and cost, in one place, so interview, screenplay and shot plan all call it the same way.

Settings, from the claude-api skill (2026-12) and the anime labeling script that already ran on them:
  - claude-opus-5-5. Adaptive thinking is always on for this model, so no `thinking` parameter is sent;
    effort is the only depth control, and its default is medium, so every call sets it explicitly.
  - Structured outputs: output_config.format is a JSON schema, so the reply is constrained to the
    schema (constrained decoding), not parsed out of free text.
  - Server-side refusal fallback (`fallbacks="default"` under its beta header): a refused request is
    retried on a model chosen by refusal category. The reply's `model` field says which model answered,
    and that is the model it is priced at.
  - Every call streams (no request timeouts on long scenes) and returns the final message.
  - A refusal or a max_tokens cut-off raises StoryError, never a half-parsed reply.

The key is read by the SDK from ANTHROPIC_API_KEY, which comes from the git-ignored .env
(`set -a && source .env && set +a`). This module never reads or prints it.

FakeClient stands in for anthropic.Anthropic in tests: scripted replies, recorded requests, $0.
"""

import json
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from types import SimpleNamespace

MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# $ per million tokens (claude-api skill price table, cached 2026-11-03). Cache writes are 1.25x input.
PRICES = {
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_read": 0.20},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_read": 0.10},
    "claude-opus-5": {"input": 5.00, "output": 25.00, "cache_read": 0.50},
    "claude-opus-4-8": {"input": 5.00, "output": 25.00, "cache_read": 0.50},
}


class StoryError(RuntimeError):
    """A call that did not produce a usable reply: refusal, cut-off, or JSON that does not parse."""


@dataclass
class Call:
    step: str
    model: str
    effort: str
    stop_reason: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    dollars: float | None
    seconds: float


@dataclass
class Ledger:
    """Every call a story run makes, for the run JSON and the cost line."""
    calls: list[Call] = field(default_factory=list)

    def add(self, call: Call):
        self.calls.append(call)

    @property
    def dollars(self) -> float:
        return round(sum(c.dollars or 0.0 for c in self.calls), 4)

    def rows(self) -> list[dict]:
        return [asdict(c) for c in self.calls]


def price(model: str, usage) -> float | None:
    p = PRICES.get(model)
    if p is None:
        return None
    read = getattr(usage, "cache_read_input_tokens", 0) or 0
    write = getattr(usage, "cache_creation_input_tokens", 0) or 0
    return (usage.input_tokens * p["input"] + usage.output_tokens * p["output"]
            + read * p["cache_read"] + write * p["input"] * 1.25) / 1e6


def ask(client, *, step: str, system: str, messages: list[dict], schema: dict, effort: str,
        max_tokens: int, ledger: Ledger | None = None, model: str = MODEL) -> dict:
    """One structured call. Returns the parsed JSON object; logs the call in the ledger."""
    params = {
        "model": model,
        "max_tokens": max_tokens,
        "system": system,
        "messages": messages,
        "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": schema}},
    }
    t0 = time.time()
    with client.beta.messages.stream(**params, betas=[FALLBACK_BETA], fallbacks="default") as stream:
        msg = stream.get_final_message()
    u = msg.usage
    call = Call(step=step, model=msg.model, effort=effort, stop_reason=msg.stop_reason,
                input_tokens=u.input_tokens, output_tokens=u.output_tokens,
                cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
                cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
                dollars=price(msg.model, u), seconds=round(time.time() - t0, 2))
    if ledger is not None:
        ledger.add(call)
    if msg.stop_reason == "refusal":
        details = getattr(msg, "stop_details", None)
        raise StoryError(f"{step}: Claude declined the request ({getattr(details, 'category', 'no category')})")
    if msg.stop_reason == "max_tokens":
        raise StoryError(f"{step}: the reply was cut off at max_tokens={max_tokens}")
    text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    try:
        out = json.loads(text)
    except json.JSONDecodeError as e:
        raise StoryError(f"{step}: reply is not JSON ({e})") from e
    if not isinstance(out, dict):
        raise StoryError(f"{step}: reply is not a JSON object")
    return out


# --- test double ----------------------------------------------------------------------------

class FakeClient:
    """Scripted replies in order; each is a dict (the JSON the model returns), a callable taking the
    request and returning such a dict, or a tuple (dict, stop_reason). Requests are recorded."""

    def __init__(self, replies, model: str = MODEL, usage=(1000, 500)):
        self.replies = list(replies)
        self.requests: list[dict] = []
        self.model = model
        self.usage = usage
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _message(self, request: dict):
        reply = self.replies.pop(0)
        stop = "end_turn"
        if isinstance(reply, tuple):
            reply, stop = reply
        if callable(reply):
            reply = reply(request)
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return SimpleNamespace(
            model=self.model, stop_reason=stop, stop_details=None,
            content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
            usage=SimpleNamespace(input_tokens=self.usage[0], output_tokens=self.usage[1],
                                  cache_read_input_tokens=0, cache_creation_input_tokens=0))

    @contextmanager
    def _stream(self, **request):
        self.requests.append(request)
        msg = self._message(request)
        yield SimpleNamespace(get_final_message=lambda: msg)
