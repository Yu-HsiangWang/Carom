"""LLM backends that turn a conversation into text: Claude (Anthropic SDK), local Qwen
(transformers), and a scripted mock for tests. Claude and Qwen record the tokens (and cost)
of every call in ``usage``."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import logging
import re
from typing import Any, Protocol, cast

logger = logging.getLogger(__name__)
_CODE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)  # body of a fenced code block

# Claude Sonnet 5.5 list prices (USD per million tokens), for cost reporting only.
SONNET_PRICES = {"input": 2.0, "output": 10.0, "cache_read": 0.10, "cache_write": 2.5}
# List prices (USD per million tokens; 5-minute cache writes), for cost reporting only.
PRICES: dict[str, dict[str, float]] = {
    "claude-sonnet-5-5": SONNET_PRICES,
    "claude-opus-5-5": {"input": 4.0, "output": 20.0, "cache_read": 0.20, "cache_write": 5.0},
    "claude-fable-5-2": {"input": 8.0, "output": 40.0, "cache_read": 0.20,
                         "cache_write": 10.0},
}


def extract_code(text: str) -> str:
    """The largest fenced code block that defines ``class Controller``."""
    blocks = []
    for block in _CODE.findall(text):
        if "class Controller" in block:
            blocks.append(block)
    if not blocks:
        raise ValueError("no ```python block defining class Controller in the reply")
    return max(blocks, key=len).strip() + "\n"


class LLMBackend(Protocol):
    """Anything that can continue a chat."""

    name: str
    usage: list[dict[str, Any]]

    def complete(self, system: str, messages: list[dict[str, str]]) -> str:
        """Return the assistant's reply text."""


class MockBackend:
    """Returns canned replies in order and records every call (tests)."""

    name = "mock"

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []
        self.usage: list[dict[str, Any]] = []

    def complete(self, system: str, messages: list[dict[str, str]]) -> str:
        message_copies = []
        for message in messages:
            message_copies.append(dict(message))
        self.calls.append({"system": system, "messages": message_copies})
        # the i-th call gets the i-th reply; the last reply repeats once they run out
        return self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]


class ClaudeBackend:
    """Claude Sonnet 5.5 via the Anthropic SDK: streaming (long code replies), automatic
    prompt caching of the growing conversation, refusal handling, and the server-side
    fallback recommended for this model. Credentials resolve the standard way
    (ANTHROPIC_API_KEY or an `ant auth login` profile).

    Args:
        model: Claude model id; ``PRICES`` gives its cost.
        effort: Effort level, sent as ``output_config.effort``.
        max_tokens: Upper limit on the reply length in tokens.
    """

    name = "claude"

    def __init__(self, model: str = "claude-sonnet-5-5", effort: str = "high",
                 max_tokens: int = 64000) -> None:
        import anthropic

        self.client = anthropic.Anthropic()
        self.model, self.effort, self.max_tokens = model, effort, max_tokens
        self.usage: list[dict[str, Any]] = []

    def complete(self, system: str, messages: list[dict[str, str]]) -> str:
        # 1. stream the request and wait for the complete reply
        with self.client.beta.messages.stream(
            model=self.model,
            max_tokens=self.max_tokens,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            cache_control={"type": "ephemeral"},
            output_config=cast(Any, {"effort": self.effort}),
            system=system,
            messages=cast(Any, messages),
        ) as stream:
            msg = stream.get_final_message()
        if msg.stop_reason == "refusal":
            raise RuntimeError(f"Claude declined the request: {msg.stop_details}")
        # 2. log the token counts and the cost: sum over kinds of tokens * USD per million
        token_usage = msg.usage
        tokens = {"input": token_usage.input_tokens, "output": token_usage.output_tokens,
                  "cache_read": token_usage.cache_read_input_tokens or 0,
                  "cache_write": token_usage.cache_creation_input_tokens or 0}
        prices = PRICES.get(self.model, SONNET_PRICES)
        costs = []
        for kind in prices:
            costs.append(float(tokens[kind]) * prices[kind])
        usd = sum(costs) / 1e6
        record: dict[str, Any] = {"model": msg.model}
        record.update(tokens)
        record["usd"] = usd
        record["stop_reason"] = msg.stop_reason
        self.usage.append(record)
        logger.info("claude call: %s", record)
        # 3. the reply text (thinking blocks are left out)
        texts = []
        for block in msg.content:
            if block.type == "text":
                texts.append(block.text)
        return "".join(texts)


class QwenBackend:
    """Local open-weights coder model (transformers) with nucleus sampling.

    Args:
        model_id: Hugging Face model id.
        device: Device map for the weights (loaded on the first call).
        max_new_tokens: Upper limit on the reply length in tokens.
        temperature, top_p: Sampling temperature and nucleus (top-p) mass.
    """

    name = "qwen"

    def __init__(self, model_id: str = "Qwen/Qwen2.5-Coder-7B-Instruct", device: str = "cuda",
                 max_new_tokens: int = 6144, temperature: float = 0.7, top_p: float = 0.9):
        self.model_id, self.device = model_id, device
        self.max_new_tokens, self.temperature, self.top_p = max_new_tokens, temperature, top_p
        self.usage: list[dict[str, Any]] = []
        self._tok: Any = None
        self._model: Any = None

    def _load(self) -> None:
        """Load the tokenizer and the bfloat16 weights."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id, torch_dtype=torch.bfloat16, device_map=self.device)

    def complete(self, system: str, messages: list[dict[str, str]]) -> str:
        if self._model is None:
            self._load()
        chat = [{"role": "system", "content": system}]
        chat.extend(messages)
        # 1. tokenize the chat with the model's template.
        # Ask for the dict (input_ids + attention_mask) explicitly: transformers 5 returns it
        # by default and 4.x a bare tensor, and generate() needs it unpacked either way.
        inputs = self._tok.apply_chat_template(chat, add_generation_prompt=True,
                                               return_tensors="pt", return_dict=True)
        inputs = inputs.to(self._model.device)
        n_prompt = int(inputs["input_ids"].shape[1])
        # 2. sample the reply and keep only the newly generated tokens
        output_ids = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                          do_sample=True, temperature=self.temperature,
                                          top_p=self.top_p)
        new_tokens = output_ids[0, n_prompt:]
        self.usage.append({"model": self.model_id, "input": n_prompt,
                           "output": int(new_tokens.shape[0]), "usd": 0.0})
        return str(self._tok.decode(new_tokens, skip_special_tokens=True))


def make_backend(name: str, **kwargs: Any) -> LLMBackend:
    """``claude`` or ``qwen``, built with ``kwargs``."""
    if name == "claude":
        return ClaudeBackend(**kwargs)
    if name == "qwen":
        return QwenBackend(**kwargs)
    raise ValueError(f"unknown backend {name!r}")
