"""LLM agents that write their own controller programs (code-as-policy)."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

from carom.agents.codegen.backends import ClaudeBackend, MockBackend, QwenBackend
from carom.agents.codegen.controller import CodeController
from carom.agents.codegen.refine import evaluate_code, refine
from carom.agents.codegen.spec import PROMPTS, TASK_SPEC

__all__ = ["PROMPTS", "TASK_SPEC", "ClaudeBackend", "CodeController", "MockBackend",
           "QwenBackend", "evaluate_code", "refine"]
