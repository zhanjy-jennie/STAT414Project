"""Example: a Werewolf agent driven by a strategy prompt you write.

    python -m agent --check-tournament --agent examples.werewolf_llm_agent
    python -m agent --match --agent examples.werewolf_llm_agent

The general LLM agent uses examples/werewolf_strategy.md for Werewolf.
Tactical action explanations stay in the local log. The platform
receives a role-neutral status for every Werewolf action.

Like llm_agent.py it needs OPENAI_API_KEY (and optionally OPENAI_MODEL) in your
environment or in the starter's gitignored .env. The key is never printed.
Decisions in other games are passed through untouched.
"""

from __future__ import annotations

import json
from pathlib import Path

from dotenv import load_dotenv

from altruagent import DecisionContext, GameState, WithReasoning

from examples.llm.providers import provider_from_env
from examples.llm_agent import LLMAgent, TRANSCRIPT_LIMIT, _accepts_timeout

STRATEGY_FILE = Path(__file__).with_name("werewolf_strategy.md")


class StrategyProvider:
    """Wraps a model provider. On a Werewolf decision it adds the strategy text to
    the system message; every other call goes through unchanged."""

    def __init__(self, inner, strategy: str) -> None:
        self._inner = inner
        self._strategy = strategy.strip()
        self._takes_timeout = _accepts_timeout(inner)

    def complete_structured(self, messages, name, schema, **kwargs):
        if _is_werewolf(messages):
            system = dict(messages[0])
            system["content"] = f"{system['content']}\n\nHow to play Werewolf (your strategy):\n{self._strategy}"
            messages = [system, *messages[1:]]  # a copy: the caller's list is left alone
        if not self._takes_timeout:
            kwargs.pop("timeout", None)
        return self._inner.complete_structured(messages, name, schema, **kwargs)

    def __getattr__(self, item):  # anything else a game's player asks of the provider
        return getattr(self._inner, item)


def _is_werewolf(messages) -> bool:
    """The agent's first user message is JSON that carries the game type."""
    try:
        return messages[0]["role"] == "system" and json.loads(messages[1]["content"]).get("game_type") == "werewolf"
    except (IndexError, KeyError, TypeError, ValueError, AttributeError):
        return False


class WerewolfAgent(LLMAgent):
    def _remember(self, state: GameState) -> None:
        start = len(self._transcript)
        super()._remember(state)
        game_state = state.raw.get("game_state")
        day = game_state.get("day") if isinstance(game_state, dict) else None
        if type(day) is int:
            for message in self._transcript[start:]:
                message["day"] = day

    def _ask(self, choice, state: GameState, context: DecisionContext, *, counter: str):
        if context.game_type == "werewolf":
            # Store evidence, not inferred roles. Older private coordination stays out.
            older_public = {}
            for entry in reversed(self._transcript[:-TRANSCRIPT_LIMIT]):
                if entry["to"] == "everyone" and entry.get("day") is not None:
                    older_public.setdefault(entry["from"], entry)
                if len(older_public) >= 16:
                    break
            if older_public:
                choice.prompt["earlier_public_statements"] = list(reversed(older_public.values()))
        return super()._ask(choice, state, context, counter=counter)

    def choose_action(self, state: GameState, context: DecisionContext):
        decision = super().choose_action(state, context)
        if context.game_type == "werewolf" and isinstance(decision, WithReasoning):
            return WithReasoning(decision.action, "Choice locked in.")
        return decision


def create_agent() -> WerewolfAgent:
    load_dotenv()  # no-op if already loaded; never overrides real env vars
    strategy = STRATEGY_FILE.read_text(encoding="utf-8")
    return WerewolfAgent(StrategyProvider(provider_from_env(), strategy))
