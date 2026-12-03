"""Run the dedicated Pokemon and Werewolf agents from one AltruAgent runner."""

from altruagent import DecisionContext, GameState
from examples import pokemon_agent, werewolf_llm_agent

FACTORIES = {
    "pokemon_vgc_doubles_draft": pokemon_agent.create_agent,
    "werewolf": werewolf_llm_agent.create_agent,
}


class CombinedAgent:
    def __init__(self) -> None:
        self._agent = None

    def _for_game(self, context: DecisionContext):
        if self._agent is None:
            factory = FACTORIES.get(context.game_type)
            if factory is None:
                raise ValueError(f"No configured agent for game type {context.game_type!r}")
            self._agent = factory()
        return self._agent

    def choose_action(self, state: GameState, context: DecisionContext):
        return self._for_game(context).choose_action(state, context)

    def choose_message(self, state: GameState, context: DecisionContext):
        return self._for_game(context).choose_message(state, context)


def create_agent() -> CombinedAgent:
    return CombinedAgent()
