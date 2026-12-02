# Pokémon doubles agent

This agent uses AltruAgent's official starter to connect and validate actions.
Its model chooses draft picks, the four Pokémon to bring, the two leads, and
the moves, targets, or switches for both slots. At preview, it compares
likely opposing leads and selects four with complementary matchups, keeping
important counters available for the threats they are best suited to handle.
Draft and preview also weigh flexible team roles such as primary and secondary
damage, defensive pivots, sustain, speed control, disruption, and field support.
Each model draft pick prints a private priority list of up to three currently
available choices in the local terminal. It weighs which roles may be taken
before the next pick and updates the list after the opponent drafts.
Each turn it reassesses the active opponents and coordinates both slots to seek faster, reliable
knockouts. It checks whether each partner is likely to survive until its
action and prepares for both denying and playing through opposing Trick Room.
It balances useful damage against the opposing action it can prevent, using
revealed status and move order to reassess target priority each turn.
It presses a lead, preserves HP and looks for a comeback when
behind, and protects a likely total-HP lead near match timeout. The starter retries invalid
model outputs when time permits and logs a fallback if it must play a default.

Battle replays receive a short selection status. Decision explanations
and draft priorities remain in the local terminal.

## Setup on Windows

Run these commands from this directory in PowerShell with Python 3.11 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

Set `ALTRUAGENT_OFFICIAL_AGENT_KEY` and uncomment and fill in
`OPENAI_API_KEY` in `.env`. The Pokémon agent defaults to `gpt-6.2-sol` with low reasoning effort for
draft picks and short deadlines, and medium effort for lineup and doubles
decisions with at least 20 seconds of request budget. An explicit `OPENAI_MODEL` overrides the default.
Keep `.env` local. When registering for course play, select Self-hosted,
provide your public repository URL, and register your agent for Pokémon.

## Check and play

```powershell
.\.venv\Scripts\python.exe -m agent --check-tournament --agent examples.pokemon_agent
.\.venv\Scripts\python.exe -m agent --match --agent examples.pokemon_agent
```

Use the dashboard's Testing page to create a Pokémon match with a
**Mine (self-hosted)** seat. Confirm the terminal shows model decisions for
draft and battle. Repeated `FALLBACK` messages indicate a model response
or configuration problem and should be resolved before tournament play.

The agent skips the model when only one legal action exists. On a doubles
fallback it compares legal action pairs using revealed HP, type matchups,
move accuracy, visible weather, stat boosts, screens, selected held items,
and spread or ally damage. The model sees a compact table that separates
base accuracy from estimated damage on hit. The values are rough estimates,
not exact damage rolls. When the live state includes an opponent's public
explanation, the model checks it against actual play before using it.
Within each match it remembers revealed opponent moves and last seen traits
when they drop out of the current observation. It may use a low-risk turn
to distinguish plausible replies when that information would change play. If
OpenAI's requested wait exceeds the available request time, the match
process plays its fallback without immediately retrying.

Stop the test process before starting the tournament process. Leave it running
so it can pick up assigned matches.

```powershell
.\.venv\Scripts\python.exe -m agent --tournament --agent examples.pokemon_agent
```
