"""Rank legal doubles actions when the model is unavailable."""

from itertools import product
from math import prod

from examples.llm.base import InvalidChoice

# Attacking type -> (super effective, resisted, immune).
TYPE_CHART = {
    "normal": ("", "rock steel", "ghost"),
    "fire": ("grass ice bug steel", "fire water rock dragon", ""),
    "water": ("fire ground rock", "water grass dragon", ""),
    "electric": ("water flying", "electric grass dragon", "ground"),
    "grass": ("water ground rock", "fire grass poison flying bug dragon steel", ""),
    "ice": ("grass ground flying dragon", "fire water ice steel", ""),
    "fighting": ("normal ice rock dark steel", "poison flying psychic bug fairy", "ghost"),
    "poison": ("grass fairy", "poison ground rock ghost", "steel"),
    "ground": ("fire electric poison rock steel", "grass bug", "flying"),
    "flying": ("grass fighting bug", "electric rock steel", ""),
    "psychic": ("fighting poison", "psychic steel", "dark"),
    "bug": ("grass psychic dark", "fire fighting poison flying ghost steel fairy", ""),
    "rock": ("fire ice flying bug", "fighting ground steel", ""),
    "ghost": ("psychic ghost", "dark", "normal"),
    "dragon": ("dragon", "steel", "fairy"),
    "dark": ("psychic ghost", "fighting dark fairy", ""),
    "steel": ("ice rock fairy", "fire water electric steel", ""),
    "fairy": ("fighting dragon dark", "fire poison steel", ""),
}

ABILITY_IMMUNITIES = {
    "ground": {"levitate"},
    "water": {"waterabsorb", "stormdrain", "dryskin"},
    "electric": {"voltabsorb", "lightningrod", "motordrive"},
    "grass": {"sapsipper"},
    "fire": {"flashfire", "wellbakedbody"},
}


def _id(value):
    return "".join(c for c in str(value or "").lower() if c.isalnum())


def _effectiveness(move_type, defender):
    strong, weak, immune = (group.split() for group in TYPE_CHART.get(move_type, ("", "", "")))
    if _id(defender.get("ability")) in ABILITY_IMMUNITIES.get(move_type, ()):
        return 0
    return prod(0 if t in immune else 2 if t in strong else 0.5 if t in weak else 1
                for t in map(_id, defender.get("types") or []))


def _hp(pokemon):
    fraction = pokemon.get("current_hp_fraction")
    if isinstance(fraction, (int, float)):
        return max(0, min(1, fraction))
    hp, maximum = pokemon.get("current_hp"), pokemon.get("max_hp")
    if isinstance(hp, (int, float)) and isinstance(maximum, (int, float)) and maximum > 0:
        return max(0, min(1, hp / maximum))
    return 1


def _board(observation, field):
    entries = observation.get(field)
    if not isinstance(entries, list):
        return [{}, {}]
    return [entries[i] if i < len(entries) and isinstance(entries[i], dict) else {}
            for i in range(2)]


def _choices(options):
    for index, option in enumerate(options):
        for target in option.get("targets") or [None]:
            yield {"option": index, "target": target}


def _attack(option, move, target, attacker, ally, foes):
    power = move.get("base_power") or option.get("base_power") or 0
    if not isinstance(power, (int, float)) or power <= 0:
        return (0, 0), 0
    move_type = _id(move.get("type") or option.get("move_type"))
    accuracy = move.get("accuracy", option.get("accuracy"))
    if isinstance(accuracy, (int, float)) and not isinstance(accuracy, bool):
        accuracy = accuracy / 100 if accuracy > 1 else accuracy
    else:
        accuracy = 1
    spread = _id(move.get("target") or option.get("target"))
    stab = 1.5 if move_type in map(_id, attacker.get("types") or []) else 1
    # A rough damage fraction for ranking, without hidden stats or exact KO claims.
    damage = 0.004 * power * stab * max(0, min(1, accuracy))
    if spread in {"alladjacent", "alladjacentfoes"}:
        hits = [bool(foe) and _hp(foe) > 0 for foe in foes]
        hits_ally = spread == "alladjacent" and bool(ally) and _hp(ally) > 0
        if sum(hits) + hits_ally > 1:
            damage *= 0.75
        return tuple(damage * _effectiveness(move_type, foe) if hit else 0
                     for hit, foe in zip(hits, foes)), (
                         damage * _effectiveness(move_type, ally) if hits_ally else 0)
    if target in (1, 2):
        hits = [0, 0]
        hits[target - 1] = damage * _effectiveness(move_type, foes[target - 1])
        return hits, 0
    return (0, 0), damage if target in (-1, -2) else 0


def rank_doubles(options, build, observation):
    """Return the best validated action, whether it is forced, and move estimates."""
    own = _board(observation, "active_pokemon")
    foes = _board(observation, "opponent_active_pokemon")
    hp = [_hp(foe) for foe in foes]
    available = observation.get("available_moves")
    available = available if isinstance(available, list) else []

    def evaluate(slot, answer):
        option = options[slot][answer["option"]]
        moves = available[slot] if slot < len(available) else None
        move = next((m for m in moves if isinstance(m, dict) and
                     _id(m.get("id")) == _id(option.get("move_id"))), {}) if isinstance(moves, list) else {}
        damage, friendly = _attack(option, move, answer["target"], own[slot], own[1 - slot], foes)
        # Prefer immediate progress to unmotivated switches and repeated stalling.
        utility = 0.02 if option["type"] == "move" else 0
        priority = move.get("priority", option.get("priority", 0))
        early_pressure = isinstance(priority, (int, float)) and priority > 0
        return damage, friendly, utility, early_pressure

    choices = [list(_choices(slot)) for slot in options]
    scored = [[evaluate(slot, answer) for answer in choices[slot]] for slot in range(2)]
    damage_preview = []
    for slot, answers in enumerate(choices):
        moves = {}
        for answer, (damage, friendly, _, _) in zip(answers, scored[slot]):
            index = answer["option"]
            option = options[slot][index]
            if option["type"] != "move":
                continue
            targets = {
                str(i + 1): round(hit * 100, 1)
                for i, (hit, foe) in enumerate(zip(damage, foes))
                if foe and hp[i] > 0 and (hit > 0 or answer["target"] == i + 1)
            }
            if not targets:
                continue
            entry = moves.setdefault(index, {
                "option": index, "move_id": option["move_id"], "target_choices": [],
            })
            entry["target_choices"].append({
                "target": answer["target"],
                "estimated_foe_max_hp_pct": targets,
                "estimated_ally_max_hp_pct": round(friendly * 100, 1),
            })
        for entry in moves.values():
            hits = [
                (amount, int(foe))
                for choice in entry["target_choices"]
                for foe, amount in choice["estimated_foe_max_hp_pct"].items()
            ]
            highest = max(amount for amount, _ in hits)
            entry["highest_damage_foe_slots"] = sorted({
                foe for amount, foe in hits if amount == highest and amount > 0
            })
        damage_preview.append({"slot": slot, "moves": list(moves.values())})

    best_action, best_score, first_action, forced = None, float("-inf"), None, True
    for i, j in product(range(len(choices[0])), range(len(choices[1]))):
        try:
            action = build({"slot_0": choices[0][i], "slot_1": choices[1][j]})
        except InvalidChoice:
            continue
        if first_action is None:
            first_action = action
        forced = forced and action == first_action
        left, left_friendly, left_utility, left_priority = scored[0][i]
        right, right_friendly, right_utility, right_priority = scored[1][j]
        score = left_utility + right_utility - 1.5 * (left_friendly + right_friendly)
        for hit_left, hit_right, remaining, foe in zip(left, right, hp, foes):
            total = hit_left + hit_right
            score += min(total, remaining)
            if foe and 0 < remaining <= total:
                score += 0.55
                if (left_priority and hit_left >= remaining) or (right_priority and hit_right >= remaining):
                    score += 0.08
        if score > best_score:
            best_action, best_score = action, score
    return best_action, forced and best_action is not None, damage_preview
