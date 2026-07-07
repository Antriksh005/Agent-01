"""
memory.py -- crystallizing memory for the agent.

This is the agent's genuine differentiator, not a tutorial feature. Most
toy agents ask the LLM cold on every single question. This one LEARNS:
when a kind of question reliably gets solved by a particular tool, that
pairing crystallizes into a remembered rule that fires directly -- no LLM
call needed -- and the rule decays if it stops being reused.

The design is deliberately simple: a rule gains strength each time it's
confirmed, must cross a threshold before it's trusted, and fades without
reinforcement so stale rules don't linger. Reinforcement-and-decay is an old,
well-understood idea (it's how habits form); this is a small, honest
implementation of it for tool routing.

No LLM, no dependencies -- just the standard library.
"""
import json
import time
from pathlib import Path

FORMATION_THRESHOLD = 3     # a rule must be confirmed this many times before it fires
REINFORCE_DELTA = 0.2       # strength added per confirmation (capped at 1.0)
DECAY_FACTOR = 0.95         # strength multiplier applied on decay passes
FIRE_THRESHOLD = 0.3        # below this strength, a rule is too weak to trust


class CrystallizingMemory:
    """Remembers which tool reliably handles which kind of question.

    A "rule" maps a question-kind -> tool. Each rule tracks:
      evidence  : how many times this pairing was confirmed
      strength  : confidence in [0, 1], grows on use, decays without it
    A rule only FIRES (is trusted to skip the LLM) once it has enough
    evidence AND enough strength.
    """

    def __init__(self, path: str = "agent_memory.json"):
        self.path = Path(path)
        self.rules: dict[str, dict] = {}
        self._load()

    def observe(self, question_kind: str, tool: str) -> None:
        """Record that `tool` successfully handled a `question_kind` question.
        Reinforces the rule if it exists, or starts a new proto-rule."""
        key = f"{question_kind}->{tool}"
        rule = self.rules.get(key)
        if rule is None:
            self.rules[key] = {"kind": question_kind, "tool": tool,
                               "evidence": 1, "strength": REINFORCE_DELTA}
        else:
            rule["evidence"] += 1
            rule["strength"] = min(1.0, rule["strength"] + REINFORCE_DELTA)
        self._save()

    def recall(self, question_kind: str) -> str | None:
        """If a crystallized rule for this question-kind is trusted, return
        its tool -- so the agent can skip the LLM entirely. Otherwise None
        (meaning: not learned yet, fall back to asking the LLM)."""
        best_tool, best_strength = None, 0.0
        for rule in self.rules.values():
            if rule["kind"] != question_kind:
                continue
            trusted = rule["evidence"] >= FORMATION_THRESHOLD and rule["strength"] >= FIRE_THRESHOLD
            if trusted and rule["strength"] > best_strength:
                best_tool, best_strength = rule["tool"], rule["strength"]
        return best_tool

    def decay(self) -> None:
        """Fade all rules slightly; drop any that have withered away. Call
        this periodically so rules that stop being reused lose trust."""
        dead = []
        for key, rule in self.rules.items():
            rule["strength"] *= DECAY_FACTOR
            if rule["strength"] < 0.01 and rule["evidence"] < FORMATION_THRESHOLD:
                dead.append(key)
        for key in dead:
            del self.rules[key]
        self._save()

    def _load(self) -> None:
        if self.path.exists():
            self.rules = json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self) -> None:
        self.path.write_text(json.dumps(self.rules, indent=2), encoding="utf-8")
