"""
Tests for the crystallizing memory.

Run directly:  python test_memory.py

No test framework needed -- plain asserts, so anyone can read exactly what
behavior is being guaranteed. Each test states the property it checks.
"""
import os

from memory import CrystallizingMemory, FORMATION_THRESHOLD

TEST_PATH = "test_memory.json"


def fresh_memory() -> CrystallizingMemory:
    if os.path.exists(TEST_PATH):
        os.remove(TEST_PATH)
    return CrystallizingMemory(TEST_PATH)


passed = 0


def check(name: str, condition: bool) -> None:
    global passed
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {name}")
    assert condition, f"FAILED: {name}"
    passed += 1


def test_unlearned_kind_recalls_nothing():
    mem = fresh_memory()
    check("an unlearned question-kind recalls nothing",
          mem.recall("arithmetic_question") is None)


def test_crystallizes_only_after_enough_evidence():
    mem = fresh_memory()
    # below the threshold, the rule exists but is NOT yet trusted to fire
    for _ in range(FORMATION_THRESHOLD - 1):
        mem.observe("arithmetic_question", "calculator")
    check("does not fire before FORMATION_THRESHOLD confirmations",
          mem.recall("arithmetic_question") is None)
    # the confirmation that crosses the threshold makes it fire
    mem.observe("arithmetic_question", "calculator")
    check("fires once FORMATION_THRESHOLD is reached",
          mem.recall("arithmetic_question") == "calculator")


def test_different_kinds_are_independent():
    mem = fresh_memory()
    for _ in range(FORMATION_THRESHOLD):
        mem.observe("arithmetic_question", "calculator")
    check("a learned kind does not leak into an unrelated kind",
          mem.recall("word_count_question") is None)


def test_decay_makes_unused_rules_go_dormant():
    mem = fresh_memory()
    for _ in range(FORMATION_THRESHOLD):
        mem.observe("arithmetic_question", "calculator")
    check("rule fires while fresh", mem.recall("arithmetic_question") == "calculator")
    for _ in range(40):
        mem.decay()
    check("rule stops firing after heavy decay with no reuse",
          mem.recall("arithmetic_question") is None)


def test_persists_across_reload():
    mem = fresh_memory()
    for _ in range(FORMATION_THRESHOLD):
        mem.observe("arithmetic_question", "calculator")
    # a brand-new instance reading the same file must remember -- this is the
    # "survives a process restart" guarantee, tested without a real restart
    reloaded = CrystallizingMemory(TEST_PATH)
    check("a learned rule survives being reloaded from disk",
          reloaded.recall("arithmetic_question") == "calculator")


if __name__ == "__main__":
    print("=== crystallizing memory tests ===")
    test_unlearned_kind_recalls_nothing()
    test_crystallizes_only_after_enough_evidence()
    test_different_kinds_are_independent()
    test_decay_makes_unused_rules_go_dormant()
    test_persists_across_reload()

    if os.path.exists(TEST_PATH):
        os.remove(TEST_PATH)

    print(f"\n{passed}/{passed} checks passed")
