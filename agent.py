"""
The orchestrator loop -- the actual agent.

The loop: PERCEIVE -> RECALL -> REASON -> ACT -> OBSERVE -> LEARN, repeat.

Uses gemma2:2b through Ollama -- no API key, no cost, no cloud.

The LLM does NOT call the tools directly -- it can't, it's just text
prediction. Instead, we ask it to output a specific, parseable line of text
when it wants to use a tool; this Python code reads that line and actually
calls the function, then uses the real result. This text-based protocol is
the same idea as the "ReAct" pattern that early agent systems used, before
structured "function calling" APIs made the handshake more robust.
"""
import json
import re
import urllib.request

from tools import calculator, read_file, word_count
from memory import CrystallizingMemory

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
MODEL = "gemma2:2b"

# the agent's learned memory -- persists to disk between runs
MEMORY = CrystallizingMemory("agent_memory.json")


def classify_kind(question: str) -> str:
    """Cheap, LLM-free classifier of what KIND of question this is. This is
    the 'instinct' layer: a fast heuristic that runs before any expensive
    reasoning, so memory can be keyed on question-kind. Deliberately simple
    -- it doesn't need to be smart, just consistent."""
    q = question.lower()
    if any(c.isdigit() for c in q) and any(op in q for op in ("+", "-", "*", "/", "times", "plus", "minus", "divided")):
        return "arithmetic_question"
    if "how many words" in q or "word count" in q:
        return "word_count_question"
    if ".py" in q or ".txt" in q or "file" in q or "contain" in q:
        return "file_content_question"
    return "general_question"

# The ONLY tools the LLM is told exist. It cannot choose a tool that isn't
# described here, no matter what functions the Python files actually contain --
# the tool has to exist AND be described in the prompt for the LLM to use it.
TOOLS = {
    "calculator": calculator,
    "read_file": read_file,
    "word_count": word_count,
}

SYSTEM_PROMPT = """You are an agent with THREE tools:

1. calculator(expression) -- for arithmetic
2. read_file(path) -- for reading the contents of a file
3. word_count(text) -- for counting words in a piece of text

If the question needs one of these, respond with EXACTLY this format
(nothing else, no explanation):
TOOL_CALL: calculator("<expression>")
or
TOOL_CALL: read_file("<path>")
or
TOOL_CALL: word_count("<text>")

If none of the tools are needed, just answer normally in plain text.

Examples:
User: What is 847 times 23?
You: TOOL_CALL: calculator("847 * 23")

User: What does tools.py contain?
You: TOOL_CALL: read_file("tools.py")

User: How many words are in "the quick brown fox jumps"?
You: TOOL_CALL: word_count("the quick brown fox jumps")

User: What's the capital of France?
You: Paris.
"""


def ask_llm(prompt: str) -> str:
    """PERCEIVE + REASON: send the prompt to the LLM, get back its decision."""
    full_prompt = SYSTEM_PROMPT + "\n\nUser: " + prompt + "\nYou:"
    body = json.dumps({"model": MODEL, "prompt": full_prompt, "stream": False}).encode()
    req = urllib.request.Request(OLLAMA_URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode())["response"].strip()


def run_agent(user_question: str) -> str:
    print(f"\n[PERCEIVE] user asked: {user_question}")

    # CHEAP-BEFORE-EXPENSIVE: classify the question kind (no LLM), then check
    # if memory has already learned which tool reliably handles this kind.
    kind = classify_kind(user_question)
    remembered_tool = MEMORY.recall(kind)
    if remembered_tool:
        print(f"[MEMORY]   crystallized rule: {kind} -> {remembered_tool} "
              f"(routing with confidence, not re-guessing)")

    # REASON: ask the LLM what to do. If memory already knows the right tool,
    # tell the LLM directly instead of letting it re-decide -- this prevents
    # wrong-tool errors a small model can make (e.g. reaching for read_file
    # on a general-knowledge question that needs no tool at all).
    hint = ""
    if remembered_tool:
        hint = (f"\n\nNote: questions like this have reliably been solved with "
                f"the {remembered_tool} tool. Use it unless clearly inappropriate.")
    llm_response = ask_llm(user_question + hint)
    print(f"[REASON]   LLM said: {llm_response}")

    # Check if the LLM decided to use a tool, and WHICH one -- the regex now
    # matches any name in TOOLS, not just calculator. This is the parsing
    # half of the handshake: our code, not the LLM, decides what counts as
    # a valid tool call and dispatches to the real function.
    tool_names = "|".join(re.escape(name) for name in TOOLS)
    match = re.search(rf'TOOL_CALL:\s*({tool_names})\("([^"]+)"\)', llm_response)

    if match:
        tool_name, argument = match.group(1), match.group(2)
        print(f"[ACT]      calling {tool_name}({argument!r})")

        # ACT: actually run the real tool the LLM chose -- this is where
        # the agent touches the world, not just predicts text
        tool_function = TOOLS[tool_name]
        result = tool_function(argument)
        print(f"[OBSERVE]  tool returned: {result[:80]}{'...' if len(result) > 80 else ''}")

        # Don't present a failed tool call as if it were a confident answer.
        # If the tool returned an error, say so honestly instead of handing
        # back "error: no file found..." as though it answered the question.
        if result.startswith("error:"):
            return (f"I tried to use {tool_name} to answer this, but it failed "
                    f"({result}). I don't have a reliable answer.")

        # LEARN: a tool succeeded on this kind of question -- reinforce the
        # rule so next time memory can route confidently (and eventually
        # crystallize it after enough confirmations).
        MEMORY.observe(kind, tool_name)
        print(f"[LEARN]    reinforced rule: {kind} -> {tool_name}")

        return f"({tool_name}) -> {result}"
    else:
        # no tool needed -- the LLM's own answer IS the final answer
        return llm_response


if __name__ == "__main__":
    # start clean so the demo shows learning from scratch
    import os
    if os.path.exists("agent_memory.json"):
        os.remove("agent_memory.json")
        MEMORY.rules = {}

    print("\n########## Feeding it several arithmetic questions in a row.")
    print("########## Watch memory crystallize: after 3 confirmations, the")
    print("########## [MEMORY] line appears and it routes with confidence.\n")
    print(run_agent("What is 847 times 23?"))
    print(run_agent("What is 15 plus 27?"))
    print(run_agent("What is 100 divided by 4?"))
    print(run_agent("What is 9 times 9?"))   # by now the rule has crystallized

    print("\n########## A different kind -- learned separately.\n")
    print(run_agent('How many words are in "the quick brown fox jumps over the lazy dog"?'))
