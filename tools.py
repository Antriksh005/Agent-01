"""
The tools -- each one a plain Python function the agent can call.

A tool is just a normal function. The "agent" part is that an LLM decides
WHEN to call it and WITH WHAT arguments; the function itself is ordinary,
testable code.

Why tools at all: LLMs are famously bad at exact arithmetic and counting
(they predict tokens, they don't compute), and they can't see your files.
A tool fixes each of those -- the LLM recognizes "this needs math / a file /
a count" and hands off to real code that gets it exactly right.
"""


def calculator(expression: str) -> str:
    """Evaluates a basic arithmetic expression like '847 * 23' or '(5+2)/7'.

    Only allows digits, spaces, and + - * / ( ) . -- nothing else executes.
    This restriction matters: eval() on arbitrary text is a real security
    hole (it would run ANY Python code, not just math). We only allow it
    here because we've locked the character set down first.
    """
    allowed_chars = set("0123456789+-*/(). ")
    if not set(expression) <= allowed_chars:
        return f"error: '{expression}' contains characters that aren't basic arithmetic"

    try:
        result = eval(expression)
    except Exception as e:
        return f"error: could not evaluate '{expression}': {e}"

    return str(result)


def read_file(path: str) -> str:
    """Reads a text file and returns its contents (first 500 chars, so one
    big file can't flood the LLM's context window).

    A completely different KIND of tool than calculator: no computation,
    just fetching real information the LLM doesn't have. Having two very
    different tools is the point -- it proves the LLM is actually choosing
    based on what the question needs, not just always reaching for the one
    tool it has.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            content = f.read(500)
        return content if content else "error: file is empty"
    except FileNotFoundError:
        return f"error: no file found at '{path}'"
    except Exception as e:
        return f"error: could not read '{path}': {e}"


def word_count(text: str) -> str:
    """Counts words in a piece of text.

    Third distinct KIND of tool: not computation (calculator), not fetching
    external info (read_file) -- this one ANALYZES text the LLM already has
    in front of it. A real reason this tool exists: LLMs are also famously
    bad at exact counting (ask one "how many words in this paragraph" and
    it often guesses wrong), same class of weakness as arithmetic.
    """
    words = text.split()
    return str(len(words))


if __name__ == "__main__":
    # test it directly, no LLM involved yet -- prove the tool itself is correct
    # before we ever let an LLM decide when to call it
    print(calculator("847 * 23"))          # expect: 19481
    print(calculator("(5 + 2) / 7"))       # expect: 1.0
    print(calculator("2 ** 10"))           # ACTUALLY 1024, not an error -- ** is two
                                            # allowed '*' chars in a row, the whitelist
                                            # doesn't catch it. Harmless (still just math),
                                            # but my earlier comment claiming "error" was
                                            # wrong -- always run it, don't trust the comment.
    print(calculator("import os"))         # expect: error (blocked, not arithmetic)
    print(read_file("tools.py")[:60])      # expect: the start of this very file's docstring
    print(read_file("nonexistent.txt"))    # expect: error, file not found
    print(word_count("the quick brown fox jumps"))  # expect: 5
