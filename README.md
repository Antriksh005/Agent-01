# Learning Agent

A small AI agent that **learns which tool to use for which kind of question** — and remembers it across restarts.

Most agents ask the language model to re-decide everything from scratch, every single call. I wanted one with a memory that *crystallizes*: when a kind of question reliably gets solved by a particular tool, that pairing hardens into a remembered rule the agent routes with confidence — and rules fade if they stop being useful. Repetition builds trust, disuse lets it decay, roughly the way habits form.

Runs entirely on a small local model (`gemma2:2b` via [Ollama](https://ollama.com)) — no API keys, no cloud, no cost. Clone it and it runs.

## The loop

Given a question, the agent runs:

1. **Perceive** — read the question.
2. **Recall (cheap)** — classify the *kind* of question and check memory: has a tool reliably handled this kind before? If so, route with confidence.
3. **Reason** — ask the local LLM what to do (which tool, with what input).
4. **Act** — run the real tool (plain Python functions — a calculator, a file reader, a word counter).
5. **Observe** — capture the result. If the tool failed, say so honestly instead of passing an error off as an answer.
6. **Learn** — on success, reinforce the rule. After enough confirmations, it crystallizes.

Memory persists to `agent_memory.json` and survives a full process restart — the agent doesn't start from zero every run.

## The three tools

| Tool | What it does | Why it exists |
|------|--------------|---------------|
| `calculator` | evaluates basic arithmetic | LLMs are bad at exact math; a tool gets it right every time |
| `read_file` | reads a text file's contents | fetches real information the LLM doesn't have |
| `word_count` | counts words in text | LLMs are also bad at exact counting |

Tools are just Python functions in `tools.py`. Adding one: write the function, list it in the agent's prompt. That's the whole extension model.

## Run it

**Prerequisites:** [Ollama](https://ollama.com) installed and running, with the model pulled:

```
ollama pull gemma2:2b
```

Then:

```
python agent.py
```

Feed it a few arithmetic questions and, after three confirmations, the `[MEMORY]` line appears — the rule has crystallized.

No pip dependencies; everything is standard library.

## Project layout

```
agent.py        the orchestrator loop (perceive -> recall -> reason -> act -> observe -> learn)
tools.py        the tools, as plain Python functions
memory.py       the crystallizing memory (reinforce on use, decay without, persist to disk)
test_memory.py  property tests for the memory (python test_memory.py)
```

## Honest scope

Built from scratch to be readable end to end, not hidden behind a framework — it's the real skeleton every agent framework wraps, plus a learning-memory layer.

It's not a production system. The tool-call handshake uses text parsing, and a small local model sometimes mis-formats it — a visible limitation, and exactly why production stacks use structured function-calling APIs. On a memory hit it currently routes with confidence but still calls the LLM; fully skipping the model for known patterns is a next step, not a claim I'm making yet.

## License

MIT — see [LICENSE](LICENSE).
