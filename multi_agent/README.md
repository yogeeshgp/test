# Multi-agent graph demo

A small multi-agent system built on the Claude API. Each **node** is an agent with its own model, tools or
retrieval setup, and each **edge** uses a different kind of condition. The graph engine (`graph.py`) is about
150 lines of plain Python with no framework, so you can read exactly how routing works.

```mermaid
flowchart TD
    START((start)) --> router
    router -.->|"router: knowledge"| rag
    router -.->|"router: math"| tool_agent
    router -.->|"router: research"| web_researcher
    router -.->|"router: chitchat"| chitchat
    rag ==>|"threshold: >= 0.15"| writer
    rag ==>|"threshold: < 0.15"| web_researcher
    tool_agent -.->|"fallback: ok"| writer
    tool_agent -.->|"fallback: error"| web_researcher
    web_researcher -.->|"fallback: ok"| writer
    web_researcher -.->|"fallback: error"| END((end))
    chitchat -->|"static"| END((end))
    writer -->|"static"| critic
    critic -->|"loop: retry (max 2)"| writer
    critic -->|"loop: done"| END((end))
```

## Nodes: what kind of agent each one is

| Node | Model | What it shows |
|---|---|---|
| `router` | Claude Haiku 5.5 | **Structured output**: a Pydantic `Route` model through `messages.parse` |
| `rag` | Claude Sonnet 5.5 | **RAG**: a local TF-IDF retriever (`knowledge.py`), then document blocks with **citations** |
| `tool_agent` | Claude Sonnet 5.5 | **Function calling**: local Python tools (`calculate`, `convert_units`, `today`) run through the SDK tool runner |
| `web_researcher` | Claude Opus 5.5 | **Server-side tool**: `web_search`, which runs on Anthropic's side, with `pause_turn` handling |
| `chitchat` | Claude Haiku 5.5 | **Plain completion**: no tools, no retrieval |
| `writer` | Claude Opus 5.5 | **Adaptive thinking** at `high` effort to combine notes from the other agents |
| `critic` | Claude Haiku 5.5 | **LLM-as-judge**: a structured `Critique(approved, feedback)` |

## Edges: what kind of condition each one is

| Edge type | Where | Condition |
|---|---|---|
| `RouterEdge` | router → rag / tool_agent / web_researcher / chitchat | **Semantic**: branches on the label the LLM chose |
| `ThresholdEdge` | rag → writer / web_researcher | **Numeric**: falls back to the web when the retrieval score is below 0.15 |
| `FallbackEdge` | tool_agent → writer / web_researcher | **Error-based**: if the node raises (for example, no tool fits), it takes the other path |
| `LoopEdge` | critic → writer / end | **Bounded cycle**: retries while the draft isn't approved, at most 2 times |
| `StaticEdge` | writer → critic, chitchat → end | **Unconditional** hand-off |

## Run it

```bash
pip install -r requirements.txt

python main.py --mock                  # offline: the graph, retrieval and tools run for real; model replies are stubbed
export ANTHROPIC_API_KEY=...           # or ANTHROPIC_AUTH_TOKEN
python main.py                         # runs the six demo queries, one for each path
python main.py "How many sick days do I get?"
python main.py --mermaid               # print the graph diagram
```

Without an API key, `main.py` switches to mock mode automatically. Each run prints a trace showing every
step, the model used, the edge type, and why that edge picked its destination:

```
router          [claude-haiku-5-5 ] --router   --> rag             (label='knowledge')
rag             [claude-sonnet-5-5] --threshold--> writer          (score=0.55 >= 0.15)
writer          [claude-opus-5-5  ] --static   --> critic          (unconditional)
critic          [claude-haiku-5-5 ] --loop     --> writer          (retry 1/2)
```

## Notes

- Opus and Sonnet calls send `fallbacks: "default"` (beta `server-side-fallback-2026-07-01`). If a request
  is refused, the API re-runs it on a fallback model. Haiku has no server-side fallback.
- To add an agent: write a node function in `agents.py`, register it in `build_graph`, and give it one
  outgoing edge. To add a new kind of condition: subclass `Edge` and implement `next()` and `targets()`.
- `knowledge.py` stands in for a vector store. Replace `Retriever.search` with real embeddings in production.
