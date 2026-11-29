"""Build and run the multi-agent graph.

    python main.py                         # runs the demo queries (mock mode if no API key)
    python main.py "How many sick days do I get?"
    python main.py --mock "convert 10 km to mi"
    python main.py --mermaid               # print the graph as a Mermaid diagram
"""
from __future__ import annotations

import argparse
import os

from agents import RELEVANCE_THRESHOLD, make_nodes
from graph import (END, FallbackEdge, Graph, LoopEdge, RouterEdge, StaticEdge, ThresholdEdge)
from llm import MODELS, ClaudeLLM, MockLLM

DEMO_QUERIES = [
    "How many days of annual leave can I carry over?",   # router -> rag (score high) -> writer <-> critic
    "What's the latest news about the James Webb telescope?",  # router -> web_researcher
    "What is our policy on quantum teleportation pods?", # router -> rag (score low) -> web_researcher
    "convert 42 km to mi",                               # router -> tool_agent -> writer
    "Calculate the meaning of life",                     # router -> tool_agent (fails) -> web_researcher
    "hello",                                             # router -> chitchat -> end
]


def build_graph(llm) -> Graph:
    g = Graph(entry="router")
    for name, fn in make_nodes(llm).items():
        g.add_node(name, fn)

    # 1. RouterEdge: semantic branch on the LLM's classification
    g.add_edge(RouterEdge("router", route=lambda s: s.get("route"), default="rag", mapping={
        "knowledge": "rag", "math": "tool_agent", "research": "web_researcher", "chitchat": "chitchat"}))
    # 2. ThresholdEdge: numeric gate on retrieval relevance - weak retrieval falls back to the web
    g.add_edge(ThresholdEdge("rag", metric=lambda s: s.get("retrieval_score", 0.0), threshold=RELEVANCE_THRESHOLD,
                             above="writer", below="web_researcher"))
    # 3. FallbackEdge: if the tool agent errors (no tool applies, tool raised), try web research instead
    g.add_edge(FallbackEdge("tool_agent", on_success="writer", on_error="web_researcher"))
    g.add_edge(FallbackEdge("web_researcher", on_success="writer", on_error=END))
    # 4. StaticEdges: fixed hand-offs
    g.add_edge(StaticEdge("chitchat", END))
    g.add_edge(StaticEdge("writer", "critic"))
    # 5. LoopEdge: critic sends the draft back to the writer, at most twice
    g.add_edge(LoopEdge("critic", condition=lambda s: not s.get("approved"), back_to="writer", exit_to=END,
                        max_iters=2, counter="revisions"))
    return g


def run(graph: Graph, query: str) -> dict:
    print(f"\n{'=' * 80}\nQUERY: {query}\n{'-' * 80}")

    def show(step):
        model = MODELS.get(step["node"], "")
        print(f"  {step['node']:<15} [{model:<17}] --{step['edge']:<9}--> {step['to']:<15} ({step['why']})")

    state = graph.run({"query": query}, on_step=show)
    print(f"{'-' * 80}\nANSWER:\n{state.get('answer') or '(no answer)'}")
    return state


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("query", nargs="*")
    p.add_argument("--mock", action="store_true", help="run offline with the deterministic mock LLM")
    p.add_argument("--mermaid", action="store_true", help="print the graph as Mermaid and exit")
    args = p.parse_args()

    use_mock = args.mock or not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
    llm = MockLLM() if use_mock else ClaudeLLM()
    graph = build_graph(llm)
    if args.mermaid:
        print(graph.to_mermaid())
        return
    print(f"Mode: {'MOCK (offline)' if use_mock else 'Claude API'}")
    for q in ([" ".join(args.query)] if args.query else DEMO_QUERIES):
        run(graph, q)


if __name__ == "__main__":
    main()
