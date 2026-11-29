"""A tiny, framework-free state-graph engine.

Nodes are callables `fn(state) -> dict` whose return value is merged into the
shared state. Edges decide which node runs next. Five edge flavors:

    StaticEdge     always go to the same node
    RouterEdge     branch on a *semantic* label (here an LLM classification)
    ThresholdEdge  branch on a *numeric* score compared against a cutoff
    FallbackEdge   branch on whether the source node *failed*
    LoopEdge       a *cycle* back to an earlier node, bounded by a max-iterations guard
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

State = dict[str, Any]
END = "__end__"


class Edge:
    kind = "edge"

    def __init__(self, src: str):
        self.src = src

    def next(self, state: State) -> tuple[str, str]:
        """Return (destination, human-readable reason)."""
        raise NotImplementedError

    def targets(self) -> list[tuple[str, str]]:
        """(destination, label) pairs, used to draw the graph."""
        raise NotImplementedError


class StaticEdge(Edge):
    kind = "static"

    def __init__(self, src: str, dst: str):
        super().__init__(src)
        self.dst = dst

    def next(self, state):
        return self.dst, "unconditional"

    def targets(self):
        return [(self.dst, "")]


class RouterEdge(Edge):
    """Semantic routing: a function reads a label from state, a mapping picks the node."""
    kind = "router"

    def __init__(self, src: str, route: Callable[[State], str], mapping: dict[str, str], default: str):
        super().__init__(src)
        self.route, self.mapping, self.default = route, mapping, default

    def next(self, state):
        label = self.route(state)
        dst = self.mapping.get(label, self.default)
        return dst, f"label={label!r}"

    def targets(self):
        return [(d, k) for k, d in self.mapping.items()]


class ThresholdEdge(Edge):
    """Numeric condition: metric(state) >= threshold ? above : below."""
    kind = "threshold"

    def __init__(self, src: str, metric: Callable[[State], float], threshold: float, above: str, below: str):
        super().__init__(src)
        self.metric, self.threshold, self.above, self.below = metric, threshold, above, below

    def next(self, state):
        value = self.metric(state)
        ok = value >= self.threshold
        return (self.above if ok else self.below), f"score={value:.2f} {'>=' if ok else '<'} {self.threshold}"

    def targets(self):
        return [(self.above, f">= {self.threshold}"), (self.below, f"< {self.threshold}")]


class FallbackEdge(Edge):
    """Error handling: route elsewhere when the source node raised."""
    kind = "fallback"

    def __init__(self, src: str, on_success: str, on_error: str):
        super().__init__(src)
        self.on_success, self.on_error = on_success, on_error

    def next(self, state):
        err = state.get("last_error")
        if err:
            return self.on_error, f"error: {err}"
        return self.on_success, "success"

    def targets(self):
        return [(self.on_success, "ok"), (self.on_error, "error")]


class LoopEdge(Edge):
    """A guarded cycle: while condition holds and the counter is below max, loop back."""
    kind = "loop"

    def __init__(self, src: str, condition: Callable[[State], bool], back_to: str, exit_to: str,
                 max_iters: int, counter: str):
        super().__init__(src)
        self.condition, self.back_to, self.exit_to = condition, back_to, exit_to
        self.max_iters, self.counter = max_iters, counter

    def next(self, state):
        n = state.get(self.counter, 0)
        if self.condition(state) and n < self.max_iters:
            state[self.counter] = n + 1
            return self.back_to, f"retry {n + 1}/{self.max_iters}"
        if self.condition(state):
            return self.exit_to, f"max iterations ({self.max_iters}) reached"
        return self.exit_to, "condition satisfied"

    def targets(self):
        return [(self.back_to, f"retry (max {self.max_iters})"), (self.exit_to, "done")]


@dataclass
class Graph:
    entry: str
    nodes: dict[str, Callable[[State], dict]] = field(default_factory=dict)
    edges: dict[str, Edge] = field(default_factory=dict)
    max_steps: int = 25

    def add_node(self, name: str, fn: Callable[[State], dict]) -> "Graph":
        self.nodes[name] = fn
        return self

    def add_edge(self, edge: Edge) -> "Graph":
        if edge.src in self.edges:
            raise ValueError(f"node {edge.src!r} already has an outgoing edge")
        self.edges[edge.src] = edge
        return self

    def run(self, state: State, on_step: Callable[[dict], None] | None = None) -> State:
        state.setdefault("trace", [])
        current = self.entry
        for _ in range(self.max_steps):
            if current == END:
                return state
            state["last_error"] = None
            try:
                state.update(self.nodes[current](state) or {})
            except Exception as exc:  # a failing node is data for FallbackEdge, not a crash
                state["last_error"] = f"{type(exc).__name__}: {exc}"
            edge = self.edges.get(current)
            if edge is None:
                dst, reason = END, "no outgoing edge"
            else:
                dst, reason = edge.next(state)
            step = {"node": current, "edge": edge.kind if edge else "-", "to": dst, "why": reason,
                    "error": state["last_error"]}
            state["trace"].append(step)
            if on_step:
                on_step(step)
            current = dst
        raise RuntimeError(f"graph did not finish within {self.max_steps} steps")

    def to_mermaid(self) -> str:
        style = {"static": "-->", "router": "-.->", "threshold": "==>", "fallback": "-.->", "loop": "-->"}
        lines = ["flowchart TD", f"    START((start)) --> {self.entry}"]
        for edge in self.edges.values():
            for dst, label in edge.targets():
                d = "END((end))" if dst == END else dst
                arrow = style[edge.kind]
                tag = f"{edge.kind}: {label}" if label else edge.kind
                lines.append(f'    {edge.src} {arrow}|"{tag}"| {d}')
        return "\n".join(lines)
