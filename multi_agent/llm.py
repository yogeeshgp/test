"""Model layer. `ClaudeLLM` calls the Claude API; `MockLLM` has the same interface and runs offline.

Each node uses a different model / API feature:

    router         Haiku 5.5   structured output (Pydantic)          cheap, fast classification
    rag            Sonnet 5.5  document blocks + citations           grounded answers from retrieved docs
    tool_agent     Sonnet 5.5  tool runner with local Python tools   function calling
    web_researcher Opus 5.5    server-side web_search tool           tools that run on Anthropic's side
    chitchat       Haiku 5.5   plain completion                      no tools, no retrieval
    writer         Opus 5.5    adaptive thinking, high effort        careful synthesis
    critic         Haiku 5.5   structured output (Pydantic)          LLM-as-judge
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

import tools
from knowledge import Hit

MODELS = {
    "router": "claude-haiku-5-5",
    "rag": "claude-sonnet-5-5",
    "tool_agent": "claude-sonnet-5-5",
    "web_researcher": "claude-opus-5-5",
    "chitchat": "claude-haiku-5-5",
    "writer": "claude-opus-5-5",
    "critic": "claude-haiku-5-5",
}

# Opus 5.5 / Sonnet 5.5 can stop with stop_reason="refusal"; server-side fallbacks re-run the request on
# a fallback model chosen by refusal category. Haiku has no server-side fallback, so it is sent without.
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class Route(BaseModel):
    route: Literal["knowledge", "math", "research", "chitchat"] = Field(
        description="knowledge: company policy questions; math: calculations or unit conversions; "
                    "research: needs current/public web information; chitchat: greetings and small talk")
    reason: str


class Critique(BaseModel):
    approved: bool
    feedback: str = Field(description="What to fix if not approved; empty if approved")


class NoToolApplicable(RuntimeError):
    pass


# --------------------------------------------------------------------------------------------- real

class ClaudeLLM:
    mock = False

    def __init__(self):
        import anthropic
        self.client = anthropic.Anthropic()  # resolves ANTHROPIC_API_KEY / auth profile from env

    def _kw(self, model: str, effort: str) -> dict:
        kw = {"model": model, "max_tokens": 16000, "output_config": {"effort": effort}}
        if not model.startswith("claude-haiku"):
            kw |= {"betas": [FALLBACK_BETA], "fallbacks": "default"}
        return kw

    @staticmethod
    def _text(msg) -> str:
        if msg.stop_reason == "refusal":
            raise RuntimeError(f"model refused: {msg.stop_details}")
        return "".join(b.text for b in msg.content if b.type == "text").strip()

    def classify(self, query: str) -> Route:
        msg = self.client.beta.messages.parse(
            **self._kw(MODELS["router"], "low"),
            system="Classify the user's request into exactly one route.",
            messages=[{"role": "user", "content": query}],
            output_format=Route,
        )
        return msg.parsed_output

    def answer_with_docs(self, query: str, hits: list[Hit]) -> tuple[str, list[str]]:
        docs = [{"type": "document", "title": h.title, "citations": {"enabled": True},
                 "source": {"type": "text", "media_type": "text/plain", "data": h.text}} for h in hits]
        msg = self.client.beta.messages.create(
            **self._kw(MODELS["rag"], "low"),
            system="Answer only from the provided documents. If they don't contain the answer, say so.",
            messages=[{"role": "user", "content": [*docs, {"type": "text", "text": query}]}],
        )
        cited = sorted({c.document_title for b in msg.content if b.type == "text"
                        for c in (b.citations or []) if getattr(c, "document_title", None)})
        return self._text(msg), cited

    def run_tools(self, query: str) -> tuple[str, list[str]]:
        from anthropic import beta_tool
        calls: list[str] = []

        @beta_tool
        def calculate(expression: str) -> str:
            """Evaluate an arithmetic expression such as '(12.5 * 4) / 3'.

            Args:
                expression: The arithmetic expression to evaluate.
            """
            calls.append(f"calculate({expression!r})")
            return tools.calculate(expression)

        @beta_tool
        def convert_units(value: float, from_unit: str, to_unit: str) -> str:
            """Convert a value between km/mi, kg/lb, m/ft, or C/F.

            Args:
                value: The numeric value.
                from_unit: Source unit (km, mi, kg, lb, m, ft, C, F).
                to_unit: Target unit.
            """
            calls.append(f"convert_units({value}, {from_unit!r}, {to_unit!r})")
            return tools.convert_units(value, from_unit, to_unit)

        @beta_tool
        def today() -> str:
            """Return today's date (ISO 8601)."""
            calls.append("today()")
            return tools.today()

        runner = self.client.beta.messages.tool_runner(
            **self._kw(MODELS["tool_agent"], "low"),
            system="Use the tools for every calculation. If no tool fits the request, reply exactly NO_TOOL.",
            tools=[calculate, convert_units, today],
            messages=[{"role": "user", "content": query}],
        )
        final = None
        for final in runner:
            pass
        text = self._text(final)
        if not calls or text == "NO_TOOL":
            raise NoToolApplicable("no tool applies to this request")
        return text, calls

    def web_research(self, query: str) -> tuple[str, list[str]]:
        messages = [{"role": "user", "content": query}]
        while True:
            msg = self.client.beta.messages.create(
                **self._kw(MODELS["web_researcher"], "medium"),
                system="Research the question on the web and give a concise, sourced answer.",
                tools=[{"type": "web_search_20260209", "name": "web_search", "max_uses": 3}],
                messages=messages,
            )
            if msg.stop_reason != "pause_turn":
                break
            messages.append({"role": "assistant", "content": msg.content})
        sources = []
        for b in msg.content:
            if b.type == "web_search_tool_result" and isinstance(b.content, list):
                sources += [r.url for r in b.content if getattr(r, "url", None)]
        return self._text(msg), sources[:5]

    def chat(self, query: str) -> str:
        msg = self.client.beta.messages.create(
            **self._kw(MODELS["chitchat"], "low"),
            system="You are a friendly assistant. Reply in one or two sentences.",
            messages=[{"role": "user", "content": query}],
        )
        return self._text(msg)

    def write(self, query: str, context: str, sources: list[str], feedback: str | None) -> str:
        prompt = (f"Question: {query}\n\nResearch notes from other agents:\n{context}\n\n"
                  f"Sources: {', '.join(sources) or 'none'}\n\n"
                  "Write the final answer for the user in under 120 words. End with a 'Sources:' line "
                  "if any sources were given.")
        if feedback:
            prompt += f"\n\nA reviewer rejected your previous draft. Fix this: {feedback}"
        msg = self.client.beta.messages.create(
            **self._kw(MODELS["writer"], "high"),
            thinking={"type": "adaptive"},
            messages=[{"role": "user", "content": prompt}],
        )
        return self._text(msg)

    def critique(self, query: str, draft: str, sources: list[str]) -> Critique:
        msg = self.client.beta.messages.parse(
            **self._kw(MODELS["critic"], "low"),
            system="You review answers. Approve only if the draft directly answers the question, is under "
                   "120 words, and lists its sources when sources exist.",
            messages=[{"role": "user", "content":
                       f"Question: {query}\nAvailable sources: {sources or 'none'}\n\nDraft:\n{draft}"}],
            output_format=Critique,
        )
        return msg.parsed_output


# --------------------------------------------------------------------------------------------- mock

class MockLLM:
    """Deterministic stand-in so the graph, edges, retrieval and tools can be exercised without a key."""
    mock = True

    def classify(self, query: str) -> Route:
        q = query.lower()
        if re.search(r"\d\s*[-+*/^%]\s*\d|convert|how many (km|miles|kg|lb)", q):
            return Route(route="math", reason="contains arithmetic or a conversion")
        if re.search(r"\b(latest|news|current|today'?s|this week|who won|price of)\b", q):
            return Route(route="research", reason="needs fresh public information")
        if re.fullmatch(r"\s*(hi|hello|hey|thanks|thank you)[!. ]*", q):
            return Route(route="chitchat", reason="greeting")
        if q.startswith("calc"):
            return Route(route="math", reason="explicit calculation request")
        return Route(route="knowledge", reason="looks like an internal-policy question")

    def answer_with_docs(self, query, hits):
        top = hits[0]
        terms = set(re.findall(r"[a-z]+", query.lower())) - {"what", "how", "the", "is", "a", "do", "i"}
        sentences = re.split(r"(?<=\.)\s+", top.text)
        best = max(sentences, key=lambda s: len(terms & set(re.findall(r"[a-z]+", s.lower()))))
        return f"[mock rag] {best}", [top.title]

    def run_tools(self, query):
        m = re.search(r"convert\s+([\d.]+)\s*([a-z]+)\s+to\s+([a-z]+)", query, re.I)
        if m:
            return f"[mock tools] {tools.convert_units(float(m[1]), m[2], m[3])}", [
                f"convert_units({m[1]}, {m[2]!r}, {m[3]!r})"]
        m = re.search(r"[\d.\s()+\-*/%]*\d[\d.\s()+\-*/%]*", query)
        expr = (m[0].strip() if m else "")
        if not re.search(r"[-+*/%]", expr):
            raise NoToolApplicable("no tool applies to this request")
        return f"[mock tools] {expr} = {tools.calculate(expr)}", [f"calculate({expr!r})"]

    def web_research(self, query):
        return f"[mock web] (would run the web_search server tool for: {query!r})", ["https://example.com/search"]

    def chat(self, query):
        return "[mock chat] Hello! Ask me about company policy, a calculation, or something current."

    def write(self, query, context, sources, feedback):
        body = f"[mock writer] {context.splitlines()[-1] if context else ''}"
        if feedback and sources:  # first draft deliberately forgets sources so the critic loop fires
            body += f"\nSources: {', '.join(sources)}"
        return body

    def critique(self, query, draft, sources):
        if sources and "Sources:" not in draft:
            return Critique(approved=False, feedback="List the sources you used.")
        return Critique(approved=True, feedback="")
