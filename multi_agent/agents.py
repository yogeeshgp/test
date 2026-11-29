"""Agent nodes. Each takes the shared state and returns the keys it wants to update."""
from __future__ import annotations

from knowledge import DOCUMENTS, Retriever

RETRIEVER = Retriever(DOCUMENTS)
RELEVANCE_THRESHOLD = 0.15  # shared with the ThresholdEdge in main.py


def make_nodes(llm):
    def router(state):
        r = llm.classify(state["query"])
        return {"route": r.route, "route_reason": r.reason}

    def rag(state):
        hits = RETRIEVER.search(state["query"], k=2)
        top = hits[0].score if hits else 0.0
        out = {"retrieval_score": top, "retrieved": [h.title for h in hits]}
        if top >= RELEVANCE_THRESHOLD:  # only spend tokens when retrieval found something relevant
            answer, cited = llm.answer_with_docs(state["query"], hits)
            out |= {"notes": state.get("notes", []) + [answer], "sources": state.get("sources", []) + cited}
        return out

    def tool_agent(state):
        answer, calls = llm.run_tools(state["query"])
        return {"tool_calls": calls, "notes": state.get("notes", []) + [answer]}

    def web_researcher(state):
        answer, urls = llm.web_research(state["query"])
        return {"notes": state.get("notes", []) + [answer], "sources": state.get("sources", []) + urls}

    def chitchat(state):
        return {"answer": llm.chat(state["query"])}

    def writer(state):
        draft = llm.write(state["query"], "\n".join(state.get("notes", [])), state.get("sources", []),
                          state.get("feedback"))
        return {"answer": draft}

    def critic(state):
        c = llm.critique(state["query"], state["answer"], state.get("sources", []))
        return {"approved": c.approved, "feedback": c.feedback or None}

    return {"router": router, "rag": rag, "tool_agent": tool_agent, "web_researcher": web_researcher,
            "chitchat": chitchat, "writer": writer, "critic": critic}
