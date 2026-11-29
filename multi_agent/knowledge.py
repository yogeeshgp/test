"""A tiny in-memory knowledge base with a pure-Python TF-IDF retriever (the "R" in RAG).

Swap `Retriever` for a vector store (pgvector, Chroma, ...) in a real system; the
interface (`search(query, k) -> list[Hit]`) stays the same.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

DOCUMENTS = {
    "Company leave policy": (
        "Full-time employees accrue 1.5 days of paid annual leave per month, up to 18 days a year. "
        "Unused leave of up to 5 days can be carried over into the next calendar year. "
        "Sick leave is separate: 10 paid days per year, and a doctor's note is required after 3 consecutive days."
    ),
    "Expense reimbursement policy": (
        "Business expenses must be submitted within 30 days with an itemised receipt. "
        "Meals while travelling are reimbursed up to 60 USD per day. Economy class is required for flights under "
        "6 hours. Manager approval is needed for any single expense above 500 USD."
    ),
    "Remote work guidelines": (
        "Employees may work remotely up to 3 days per week with manager agreement. Core collaboration hours are "
        "10:00 to 15:00 local time. A home-office stipend of 300 USD per year covers equipment and internet."
    ),
    "IT security basics": (
        "Passwords must be at least 14 characters and rotated only when compromise is suspected. Multi-factor "
        "authentication is mandatory for email, VPN and source control. Report phishing to security@ within 1 hour."
    ),
}

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set("a an the of to and or for in on is are be with up per by any at as it its can do does how what "
            "much many i my we our you your".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@dataclass
class Hit:
    title: str
    text: str
    score: float


class Retriever:
    def __init__(self, docs: dict[str, str]):
        self.docs = docs
        self.tf = {title: Counter(tokenize(title + " " + body)) for title, body in docs.items()}
        df = Counter(term for counts in self.tf.values() for term in counts)
        n = len(docs)
        self.idf = {term: math.log((1 + n) / (1 + c)) + 1 for term, c in df.items()}
        self.norm = {t: math.sqrt(sum((c * self.idf[w]) ** 2 for w, c in counts.items()))
                     for t, counts in self.tf.items()}

    def search(self, query: str, k: int = 2) -> list[Hit]:
        q = Counter(tokenize(query))
        qn = math.sqrt(sum((c * self.idf.get(w, 0)) ** 2 for w, c in q.items())) or 1.0
        hits = []
        for title, counts in self.tf.items():
            dot = sum(qc * self.idf.get(w, 0) * counts.get(w, 0) * self.idf.get(w, 0) for w, qc in q.items())
            hits.append(Hit(title, self.docs[title], dot / (qn * self.norm[title])))
        return sorted(hits, key=lambda h: h.score, reverse=True)[:k]
