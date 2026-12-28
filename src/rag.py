from dataclasses import dataclass
import re


@dataclass
class RetrievedChunk:
    source: str
    score: float
    excerpt: str


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-zà-ú0-9_]{3,}", text.lower()))


class SimpleRetriever:
    def __init__(self, documents: dict[str, str]) -> None:
        self.documents = documents

    def query(self, question: str, top_k: int = 2) -> list[RetrievedChunk]:
        q_tokens = _tokenize(question)
        if not q_tokens:
            return []

        scored: list[RetrievedChunk] = []
        for source, content in self.documents.items():
            paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
            for p in paragraphs:
                p_tokens = _tokenize(p)
                if not p_tokens:
                    continue
                overlap = len(q_tokens & p_tokens) / len(q_tokens)
                if overlap > 0:
                    scored.append(
                        RetrievedChunk(
                            source=source,
                            score=round(overlap, 4),
                            excerpt=p[:300],
                        )
                    )

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]


def answer_with_evidence(question: str, retriever: SimpleRetriever, min_score: float = 0.25) -> dict:
    chunks = retriever.query(question, top_k=2)
    if not chunks or chunks[0].score < min_score:
        return {
            "answer": "Não encontrei evidência suficiente na base documental para responder com segurança.",
            "grounded": False,
            "sources": [],
        }

    return {
        "answer": f"Com base em {chunks[0].source}: {chunks[0].excerpt}",
        "grounded": True,
        "sources": [{"source": c.source, "score": c.score} for c in chunks],
    }
