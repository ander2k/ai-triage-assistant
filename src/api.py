from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.classifier import TicketClassifier
from src.rag import SimpleRetriever, answer_with_evidence

app = FastAPI(title="AI Triage Assistant", version="0.1.0")

TRAIN_TEXTS = [
    "impressora de rede nao imprime etiqueta",
    "usuario sem acesso ao sistema e bloqueado no dominio",
    "computador reiniciando sozinho com tela azul",
    "solicitacao de troca de toner e papel",
    "redefinir senha de email corporativo",
    "lentidao severa no wifi do setor",
]
TRAIN_LABELS = [
    "impressao",
    "acesso",
    "hardware",
    "impressao",
    "acesso",
    "rede",
]

classifier = TicketClassifier()
classifier.fit(TRAIN_TEXTS, TRAIN_LABELS)

docs_dir = Path("data/docs")
documents = {
    p.name: p.read_text(encoding="utf-8")
    for p in docs_dir.glob("*.md")
} if docs_dir.exists() else {}
retriever = SimpleRetriever(documents)


class TriageRequest(BaseModel):
    text: str = Field(..., min_length=3)


@app.post("/triage")
def triage(payload: TriageRequest) -> dict:
    pred = classifier.predict(payload.text)
    rag_resp = answer_with_evidence(payload.text, retriever)
    return {
        "classification": {"label": pred.label, "confidence": pred.confidence},
        "knowledge_check": rag_resp,
    }
