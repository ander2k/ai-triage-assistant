from src.classifier import TicketClassifier
from src.rag import SimpleRetriever, answer_with_evidence


def test_classifier_predicts_category():
    clf = TicketClassifier()
    clf.fit(
        ["nao consigo logar no sistema", "impressora sem tinta"],
        ["acesso", "impressao"],
    )
    res = clf.predict("resetar senha de acesso")
    assert res.label in {"acesso", "impressao"}
    assert 0.0 <= res.confidence <= 1.0


def test_rag_abstains_when_no_evidence():
    retriever = SimpleRetriever({"guia.md": "Procedimento de backup diario as 02h."})
    resp = answer_with_evidence("qual a aliquota de imposto municipal?", retriever)
    assert resp["grounded"] is False
