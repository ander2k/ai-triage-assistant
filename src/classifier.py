from dataclasses import dataclass
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


@dataclass
class PredictionResult:
    label: str
    confidence: float


class TicketClassifier:
    def __init__(self) -> None:
        self.pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
                ("clf", LogisticRegression(max_iter=1000)),
            ]
        )
        self.is_fitted = False

    def fit(self, texts: list[str], labels: list[str]) -> None:
        self.pipeline.fit(texts, labels)
        self.is_fitted = True

    def predict(self, text: str) -> PredictionResult:
        if not self.is_fitted:
            raise RuntimeError("Modelo ainda não foi treinado.")
        probs = self.pipeline.predict_proba([text])[0]
        idx = int(probs.argmax())
        label = str(self.pipeline.classes_[idx])
        return PredictionResult(label=label, confidence=round(float(probs[idx]), 4))
