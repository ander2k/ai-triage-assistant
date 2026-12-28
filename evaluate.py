from pathlib import Path
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.api import TRAIN_LABELS, TRAIN_TEXTS
from src.classifier import TicketClassifier


def main() -> None:
    X = np.array(TRAIN_TEXTS)
    y = np.array(TRAIN_LABELS)

    # Validação cruzada estratificada (adequada para bases pequenas)
    cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
    base_clf = TicketClassifier().pipeline

    y_pred = cross_val_predict(base_clf, X, y, cv=cv)

    labels = sorted(list(set(y)))
    cm = confusion_matrix(y, y_pred, labels=labels)

    print("=== Relatório de Classificação (CV) ===")
    print(classification_report(y, y_pred, labels=labels, zero_division=0))

    print("=== Matriz de Confusão (linhas = real, colunas = previsto) ===")
    print("Classes:", labels)
    print(cm)

    # Opcional: salva imagem da matriz de confusão se matplotlib estiver instalado
    try:
        import matplotlib.pyplot as plt

        out_dir = Path("reports")
        out_dir.mkdir(parents=True, exist_ok=True)

        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.set_yticklabels(labels)
        ax.set_xlabel("Previsto")
        ax.set_ylabel("Real")
        ax.set_title("Matriz de Confusão — AI Triage Assistant")

        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")

        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        output_path = out_dir / "confusion_matrix.png"
        fig.savefig(output_path, dpi=150)
        print(f"\nImagem salva em: {output_path}")
    except ImportError:
        print("\nDica: instale matplotlib para gerar reports/confusion_matrix.png.")


if __name__ == "__main__":
    main()
