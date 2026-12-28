# AI Triage Assistant

Projeto acadêmico de Inteligência Artificial aplicado à triagem de chamados/textos, combinando **classificação supervisionada** (baseline interpretável) com **recuperação documental com abstenção** (anti-alucinação).

## Arquitetura
- **Classificação (`src/classifier.py`)**: pipeline com `TF-IDF` (unigramas e bigramas) + `LogisticRegression` para classificar solicitações em categorias (`acesso`, `impressao`, `hardware`, `rede`) com score de confiança.
- **Recuperação Documental (`src/rag.py`)**: busca lexical sobre documentos locais (`data/docs/*.md`) com limiar mínimo de evidência (`min_score = 0.25`). Quando não há suporte suficiente, o sistema se abstém de responder.
- **API (`src/api.py`)**: endpoint `POST /triage` construído com FastAPI.
- **Testes (`tests/test_pipeline.py`)**: validação automatizada com `pytest`.

## Estrutura do projeto
```text
ai-triage-assistant/
├── data/
│   └── docs/
│       └── politica_atendimento.md
├── src/
│   ├── __init__.py
│   ├── api.py
│   ├── classifier.py
│   └── rag.py
├── tests/
│   └── test_pipeline.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Como executar localmente
```bash
git clone [https://github.com/ander2k/ai-triage-assistant.git](https://github.com/ander2k/ai-triage-assistant.git)
cd ai-triage-assistant
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
pytest -v
uvicorn src.api:app --reload
```

Depois de subir a API, acesse a documentação interativa em `http://127.0.0.1:8000/docs` e teste o endpoint `POST /triage`.

## Exemplo de requisição e resposta
**Requisição (`POST /triage`):**
```json
{
  "text": "impressora de rede nao imprime etiqueta"
}
```

**Resposta:**
```json
{
  "classification": {
    "label": "impressao",
    "confidence": 0.4123
  },
  "knowledge_check": {
    "answer": "Com base em politica_atendimento.md: ...",
    "grounded": true,
    "sources": [
      {
        "source": "politica_atendimento.md",
        "score": 0.4
      }
    ]
  }
}
```

## Governança, limitações e próximos passos
- **Baseline inicial:** o conjunto de treino embutido em `src/api.py` é ilustrativo. Para uso real, deve ser substituído por uma base rotulada com validação cruzada e métricas (precisão, recall, F1 e matriz de confusão).
- **Prevenção de alucinação:** o mecanismo de abstenção evita respostas sem lastro documental.
- **Evoluções futuras:** substituir a busca lexical por busca híbrida (BM25 + embeddings), adicionar logs de auditoria e criar um script de avaliação (`evaluate.py`).
