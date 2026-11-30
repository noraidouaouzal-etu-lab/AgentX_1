\# Legal RAG (`legal\_rag`)



Module d'analyse juridique par RAG (Retrieval-Augmented Generation) pour le projet \*\*AgentX\_1\*\*.

Il reçoit une clause contractuelle à risque, recherche les textes juridiques pertinents dans ChromaDB, puis génère une explication sourcée et une proposition de reformulation via un LLM remplaçable (Gemini par défaut).



\## Architecture



\- `schemas/` : validation stricte des entrées (`ClauseInput`) et sorties (`ClauseAnalysis`), garantie `insufficient\_sources` (aucune source inventée).

\- `config/` : configuration centralisée via variables d'environnement (aucun secret stocké).

\- `ingestion/` : lecture `.pdf`, `.txt`, `.md` et découpage par Article / Section / Clause avec métadonnées (`source\_type`, `language`, `jurisdiction`).

\- `indexer/` : vectorisation multilingue (`paraphrase-multilingual-MiniLM-L12-v2`) et stockage ChromaDB (distance cosinus).

\- `retriever/` : recherche sémantique avec score normalisé `\[0, 1]`, filtrage par seuil `min\_score` et filtres métadonnées.

\- `llm/` : client `GeminiClient` isolé avec fallback automatique entre modèles.

\- `research\_agent/` : formulation de requête enrichie et signalement des sources de type `benchmark\_dataset`.

\- `drafting\_agent/` : génération JSON structurée uniquement si des sources fiables existent.

\- `evaluation/` : calcul de `Recall@K` et `Abstention Accuracy`.



\## Installation rapide



```powershell

python -m venv .venv

.\\.venv\\Scripts\\Activate.ps1

python -m pip install -r requirements.txt

Copy-Item .env.example .env

