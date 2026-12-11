# AgentX_1 — Assistant intelligent de rédaction et de revue contractuelle

## 1. Présentation du projet

**AgentX_1** est un assistant intelligent destiné à faciliter l'analyse, la compréhension et la revue de contrats à partir de documents PDF.

Le système combine des agents spécialisés, des mécanismes d'analyse des risques et une base de connaissances juridiques afin de produire une analyse structurée et traçable.

Le projet s'appuie notamment sur le **Dahir des Obligations et des Contrats (D.O.C.) marocain** pour la recherche juridique.

## 2. Fonctionnalités principales

- Extraction du texte des contrats PDF.
- Identification et structuration des clauses contractuelles.
- Compréhension des éléments du contrat : parties, dates, montants et obligations.
- Détection des risques contractuels.
- Évaluation et classification des risques.
- Recherche juridique à partir de la base documentaire.
- Analyse de la pertinence des sources juridiques récupérées.
- Génération de propositions d'analyse et d'assistance à la rédaction.
- Vérification de la couverture de l'analyse et signalement des cas nécessitant une intervention humaine.

## 3. Architecture du système

Le projet adopte une architecture multi-agents orchestrée.

L'orchestrateur coordonne les outils spécialisés et suit l'exécution des tâches à travers plusieurs phases :

1. Extraction du document PDF.
2. Compréhension et structuration du contrat.
3. Préparation des clauses à analyser.
4. Détection des risques contractuels.
5. Évaluation des risques.
6. Recherche et analyse juridique pour les clauses.
7. Vérification de la couverture et génération du résultat final.

L'Agent Loop utilise un registre d'outils autorisés, un mécanisme de planification et un stockage des résultats intermédiaires.

## 4. Base de connaissances juridique

Le module Legal RAG permet de rechercher des extraits pertinents dans le corpus documentaire du D.O.C. marocain.

Il comprend notamment :
- Une base vectorielle ChromaDB.
- Des embeddings multilingues.
- Une recherche sémantique.
- Un filtrage par juridiction et domaine juridique.
- Une évaluation de la pertinence des sources.
- Un mécanisme d'abstention lorsque les sources disponibles sont insuffisantes.

Le système privilégie la traçabilité des sources et évite de présenter une information juridique non suffisamment étayée comme une conclusion certaine.

## 5. Interface utilisateur

L'application utilise Streamlit et propose plusieurs espaces de travail :

- **Audit complet PDF** : analyse globale d'un contrat.
- **Analyse clause** : étude ciblée d'une clause.
- **Explorer D.O.C.** : exploration de la base juridique.
- **Performance** : consultation des indicateurs et résultats d'évaluation.

## 6. Technologies utilisées

- Python 3.12
- Streamlit
- PyMuPDF
- ChromaDB
- Sentence Transformers
- Google Gemini API
- Pytest

## 7. Installation

### Prérequis

- Python 3.12
- Git
- Une clé API valide pour le service d'IA utilisé par la configuration du projet.

### Cloner le dépôt

```bash
git clone https://github.com/noraidouaouzal-etu-lab/AgentX_1.git
cd AgentX_1
```

### Créer et activer l'environnement virtuel

Sous Windows PowerShell :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Installer les dépendances

Si le fichier `requirements.txt` est présent :

```powershell
pip install -r requirements.txt
```

Configurer ensuite les variables d'environnement nécessaires dans un fichier `.env`, conformément à la configuration du projet.

**Important :** ne jamais publier le fichier `.env`, les clés API ou les identifiants personnels sur GitHub.

## 8. Lancer l'application

Depuis la racine du projet, avec l'environnement virtuel activé :

```powershell
streamlit run interface/app.py
```

L'application est ensuite accessible à l'adresse :

`http://localhost:8501`

## 9. Exécuter les tests

Pour lancer l'ensemble des tests :

```powershell
python -m pytest -q
```

Pour tester séparément la détection des risques :

```powershell
python -m pytest risk_detection/tests -q
```

Dernière validation complète enregistrée pendant le développement : **247 tests réussis**.

## 10. Limites et précautions

- La qualité de l'analyse dépend de la lisibilité et de la structure du PDF fourni.
- La recherche juridique peut ne pas trouver de source suffisamment pertinente pour certaines clauses.
- Une réponse `insufficient_sources` signifie que les éléments juridiques disponibles ne permettent pas de soutenir suffisamment l'analyse.
- Une couverture juridique incomplète ne doit pas être présentée comme une revue juridique complète.
- Les résultats présentant des risques importants, des sources insuffisantes ou une couverture incomplète nécessitent une vérification humaine.
- Les appels aux modèles externes dépendent de la disponibilité et des quotas de l'API configurée.

**Avertissement :** AgentX_1 est un outil d'assistance à l'analyse contractuelle. Il ne remplace pas l'expertise ni la validation d'un professionnel du droit.

## 11. Dépôt GitHub

Repository :  
https://github.com/noraidouaouzal-etu-lab/AgentX_1

---

**Projet de fin d'études — AgentX_1**  
Assistant intelligent de rédaction et de revue contractuelle à grande échelle.
