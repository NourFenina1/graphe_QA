# CyberQA — Analyse d'incidents et Graph-RAG

CyberQA est un prototype de question-réponse consacré à la cybersécurité. Il combine une recherche sémantique dans un jeu de questions-réponses et un graphe reliant les incidents aux entités détectées. Une interface Streamlit permet de consulter les sources, d'explorer les relations entre entités et de visualiser des statistiques de classification.

## Fonctionnalités

- Recherche vectorielle des questions-réponses les plus proches d'une question.
- Recherche par entités et exploration de leurs relations dans le graphe d'incidents.
- Réponse facultative générée par un modèle local via Ollama, à partir des passages retrouvés.
- Visualisation des catégories d'incidents, des entités fréquentes et du graphe interactif.
- Notebooks pour explorer et nettoyer les données, classifier les questions, extraire les entités, construire le graphe et expérimenter avec un GNN et le système de QA.

## Prérequis

- Python avec `pip`.
- Les dépendances Python listées dans [`requirements.txt`](requirements.txt).
- Une connexion Internet au premier lancement pour télécharger le modèle d'embeddings `sentence-transformers/all-MiniLM-L6-v2`.
- Facultatif : [Ollama](https://ollama.com/) si vous souhaitez générer des réponses avec un LLM local.

## Installation et lancement

Depuis le dossier du projet, créez un environnement virtuel et installez les dépendances :

```bash
python -m venv .venv
```

Activation sous Windows PowerShell :

```powershell
.\.venv\Scripts\Activate.ps1
```

Activation sous macOS ou Linux :

```bash
source .venv/bin/activate
```

Puis, sur toutes les plateformes :

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Streamlit affiche l'adresse locale de l'application dans le terminal (généralement `http://localhost:8501`).

### Réponses générées avec Ollama (facultatif)

Installez et démarrez Ollama, puis téléchargez le modèle utilisé par défaut dans l'interface :

```bash
ollama pull llama3.2:3b
```

Laissez Ollama en cours d'exécution pendant l'utilisation de l'application. Sans Ollama, désactivez l'option **Réponse générée (LLM)** dans l'interface pour consulter directement le meilleur passage retrouvé.

## Parcours des notebooks

Les notebooks du dossier [`notebooks/`](notebooks/) présentent les étapes d'analyse :

1. `01_exploration.ipynb` — exploration des données.
2. `02_nettoyage.ipynb` — nettoyage du jeu de données.
3. `03_labels.ipynb` — préparation des étiquettes.
4. `04_classification.ipynb` — classification des questions.
5. `05_ner.ipynb` — extraction d'entités nommées.
6. `06_graphe.ipynb` — construction et visualisation des graphes.
7. `07_gnn.ipynb` — expérimentation avec un réseau de neurones sur graphe.
8. `08_qa.ipynb` — recherche et question-réponse.

Lancez Jupyter depuis la racine du projet pour ouvrir les notebooks :

```bash
jupyter lab
```

## Structure du projet

```text
.
├── app.py                 # Interface Streamlit et logique Graph-RAG
├── requirements.txt       # Dépendances Python épinglées
├── data/                  # Jeux de données, entités et embeddings
├── notebooks/             # Notebooks d'analyse et d'expérimentation
└── outputs/               # Modèles, graphes, index et visualisations
```

L'application s'appuie notamment sur `data/labeled_dataset.csv`, `data/entites.csv`, `data/embeddings.npy` et `outputs/graphe_incident_entite.pkl`. Ces fichiers sont fournis dans le dépôt. Le graphe interactif de `outputs/graphe_interactif.html` est affiché dans l'onglet **Graphe** lorsqu'il est disponible.

## Limites

Ce projet est un prototype de recherche et de démonstration, et non un outil de conseil ou de réponse aux incidents. Les résultats dépendent des données et des modèles fournis ; vérifiez les sources avant toute utilisation. Les réponses générées par un LLM peuvent être inexactes malgré le contexte documentaire.
