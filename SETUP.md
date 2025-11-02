# Installation et Utilisation

## Prérequis

- Python 3.9 ou supérieur
- Clé API OpenAI

## Installation

### 1. Cloner le projet

```bash
git clone <url-du-repo>
cd velov-agent
```

### 2. Installer les dépendances

**Avec Poetry** (recommandé)
```bash
poetry install
poetry shell
```

**OU avec pip**
```bash
pip install -r requirements.txt
```

### 3. Configurer la clé API OpenAI

Créez un fichier `.env` à la racine du projet :

```bash
OPENAI_API_KEY=votre-clé-api-ici
```

> Note: Obtenez votre clé API sur https://platform.openai.com/api-keys

## Utilisation

### Commande de base

```bash
python main.py "Votre question ici"
```

### Exemples de commandes

**Question sur les tarifs :**
```bash
python main.py "Combien me coûterait la location d'un Vélo'v à la journée ?"
```

**Question sur la disponibilité :**
```bash
python main.py "Y-a-t-il des Vélo'v disponibles à la station SAXE / MONCEY ?"
```

**Question combinée (tarifs + disponibilité) :**
```bash
python main.py "Je veux louer un vélo électrique à Part-Dieu, c'est possible et combien ça coûte?"
```

**Autres exemples :**
```bash
python main.py "Quel est le prix de l'abonnement jeune ?"
python main.py "Combien de vélos électriques sont disponibles à la station Part-Dieu ?"
python main.py "Y-a-t-il des places libres pour déposer un vélo à Saxe ?"
```

## Architecture Technique

Le projet utilise **LangGraph** pour orchestrer un système multi-agents :

- **Router** : Classifie la question et décide quel(s) agent(s) appeler
- **Station Agent** : Requêtes dynamiques sur les données CSV avec Pandas Agent
- **Pricing Agent** : Système RAG (Retrieval Augmented Generation) avec recherche hybride (BM25 + sémantique)
- **Synthesizer** : Combine les résultats des agents en une réponse cohérente

Voir [ARCHITECTURE.md](./ARCHITECTURE.md) pour une documentation technique détaillée.

## Structure du Projet

```
velov-agent/
├── main.py                      # Point d'entrée CLI
├── velov_langgraph_agent.py    # Système multi-agents principal
├── data/
│   ├── abonnements.md          # Documentation des tarifs (pour RAG)
│   └── stations.csv            # Données des stations (temps réel)
├── ARCHITECTURE.md             # Documentation technique détaillée
├── SETUP.md                    # Ce fichier
└── README.md                   # Instructions du test technique
```

## Dépannage

### Erreur "OPENAI_API_KEY not found"

Vérifiez que le fichier `.env` existe à la racine du projet et contient votre clé API.

### Erreur lors du chargement des données

Vérifiez que les fichiers suivants existent :
- `data/abonnements.md`
- `data/stations.csv`

### Première exécution lente

Lors de la première exécution, le système crée une base vectorielle (ChromaDB) pour le système RAG. Cela peut prendre quelques secondes. Les exécutions suivantes seront plus rapides.

## Notes Techniques

- **Modèle utilisé** : GPT-4o-mini (bon compromis performance/coût)
- **Embeddings** : text-embedding-3-small (OpenAI)
- **Recherche hybride** : BM25 (40%) + Sémantique (60%)
- **Mémoire conversationnelle** : Incluse pour gérer les questions de suivi
- **Mode verbeux** : Activé par défaut pour voir le raisonnement des agents

## Limitations (POC)

- `allow_dangerous_code=True` pour le Pandas Agent (acceptable pour POC, nécessite sandbox en production)
- Base vectorielle locale (ChromaDB) non adaptée pour multi-utilisateurs
- Pas de rate limiting sur les appels API
- Interface CLI uniquement (pas de web UI)
