# Architecture Technique - Système Multi-Agents Vélo'v

## Vue d'ensemble

Ce projet implémente un **système multi-agents intelligent** utilisant **LangGraph** pour créer un assistant conversationnel pour le service Vélo'v de Lyon.

## Architecture LangGraph

### Graphe de Workflow

```
                    ┌─────────────────┐
                    │   ROUTER NODE   │
                    │  (Classifieur)  │
                    │   GPT-4o-mini   │
                    └────────┬────────┘
                             │
              ┌──────────────┼──────────────┐
              │              │              │
              ▼              ▼              ▼
    ┌─────────────┐  ┌─────────────┐  ┌──────────┐
    │   STATION   │  │   PRICING   │  │ UNKNOWN  │
    │    AGENT    │  │    AGENT    │  │          │
    │             │  │             │  └────┬─────┘
    │  Pandas DF  │  │     RAG     │       │
    │   Agent     │  │  (ChromaDB) │       │
    └──────┬──────┘  └──────┬──────┘       │
           │                │              │
           └────────┬───────┘              │
                    │                      │
                    ▼                      │
            ┌───────────────┐              │
            │ SYNTHESIZER   │◄─────────────┘
            │     NODE      │
            │  GPT-4o-mini  │
            └───────┬───────┘
                    │
                    ▼
                  [END]
```

### État Global (AgentState)

```python
class AgentState(TypedDict):
    question: str              # Question de l'utilisateur
    query_type: str           # "station" | "pricing" | "both" | "unknown"
    station_result: str       # Résultat de l'agent stations
    pricing_result: str       # Résultat de l'agent tarifs
    final_answer: str         # Réponse finale synthétisée
    messages: list            # Historique des messages
```

L'état circule à travers tous les nœuds du graphe et est enrichi progressivement.

## Composants Détaillés

### 1. Router Node (Nœud de Routage)

**Rôle:** Intelligence qui décide quel(s) agent(s) appeler

**Fonctionnement:**
```python
Question → LLM Classifier → "station" | "pricing" | "both" | "unknown"
```

**Prompt de classification:**
- Analyse sémantique de la question
- Détecte les intentions (disponibilité vs tarifs)
- Décision en un seul mot pour efficacité

**Edges conditionnels:**
- `station` → Station Agent uniquement
- `pricing` → Pricing Agent uniquement
- `both` → Les deux agents en parallèle
- `unknown` → Directement au Synthesizer (message d'erreur)

### 2. Station Agent Node

**Rôle:** Requêtes dynamiques sur les données CSV des stations

**Technologie:** `create_pandas_dataframe_agent` de LangChain

**Architecture interne:**
```
Question
   ↓
Pandas Agent (GPT-4o-mini)
   ↓
Génère du code pandas dynamiquement
   ↓
Exécute le code sur le DataFrame
   ↓
Résultat en langage naturel
```

**Exemple:**
```
Question: "Combien de vélos électriques à Part-Dieu?"

Code généré par l'agent:
df[df['station_name'].str.contains('Part-Dieu', case=False)][
    ['station_name', 'electrical_available']
]

Résultat: "La station PART-DIEU / VILLETTE a 15 vélos électriques disponibles."
```

**Configuration Critique:**
```python
# Configuration pandas pour afficher TOUTES les colonnes
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
pd.set_option('display.max_colwidth', None)
```
Sans cette configuration, pandas tronque l'affichage avec `...`, empêchant l'agent de voir les valeurs réelles et causant des hallucinations.

**Avantages:**
- Pas de requêtes hardcodées
- Peut gérer des questions complexes imprévues
- Adaptatif aux changements de schéma CSV
- 100% de précision grâce à la configuration display

### 3. Pricing Agent Node

**Rôle:** Récupération d'informations sur les tarifs via RAG avec recherche hybride

**Architecture RAG Hybride:**
```
Question
   ↓
┌─────────────────────────┐
│   Hybrid Retriever      │
│  (BM25 + Semantic)      │
└─────────────────────────┘
   ↓                  ↓
BM25 (40%)     Semantic (60%)
(Keywords)     (Embeddings)
   ↓                  ↓
   └─────────┬────────┘
             ↓
   Top-k documents combinés
             ↓
   LLM + Context → Réponse
```

**Pipeline:**
1. **Indexation (première fois):**
   - Chargement du markdown `abonnements.md`
   - Split par headers (# et ##)
   - Génération d'embeddings OpenAI (text-embedding-3-small)
   - Stockage dans ChromaDB
   - Création de l'index BM25 sur les documents

2. **Requête (Recherche Hybride):**
   - **BM25 Retriever (40%):** Matching exact de mots-clés (ex: "24 heures", "abonnement jeune")
   - **Semantic Retriever (60%):** Compréhension sémantique (ex: "journée" → "24 heures")
   - **EnsembleRetriever:** Combine les deux avec pondération 40/60
   - Retrieval de k=4 documents les plus pertinents
   - Construction du contexte
   - Génération de réponse avec LLM

**Avantages de la recherche hybride:**
- **BM25:** Excellent pour les termes exacts (prix, noms de formules)
- **Semantic:** Gère les synonymes et reformulations
- **Combinaison:** Meilleure couverture que chaque méthode seule
- Pas d'hallucinations (contexte fourni)
- Scalable (peut gérer beaucoup plus de docs)




### 4. Synthesizer Node

**Rôle:** Combine les résultats et génère la réponse finale

**Scénarios:**
- **query_type = "station":** Retourne directement station_result
- **query_type = "pricing":** Retourne directement pricing_result
- **query_type = "both":** Synthétise les deux résultats avec LLM
- **query_type = "unknown":** Message d'erreur poli

**Exemple de synthèse (query_type="both"):**
```
Entrée:
- station_result: "15 vélos électriques disponibles à Part-Dieu"
- pricing_result: "Les vélos électriques coûtent 1€ pour 30 min"

LLM Synthesis Prompt → Combine les infos

Sortie:
"Oui, il y a 15 vélos électriques disponibles à la station Part-Dieu.
La location coûte 1€ pour les 30 premières minutes."
```

