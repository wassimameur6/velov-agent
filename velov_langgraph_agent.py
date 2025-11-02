"""
Vélo'v Multi-Agent System using LangGraph
"""
import os
from typing import TypedDict, Annotated, Literal
from dotenv import load_dotenv

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

import pandas as pd
import uuid

load_dotenv()


class AgentState(TypedDict):
    """State that flows through the graph."""
    question: str
    query_type: Literal["station", "pricing", "both", "unknown"]
    station_result: str
    pricing_result: str
    final_answer: str
    messages: Annotated[list, add_messages]

class VelovMultiAgentSystem:

    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY not found in .env file")

        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0,
            api_key=self.api_key
        )

        self.stations_df = pd.read_csv("data/stations.csv")

        # need to show all columns otherwise pandas truncates with ...
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 1000)
        pd.set_option('display.max_colwidth', None)

        self.vectorstore, self.documents = self._init_vectorstore()
        self.hybrid_retriever = self._init_hybrid_retriever()

        self.memory = MemorySaver()
        self.conversation_threads = {}

        self.graph = self._build_graph()

    def _init_vectorstore(self):
        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            api_key=self.api_key
        )
        persist_directory = "./chroma_db"

        with open("data/abonnements.md", 'r', encoding='utf-8') as f:
            content = f.read()

        headers_to_split_on = [
            ("#", "Category"),
            ("##", "Subscription"),
        ]

        markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=headers_to_split_on
        )
        md_header_splits = markdown_splitter.split_text(content)

        if os.path.exists(persist_directory):
            print("Loading existing vector database...")
            vectorstore = Chroma(
                persist_directory=persist_directory,
                embedding_function=embeddings
            )
        else:
            print("Creating vector database...")
            vectorstore = Chroma.from_documents(
                documents=md_header_splits,
                embedding=embeddings,
                persist_directory=persist_directory
            )
            print("Vector database created!")

        return vectorstore, md_header_splits

    def _init_hybrid_retriever(self):
        """Initialize hybrid retriever combining BM25 and semantic search."""
        print("Initializing hybrid search (BM25 + Semantic)...")

        bm25_retriever = BM25Retriever.from_documents(self.documents)
        bm25_retriever.k = 4

        vector_retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": 4}
        )

        # weights: 40% keyword matching, 60% semantic
        hybrid_retriever = EnsembleRetriever(
            retrievers=[bm25_retriever, vector_retriever],
            weights=[0.4, 0.6]
        )

        print("Hybrid retriever ready (BM25: 40%, Semantic: 60%)")
        return hybrid_retriever

    def router_node(self, state: AgentState) -> AgentState:
        """Analyzes the question and decides which agent(s) to call."""
        print("\n[ROUTER] Analyzing query type...")

        question = state["question"]
        messages = state.get("messages", [])

        context_info = ""
        if len(messages) > 1:
            recent = messages[-4:-1] if len(messages) > 4 else messages[:-1]
            for msg in recent:
                if isinstance(msg, HumanMessage):
                    context_info += f"\nQuestion précédente: {msg.content}"
                elif isinstance(msg, SystemMessage) and "classified" in msg.content:
                    context_info += f"\n{msg.content}"

        routing_prompt = f"""Tu es un routeur intelligent pour l'assistant Vélo'v.

Analyse la question de l'utilisateur et détermine quel(s) agent(s) appeler:

1. **"station"** - Questions sur la disponibilité des vélos aux stations
   Exemples: "Y a-t-il des vélos?", "Combien de vélos électriques?", "Places disponibles?", "combien", "et"

2. **"pricing"** - Questions sur les tarifs et abonnements
   Exemples: "Combien coûte?", "Quels sont les prix?", "Tarifs?"

3. **"both"** - Questions qui nécessitent les deux agents
   Exemples: "Je veux louer un vélo à Saxe, c'est possible et combien ça coûte?"

4. **"unknown"** - Questions hors scope
   Exemples: "Quelle est la météo?", "Comment aller à Paris?"

{context_info}

Question actuelle: {question}

IMPORTANT: Les questions courtes comme "Et des places?", "Combien?", "Et" sont probablement des follow-ups.
Regarde le contexte pour déterminer le type. Si le contexte parle de stations → "station", si tarifs → "pricing".

Réponds avec UN SEUL MOT: station, pricing, both, ou unknown"""

        response = self.llm.invoke(routing_prompt)
        query_type = response.content.strip().lower()

        if query_type not in ["station", "pricing", "both", "unknown"]:
            query_type = "unknown"

        print(f"Query type: {query_type}")

        state["query_type"] = query_type
        state["messages"] = [SystemMessage(content=f"Query classified as: {query_type}")]

        return state

    def station_agent_node(self, state: AgentState) -> AgentState:
        """
        Station Agent: Uses pandas agent to dynamically query CSV data.
        Includes conversation context awareness for follow-up questions.
        """
        print("\n[STATION AGENT] Querying station data...")

        question = state["question"]
        messages = state.get("messages", [])

        conversation_context = ""
        if len(messages) > 1:
            recent_msgs = messages[-7:-1] if len(messages) > 7 else messages[:-1]
            context_lines = []
            for msg in recent_msgs:
                if isinstance(msg, HumanMessage):
                    context_lines.append(f"- Utilisateur a demandé: {msg.content}")
                elif isinstance(msg, AIMessage):
                    short = msg.content[:150] + "..." if len(msg.content) > 150 else msg.content
                    context_lines.append(f"- J'ai répondu: {short}")

            if context_lines:
                conversation_context = "\n".join(context_lines)

        prefix = """Tu es un expert en analyse des données des stations Vélo'v.

Le DataFrame 'df' contient ces colonnes:
- station_name: nom de la station
- num_bikes_available: NOMBRE TOTAL DE VÉLOS
- mechanical_available: vélos mécaniques
- electrical_available: vélos électriques
- num_docks_available: places libres

INSTRUCTIONS:
1. Pour chercher une station, utilise: df[df['station_name'].str.contains('NOM', case=False)]

2. Affiche TOUJOURS le DataFrame résultat pour voir les valeurs

3. Dans ta réponse finale, mentionne pour chaque station:
   - Le nom exact de la station
   - num_bikes_available (total)
   - La répartition (mechanical + electrical)

4. Si plusieurs stations correspondent, montre-les toutes

Réponds en français de manière claire."""

        if conversation_context:
            prefix += f"""

CONTEXTE DE LA CONVERSATION PRÉCÉDENTE:
{conversation_context}

IMPORTANT: Si la question actuelle est ambiguë (ex: "Combien de vélos électriques?", "Et des places?"),
utilise le contexte ci-dessus pour comprendre de quelle station il s'agit."""

        pandas_agent = create_pandas_dataframe_agent(
            self.llm,
            self.stations_df,
            verbose=True,
            allow_dangerous_code=True,
            agent_type="openai-tools",
            prefix=prefix
        )

        try:
            result = pandas_agent.invoke({"input": question})
            answer = result.get("output", "Impossible d'analyser les données.")
            print(f"Station agent result: {answer[:100]}...")
        except Exception as e:
            answer = f"Erreur: {str(e)}"
            print(f"Error in station agent: {e}")

        return {
            "station_result": answer,
            "messages": [AIMessage(content=answer)]
        }

    def pricing_agent_node(self, state: AgentState) -> AgentState:
        """Uses RAG to retrieve and synthesize pricing information."""
        print("\n[PRICING AGENT] Searching pricing documentation...")

        question = state["question"]

        try:
            docs = self.hybrid_retriever.get_relevant_documents(question)

            if not docs:
                answer = "Aucune information trouvée sur les tarifs."
            else:
                context = "\n\n".join([f"--- Document {i+1} ---\n{doc.page_content}"
                                       for i, doc in enumerate(docs)])

                rag_prompt = f"""Tu es un expert des tarifs Vélo'v.

Contexte (documentation officielle):
{context}

Question: {question}

Réponds en te basant UNIQUEMENT sur le contexte.
Sois précis sur les prix. Si l'info n'est pas disponible, dis-le.
Réponds en français de manière claire et structurée."""

                response = self.llm.invoke(rag_prompt)
                answer = response.content
                print(f"Pricing agent result: {answer[:100]}...")

        except Exception as e:
            answer = f"Erreur: {str(e)}"
            print(f"Error in pricing agent: {e}")

        return {
            "pricing_result": answer,
            "messages": [AIMessage(content=answer)]
        }

    def synthesizer_node(self, state: AgentState) -> AgentState:
        """Combines results from multiple agents into a coherent answer."""
        print("\n[SYNTHESIZER] Generating final answer...")

        query_type = state["query_type"]
        question = state["question"]

        if query_type == "unknown":
            final_answer = """Désolé, je ne peux répondre qu'aux questions sur:
- La disponibilité des vélos aux stations Vélo'v
- Les tarifs et abonnements Vélo'v

Pouvez-vous reformuler votre question sur l'un de ces sujets?"""

        elif query_type == "station":
            final_answer = state.get("station_result", "Aucun résultat.")

        elif query_type == "pricing":
            final_answer = state.get("pricing_result", "Aucun résultat.")

        elif query_type == "both":
            station_result = state.get("station_result", "")
            pricing_result = state.get("pricing_result", "")

            synthesis_prompt = f"""Synthétise une réponse complète en combinant ces informations:

Question originale: {question}

Informations sur les stations:
{station_result}

Informations sur les tarifs:
{pricing_result}

Crée une réponse cohérente et complète en français."""

            response = self.llm.invoke(synthesis_prompt)
            final_answer = response.content

        else:
            final_answer = "Erreur: type de requête inconnu."

        state["final_answer"] = final_answer
        state["messages"].append(AIMessage(content=final_answer))

        print(f"Final answer generated!")

        return state

    def route_after_router(self, state: AgentState) -> list[str]:
        """
        Conditional edge: Decides which agent(s) to call after routing.
        """
        query_type = state["query_type"]

        if query_type == "station":
            return ["station_agent"]
        elif query_type == "pricing":
            return ["pricing_agent"]
        elif query_type == "both":
            return ["station_agent", "pricing_agent"]
        else:  # unknown
            return ["synthesizer"]

    def _build_graph(self):
        """Build the LangGraph workflow."""
        print("\nBuilding LangGraph workflow...")

        workflow = StateGraph(AgentState)

        workflow.add_node("router", self.router_node)
        workflow.add_node("station_agent", self.station_agent_node)
        workflow.add_node("pricing_agent", self.pricing_agent_node)
        workflow.add_node("synthesizer", self.synthesizer_node)

        workflow.set_entry_point("router")

        workflow.add_conditional_edges(
            "router",
            self.route_after_router,
            {
                "station_agent": "station_agent",
                "pricing_agent": "pricing_agent",
                "synthesizer": "synthesizer"
            }
        )

        workflow.add_edge("station_agent", "synthesizer")
        workflow.add_edge("pricing_agent", "synthesizer")
        workflow.add_edge("synthesizer", END)

        print("Graph built successfully!")

        return workflow.compile(checkpointer=self.memory)

    def query(self, question: str, user_id: str = "default_user") -> str:
        """Process a user question through the multi-agent graph."""
        print(f"\n{'='*70}")
        print(f"Question: {question}")
        print(f"{'='*70}")

        if user_id not in self.conversation_threads:
            self.conversation_threads[user_id] = str(uuid.uuid4())
            print(f"New conversation thread: {self.conversation_threads[user_id][:8]}...")
        else:
            print(f"Continuing conversation: {self.conversation_threads[user_id][:8]}...")

        thread_id = self.conversation_threads[user_id]

        config = {"configurable": {"thread_id": thread_id}}

        initial_state = {
            "question": question,
            "query_type": "unknown",
            "station_result": "",
            "pricing_result": "",
            "final_answer": "",
            "messages": [HumanMessage(content=question)]
        }

        final_state = self.graph.invoke(initial_state, config)
        answer = final_state.get("final_answer", "Erreur: pas de réponse générée.")

        print(f"\n{'='*70}")
        print(f"FINAL ANSWER:")
        print(f"{'='*70}")
        print(answer)
        print(f"{'='*70}\n")

        return answer

    def reset_conversation(self, user_id: str = "default_user"):
        """Reset conversation history for a user."""
        if user_id in self.conversation_threads:
            del self.conversation_threads[user_id]
            print(f"Conversation reset for user: {user_id}")

    def get_conversation_history(self, user_id: str = "default_user") -> list:
        """Get conversation history for a user."""
        if user_id not in self.conversation_threads:
            return []

        thread_id = self.conversation_threads[user_id]
        config = {"configurable": {"thread_id": thread_id}}

        try:
            state = self.graph.get_state(config)
            return state.values.get("messages", [])
        except:
            return []


def main():
    """Test the multi-agent system."""
    print("Initializing Vélo'v Multi-Agent System (LangGraph)...")

    agent = VelovMultiAgentSystem()

    print("\nSystem ready!\n")

    test_questions = [
        "Combien me coûterait la location d'un Vélo'v à la journée ?",
        "Y-a-t-il des Vélo'v disponibles à la station SAXE / MONCEY ?",
        "Je veux louer un vélo électrique à Part-Dieu, c'est possible et combien ça coûte?",
    ]

    for question in test_questions:
        agent.query(question)
        print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    main()
