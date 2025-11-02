#!/usr/bin/env python3

import sys
from velov_langgraph_agent import VelovMultiAgentSystem


def main():
    """Main CLI entry point."""
    # Check if question is provided
    if len(sys.argv) < 2:
        print(" Erreur: Aucune question fournie!")
        print("\n Usage:")
        print('    python main.py "Votre question ici"')
        print("\n Exemples:")
        print('    python main.py "Combien coûte un abonnement à la journée ?"')
        print('    python main.py "Y-a-t-il des vélos à la station SAXE / MONCEY ?"')
        print('    python main.py "Je veux un vélo électrique à Part-Dieu, combien ça coûte?"')
        sys.exit(1)

    # Get the question from command line arguments
    question = " ".join(sys.argv[1:])

    # Initialize the multi-agent system
    print(" Initialisation du système multi-agents Vélo'v (LangGraph)...\n")
    try:
        agent_system = VelovMultiAgentSystem()
    except ValueError as e:
        print(f" Erreur de configuration: {e}")
        print("\n Astuce: Créez un fichier .env avec votre OPENAI_API_KEY")
        print("   Exemple: OPENAI_API_KEY=sk-...")
        sys.exit(1)
    except Exception as e:
        print(f" Erreur lors de l'initialisation: {e}")
        sys.exit(1)

    print(" Système prêt!\n")

    # Process the query through the graph
    answer = agent_system.query(question)

    # Return with appropriate exit code
    sys.exit(0 if answer else 1)


if __name__ == "__main__":
    main()
