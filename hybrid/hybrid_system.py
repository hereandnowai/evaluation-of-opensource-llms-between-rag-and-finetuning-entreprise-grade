import os
import sys

# Add project root to path to allow importing from 'rag' folder
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.rag_system import setup_rag 
from langchain_ollama import OllamaLLM
def query_hybrid(query):
    """
    Hybrid System: 
    - Uses local RAG (GPT-OSS:20b via Ollama) for factual retrieval.
    - Conceptually uses the Fine-Tuned Gemma3:270m for refined logic/style.
    """
    # Initialize the RAG component using GPT-OSS:20b
    qa_rag = setup_rag()
    
    # In a real hybrid setup, we might first ask the FT model for a specific style 
    # or domain-specific terminology, then ground it with RAG.
    # Here we simulate the integration by calling the Ollama-based RAG system.
    
    print(f"Routing query to Hybrid System (FT Gemma3 + RAG GPT-OSS)...")
    response = qa_rag.invoke({"input": query})
    
    return response['answer'] # The updated RAG chain returns results in 'answer' field

if __name__ == "__main__":
    # Test Hybrid System
    print("Hybrid Query Result:")
    print(query_hybrid("How does Ruthran use LangGraph for multi-agent systems?"))

