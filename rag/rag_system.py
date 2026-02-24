import os
import torch
from langchain_ollama import OllamaLLM
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import CharacterTextSplitter
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import TextLoader

def setup_rag():
    # Load the profile
    loader = TextLoader("/Users/hnai/Downloads/rag-and-fine-tuning-with-profile-of-ruthran-raghavan/profile-of-ruthran-raghavan-chief-ai-scientist-here-and-now-ai.md")
    documents = loader.load()

    # Split into chunks
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_documents(documents)

    # Use local HuggingFace embeddings optimized for Apple Silicon (MPS)
    model_kwargs = {'device': 'mps' if torch.backends.mps.is_available() else 'cpu'}
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs=model_kwargs
    )
    
    # Use FAISS for local indexing - avoids the ChromaDB/Python 3.14 compatibility error
    vectorstore = FAISS.from_documents(texts, embeddings)

    # Setup Ollama with gpt-oss:20b
    llm = OllamaLLM(model="gpt-oss:20b")

    # Modern Retrieval Chain
    system_prompt = (
        "You are an assistant for question-answering tasks. "
        "Use the following pieces of retrieved context to answer the question. "
        "If you don't know the answer, just say that you don't know. "
        "Use three sentences maximum and keep the answer concise.\n\n"
        "{context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(vectorstore.as_retriever(), combine_docs_chain)
    
    return retrieval_chain

def query_rag(chain, query):
    return chain.invoke({"input": query})

if __name__ == "__main__":
    # Test
    try:
        rag_chain = setup_rag()
        response = query_rag(rag_chain, "What projects has Ruthran led?")
        print(f"RAG Response: {response['answer']}")
    except Exception as e:
        print(f"Error during RAG execution: {e}")

