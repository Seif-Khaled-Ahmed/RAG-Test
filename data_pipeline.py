"""
Simple document embedder using LangChain
This script loads text documents, chunks them, creates embeddings, and stores them in a local vector database.
"""

import os
from pathlib import Path
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Configuration
DOCUMENTS_DIR = "./news_articles/news_articles"  
VECTOR_DB_DIR = "./vector_db" 
CHUNK_SIZE = 500  
CHUNK_OVERLAP = 50  


def load_documents(directory: str):
    """Load all text documents from a directory."""
    print(f"Loading documents from {directory}...")
    
    # Create directory if it doesn't exist
    os.makedirs(directory, exist_ok=True)
    
   
    loader = DirectoryLoader(
        directory,
        glob="**/*.txt",
        loader_cls=TextLoader,
        show_progress=True,
        recursive=True
    )
    
    documents = loader.load()
    print(f"Loaded {len(documents)} documents")
    return documents


def chunk_documents(documents):
    print("Chunking documents...")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks")
    return chunks


def create_embeddings():
    """Create embedding function using HuggingFace models."""
    print("Initializing embeddings model...")
    
    # Using a lightweight, open-source embedding model
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    return embeddings


def create_vector_database(chunks, embeddings):
    """Create and populate the vector database."""
    print("Creating vector database...")
    
    # Create Chroma vector database
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=VECTOR_DB_DIR
    )
    
    print(f"Vector database created and saved to {VECTOR_DB_DIR}")
    return vectordb


def load_existing_database(embeddings):
    """Load an existing vector database."""
    print("Loading existing vector database...")
    
    vectordb = Chroma(
        persist_directory=VECTOR_DB_DIR,
        embedding_function=embeddings
    )
    
    return vectordb


def search_database(vectordb, query: str, k: int = 3):
    """Search the vector database."""
    print(f"\nSearching for: '{query}'")
    
    results = vectordb.similarity_search(query, k=k)
    
    print(f"\nFound {len(results)} results:")
    for i, doc in enumerate(results, 1):
        print(f"\n--- Result {i} ---")
        print(f"Content: {doc.page_content[:200]}...")
        print(f"Source: {doc.metadata.get('source', 'Unknown')}")
    
    return results


def main():
    """Main function to run the document embedding pipeline."""
    print("=== Document Embedder with LangChain ===\n")
    
    # Step 1: Load documents
    documents = load_documents(DOCUMENTS_DIR)
    
    if len(documents) == 0:
        print(f"\nNo documents found in {DOCUMENTS_DIR}")
        print("Please add some .txt files to the documents directory and run again.")
        return
    
    # Step 2: Chunk documents
    chunks = chunk_documents(documents)
    
    # Step 3: Create embeddings
    embeddings = create_embeddings()
    
    # Step 4: Create vector database
    vectordb = create_vector_database(chunks, embeddings)
    
    print("\n=== Setup Complete! ===")
    print(f"Documents: {len(documents)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Vector DB location: {VECTOR_DB_DIR}")
    
    # Example search (optional)
    print("\n=== Example Search ===")
    example_query = input("Enter a search query (or press Enter to skip): ").strip()
    if example_query:
        search_database(vectordb, example_query)


if __name__ == "__main__":
    main()