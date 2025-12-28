from langchain_community.vectorstores.faiss import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from typing import List

def create_faiss_index(texts: List[str]):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
    faiss_index = FAISS.from_texts(texts, embeddings)
    return faiss_index

def retrieve_related_documents(vector_store: FAISS, query: str, k: int = 4):
    return vector_store.similarity_search(query, k=k) 