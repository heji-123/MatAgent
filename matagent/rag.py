from __future__ import annotations

import json
from pathlib import Path

import chromadb
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import CHROMA_DIR, DATA_DIR
from .data import load_corpus


class ChromaRAG:
    """RAG retriever backed by ChromaDB and char-ngram TF-IDF vectors."""

    def __init__(self, persist_dir: str | Path | None = None, collection: str = "matagent_docs"):
        self.docs = load_corpus()
        self.collection_name = collection
        texts = [f"{d['title']}\n{d['text']}" for d in self.docs]
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 4),
            max_features=1024,
            lowercase=True,
        )
        embeddings = self.vectorizer.fit_transform(texts).toarray().astype("float32")
        self.client = chromadb.PersistentClient(path=str(persist_dir or CHROMA_DIR))
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self.collection = self.client.create_collection(
            self.collection_name, metadata={"hnsw:space": "cosine"}
        )
        self.collection.add(
            ids=[d["id"] for d in self.docs],
            documents=texts,
            metadatas=[{"title": d["title"]} for d in self.docs],
            embeddings=embeddings.tolist(),
        )

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        q = self.vectorizer.transform([query]).toarray().astype("float32")
        result = self.collection.query(
            query_embeddings=q.tolist(),
            n_results=min(top_k, len(self.docs)),
            include=["documents", "metadatas", "distances"],
        )
        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        return [
            {
                "id": doc_id,
                "title": meta.get("title", ""),
                "text": text,
                "distance": float(dist),
            }
            for doc_id, text, meta, dist in zip(ids, docs, metas, distances)
        ]
