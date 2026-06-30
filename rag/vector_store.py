import os
import pickle
import faiss
import numpy as np


class VectorStore:
    """
    FAISS Vector Store with metadata support.
    Stores:
      - FAISS index
      - Chunk text
      - Page number
    """

    def __init__(self):

        self.index = None
        self.metadata = []

        os.makedirs("vectorstore", exist_ok=True)

        self.index_path = "vectorstore/faiss_index.bin"
        self.metadata_path = "vectorstore/metadata.pkl"

    def create_index(self, chunks, embedding_model):
        """
        Create FAISS index from chunk dictionaries.

        chunks format:
        [
            {
                "page": 1,
                "text": "..."
            }
        ]
        """

        texts = [chunk["text"] for chunk in chunks]

        embeddings = embedding_model.encode_documents(texts)

        dimension = embeddings.shape[1]

        # Cosine similarity (normalized embeddings)
        self.index = faiss.IndexFlatIP(dimension)

        self.index.add(embeddings)

        self.metadata = chunks

        self.save()

    def save(self):

        if self.index is not None:
            faiss.write_index(self.index, self.index_path)

        with open(self.metadata_path, "wb") as f:
            pickle.dump(self.metadata, f)

    def load(self):

        if os.path.exists(self.index_path):
            self.index = faiss.read_index(self.index_path)

        if os.path.exists(self.metadata_path):
            with open(self.metadata_path, "rb") as f:
                self.metadata = pickle.load(f)

    def search(self, query, embedding_model, top_k=8):
        """
        Returns the most relevant chunks.

        Returns:

        [
            {
                "page": 2,
                "text": "...",
                "score": 0.87
            }
        ]
        """

        if self.index is None:
            self.load()

        if self.index is None:
            return []

        query_embedding = embedding_model.encode_query(query)

        scores, indices = self.index.search(query_embedding, top_k)

        results = []

        for score, idx in zip(scores[0], indices[0]):

            if idx < 0:
                continue

            if idx >= len(self.metadata):
                continue

            item = self.metadata[idx]

            results.append({
                "page": item["page"],
                "text": item["text"],
                "score": float(score)
            })

        return results