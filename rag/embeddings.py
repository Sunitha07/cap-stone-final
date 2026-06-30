from sentence_transformers import SentenceTransformer
import numpy as np


class EmbeddingModel:
    """
    Handles loading the Sentence Transformer model
    and generating embeddings.
    """

    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def encode_documents(self, documents):
        """
        Generate embeddings for a list of text chunks.

        Args:
            documents (list): List of text chunks.

        Returns:
            numpy.ndarray: Document embeddings
        """
        embeddings = self.model.encode(
            documents,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return embeddings.astype(np.float32)

    def encode_query(self, query):
        """
        Generate embedding for a user query.

        Args:
            query (str): User question

        Returns:
            numpy.ndarray: Query embedding
        """
        embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return embedding.astype(np.float32)