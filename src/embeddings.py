
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL_NAME


class EmbeddingModel:

    def __init__(self):

        print("Loading embedding model...")

        self.model = SentenceTransformer(
            EMBEDDING_MODEL_NAME
        )

        print("Embedding model loaded successfully.")

    def embed_texts(self, texts):

        if not texts:
            return []

        embeddings = self.model.encode(

            texts,

            normalize_embeddings=True,

            convert_to_numpy=True,

            show_progress_bar=True
        )

        return embeddings.tolist()

    def embed_query(self, question):

        return self.embed_texts([question])[0]
