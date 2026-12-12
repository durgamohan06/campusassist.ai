from src.embeddings import EmbeddingModel

model = EmbeddingModel()

texts = [
    "How can I reset my password?",
    "I forgot my campus login password."
]

vectors = model.embed_texts(texts)

print("Number of embeddings:", len(vectors))

print("Vector dimensions:", len(vectors[0]))

print("First five values:", vectors[0][:5])