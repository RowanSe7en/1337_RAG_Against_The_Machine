from sentence_transformers import SentenceTransformer

class MiniLM:

    def __init__(self):
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

