import re
import math
import pickle
import numpy as np
from tqdm import tqdm
from pathlib import Path
from .MiniLM_model import MiniLM
from .utils import STOP_WORDS, processed_path

def tokenize(text: str) -> list[str]:
    """Tokenize natural language and code identifiers."""
    tokens = re.findall(
        r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?",
        text.lower(),
    )

    return [
        word
        for word in tokens
        if word not in STOP_WORDS
    ]


class BM25Retriever:

    def __init__(self):

        self.embedding_model = MiniLM().embedding_model

    def bm25_index(self, chunks, index_folder, old_chunks_len):

        tokenized_chunks = []

        for chunk in tqdm(chunks, desc="Tokenizing chunks", unit="chunk"):
            tokenized_chunks.append(tokenize(chunk.page_content))     

        tokenized_data = index_folder / "tokenized_data.pkl"

        with open(tokenized_data, 'wb') as my_file:
            pickle.dump(tokenized_chunks, my_file)

        return f"Ingestion complete! Indexed {len(chunks) - old_chunks_len} chunks under {index_folder}"


    def semantic_score(self, query: str, k: int, index_folder, embedding_model):

        embeddings_file = index_folder / "embeddings.pkl"

        try:
            with open(embeddings_file, "rb") as my_file:
                retrieved_embedded_chunks = pickle.load(my_file)
        except FileNotFoundError:
            raise FileNotFoundError("Where is my embeddings pickle file, Not found")
        # embedding_model = MiniLM().embedding_model
        query_embedding = embedding_model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        chunk_embeddings = np.array([
            item["embeddings"]
            for item in retrieved_embedded_chunks
        ], dtype=np.float32)

        similarities = chunk_embeddings @ query_embedding

        top_indices = np.argsort(similarities)[-k:][::-1]

        return [
            (int(idx), float(similarities[idx]))
            for idx in top_indices
        ]

    def bm25_score(self, query: str, index_folder):

        bm25_index = index_folder / "tokenized_data.pkl"
        
        try:
            with open(bm25_index, "rb") as my_file:
                retrieved_tokenized_chunks = pickle.load(my_file)
        except FileNotFoundError:
            raise FileNotFoundError("Where is my tokenized_data pickle file, Not found")
        tf_list = []
        df_dict = {}
        inverted_index = {}
        all_chunks_len = 0
    
        for idx, chunk in enumerate(retrieved_tokenized_chunks, start=0):
            all_chunks_len += len(chunk)
            tf_dict = {"idx": idx, "len": len(chunk)}
            tokens_dict = {}
            for token in chunk:
                if token in tokens_dict:
                    tokens_dict[token] += 1
                else:
                    tokens_dict[token] = 1

            for token in tokens_dict:
                if token in df_dict:
                    df_dict[token] += 1
                else:
                    df_dict[token] = 1

            for token in tokens_dict:
                if token in inverted_index:
                    inverted_index[token][idx] = tokens_dict[token]
                else:
                    inverted_index[token] = {idx: tokens_dict[token]}

            tf_dict["tokens"] = tokens_dict
            tf_list.append(tf_dict)

        query_tokens = tokenize(query)

        idf_scores = {}

        for token in query_tokens:
            if token not in idf_scores and token in df_dict:
                n = len(retrieved_tokenized_chunks)
                df = df_dict[token]
                norm = 0.5
                idf = math.log(1 + ((n - df + norm) / (df + norm)))

                idf_scores[token] = idf

        avg_dl = all_chunks_len / len(retrieved_tokenized_chunks)

        k1 = 1.5
        b = 0.75

        final_scores = {}

        for token in query_tokens:
            if token not in inverted_index:
                continue

            idf = idf_scores[token]

            for idx, tf in inverted_index[token].items():
                chunk_len = tf_list[idx]["len"]

                tf_normalized = (
                    tf * (k1 + 1)
                ) / (
                    tf + k1 * (1 - b + b * (chunk_len / avg_dl))
                )

                final_scores[idx] = final_scores.get(idx, 0) + idf * tf_normalized

        return sorted(
            final_scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

    def score_normalization(self, bm25_score):


        if not bm25_score:
            return []

        values = [score for _, score in bm25_score]

        min_score = min(values)
        max_score = max(values)

        if max_score == min_score:
            return [(idx, 1.0) for idx, _ in bm25_score]

        return [
            (idx, (score - min_score) / (max_score - min_score))
            for idx, score in bm25_score
        ]

    def weighted_combination(self, normalized_bm25_score, normalized_semantic_score):

        alpha = 1

        bm25_scores = dict(normalized_bm25_score)
        semantic_scores = dict(normalized_semantic_score)

        all_indices = set(bm25_scores) | set(semantic_scores)

        weighted_scores = []

        for idx in all_indices:

            bm25 = bm25_scores.get(idx, 0.0)
            semantic = semantic_scores.get(idx, 0.0)

            score = alpha * bm25 + (1 - alpha) * semantic

            weighted_scores.append((idx, score))

        return sorted(
            weighted_scores,
            key=lambda item: item[1],
            reverse=True
        )

    def retrieve(self, query: str, k: int, embedding_model):

        bm25_score = self.bm25_score(query, Path(processed_path))
        semantic_score = self.semantic_score(query, k, Path(processed_path), embedding_model)

        normalized_bm25_score = self.score_normalization(bm25_score)
        normalized_semantic_score = self.score_normalization(semantic_score)

        weighted_score = self.weighted_combination(
            normalized_bm25_score,
            normalized_semantic_score
        )

        index_file = Path(processed_path) / "chunks.pkl"

        try:
            with open(index_file, "rb") as my_file:
                chunks = pickle.load(my_file)
        except FileNotFoundError:
            raise FileNotFoundError("Where is my index pickle file, Not found")
        return [
            chunks[idx]
            for idx, _ in weighted_score[:k]
        ]