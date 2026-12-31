import re
import math
import pickle
import numpy as np
from tqdm import tqdm
from pathlib import Path
from .MiniLM_model import MiniLM
from .utils import STOP_WORDS, processed_dire, chunks_file, embeddings_file, bm25_data_file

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


class BM25:

    def __init__(self, hybrid_retrieval):

        if hybrid_retrieval == "true":
            self.embedding_model = MiniLM().embedding_model

    def bm25_index(self, chunks, processed_path, old_chunks_len):

        tokenized_chunks = []

        for chunk in tqdm(chunks, desc="Tokenizing chunks", unit="chunk"):
            tokenized_chunks.append(tokenize(chunk.page_content))

        # tokenized_data = processed_path / "tokenized_data.pkl"

        # with open(tokenized_data, "wb") as my_file:
        #     pickle.dump(tokenized_chunks, my_file)

        df_dict = {}
        inverted_index = {}
        doc_lengths = []
        all_chunks_len = 0

        for idx, chunk in enumerate(tokenized_chunks):

            chunk_len = len(chunk)
            doc_lengths.append(chunk_len)
            all_chunks_len += chunk_len

            tokens_counter = {}

            for token in chunk:
                tokens_counter[token] = tokens_counter.get(token, 0) + 1

            for token, tf in tokens_counter.items():

                df_dict[token] = df_dict.get(token, 0) + 1

                # inverted index: token: {idx: tf, idx :tf}
                if token not in inverted_index:
                    inverted_index[token] = {}

                inverted_index[token][idx] = tf

        n = len(tokenized_chunks)
        avg_dl = all_chunks_len / n if n > 0 else 0

        bm25_data = {
            "n": n,
            "avg_dl": avg_dl,
            "df_dict": df_dict,
            "inverted_index": inverted_index,
            "doc_lengths": doc_lengths
        }

        bm25_data_path = processed_path / bm25_data_file

        with open(bm25_data_path, "wb") as my_file:
            pickle.dump(bm25_data, my_file)

        difference = len(chunks) - old_chunks_len

        if difference > 0:
            return f"Ingestion complete! Indexed {difference} chunks under {processed_path}"

        elif difference < 0:
            return f"Ingestion complete! Removed {abs(difference)} chunks from {processed_path}"

        return f"Ingestion complete! Indexed, but no change in chunk count under {processed_path}"


    def semantic_score(self, query: str, k: int, processed_path, embedding_model):

        index_embeddings_path = processed_path / embeddings_file

        try:
            with open(index_embeddings_path, "rb") as my_file:
                retrieved_embedded_chunks = pickle.load(my_file)
        except FileNotFoundError:
            raise FileNotFoundError("Embeddings pickle file Not found, run first $> make index hybrid_retrieval='true'")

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

    def bm25_score(self, query: str, k: int, processed_path):

        bm25_data_path = processed_path / bm25_data_file

        try:
            with open(bm25_data_path, "rb") as my_file:
                bm25_data = pickle.load(my_file)
        except FileNotFoundError:
            raise FileNotFoundError("Where is my BM25 index pickle file, Not found")

        n = bm25_data["n"]
        avg_dl = bm25_data["avg_dl"]
        df_dict = bm25_data["df_dict"]
        inverted_index = bm25_data["inverted_index"]
        doc_lengths = bm25_data["doc_lengths"]

        query_tokens = set(tokenize(query))

        norm = 0.5
        k1 = 1.5
        b = 0.75

        final_scores = {}

        for token in query_tokens:

            if token not in inverted_index:
                continue

            df = df_dict[token]

            idf = math.log(
                1 + ((n - df + norm) / (df + norm))
            )

            for idx, tf in inverted_index[token].items():

                chunk_len = doc_lengths[idx]

                tf_normalized = (
                    tf * (k1 + 1)
                ) / (
                    tf + k1 * (1 - b + b * (chunk_len / avg_dl))
                )

                final_scores[idx] = (
                    final_scores.get(idx, 0) + idf * tf_normalized
                )

        return sorted(
            final_scores.items(),
            key=lambda item: item[1],
            reverse=True
        )[:k]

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

        alpha = 0.4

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

    def retrieve(self, query: str, k: int, embedding_model, hybrid_retrieval: bool = True):

        bm25_score = self.bm25_score(query, k, Path(processed_dire))

        if hybrid_retrieval == "true":
            semantic_score = self.semantic_score(
                query, k, Path(processed_dire), embedding_model
            )

            normalized_bm25_score = self.score_normalization(bm25_score)
            normalized_semantic_score = self.score_normalization(semantic_score)

            weighted_score = self.weighted_combination(
                normalized_bm25_score,
                normalized_semantic_score
            )
        else:
            weighted_score = bm25_score

        index_path = Path(processed_dire) / chunks_file

        try:
            with open(index_path, "rb") as my_file:
                chunks = pickle.load(my_file)
        except FileNotFoundError:
            raise FileNotFoundError("Where is my index pickle file, Not found")

        return [
            chunks[idx]
            for idx, _ in weighted_score[:k]
        ]
