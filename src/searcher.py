from langchain_core.documents import Document
from pathlib import Path
from src.retriever import BM25Retriever
from .utils import processed_path
import json

def searcher(query, k):

    if not query.strip():
        raise ValueError("query cannot be empty")
    if k <= 0:
        print("falling back to the default top-k = 5")
        k = 5

    dire = Path(processed_path)
    cache_data_file = dire / "cache_data.json"

    try:
        with open(cache_data_file, 'r') as my_file:
            cached_data = json.load(my_file)
    except FileNotFoundError:
        cached_data = {}
    except json.decoder.JSONDecodeError:
        cached_data = {}

    cache_data = cached_data
    model = None

    if query not in cache_data or (query in cache_data and k != len(cache_data[query]["retrieved_sources"])):

        if not model:
            bm25Retriever = BM25Retriever()
            model = bm25Retriever.embedding_model

        best_matches = bm25Retriever.retrieve(query, k, model)

        cache_data[query] = {"retrieved_sources": [
                bm.model_dump()
                for bm in best_matches
            ], "answer": None}

        with open(cache_data_file, 'w') as my_file:
            json.dump(cache_data, my_file, indent=4)

        return best_matches

    else:

        best_matches = [
                        Document(**bm)
                        for bm in cache_data[query]["retrieved_sources"]
                    ]

        return best_matches

