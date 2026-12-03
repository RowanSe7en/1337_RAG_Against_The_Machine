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
    embedding_model = None

    if query.lower() not in cache_data or k != len(cache_data[query.lower()]["retrieved_sources"]):

        print("Generating the search result...\n")

        if not embedding_model:
            bm25Retriever = BM25Retriever()
            embedding_model = bm25Retriever.embedding_model

        best_matches = bm25Retriever.retrieve(query, k, embedding_model)

        retrieved_sources = []
        for bm in best_matches:
            file_dict = {}
            file_dict['file_path'] = bm.metadata['file_path']
            file_dict['first_character_index'] = bm.metadata['first_character_index']
            file_dict['last_character_index'] = bm.metadata['last_character_index']
            retrieved_sources.append(file_dict)

        cache_data[query.lower()] = {"retrieved_sources": retrieved_sources, "answer": None}

        with open(cache_data_file, 'w') as my_file:
            json.dump(cache_data, my_file, indent=4)

        return retrieved_sources

    else:
        print("Fetching the search result from the cache...\n")
        retrieved_sources = cache_data[query.lower()]["retrieved_sources"]

        return retrieved_sources

