import json
from pathlib import Path
from .bm25 import BM25
from .utils import processed_dire, search_cache_file

def searcher(query, k, hybrid_retrieval):

    if not query.strip():
        raise ValueError("query cannot be empty")
    if k <= 0:
        print("falling back to the default top-k = 5")
        k = 5

    processed_path = Path(processed_dire)
    search_cache_path = processed_path / search_cache_file

    try:
        with open(search_cache_path, 'r') as my_file:
            cached_data = json.load(my_file)
    except (FileNotFoundError, json.decoder.JSONDecodeError):
        cached_data = {}

    embedding_model = None

    if query.lower() not in cached_data or k != len(cached_data[query.lower()]["retrieved_sources"]) or cached_data[query.lower()]["hybrid_retrieval"] != hybrid_retrieval:

        print("Generating the search result...")

        bm25 = BM25(hybrid_retrieval)
        if hybrid_retrieval == "true":
            embedding_model = bm25.embedding_model

        best_matches = bm25.retrieve(query, k, embedding_model, hybrid_retrieval)

        retrieved_sources = []
        for bm in best_matches:
            file_dict = {}
            file_dict['file_path'] = bm.metadata['file_path']
            file_dict['first_character_index'] = bm.metadata['first_character_index']
            file_dict['last_character_index'] = bm.metadata['last_character_index']
            retrieved_sources.append(file_dict)

        cached_data[query.lower()] = {"retrieved_sources": retrieved_sources, "answer": None, "hybrid_retrieval": hybrid_retrieval}

        with open(search_cache_path, 'w') as my_file:
            json.dump(cached_data, my_file, indent=4)

        return retrieved_sources

    else:
        print("Fetching the search result from the cache...")
        retrieved_sources = cached_data[query.lower()]["retrieved_sources"]

        return retrieved_sources

