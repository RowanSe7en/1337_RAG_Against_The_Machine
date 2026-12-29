import json
from pathlib import Path
from .bm25 import BM25
from .utils import processed_dire, search_cache_file

def searcher(query, k, use_semantic):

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

    if query.lower() not in cached_data or k != len(cached_data[query.lower()]["retrieved_sources"]) or cached_data[query.lower()]["use_semantic"] != use_semantic:

        print("Generating the search result...")

        bm25 = BM25(use_semantic)
        if use_semantic == "true":
            embedding_model = bm25.embedding_model

        best_matches = bm25.retrieve(query, k, embedding_model, use_semantic)

        retrieved_sources = []
        for bm in best_matches:
            file_dict = {}
            file_dict['file_path'] = bm.metadata['file_path']
            file_dict['first_character_index'] = bm.metadata['first_character_index']
            file_dict['last_character_index'] = bm.metadata['last_character_index']
            retrieved_sources.append(file_dict)

        cached_data[query.lower()] = {"retrieved_sources": retrieved_sources, "answer": None, "use_semantic": use_semantic}

        with open(search_cache_path, 'w') as my_file:
            json.dump(cached_data, my_file, indent=4)

        return retrieved_sources

    else:
        print("Fetching the search result from the cache...")
        retrieved_sources = cached_data[query.lower()]["retrieved_sources"]

        return retrieved_sources

