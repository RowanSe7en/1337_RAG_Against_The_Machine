import json
import pickle
from tqdm import tqdm
from .bm25 import BM25
from pathlib import Path
from .chunker import Chunker
from .hasher256 import hash_it
from .MiniLM_model import MiniLM
from .utils import max_chunk_size as corrected_max_chunk_size
from .utils import UNSUPPORTED_EXTENSIONS, corpus_file, processed_dire, chunks_file, embeddings_file, hash_metadata_file

def indexer(max_chunk_size, use_embeddings):

    if max_chunk_size < 1000:
        print("falling back to the default max_chunk_size = 2000")
        max_chunk_size = corrected_max_chunk_size

    chunker = Chunker(max_chunk_size)

    processed_path = Path(processed_dire)
    index_path = processed_path / chunks_file
    index_embeddings_path = processed_path / embeddings_file
    cache_hash_metadata_path = processed_path / hash_metadata_file

    processed_path.mkdir(parents=True, exist_ok=True)

    try:
        with open(cache_hash_metadata_path, "r") as my_file:
            cached_hash_metadata = json.load(my_file)
    except (FileNotFoundError, json.decoder.JSONDecodeError):
        cached_hash_metadata = {"paths_data": {}, "use_embeddings": use_embeddings}

    try:
        with open(index_path, "rb") as my_file:
            all_chunks = pickle.load(my_file)
    except FileNotFoundError:
        all_chunks = []

    try:
        with open(index_embeddings_path, "rb") as my_file:
            all_embeddings = pickle.load(my_file)
    except FileNotFoundError:
        all_embeddings = []

    old_chunks_len = len(all_chunks)

    paths = list(Path(corpus_file).rglob("*"))

    is_changed = False
    embedding_model = None
    bm25 = None

    paths_data = cached_hash_metadata["paths_data"]

    for path in tqdm(paths, desc="Chunking files", unit="file"):

        if ".git" in path.parts or not path.is_file():
            continue

        if path.suffix in UNSUPPORTED_EXTENSIONS:
            continue

        path_str = str(path)
        current_hash = hash_it(path_str)

        if (
            path_str in paths_data
            and paths_data[path_str]["hash"] == current_hash
            and cached_hash_metadata["use_embeddings"] == use_embeddings
        ):
            continue

        is_changed = True
        cached_hash_metadata["use_embeddings"] = use_embeddings

        if path_str in paths_data:

            old_hash = paths_data[path_str]["hash"]

            all_chunks = [
                chunk for chunk in all_chunks
                if chunk.metadata["hash"] != old_hash
            ]

            if all_embeddings:

                chunk_ids = {chunk.id for chunk in all_chunks}

                all_embeddings = [
                    emb for emb in all_embeddings
                    if emb["id"] in chunk_ids
                ]

        if bm25 is None :
            bm25 = BM25(use_embeddings)
        if embedding_model is None and use_embeddings == "true":
            embedding_model = bm25.embedding_model

        chunks, embeddings = chunker.split_file(path, embedding_model)

        all_chunks.extend(chunks)
        if embeddings:
            all_embeddings.extend(embeddings)

        paths_data[path_str] = {
            "ids": [chunk.id for chunk in chunks],
            "hash": current_hash
        }

    existing_paths = {
        str(path)
        for path in paths
        if path.is_file()
        and path.suffix not in UNSUPPORTED_EXTENSIONS
        and ".git" not in path.parts
    }

    should_be_removed = []

    for key in paths_data.keys():
        if key not in existing_paths:
            should_be_removed.append(key)

    if should_be_removed:

        for path in should_be_removed:
            del paths_data[path]

        all_chunks = [
            chunk for chunk in all_chunks
            if chunk.metadata["file_path"] not in should_be_removed
        ]

        if all_embeddings:

            chunk_ids = {chunk.id for chunk in all_chunks}

            all_embeddings = [
                emb for emb in all_embeddings
                if emb["id"] in chunk_ids
            ]

    if is_changed or should_be_removed:

        with open(cache_hash_metadata_path, "w") as my_file:
            json.dump(cached_hash_metadata, my_file, indent=4)

        with open(index_path, "wb") as my_file:
            pickle.dump(all_chunks, my_file)

        if all_embeddings:

            with open(index_embeddings_path, "wb") as my_file:
                pickle.dump(all_embeddings, my_file)

        if bm25 is None :
            bm25 = BM25(use_embeddings)

        message = bm25.bm25_index(all_chunks, processed_path, old_chunks_len)

    else:
        message = "Ingestion complete! Indexed Nothing, because nothing changed"

    return message
