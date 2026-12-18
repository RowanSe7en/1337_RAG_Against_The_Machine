import json
import pickle
import hashlib
from tqdm import tqdm
from pathlib import Path
from .chunker import Chunker
from .MiniLM_model import MiniLM
from .bm25 import BM25Retriever
from .utils import UNSUPPORTED_EXTENSIONS, corpus_path, processed_path


def hash_id(path):

    sha256 = hashlib.sha256()

    with open(path, "rb") as my_file:

        for chunk in iter(lambda: my_file.read(4096), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def indexer(max_chunk_size):

    if max_chunk_size < 10:
        print("falling back to the default max_chunk_size = 2000")
        max_chunk_size = 2000

    chunker = Chunker(max_chunk_size)

    dire = Path(processed_path)
    index_file = dire / "chunks.pkl"
    index_embeddings_file = dire / "embeddings.pkl"
    cache_hash_metadata_file = dire / "hash_metadata.json"

    dire.mkdir(parents=True, exist_ok=True)

    try:
        with open(cache_hash_metadata_file, "r") as my_file:
            cached_hash_metadata = json.load(my_file)
    except (FileNotFoundError, json.decoder.JSONDecodeError):
        cached_hash_metadata = {}

    try:
        with open(index_file, "rb") as my_file:
            all_chunks = pickle.load(my_file)
    except FileNotFoundError:
        all_chunks = []

    try:
        with open(index_embeddings_file, "rb") as my_file:
            all_embeddings = pickle.load(my_file)
    except FileNotFoundError:
        all_embeddings = []

    hash_metadata = cached_hash_metadata.copy()
    old_chunks_len = len(all_chunks)

    paths = list(Path(corpus_path).rglob("*"))

    is_changed = False
    embedding_model = None

    for path in tqdm(paths, desc="Chunking files", unit="file"):

        if ".git" in path.parts or not path.is_file():
            continue

        if path.suffix in UNSUPPORTED_EXTENSIONS:
            continue

        current_hash = hash_id(str(path))
        path_str = str(path)

        if (
            path_str in cached_hash_metadata
            and cached_hash_metadata[path_str]["hash"] == current_hash
        ):
            continue

        is_changed = True

        if path_str in cached_hash_metadata:

            old_hash = cached_hash_metadata[path_str]["hash"]

            all_chunks = [
                chunk for chunk in all_chunks
                if chunk.metadata["hash"] != old_hash
            ]

            chunk_ids = {chunk.id for chunk in all_chunks}

            all_embeddings = [
                emb for emb in all_embeddings
                if emb["id"] in chunk_ids
            ]

        if embedding_model is None:
            embedding_model = MiniLM().embedding_model

        chunks, embeddings = chunker.split_file(path, embedding_model)

        all_chunks.extend(chunks)
        all_embeddings.extend(embeddings)

        hash_metadata[path_str] = {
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

    for key in hash_metadata.keys():
        if key not in existing_paths:
            should_be_removed.append(key)

    if should_be_removed:

        for path in should_be_removed:
            del hash_metadata[path]

        all_chunks = [
            chunk for chunk in all_chunks
            if chunk.metadata["file_path"] not in should_be_removed
        ]

        chunk_ids = {chunk.id for chunk in all_chunks}

        all_embeddings = [
            emb for emb in all_embeddings
            if emb["id"] in chunk_ids
        ]

    if is_changed or should_be_removed:

        with open(cache_hash_metadata_file, "w") as my_file:
            json.dump(hash_metadata, my_file, indent=4)

        with open(index_file, "wb") as my_file:
            pickle.dump(all_chunks, my_file)

        with open(index_embeddings_file, "wb") as my_file:
            pickle.dump(all_embeddings, my_file)

        bm25Retriever = BM25Retriever()
        message = bm25Retriever.bm25_index(all_chunks, dire, old_chunks_len)

    else:
        message = "Ingestion complete! Indexed Nothing, because nothing changed"

    return message
