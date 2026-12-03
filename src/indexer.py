import pickle
from pathlib import Path
from src.chunker import Chunker
from src.retriever import BM25Retriever
from tqdm import tqdm
from .utils import UNSUPPORTED_EXTENSIONS, corpus_path, processed_path
import hashlib
import json
from .MiniLM_model import MiniLM

def hash_id(path):

    sha256 = hashlib.sha256()

    with open(path, "rb") as my_file:

        for chunk in iter(lambda: my_file.read(4096), b""):
            sha256.update(chunk)

    return sha256.hexdigest()

def indexer(max_chunk_size):

    if max_chunk_size < 10:
        print("falling back to the default max_chunk_size = 1700")
        max_chunk_size = 1700

    all_chunks = []
    all_embeddings = []

    chunker = Chunker(max_chunk_size)
    paths = list(Path(corpus_path).rglob("*"))

    dire = Path(processed_path)
    index_file = dire / "chunks.pkl"
    hash_metadata_file = dire / "hash_metadata.json"
    index_embeddings_file = dire / "embeddings.pkl"

    try:
        with open(hash_metadata_file, 'r') as my_file:
            hashed_metadata = json.load(my_file)
    except FileNotFoundError:
        hashed_metadata = {}
    except json.decoder.JSONDecodeError:
        hashed_metadata = {}
        
    hash_metadata = hashed_metadata
    is_changed = False
    embedding_model = None

    for path in tqdm(
        paths,
        desc="Chunking files",
        unit="file",
    ):
        if ".git" in path.parts or (str(path) in hashed_metadata and hashed_metadata[str(path)]["hash"] == hash_id(str(path))):
            continue

        if str(path) in hashed_metadata and hashed_metadata[str(path)]["hash"] != hash_id(str(path)):

            try:
                with open(index_file, "rb") as my_file:
                    imported_chunks = pickle.load(my_file)
            except FileNotFoundError:
                raise FileNotFoundError("Where is my index pickle file, Not found")

            try:
                with open(index_embeddings_file, "rb") as my_file:
                    imported_embeddings = pickle.load(my_file)
            except FileNotFoundError:
                raise FileNotFoundError("Where is my index embeddings file, Not found")

            imported_chunks = [
                chunk for chunk in imported_chunks
                if chunk.metadata["hash"] != hashed_metadata[str(path)]["hash"]
            ]

            chunk_ids = {chunk.id for chunk in imported_chunks}

            imported_embeddings = [
                emb for emb in imported_embeddings
                if emb["id"] in chunk_ids
            ]

        if path.is_file() and path.suffix not in UNSUPPORTED_EXTENSIONS:
            is_changed = True

            if not embedding_model:
                embedding_model = MiniLM().embedding_model

            chunks, embeddings = chunker.split_file(path, embedding_model)
            all_chunks.extend(chunks)
            all_embeddings.extend(embeddings)
            hash_metadata[str(path)] = {"ids": [chunk.id for chunk in chunks], "hash": hash_id(str(path))}

    if is_changed:

        with open(hash_metadata_file, 'w') as my_file:
            json.dump(hash_metadata, my_file, indent=4)

        dire.mkdir(parents=True, exist_ok=True)

        with open(index_file, "wb") as my_file:
            pickle.dump(all_chunks, my_file)

        with open(index_embeddings_file, "wb") as my_file:
            pickle.dump(all_embeddings, my_file)

        bm25Retriever = BM25Retriever()
        message = bm25Retriever.bm25_index(all_chunks, dire)

    else:
        message = f"Ingestion complete! Indexed Nothing, because nothing changed"

    return message
