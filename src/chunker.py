import math
import uuid
import hashlib
from pathlib import Path
from .md_chunker import md_chunker
from .py_chunker import py_chunker
from .base_models import MinimalSource
from .semantic_spliter import SemanticSpliter
from langchain_core.documents import Document
from .fixed_size_chunker import fixed_size_chunker

def hash_id(path):

    sha256 = hashlib.sha256()

    with open(path, "rb") as my_file:

        for chunk in iter(lambda: my_file.read(4096), b""):
            sha256.update(chunk)

    return sha256.hexdigest()

class Chunker(SemanticSpliter):

    def __init__(self, max_chunk_size: int):
    
        self.max_chunk_size = max_chunk_size
        self.chunk_overlap = math.floor(max_chunk_size * 0.3)

    def add_metadata(self, chunks, path, embedding_model):

        embeddings = []

        for chunk in chunks:

            id = uuid.uuid4()
            chunk.id = str(id)
            chunk.metadata["hash"] = hash_id(str(path))

            MinimalSource(
                file_path=chunk.metadata["file_path"],
                first_character_index=chunk.metadata["first_character_index"],
                last_character_index=chunk.metadata["last_character_index"],
            )

            embedded_chunk = {}
            embedded_chunk['id'] = str(id)

            embedded_chunk['embeddings'] = embedding_model.encode(
                                                chunk.page_content,
                                                normalize_embeddings=True,
                                                convert_to_numpy=True,
                                                show_progress_bar=False,
                                            )
            embeddings.append(embedded_chunk)

        return (chunks, embeddings)

    def split_file(self, path: Path, embedding_model) -> list[Document]:
        """Split a file into chunks."""

        with open(path, "r", errors="ignore") as myfile:
            text = myfile.read()

        if path.suffix == ".md":
            chunks = md_chunker(self.max_chunk_size, self.chunk_overlap, text, path)

        elif path.suffix == ".py":
            chunks = py_chunker(path, self.max_chunk_size)

        else:
            chunks = fixed_size_chunker(self.max_chunk_size, self.chunk_overlap, text, str(path))

        return self.add_metadata(chunks, str(path), embedding_model)
