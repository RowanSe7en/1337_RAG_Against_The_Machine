import math
import uuid
from pathlib import Path
from .hasher256 import hash_it
from .md_chunker import md_chunker
from .py_chunker import py_chunker
from .base_models import MinimalSource
from .semantic_spliter import SemanticSpliter
from langchain_core.documents import Document
from .fixed_size_chunker import fixed_size_chunker


class Chunker(SemanticSpliter):

    def __init__(self, max_chunk_size: int):
    
        self.max_chunk_size = max_chunk_size
        self.chunk_overlap = math.floor(max_chunk_size * 0.3)

    def create_embeddings(self, id, embedding_model, page_content):
        embedded_chunk = {}
        embedded_chunk['id'] = str(id)

        embedded_chunk['embeddings'] = embedding_model.encode(
                                            page_content,
                                            normalize_embeddings=True,
                                            convert_to_numpy=True,
                                            show_progress_bar=False,
                                        )
        return embedded_chunk

    def embedding_and_ids(self, chunks, path, embedding_model):

        embeddings = []

        for chunk in chunks:

            id = uuid.uuid4()
            chunk.id = str(id)
            chunk.metadata["hash"] = hash_it(str(path))

            MinimalSource(
                file_path=chunk.metadata["file_path"],
                first_character_index=chunk.metadata["first_character_index"],
                last_character_index=chunk.metadata["last_character_index"],
            )

            if embedding_model:
                embeddings.append(self.create_embeddings(id, embedding_model, chunk.page_content))

        return (chunks, embeddings)

    def split_file(self, path: Path, embedding_model) -> list[Document]:
        """Split a file into chunks."""

        with open(path, "r", errors="ignore") as myfile:
            content = myfile.read()

        if path.suffix == ".py":
            chunks = py_chunker(path, self.max_chunk_size, self.chunk_overlap)

        else:
            chunks = fixed_size_chunker(self.max_chunk_size, self.chunk_overlap, content, str(path), 0)

        return self.embedding_and_ids(chunks, str(path), embedding_model)
