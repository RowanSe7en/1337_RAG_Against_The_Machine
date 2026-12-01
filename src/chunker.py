import math
import uuid
from pathlib import Path
from .base_models import MinimalSource
from langchain_core.documents import Document
from .semantic_spliter import SemanticSpliter
from .utils import html_separators, shell_separators
from .splitters import py_splitter, separators_splitter, language_splitter
from .MiniLM_model import MiniLM
import hashlib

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

    def add_metadata(self, chunks, path):

        embeddings = []
        embedding_model = None

        for chunk in chunks:
            chunk.metadata["file_path"] = path
            id = uuid.uuid4()
            chunk.id = str(id)
            chunk.metadata["hash"] = hash_id(str(path))

            if "start_index" in chunk.metadata:
                start = chunk.metadata.pop("start_index")

                chunk.metadata["first_character_index"] = start
                chunk.metadata["last_character_index"] = (
                    start + len(chunk.page_content)
                )

            MinimalSource(
                file_path=chunk.metadata["file_path"],
                first_character_index=chunk.metadata["first_character_index"],
                last_character_index=chunk.metadata["last_character_index"],
            )

            embedded_chunk = {}
            embedded_chunk['id'] = str(id)

            if not embedding_model:
                embedding_model = MiniLM().embedding_model

            embedded_chunk['embeddings'] = embedding_model.encode(
                                                chunk.page_content,
                                                normalize_embeddings=True,
                                                convert_to_numpy=True,
                                                show_progress_bar=False,
                                            )
            embeddings.append(embedded_chunk)

        return (chunks, embeddings)

    def split_file(self, path: Path) -> list[Document]:
        """Split a file into chunks."""

        with open(path, "r", errors="ignore") as myfile:
            text = myfile.read()

        if path.suffix == ".py":
            chunks = py_splitter(self.max_chunk_size, self.chunk_overlap, text)

        elif path.suffix in {".html", ".htm"}:

            chunks = separators_splitter(self.max_chunk_size, self.chunk_overlap, html_separators, text)

        elif path.suffix in {".sh", ".sample"}:

            chunks = separators_splitter(self.max_chunk_size, self.chunk_overlap, shell_separators, text)

        elif path.suffix == ".js":
            chunks = language_splitter(self.max_chunk_size, self.chunk_overlap, "js", text)

        elif path.suffix in {".h", ".hpp", ".cuh", ".cpp", ".cu", ".inl",}:
            chunks = language_splitter(self.max_chunk_size, self.chunk_overlap, "cpp", text)

        else:
            chunks = self.semantic_split(text,str(path),)

        return self.add_metadata(chunks, str(path))
