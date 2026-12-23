
from langchain_core.documents import Document


def fixed_size_chunker(max_chunk_size, chunk_overlap, text: str, path: str) -> list[Document]:

    if max_chunk_size <= 0:
        raise ValueError("max_chunk_size must be positive")

    if not 0 <= chunk_overlap < max_chunk_size:
        raise ValueError("Invalid chunk_overlap")

    chunks = []
    start = 0

    while start < len(text):

        end = start + max_chunk_size
        content = text[start:end]

        chunks.append(
            Document(
                page_content=content,
                metadata={
                    "file_path": path,
                    "first_character_index": start,
                    "last_character_index": start + len(content) - 1,
                }
            )
        )

        start += max_chunk_size - chunk_overlap

    return chunks
