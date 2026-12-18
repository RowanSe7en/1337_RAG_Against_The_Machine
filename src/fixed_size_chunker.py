from langchain_core.documents import Document


def fixed_size_chunker(max_chunk_size, chunk_overlap, text: str, path: str) -> list[Document]:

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
                    "last_character_index": end,
                }
            )
        )

        start += max_chunk_size - chunk_overlap

    return chunks