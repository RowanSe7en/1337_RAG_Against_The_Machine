from langchain_core.documents import Document

def fixed_size_chunker(max_chunk_size, chunk_overlap, text: str, path: str, start=0):

    chunks = []
    position = 0

    while position < len(text):

        end = position + max_chunk_size
        content = text[position:end]

        chunks.append(
            Document(
                page_content=content,
                metadata={
                    "file_path": path,
                    "first_character_index": start + position,
                    "last_character_index": start + position + len(content) - 1,
                }
            )
        )

        position += max_chunk_size - chunk_overlap

    return chunks