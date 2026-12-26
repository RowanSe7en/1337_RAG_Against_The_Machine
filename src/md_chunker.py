
from langchain_core.documents import Document
from .fixed_size_chunker import fixed_size_chunker


def md_chunker(max_chunk_size, chunk_overlap, text, path) -> list[Document]:

    chunks = []
    lines = text.splitlines(keepends=True)

    line_data = []
    position = 0

    for line in lines:
        line_data.append((line, position))
        position += len(line)

    current = []
    current_size = 0

    def save_chunk():

        nonlocal current, current_size

        if not current:
            return

        content = "".join(line for line, _ in current)
        start = current[0][1]
        end = start + len(content)

        chunks.append(
            Document(
                page_content=content,
                metadata={
                    "file_path": str(path),
                    "first_character_index": start,
                    "last_character_index": end - 1,
                }
            )
        )

    i = 0

    while i < len(line_data):

        line, position = line_data[i]

        if len(line) > max_chunk_size:

            save_chunk()
            current = []
            current_size = 0

            line_chunks = fixed_size_chunker(
                max_chunk_size,
                chunk_overlap,
                line,
                str(path),
                position
            )

            chunks.extend(line_chunks)
            i += 1
            continue

        if current_size + len(line) > max_chunk_size:

            save_chunk()

            overlap = []
            overlap_size = 0

            for previous_line in reversed(current):

                previous_size = len(previous_line[0])

                if overlap_size + previous_size > chunk_overlap:
                    break

                overlap.insert(0, previous_line)
                overlap_size += previous_size

            current = overlap
            current_size = overlap_size

            continue

            save_chunk()
            current = []
            current_size = 0

        current.append((line, position))
        current_size += len(line)

        i += 1

    save_chunk()

    return chunks
