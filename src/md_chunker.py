
from langchain_core.documents import Document


def md_chunker(max_chunk_size, chunk_overlap, text, path) -> list[Document]:

    if max_chunk_size <= 0:
        raise ValueError("max_chunk_size must be positive")

    if not 0 <= chunk_overlap < max_chunk_size:
        raise ValueError("Invalid chunk_overlap")

    chunks = []
    lines = text.splitlines(keepends=True)

    # Store each line with its original character position.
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

        # Handle a line larger than max_chunk_size.
        if len(line) > max_chunk_size:

            save_chunk()
            current = []
            current_size = 0

            # Split the oversized line using fixed-size chunking.
            line_chunks = fixed_size_chunker(
                max_chunk_size,
                chunk_overlap,
                line,
                str(path),
            )

            for chunk in line_chunks:
                chunk.metadata["first_character_index"] += position
                chunk.metadata["last_character_index"] += position

            chunks.extend(line_chunks)
            i += 1
            continue

        # If adding the line exceeds the maximum, save current chunk.
        if current_size + len(line) > max_chunk_size:

            save_chunk()

            # Preserve overlap using complete previous lines.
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

        # Preserve heading boundaries when possible.
        if line.lstrip().startswith("#") and current:

            save_chunk()
            current = []
            current_size = 0

        current.append((line, position))
        current_size += len(line)

        i += 1

    save_chunk()

    return chunks
