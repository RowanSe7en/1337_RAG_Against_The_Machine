import ast
from langchain_core.documents import Document
from .fixed_size_chunker import fixed_size_chunker


def py_chunker(path, max_chunk_size, chunk_overlap):

    with open(path, "r", encoding="utf-8") as my_file:
        source_code = my_file.read()

    chunks = []
    lines = source_code.splitlines(keepends=True)
    nodes = ast.parse(source_code)

    line_offsets = []
    position = 0

    for line in lines:
        line_offsets.append(position)
        position += len(line)

    current_first = None
    current_last = None

    for node in nodes.body:

        start_line = node.lineno - 1
        end_line = node.end_lineno

        first = line_offsets[start_line]
        last = line_offsets[end_line] if end_line < len(lines) else len(source_code)

        if last - first > max_chunk_size:

            if current_first is not None:
                chunks.extend(
                    fixed_size_chunker(
                        max_chunk_size,
                        chunk_overlap,
                        source_code[current_first:current_last],
                        str(path),
                        start=current_first,
                    )
                )

                current_first = None
                current_last = None

            chunks.extend(
                fixed_size_chunker(
                    max_chunk_size,
                    chunk_overlap,
                    source_code[first:last],
                    str(path),
                    start=first,
                )
            )

            continue

        if current_first is not None and last - current_first > max_chunk_size:

            chunks.extend(
                fixed_size_chunker(
                    max_chunk_size,
                    chunk_overlap,
                    source_code[current_first:current_last],
                    str(path),
                    start=current_first,
                )
            )

            current_first = None
            current_last = None

        if current_first is None:
            current_first = first

        current_last = last

    if current_first is not None:
        chunks.extend(
            fixed_size_chunker(
                max_chunk_size,
                chunk_overlap,
                source_code[current_first:current_last],
                str(path),
                start=current_first,
            )
        )

    # # If the file has only comments or whitespace.
    # if not chunks:
    #     return fixed_size_chunker(
    #         max_chunk_size,
    #         chunk_overlap,
    #         source_code,
    #         str(path),
    #     )

    return chunks
