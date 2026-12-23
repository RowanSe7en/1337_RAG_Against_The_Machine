
import ast
from langchain_core.documents import Document
from .fixed_size_chunker import fixed_size_chunker


def py_chunker(path, max_chunk_size):

    chunk_overlap = int(max_chunk_size * 0.3)

    with open(path, "r", encoding="utf-8") as my_file:
        source_code = my_file.read()

    chunks = []
    lines = source_code.splitlines(keepends=True)
    tree = ast.parse(source_code)

    # Calculate the starting character index of every line.
    line_offsets = []
    position = 0

    for line in lines:
        line_offsets.append(position)
        position += len(line)

    for node in tree.body:

        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):

            start_line = node.lineno - 1
            end_line = node.end_lineno

            # Include decorators.
            if node.decorator_list:
                start_line = min(
                    start_line,
                    min(d.lineno - 1 for d in node.decorator_list)
                )

            first = line_offsets[start_line]
            last = sum(len(line) for line in lines[:end_line])

            content = source_code[first:last]

            if len(content) <= max_chunk_size:

                chunks.append(
                    Document(
                        page_content=content,
                        metadata={
                            "file_path": str(path),
                            "first_character_index": first,
                            "last_character_index": last - 1,
                        }
                    )
                )

            else:

                fixed_chunks = fixed_size_chunker(
                    max_chunk_size,
                    chunk_overlap,
                    content,
                    str(path),
                )

                for chunk in fixed_chunks:
                    chunk.metadata["first_character_index"] += first
                    chunk.metadata["last_character_index"] += first

                chunks.extend(fixed_chunks)

    # If no functions or classes were found, chunk the entire file.
    if not chunks:
        return fixed_size_chunker(
            max_chunk_size,
            chunk_overlap,
            source_code,
            str(path),
        )

    return chunks
