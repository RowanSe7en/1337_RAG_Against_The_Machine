
import ast
from langchain_core.documents import Document


def code_chunker(path, max_chunk_size=1700):

    chunk_overlap = int(max_chunk_size * 0.3)

    with open(path, "r") as my_file:
        source_code = my_file.read()

    tree = ast.parse(source_code)
    chunks = []

    lines = source_code.splitlines(keepends=True)

    line_offsets = []
    position = 0

    for line in lines:
        line_offsets.append(position)
        position += len(line)

    def get_index(line, column):
        prefix = lines[line - 1].encode()[:column].decode()
        return line_offsets[line - 1] + len(prefix)

    for node in tree.body:

        if not hasattr(node, "end_lineno"):
            continue

        start_line = node.lineno

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.decorator_list:
                start_line = min(d.lineno for d in node.decorator_list)

        start = get_index(start_line, 0)
        end = get_index(node.end_lineno, node.end_col_offset)

        code = source_code[start:end]

        if not code.strip():
            continue

        step = max_chunk_size - chunk_overlap

        for i in range(0, len(code), step):

            chunk = code[i:i + max_chunk_size]

            first = start + i
            last = first + len(chunk) - 1

            chunks.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "file_path": str(path),
                        "first_character_index": first,
                        "last_character_index": last,
                    },
                )
            )

            if i + max_chunk_size >= len(code):
                break

    return chunks
