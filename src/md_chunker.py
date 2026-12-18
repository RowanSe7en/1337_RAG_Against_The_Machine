from langchain_core.documents import Document


def md_chunker(max_chunk_size, chunk_overlap, text, path) -> list[Document]:

    splitlines = text.splitlines()
    start = 0
    start_idx = 0
    last = 0
    chunks = []

    while last < len(splitlines):
        string = ""

        if start_idx != 0:
            working_max_chunk_size = max_chunk_size - chunk_overlap
        else:
            working_max_chunk_size = max_chunk_size

        for e in splitlines[start:]:
            if len(string) + max(1, len(e)) < working_max_chunk_size:
                last += 1
                if len(e) > 0:
                    string += e
                else:
                    string += '\n'

            else:
                break

        if len(splitlines) <= last:
            last -= 1

        new_last = last

        for e in splitlines[last:start - 1 if start > 0 else None:-1]:
            if e and e[0] == "#":
                new_last -= 1
                break
            new_last -= 1

        if start == new_last + 1:
            new_last = last

        content = "\n".join(splitlines[start:new_last + 1])

        if start_idx != 0:

            new_start = max(0, start_idx - chunk_overlap)
            content = text[new_start:start_idx] + content
            start_idx = new_start

        chunks.append(
            Document(
                page_content=content,
                metadata={
                    "file_path": str(path),
                    "first_character_index": start_idx,
                    "last_character_index": start_idx + len(content),
                },
            )
        )

        start = new_last + 1
        last = new_last + 1
        start_idx += len(content) + 1

    return chunks
