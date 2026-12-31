
import json
from pathlib import Path
from .searcher import searcher
from .utils import processed_dire, search_cache_file
from .model import ask_model, download_model
from transformers import AutoTokenizer, AutoModelForCausalLM


def responder(query, k, hybrid_retrieval):

    processed_path = Path(processed_dire)
    search_cache_path = processed_path / search_cache_file
    query_key = query.lower()
    is_changed = False

    try:
        with open(search_cache_path, 'r') as my_file:
            cache_data = json.load(my_file)
    except (FileNotFoundError, json.decoder.JSONDecodeError):
        cache_data = {}

    if (
        query_key not in cache_data
        or k != len(cache_data[query_key]["retrieved_sources"])
        or hybrid_retrieval != cache_data[query_key]["hybrid_retrieval"]
    ):
        retrieved_sources = searcher(query, k, hybrid_retrieval)

        cache_data.setdefault(query_key, {})[
            "retrieved_sources"
        ] = retrieved_sources

        cache_data[query_key]["answer"] = None
        cache_data[query_key]["hybrid_retrieval"] = hybrid_retrieval

    if not cache_data[query_key].get("answer"):

        retrieved_sources = cache_data[query_key]["retrieved_sources"]

        accumelated_chunks = []

        for i, source in enumerate(retrieved_sources, start=1):

            try:
                with open(source["file_path"], 'r') as my_file:
                    content = my_file.read()
            except FileNotFoundError:
                raise FileNotFoundError(
                    f"Missing file {source['file_path']}, "
                    "why you deleted it"
                )

            chunk_content = content[
                source["first_character_index"]:
                source["last_character_index"]
            ]

            accumelated_chunks.append(f"Chunk {i}:\n{chunk_content}")

        accumelated_chunks_string = "\n\n".join(accumelated_chunks)

        model_path = download_model()

        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(model_path)

        print("Generating the answer..., please wait ~30s\n")

        answer = ask_model(model, tokenizer, query, accumelated_chunks_string)

        cache_data[query_key]["answer"] = answer
        is_changed = True

    else:
        print("Fetching the answer from the cache...\n")

        answer = cache_data[query_key]["answer"]

    if is_changed:
        with open(search_cache_path, 'w') as my_file:
            json.dump(cache_data, my_file, indent=4)

    return answer
