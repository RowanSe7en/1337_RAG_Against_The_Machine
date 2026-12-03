from langchain_core.documents import Document
from transformers import AutoTokenizer, AutoModelForCausalLM
from .searcher import searcher
from .utils import processed_path
from pathlib import Path
from .model import ask_model, download_model
import json


def responder(query, k):

    dire = Path(processed_path)
    cache_data_file = dire / "cache_data.json"
    is_changed = False

    try:
        with open(cache_data_file, 'r') as my_file:
            cache_data = json.load(my_file)
    except (FileNotFoundError, json.decoder.JSONDecodeError):
        cache_data = {}

    if (
    query.lower() not in cache_data
    or k != len(cache_data[query.lower()]["retrieved_sources"])
    or not cache_data[query.lower()].get("answer")
):

        if (
            query.lower() not in cache_data
            or k != len(cache_data[query.lower()]["retrieved_sources"])
        ):
            retrieved_sources = searcher(query, k)
            cache_data.setdefault(query.lower(), {})["retrieved_sources"] = retrieved_sources

        else:
            retrieved_sources = cache_data[query.lower()]["retrieved_sources"]

        cache_data[query.lower()]["answer"] = None

    if not cache_data[query.lower()]["answer"]:

        is_changed = True

        retrieved_sources = cache_data[query.lower()]["retrieved_sources"]

        chunks = []

        for i, source in enumerate(retrieved_sources, start=1):

            try:
                with open(source["file_path"], 'r') as my_file:
                    content = my_file.read()
            except FileNotFoundError:
                raise FileNotFoundError(f"Missing file {source["file_path"]}, why you deleted it")

            chunk_content = content[
                source["first_character_index"]:
                source["last_character_index"]
            ]

            chunks.append(f"Chunk {i}:\n{chunk_content}")

        retrieved_chunks = "\n\n".join(chunks)

        model_path = download_model()

        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(model_path)
        print("Generating the answer..., please wait ~30s\n")

        answer = ask_model(model, tokenizer, query, retrieved_chunks)

        cache_data[query.lower()]["answer"] = answer

    else:
        print("Fetching the answer from the cache...\n")

        answer = cache_data[query.lower()]["answer"]

    if is_changed:
        with open(cache_data_file, 'w') as my_file:
            json.dump(cache_data, my_file, indent=4)

    return answer