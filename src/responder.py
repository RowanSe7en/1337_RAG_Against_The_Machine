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

    if query not in cache_data or (query in cache_data and k != len(cache_data[query]["retrieved_sources"])):

        retrieved_sources = searcher(query, k)

        cache_data[query] = {
            "retrieved_sources": [
                source.model_dump()
                for source in retrieved_sources
            ],
            "answer": None
        }

    if not cache_data[query]["answer"]:

        is_changed = True

        retrieved_sources = [
            Document(**source)
            for source in cache_data[query]["retrieved_sources"]
        ]

        chunks = []

        for i, source in enumerate(retrieved_sources, start=1):

            with open(source.metadata["file_path"], 'r') as my_file:
                content = my_file.read()

            chunk_content = content[
                source.metadata["first_character_index"]:
                source.metadata["last_character_index"]
            ]

            chunks.append(f"Chunk {i}:\n{chunk_content}")

        retrieved_chunks = "\n\n".join(chunks)

        model_path = download_model()

        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(model_path)

        answer = ask_model(model, tokenizer, query, retrieved_chunks)

        cache_data[query]["answer"] = answer

    else:
        answer = cache_data[query]["answer"]

    if is_changed:
        with open(cache_data_file, 'w') as my_file:
            json.dump(cache_data, my_file, indent=4)

    return answer