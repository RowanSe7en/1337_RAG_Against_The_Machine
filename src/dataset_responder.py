from langchain_core.documents import Document
from transformers import AutoTokenizer, AutoModelForCausalLM
from .base_models import StudentSearchResultsAndAnswer, MinimalAnswer
import json
from tqdm import tqdm
from .model import ask_model, download_model
from pathlib import Path
from .utils import processed_path

def dataset_responder(student_search_results_path, k, save_directory):

    dire = Path(processed_path)
    cache_data_file = dire / "cache_data.json"
    is_changed = False

    try:
        with open(cache_data_file, 'r') as my_file:
            cache_data = json.load(my_file)
    except (FileNotFoundError, json.decoder.JSONDecodeError):
        cache_data = {}

    with open(student_search_results_path, 'r') as my_file:
        retrived = json.load(my_file)

    all_retrived = retrived["search_results"]

    search_results = []
    model = None

    for retrive in tqdm(all_retrived, desc="Answering datasets", unit="question"):

        query = retrive["question"]
        r = {}

        if query not in cache_data or (query in cache_data and (k != len(cache_data[query]["retrieved_sources"]) or not cache_data[query]["answer"])):

            is_changed = True

            retrieved_sources = [
                                Document(**bm)
                                for bm in cache_data[query]["retrieved_sources"]
                            ]

            chunks = []

            for i, source in enumerate(retrieved_sources, start=1):
                with open(source.metadata["file_path"], 'r') as my_file:
                    content = my_file.read()
                    chunk_content = content[
                        source.metadata["first_character_index"]:source.metadata["last_character_index"]
                    ]

                chunks.append(f"Chunk {i}:\n{chunk_content}")

            retrieved_chunks = "\n\n".join(chunks)

            if not model:
                model_path = download_model()

                tokenizer = AutoTokenizer.from_pretrained(model_path)
                model = AutoModelForCausalLM.from_pretrained(model_path)

            answer = ask_model(model, tokenizer, query, retrieved_chunks)

            cache_data[query]["answer"] = answer
            cache_data[query]["retrieved_sources"] = [
                bm.model_dump()
                for bm in retrieved_sources
            ]

        else:

            answer = cache_data[query]["answer"]


        r["question_id"] = retrive["question_id"]
        r["question"] = retrive["question"]
        r["retrieved_sources"] = retrive["retrieved_sources"]
        r["answer"] = answer

        search_results.append(r)

        MinimalAnswer(**r)

    d = {}
    d["search_results"] = search_results
    d["k"] = k

    StudentSearchResultsAndAnswer(**d)

    if is_changed:
        with open(cache_data_file, 'w') as my_file:
            json.dump(cache_data, my_file, indent=4)

    save_directory.mkdir(parents=True, exist_ok=True)
    search_results_and_answer_file_path = Path(student_search_results_path).name
    save_file = save_directory / search_results_and_answer_file_path

    with open(save_file, 'w') as my_file:
        json.dump(d, my_file)
        print(f"Saved student_search_results_and_answer to {save_file}")
