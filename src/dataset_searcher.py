
import json
from tqdm import tqdm
from pathlib import Path

from .bm25 import BM25
from .utils import processed_dire, search_cache_file
from .base_models import RagDataset, MinimalSearchResults, StudentSearchResults


def dataset_searcher(dataset_path, k, save_directory, hybrid_retrieval):

    if k <= 0:
        print("falling back to the default top-k = 5")
        k = 5

    try:
        with open(dataset_path, 'r') as my_file:
            questions = json.load(my_file)
    except FileNotFoundError:
        raise FileNotFoundError(
            "Where is the UnansweredQuestions file, Not found"
        )
    except json.decoder.JSONDecodeError:
        raise ValueError("invalid json format")

    res_dict = {"search_results": [], "k": k}

    rag_questions = questions["rag_questions"]

    RagDataset(**questions)

    processed_path = Path(processed_dire)
    search_cache_path = processed_path / search_cache_file

    try:
        with open(search_cache_path, 'r') as my_file:
            cached_data = json.load(my_file)
    except (FileNotFoundError, json.decoder.JSONDecodeError):
        cached_data = {}

    is_changed = False
    embedding_model = None
    bm25 = None

    for question in tqdm(
        rag_questions,
        desc="Searching datasets",
        unit="question"
    ):

        question_id = question['question_id']
        question = question['question']

        if (
            question.lower() not in cached_data
            or len(cached_data[question.lower()]["retrieved_sources"]) != k
            or cached_data[question.lower()]["hybrid_retrieval"] != hybrid_retrieval
        ):

            if bm25 is None:
                bm25 = BM25(hybrid_retrieval)
            if embedding_model is None and hybrid_retrieval == "true":
                embedding_model = bm25.embedding_model

            best_matches = bm25.retrieve(
                question,
                k,
                embedding_model,
                hybrid_retrieval
            )

            retrieved_sources = []

            for bm in best_matches:
                retrieved_sources.append({
                    "file_path": bm.metadata['file_path'],
                    "first_character_index": (
                        bm.metadata['first_character_index']
                    ),
                    "last_character_index": (
                        bm.metadata['last_character_index']
                    )
                })

            cached_data[question.lower()] = {
                "retrieved_sources": retrieved_sources,
                "answer": None,
                "hybrid_retrieval": hybrid_retrieval
            }

            is_changed = True

        else:
            retrieved_sources = cached_data[question.lower()][
                "retrieved_sources"
            ]

        answer_dict = {
            "question_id": question_id,
            "question": question,
            "retrieved_sources": retrieved_sources
        }

        MinimalSearchResults(**answer_dict)
        res_dict['search_results'].append(answer_dict)

    StudentSearchResults(**res_dict)

    save_directory.mkdir(parents=True, exist_ok=True)

    search_results_file_path = Path(dataset_path).name
    save_file = save_directory / search_results_file_path

    if is_changed:
        with open(search_cache_path, 'w') as my_file:
            json.dump(cached_data, my_file, indent=4)

        with open(save_file, 'w') as my_file:
            json.dump(res_dict, my_file, indent=4)

        print(f"Saved student_search_results to {save_file}")
    else:
        print(f"Nothing changed to student_search_results in {save_file}")

    return save_file
