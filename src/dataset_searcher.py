from langchain_core.documents import Document
from pathlib import Path
from .base_models import RagDataset, MinimalSearchResults, StudentSearchResults
from .retriever import BM25Retriever
from tqdm import tqdm
import json
from .utils import processed_path

def dataset_searcher(dataset_path, k, save_directory):

    if k <= 0:
        print("falling back to the default top-k = 5")
        k = 5

    try:
        with open(dataset_path, 'r') as my_file:
            questions = json.load(my_file)
    except FileNotFoundError:
        raise FileNotFoundError("Where is the UnansweredQuestions file, Not found")

    res_dict = {"search_results": [], "k": k}

    rag_questions = questions["rag_questions"]

    RagDataset(**questions)

    dire = Path(processed_path)
    cache_data_file = dire / "cache_data.json"

    try:
        with open(cache_data_file, 'r') as my_file:
            cached_data = json.load(my_file)
    except FileNotFoundError:
        cached_data = {}
    except json.decoder.JSONDecodeError:
        cached_data = {}

    cache_data = cached_data
    is_changed = False
    embedding_model = None

    for question in tqdm(rag_questions, desc="Searching datasets", unit="question"):

        answer_dict = {}
        question_id = question['question_id']
        question = question['question']

        if question.lower() not in cache_data or (question.lower() in cache_data and len(cache_data[question.lower()]["retrieved_sources"]) != k):

            if not embedding_model:
                bm25Retriever = BM25Retriever()
                embedding_model = bm25Retriever.embedding_model

            best_matches = bm25Retriever.retrieve(question, k, embedding_model)
            is_changed = True
            retrieved_sources = []
            for bm in best_matches:
                file_dict = {}
                file_dict['file_path'] = bm.metadata['file_path']
                file_dict['first_character_index'] = bm.metadata['first_character_index']
                file_dict['last_character_index'] = bm.metadata['last_character_index']
                retrieved_sources.append(file_dict)

        else:
            retrieved_sources = cache_data[question.lower()]["retrieved_sources"]

        answer_dict['question_id'] = question_id
        answer_dict['question'] = question
        answer_dict['retrieved_sources'] = retrieved_sources

        # for bm in best_matches:
        #     file_dict = {}
        #     file_dict['file_path'] = bm.metadata['file_path']
        #     file_dict['first_character_index'] = bm.metadata['first_character_index']
        #     file_dict['last_character_index'] = bm.metadata['last_character_index']
        #     answer_dict['retrieved_sources'].append(file_dict)
        res_dict['search_results'].append(answer_dict)

        MinimalSearchResults(**answer_dict)

        cache_data[question.lower()] = {"retrieved_sources": retrieved_sources, "answer": None}

    StudentSearchResults(**res_dict)

    if is_changed:
        with open(cache_data_file, 'w') as my_file:
            json.dump(cache_data, my_file, indent=4)

    save_directory.mkdir(parents=True, exist_ok=True)
    search_results_file_path = Path(dataset_path).name
    save_file = save_directory / search_results_file_path

    with open(save_file, 'w') as my_file:
        json.dump(res_dict, my_file)
        print(f"Saved student_search_results to {save_file}")

    return save_file