import json
from tqdm import tqdm
from .recall import check_recall_at_five

def evaluater(student_search_results_path, dataset_path):

    try:
        with open(student_search_results_path, 'r') as my_file:
            student_search_results = json.load(my_file)
    except FileNotFoundError:
        raise FileNotFoundError("Where is the student_search_results file, Not found")
    try:
        with open(dataset_path, 'r') as my_file:
            dataset = json.load(my_file)
    except FileNotFoundError:
        raise FileNotFoundError("Where is the answered_dataset_code file, Not found")
    except json.decoder.JSONDecodeError:
        raise FileNotFoundError("Invalid answered_dataset_code json file")

    answerd = 0
    total = 0
    search_results = student_search_results["search_results"]
    dataset_result = dataset["rag_questions"]

    for result, data in tqdm(zip(search_results, dataset_result), total=len(search_results), desc="Evaluating Results", unit="Question"):
        if check_recall_at_five(result, data):
            answerd += 1
        total += 1


    print(f"Questions Evaluated {total}")
    print(f"Recall@{len(search_results[0]['retrieved_sources'])} {answerd / total:.3f} ({(answerd / total) * 100:.1f}%)")

    return f"{(answerd / total) * 100:.1f}"