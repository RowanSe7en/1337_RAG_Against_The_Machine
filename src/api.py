
from pathlib import Path
from fastapi import FastAPI

from .indexer import indexer
from .searcher import searcher
from .dataset_searcher import dataset_searcher
from .dataset_responder import dataset_responder
from .responder import responder
from .evaluater import evaluater

from .utils import (
    max_chunk_size, k, dataset_docs_path,
    search_results_dir_path, student_search_results_path,
    answered_dataset_code_path, query
)

app = FastAPI()


@app.get("/index")
def index(max_chunk_size: int = max_chunk_size):
    return {"message": indexer(max_chunk_size)}


@app.get("/search")
def search(query: str=query, k: int = 5):
    return searcher(query, k)


@app.get("/answer")
def answer(query: str=query, k: int = 5):
    return {"answer": responder(query, k)}



@app.get("/search_dataset")
def search_dataset(
    dataset_path: str = str(dataset_docs_path),
    k: int = k,
    save_directory: str = str(search_results_dir_path)
):
    path = dataset_searcher(Path(dataset_path), k, Path(save_directory))
    return {"message": f"Dataset search completed at {path}"}


@app.get("/answer_dataset")
def answer_dataset(
    results_path: str = str(student_search_results_path),
    k: int = 5,
    save_directory: str = str(search_results_dir_path)
):
    path = dataset_responder(Path(results_path), k, Path(save_directory))
    return {"message": f"Dataset answering completed at {path}"}


@app.get("/evaluate")
def evaluate(
    results_path: str = str(student_search_results_path),
    dataset_path: str = str(answered_dataset_code_path)
):
    recall = evaluater(Path(results_path), Path(dataset_path))
    return {"message": f"Evaluation completed, with score of {recall}%"}
