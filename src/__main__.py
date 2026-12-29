import fire
from pathlib import Path


if __name__ == "__main__":

    try:

        from .indexer import indexer
        from .searcher import searcher
        from .evaluater import evaluater
        from .responder import responder
        from .dataset_searcher import dataset_searcher
        from .dataset_responder import dataset_responder

        from .utils import (
            max_chunk_size,
            k,
            dataset_docs_path,
            search_results_dir_path,
            student_search_results_path,
            answered_dataset_code_path,
            query, use_semantic
        )

        def index(max_chunk_size=max_chunk_size, use_semantic=use_semantic):
            print(indexer(max_chunk_size, use_semantic))

        def search(query=query, k=5, use_semantic=use_semantic):
            best_matches = searcher(query, k, use_semantic)

            for bm in best_matches:
                print(f"{bm['file_path']} [{bm['first_character_index']}:{bm['last_character_index']}]")

        def answer(query=query, k=k, use_semantic=use_semantic):
            print(responder(query, k, use_semantic))

        def search_dataset(dataset_path=dataset_docs_path, k=k, save_directory=search_results_dir_path, use_semantic=use_semantic):
            dataset_searcher(Path(dataset_path), k, Path(save_directory), use_semantic)

        def answer_dataset(student_search_results_path=student_search_results_path, k=5, save_directory=search_results_dir_path):
            dataset_responder(Path(student_search_results_path), k, Path(save_directory))

        def evaluate(student_search_results_path=student_search_results_path, dataset_path=answered_dataset_code_path):
            evaluater(Path(student_search_results_path), Path(dataset_path))

        fire.Fire()

    except KeyboardInterrupt:
        print("\n7choma 3lik, YOU cancelled the process")

    except Exception as error:
        print(f"Error: {error}")
