k = 5
hybrid_retrieval = "false"
use_embeddings = "false"
max_chunk_size = 2000
corpus_file = "data/raw"
chunks_file = "chunks.pkl"
bm25_data_file = "bm25_data.pkl"
processed_dire = "data/processed"
embeddings_file = "embeddings.pkl"
search_cache_file = "search_cache.json"
hash_metadata_file = "hash_metadata.json"
query = "How to configure the OpenAI server?"
search_results_dir_path = "data/output/search_results/UnansweredQuestions"
dataset_code_path = "data/datasets/UnansweredQuestions/dataset_code_public.json"
dataset_docs_path = "data/datasets/UnansweredQuestions/dataset_docs_public.json"
answered_dataset_code_path = "data/datasets/AnsweredQuestions/dataset_docs_public.json"
search_results_and_answer_path = "data/output/search_results_and_answer/UnansweredQuestions"
student_search_results_path = "data/output/search_results/UnansweredQuestions/dataset_docs_public.json"


UNSUPPORTED_EXTENSIONS = {
    ".pdf", ".zip", ".png", ".jpg", ".ico",
}

STOP_WORDS = {
    "what", "what's", "how", "when", "which", "can",
    "a", "an", "the", "are", "is", "does", "do", "did",
    "was", "were", "be", "been", "it", "this", "that",
    "they", "their", "in", "on", "at", "to", "for",
    "from", "of", "with", "by", "as", "and", "or",
    "but", "if",
}
