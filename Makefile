GOINFRE_DIR = /home/$(USER)/goinfre/brouane_against_the_machine

UV_CACHE    = $(GOINFRE_DIR)/uv-cache
HF_CACHE    = $(GOINFRE_DIR)/huggingface

EXPORT_HF_HOME  = export HF_HOME="$(GOINFRE_DIR)/huggingface"
EXPORT_UV_CACHE = export UV_CACHE_DIR="$(GOINFRE_DIR)/uv-cache"
EXPORT_VENV     = export UV_PROJECT_ENVIRONMENT="$(GOINFRE_DIR)/.venv"

K ?= 5
QUERY ?= How to configure the OpenAI server?
USE_EMBEDDINGS ?= false
HYBRID_RETRIEVAL ?= false

MAX_CHUNK_SIZE ?= 2000
INDEX_FOLDER ?= data/processed/
SAVE_DIRECTORY ?= data/output/search_results/UnansweredQuestions
DATASET_PATH ?= data/datasets/UnansweredQuestions/dataset_docs_public.json
ANSWERED_DATASET_PATH ?= data/datasets/AnsweredQuestions/dataset_docs_public.json
STUDENT_SEARCH_RESULT_PATH ?= data/output/search_results/UnansweredQuestions/dataset_code_public.json
STUDENT_SEARCH_RESULT_AND_ANSWER_PATH ?= data/output/search_results/UnansweredQuestions/StudentSearchResultsAndAnswer.json

MAX_CONTEXT_LENGTH ?= 2000
MOULINETTE ?= ./moulinette-ubuntu

install:
	uv sync

run: index 

index:
	uv run python -m src index --max_chunk_size $(MAX_CHUNK_SIZE) --use_embeddings $(USE_EMBEDDINGS)

search:
	uv run python -m src search "$(QUERY)" --k $(K) --hybrid_retrieval $(HYBRID_RETRIEVAL)

answer:
	uv run python -m src answer "$(QUERY)" --k $(K) --hybrid_retrieval $(HYBRID_RETRIEVAL)

search_dataset:
	uv run python -m src search_dataset --dataset_path "$(DATASET_PATH)" --k $(K) --save_directory "$(SAVE_DIRECTORY)" --hybrid_retrieval $(HYBRID_RETRIEVAL)

answer_dataset:
	uv run python -m src answer_dataset --student_search_results_path "$(STUDENT_SEARCH_RESULT_PATH)" --k $(K) --save_directory "$(SAVE_DIRECTORY)"

evaluate:
	uv run python -m src evaluate --student_search_results_path "$(STUDENT_SEARCH_RESULT_PATH)" --dataset_path "$(ANSWERED_DATASET_PATH)"

clear_cache:
	@echo "Removing caches..."
	@rm -fv data/processed/*.json

clear_index:
	@echo "Removing index..."
	@rm -fv data/processed/*.pkl

clear_all: clear_cache clear_index

debug:
	uv run python -m pdb -m src

lint:
	uv run flake8 . uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 . uv run mypy . --strict

setup_goinfre:
	mkdir -p $(UV_CACHE)
	mkdir -p $(HF_CACHE)

	@echo "echo '$(EXPORT_UV_CACHE)' >> ~/.zshrc"
	@grep -qxF '$(EXPORT_UV_CACHE)' ~/.zshrc || echo '$(EXPORT_UV_CACHE)' >> ~/.zshrc

	@echo "echo '$(EXPORT_HF_HOME)' >> ~/.zshrc"
	@grep -qxF '$(EXPORT_HF_HOME)' ~/.zshrc || echo '$(EXPORT_HF_HOME)' >> ~/.zshrc

	@echo "echo '$(EXPORT_VENV)' >> ~/.zshrc"
	@grep -qxF '$(EXPORT_VENV)' ~/.zshrc || echo '$(EXPORT_VENV)' >> ~/.zshrc

	echo ""
	echo "If your current shell is listed below, follow the corresponding steps:"
	echo ""
	echo "zsh: Nothing to do."
	echo ""
	echo "fish or bash:"
	echo "  1. Switch to zsh: zsh"
	echo "  2. Load the configuration: source ~/.zshrc"
	echo "  3. Return to your shell: fish (or bash)"
	echo ""

clean:
	@echo "Removing temporary files and caches..."
	@find . -type d -name "__pycache__" -exec rm -rf {} +
	@rm -rf \
	.mypy_cache \
	src/.mypy_cache \
	llm_sdk/.mypy_cache \

fclean_goinfre: clean
	@echo "Removing the 'goinfre' project directory..."
	rm -rf $(GOINFRE_DIR)

fclean: clean
	@echo "Removing files created without setup_goinfre..."
	@rm -rf \
	.venv \
	~/.cache/uv \
	~/.cache/huggingface \
	~/.cache/transformers \
	~/.cache/torch

re_goinfre: fclean_goinfre install

re: fclean install

search_private_code:
	$(MAKE) search_dataset DATASET_PATH="data/private/UnansweredQuestions/dataset_code_private.json" K=$(K) hybrid_retrieval=$(HYBRID_RETRIEVAL)
	$(MOULINETTE) evaluate_student_search_results \
		"data/output/search_results/UnansweredQuestions/dataset_code_private.json" \
		"data/private/AnsweredQuestions/dataset_code_private.json" \
		--k $(K) --max_context_length $(MAX_CONTEXT_LENGTH)

search_private_docs:
	$(MAKE) search_dataset DATASET_PATH="data/private/UnansweredQuestions/dataset_docs_private.json" K=$(K) hybrid_retrieval=$(HYBRID_RETRIEVAL)
	$(MOULINETTE) evaluate_student_search_results \
		"data/output/search_results/UnansweredQuestions/dataset_docs_private.json" \
		"data/private/AnsweredQuestions/dataset_docs_private.json" \
		--k $(K) --max_context_length $(MAX_CONTEXT_LENGTH)

search_public_docs:
	$(MAKE) search_dataset DATASET_PATH="data/datasets/UnansweredQuestions/dataset_docs_public.json" K=$(K) hybrid_retrieval=$(HYBRID_RETRIEVAL)
	$(MOULINETTE) evaluate_student_search_results \
		"data/output/search_results/UnansweredQuestions/dataset_docs_public.json" \
		"data/datasets/AnsweredQuestions/dataset_docs_public.json" \
		--k $(K) --max_context_length $(MAX_CONTEXT_LENGTH)

search_public_code:
	$(MAKE) search_dataset DATASET_PATH="data/datasets/UnansweredQuestions/dataset_code_public.json" K=$(K) hybrid_retrieval=$(HYBRID_RETRIEVAL)
	$(MOULINETTE) evaluate_student_search_results \
		"data/output/search_results/UnansweredQuestions/dataset_code_public.json" \
		"data/datasets/AnsweredQuestions/dataset_code_public.json" \
		--k $(K) --max_context_length $(MAX_CONTEXT_LENGTH)

.PHONY: install run index search answer search_dataset answer_dataset \
        evaluate clear_cache clear_index clear_all debug lint \
        lint-strict setup_goinfre clean fclean fclean_goinfre \
        re re_goinfre search_private_code search_private_docs \
        search_public_docs search_public_code