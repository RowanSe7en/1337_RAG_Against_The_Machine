from huggingface_hub import snapshot_download

def ask_model(model, tokenizer, query: str, retrieved_chunks) -> str:

    prompt = f"""
 "You are a helpful assistant answering questions about the "
"vLLM codebase.\n"
"Use ONLY the context below to answer. If the answer is not "
"in the context, say "I don't know based on the given "

CONTEXT:

{retrieved_chunks}

QUESTION:

{query}

OUTPUT:
"""

    messages = [
            {"role": "user", "content": prompt}
        ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_tensors="pt",
        add_generation_prompt=True,
        enable_thinking=False,
    )

    outputs = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_new_tokens=300,
        repetition_penalty=1.2,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )

    answer = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True,
    )

    return answer.strip()


def download_model(model_name: str = "Qwen/Qwen3-0.6B") -> str:
    """Download the complete model repository locally."""

    model_path = snapshot_download(repo_id=model_name)

    print(f"Model downloaded to: {model_path}")
    return model_path