from reference_functions import (
    get_qr_messages,
    get_selector_messages,
    extract_digits,
)

from aligned_generation import generate_batch

from aligned_retrieval import (
    parse_rewriter_output,
    retrieve_documents,
    merge_documents,
)


def prepare_question(model, tokenizer, question, retriever_url):

    # 1. Query Rewriter
    rewriter_output = generate_batch(
        model,
        tokenizer,
        [get_qr_messages(question)],
        max_new_tokens=100
    )[0]

    queries = parse_rewriter_output(rewriter_output)

    if not queries:
        raise RuntimeError("Rewriter returned no valid queries")

    # 2. Retriever
    retrieved = retrieve_documents(
        retriever_url,
        queries
    )

    candidates = merge_documents(queries, retrieved)

    documents = [d["content"] for d in candidates]
    candidate_ids = [d["doc_id"] for d in candidates]

    # 3. Selector
    selector_generation = generate_batch(
        model,
        tokenizer,
        [get_selector_messages(question, documents)],
        max_new_tokens=29,
        constrained=True,
        return_details=True
    )[0]

    selector_output = selector_generation["text"]

    selected_indices = extract_digits(
        selector_output,
        len(documents)
    )

    selected_documents = [
        documents[i] for i in selected_indices
    ]

    return {
        "rewriter_output": rewriter_output,
        "queries": queries,
        "candidate_documents": documents,
        "candidate_doc_ids": candidate_ids,
        "selected_doc_ids": [
            candidate_ids[i] for i in selected_indices
        ],
        "selector_generated_tokens": (
            selector_generation["generated_tokens"]
        ),
        "selector_token_limit_hit": (
            selector_generation["token_limit_hit"]
        ),
        "selector_parse_status": (
            "nonempty_selection"
            if selected_indices
            else "empty_selection"
        ),
        "selector_output": selector_output,
        "selected_indices": selected_indices,
        "selected_documents": selected_documents,
    }


from ablation_prompts import build_generator_messages
from reference_functions import compute_scores


def generate_answer(
    model,
    tokenizer,
    question,
    prepared,
    references,
    configuration="A",
):

    messages, max_tokens = build_generator_messages(
        question,
        prepared["selected_documents"],
        configuration
    )

    generation = generate_batch(
        model,
        tokenizer,
        [messages],
        max_new_tokens=max_tokens,
        return_details=True
    )[0]

    raw_output = generation["text"]

    # Original evaluation removes asterisks.
    prediction = raw_output.replace("*", "")

    scores = [
        compute_scores([prediction], [reference])
        for reference in references
    ]

    metrics = {
        key: max(score[key] for score in scores)
        for key in ["acc", "em", "f1", "precision", "recall"]
    }

    return {
        "configuration": configuration,
        "max_new_tokens": max_tokens,
        "output": raw_output,
        "generated_tokens": generation["generated_tokens"],
        "token_limit_hit": generation["token_limit_hit"],
        "prediction": prediction,
        "answer_words": len(prediction.split()),
        **metrics,
    }
