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


def prepare_questions_batch(
    model,
    tokenizer,
    questions,
    retriever_url,
):
    if not questions:
        return []

    # 1. Batched Query Rewriter
    rewriter_outputs = generate_batch(
        model,
        tokenizer,
        [get_qr_messages(q) for q in questions],
        max_new_tokens=100
    )

    queries_per_question = [
        parse_rewriter_output(output)
        for output in rewriter_outputs
    ]

    if any(not queries for queries in queries_per_question):
        raise RuntimeError("Rewriter returned no valid queries")

    # 2. Batched retrieval
    all_queries = list(dict.fromkeys(
        query
        for queries in queries_per_question
        for query in queries
    ))

    retrieved = {}

    for start in range(0, len(all_queries), 100):
        retrieved.update(
            retrieve_documents(
                retriever_url,
                all_queries[start:start + 100]
            )
        )

    candidates_per_question = [
        merge_documents(queries, retrieved)
        for queries in queries_per_question
    ]

    documents_per_question = [
        [d["content"] for d in candidates]
        for candidates in candidates_per_question
    ]

    # 3. Batched Selector (micro-batches of 4)
    selector_messages = [
        get_selector_messages(question, documents)
        for question, documents in zip(
            questions, documents_per_question
        )
    ]

    selector_generations = []

    for start in range(0, len(selector_messages), 4):
        selector_generations.extend(
            generate_batch(
                model,
                tokenizer,
                selector_messages[start:start + 4],
                max_new_tokens=29,
                constrained=True,
                return_details=True
            )
        )

    results = []

    for i, question in enumerate(questions):

        documents = documents_per_question[i]

        candidate_ids = [
            d["doc_id"]
            for d in candidates_per_question[i]
        ]

        generation = selector_generations[i]
        selector_output = generation["text"]

        selected_indices = extract_digits(
            selector_output,
            len(documents)
        )

        results.append({
            "rewriter_output": rewriter_outputs[i],
            "queries": queries_per_question[i],
            "candidate_documents": documents,
            "candidate_doc_ids": candidate_ids,
            "selected_doc_ids": [
                candidate_ids[j]
                for j in selected_indices
            ],
            "selector_generated_tokens":
                generation["generated_tokens"],
            "selector_token_limit_hit":
                generation["token_limit_hit"],
            "selector_parse_status": (
                "nonempty_selection"
                if selected_indices
                else "empty_selection"
            ),
            "selector_output": selector_output,
            "selected_indices": selected_indices,
            "selected_documents": [
                documents[j]
                for j in selected_indices
            ],
        })

    return results



def generate_answers_batch(
    model, tokenizer, questions, prepared_batch,
    references_batch, configuration="A", batch_size=4
):
    assert len(questions) == len(prepared_batch) == len(references_batch)
    assert batch_size > 0
    results = []

    for start in range(0, len(questions), batch_size):
        end = start + batch_size

        inputs = [
            build_generator_messages(
                q, p["selected_documents"], configuration
            )
            for q, p in zip(
                questions[start:end],
                prepared_batch[start:end]
            )
        ]

        max_tokens = inputs[0][1]
        assert all(t == max_tokens for _, t in inputs)

        generations = generate_batch(
            model, tokenizer,
            [m for m, _ in inputs],
            max_new_tokens=max_tokens,
            return_details=True
        )

        assert len(generations) == len(inputs)

        for g, refs in zip(generations, references_batch[start:end]):
            prediction = g["text"].replace("*", "")
            scores = [compute_scores([prediction], [r]) for r in refs]

            results.append({
                "configuration": configuration,
                "max_new_tokens": max_tokens,
                "output": g["text"],
                "generated_tokens": g["generated_tokens"],
                "token_limit_hit": g["token_limit_hit"],
                "prediction": prediction,
                "answer_words": len(prediction.split()),
                **{
                    k: max(s[k] for s in scores)
                    for k in ["acc", "em", "f1", "precision", "recall"]
                }
            })

    return results
