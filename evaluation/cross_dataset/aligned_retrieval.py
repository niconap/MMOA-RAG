import requests

QUOTAS = {
    1: [10],
    2: [5, 5],
    3: [4, 3, 3],
    4: [3, 3, 2, 2],
}


def parse_rewriter_output(output):
    return [
        q.strip()
        for q in output.split("\n")
        if q.strip()
    ]


def retrieve_documents(url, queries):

    response = requests.post(
        url,
        json={"questions": queries, "N": 10},
        timeout=(10, 300),
    )

    response.raise_for_status()
    results = response.json()

    if len(results) != len(queries):
        raise RuntimeError("Wrong retrieval batch size")

    documents = {}

    for query, result in zip(queries, results):

        if result["question"] != query:
            raise RuntimeError("Query order mismatch")

        docs = result["top_k_docs"]

        if len(docs) != 10:
            raise RuntimeError("Expected 10 documents")

        if not all(isinstance(d, str) for d in docs):
            raise RuntimeError("Expected document texts")

        ids = result["doc_ids"]

        if len(ids) != len(docs):
            raise RuntimeError("Document ID count mismatch")

        documents[query] = [
            {"doc_id": str(doc_id), "content": text}
            for doc_id, text in zip(ids, docs)
        ]

    return documents


def merge_documents(queries, retrieved):

    queries = queries[:4]

    if not queries:
        raise ValueError("No valid rewritten queries")

    quotas = QUOTAS[len(queries)]

    documents = []

    for query, quota in zip(queries, quotas):
        documents.extend(retrieved[query][:quota])

    assert len(documents) == 10

    return documents
