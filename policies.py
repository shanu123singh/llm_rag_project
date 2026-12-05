import numpy as np
import sys
from functools import lru_cache
from document_read import load_chunks

from config import (
    client,
    EMBEDDING_MODEL,
    LLM_MODEL
)


# =========================================
# STEP 1: COSINE SIMILARITY
# =========================================

def similarity_score(a, b):

    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)

    denominator = (
        np.linalg.norm(a) *
        np.linalg.norm(b)
    )

    if denominator == 0:
        return 0.0

    return float(
        np.dot(a, b) / denominator
    )


# =========================================
# STEP 2: DOCUMENT EMBEDDINGS
# =========================================

@lru_cache(maxsize=1)
def generate_document_embeddings():

    chunks = load_chunks()

    if not chunks:
        raise ValueError("No document chunks found.")

    document_vectors = []

    for document in chunks:

        text = document["text"]

        result = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=text
        )

        vector = result.embeddings[0].values

        document_vectors.append(vector)

        print(
            f"Embedding created for Chunk "
            f"{document['chunk_id']}"
        )

    print(
    f"Embedding created for Chunk {document['chunk_id']}",
    file=sys.stderr
)

    return chunks, document_vectors


# =========================================
# STEP 3: RETRIEVE RELEVANT CONTEXT
# =========================================

def retrieve_context(question: str, top_k: int = 3):

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    chunks, document_vectors = (
        generate_document_embeddings()
    )

    question_result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=question
    )

    question_vector = (
        question_result.embeddings[0].values
    )

    results = []

    for document, vector in zip(
        chunks,
        document_vectors
    ):

        score = similarity_score(
            question_vector,
            vector
        )

        results.append((score, document))

    results.sort(
        key=lambda item: item[0],
        reverse=True
    )

    top_chunks = results[:top_k]

    context = "\n\n".join(
        f"[Chunk {document['chunk_id']}]\n"
        f"{document['text']}"
        for score, document in top_chunks
    )

    return context


# =========================================
# STEP 4: DOCUMENT AGENT
# =========================================


def document_agent(question: str) -> str:

    # Retrieve relevant documents
    context = retrieve_context(
        question,
        top_k=3
    )

    # Generate prompt
    prompt = f"""
    You are a Document Agent at
    NexaTech Solutions Pvt. Ltd.

    Answer the employee's question using
    the provided company documents.

    Company Documents:
    {context}

    Employee Question:
    {question}

    Instructions:

    1. Answer using the provided context.
    2. Give clear and professional answers.
    3. Do not invent company policies.
    4. If information is unavailable,
       say that it is not available
       in the company documents.
    """

    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=prompt
    )

    return response.text or "No response generated."


# =========================================
# STEP 5: INDIVIDUAL TESTING
# =========================================

if __name__ == "__main__":

    while True:

        question = input("\nUser: ").strip()

        if question.lower() in ["exit", "quit"]:
            break

        if not question:
            continue

        try:

            answer = document_agent(question)

            print("\nDocument Agent:", answer)

        except Exception as e:

            print("Error:", e)