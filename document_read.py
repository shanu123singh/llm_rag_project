import json
import sys
from document import reader

from config import PDF_PATH, CHUNKS_PATH


def reading(text: str, chunk_size: int = 2):

    if chunk_size <= 0:
        raise ValueError(
            "Chunk size must be greater than zero."
        )

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    chunks = []

    for i in range(0, len(lines), chunk_size):

        chunk = " ".join(
            lines[i:i + chunk_size]
        )

        chunks.append({
            "chunk_id": len(chunks) + 1,
            "text": chunk
        })

    print("Total chunks created:", len(chunks), file=sys.stderr)

    return chunks


def save_chunks(chunks):

    with open(
        CHUNKS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("Chunks saved successfully.", file=sys.stderr)


def load_chunks():

    if not CHUNKS_PATH.exists():

        text = reader(str(PDF_PATH))

        chunks = reading(text)

        save_chunks(chunks)

        return chunks

    with open(
        CHUNKS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    return chunks


if __name__ == "__main__":

    text = reader(str(PDF_PATH))

    chunks = reading(text)

    save_chunks(chunks)