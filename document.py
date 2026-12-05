from pypdf import PdfReader
from pathlib import Path


def reader(file_path: str) -> str:

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"The file {file_path} does not exist."
        )

    if path.suffix.lower() != ".pdf":
        raise ValueError(
            "Only PDF files are supported."
        )

    pdf = PdfReader(path)

    text = ""

    for page in pdf.pages:

        page_text = page.extract_text()

        if page_text:

            text += page_text + "\n"

    if not text.strip():

        raise ValueError(
            "No readable text found in the PDF."
        )

    return text.strip()