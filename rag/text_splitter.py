import re


def clean_text(text):
    """
    Clean extracted PDF text while preserving
    tables and financial values.
    """

    # Remove extra spaces
    text = re.sub(r"[ \t]+", " ", text)

    # Remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def split_text(documents, chunk_size=1200, overlap=250):
    """
    Split PDF into overlapping chunks while
    preserving page numbers.

    Returns:
        [
            {
                "page": 1,
                "text": "..."
            },
            ...
        ]
    """

    chunks = []

    for doc in documents:

        page = doc["page"]
        text = clean_text(doc["text"])

        if len(text) <= chunk_size:
            chunks.append({
                "page": page,
                "text": text
            })
            continue

        start = 0

        while start < len(text):

            end = min(start + chunk_size, len(text))

            chunk = text[start:end]

            # Try not to cut in the middle of a sentence
            if end < len(text):

                period = chunk.rfind(".")
                newline = chunk.rfind("\n")

                cut = max(period, newline)

                if cut > overlap:
                    chunk = chunk[:cut + 1]
                    end = start + cut + 1

            chunks.append({
                "page": page,
                "text": chunk.strip()
            })

            start = max(end - overlap, start + 1)

    return chunks