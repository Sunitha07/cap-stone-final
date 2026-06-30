from pypdf import PdfReader


def extract_text_from_pdf(pdf_file):
    """
    Extract text page by page while preserving
    page numbers.
    """

    reader = PdfReader(pdf_file)

    documents = []

    for page_num, page in enumerate(reader.pages, start=1):

        text = page.extract_text()

        if text:

            documents.append(
                {
                    "page": page_num,
                    "text": text.strip()
                }
            )

    return documents