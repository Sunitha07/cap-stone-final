import streamlit as st
from rag.logger import logger
from rag.pdf_loader import extract_text_from_pdf
from rag.text_splitter import split_text
from rag.embeddings import EmbeddingModel
from rag.vector_store import VectorStore
from rag.gemini_chat import GeminiChat

# ---------------------------------------
# Page Configuration
# ---------------------------------------

st.set_page_config(
    page_title="Enterprise Financial Intelligence Assistant",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Enterprise Financial Intelligence Assistant")
st.markdown(
    """
Upload a Financial Report (PDF), build the knowledge base,
and ask intelligent questions using Retrieval-Augmented Generation (RAG).
"""
)

# ---------------------------------------
# Session State
# ---------------------------------------

if "vector_store" not in st.session_state:
    st.session_state.vector_store = VectorStore()

if "embedding_model" not in st.session_state:
    st.session_state.embedding_model = EmbeddingModel()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---------------------------------------
# Sidebar
# ---------------------------------------

with st.sidebar:

    st.header("📂 Knowledge Base")

    uploaded_pdf = st.file_uploader(
        "Upload Financial Report",
        type=["pdf"]
    )

    build = st.button("Build Knowledge Base")

    st.divider()

    st.markdown("### System Status")

    if st.session_state.vector_store.index is None:
        st.warning("Knowledge Base Not Ready")
    else:
        st.success("Knowledge Base Ready")

# ---------------------------------------
# Build Knowledge Base
# ---------------------------------------

if build:

    if uploaded_pdf is None:

        st.error("Please upload a PDF first.")

        logger.warning("User clicked Build without uploading a PDF.")

        st.stop()

    try:

        with st.spinner("📄 Reading PDF..."):

            logger.info("PDF uploaded successfully.")

            documents = extract_text_from_pdf(uploaded_pdf)

        logger.info(f"Pages extracted : {len(documents)}")

    except Exception as e:

        logger.exception("PDF Parsing Failed")

        st.error(f"Unable to read PDF.\n\n{e}")

        st.stop()

    try:

        with st.spinner("✂ Splitting document into chunks..."):

            chunks = split_text(documents)

        logger.info(f"Chunks created : {len(chunks)}")

    except Exception as e:

        logger.exception("Chunking Failed")

        st.error(f"Unable to split document.\n\n{e}")

        st.stop()

    try:

        with st.spinner("🧠 Generating Embeddings & Building Vector DB..."):

            st.session_state.vector_store.create_index(
                chunks,
                st.session_state.embedding_model
            )

        logger.info("Knowledge Base Created Successfully.")

        st.success("Knowledge Base Created Successfully!")

    except Exception as e:

        logger.exception("Vector Database Creation Failed")

        st.error(f"Unable to create Knowledge Base.\n\n{e}")

        st.stop()

# =====================================================
# PART 2 STARTS FROM HERE
# Chat Section
# =====================================================
# ---------------------------------------

question = st.chat_input("💬 Ask a financial question...")

if question:

    logger.info(f"User Question: {question}")

    st.chat_message("user").write(question)

    try:

        results = st.session_state.vector_store.search(
            question,
            st.session_state.embedding_model,
            top_k=8
        )

        logger.info(f"Retrieved {len(results)} relevant chunks.")

    except Exception as e:

        logger.exception("Semantic Search Failed")

        st.error(f"Semantic Search Failed.\n\n{e}")

        st.stop()

    if len(results) == 0:

        logger.warning("No relevant chunks found.")

        st.chat_message("assistant").write(
            "No relevant information was found in the uploaded document."
        )

    else:

        context = ""

        source_pages = []

        for item in results:

            page = item["page"]

            if page not in source_pages:
                source_pages.append(page)

            context += f"""
Page Number : {page}

Content:
{item['text']}

------------------------------------------------------

"""

        try:

            llm = GeminiChat()

            answer = llm.ask(
                context=context,
                question=question
            )

            logger.info("AI Response Generated Successfully.")

        except Exception as e:

            logger.exception("LLM Response Failed")

            st.error(f"Unable to generate AI response.\n\n{e}")

            st.stop()

        with st.chat_message("assistant"):

            st.markdown(answer)

            st.markdown("---")

            st.markdown("### 📑 Source Pages")

            st.write(", ".join(map(str, sorted(source_pages))))

        st.session_state.chat_history.append(
            {
                "question": question,
                "answer": answer,
                "pages": source_pages
            }
        )

        with st.expander("📄 Retrieved Context"):

            for i, item in enumerate(results, start=1):

                st.markdown(f"### Chunk {i}")

                st.write(f"**Page:** {item['page']}")

                st.write(
                    f"**Similarity Score:** {item['score']:.4f}"
                )

                st.text(item["text"])

                st.divider()

# ---------------------------------------
# Conversation History
# ---------------------------------------

if st.session_state.chat_history:

    st.divider()

    st.subheader("🕒 Conversation History")

    for item in reversed(st.session_state.chat_history):

        with st.expander(item["question"]):

            st.markdown(item["answer"])

            st.caption(
                f"Source Pages : {', '.join(map(str, item['pages']))}"
            )

# ---------------------------------------
# Footer
# ---------------------------------------

st.divider()

st.caption(
    "Enterprise Financial Intelligence Assistant | "
    "Streamlit • FAISS • Sentence Transformers • Groq • RAG"
)