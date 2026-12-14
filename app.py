
import os
import streamlit as st
import numpy as np

from io import BytesIO
from dotenv import load_dotenv
from pypdf import PdfReader
from google import genai
from google.genai import types

# 1. Load API key
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing!")

client = genai.Client(api_key=API_KEY)

EMBED_MODEL = "gemini-embedding-001"
LLM_MODEL = "gemini-2.5-flash"


# 2. Extract text from PDF
def extract_pdf(file):

    reader = PdfReader(BytesIO(file.getvalue()))

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        if text.strip():
            pages.append({
                "page": page_number,
                "text": text
            })

    return pages


# 3. Split text into chunks
def create_chunks(pages, chunk_size=1000, overlap=150):

    chunks = []

    for page in pages:

        text = page["text"]

        start = 0

        while start < len(text):

            end = start + chunk_size

            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "page": page["page"]
                })

            start += chunk_size - overlap

    return chunks


# 4. Generate embeddings
def generate_embeddings(texts, task_type):

    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=768
        )
    )

    return [
        embedding.values
        for embedding in response.embeddings
    ]


# 5. Build document knowledge base
def index_document(chunks):

    texts = [chunk["text"] for chunk in chunks]

    embeddings = []

    # Batch embedding requests
    for i in range(0, len(texts), 32):

        batch = texts[i:i + 32]

        vectors = generate_embeddings(
            batch,
            "RETRIEVAL_DOCUMENT"
        )

        embeddings.extend(vectors)

    return np.array(embeddings, dtype=np.float32)


# 6. Retrieve relevant chunks
def retrieve_chunks(question, chunks, embeddings, top_k=4):

    query_vector = generate_embeddings(
        [question],
        "RETRIEVAL_QUERY"
    )[0]

    query_vector = np.array(
        query_vector,
        dtype=np.float32
    )

    # Cosine similarity
    scores = (
        embeddings @ query_vector
        / (
            np.linalg.norm(embeddings, axis=1)
            * np.linalg.norm(query_vector)
            + 1e-10
        )
    )

    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in top_indices:

        results.append({
            **chunks[index],
            "score": float(scores[index])
        })

    return results


# 7. Generate grounded answer
def generate_answer(question, retrieved_chunks):

    context = "\n\n".join([
        f"Page {chunk['page']}:\n{chunk['text']}"
        for chunk in retrieved_chunks
    ])

    prompt = f"""
    You are a PDF document assistant.

    Answer the user's question using ONLY
    the information in the provided context.

    If the context does not contain enough
    information, clearly say that you cannot
    find the answer in the document.

    Do not invent facts.

    CONTEXT:
    {context}

    QUESTION:
    {question}

    Include the relevant source page numbers.
    """

    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=prompt
    )

    return response.text


# 8. Streamlit interface
st.set_page_config(
    page_title="PDF Intelligence",
    page_icon="📚",
    layout="wide"
)

st.title("📚 PDF Intelligence")
st.write("Upload a PDF and ask questions about it.")

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)

if uploaded_file:

    file_id = (
        uploaded_file.name,
        uploaded_file.size
    )

    if st.session_state.get("file_id") != file_id:

        with st.spinner("Processing your document..."):

            pages = extract_pdf(uploaded_file)

            if not pages:
                st.error("No extractable text found.")
                st.stop()

            chunks = create_chunks(pages)

            embeddings = index_document(chunks)

            st.session_state.file_id = file_id
            st.session_state.chunks = chunks
            st.session_state.embeddings = embeddings
            st.session_state.history = []

        st.success("Document indexed successfully!")

    st.subheader("Ask your document")

    question = st.chat_input(
        "Ask a question about your PDF..."
    )

    if question:

        with st.spinner("Searching your document..."):

            retrieved = retrieve_chunks(
                question,
                st.session_state.chunks,
                st.session_state.embeddings
            )

            answer = generate_answer(
                question,
                retrieved
            )

            st.session_state.history.append({
                "question": question,
                "answer": answer,
                "sources": retrieved
            })

    for item in st.session_state.get("history", []):

        with st.chat_message("user"):
            st.write(item["question"])

        with st.chat_message("assistant"):

            st.write(item["answer"])

            with st.expander("View retrieved sources"):

                for source in item["sources"]:

                    st.write(
                        f"Page {source['page']} "
                        f"| Similarity: {source['score']:.3f}"
                    )

                    st.write(source["text"])
                    st.divider()
