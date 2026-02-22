import streamlit as st
import io
from minio_client import get_minio_client
from extract import extract_and_store_chunks
from chromb_db import injest_from_minio_to_chromadb
from rag_chain import rag_chain

client = get_minio_client()
BUCKET_NAME = "documents"

if not client.bucket_exists(BUCKET_NAME):
    client.make_bucket(BUCKET_NAME)

st.set_page_config(page_title="MinIO RAG", layout="centered")
st.title("📄 MinIO RAG Chat")

# ---------------- Session State ----------------
if "uploaded" not in st.session_state:
    st.session_state.uploaded = False

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---------------- Upload Section ----------------
if not st.session_state.uploaded:
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    if uploaded_file:
        file_name = uploaded_file.name
        file_bytes = uploaded_file.read()
        file_stream = io.BytesIO(file_bytes)

        client.put_object(
            BUCKET_NAME,
            file_name,
            data=file_stream,
            length=len(file_bytes),
            content_type="application/pdf"
        )

        st.success(f"Uploaded {file_name}")

        with st.spinner("Extracting and chunking..."):
            chunk_file, chunk_count = extract_and_store_chunks(file_name)

        with st.spinner("Storing in ChromaDB..."):
            injest_from_minio_to_chromadb(chunk_file)

        st.success(f"Ready! {chunk_count} chunks indexed.")
        st.session_state.uploaded = True
        st.rerun()

# ---------------- Chat Section ----------------
if st.session_state.uploaded:
    st.subheader("💬 Ask questions")

    query = st.text_input("Your question")

    if st.button("Ask") and query:
        response = rag_chain.invoke(query)

        # Save to history
        st.session_state.chat_history.append(
            {"question": query, "answer": response.content}
        )

    # Display chat history
    for i, chat in enumerate(st.session_state.chat_history):
        st.markdown(f"**Q{i+1}:** {chat['question']}")
        st.markdown(f"**A{i+1}:** {chat['answer']}")
        st.divider()
