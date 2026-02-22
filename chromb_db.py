from minio_client import get_minio_client
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_chroma import Chroma
import json
from dotenv import load_dotenv
import os

load_dotenv()

openai_key = os.getenv("OPENAI_API_KEY")

embeddings = OpenAIEmbeddings()
client=get_minio_client()

CHUNK_BUCKET = "chunks"
PERSIST_DIR = "chroma_db"

def injest_from_minio_to_chromadb(object_name: str):
    # Download chunk JSON from MinIO
    local_file = "temp_chunks.json"
    client.fget_object(CHUNK_BUCKET, object_name, local_file)

    # Load chunks
    with open(local_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    chunks=data["chunks"]

    # Initialize embeddings and ChromaDB
   
    chroma_db = Chroma.from_texts(
        texts=chunks,
        persist_directory=PERSIST_DIR,
        embedding=embeddings
        
    )

   
    return len(chunks)


def retrieve_from_chromadb(query: str, top_k: int = 5):
    
    chroma_db = Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=embeddings
    )

    docs = chroma_db.similarity_search(query, k=top_k)
    return [doc.page_content for doc in docs]