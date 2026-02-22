from minio import Minio
from minio_client import get_minio_client
from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.basic import chunk_elements
import json
import io

client = get_minio_client()

RAW_BUCKET = "documents"
CHUNK_BUCKET = "chunks"

# ensure chunk bucket exists
if not client.bucket_exists(CHUNK_BUCKET):
    client.make_bucket(CHUNK_BUCKET)

def extract_and_store_chunks(object_name: str):
    local_file = "temp.pdf"

    # 1. Download raw PDF
    client.fget_object(RAW_BUCKET, object_name, local_file)

    # 2. Extract
    elements = partition_pdf(
        filename=local_file,
        strategy="hi_res",
        languages=["eng"]
    )

    # 3. Chunk
    chunks = chunk_elements(
        elements,
        max_characters=500,
        overlap=50
    )

    chunk_texts = [chunk.text for chunk in chunks if chunk.text]

    # 4. Store in MinIO as JSON
    output_name = object_name.replace(".pdf", "_chunks.json")

    data = {
        "source_file": object_name,
        "total_chunks": len(chunk_texts),
        "chunks": chunk_texts
    }

    json_bytes = json.dumps(data, indent=2).encode("utf-8")
    stream = io.BytesIO(json_bytes)

    client.put_object(
        CHUNK_BUCKET,
        output_name,
        data=stream,
        length=len(json_bytes),
        content_type="application/json"
    )

    return output_name, len(chunk_texts)
