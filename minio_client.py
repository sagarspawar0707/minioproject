from minio import Minio

def get_minio_client():
    client = Minio(
        "localhost:9000",
        access_key="minio",
        secret_key="password",
        secure=False
    )
    return client
