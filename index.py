import uuid

import pandas as pd
from qdrant_client.models import Distance, VectorParams, PointStruct

from core import get_embedding, STORAGE_CLIENT


def main() -> None:
    file = "animals.csv"
    df = pd.read_csv(file)
    print(f"Indexing the '{file}'")
    print(f"Found {len(df)} records")

    collection_name = "animals"
    STORAGE_CLIENT.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=2560, distance=Distance.COSINE),
    )


    for idx, (_, row) in enumerate(df.iterrows()):
        id_ = str(uuid.uuid4())
        payload = {
            "animal": row["animal"],
            "description": row["description"],
        }
        embedding = get_embedding(row["description"])

        STORAGE_CLIENT.upsert(
            collection_name=collection_name,
            points=[PointStruct(id=id_, vector=embedding, payload=payload)]
        )

        print(f"Inserting {idx + 1}/{df.shape[0]}", end="\r")
    print()



if __name__ == "__main__":
    main()

