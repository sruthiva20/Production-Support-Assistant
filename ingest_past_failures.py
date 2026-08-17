"""
Ingests resolved past_failures from data/past_failures.db into the 'past_failures' Chroma collection.
Run once (or after adding new past_failures): python ingest_past_failures.py
"""
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import sqlite3
import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

CHROMA_DIR = "chroma_store"
COLLECTION = "past_failures"
DB_PATH = os.path.join("data", "past_failures.db")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_past_failures_documents(db_path: str) -> list[Document]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM past_failures"
    ).fetchall()
    conn.close()

    docs = []
    for row in rows:
        # Combine issue description + resolution into a single searchable text block
        content = (
            f"Failure type: {row['failure_type']}\n"
            f"Symptoms: {row['symptoms']}\n"
            f"Resolution: {row['resolution']}"
        )
        docs.append(Document(
            page_content=content,
            metadata={
                "source":    "past_failure",
                "incident_id": row["incident_id"],
                "failure_type":  row["failure_type"],
                "deployment_version":    row["deployment_version"],
            },
        ))
    return docs


def main():
    print("Loading past failures documents from SQLite...")
    docs = load_past_failures_documents(DB_PATH)
    print(f"  {len(docs)} resolved past failures loaded.")

    print("Initialising embedding model...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    print(f"Embedding and storing in Chroma collection '{COLLECTION}'...")
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=COLLECTION,
        persist_directory=CHROMA_DIR,
    )
    print(f"  Done. {vectorstore._collection.count()} vectors stored.")


if __name__ == "__main__":
    main()
