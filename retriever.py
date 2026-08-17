"""
Builds a merged retriever across all three Chroma collections:
  - faq     : FAQ entries (no chunking — 1 row = 1 doc)
  - tickets : resolved support tickets (no chunking — 1 ticket = 1 doc)
  - guides  : PDF guide chunks (RecursiveCharacterTextSplitter applied at ingest)
"""
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.runnables import RunnableLambda
from langchain_core.documents import Document

CHROMA_DIR = "chroma_store"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def build_retriever(
    k_faq: int = 3,
    k_past_failures: int = 3,
    k_guide: int = 3,
) -> RunnableLambda:
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    faq_store = Chroma(
        collection_name="faq",
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )
    past_failures_store = Chroma(
        collection_name="past_failures",
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )
    guide_store = Chroma(
        collection_name="guide",
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )

    faq_retriever = faq_store.as_retriever(search_kwargs={"k": k_faq})
    past_failures_retriever = past_failures_store.as_retriever(
        search_kwargs={"k": k_past_failures})
    guide_retriever = guide_store.as_retriever(search_kwargs={"k": k_guide})

    def retrieve(query: str) -> list[Document]:
        return (
            faq_retriever.invoke(query)
            + past_failures_retriever.invoke(query)
            + guide_retriever.invoke(query)
        )

    return RunnableLambda(retrieve)
