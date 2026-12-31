import os

from loguru import logger

from rag_system.knowledge_base.loader import DocumentLoader
from rag_system.knowledge_base.vector_store import VectorStore
from rag_system.settings import get_settings


def setup_knowledge_base():
    settings = get_settings()

    doc_dir = str(settings.legacy.kb_doc_dir)
    persist_dir = str(settings.storage.chroma_dir)
    chunk_size = settings.chunking.chunk_size
    collection = settings.storage.collection_name
    embed_model = settings.embedding.model_name
    force_reload = settings.legacy.force_reload
    strategy = settings.chunking.strategy

    os.makedirs(doc_dir, exist_ok=True)
    os.makedirs(persist_dir, exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    if not os.listdir(doc_dir):
        logger.error(f"No documents found in {doc_dir}")
        return

    logger.info(f"Chunking strategy: {strategy}")
    documents = DocumentLoader.load_directory(
        dirpath=doc_dir,
        chunk_size=chunk_size,
        strategy=strategy,
    )

    if not documents:
        logger.error("No documents loaded")
        return

    logger.info(f"Loaded {len(documents)} document chunks")

    vector_store = VectorStore(
        collection_name=collection,
        persist_dir=persist_dir,
        model_name=embed_model,
    )

    if vector_store.collection.count() > 0:
        if force_reload:
            logger.info("Force reload enabled, clearing existing data")
            vector_store.clear()
        else:
            response = input("Collection already has data. Clear and reload? (y/n): ")
            if response.lower() == "y":
                vector_store.clear()
            else:
                logger.info("Keeping existing data")
                return

    vector_store.add_documents(documents)

    test_queries = [
        "What causes climate change?",
        "How does renewable energy work?",
        "What can individuals do to help?",
    ]

    for query in test_queries:
        results = vector_store.search(query, top_k=2)
        logger.info(f"Query: '{query}' -> {len(results)} results")
        for i, result in enumerate(results, 1):
            logger.info(
                f"  Result {i} (similarity={result['similarity']:.3f}): {result['content'][:100]}..."
            )

    logger.info(f"Setup complete. {vector_store.collection.count()} documents indexed.")


if __name__ == "__main__":
    setup_knowledge_base()
