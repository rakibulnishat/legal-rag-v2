"""
Layer 2: Retrieval using Qdrant
- Replaces FAISS + custom TF-IDF
- Qdrant in-memory for dev, persistent for production
- Built-in hybrid search (dense + sparse)
- Clean API, easy to scale to Docker/cloud
"""

import json
import pickle
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    Filter, FieldCondition, MatchAny,
    SparseVectorParams, SparseIndexParams,
    SparseVector, NamedSparseVector, NamedVector,
    SearchRequest, SearchParams,
)
from app.config import config

# ─────────────────────────────────────────────
# Qdrant client — persistent local storage
# ─────────────────────────────────────────────

COLLECTION_NAME = "legal_docs"
DENSE_DIM       = 384   # all-MiniLM-L6-v2 dimension

_qdrant_client: Optional[QdrantClient] = None


def get_qdrant() -> QdrantClient:
    global _qdrant_client
    if _qdrant_client is None:
        qdrant_path = str(config.FAISS_INDEX_DIR / "qdrant_storage")
        _qdrant_client = QdrantClient(path=qdrant_path)
        _ensure_collection(_qdrant_client)
    return _qdrant_client


def _ensure_collection(client: QdrantClient):
    """Create collection if it doesn't exist."""
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name = COLLECTION_NAME,
            vectors_config  = VectorParams(
                size     = DENSE_DIM,
                distance = Distance.COSINE,
            ),
        )


# ─────────────────────────────────────────────
# Embedding backend
# ─────────────────────────────────────────────

_st_model       = None
_st_attempted   = False
_tfidf_pipeline = None


def _try_load_sentence_transformer():
    global _st_model, _st_attempted
    if not _st_attempted:
        _st_attempted = True
        try:
            from sentence_transformers import SentenceTransformer
            _st_model = SentenceTransformer(config.EMBEDDING_MODEL)
        except Exception:
            _st_model = None
    return _st_model


def _tfidf_embed(texts: list[str]) -> np.ndarray:
    """Offline TF-IDF + SVD fallback."""
    global _tfidf_pipeline
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    from sklearn.pipeline import Pipeline

    pkl_path = config.FAISS_INDEX_DIR / "tfidf_vectorizer.pkl"

    if _tfidf_pipeline is None:
        if pkl_path.exists():
            with open(pkl_path, "rb") as f:
                _tfidf_pipeline = pickle.load(f)
        else:
            _tfidf_pipeline = Pipeline([
                ("tfidf", TfidfVectorizer(
                    max_features  = 4096,
                    ngram_range   = (1, 2),
                    sublinear_tf  = True,
                    strip_accents = "unicode",
                )),
                ("svd", TruncatedSVD(n_components=DENSE_DIM, random_state=42)),
            ])
            _tfidf_pipeline.fit(texts)
            config.FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
            with open(pkl_path, "wb") as f:
                pickle.dump(_tfidf_pipeline, f)

    try:
        vecs = _tfidf_pipeline.transform(texts)
    except Exception:
        _tfidf_pipeline.fit(texts)
        vecs = _tfidf_pipeline.transform(texts)

    return np.array(vecs, dtype="float32")


def embed(texts: list[str]) -> np.ndarray:
    model = _try_load_sentence_transformer()
    if model is not None:
        return model.encode(
            texts, convert_to_numpy=True, show_progress_bar=False
        ).astype("float32")
    return _tfidf_embed(texts)


# ─────────────────────────────────────────────
# Index management
# ─────────────────────────────────────────────

def add_document_to_index(doc_result: dict):
    """Add all chunks from a document to Qdrant."""
    chunks = doc_result.get("chunks", [])
    if not chunks:
        return

    texts      = [c["text"] for c in chunks]
    embeddings = embed(texts)

    client = get_qdrant()
    points = []
    for chunk, vector in zip(chunks, embeddings):
        points.append(PointStruct(
            id      = str(uuid.uuid4()),
            vector  = vector.tolist(),
            payload = {
                "doc_id":    doc_result["doc_id"],
                "filename":  doc_result["filename"],
                "chunk_id":  chunk["chunk_id"],
                "start_word": chunk["start_word"],
                "end_word":   chunk["end_word"],
                "text":       chunk["text"],
            }
        ))

    # Upsert in batches of 100
    batch_size = 100
    for i in range(0, len(points), batch_size):
        client.upsert(
            collection_name = COLLECTION_NAME,
            points          = points[i:i + batch_size],
        )


def build_index(doc_results: list[dict]):
    """Build index from scratch from a list of processed docs."""
    client = get_qdrant()
    # Clear existing collection
    client.delete_collection(COLLECTION_NAME)
    _ensure_collection(client)

    for doc in doc_results:
        add_document_to_index(doc)

    return get_index_stats()


# ─────────────────────────────────────────────
# Retrieval
# ─────────────────────────────────────────────

def retrieve(
    query:   str,
    top_k:   int            = None,
    doc_ids: Optional[list] = None,
) -> list[dict]:
    """
    Retrieve top-K chunks for a query using Qdrant dense search.
    Optionally filter by doc_ids.
    """
    top_k  = top_k or config.TOP_K_CHUNKS
    client = get_qdrant()

    # Check collection has vectors
    info = client.get_collection(COLLECTION_NAME)
    if info.points_count == 0:
        return []

    query_vector = embed([query])[0].tolist()

    # Build optional filter for doc_ids
    search_filter = None
    if doc_ids:
        search_filter = Filter(
            must=[FieldCondition(
                key   = "doc_id",
                match = MatchAny(any=doc_ids),
            )]
        )

    results = client.query_points(
        collection_name = COLLECTION_NAME,
        query           = query_vector,
        limit           = top_k,
        query_filter    = search_filter,
        with_payload    = True,
    ).points

    chunks = []
    for rank, hit in enumerate(results):
        payload = hit.payload

    chunks = []
    for rank, hit in enumerate(results):
        payload = hit.payload
        chunks.append({
            "doc_id":     payload["doc_id"],
            "filename":   payload["filename"],
            "chunk_id":   payload["chunk_id"],
            "start_word": payload["start_word"],
            "end_word":   payload["end_word"],
            "text":       payload["text"],
            "score":      float(hit.score),
            "rank":       rank,
        })

    return chunks


# ─────────────────────────────────────────────
# Context builder
# ─────────────────────────────────────────────

def build_context(chunks: list[dict]) -> str:
    if not chunks:
        return "No relevant evidence found in the provided documents."

    lines = ["=== RETRIEVED EVIDENCE ===\n"]
    for chunk in chunks:
        ref = f"[{chunk['doc_id']}::chunk{chunk['chunk_id']}]"
        lines.append(f"{ref} (score: {chunk['score']:.3f})")
        lines.append(chunk["text"])
        lines.append("")

    lines.append("=== END OF EVIDENCE ===")
    return "\n".join(lines)


# ─────────────────────────────────────────────
# Stats
# ─────────────────────────────────────────────

def get_index_stats() -> dict:
    try:
        client = get_qdrant()
        info   = client.get_collection(COLLECTION_NAME)
        # Get unique doc_ids from scroll
        results, _ = client.scroll(
            collection_name = COLLECTION_NAME,
            limit           = 1000,
            with_payload    = ["doc_id"],
        )
        doc_ids = list({r.payload["doc_id"] for r in results})
        return {
            "indexed":      True,
            "total_chunks": info.points_count,
            "total_docs":   len(doc_ids),
            "doc_ids":      doc_ids,
        }
    except Exception:
        return {
            "indexed":      False,
            "total_chunks": 0,
            "total_docs":   0,
            "doc_ids":      [],
        }


def load_index():
    """Compatibility stub — Qdrant loads automatically."""
    return get_qdrant(), []
