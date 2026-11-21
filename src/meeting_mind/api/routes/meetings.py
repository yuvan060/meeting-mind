"""
Meeting Ingestion API Endpoint (ADR-001)
POST /meetings: Ingests structured meeting notes, parses sections, generates contextual prefixes,
computes dense + sparse embeddings, and stores in PostgreSQL.
"""

import logging
from typing import List
from uuid import uuid4
from fastapi import APIRouter, HTTPException, status

from meeting_mind.db.connection import db
from meeting_mind.embedding.dense import DenseEmbedder
from meeting_mind.embedding.sparse import SparseEmbedder
from meeting_mind.ingestion.chunker import MeetingChunker
from meeting_mind.ingestion.enricher import ContextualEnricher
from meeting_mind.models.meeting import Chunk, Meeting, MeetingIngestRequest

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/meetings", tags=["meetings"])

chunker = MeetingChunker()
enricher = ContextualEnricher()
dense_embedder = DenseEmbedder()
sparse_embedder = SparseEmbedder()

@router.post("", response_model=Meeting, status_code=status.HTTP_201_CREATED)
async def ingest_meeting(request: MeetingIngestRequest):
    try:
        meeting_id = uuid4()

        # Step 1: Chunking (Section-aware + recursive fallback)
        raw_chunks = chunker.chunk_meeting(request.raw_content)
        if not raw_chunks:
            raise HTTPException(status_code=400, detail="Unable to extract meaningful chunks from meeting content")

        # Step 2: Contextual Enrichment (Contextual Retrieval)
        enriched_chunks = enricher.enrich_chunks(request, raw_chunks)

        # Step 3: Embeddings
        # Meeting-level embeddings (title + description for coarse search)
        meeting_text = f"{request.title}. {request.description or ''}".strip()
        meeting_dense_vec = dense_embedder.embed_query(meeting_text)
        meeting_sparse_vec = sparse_embedder.embed_query(meeting_text)

        # Chunk-level embeddings (prefix + content)
        chunk_texts = [f"{c.context_prefix or ''} {c.content}".strip() for c in enriched_chunks]
        chunk_dense_vecs = dense_embedder.embed_documents(chunk_texts)
        chunk_sparse_vecs = sparse_embedder.embed_documents(chunk_texts)

        # Step 4: Database Storage (PostgreSQL transaction)
        stored_chunks: List[Chunk] = []

        async with db.get_connection() as conn:
            async with conn.transaction():
                # Insert meeting
                await conn.execute(
                    """
                    INSERT INTO meetings (
                        meeting_id, user_id, title, description, platform, 
                        meeting_date, participants, tags, dense_vec, sparse_vec
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector, %s::sparsevec)
                    """,
                    (
                        meeting_id,
                        None,  # user_id (Phase 1 single-user)
                        request.title,
                        request.description,
                        request.platform,
                        request.meeting_date,
                        request.participants,
                        request.tags,
                        meeting_dense_vec,
                        meeting_sparse_vec,
                    ),
                )

                # Insert chunks
                for c_item, d_vec, s_vec in zip(enriched_chunks, chunk_dense_vecs, chunk_sparse_vecs):
                    chunk_id = uuid4()
                    await conn.execute(
                        """
                        INSERT INTO chunks (
                            chunk_id, meeting_id, user_id, section_title, 
                            content, context_prefix, chunk_index, dense_vec, sparse_vec
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector, %s::sparsevec)
                        """,
                        (
                            chunk_id,
                            meeting_id,
                            None,
                            c_item.section_title,
                            c_item.content,
                            c_item.context_prefix,
                            c_item.chunk_index,
                            d_vec,
                            s_vec,
                        ),
                    )
                    stored_chunks.append(
                        Chunk(
                            chunk_id=chunk_id,
                            meeting_id=meeting_id,
                            user_id=None,
                            section_title=c_item.section_title,
                            content=c_item.content,
                            context_prefix=c_item.context_prefix,
                            chunk_index=c_item.chunk_index
                        )
                    )

        return Meeting(
            meeting_id=meeting_id,
            user_id=None,
            title=request.title,
            description=request.description,
            platform=request.platform,
            meeting_date=request.meeting_date,
            participants=request.participants,
            tags=request.tags,
            chunks=stored_chunks
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error ingesting meeting")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")
