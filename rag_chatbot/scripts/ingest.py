#!/usr/bin/env python3
"""
scripts/ingest.py
─────────────────
Run this ONCE to chunk + embed your predefined documents into Qdrant.
Supports: PDF, TXT, DOCX, MD

Usage:
    python scripts/ingest.py --docs-dir ./documents --category finance
    python scripts/ingest.py --file ./docs/report.pdf --category legal
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import argparse
import uuid
from pathlib import Path
from typing import List, Dict, Any

from loguru import logger
from langchain_community.document_loaders import (
    PyPDFLoader, TextLoader, Docx2txtLoader, UnstructuredMarkdownLoader,
)
from langchain.text_splitter import RecursiveCharacterTextSplitter

import asyncio
from app.core.config import get_settings
from app.services.vector_store import vector_store

settings = get_settings()


def load_document(file_path: Path) -> List[Any]:
    ext = file_path.suffix.lower()
    loaders = {
        ".pdf":  PyPDFLoader,
        ".txt":  TextLoader,
        ".docx": Docx2txtLoader,
        ".md":   UnstructuredMarkdownLoader,
    }
    loader_cls = loaders.get(ext)
    if not loader_cls:
        logger.warning(f"Unsupported file type: {file_path}")
        return []

    loader = loader_cls(str(file_path))
    return loader.load()


def chunk_documents(
    docs: List[Any],
    document_name: str,
    document_id: str,
    category: str = "general",
) -> List[Dict[str, Any]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    result = []
    for i, chunk in enumerate(chunks):
        result.append({
            "id": str(uuid.uuid4()),
            "text": chunk.page_content.strip(),
            "document_id": document_id,
            "document_name": document_name,
            "page": chunk.metadata.get("page"),
            "chunk_index": i,
            "category": category,
        })
    return result


async def ingest_file(file_path: Path, category: str = "general"):
    logger.info(f"📄 Ingesting: {file_path.name}")
    docs = load_document(file_path)
    if not docs:
        return

    document_id = str(uuid.uuid5(uuid.NAMESPACE_URL, str(file_path.resolve())))
    chunks = chunk_documents(docs, file_path.name, document_id, category)

    if not chunks:
        logger.warning(f"No chunks produced for {file_path.name}")
        return

    # Batch upsert
    batch_size = 50
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        await vector_store.upsert_chunks(batch)
        logger.info(f"  Upserted chunks {i}–{i+len(batch)-1}")

    logger.success(f"✅ {file_path.name} → {len(chunks)} chunks indexed")


async def main():
    parser = argparse.ArgumentParser(description="Ingest documents into Qdrant")
    parser.add_argument("--docs-dir", type=str, help="Directory of documents")
    parser.add_argument("--file",     type=str, help="Single file to ingest")
    parser.add_argument("--category", type=str, default="general", help="Metadata category tag")
    args = parser.parse_args()

    await vector_store.init()

    if args.file:
        await ingest_file(Path(args.file), args.category)

    elif args.docs_dir:
        docs_dir = Path(args.docs_dir)
        files = list(docs_dir.glob("**/*.*"))
        supported = {".pdf", ".txt", ".docx", ".md"}
        files = [f for f in files if f.suffix.lower() in supported]
        logger.info(f"Found {len(files)} documents in {docs_dir}")
        for f in files:
            await ingest_file(f, args.category)

    else:
        parser.print_help()
        sys.exit(1)

    logger.success("🎉 Ingestion complete!")


if __name__ == "__main__":
    asyncio.run(main())