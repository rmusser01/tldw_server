"""Pydantic config models for media adapters."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from tldw_Server_API.app.core.Workflows.adapters._base import BaseAdapterConfig


class _ChunkingOptions(BaseAdapterConfig):
    """Shared chunk sizes and language hints."""

    max_size: int = Field(500, ge=50, description="Maximum chunk size")
    overlap: int = Field(50, ge=0, description="Overlap between chunks")
    language: str | None = Field(None, description="Language hint for chunking")


class ChunkingConfig(_ChunkingOptions):
    """Chunking configuration for media ingestion."""

    method: Literal["sentences", "words", "paragraphs", "tokens", "semantic", "recursive"] = Field(
        "sentences", description="Chunking method"
    )


class IngestChunkingConfig(_ChunkingOptions):
    """Methods supported by the local text chunker used by media_ingest."""

    method: Literal["sentences", "words", "paragraphs", "tokens", "semantic", "fixed_size"] = "sentences"


class IngestIndexingConfig(BaseModel):
    """Optional Media DB persistence for local text."""

    model_config = ConfigDict(extra="allow")
    index_in_rag: bool = Field(False, description="Store the document in the workflow owner's Media DB")


class MediaIngestConfig(BaseAdapterConfig):
    """Config for media ingestion adapter."""

    model_config = ConfigDict(json_schema_extra={
        "oneOf": [
            {"required": ["url"], "properties": {"url": {"type": "string", "minLength": 1}}},
            {"required": ["file_uri"], "properties": {"file_uri": {"type": "string", "minLength": 1}}},
            {"required": ["content"], "properties": {"content": {"type": "string", "minLength": 1}}},
            {"required": ["sources"], "properties": {"sources": {"type": "array", "minItems": 1}}},
        ],
    })

    url: str | None = Field(None, description="HTTP(S) URL to download")
    file_uri: str | None = Field(None, description="file:// path to local file")
    content: str | None = Field(None, description="Raw text content to ingest")
    title: str | None = Field(None, description="Content title (optional)")
    author: str | None = Field(None, description="Content author (optional)")
    tags: list[str] | None = Field(None, description="Tags for the content")
    keywords: list[str] | None = Field(None, description="Keywords for the content")
    chunking: IngestChunkingConfig | None = Field(None, description="Chunking configuration")
    indexing: IngestIndexingConfig | None = None
    transcribe: Literal[False] = Field(False, description="Use stt_transcribe for transcription")
    extract_metadata: Literal[True] = Field(True, description="Always return source and processing metadata")
    store_embeddings: Literal[False] = Field(False, description="Use embed for vector generation; indexing.index_in_rag writes the media record only")
    overwrite: bool = Field(False, description="Overwrite existing content with same URL")


class ProcessMediaConfig(BaseAdapterConfig):
    """Config for process_media adapter."""

    url: str | None = Field(None, description="URL to process")
    file_uri: str | None = Field(None, description="file:// path to local file")
    transcribe: bool = Field(True, description="Transcribe audio/video content")
    summarize: bool = Field(False, description="Generate summary after processing")
    chunking: ChunkingConfig | None = Field(None, description="Chunking configuration")
    output_format: str | None = Field(None, description="Preferred output format")


class PDFExtractConfig(BaseAdapterConfig):
    """Config for PDF extraction adapter."""

    file_uri: str = Field(..., description="file:// path to PDF file (required)")
    parser: Literal["pymupdf4llm", "pymupdf", "docling"] = "pymupdf4llm"
    extract_images: Literal[False] = Field(False, description="This adapter returns document text")
    extract_tables: Literal[False] = Field(False, description="Use document_table_extract for separate tables")
    ocr_enabled: bool = Field(False, description="Use OCR for scanned pages")
    page_range: None = Field(None, description="Extracts the whole PDF")
    output_format: Literal["text"] = Field("text", description="Parser text in content and text fields")


class OCRConfig(BaseAdapterConfig):
    """Config for OCR adapter."""

    file_uri: str = Field(..., description="file:// path to image (use pdf_extract for PDF OCR)")
    language: str = Field("eng", description="OCR language code(s)")
    engine: str = Field("tesseract", description="Installed OCR registry backend name, or auto")
    preprocess: Literal[False] = Field(False, description="The selected backend receives the original image")
    output_format: Literal["text", "markdown", "html", "json"] = Field("text", description="Output format")


class DocumentTableExtractConfig(BaseAdapterConfig):
    """Config for document table extraction adapter."""

    file_uri: str = Field(..., description="file:// path to document (required)")
    output_format: Literal["csv", "json", "markdown", "html"] = Field(
        "json", description="Output format for tables"
    )
    page_range: str | None = Field(None, description="Page range to extract from")
    merge_cells: bool = Field(True, description="Merge spanning cells")
    header_detection: bool = Field(True, description="Auto-detect table headers")
