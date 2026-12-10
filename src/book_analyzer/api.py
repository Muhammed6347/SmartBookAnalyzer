"""Serve the existing book analysis pipeline on a local FastAPI API."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import gc
from io import BytesIO
import os
from pathlib import Path
import shutil
from threading import Lock
from typing import Annotated, Literal, TypeVar
from uuid import UUID, uuid4

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, StringConstraints, computed_field
from starlette.types import ASGIApp, Receive, Scope, Send

from .embeddings import E5Embedder
from .evren import EvrenEmbedder, EvrenError, EvrenReranker
from .hierarchical_rag import HierarchicalRetriever, build_hierarchy
from .layout import analyze_page, analyze_single_column
from .llm import LLMClient, NvidiaNimClient, OllamaClient, OllamaError, OllamaTimeout
from .ocr import BASELINE_PSM, SINGLE_COLUMN_PSM, extract_page_texts
from .perspective import rectify_page
from .preprocessing import preprocess_image
from .qa import QA_CONTEXT_LIMIT, answer_question
from .quality_ocr import analyze_quality_page
from .rerank_retrieval import RerankedHierarchicalRetriever
from .summarization import SummaryQualityError, SummarySelectionError, summarize_book
from .semantic_hierarchy import build_semantic_hierarchy
from .grounded_summary import summarize_grounded

MAX_PAGES = 10
MAX_OCR_WORKERS = 4
MAX_PAGE_BYTES = 8 * 1024 * 1024
MAX_UPLOAD_BYTES = 32 * 1024 * 1024
MAX_PIXELS = 12_000_000
ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
Result = TypeVar("Result")
OCRProfile = Literal["baseline", "single_column_gray"]
UploadProfile = Literal["baseline", "single_column_gray", "auto_quality"]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class PageResponse(BaseModel):
    page: int
    perspective_corrected: bool
    ocr_variant: Literal["gray", "binary"] | None = None
    ocr_confidence: float | None = None


class OCRResponse(BaseModel):
    """Report the profile and PSM used for the document layout."""

    ocr_profile: OCRProfile = "baseline"

    @computed_field
    @property
    def ocr_psm(self) -> int:
        return SINGLE_COLUMN_PSM if self.ocr_profile == "single_column_gray" else BASELINE_PSM


class DocumentResponse(OCRResponse):
    document_id: UUID
    title: str
    pages: list[PageResponse]
    ocr_strategy: Literal["auto_quality"] | None = None
    chunking_strategy: Literal["word_window", "sentence_semantic"] | None = None
    embedder: Literal["local", "evren"] | None = None
    reranker: Literal["evren"] | None = None


class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    strategy: Literal["extractive", "grounded"] | None = None


class DeleteDocumentResponse(BaseModel):
    deleted: Literal[True] = True
    document_id: UUID


class SummaryRequest(BaseModel):
    mode: Literal["short", "detailed"] = "short"
    strategy: Literal["extractive", "grounded"] = "extractive"


class CitationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    source: str
    page: int
    quote: str


class ExcerptResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    source: str
    page: int
    text: str


class AskResponse(OCRResponse):
    answer: str
    citations: list[CitationResponse]


class ChapterResponse(BaseModel):
    title: str
    excerpts: list[ExcerptResponse]
    summary_text: str | None = None
    summary_kind: Literal["source_sentences"] | None = None


class SummaryResponse(OCRResponse):
    title: str
    mode: Literal["short", "detailed"]
    chapters: list[ChapterResponse]
    excerpts: list[ExcerptResponse]
    discarded_excerpts: int | None = None
    strategy: Literal["grounded"] | None = None
    document_id: UUID | None = None
    summary_text: str | None = None
    fallback: bool | None = None


class UploadLimit:
    """Count multipart request bytes, including requests without Content-Length."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not (
            scope["type"] == "http" and scope["method"] == "POST"
            and scope["path"].rstrip("/") == "/documents/upload"
        ):
            await self.app(scope, receive, send)
            return

        size = 0

        async def bounded_receive():
            nonlocal size
            message = await receive()
            size += len(message.get("body", b""))
            if size > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "Toplam yükleme boyutu sınırı aşıldı.")
            return message

        headers = dict(scope["headers"])
        length = headers.get(b"content-length", b"")
        if length.isdigit() and int(length) > MAX_UPLOAD_BYTES:
            response = JSONResponse({"detail": "Toplam yükleme boyutu sınırı aşıldı."}, 413)
            await response(scope, receive, send)
            return
        await self.app(scope, bounded_receive, send)


def _validate_image(upload: UploadFile) -> tuple[bytes, str]:
    """Validate the decoded image and return original bytes and a safe extension."""
    data = upload.file.read(MAX_PAGE_BYTES + 1)
    if len(data) > MAX_PAGE_BYTES:
        raise HTTPException(413, "Bir görüntü en çok 8 MiB olabilir.")
    try:
        with Image.open(BytesIO(data), formats=["JPEG", "PNG"]) as image:
            extension = ".jpg" if image.format == "JPEG" else ".png"
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, "Bir görüntü en çok 12 milyon piksel olabilir.")
            if getattr(image, "n_frames", 1) != 1:
                raise HTTPException(422, "Her dosya tek bir sayfa görüntüsü içermelidir.")
            image.verify()
        with Image.open(BytesIO(data), formats=["JPEG", "PNG"]) as image:
            if min(image.size) < 11:
                raise HTTPException(422, "Görüntü boyutları en az 11 × 11 piksel olmalıdır.")
            image.load()
    except Image.DecompressionBombError as error:
        raise HTTPException(413, "Görüntünün piksel sınırı aşıldı.") from error
    except UnidentifiedImageError as error:
        is_supported = data.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8"))
        if is_supported:
            raise HTTPException(422, "JPG veya PNG dosyası bozuk.") from error
        raise HTTPException(415, "Yalnızca geçerli JPG ve PNG dosyaları desteklenir.") from error
    except (OSError, SyntaxError, ValueError) as error:
        raise HTTPException(422, "JPG veya PNG dosyası bozuk.") from error
    return data, extension


def _process_page(raw: Path, directory: Path, profile: OCRProfile = "baseline") -> bool:
    """Create perspective, preprocessing, OCR text, and layout artifacts."""
    try:
        image = rectify_page(raw, directory)["rectified"]
        corrected = True
    except ValueError:
        image = raw
        corrected = False
    binary = preprocess_image(image, directory)["binary"]
    extract_page_texts(raw, binary, directory)
    if profile == "single_column_gray":
        analyze_single_column(image, directory, raw.stem)
    else:
        analyze_page(image, directory)
    return corrected


def _load_document(root: Path, document_id: UUID) -> tuple[Path, DocumentResponse]:
    directory = root / str(document_id)
    try:
        manifest = (directory / "document.json").read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise HTTPException(404, "Doküman bulunamadı.") from error
    return directory, DocumentResponse.model_validate_json(manifest)


def _layouts(
    directory: Path, pages: list[PageResponse], profile: OCRProfile = "baseline",
    *, auto_quality: bool = False,
) -> dict[int, Path]:
    paths = {}
    for page in pages:
        stem = f"page_{page.page:03}"
        image_stem = f"{stem}_rectified" if page.perspective_corrected else stem
        if auto_quality:
            image_stem = f"{stem}_auto_quality"
        elif profile == "single_column_gray":
            image_stem = f"{stem}_single_column_gray"
        paths[page.page] = directory / "processed" / f"{image_stem}_layout.json"
    return paths


def _configured_embedder_name() -> Literal["local", "evren"]:
    """Return the normalized embedder provider configured via environment."""
    provider = os.environ.get("BOOK_ANALYZER_EMBEDDER", "").strip().lower()
    if provider in ("", "local", "e5"):
        return "local"
    if provider == "evren":
        return "evren"
    raise ValueError(
        f"Desteklenmeyen gömme sağlayıcısı: {provider!r}. 'local' veya 'evren' kullanın."
    )


def _configured_reranker_name() -> Literal["evren"] | None:
    """Return the normalized optional reranker provider configured via environment."""
    provider = os.environ.get("BOOK_ANALYZER_RERANKER", "").strip().lower()
    if provider in ("", "none", "off", "false"):
        return None
    if provider == "evren":
        return "evren"
    raise ValueError(
        f"Desteklenmeyen yeniden sıralama sağlayıcısı: {provider!r}. 'evren' veya boş bırakın."
    )


def _build_embedder(provider: Literal["local", "evren"] | None = None) -> E5Embedder | EvrenEmbedder:
    """Create the configured embedder, defaulting to local E5-small."""
    selected = _configured_embedder_name() if provider is None else provider
    if selected == "local":
        return E5Embedder()
    if selected == "evren":
        return EvrenEmbedder()
    raise ValueError(
        f"Desteklenmeyen gömme sağlayıcısı: {selected!r}. 'local' veya 'evren' kullanın."
    )


def _build_reranker() -> EvrenReranker | None:
    """Create an optional reranker when BOOK_ANALYZER_RERANKER is enabled."""
    selected = _configured_reranker_name()
    if selected is None:
        return None
    if selected == "evren":
        return EvrenReranker()
    raise ValueError(
        f"Desteklenmeyen yeniden sıralama sağlayıcısı: {selected!r}. 'evren' veya boş bırakın."
    )


def _build_llm_client(*, context_limit: int | None = None) -> LLMClient:
    """Create the configured LLM client, defaulting to local Ollama qwen3:4b."""
    provider = os.environ.get("BOOK_ANALYZER_LLM_PROVIDER", "").strip().lower()
    env_model = os.environ.get("BOOK_ANALYZER_LLM_MODEL", "").strip()
    if provider in ("", "ollama"):
        ollama_model = env_model or os.environ.get("BOOK_ANALYZER_OLLAMA_MODEL", "").strip()
        if not ollama_model:
            return OllamaClient(context_limit=context_limit) if context_limit is not None else OllamaClient()
        if context_limit is not None:
            return OllamaClient(context_limit=context_limit, model=ollama_model)
        return OllamaClient(model=ollama_model)
    if provider == "nvidia":
        if env_model:
            return NvidiaNimClient(model=env_model, context_limit=context_limit)
        return NvidiaNimClient(context_limit=context_limit)
    raise ValueError(
        f"Desteklenmeyen LLM sağlayıcısı: {provider!r}. 'ollama' veya 'nvidia' kullanın."
    )


def _passage_token_counter(embedder: object) -> Callable[[str], int]:
    """Use the embedder's exact tokenizer when available, else a safe Turkish word estimate."""
    counter = getattr(embedder, "token_count", None)
    if callable(counter):
        return counter
    return lambda text: max(1, len(text.split()) * 2)


def _release_index(index_dir: Path) -> None:
    """Stop and evict ChromaDB's cached system for one document before deleting files on Windows."""
    try:
        from chromadb.api.client import SharedSystemClient

        targets = {str(index_dir), str(index_dir.resolve())}
        for key in list(SharedSystemClient._identifier_to_system):
            if key in targets:
                system = SharedSystemClient._identifier_to_system.pop(key, None)
                SharedSystemClient._identifier_to_refcount.pop(key, None)
                if system is not None and hasattr(system, "stop"):
                    system.stop()
    except Exception:  # noqa: BLE001
        pass


def _ollama(operation: Callable[[], Result]) -> Result:
    try:
        return operation()
    except OllamaTimeout as error:
        raise HTTPException(504, str(error)) from error
    except (OllamaError, EvrenError, SummarySelectionError) as error:
        raise HTTPException(502, str(error)) from error


def create_app(
    storage_dir: Path = Path("data/processed/api_documents"), *, qa_synthesis: bool = False,
) -> FastAPI:
    """Configure a local API with a separate durable directory per document."""
    root = storage_dir.resolve()
    app = FastAPI(title="Akıllı Kitap Analiz API")
    app.add_middleware(UploadLimit)
    embedders: dict[str, E5Embedder | EvrenEmbedder] = {}
    retrievers: dict[tuple[Path, str], HierarchicalRetriever | RerankedHierarchicalRetriever] = {}
    reranker: EvrenReranker | None = None
    reranker_loaded = False
    model_lock = Lock()

    def retriever(
        directory: Path, *, embedder_name: Literal["local", "evren"] | None = None,
    ) -> HierarchicalRetriever | RerankedHierarchicalRetriever:
        nonlocal reranker, reranker_loaded
        try:
            selected = _configured_embedder_name() if embedder_name is None else embedder_name
            cache_key = (directory.resolve(), selected)
            with model_lock:
                cached = retrievers.get(cache_key)
                if cached is not None:
                    return cached
                if selected not in embedders:
                    embedders[selected] = _build_embedder(selected)
                if not reranker_loaded:
                    reranker = _build_reranker()
                    reranker_loaded = True
                base = HierarchicalRetriever(directory / "index", embedders[selected])
                instance: HierarchicalRetriever | RerankedHierarchicalRetriever = (
                    RerankedHierarchicalRetriever(base, reranker) if reranker is not None else base
                )
                retrievers[cache_key] = instance
                return instance
        except (RuntimeError, OSError, ValueError) as error:
            raise HTTPException(503, f"Embedding modeli veya vektör indeksi açılamadı: {error}") from error

    @app.get("/health")
    def health() -> HealthResponse:
        return HealthResponse()

    @app.get("/documents", response_model_exclude_none=True)
    def list_documents() -> list[DocumentResponse]:
        if not root.exists():
            return []
        items: list[tuple[float, DocumentResponse]] = []
        for entry in root.iterdir():
            manifest = entry / "document.json"
            if not entry.is_dir() or not manifest.is_file():
                continue
            try:
                doc = DocumentResponse.model_validate_json(manifest.read_text(encoding="utf-8"))
                items.append((manifest.stat().st_mtime, doc))
            except (OSError, ValueError):
                continue
        items.sort(key=lambda item: item[0], reverse=True)
        return [doc for _, doc in items]

    @app.post("/documents/upload", status_code=201, response_model_exclude_none=True)
    def upload_document(
        title: Annotated[ShortText, Form()],
        files: Annotated[list[UploadFile], File()],
        ocr_profile: Annotated[UploadProfile, Form()] = "baseline",
    ) -> DocumentResponse:
        if not 1 <= len(files) <= MAX_PAGES:
            raise HTTPException(422, "Bir doküman 1 ile 10 sayfa içermelidir.")
        images = [_validate_image(upload) for upload in files]
        auto_quality = ocr_profile == "auto_quality"
        effective_profile = "single_column_gray" if auto_quality else ocr_profile
        try:
            active_embedder = _configured_embedder_name()
            active_reranker = _configured_reranker_name()
        except ValueError as error:
            raise HTTPException(503, f"Embedding modeli veya vektör indeksi açılamadı: {error}") from error
        document_id = uuid4()
        directory = root / str(document_id)
        raw_dir = directory / "raw"
        raw_dir.mkdir(parents=True, exist_ok=False)
        pages: list[PageResponse] = []
        processed_dir = directory / "processed"
        raw_files: list[tuple[int, Path]] = []
        for number, (data, extension) in enumerate(images, start=1):
            raw = raw_dir / f"page_{number:03}{extension}"
            raw.write_bytes(data)
            raw_files.append((number, raw))

        def _process_uploaded_page(item: tuple[int, Path]) -> PageResponse:
            number, raw = item
            try:
                if auto_quality:
                    chosen = analyze_quality_page(raw, processed_dir)
                    return PageResponse(
                        page=number, perspective_corrected=chosen.corrected,
                        ocr_variant=chosen.variant, ocr_confidence=chosen.confidence,
                    )
                corrected = _process_page(raw, processed_dir, effective_profile)
                return PageResponse(page=number, perspective_corrected=corrected)
            except (ValueError, cv2.error) as error:
                raise HTTPException(422, f"{number}. sayfa işlenemedi.") from error

        try:
            if len(raw_files) == 1:
                pages = [_process_uploaded_page(raw_files[0])]
            else:
                processed_dir.mkdir(exist_ok=True)
                workers = min(MAX_OCR_WORKERS, len(raw_files))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    pages = list(pool.map(_process_uploaded_page, raw_files))
            doc_retriever = retriever(directory, embedder_name=active_embedder)
            token_counter = _passage_token_counter(embedders[active_embedder])
            hierarchy = build_semantic_hierarchy(
                title,
                _layouts(directory, pages, effective_profile, auto_quality=auto_quality),
                str(document_id),
                token_counter,
                max_tokens=128,
                overlap_sentences=1,
            )
            nodes = list(hierarchy.nodes)
            if not any(node.kind == "passage" for node in nodes):
                raise HTTPException(422, "Sayfalarda dizine eklenebilecek metin bulunamadı.")
            doc_retriever.index(nodes)
        except ValueError as error:
            raise HTTPException(422, f"Doküman indekslenemedi: {error}") from error
        except RuntimeError as error:
            raise HTTPException(503, f"Yerel belge işleme başarısız: {error}") from error

        document = DocumentResponse(
            document_id=document_id, title=title, pages=pages,
            ocr_profile=effective_profile, ocr_strategy="auto_quality" if auto_quality else None,
            chunking_strategy="sentence_semantic",
            embedder=active_embedder, reranker=active_reranker,
        )
        temporary = directory / "document.tmp"
        temporary.write_text(document.model_dump_json(exclude={"ocr_psm"}, exclude_none=True), encoding="utf-8")
        temporary.replace(directory / "document.json")
        return document

    @app.get("/documents/{document_id}", response_model_exclude_none=True)
    def get_document(document_id: UUID) -> DocumentResponse:
        return _load_document(root, document_id)[1]

    @app.delete("/documents/{document_id}")
    def delete_document(document_id: UUID) -> DeleteDocumentResponse:
        directory, _ = _load_document(root, document_id)
        resolved = directory.resolve()
        with model_lock:
            for key in [k for k in retrievers if k[0] == resolved]:
                retrievers.pop(key, None)
        _release_index(directory / "index")
        gc.collect()
        try:
            shutil.rmtree(directory)
        except OSError as error:
            raise HTTPException(503, f"Doküman klasörü silinemedi: {error}") from error
        return DeleteDocumentResponse(document_id=document_id)

    @app.post("/documents/{document_id}/ask")
    def ask_document(document_id: UUID, request: AskRequest) -> AskResponse:
        directory, document = _load_document(root, document_id)
        use_grounded = request.strategy == "grounded"
        use_synthesis = False if request.strategy == "extractive" else qa_synthesis
        try:
            client = _ollama(
                lambda: _build_llm_client(
                    context_limit=QA_CONTEXT_LIMIT if (use_grounded or use_synthesis) else None
                )
            )
            doc_retriever = retriever(directory, embedder_name=document.embedder or "local")
            answer = _ollama(lambda: answer_question(
                request.question,
                doc_retriever,
                client,
                synthesize=use_synthesis,
                strict_grounding=use_grounded,
            ))
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        return AskResponse(
            ocr_profile=document.ocr_profile,
            answer=answer.text, citations=[CitationResponse.model_validate(item) for item in answer.citations],
        )

    @app.post("/documents/{document_id}/summarize", response_model_exclude_none=True)
    def summarize_document(document_id: UUID, request: SummaryRequest) -> SummaryResponse:
        directory, document = _load_document(root, document_id)
        if request.strategy == "grounded":
            try:
                hierarchy = build_semantic_hierarchy(
                    document.title, _layouts(directory, document.pages, document.ocr_profile,
                        auto_quality=document.ocr_strategy == "auto_quality"),
                    str(document_id), lambda text: len(text.encode("utf-8")),
                    max_tokens=4000, overlap_sentences=0,
                )
                result = _ollama(lambda: summarize_grounded(
                    hierarchy, _build_llm_client(context_limit=8192), mode=request.mode))
            except (ValueError, SummaryQualityError) as error:
                raise HTTPException(422, str(error)) from error
            return SummaryResponse(
                ocr_profile=document.ocr_profile, title=document.title, mode=request.mode,
                strategy="grounded", document_id=document_id, summary_text=result.overall.text,
                fallback=result.overall.fallback,
                chapters=[ChapterResponse(title=chapter.text,
                    excerpts=[ExcerptResponse.model_validate(item) for item in stage.excerpts],
                    summary_text=stage.text, summary_kind="source_sentences")
                    for chapter, stage in result.chapters],
                excerpts=[ExcerptResponse.model_validate(item) for item in result.overall.excerpts],
                discarded_excerpts=result.discarded_paragraphs or None,
            )
        nodes = build_hierarchy(document.title, _layouts(
            directory, document.pages, document.ocr_profile,
            auto_quality=document.ocr_strategy == "auto_quality",
        ))
        try:
            summary = _ollama(lambda: summarize_book(nodes, _build_llm_client(), mode=request.mode))
        except (ValueError, SummaryQualityError) as error:
            raise HTTPException(422, str(error)) from error
        return SummaryResponse(
            ocr_profile=document.ocr_profile,
            title=document.title,
            mode=request.mode,
            chapters=[
                ChapterResponse(
                    title=chapter.chapter.text,
                    excerpts=[ExcerptResponse.model_validate(item) for item in chapter.excerpts],
                )
                for chapter in summary.chapters
            ],
            excerpts=[ExcerptResponse.model_validate(item) for item in summary.excerpts],
            discarded_excerpts=summary.discarded_excerpts or None,
        )

    return app


app = create_app()
