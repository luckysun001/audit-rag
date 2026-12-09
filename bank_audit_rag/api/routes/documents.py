"""文档管理路由。"""

import functools
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from bank_audit_rag.api.deps import (
    get_app_settings,
    get_document_processor,
    get_vector_store_service,
)
from bank_audit_rag.config.settings import Settings
from bank_audit_rag.core.document_processor import DocumentProcessor
from bank_audit_rag.core.vector_store import VectorStoreService
from bank_audit_rag.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()

#: ``DocumentProcessor.load_document`` 能正确读取的扩展名。
#: xlsx / 图片 / 压缩包等不在其中——它们会退化成 TextLoader 按二进制解码并抛
#: UnicodeDecodeError，与其让用户拿到 500，不如在入口就说清支持范围。
SUPPORTED_SUFFIXES = frozenset(
    {".txt", ".md", ".csv", ".json", ".html", ".htm", ".pdf", ".doc", ".docx"}
)

#: 分块读取上传流的块大小
_READ_CHUNK_SIZE = 1024 * 1024


def _safe_filename(raw_name: Optional[str]) -> str:
    """取出不含目录的文件名。

    ``UploadFile.filename`` 来自客户端，可能带 ``../`` 或 Windows 盘符路径；
    直接拼进上传目录就成了路径穿越。这里只保留最后一段。
    """
    name = (raw_name or "").replace("\\", "/").split("/")[-1].strip()
    if not name or name in (".", ".."):
        raise HTTPException(status_code=400, detail="文件名无效")
    return name


@router.post("/api/v1/documents/upload", tags=["文档管理"])
async def upload_document(
    file: UploadFile = File(...),
    document_type: str = Form("通用文档"),
    collection_name: Optional[str] = Form(None),
    processor: DocumentProcessor = Depends(get_document_processor),
    vector_store: VectorStoreService = Depends(get_vector_store_service),
    settings: Settings = Depends(get_app_settings),
) -> Dict[str, Any]:
    """
    上传审计文档

    真实链路：落盘 → 解析分块 → 写入向量库。返回 ``document_id`` 与
    ``chunk_count``，可用 ``POST /api/v1/query`` 以 ``collection_name``
    指定同一集合检索刚上传的内容。

    支持格式见 ``SUPPORTED_SUFFIXES``（文本类、PDF、DOC/DOCX）。文件按
    ``settings.upload_dir/上传批次/原文件名`` 保存，不会覆盖历史文件；
    清理策略留给运维（``data/`` 默认已 gitignore）。
    """
    start_time = time.time()

    safe_name = _safe_filename(file.filename)
    suffix = Path(safe_name).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"不支持的文件类型: {suffix or '（无扩展名）'}；"
                f"支持 {', '.join(sorted(SUPPORTED_SUFFIXES))}"
            ),
        )

    max_bytes = settings.max_file_size_mb * 1024 * 1024
    upload_dir = Path(settings.upload_dir)
    dest_dir = upload_dir / uuid.uuid4().hex
    dest_path = dest_dir / safe_name
    collection = collection_name or "default"

    # 每次上传单独一个子目录：同名文件互不覆盖，metadata.filename 仍是原名
    try:
        await run_in_threadpool(lambda: dest_dir.mkdir(parents=True, exist_ok=True))
    except OSError as e:
        logger.error("upload_dir_unavailable", path=str(dest_dir), error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"上传目录不可写: {e}") from e

    written = 0
    try:
        with open(dest_path, "wb") as sink:
            while True:
                chunk = await file.read(_READ_CHUNK_SIZE)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            f"文件超过大小限制: {written} > {max_bytes} 字节"
                            f"（settings.max_file_size_mb={settings.max_file_size_mb}）"
                        ),
                    )
                sink.write(chunk)

        if written == 0:
            raise HTTPException(status_code=400, detail="文件内容为空")

        # 解析与入库都是阻塞 IO/CPU，放到线程池，避免占住事件循环
        parse = functools.partial(
            processor.process_document,
            dest_path,
            document_type=document_type,
            business_line="",
        )
        chunks, doc_metadata = await run_in_threadpool(parse)

        from langchain_core.documents import Document as LangchainDocument

        langchain_docs = [
            LangchainDocument(page_content=chunk.content, metadata=chunk.metadata)
            for chunk in chunks
        ]
        await run_in_threadpool(
            functools.partial(vector_store.add_documents, langchain_docs, collection)
        )

    except HTTPException:
        shutil.rmtree(dest_dir, ignore_errors=True)
        raise
    except ValueError as e:
        # 解析阶段抛 ValueError 表示文档本身不可用（格式损坏、超过内部限制等）。
        # 这是预期内的用户输入问题，记 error 文本即可，不必带 traceback 污染日志。
        shutil.rmtree(dest_dir, ignore_errors=True)
        logger.warning(
            "document_rejected",
            doc_filename=safe_name,
            document_type=document_type,
            error=str(e),
        )
        raise HTTPException(status_code=400, detail=f"文档无法解析: {str(e)}") from e
    except Exception as e:
        shutil.rmtree(dest_dir, ignore_errors=True)
        logger.error(
            "document_upload_failed",
            doc_filename=safe_name,
            document_type=document_type,
            error=str(e),
            exc_info=True,
        )
        raise HTTPException(status_code=500, detail=f"文档上传失败: {str(e)}") from e

    duration = time.time() - start_time
    logger.info(
        "document_uploaded",
        doc_filename=safe_name,
        document_id=doc_metadata.document_id,
        chunk_count=len(chunks),
        collection=collection,
    )

    return {
        "success": True,
        "filename": safe_name,
        "document_type": document_type,
        "collection": collection,
        "document_id": doc_metadata.document_id,
        "chunk_count": len(chunks),
        "duration_ms": round(duration * 1000, 2),
    }
