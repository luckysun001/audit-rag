"""文档管理路由。"""

import time
from typing import Any, Dict, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from bank_audit_rag.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.post("/api/v1/documents/upload", tags=["文档管理"])
async def upload_document(
    file: UploadFile = File(...),
    document_type: str = Form("通用文档"),
    collection_name: Optional[str] = Form(None),
) -> Dict[str, Any]:
    """上传审计文档"""
    start_time = time.time()

    try:
        # 这里实现实际的文件上传和索引逻辑
        duration = time.time() - start_time

        return {
            "success": True,
            "filename": file.filename,
            "document_type": document_type,
            "collection": collection_name or "default",
            "duration_ms": round(duration * 1000, 2),
        }

    except Exception as e:
        logger.error("document_upload_failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"文档上传失败: {str(e)}") from e
