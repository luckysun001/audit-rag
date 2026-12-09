"""
Document Processor 单元测试
"""

import sys
import tempfile
from pathlib import Path

import pytest

from bank_audit_rag import DocumentProcessor


class FakeDocument:
    """最小化的 langchain Document 替身，只提供 page_content。"""

    def __init__(self, page_content: str) -> None:
        self.page_content = page_content


@pytest.fixture
def document_processor():
    """创建文档处理器实例"""
    return DocumentProcessor()


def test_warmup_is_safe_and_repeatable(document_processor):
    """预热只做一次 import，不能有副作用，也不能因为重复调用出错。

    lifespan 里调用它，把 langchain_text_splitters 约 20 秒的首次 import
    从第一个上传请求挪到启动阶段。
    """
    document_processor.warmup()
    document_processor.warmup()


@pytest.fixture
def temp_text_file():
    """创建临时文本文件"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write(
            """
这是一个测试文档。
包含多行文本内容。

用于验证文档加载和分割功能。

第一部分：这是第一部分的内容，主要介绍项目背景和目标。
我们的目标是创建一个高质量的 RAG 系统。

第二部分：这是第二部分的内容，介绍技术实现方案。
使用 LangChain 作为基础框架，集成多种向量数据库。

第三部分：这是第三部分的内容，介绍部署和运维方案。
支持 Docker 容器化部署，提供完整的监控和日志系统。
"""
        )
        file_path = Path(f.name)

    yield file_path

    # 清理
    if file_path.exists():
        file_path.unlink()


class TestDocumentProcessor:
    """文档处理器测试"""

    def test_initialization(self, document_processor):
        """测试初始化"""
        assert document_processor.chunk_size == 1000
        assert document_processor.chunk_overlap == 200

    def test_validate_file_success(self, document_processor, temp_text_file):
        """测试文件验证 - 成功"""
        is_valid, error = document_processor.validate_file(temp_text_file)
        assert is_valid
        assert error == ""

    def test_validate_file_not_exists(self, document_processor):
        """测试文件验证 - 文件不存在"""
        is_valid, error = document_processor.validate_file(Path("/nonexistent/file.txt"))
        assert not is_valid
        assert "不存在" in error

    def test_detect_mime_type(self, document_processor, temp_text_file):
        """测试 MIME 类型检测"""
        mime_type = document_processor.detect_mime_type(temp_text_file)
        # text/plain 或 application/octet-stream 都可以接受
        assert "text" in mime_type or "octet-stream" in mime_type

    def test_generate_document_id(self, document_processor, temp_text_file):
        """测试文档 ID 生成"""
        doc_id = document_processor.generate_document_id(temp_text_file)
        assert doc_id.startswith("doc_")
        assert len(doc_id) > 5  # doc_ + hash

    def test_split_documents(self, document_processor):
        """测试文档分割"""
        from langchain_core.documents import Document

        # 创建长文档（超过 chunk_size=1000）
        long_text = "这是第一句话。" * 200
        docs = [Document(page_content=long_text, metadata={"source": "test"})]

        chunks = document_processor.split_documents(docs)
        assert len(chunks) > 1
        assert all("chunk_id" in chunk.metadata for chunk in chunks)

    def test_process_document(self, document_processor, temp_text_file):
        """测试处理单个文档"""
        chunks, metadata = document_processor.process_document(temp_text_file)

        assert len(chunks) > 0
        assert metadata.filename == temp_text_file.name
        assert metadata.document_id.startswith("doc_")

        # 验证每个块
        for chunk in chunks:
            assert len(chunk.content) > 0
            assert chunk.id is not None


class TestDocumentMetadata:
    """文档元数据测试"""

    def test_custom_metadata(self, document_processor, temp_text_file):
        """测试自定义元数据"""
        custom_meta = {
            "department": "审计部",
            "year": 2024,
            "audit_type": "财务审计",
        }

        chunks, metadata = document_processor.process_document(temp_text_file, **custom_meta)

        # 验证自定义元数据被正确传递
        assert metadata.custom_metadata["department"] == "审计部"
        assert metadata.custom_metadata["year"] == 2024
        assert metadata.custom_metadata["audit_type"] == "财务审计"

        # 验证文档块中也包含元数据
        assert chunks[0].metadata.get("department") == "审计部"


class TestLoadDocumentLoaderDispatch:
    """验证 load_document 按扩展名选择正确的 loader。

    真实的 ``pypdf`` / ``docx2txt`` 都是可选重型依赖，CI 里不保证具备可解析的样本文件，
    因此这里替换掉 ``langchain_community.document_loaders`` 上的三个 loader 类，
    只校验"选择哪个 loader、参数是什么"，不依赖真实解析能力。
    """

    @pytest.fixture
    def loader_calls(self, monkeypatch):
        """记录被实例化的 loader 类型与路径"""
        import langchain_community.document_loaders as loaders

        calls: list[tuple[str, str]] = []

        def make_loader(name: str):
            class FakeLoader:
                def __init__(self, path: str) -> None:
                    self.path = path
                    calls.append((name, path))

                def load(self):
                    # 返回两页，用于验证多页内容的拼接方式
                    return [FakeDocument(f"<{name}-1>"), FakeDocument(f"<{name}-2>")]

            return FakeLoader

        for attr in ("Docx2txtLoader", "PyPDFLoader", "TextLoader"):
            monkeypatch.setattr(loaders, attr, make_loader(attr))
        return calls

    def test_pdf_uses_pypdf_loader(self, document_processor, tmp_path, loader_calls):
        """PDF 走 PyPDFLoader，多页内容用空行拼接"""
        pdf_path = tmp_path / "report.pdf"
        pdf_path.write_bytes(b"%PDF-1.4\n%fake\n")

        content = document_processor.load_document(pdf_path)

        assert loader_calls == [("PyPDFLoader", str(pdf_path))]
        assert content == "<PyPDFLoader-1>\n\n<PyPDFLoader-2>"

    def test_docx_uses_docx2txt_loader(self, document_processor, tmp_path, loader_calls):
        """DOCX 必须走 Docx2txtLoader（依赖包为 docx2txt，而非 python-docx）"""
        docx_path = tmp_path / "contract.docx"
        docx_path.write_bytes(b"PK\x03\x04")

        document_processor.load_document(docx_path)

        assert loader_calls == [("Docx2txtLoader", str(docx_path))]

    def test_doc_also_uses_docx2txt_loader(self, document_processor, tmp_path, loader_calls):
        """老式 .doc 扩展名同样进入 Docx2txtLoader 分支"""
        doc_path = tmp_path / "legacy.doc"
        doc_path.write_bytes(b"\xd0\xcf\x11\xe0")

        document_processor.load_document(doc_path)

        assert loader_calls == [("Docx2txtLoader", str(doc_path))]

    def test_unknown_binary_uses_text_loader(self, document_processor, tmp_path, loader_calls):
        """非文本、非 PDF/DOCX 的未知类型回退到 TextLoader"""
        bin_path = tmp_path / "data.bin"
        bin_path.write_bytes(b"\x00\x01\x02")

        document_processor.load_document(bin_path)

        assert loader_calls == [("TextLoader", str(bin_path))]

    def test_plain_text_skips_loader(self, document_processor, tmp_path, loader_calls):
        """text/* 直接按 UTF-8 读取，不实例化任何 loader"""
        txt_path = tmp_path / "note.txt"
        txt_path.write_text("审计说明正文", encoding="utf-8")

        content = document_processor.load_document(txt_path)

        assert content == "审计说明正文"
        assert loader_calls == []

    def test_missing_loader_module_falls_back_to_text_read(
        self, document_processor, tmp_path, monkeypatch
    ):
        """loader 模块不可用时降级为纯文本读取，而不是抛异常"""
        monkeypatch.setitem(sys.modules, "langchain_community.document_loaders", None)
        docx_path = tmp_path / "fallback.docx"
        docx_path.write_text("降级读取的内容", encoding="utf-8")

        assert document_processor.load_document(docx_path) == "降级读取的内容"

    def test_pyproject_declares_docx2txt(self):
        """依赖声明必须包含 docx2txt：Docx2txtLoader 直接 import 该包"""
        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        assert "docx2txt = " in pyproject.read_text(encoding="utf-8")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
