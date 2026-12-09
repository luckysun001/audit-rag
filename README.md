# 银行审计 RAG 系统

面向银行审计领域的检索增强生成（RAG）系统。
信贷三查比对 · 合规检查 · 风险评估 · 报告生成

[![CI](https://github.com/luckysun001/audit-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/luckysun001/audit-rag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

> **状态：Beta (v2.0.0)** — 检索 → 上下文构建 → 生成的完整 RAG 链路已跑通，
> 向量存储支持 ChromaDB 持久化并可在无 API Key / 无依赖时自动降级到内存与 mock 向量。

---

## 已实现

### 检索与生成

- **RAG 查询引擎**（`core/rag_engine.py`）：`检索 → 构建上下文 → LLM 生成` 端到端链路，
  返回 `answer / sources / context / metadata / latency_ms` 完整结果对象
- **双模式生成**：配置 API Key 时调用 `ChatOpenAI`；未配置或依赖缺失时自动降级为 mock 回答
  （`is_mock_mode` 可查询，结果 `metadata.mock_mode` 会标记），**无需 Key 也能跑通示例**
- **自定义 Prompt 注入**：可传入审计专用模板，引擎会按模板 `input_variables` 自动过滤变量

### 向量存储（`core/vector_store.py`）

- **双后端**：ChromaDB 持久化（`./data/chroma`）优先，导入失败自动回退内存存储
- **Embedding 服务**：`OpenAIEmbeddings` 主路径 + 确定性哈希 mock 向量（128 维、归一化）兜底
- **两级缓存**：单条文本 `lru_cache(4096)`、批量文本结果缓存，避免重复调用计费接口
- 支持 `add_documents` / `similarity_search`（Chroma 带相似度分，内存按词频打分）/ `get_collection_stats`

### 文档处理（`core/document_processor.py`）

- **多格式加载**：纯文本与 JSON 直接读取，PDF 走 `PyPDFLoader`（依赖 `pypdf`），`.doc/.docx` 走 `Docx2txtLoader`（依赖 `docx2txt`，并非 `python-docx`）；
  无 `langchain_community` 时回退为文本读取
- **中文友好分块**：`RecursiveCharacterTextSplitter`，分隔符覆盖中英文句读；
  依赖缺失时有等价的简易切分回退（默认 chunk 1000 / overlap 200）
- **元数据与索引**：文件校验（存在性、类型、50MB 上限）、MIME 检测、内容哈希生成文档 ID、
  每个分块携带 `document_id/filename/chunk_index/document_type/business_line`
- **DocumentStore**：文档元数据以 `index.json` 落盘，支持 `add / get / list / remove`

### 审计能力

- **7 个专业 Prompt 模板**（`core/audit_prompts.py`）：贷款三查、信贷合同合规、监管政策匹配、
  反洗钱、财务报表真实性、信用风险评估、审计报告生成；可通过 `BankAuditPrompts.get_prompt()` 取用
- **四大核心服务**：信贷三查比对、合规检查、风险评估、报告生成
  （`credit_audit.py` / `compliance_audit.py` / `risk_management.py` / `audit_report.py`）
- **结构化结果解析**：正则提取 + 关键词匹配，输出违规分级与置信度评分

### 工程能力

- **配置中心**（`config/settings.py`）：dataclass + `.env` 自动加载（无 `python-dotenv` 时内置简易解析），
  覆盖 LLM / Embedding / 向量库 / 分块 / 检索 / 日志 / API 七组参数，单例 `get_settings()`
- **结构化日志**（`utils/logger.py`）：`StructuredFormatter`、`Timer`、`LoggingContext`、`RequestLogger`
- **FastAPI 入口**（`api/__init__.py`）：应用工厂 + CORS + 请求日志 + 统一异常处理，
  业务端点按域拆在 `api/routes/`（`schemas.py` 放请求/响应模型，`deps.py` 做依赖注入），
  依赖缺失时优雅降级为 mock 模式
- **真实主链路**：`POST /api/v1/query` 走「检索 → 上下文 → 生成」，
  `POST /api/v1/documents/upload` 走「落盘 → 解析分块 → 写入向量库」；
  两者共用 lifespan 注入的同一个 `RAGQueryEngine` / `VectorStoreService` 实例。
  响应里的 `mock_mode` 标明结果是否来自降级模式——mock 回答不是审计结论
- **启动预热**：lifespan 里预热分块器依赖（`langchain_text_splitters` 首次 import
  实测约 20 秒），代价是启动慢一点，换来第一个上传请求不再卡住

## RAG 评估（离线，无需 API Key）

内置零外部依赖的评估模块（`bank_audit_rag/eval/`），用启发式词重叠指标快速建立回归基线，适合在 CI / 无 Key 环境跑：

- `answer_relevance`：问题与回答的相关性
- `faithfulness`：回答能否被检索上下文支撑（越低越可能是编造）
- `context_recall` / `recall_at_k`：标准答案关键信息是否出现在上下文中
- `context_precision`：检索来源中与问题相关的比例

```bash
# 用内置银行审计样本跑评估
python examples/03_rag_evaluation_demo.py

# 用自定义样本（JSON: [{"id","question","ground_truth","sources"}]）
python examples/03_rag_evaluation_demo.py --samples my_samples.json
```

代码中也可直接调用：

```python
from bank_audit_rag import run_evaluation

report = run_evaluation()          # 内置样本
print(report.metrics)              # 各指标均值
print(report.to_json())            # 完整报告（含逐条明细）

# 端到端：注入查询函数（可接 RAGQueryEngine.query 或 mock 引擎）
report = run_evaluation(query_fn=engine.query)
```

> 说明：这些指标是轻量近似（中文字符 bigram 词重叠），用于回归检测；生产环境建议再用 RAGAS 等做 LLM 精评。

---

## 混合检索与重排序

在原有向量检索之外，新增零依赖的混合检索（BM25 + 向量 + RRF 融合 + 重排），与 `similarity_search` 并存、互不影响：

```python
from bank_audit_rag import VectorStoreService

store = VectorStoreService()
store.add_documents(docs, collection_name="audit")

# 混合检索：默认就走内置词项重排，向量端复用 EmbeddingService
results = store.hybrid_search("贷款三查", collection_name="audit", top_k=5)

# 换成自己的重排器（CrossEncoder / LLM 打分）
results = store.hybrid_search(
    "贷款三查", collection_name="audit", rerank_fn=lambda q, doc: score(doc, q)
)
```

底层构件 `BM25Index` / `rrf_fuse` / `hybrid_search` / `lexical_rerank` 也可单独使用。

**为什么默认要重排**：RRF 只看名次不看强度——查询词出现 1 次和 20 次对融合分的贡献一样，于是「沾一点边的长分块」和「整段讲这件事的短分块」在融合后排在一起。内置的 `lexical_rerank` 补三个名次看不到的信号：词项覆盖率（主权重）、查询整体是否原样出现（+0.5）、超长分块的对数长度惩罚（最多 −0.2）。它不含模型、不走网络，同一输入永远同一分数，因此可以在无 Key 环境里作为默认实现。

**两个容易踩的坑**（已修）：

- 无 API Key 时 EmbeddingService 会退化为 `sha256` 种子生成的 mock 向量，它与语义无关。把这种向量当成检索信号参与 RRF，等于往结果里掺随机噪声——因此退化状态下混合检索会跳过向量路，只用 BM25。
- Chroma 以文档 ID 为主键 upsert。早先 ID 是每批从 `doc_0` 起的固定下标，第二次上传会覆盖第一次的文档（表现为「上传成功但旧文档消失」）；现在每次上传用独立的 uuid 前缀，并且 Chroma 客户端按 `(持久化路径, 集合名)` 缓存复用，不再每个请求重开一次库。

检索行为由 `ATRAG_RETRIEVER_TYPE` / `ATRAG_RETRIEVER_ENABLE_RERANK` / `ATRAG_RETRIEVER_RERANK_TOP_N` / `ATRAG_RETRIEVER_SCORE_THRESHOLD` 控制，详见下方环境变量表。

---

## 未实现（TODO）

- OCR：扫描件 / 图片型 PDF 的文字识别
- 知识库增量更新：文档删除后向量库中对应向量的清理与索引重建
- API 层扩充：认证鉴权、限流中间件（审计业务端点已在 `api/routes/` 实现，但缺少鉴权与限流）
- 流式输出：`QueryRequest.stream` 为预留字段，传 `true` 会返回 400；`use_cache` / `chat_history` 同样未接线
- 神经重排：内置 `lexical_rerank` 是词项级的，跨语言 / 同义改写场景需要接 CrossEncoder 或 LLM 打分（`rerank_fn` 注入点已就绪）
- Redis 缓存接入（依赖已声明，代码未使用）
- 审计规则库：监管规则 YAML（条款、阈值、处罚依据）
- 其他向量库后端（Milvus 等，`settings` 已预留 host/port 但未接线）
- 前端界面：Streamlit 审计工作台

- 测试覆盖：`tests/` 下 17 个测试模块、142 项用例（settings / logger / vector_store / rag_engine / audit_prompts / audit_report / document_processor / hybrid_retrieval / rerank / eval / 四大审计服务 / API），RAG 引擎与四大服务均通过 `FakeRAGEngine` 注入实现免 Key 确定性测试

---

## 项目结构

```text
audit-rag/
├── pyproject.toml              # Poetry 依赖配置
├── .env.example                # 环境变量示例
├── docker-compose.yml          # Docker Compose 编排
├── Makefile                    # 常用命令
├── start.sh                    # 启动脚本
│
├── bank_audit_rag/             # 核心代码
│   ├── config/
│   │   └── settings.py         # 配置中心（dataclass + dotenv）
│   ├── core/
│   │   ├── rag_engine.py       # RAG 查询引擎（检索 → 上下文 → 生成）
│   │   ├── vector_store.py     # Embedding 服务 + Chroma/内存双后端
│   │   ├── document_processor.py # 文档加载、分块、DocumentStore 索引
│   │   ├── audit_prompts.py    # 7 个银行审计 Prompt 模板
│   │   ├── credit_audit.py     # 信贷三查比对
│   │   ├── compliance_audit.py # 合规检查
│   │   ├── risk_management.py  # 风险评估
│   │   └── audit_report.py     # 报告生成
│   ├── api/
│   │   ├── __init__.py         # 应用工厂（lifespan / CORS / 中间件 / 路由装配）
│   │   ├── schemas.py          # 请求 / 响应模型
│   │   ├── deps.py             # 依赖注入（从 app.state 取服务实例）
│   │   ├── main.py             # 启动入口（转出口，与 api:app 是同一对象）
│   │   └── routes/             # 按业务域拆分的路由
│   │       ├── system.py       # /health、/api/v1/stats
│   │       ├── credit.py       # 贷款三查、合同合规
│   │       ├── compliance.py   # 监管合规、反洗钱
│   │       ├── risk.py         # 信用风险评估
│   │       ├── report.py       # 报告生成 / Markdown 导出
│   │       ├── documents.py    # 文档上传（落盘 + 解析 + 入库）
│   │       └── query.py        # 通用 RAG 查询
│   └── utils/
│       └── logger.py           # 结构化日志工具
│
├── docker/                     # Docker 配置
├── examples/
│   ├── 01_credit_audit_demo.py
│   └── 02_compliance_and_risk_demo.py
└── tests/
    ├── __init__.py
    ├── conftest.py                 # FakeRAGEngine / isolated_app 等测试夹具
    ├── test_api.py                 # 端点冒烟（TestClient）
    ├── test_api_pipeline.py        # 主链路：上传 → 入库 → 检索 → 回答
    ├── test_settings.py            # 配置中心单例与类型转换
    ├── test_logger.py              # 结构化日志工具
    ├── test_vector_store.py        # Embedding 服务与内存向量库
    ├── test_rag_engine.py          # RAG 查询引擎（mock 模式）
    ├── test_audit_prompts.py       # 7 个审计 Prompt 模板
    ├── test_credit_audit.py        # 信贷三查 / 合同合规
    ├── test_compliance_audit.py    # 监管合规 / 反洗钱
    ├── test_risk_management.py     # 信用风险评估
    ├── test_audit_report.py        # 审计报告生成与导出
    └── test_document_processor.py  # 文档处理（原有）
```

---

## 快速开始

```bash
cd 03-banking-audit-suite/audit-rag
poetry install          # 按 poetry.lock 安装（如需重新解析用 poetry lock）
cp .env.example .env    # 可选：填入 OPENAI_API_KEY 切换到真实 LLM
python examples/01_credit_audit_demo.py
```

不配置 API Key 也可以直接运行示例：引擎会输出 mock 回答，便于先跑通链路再接真实模型。

### 跑通「上传 → 检索」链路

```bash
uvicorn bank_audit_rag.api:app --port 8080

# 上传（支持 txt/md/csv/json/html/pdf/doc/docx）
curl -s -F "file=@制度.txt" -F "document_type=监管制度" -F "collection_name=audit" \
  http://localhost:8080/api/v1/documents/upload
# -> {"success":true,"document_id":"doc_...","chunk_count":3,...}

# 查询同一集合
curl -s -H "Content-Type: application/json" \
  -d '{"question":"授信额度上限","collection_name":"audit","k":3}' \
  http://localhost:8080/api/v1/query
```

响应中的 `mock_mode: true` 表示当前是降级回答（未配 Key），不能当作审计结论；
`sources` 里每条都带 `metadata.filename` 与分块信息，便于回溯到原始文档。

> **依赖锁定**：本项目是带 API 与 Docker 镜像的应用型项目，因此**提交 `poetry.lock`**
> （库项目才应忽略它）。lock 由 Poetry 2.x 生成（`lock-version 2.1`），
> 若改动 `pyproject.toml` 的依赖约束，请一并执行 `poetry lock` 并提交新的 lock，
> 否则 CI 与镜像构建会报 lock 与 pyproject 不一致。

常用环境变量（前缀 `ATRAG_`）：

| 变量 | 说明 | 默认值 |
|---|---|---|
| `ATRAG_OPENAI_API_KEY` | LLM / Embedding 的 API Key（留空则 mock） | 空 |
| `ATRAG_OPENAI_BASE_URL` | 兼容 OpenAI 协议的中转地址 | 空 |
| `ATRAG_LLM_MODEL` | 生成模型 | `gpt-4` |
| `ATRAG_EMBEDDING_MODEL` | Embedding 模型 | `text-embedding-ada-002` |
| `ATRAG_DOCUMENT_CHUNK_SIZE` | 分块大小 | `1000` |
| `ATRAG_RETRIEVER_TYPE` | 检索策略：`hybrid`（BM25+向量+RRF+重排）或 `vector`（纯向量） | `hybrid` |
| `ATRAG_RETRIEVER_TOP_K` | 检索返回条数 | `5` |
| `ATRAG_RETRIEVER_ENABLE_RERANK` | 是否启用重排（未注入自定义 `rerank_fn` 时用内置词项重排） | `true` |
| `ATRAG_RETRIEVER_RERANK_TOP_N` | 重排后保留条数上限（调用方显式传 `top_k` 时不生效） | `3` |
| `ATRAG_RETRIEVER_SCORE_THRESHOLD` | 重排分下限，低于该值的分块被丢弃；`0` 表示不过滤 | `0.0` |
| `ATRAG_UPLOAD_DIR` | 上传文件落盘目录（每个上传单独子目录） | `./data/uploads` |

---

## 🔗 相关项目

本仓库解决「审计知识怎么被准确检索和引用」。

如果你关心「**多个 Agent 如何分工协作跑完一整套审计流程**」，推荐作者的另一个开源项目：

> ### 🤖 [银行审计多智能体平台（bank-audit-agents）](https://github.com/luckysun001/bank-audit-agents)
> 5 个角色 Agent + 编排器 + 三种审计流水线，同样支持真实 LLM 与 mock 双模式。

| | 本仓库（audit-rag） | bank-audit-agents |
|---|---|---|
| **核心问题** | 审计知识检索与引用 | 审计任务的多角色协同 |
| **关键组件** | 向量库、Embedding、RAG 引擎 | BaseAgent、Orchestrator、流水线 |
| **典型用法** | 提问 → 检索法规/合同 → 生成结论 | 拆解审计项目 → 分派 Agent → 汇总报告 |

想系统学习背后的原理，另见 [AI-Learning-Playground](https://github.com/luckysun001/AI-Learning-Playground)。

---

## 技术栈

- Python 3.11+（3.10 已 EOL，且 chromadb 依赖的 onnxruntime 自 1.24.4 起不再发布 cp310 轮子）
- LangChain（Prompt 模板、文本切分、Embedding 接口）
- ChromaDB（向量持久化，失败回退内存）
- FastAPI（API 框架）
- Pydantic / dataclass（配置与数据模型）

---

## 🧪 测试与持续集成 (CI)

仓库已补齐 `tests/` 下的 17 个测试模块、共 142 项用例（settings / logger / vector_store / rag_engine / audit_prompts / audit_report / document_processor / hybrid_retrieval / rerank / eval / 四大审计服务 / API），RAG 引擎与四大服务均通过 `FakeRAGEngine` 注入实现免 Key 确定性测试，整体行覆盖率约 86%。

所有改动都经过 GitHub Actions 自动验证（`.github/workflows/ci.yml`）：

- **触发条件**：`push` 与 `pull_request` 均覆盖 `main` 与 `dev` 分支
- **运行环境**：Ubuntu，Python 3.11 / 3.12 双版本矩阵（`fail-fast: false`）
- **验证内容**：`poetry install --with dev` 后运行 `poetry run pytest`

本地复现 CI 的等价命令：

```bash
poetry install --with dev
poetry run pytest -v
```

> **依赖可复现性**：本项目提交 `poetry.lock`，CI 与本地均按 lock 安装；改动依赖约束后请一并 `poetry lock` 并提交，详见上方『快速开始』的依赖锁定说明。

---

## 许可证

MIT
