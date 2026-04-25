"""
PDF 问答助手 · v3
持久化多文档知识库 + 全局检索排序 + 可选 SiliconFlow rerank + OCR fallback

【架构说明】
- 知识库目录：knowledge_base/（启动时自动创建）
  ├── source_pdfs/     原始 PDF 存放处，往里扔文件即可扩充知识库
  ├── indexes/         FAISS 向量索引，按 MD5 hash 分目录存储
  ├── manifest.json    注册表：记录所有 PDF 的 hash、路径、页数、块数等
  ├── sessions/        会话历史，每次启动生成一个独立 JSONL 文件
  └── cache/ocr/       OCR 结果缓存（按 pdf_hash/page_num.txt 存储，避免重复识别）
- Embedding：BAAI/bge-m3 本地运行，首次从 hf-mirror.com 下载（约570MB，仅一次）
- 检索：各索引分别取带分数候选 → 全局按分数降序排序 → 可选 rerank → top N 送 LLM
- rerank：SiliconFlow BAAI/bge-reranker-v2-m3（配置 key 后自动启用，否则跳过）
- LLM：openai SDK + 自定义 base_url，兼容所有 OpenAI 格式 Provider
- 会话：每次启动生成独立 sessions/<timestamp>.jsonl，LLM 只看最近20条
"""

# =============================================================================
# 【必须最先执行】HuggingFace 国内镜像源
# =============================================================================
import os
os.environ["HF_ENDPOINT"]         = "https://hf-mirror.com"
os.environ["HUGGINGFACE_HUB_URL"] = "https://hf-mirror.com"

import io
import json
import shutil
import hashlib
import requests
from datetime import datetime
from pathlib import Path

import logging
import re

import streamlit as st
import pdfplumber
from openai import OpenAI, APIStatusError, APIConnectionError

# OCR 缓存目录（在 init_kb_dirs 之后可用）
# 目录路径在模块级先声明，实际创建由 init_kb_dirs() 负责
_OCR_CACHE_DIR: "Path | None" = None

# ── pdfminer / pdfplumber 非致命警告降噪 ──────────────────────────────────────
# ToUnicode map、non-stroke color 等警告是 PDF 本身格式问题，不影响主流程，
# 但会污染终端输出。统一降至 ERROR 级别，仅在真正崩溃时才显示。
for _noisy_logger in [
    "pdfminer",
    "pdfminer.pdffont",
    "pdfminer.pdfpage",
    "pdfminer.converter",
    "pdfminer.cmapdb",
    "pdfminer.pdfdocument",
    # pypdf 在读取结构异常 PDF 时会大量输出 startxref / EOF marker 警告
    "pypdf",
    "pypdf.generic",
    "pypdf._reader",
]:
    logging.getLogger(_noisy_logger).setLevel(logging.ERROR)


# =============================================================================
# 目录 & 文件路径
# =============================================================================
KB_DIR        = Path("knowledge_base")
SOURCE_DIR    = KB_DIR / "source_pdfs"
INDEX_DIR     = KB_DIR / "indexes"
SESSION_DIR   = KB_DIR / "sessions"
CACHE_DIR     = KB_DIR / "cache"
MANIFEST_FILE       = KB_DIR / "manifest.json"
FAILED_IMPORTS_FILE = KB_DIR / "failed_imports.json"

# 索引结构化元数据版本号。
# v0（无此字段）= 旧版索引，不含 section_role / noise_flags / noise_ratio；
# v1（当前）= 新版索引，chunk 入库时已标注结构化元数据，支持 metadata-based 重排。
# 每次 chunk 元数据 schema 有不兼容升级时递增此常量。
INDEX_SCHEMA_VERSION: int = 1

# rerank 最近一次异常原因（供调用处读取 UI 提示，空字符串表示无异常）
_last_rerank_exc: str = ""

def init_kb_dirs():
    """创建知识库目录结构（幂等）。"""
    global _OCR_CACHE_DIR
    ocr_cache = CACHE_DIR / "ocr"
    for d in [SOURCE_DIR, INDEX_DIR, SESSION_DIR, CACHE_DIR, ocr_cache]:
        d.mkdir(parents=True, exist_ok=True)
    if not MANIFEST_FILE.exists():
        MANIFEST_FILE.write_text("{}", encoding="utf-8")
    _OCR_CACHE_DIR = ocr_cache

init_kb_dirs()


# =============================================================================
# Provider 配置表
# =============================================================================
# 说明：只保留当前已实际持有 API key 的 Provider。
# 无 key 的 Provider（智谱、腾讯混元）已从配置移除，避免界面噪音。
# 代码层 get_available_providers() 仍会过滤无 key 项，此处保持配置与实际一致。
# =============================================================================
# 模型说明字典：在 UI 中展示每个模型的简短特征描述
MODEL_NOTES: dict[str, str] = {
    # ModelScope
    "ZhipuAI/GLM-5":              "⭐ 默认推荐 · 综合表现稳定 · 适合文档问答",
    "deepseek-ai/DeepSeek-V3.2":  "🔵 稳定备选 · 通用问答均衡",
    "Qwen/QwQ-32B-Preview":       "🧠 推理增强 · 适合复杂分析，速度较慢",
    # OpenRouter
    "qwen/qwen3.6-plus:free":     "⭐ 质量优秀 · 1M 上下文 · 优先备选",
    "z-ai/glm-4.5-air:free":      "🔵 中文友好 · 稳定备选",
    "openrouter/auto":             "🔀 自动路由 · 偶发不稳定 · 仅用于测试",
    # Groq
    "openai/gpt-oss-120b":        "⚠️ 结构化能力强，但输出稳定性一般 · 长回答可能截断 · 不建议作为默认",
    "qwen/qwen3-32b":             "⚡ 速度快 · 中英双语均衡 · 备选推荐",
    # Ollama Cloud
    "deepseek-v3.2:cloud":        "⭐ DeepSeek V3.2 云端版 · 综合均衡 · 推荐首选",
    "gemma4:31b-cloud":           "🟢 Google Gemma4 31B · 轻量高效 · 稳定备选",
    "qwen3.5:397b-cloud":         "⚠️ Qwen3.5 397B 云端版 · 实验性 · 稳定性一般 · 可能触发 fallback · 速度偏慢",
    # 智谱 AI
    "glm-4.7-flash":              "⚠️ 实验性 · 当前接口仅返回推理过程，无法稳定生成最终答案 · 建议改用魔塔模型",
    "glm-4.6v-flash":             "⚠️ 实验性 · 同上，当前接口不稳定 · 建议改用魔塔模型",
}

CORE_PROVIDERS = {
    "🔵 魔塔社区 (每日2000次)": {
        "base_url":     "https://api-inference.modelscope.cn/v1",
        "key_name":     "MODELSCOPE_API_KEY",
        # ZhipuAI/GLM-5 实测最稳，设为默认主力。
        # DeepSeek-V3.2 通用均衡备选；QwQ-32B 适合需要复杂推理的场景。
        "models":       [
            "ZhipuAI/GLM-5",
            "deepseek-ai/DeepSeek-V3.2",
            "Qwen/QwQ-32B-Preview",
        ],
        "default":      "ZhipuAI/GLM-5",
        "note":         "每日2000次 · 单模型200-400次 · 每日0点自动重置 · 需绑定阿里云账号",
        "register_url": "https://modelscope.cn/my/myaccesstoken",
    },
}

OPTIONAL_PROVIDERS = {
    "🌐 OpenRouter (需代理)": {
        "base_url":     "https://openrouter.ai/api/v1",
        "key_name":     "OPENROUTER_API_KEY",
        # 排序：质量最优在前，实验性在后。
        # qwen3.6-plus:free 实测质量强，设为默认；openrouter/auto 不稳定放最后。
        "models":       [
            "qwen/qwen3.6-plus:free",
            "z-ai/glm-4.5-air:free",
            "openrouter/auto",
        ],
        "default":      "qwen/qwen3.6-plus:free",
        "note":         "免费模型 · ⚠️ 中国大陆需科学上网 · auto 模式可能偶发不稳定",
        "register_url": "https://openrouter.ai/",
    },
    "⚡ Groq (需代理)": {
        "base_url":     "https://api.groq.com/openai/v1",
        "key_name":     "GROQ_API_KEY",
        # qwen3-32b 实测稳定性优于 gpt-oss-120b，改为默认；oss-120b 保留为备选
        "models":       ["qwen/qwen3-32b", "openai/gpt-oss-120b"],
        "default":      "qwen/qwen3-32b",
        "note":         "免费额度宽裕 · 速度极快 · ⚠️ 中国大陆需科学上网",
        "register_url": "https://console.groq.com/",
    },
    "🦙 Ollama Cloud (需代理)": {
        # Ollama Cloud 提供 OpenAI 兼容接口，使用 OLLAMA_API_KEY 鉴权。
        # 模型名称格式为 "<name>:cloud"，官方文档：https://ollama.com/blog/ollama-cloud
        # glm-5:cloud 已移除：输出偏短且不稳定，魔塔 ZhipuAI/GLM-5 是更好替代。
        "base_url":     "https://ollama.com/v1",
        "key_name":     "OLLAMA_API_KEY",
        "models":       [
            "deepseek-v3.2:cloud",
            "gemma4:31b-cloud",
            "qwen3.5:397b-cloud",   # 实验性，保留供测试
        ],
        "default":      "deepseek-v3.2:cloud",
        "note":         "Ollama 云端模型 · OpenAI 兼容接口 · ⚠️ 中国大陆网络访问待确认",
        "register_url": "https://ollama.com",
    },
    "🟣 智谱 AI (大陆直连)": {
        # 智谱 AI 提供 OpenAI 兼容接口，glm-4.7-flash 等 Flash 系列当前免费。
        # 注册地址：https://open.bigmodel.cn/
        "base_url":     "https://open.bigmodel.cn/api/paas/v4/",
        "key_name":     "ZHIPU_API_KEY",
        "models":       [
            "glm-4.7-flash",
            "glm-4.6v-flash",
        ],
        "default":      "glm-4.7-flash",
        "note":         "智谱 AI Flash 系列 · 免费 · 大陆直连 · 中文友好",
        "register_url": "https://open.bigmodel.cn/",
    },
}


# =============================================================================
# 工具：secrets / API key 读取
# =============================================================================
def get_secret(key: str) -> str:
    try:
        return st.secrets[key]
    except Exception:
        return os.environ.get(key, "")

def get_available_providers() -> dict:
    available = {}
    for name, cfg in CORE_PROVIDERS.items():
        if get_secret(cfg["key_name"]):
            available[name] = cfg
    for name, cfg in OPTIONAL_PROVIDERS.items():
        if get_secret(cfg["key_name"]):
            available[name] = cfg
    return available


# =============================================================================
# Manifest（注册表）管理
# =============================================================================
def load_manifest() -> dict:
    """读取 manifest.json，返回 {hash: {...}} 字典。"""
    try:
        return json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}

def save_manifest(manifest: dict):
    """写回 manifest.json。"""
    MANIFEST_FILE.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

def manifest_add(manifest: dict, pdf_hash: str, filename: str,
                 rel_path: str, pages: int, chunks: int,
                 quality: dict | None = None):
    """往注册表里添加或更新一条记录。quality 为 extract_text_pages/extract_md_content 返回的 quality_info。"""
    _is_md = quality.get("file_type") == "md" if quality else False
    entry: dict = {
        "filename":            filename,
        "path":                rel_path,
        "hash":                pdf_hash,
        "pages":               pages,
        "chunks":              chunks,
        "indexed_at":          datetime.now().isoformat(timespec="seconds"),
        "file_type":           "md" if _is_md else "pdf",
        "index_schema_version": INDEX_SCHEMA_VERSION,   # 结构化元数据版本标记
    }
    if quality:
        entry["extracted_pages"] = quality.get("extracted_pages", pages)
        entry["engine_stats"]    = quality.get("engine_stats", {})
        if _is_md:
            # Markdown 专用字段：用语义更准确的"段"术语，避免与 PDF"页"混淆
            entry["raw_sections"]   = quality.get("total_pages", pages)    # 原始切割段数
            entry["valid_sections"] = quality.get("extracted_pages", pages) # 有效段数
        # 质量提示：同时存储短摘要（sidebar 快速显示）和完整文本（可展开查看）
        w = quality.get("warning") or ""
        # quality_note：60字短摘要（纯文本，去掉Markdown符号以避免caption格式混乱）
        _w_plain = re.sub(r'\*\*|`|\n', ' ', w).strip()
        entry["quality_note"]         = _w_plain[:60] + ("…" if len(_w_plain) > 60 else "") if _w_plain else ""
        # quality_warning_full：完整原文（含Markdown，供st.warning/expander展示）
        entry["quality_warning_full"] = w
    manifest[pdf_hash] = entry


# =============================================================================
# 失败导入记录（failed_imports.json，独立于 manifest）
# =============================================================================
def load_failed_imports() -> dict:
    """读取 failed_imports.json → {filename: {filename, last_attempt, summary}}。"""
    try:
        return json.loads(FAILED_IMPORTS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}

def save_failed_imports(data: dict):
    FAILED_IMPORTS_FILE.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )

def record_failed_import(filename: str, summary: str):
    """记录或更新一条失败记录。"""
    data = load_failed_imports()
    data[filename] = {
        "filename":     filename,
        "last_attempt": datetime.now().isoformat(timespec="seconds"),
        "status":       "failed",
        "summary":      summary,
    }
    save_failed_imports(data)

def clear_failed_import(filename: str):
    """成功导入后清除该文件的失败记录（如有）。"""
    data = load_failed_imports()
    if filename in data:
        data.pop(filename)
        save_failed_imports(data)


# =============================================================================
# 工具：PDF hash
# =============================================================================
def hash_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()[:12]

def hash_path(path: Path) -> str:
    return hash_bytes(path.read_bytes())


# =============================================================================
# Embedding 模型（进程级缓存，只加载一次）
# =============================================================================
# 记录当前 embedding 模型的来源，供侧边栏显示
_EMB_INFO: dict = {"source": "unknown", "label": "未知"}


# =============================================================================
# Embedding 级联回退：错误分类 / provider 工厂列表 / 带 fallback 的 FAISS 构建
# =============================================================================

def _classify_emb_error(e: Exception) -> str:
    """
    将 embedding API 错误分为 4 类，决定后续处理策略：
      'rate_limit'  → 403 / 429 / RPM / quota / permission → 直接切下一路
      'batch_limit' → 413 / batch size / maximum allowed   → 先降批重试，再切下一路
      'network'     → timeout / connect                    → 重试一次，再切下一路
      'unknown'     → 其他                                  → 直接切下一路
    """
    msg  = str(e).lower()
    code = getattr(e, "status_code", None) or getattr(e, "code", None)
    if (code == 403 or "403" in msg
            or "permission" in msg or "rpm" in msg
            or "rate limit" in msg or "quota" in msg
            or "identity verification" in msg):
        return "rate_limit"
    if code == 429 or "429" in msg:
        return "rate_limit"
    if (code == 413 or "413" in msg
            or "batch size" in msg or "maximum allowed" in msg):
        return "batch_limit"
    if ("timeout" in msg or "connect" in msg
            or "504" in msg or "gateway" in msg or "timed out" in msg):
        return "network"
    return "unknown"


def _get_sf_key() -> str:
    """读取 SiliconFlow API key（secrets.toml 或环境变量）。"""
    key = os.environ.get("SILICONFLOW_API_KEY", "")
    if not key:
        try:
            key = st.secrets.get("SILICONFLOW_API_KEY", "")
        except Exception:
            pass
    return key or ""


def _make_embedding_providers() -> list:
    """
    按优先级返回 embedding provider 工厂函数列表：
      [(label_str, factory_fn), ...]
    factory_fn() 调用后返回已验证的 embedding 对象，失败则抛异常。
    四路均提供 BAAI/bge-m3 模型，向量空间兼容，可安全切换。

    优先级：
    1. 硅基流动 API     — 免费，大陆直连，batch=32
    2. HuggingFace API  — 需 HF_TOKEN，冷启动可能慢
    3. 本地 Ollama      — 需本地运行 ollama + bge-m3 模型
    4. HF 本地下载      — 首次约 570MB，无需网络
    """
    providers = []

    # ── 1. 硅基流动 API ───────────────────────────────────────────
    _sf_key = _get_sf_key()
    if _sf_key:
        def _make_sf(_key=_sf_key):
            from langchain_openai import OpenAIEmbeddings
            emb = OpenAIEmbeddings(
                model="BAAI/bge-m3",
                openai_api_key=_key,
                openai_api_base="https://api.siliconflow.cn/v1",
                chunk_size=32,   # SiliconFlow batch 上限 64，保守取 32
            )
            emb.embed_query("测试")
            return emb
        providers.append(("🔷 硅基流动·bge-m3", _make_sf))

    # ── 2. HuggingFace Inference API ──────────────────────────────
    # HuggingFaceEndpointEmbeddings：远程推理，免费层模型可能有冷启动延迟。
    # 冷启动重试：504/GATEWAY 时等待 35s 后重试一次（源自 finance_app_cloud.py 实践）。
    _hf_token = os.environ.get("HF_TOKEN", "")
    if not _hf_token:
        try:
            _hf_token = st.secrets.get("HF_TOKEN", "")
        except Exception:
            pass
    if _hf_token:
        def _make_hf_api(_tok=_hf_token):
            from langchain_huggingface import HuggingFaceEndpointEmbeddings
            emb = HuggingFaceEndpointEmbeddings(
                model="BAAI/bge-m3",
                huggingfacehub_api_token=_tok,
            )
            _last_err = None
            for _attempt in range(2):
                try:
                    emb.embed_query("测试")
                    return emb
                except Exception as _e:
                    _last_err = _e
                    _is_cold = any(k in str(_e).upper()
                                   for k in ("504", "GATEWAY", "TIMEOUT", "TIMED OUT"))
                    if _attempt == 0 and _is_cold:
                        import time
                        logging.info("[HF-API] 冷启动，等待 35s 后重试…")
                        time.sleep(35)
                    else:
                        break
            raise _last_err
        providers.append(("🤗 HuggingFace API·bge-m3", _make_hf_api))

    # ── 3. 本地 Ollama ────────────────────────────────────────────
    def _make_ollama():
        resp = requests.get("http://localhost:11434/api/tags", timeout=3)
        if resp.status_code != 200:
            raise RuntimeError("Ollama 未运行")
        _models = [m.get("name", "") for m in resp.json().get("models", [])]
        if not any("bge-m3" in m for m in _models):
            raise RuntimeError("Ollama 中未找到 bge-m3 模型")
        try:
            from langchain_ollama import OllamaEmbeddings
        except ImportError:
            from langchain_community.embeddings import OllamaEmbeddings
        emb = OllamaEmbeddings(model="bge-m3:latest", base_url="http://localhost:11434")
        emb.embed_query("测试")
        return emb
    providers.append(("🦙 本地Ollama·bge-m3", _make_ollama))

    # ── 4. HF 本地下载 ─────────────────────────────────────────────
    def _make_hf():
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name="BAAI/bge-m3",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    providers.append(("🌐 HF本地·bge-m3", _make_hf))

    return providers


def _build_faiss_with_fallback(docs: list, log_fn=None) -> tuple:
    """
    用级联 embedding provider 构建 FAISS 索引。

    返回 (vectorstore, label_used) 或 (None, None)（全部失败时）。

    错误处理策略：
    - batch_limit (413)：对同一 provider 降批到 chunk_size=16 重试；仍失败则切下一路
    - rate_limit (403/429)：直接切下一路
    - network：重试一次；仍失败切下一路
    - unknown：直接切下一路
    """
    from langchain_community.vectorstores import FAISS

    for label, make_emb in _make_embedding_providers():
        if log_fn:
            log_fn(f"⏳ 尝试 {label} 进行向量化…")

        # ── 初始化 provider ─────────────────────────────────────
        try:
            emb = make_emb()
        except Exception as init_e:
            if log_fn:
                log_fn(f"⚠️ {label} 初始化失败：{str(init_e)[:120]}，跳过")
            continue

        # ── 执行向量化（带错误分级重试）────────────────────────
        def _try_build(emb_obj):
            return FAISS.from_documents(docs, emb_obj)

        try:
            vs = _try_build(emb)
            if log_fn:
                log_fn(f"✅ 向量化成功（{label}）")
            return vs, label

        except Exception as e:
            err_type = _classify_emb_error(e)
            if log_fn:
                log_fn(f"⚠️ {label} 向量化失败（{err_type}）：{str(e)[:120]}")

            if err_type == "batch_limit":
                # 降批重试：构造 chunk_size=16 的同类 provider
                if log_fn:
                    log_fn(f"⏳ {label} 降批重试（chunk_size=16）…")
                try:
                    from langchain_openai import OpenAIEmbeddings as _OAI
                    if isinstance(emb, _OAI):
                        emb2 = _OAI(
                            model=emb.model,
                            openai_api_key=emb.openai_api_key,
                            openai_api_base=getattr(emb, "openai_api_base", None),
                            chunk_size=16,
                        )
                        vs = _try_build(emb2)
                        if log_fn:
                            log_fn(f"✅ {label} 降批重试成功")
                        return vs, label
                except Exception as retry_e:
                    if log_fn:
                        log_fn(f"⚠️ {label} 降批重试失败：{str(retry_e)[:80]}，切下一路")

            elif err_type == "network":
                # 网络问题重试一次
                if log_fn:
                    log_fn(f"⏳ {label} 网络重试…")
                try:
                    vs = _try_build(emb)
                    if log_fn:
                        log_fn(f"✅ {label} 网络重试成功")
                    return vs, label
                except Exception:
                    if log_fn:
                        log_fn(f"⚠️ {label} 网络重试失败，切下一路")
            else:
                # rate_limit / unknown → 直接切下一路
                if log_fn:
                    log_fn(f"⚠️ {label} 不可用（{err_type}），自动切换下一路")

    return None, None  # 全部 provider 失败


@st.cache_resource(show_spinner="⏳ 加载 bge-m3 嵌入模型…")
def load_embedding_model():
    """
    用于查询阶段（retrieval）的 embedding 模型，进程级缓存。
    按优先级选第一个可用 provider：SiliconFlow → 本地 Ollama → HF 镜像。
    注意：此函数仅在查询时使用；索引构建走 _build_faiss_with_fallback()，
    具备运行时级联回退能力，不受此缓存限制。
    """
    global _EMB_INFO
    for label, make_emb in _make_embedding_providers():
        try:
            emb = make_emb()
            # 映射标签 → _EMB_INFO（供侧边栏显示）
            if "硅基" in label:
                _EMB_INFO = {"source": "siliconflow", "label": "🔷 硅基流动 · BAAI/bge-m3"}
            elif "Ollama" in label:
                _EMB_INFO = {"source": "local_ollama", "label": "🦙 本地 Ollama · bge-m3:latest"}
            else:
                _EMB_INFO = {"source": "hf_mirror",
                             "label": "🌐 HF镜像 · BAAI/bge-m3（首次需下载约 570MB）"}
            return emb
        except Exception:
            continue
    # 最终回退：HF 镜像（make_emb 不会抛异常）
    from langchain_huggingface import HuggingFaceEmbeddings
    emb = HuggingFaceEmbeddings(
        model_name="BAAI/bge-m3",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    _EMB_INFO = {"source": "hf_mirror",
                 "label": "🌐 HF镜像 · BAAI/bge-m3（首次需下载约 570MB）"}
    return emb


@st.cache_resource(show_spinner=False)
def _get_emb_label() -> str:
    """
    返回查询阶段使用的 embedding 来源标签，进程级缓存（跨 rerun 不重置）。
    用类型检查而非 _EMB_INFO，避免模块级 dict 被 rerun 重置导致显示"未知"。
    """
    emb = load_embedding_model()
    try:
        from langchain_openai import OpenAIEmbeddings as _OAI
        if isinstance(emb, _OAI):
            base = (getattr(emb, "openai_api_base", "")
                    or getattr(emb, "base_url", "") or "")
            if "siliconflow" in str(base).lower():
                return "🔷 硅基流动 · BAAI/bge-m3"
    except ImportError:
        pass
    try:
        from langchain_huggingface import HuggingFaceEndpointEmbeddings as _HFEndpoint
        if isinstance(emb, _HFEndpoint):
            return "🤗 HuggingFace API · BAAI/bge-m3"
    except ImportError:
        pass
    try:
        from langchain_ollama import OllamaEmbeddings as _OllamaNew
        if isinstance(emb, _OllamaNew):
            return "🦙 本地 Ollama · bge-m3:latest"
    except ImportError:
        pass
    try:
        from langchain_community.embeddings import OllamaEmbeddings as _OllamaLegacy
        if isinstance(emb, _OllamaLegacy):
            return "🦙 本地 Ollama · bge-m3:latest"
    except ImportError:
        pass
    return "🌐 HF镜像 · BAAI/bge-m3（首次需下载约 570MB）"


# =============================================================================
# OCR 支持（RapidOCR fallback，仅对文字不足的页面触发）
# =============================================================================

@st.cache_resource(show_spinner=False)
def _load_ocr_engine():
    """
    加载 RapidOCR 引擎（进程级缓存，只加载一次）。
    - rapidocr-onnxruntime: pip install rapidocr-onnxruntime
    - 约 30MB，Windows/Linux/macOS 均可用，CPU 运行，中英双语识别
    若未安装，返回 None（OCR 功能静默降级，不影响文本 PDF 使用）。
    """
    try:
        from rapidocr_onnxruntime import RapidOCR
        engine = RapidOCR()
        return engine
    except ImportError:
        return None


def _ocr_page_image(page_img, pdf_hash: str, page_num: int) -> str:
    """
    对单页图像执行 OCR，优先从缓存读取结果。
    page_img: PIL Image 对象（由 pdfplumber page.to_image().original 获得）
    返回识别文字字符串，失败返回空字符串。
    """
    # ── 先查缓存 ──────────────────────────────────────────────────────
    if _OCR_CACHE_DIR is not None:
        cache_file = _OCR_CACHE_DIR / pdf_hash / f"page_{page_num:04d}.txt"
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        if cache_file.exists():
            return cache_file.read_text(encoding="utf-8")

    # ── OCR ───────────────────────────────────────────────────────────
    ocr = _load_ocr_engine()
    if ocr is None:
        return ""
    try:
        import numpy as np
        img_arr = np.array(page_img.convert("RGB"))
        result, _ = ocr(img_arr)
        if not result:
            return ""
        text = "\n".join(line[1] for line in result if line and len(line) > 1)
    except Exception:
        text = ""

    # ── 写缓存 ──────────────────────────────────────────────────────
    if _OCR_CACHE_DIR is not None and text:
        cache_file.write_text(text, encoding="utf-8")
    return text


# =============================================================================
# PDF 解析（四级 fallback：pdfplumber → PyMuPDF → pypdf → OCR）
# =============================================================================

def _extract_page_with_pymupdf(pdf_path: Path) -> tuple[list[str], str]:
    """
    用 PyMuPDF (fitz) 按页提取文字。
    返回 (texts, error_str)：
      - texts：各页文字列表（空页为空字符串）
      - error_str：空字符串=成功；"未安装"=库不可用；其他=文档级异常信息
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return [], "未安装"
    try:
        texts = []
        with fitz.open(str(pdf_path)) as doc:
            for page in doc:
                try:
                    texts.append(page.get_text("text") or "")
                except Exception:
                    texts.append("")
        return texts, ""
    except Exception as e:
        return [], f"文档打开失败：{type(e).__name__}: {str(e)[:120]}"


def _extract_page_with_pypdf(pdf_path: Path) -> tuple[list[str], str]:
    """
    用 pypdf 按页提取文字。
    返回 (texts, error_str)：
      - texts：各页文字列表（空页为空字符串）
      - error_str：空字符串=成功；"未安装"=库不可用；其他=文档级异常信息
    """
    try:
        from pypdf import PdfReader
    except ImportError:
        return [], "未安装"
    try:
        reader = PdfReader(str(pdf_path))
        texts = []
        for page in reader.pages:
            try:
                texts.append(page.extract_text() or "")
            except Exception:
                texts.append("")
        return texts, ""
    except Exception as e:
        return [], f"文档打开失败：{type(e).__name__}: {str(e)[:120]}"


def _detect_page_section_heading(text: str) -> str:
    """
    从页面文本中启发式检测所属章节/标题，用于在 chunk 构建时注入章节语义前缀。

    完全通用实现，不依赖任何特定领域、文件名或标准编号：
    1. 检测第一个短行（≤60字）是否符合章节标题模式（数字编号、全大写、关键词等）
    2. 检测页面文本首部是否含有通用章节关键词（Scope/Terms/Requirements 等）
    3. 优先返回最能代表本页结构角色的标签，供 chunk 文本前缀注入使用

    返回值为空字符串表示未检测到明确章节标题。
    返回格式如 "Terms and Definitions" / "Scope" / "Requirements" / "Figure" / "Annex" 等。
    """
    if not text or len(text) < 10:
        return ""

    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if not lines:
        return ""

    # ── 规则1：检测首行/前三行的章节标题模式 ─────────────────────────────
    # 通用章节关键词（中英文，不绑定任何特定领域）
    _SECTION_PATTERNS: list[tuple[str, str]] = [
        # 术语定义类
        (r'(?i)^\d*\.?\s*terms?\s+and\s+definitions?', "Terms and Definitions"),
        (r'(?i)^\d*\.?\s*definitions?$',               "Terms and Definitions"),
        (r'^[\d\.]*\s*术语.*定义',                      "术语和定义"),
        (r'^[\d\.]*\s*定义\s*$',                        "术语和定义"),
        # 范围类
        (r'(?i)^\d*\.?\s*scope\s*$',                   "Scope"),
        (r'^[\d\.]*\s*范围\s*$',                        "范围"),
        # 要求类
        (r'(?i)^\d*\.?\s*requirements?\s*$',            "Requirements"),
        (r'^[\d\.]*\s*要求\s*$',                        "要求"),
        # 规范性引用类
        (r'(?i)^\d*\.?\s*normative\s+references?',     "Normative References"),
        (r'^[\d\.]*\s*规范性引用',                      "规范性引用"),
        # 附录类
        (r'(?i)^\s*annex\s+[a-z]\b',                  "Annex"),
        (r'^[\d\.]*\s*附录\s*[A-Za-z]',               "附录"),
        # 图/表类（图注页）
        (r'(?i)^figure\s+\d',                          "Figure"),
        (r'(?i)^fig\.?\s+\d',                          "Figure"),
        (r'^图\s*\d',                                   "图"),
        (r'(?i)^table\s+\d',                           "Table"),
        (r'^表\s*\d',                                   "表"),
        # 引言/前言类
        (r'(?i)^\d*\.?\s*introduction\s*$',            "Introduction"),
        (r'(?i)^\d*\.?\s*foreword\s*$',                "Foreword"),
        (r'^[\d\.]*\s*(前言|引言)\s*$',                "前言"),
        # 指南/建议类
        (r'(?i)^\d*\.?\s*guidelines?\s*$',             "Guidelines"),
        (r'^[\d\.]*\s*指南\s*$',                        "指南"),
        # ── 科研论文章节（新增）──────────────────────────────────────────────
        # 实验/方法类（参数题最重要的章节）
        (r'(?i)^\d*\.?\s*experimental\s*(details?|methods?|section|procedures?)?\s*$',
                                                        "Experimental"),
        (r'(?i)^\d*\.?\s*materials?\s+and\s+methods?\s*$',
                                                        "Materials and Methods"),
        (r'(?i)^\d*\.?\s*methods?\s*$',               "Methods"),
        (r'(?i)^\d*\.?\s*sample\s+preparation\s*$',   "Experimental"),
        (r'(?i)^\d*\.?\s*implantation\s+conditions?\s*$',
                                                        "Experimental"),
        (r'(?i)^\d*\.?\s*ion\s+implantation\s*$',     "Experimental"),
        (r'(?i)^\d*\.?\s*fabrication\s*$',            "Experimental"),
        (r'(?i)^\d*\.?\s*synthesis\s*$',              "Experimental"),
        (r'(?i)^\d*\.?\s*preparation\s*$',            "Experimental"),
        (r'^[\d\.]*\s*(实验|实验方法|实验条件|制备方法|样品制备)\s*$',
                                                        "实验"),
        # 结果类
        (r'(?i)^\d*\.?\s*results?\s*$',               "Results"),
        (r'(?i)^\d*\.?\s*results?\s+and\s+discussion\s*$',
                                                        "Results and Discussion"),
        (r'^[\d\.]*\s*结果\s*$',                       "结果"),
        # 讨论类（参数题中无强信号时应降权）
        (r'(?i)^\d*\.?\s*discussion\s*$',             "Discussion"),
        (r'^[\d\.]*\s*讨论\s*$',                       "讨论"),
        # 总结/结论类（参数题中无强信号时应降权）
        (r'(?i)^\d*\.?\s*summary\s*$',                "Summary"),
        (r'(?i)^\d*\.?\s*conclusions?\s*$',           "Conclusions"),
        (r'(?i)^\d*\.?\s*summary\s+and\s+conclusions?\s*$',
                                                        "Summary"),
        (r'(?i)^\d*\.?\s*concluding\s+remarks?\s*$', "Conclusions"),
        (r'^[\d\.]*\s*(总结|结论|小结)\s*$',          "结论"),
        # 摘要类
        (r'(?i)^\d*\.?\s*abstract\s*$',               "Abstract"),
        (r'^[\d\.]*\s*摘要\s*$',                       "摘要"),
        # 参考文献类
        (r'(?i)^\d*\.?\s*references?\s*$',            "References"),
        (r'^[\d\.]*\s*参考文献\s*$',                   "参考文献"),
    ]

    sample_lines = lines[:5]  # 只检查前5行（章节标题通常在页首）
    for line in sample_lines:
        if len(line) > 80:   # 跳过长行（正文内容不是标题）
            continue
        for pattern, label in _SECTION_PATTERNS:
            if re.search(pattern, line):
                return label

    # ── 规则2：首段（前200字）含章节特征词 ──────────────────────────────
    # 用于未命中精确模式但内容上明确属于某章节的情况
    sample_text = text[:200].lower()
    if any(kw in sample_text for kw in ("terms and definition", "术语和定义", "3.1 ", "3.2 ")):
        return "Terms and Definitions"
    if "figure " in sample_text and len(lines) <= 8:
        return "Figure"
    if "table " in sample_text and len(lines) <= 8:
        return "Table"

    return ""


def extract_text_pages(
    pdf_path: Path,
    pdf_hash: str = "",
    enable_ocr: bool = True,
) -> tuple[list[dict], dict]:
    """
    逐页提取文字，四级 fallback，并检测抽取质量。

    策略（按顺序，每页独立判断）：
      第一层：pdfplumber — 快速、轻量，对标准文本 PDF 效果佳
      第二层：PyMuPDF (fitz) — 对 pdfminer 字体解析失败的 PDF 更鲁棒
              （例如：可以选中复制文字，但 pdfplumber 返回空字符串的 PDF）
      第三层：pypdf — 对部分非标准结构/编码的文本型 PDF 有额外覆盖能力
      第四层：RapidOCR — 只对前三层均失败时触发，处理真正的扫描件/图片页

    返回 (pages, quality_info)：
      pages: [{"page": int, "text": str, "engine": str}, ...]
             engine 值为 "pdfplumber" / "pymupdf" / "pypdf" / "ocr"
      quality_info: dict with total_pages, extracted_pages, engine_stats,
                    ocr_pages, ocr_available, empty_page_ratio, cid_ratio,
                    avg_chars, warning, layer_diagnostics
    """
    ocr_available = enable_ocr and (_load_ocr_engine() is not None)

    # 预先用 PyMuPDF 抽取整份文档（一次 I/O，逐页复用）
    pymupdf_texts, pymupdf_error = _extract_page_with_pymupdf(pdf_path)
    pymupdf_available = len(pymupdf_texts) > 0

    # 预先用 pypdf 抽取整份文档（一次 I/O，逐页复用）
    pypdf_texts, pypdf_error = _extract_page_with_pypdf(pdf_path)
    pypdf_available = len(pypdf_texts) > 0

    pages         = []
    all_texts     = []
    ocr_page_nums = []
    engine_stats  = {"pdfplumber": 0, "pymupdf": 0, "pypdf": 0, "ocr": 0}

    # 逐层失败计数（用于诊断）
    _plumber_empty  = 0   # pdfplumber 不足30字的页数
    _plumber_exc    = 0   # pdfplumber 抛出异常的页数
    _plumber_exc_first = ""  # 首次异常摘要
    _mupdf_empty    = 0   # pymupdf 可用但也不足30字的页数
    _pypdf_empty    = 0   # pypdf 可用但也不足30字的页数
    _ocr_empty      = 0   # ocr 可用但识别不足30字的页数
    _ocr_exc        = 0   # ocr 抛出异常的页数
    _ocr_exc_first  = ""  # 首次 OCR 异常摘要
    _all_failed     = 0   # 所有层均失败的页数

    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        for i, page in enumerate(pdf.pages):
            # ── 第一层：pdfplumber ─────────────────────────────────────
            engine = "pdfplumber"
            try:
                text = (page.extract_text() or "").strip()
            except Exception as _e:
                text = ""
                _plumber_exc += 1
                if not _plumber_exc_first:
                    _plumber_exc_first = f"{type(_e).__name__}: {str(_e)[:80]}"

            if len(text) < 30:
                _plumber_empty += 1

            # ── 第二层：PyMuPDF（pdfplumber 提取不足时）─────────────────
            if len(text) < 30 and pymupdf_available:
                mupdf_text = (pymupdf_texts[i] if i < len(pymupdf_texts) else "").strip()
                if len(mupdf_text) >= 30:
                    text   = mupdf_text
                    engine = "pymupdf"
                else:
                    _mupdf_empty += 1

            # ── 第三层：pypdf（前两层均不足时）──────────────────────────
            if len(text) < 30 and pypdf_available:
                pypdf_text = (pypdf_texts[i] if i < len(pypdf_texts) else "").strip()
                if len(pypdf_text) >= 30:
                    text   = pypdf_text
                    engine = "pypdf"
                else:
                    _pypdf_empty += 1

            # ── 第四层：OCR（前三层均不足时）────────────────────────────
            if len(text) < 30 and ocr_available:
                try:
                    pil_img  = page.to_image(resolution=150).original
                    ocr_text = _ocr_page_image(pil_img, pdf_hash, i + 1)
                    if len(ocr_text.strip()) >= 30:
                        text   = ocr_text.strip()
                        engine = "ocr"
                        ocr_page_nums.append(i + 1)
                    else:
                        _ocr_empty += 1
                except Exception as _e:
                    # 不再完全静默：记录异常信息供诊断
                    _ocr_exc += 1
                    if not _ocr_exc_first:
                        _ocr_exc_first = f"{type(_e).__name__}: {str(_e)[:80]}"

            all_texts.append(text)
            if len(text) >= 30:
                # ── PDF license watermark 清洗 ──────────────────────────────
                # 某些商业PDF（如ISO标准）含有"Licensed to XXX Single user licence only"
                # 等购买水印行，嵌入页面文字层，会污染chunk内容和向量。
                # 通用检测：匹配"Licensed to ... licence/license only"模式，逐行过滤。
                _lines = text.split('\n')
                _clean_lines = []
                for _ln in _lines:
                    _ln_lower = _ln.lower()
                    # 模式1：标准购买水印（如 ISO 标准）
                    # "Licensed to ... Single user licence only"
                    if ('licensed to' in _ln_lower and
                            ('licence only' in _ln_lower or 'license only' in _ln_lower
                             or 'single user' in _ln_lower)):
                        continue  # 跳过水印行
                    # 模式2：更宽泛的购买记录行（如 "Licensed to J&J / INVISION/PETER BAILEY"）
                    # 特征：短行 + "Licensed to" 开头 + 包含 / 分隔的机构名
                    if (_ln_lower.startswith('licensed to') and '/' in _ln and len(_ln) < 120):
                        continue
                    # 模式3：ISO Store 订单/下载记录行
                    if ('iso store order' in _ln_lower or 'downloaded:' in _ln_lower):
                        continue
                    # 模式4：版权声明行
                    if ('copying and networking prohibited' in _ln_lower or
                            'copying and networking permitted' in _ln_lower):
                        continue  # 跳过版权声明行
                    # 模式5：版权行 + 页码（如 "© ISO 2006 – All rights reserved 37"）
                    # 特征：短行，含 © 和 "all rights reserved"，末尾是数字（页码）
                    if ('©' in _ln and 'all rights reserved' in _ln_lower
                            and len(_ln) < 80):
                        continue
                    _clean_lines.append(_ln)
                text = '\n'.join(_clean_lines).strip()
                if not text:
                    text = '\n'.join(_lines).strip()  # 清洗过头时回退原始

                engine_stats[engine] = engine_stats.get(engine, 0) + 1
                pages.append({
                    "page":    i + 1,
                    "text":    text,
                    "engine":  engine,
                    "section_heading": _detect_page_section_heading(text),
                })
            else:
                _all_failed += 1

    # 质量指标计算
    extracted   = len(pages)
    empty_ratio = 1.0 - (extracted / total_pages) if total_pages else 1.0
    full_text   = " ".join(all_texts)
    cid_count   = full_text.count("(cid:")
    cid_ratio   = cid_count / max(len(full_text), 1)
    avg_chars   = (sum(len(p["text"]) for p in pages) / extracted) if extracted else 0.0

    # 生成警告文字
    warning = None
    issues  = []
    if empty_ratio > 0.5:
        issues.append(f"大量空页（{empty_ratio:.0%} 的页面文字不足30字）")
    if cid_ratio > 0.05:
        issues.append(f"检测到较多字体乱码 ({cid_count} 处 `(cid:xxx)`，占 {cid_ratio:.1%})")
    if avg_chars < 100 and extracted > 0:
        issues.append(f"有效页平均字符数偏低（{avg_chars:.0f} 字/页）")
    if issues:
        # 根据当前实际可用引擎组合，给出贴切的说明和建议
        _engine_desc_parts = ["pdfplumber", "PyMuPDF"]
        if pypdf_available:
            _engine_desc_parts.append("pypdf")
        if ocr_available:
            _engine_desc_parts.append("OCR")
        _engine_desc = " / ".join(_engine_desc_parts)
        warning = (
            "⚠️ **该 PDF 文本抽取质量较差**\n\n"
            + "\n".join(f"- {i}" for i in issues)
            + f"\n\n当前已尝试的提取方式：{_engine_desc}。"
            "若问答结果不理想，可尝试用 Edge/Chrome 打开该 PDF 后「另存为 PDF」再重新导入。"
        )

    # 逐层诊断摘要（供 build_index 和调试使用）
    layer_diagnostics = {
        "pdfplumber": {
            "available":        True,           # pdfplumber 是必选依赖，始终可用
            "empty_pages":      _plumber_empty,
            "exception_pages":  _plumber_exc,
            "exception_summary": _plumber_exc_first,
        },
        "pymupdf": {
            "available":        pymupdf_available,
            "empty_pages":      _mupdf_empty,
            "exception_pages":  0,              # doc 级异常已体现在 available=False
            "exception_summary": pymupdf_error, # 空字符串=正常；否则为错误原因
        },
        "pypdf": {
            "available":        pypdf_available,
            "empty_pages":      _pypdf_empty,
            "exception_pages":  0,
            "exception_summary": pypdf_error,
        },
        "ocr": {
            "available":        ocr_available,
            "empty_pages":      _ocr_empty,
            "exception_pages":  _ocr_exc,
            "exception_summary": _ocr_exc_first,
        },
        "all_layers_failed_pages": _all_failed,
    }

    quality_info = {
        "total_pages":       total_pages,
        "extracted_pages":   extracted,
        "engine_stats":      engine_stats,       # 各引擎成功提取的页数
        "ocr_pages":         ocr_page_nums,
        # 顶层便捷字段（兼容旧调用方）
        "ocr_available":     ocr_available,
        "pymupdf_available": pymupdf_available,
        "pypdf_available":   pypdf_available,
        "empty_page_ratio":  empty_ratio,
        "cid_ratio":         cid_ratio,
        "avg_chars":         avg_chars,
        "warning":           warning,
        "layer_diagnostics": layer_diagnostics,  # 按引擎分组的详细诊断
    }
    return pages, quality_info


def _clean_md_text(text: str) -> str:
    """
    清洗 MinerU 等工具导出 Markdown 文件中的常见噪音，
    提升向量化质量，避免污染 embedding 空间。

    清洗项（保守策略，不删除有实质内容的文字）：
    1. CDN/外链图片：![image](https://...) → 完全移除（无文字价值）
    2. HTML 表格标签：<table><tr><td>…</td></tr></table> → 保留单元格文字，移除标签
    3. HTML 实体和其他行内 HTML 标签 → 移除标签，保留文字
    4. LaTeX 行内公式 $...$ → 保留公式内的字母/数字，移除格式命令
    5. URL（裸链接）→ 移除
    6. 连续多个空行 → 折叠为单空行
    """
    # 1. 移除图片链接（CDN/外链，无文字价值）
    text = re.sub(r'!\[(?:image|图片|img)[^\]]*\]\(https?://[^\)]+\)', '', text)
    # 一般图片alt有内容时保留alt文字
    text = re.sub(r'!\[([^\]]*)\]\(https?://[^\)]+\)', lambda m: m.group(1) if len(m.group(1)) > 3 else '', text)

    # 2. HTML 表格：提取单元格文字，移除标签
    # 先把 </td><td> 替换为制表符分隔，然后移除其余标签
    text = re.sub(r'</td>\s*<td[^>]*>', ' | ', text, flags=re.IGNORECASE)
    text = re.sub(r'</th>\s*<th[^>]*>', ' | ', text, flags=re.IGNORECASE)
    text = re.sub(r'</tr>\s*<tr[^>]*>', '\n', text, flags=re.IGNORECASE)
    text = re.sub(r'</?(?:table|thead|tbody|tr|td|th)[^>]*>', '', text, flags=re.IGNORECASE)

    # 3. 其他行内 HTML 标签
    text = re.sub(r'<[a-zA-Z][^>]{0,60}>', '', text)
    text = re.sub(r'</[a-zA-Z]+>', '', text)
    # HTML 实体
    text = re.sub(r'&[a-zA-Z]{2,8};', ' ', text)
    text = re.sub(r'&#\d+;', ' ', text)

    # 4. LaTeX 行内公式：保留公式内容中的字母数字，移除格式命令
    # 先处理 \mathrm{X} → X 等格式命令
    text = re.sub(r'\\(?:mathrm|mathbf|mathit|text|textbf|textit|rm|bf)\{([^}]*)\}', r'\1', text)
    text = re.sub(r'\\(?:left|right|big|Big|Bigg|bigg)[.\[\]|(){}]?', '', text)
    text = re.sub(r'\\[a-zA-Z]+\*?(?:\{[^}]*\}|\[[^\]]*\])*', ' ', text)  # 其他命令
    # 移除残余的 $...$ 符号（保留内容）
    text = re.sub(r'\$\$([^$]+)\$\$', r'\1', text, flags=re.DOTALL)  # 块公式
    text = re.sub(r'\$([^$\n]{1,80})\$', r'\1', text)  # 行内公式

    # 5. 裸 URL（http/https开头的长URL）
    text = re.sub(r'https?://\S{20,}', '', text)

    # 6. 折叠多余空行
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


def extract_md_content(md_path: Path) -> tuple[list, dict]:
    """
    读取 Markdown 文件，清洗噪音后按标题分割为"段"。

    清洗：移除 MinerU 等工具导出时引入的 HTML 表格标签、LaTeX 公式格式命令、
    CDN 图片链接、裸 URL 等噪音，提升向量化质量。

    分割策略：
    1. 优先按 Markdown 标题（# / ## / ###…）切分，每个标题块为一段
    2. 无标题时退化为按双空行分段
    3. 少于 50 字的片段跳过（极端碎片）

    返回格式与 extract_text_pages() 完全一致（pages + quality_info）。
    """
    try:
        raw_text = md_path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        return [], {
            "total_pages": 0, "extracted_pages": 0,
            "engine_stats": {}, "ocr_pages": [], "ocr_available": False,
            "pymupdf_available": False, "pypdf_available": False,
            "empty_page_ratio": 1.0, "cid_ratio": 0.0, "avg_chars": 0.0,
            "warning": f"读取 Markdown 文件失败：{e}", "layer_diagnostics": {},
            "file_type": "md",
        }

    # 噪音清洗（HTML标签/LaTeX/CDN图片/URL）
    text = _clean_md_text(raw_text)

    # ── 按标题切分 ────────────────────────────────────────────────────────
    raw_sections = re.split(r'(?m)(?=^#{1,6}\s)', text)
    if len(raw_sections) <= 1:
        raw_sections = re.split(r'\n\s*\n', text)

    pages = []
    skipped = 0
    for i, section in enumerate(raw_sections, 1):
        section = section.strip()
        if len(section) < 50:
            skipped += 1
            continue
        pages.append({"page": i, "text": section, "engine": "text", "section_heading": ""})

    total_raw   = len(raw_sections)
    extracted   = len(pages)
    avg_chars   = (sum(len(p["text"]) for p in pages) / extracted) if extracted else 0.0
    empty_ratio = 1.0 - (extracted / max(total_raw, 1))

    # 检测是否含有大量噪音（供质量提示使用）
    _html_count  = len(re.findall(r'</?(?:table|tr|td|th)', raw_text, re.I))
    _latex_count = raw_text.count('$')
    _noise_note  = None
    if _html_count > 20 or _latex_count > 50:
        _noise_note = (
            f"检测到较多格式噪音（HTML表格标签 {_html_count} 处，LaTeX公式 {_latex_count} 处），"
            "已自动清洗；建议优先使用 PDF 源文件以获得更好的检索质量。"
        )

    quality_info = {
        "total_pages":       total_raw,
        "extracted_pages":   extracted,
        "engine_stats":      {"text": extracted},
        "ocr_pages":         [],
        "ocr_available":     False,
        "pymupdf_available": False,
        "pypdf_available":   False,
        "empty_page_ratio":  empty_ratio,
        "cid_ratio":         0.0,
        "avg_chars":         avg_chars,
        "warning":           _noise_note if _noise_note else (
            None if extracted > 0 else "⚠️ Markdown 文件未能提取到有效内容段落"
        ),
        "layer_diagnostics": {"text": {"available": True, "empty_pages": skipped}},
        "file_type":         "md",
    }
    return pages, quality_info


# =============================================================================
# 索引构建 & 加载
# =============================================================================
def build_index(pdf_path: Path, pdf_hash: str, filename: str,
                status_placeholder=None) -> tuple[object, int, int, dict]:
    """
    为单个文档（PDF 或 Markdown）构建 FAISS 索引并落盘。
    返回 (vectorstore, page_count, chunk_count, quality_info)。
    失败时返回 (None, 0, 0, quality_info)。
    status_placeholder：可选的 st.status 对象，用于展示进度。
    """
    from langchain_community.vectorstores import FAISS
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_core.documents import Document

    def log(msg):
        if status_placeholder:
            status_placeholder.write(msg)

    log(f"🔍 提取文字：{filename}")
    # 按扩展名路由：md 文件走 extract_md_content，其余走 extract_text_pages（PDF）
    if pdf_path.suffix.lower() in (".md",):
        pages, quality = extract_md_content(pdf_path)
    else:
        pages, quality = extract_text_pages(pdf_path, pdf_hash=pdf_hash)

    if not pages:
        # 从按引擎分组的 layer_diagnostics 构建精确失败说明
        ld   = quality.get("layer_diagnostics", {})
        diag_lines = []

        # pdfplumber
        pb = ld.get("pdfplumber", {})
        parts_pb = []
        if pb.get("empty_pages", 0):
            parts_pb.append(f"{pb['empty_pages']} 页为空")
        if pb.get("exception_pages", 0):
            parts_pb.append(f"{pb['exception_pages']} 页异常")
            if pb.get("exception_summary"):
                parts_pb.append(f"（{pb['exception_summary']}）")
        diag_lines.append("• pdfplumber：" + ("，".join(parts_pb) if parts_pb else "全部为空"))

        # PyMuPDF
        mu = ld.get("pymupdf", {})
        if not mu.get("available"):
            suffix = f"（{mu['exception_summary']}）" if mu.get("exception_summary") and mu["exception_summary"] != "未安装" else ""
            diag_lines.append(f"• PyMuPDF：{'未安装' if mu.get('exception_summary') == '未安装' else '无法使用' + suffix}"
                              + ("  → `pip install PyMuPDF`" if mu.get("exception_summary") == "未安装" else ""))
        elif mu.get("empty_pages", 0):
            diag_lines.append(f"• PyMuPDF：{mu['empty_pages']} 页仍为空")

        # pypdf
        py = ld.get("pypdf", {})
        if not py.get("available"):
            suffix = f"（{py['exception_summary']}）" if py.get("exception_summary") and py["exception_summary"] != "未安装" else ""
            diag_lines.append(f"• pypdf：{'未安装' if py.get('exception_summary') == '未安装' else '无法使用' + suffix}"
                              + ("  → `pip install pypdf`" if py.get("exception_summary") == "未安装" else ""))
        elif py.get("empty_pages", 0):
            diag_lines.append(f"• pypdf：{py['empty_pages']} 页仍为空")

        # OCR
        oc = ld.get("ocr", {})
        if not oc.get("available"):
            diag_lines.append("• OCR（RapidOCR）：未安装  → `pip install rapidocr-onnxruntime numpy`")
        else:
            ocr_issues = []
            if oc.get("empty_pages", 0):
                ocr_issues.append(f"{oc['empty_pages']} 页识别为空")
            if oc.get("exception_pages", 0):
                ocr_issues.append(f"{oc['exception_pages']} 页异常")
                if oc.get("exception_summary"):
                    ocr_issues.append(f"（{oc['exception_summary']}）")
            diag_lines.append("• OCR：" + ("，".join(ocr_issues) if ocr_issues else "已启用但全部为空"))

        diag_block = "\n".join(diag_lines)
        ocr_ok = oc.get("available", False)

        # 检测结构性异常关键词，给出更精准的归因说明
        _all_exc = " ".join([
            pb.get("exception_summary", ""),
            mu.get("exception_summary", ""),
            py.get("exception_summary", ""),
            oc.get("exception_summary", ""),
        ]).lower()
        _structural_kw = ("eof marker", "startxref", "pdfstreamerror",
                          "stream has ended", "xref", "trailer")
        _is_structural = any(k in _all_exc for k in _structural_kw)

        if _is_structural:
            root_cause = (
                "PDF 封装结构异常 / 尾部结构不规范 / 对象流损坏，"
                "当前解析器无法可靠读取（文件本身可能未损坏，但需要规范化处理）"
            )
        else:
            root_cause = (
                "PDF 内部对象结构或字体编码特殊，当前解析器兼容性不足"
                "（该文件并非扫描件，文字层存在但无法直接提取）"
            )

        if status_placeholder:
            msg = (
                f"\u26a0\ufe0f \u300e{filename}\u300f\u5df2\u8bfb\u53d6\uff0c\u4f46\u6240\u6709\u89e3\u6790\u5c42\u5747\u672a\u80fd\u63d0\u53d6\u51fa\u53ef\u7528\u6587\u5b57\u3002\n\n"
                f"**\u5404\u5c42\u8bca\u65ad\uff1a**\n{diag_block}\n\n"
                f"**\u6700\u53ef\u80fd\u539f\u56e0\uff1a**\n\u2022 {root_cause}\n"
                "\u2022 \u6216\u6587\u4ef6\u5b58\u5728\u6df1\u5ea6\u52a0\u5bc6\u4fdd\u62a4\n\n"
                "**\u5efa\u8bae\u64cd\u4f5c\uff1a**\n"
                "\u2714\ufe0f \u7528 Edge/Chrome \u6253\u5f00\u8be5 PDF \u540e\u300c\u53e6\u5b58\u4e3a PDF\u300d\uff0c\u518d\u5bfc\u5165\u65b0\u751f\u6210\u7684\u6587\u4ef6\uff08\u6210\u529f\u7387\u6700\u9ad8\uff09\n"
                "\u2714\ufe0f \u6216\u4f7f\u7528\u6d4f\u89c8\u5668\u300c\u6253\u5370 \u2192 \u6253\u5370\u4e3a PDF\u300d\u751f\u6210\u89c4\u8303\u5316\u526f\u672c\u540e\u5bfc\u5165"
            )
            if not ocr_ok:
                msg += "\n\u2714\ufe0f \u5b89\u88c5 OCR \u540e\u8fd8\u53ef\u8bc6\u522b\u771f\u6b63\u7684\u626b\u63cf\u4ef6\uff1a`pip install rapidocr-onnxruntime numpy`\uff0c\u91cd\u542f\u5e94\u7528\u518d\u5bfc\u5165"
            status_placeholder.warning(msg)
        # 记录失败信息供后续界面展示
        _fail_summary = diag_block.replace("\n", "; ")[:200]
        record_failed_import(filename, _fail_summary)
        return None, 0, 0, quality
    ocr_count    = len(quality.get("ocr_pages", []))
    es           = quality.get("engine_stats", {})
    _is_md_file  = quality.get("file_type") == "md"
    parts        = []
    if _is_md_file:
        # Markdown：用"段"语义
        if es.get("text", 0):
            parts.append(f"纯文本 {es['text']} 段")
        _unit = "段"
    else:
        if es.get("pdfplumber", 0):
            parts.append(f"pdfplumber {es['pdfplumber']} 页")
        if es.get("pymupdf", 0):
            parts.append(f"PyMuPDF {es['pymupdf']} 页")
        if es.get("pypdf", 0):
            parts.append(f"pypdf {es['pypdf']} 页")
        if es.get("ocr", 0):
            parts.append(f"OCR {es['ocr']} 页")
        _unit = "页"
    engine_label = f"（{' / '.join(parts)}）" if parts else ""
    log(f"✅ {quality['extracted_pages']}/{quality['total_pages']} {_unit}有效内容{engine_label}")
    if quality["warning"] and status_placeholder:
        status_placeholder.warning(quality["warning"])
    if ocr_count and status_placeholder:
        status_placeholder.info(
            f"🔍 OCR 已对 {ocr_count} 页扫描内容进行识别（页码：{quality['ocr_pages']}）"
        )
    if es.get("pymupdf", 0) and status_placeholder:
        status_placeholder.info(
            f"ℹ️ {es['pymupdf']} 页由 PyMuPDF 备用引擎提取"
            "（pdfplumber 对该 PDF 的字体解析失败，已自动切换）"
        )
    if es.get("pypdf", 0) and status_placeholder:
        status_placeholder.info(
            f"ℹ️ {es['pypdf']} 页由 pypdf 备用引擎提取"
            "（pdfplumber / PyMuPDF 对该 PDF 的结构解析失败，已自动切换）"
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", "。", ".", "；", ";", " ", ""],
    )
    docs = []
    for p in pages:
        _sec_heading = p.get("section_heading", "")
        for chunk in splitter.split_text(p["text"]):
            # 章节语义前缀注入：
            # 若页面检测到所属章节（如 "Terms and Definitions" / "Figure"），
            # 在 chunk 文本前加入简短前缀，让 embedding 时章节语义参与表达。
            # 前缀格式：[Terms and Definitions] 正文...
            # 这使得"定义"类查询的 L2 距离与定义章节 chunk 更近，
            # 而与图注/附录/版权页 chunk 更远。
            if _sec_heading:
                chunk_text = f"[{_sec_heading}] {chunk}"
            else:
                chunk_text = chunk

            # 建索引阶段标注轻量结构化元数据（通用规则，不依赖领域关键词）。
            _cmeta = _annotate_chunk_metadata(chunk)  # 用原始 chunk 判断噪声（不含前缀）
            docs.append(Document(
                page_content=chunk_text,
                metadata={
                    "source":          filename,
                    "page":            p["page"],
                    "engine":          p.get("engine", "pdfplumber"),
                    "section_heading": _sec_heading,   # 章节标题（空串表示未检测到）
                    # ── 结构化元数据（用于检索阶段的元数据重排）──────────────
                    "section_role": _cmeta["section_role"],
                    "noise_flags":  _cmeta["noise_flags"],
                    "noise_ratio":  _cmeta["noise_ratio"],
                },
            ))

    log(f"✂️ 生成 {len(docs)} 个文本块，向量化中…")
    vs, emb_label_used = _build_faiss_with_fallback(docs, log_fn=log)
    if vs is None:
        log("❌ 全部 embedding provider 均失败，放弃本文件索引构建。")
        if status_placeholder:
            status_placeholder.warning(
                "⚠️ 向量化失败：SiliconFlow / 本地 Ollama / HF 镜像均不可用。\n"
                "建议检查 API key 状态和网络连接，或等待 RPM 限制解除后重试。"
            )
        return None, 0, 0, quality

    index_path = INDEX_DIR / pdf_hash
    vs.save_local(str(index_path))
    log(f"💾 索引已保存")

    return vs, len(pages), len(docs), quality


def load_index(pdf_hash: str) -> object:
    """从磁盘加载已有 FAISS 索引，失败返回 None。"""
    from langchain_community.vectorstores import FAISS
    index_path = INDEX_DIR / pdf_hash
    if not index_path.exists():
        return None
    try:
        embeddings = load_embedding_model()
        return FAISS.load_local(
            str(index_path), embeddings,
            allow_dangerous_deserialization=True,
        )
    except Exception:
        return None


# =============================================================================
# 知识库：启动时扫描 & 增量建库
# =============================================================================
def scan_and_sync_kb() -> dict:
    """
    扫描 source_pdfs/，与 manifest 比对，增量建索引，并清理失效数据。

    清理逻辑（只清理明确失效的数据）：
    1. manifest 中有记录但 source_pdfs/ 里文件已不存在 → 删除 manifest 条目
    2. indexes/ 中有目录但 manifest 里没有对应条目 → 删除孤儿索引目录
    3. source_pdfs/ 中有文件但 manifest/索引都没有 → 增量建库（新文件）
    """
    manifest     = load_manifest()
    vectorstores = {}
    changed      = False  # 标记 manifest 是否被修改，避免不必要的写入

    pdf_files    = (
        list(SOURCE_DIR.glob("*.pdf")) + list(SOURCE_DIR.glob("*.PDF")) +
        list(SOURCE_DIR.glob("*.md"))  + list(SOURCE_DIR.glob("*.MD"))
    )
    live_hashes  = set()  # source_pdfs 中实际存在文件对应的 hash

    # ── Step 1：计算所有现存 PDF 的 hash ─────────────────────────────────
    path_to_hash = {}
    for pdf_path in pdf_files:
        h = hash_path(pdf_path)
        path_to_hash[pdf_path] = h
        live_hashes.add(h)

    # ── Step 2：清理 manifest 中已失效的条目（源文件已删除）──────────────
    stale_in_manifest = [h for h in list(manifest.keys()) if h not in live_hashes]
    for h in stale_in_manifest:
        fname = manifest[h].get("filename", h)
        manifest.pop(h)
        changed = True
        # 对应的索引目录也一并清理
        old_dir = INDEX_DIR / h
        if old_dir.exists():
            shutil.rmtree(old_dir)

    # ── Step 3：清理 indexes/ 中的孤儿目录（manifest 里查不到）────────────
    if INDEX_DIR.exists():
        for index_subdir in INDEX_DIR.iterdir():
            if index_subdir.is_dir() and index_subdir.name not in manifest:
                shutil.rmtree(index_subdir)

    # ── Step 4：加载已有索引 / 增量建库 ──────────────────────────────────
    new_files = []
    for pdf_path, pdf_hash in path_to_hash.items():
        if pdf_hash in manifest and (INDEX_DIR / pdf_hash).exists():
            vs = load_index(pdf_hash)
            if vs:
                vectorstores[pdf_hash] = vs
        else:
            new_files.append((pdf_path, pdf_hash))

    if new_files:
        with st.status(
            f"📚 正在为 {len(new_files)} 个新文件建立索引…", expanded=True
        ) as status:
            for pdf_path, pdf_hash in new_files:
                status.write(f"\n**{pdf_path.name}**")
                vs, pages, chunks, _quality = build_index(pdf_path, pdf_hash, pdf_path.name, status)
                if vs:
                    vectorstores[pdf_hash] = vs
                    manifest_add(
                        manifest, pdf_hash, pdf_path.name,
                        str(pdf_path.relative_to(KB_DIR)),
                        pages, chunks, _quality,
                    )
                    clear_failed_import(pdf_path.name)
                    changed = True
                else:
                    # build_index 已输出完整诊断，此处只记录简短跳过状态
                    status.write(
                        f"⏭️ {pdf_path.name} 已跳过（详细原因见上方诊断）。"
                    )
            status.update(label="✅ 知识库同步完成", state="complete")

    if changed:
        save_manifest(manifest)

    return vectorstores


def _cleanup_old_entry(manifest: dict, old_hash: str):
    """删除 manifest 记录 + 对应的 indexes/ 目录（用于替换同名文件时的清理）。"""
    manifest.pop(old_hash, None)
    old_index_dir = INDEX_DIR / old_hash
    if old_index_dir.exists():
        shutil.rmtree(old_index_dir)
    # 同时从 session_state 中移除已加载的旧索引
    st.session_state.vectorstores.pop(old_hash, None)


# =============================================================================
# 文档管理：删除 / 重建单个 PDF
# =============================================================================
def delete_pdf_from_kb(pdf_hash: str) -> bool:
    """
    将单个 PDF 移出知识库：仅删除索引目录、OCR 缓存和 manifest 条目。
    不删除 source_pdfs/ 下的原始 PDF 文件（用户可手动管理）。
    同步更新 session_state.vectorstores。
    返回 True 表示成功，False 表示 manifest 中找不到该条目。
    """
    manifest = load_manifest()
    meta = manifest.get(pdf_hash)
    if not meta:
        return False

    # 仅删除 FAISS 索引目录（源文件保留）
    idx_dir = INDEX_DIR / pdf_hash
    if idx_dir.exists():
        shutil.rmtree(idx_dir)

    # 仅删除 OCR 缓存（源文件保留）
    ocr_dir = CACHE_DIR / "ocr" / pdf_hash
    if ocr_dir.exists():
        shutil.rmtree(ocr_dir)

    # 更新 manifest 和 session_state
    manifest.pop(pdf_hash, None)
    save_manifest(manifest)
    st.session_state.vectorstores.pop(pdf_hash, None)
    return True


def rebuild_pdf_index(pdf_hash: str) -> bool:
    """
    重建单个 PDF 的 FAISS 索引（不移动源文件）。
    成功后更新 manifest 的 pages/chunks/indexed_at，并刷新 session_state.vectorstores。
    """
    manifest = load_manifest()
    meta = manifest.get(pdf_hash)
    if not meta:
        return False

    # 定位源文件
    src = KB_DIR / meta.get("path", "")
    if not src.exists():
        src = SOURCE_DIR / meta["filename"]
    if not src.exists():
        st.error(f"❌ 源文件不存在：{meta['filename']}")
        return False

    # 删除旧索引（让 build_index 重新生成）
    idx_dir = INDEX_DIR / pdf_hash
    if idx_dir.exists():
        shutil.rmtree(idx_dir)

    with st.status(f"🔄 重建「{meta['filename']}」索引…", expanded=True) as status:
        vs, pages, chunks, _quality = build_index(src, pdf_hash, meta["filename"], status)
        if vs:
            manifest[pdf_hash]["pages"]                = pages
            manifest[pdf_hash]["chunks"]               = chunks
            manifest[pdf_hash]["indexed_at"]           = datetime.now().isoformat(timespec="seconds")
            manifest[pdf_hash]["extracted_pages"]      = _quality.get("extracted_pages", pages)
            manifest[pdf_hash]["engine_stats"]         = _quality.get("engine_stats", {})
            manifest[pdf_hash]["index_schema_version"] = INDEX_SCHEMA_VERSION  # 标记为新版索引
            w = _quality.get("warning") or ""
            _w_plain = re.sub(r'\*\*|`|\n', ' ', w).strip()
            manifest[pdf_hash]["quality_note"]         = _w_plain[:60] + ("…" if len(_w_plain) > 60 else "") if _w_plain else ""
            manifest[pdf_hash]["quality_warning_full"] = w
            save_manifest(manifest)
            clear_failed_import(meta["filename"])
            st.session_state.vectorstores[pdf_hash] = vs
            status.update(label=f"✅ 「{meta['filename']}」重建完成", state="complete")
            return True
        else:
            status.update(label=f"❌ 「{meta['filename']}」重建失败", state="error")
            return False


# =============================================================================
# 导入新 PDF 到知识库
# =============================================================================
def import_pdf_to_kb(uploaded_file) -> tuple[str, str]:
    """
    将上传的 PDF 保存到 source_pdfs/，建索引，更新 manifest。

    同名替换策略（安全版）：
      若存在同名旧文件且内容不同，先把新文件写到 CACHE_DIR 临时路径并建索引，
      只有索引构建成功后才正式替换旧源文件、清理旧索引、更新 manifest。
      若构建失败，删除临时文件，旧版本完整保留，知识库不受任何破坏。

    重复内容策略：
      不同文件名但内容相同 → 明确提示"重复内容未重复导入"，不写入新文件，
      直接复用已有索引，保持 source_pdfs 干净。

    返回 (pdf_hash, filename)。失败或跳过返回 (None, filename)。
    """
    manifest  = load_manifest()
    filename  = uploaded_file.name
    pdf_bytes = uploaded_file.read()
    new_hash  = hash_bytes(pdf_bytes)
    dest_path = SOURCE_DIR / filename

    # ── 情形 A：同名文件，内容相同 ─────────────────────────────────────
    if dest_path.exists() and hash_path(dest_path) == new_hash:
        if new_hash in manifest and (INDEX_DIR / new_hash).exists():
            vs = load_index(new_hash)
            if vs:
                st.session_state.vectorstores[new_hash] = vs
                st.toast(f"「{filename}」已在知识库中（内容未变），直接加载 ✅")
                return new_hash, filename

    # ── 情形 B：不同文件名，但内容与知识库中某文件完全相同 ────────────────
    if not dest_path.exists() and new_hash in manifest and (INDEX_DIR / new_hash).exists():
        existing_name = manifest[new_hash].get("filename", "已有文件")
        vs = load_index(new_hash)
        if vs:
            st.session_state.vectorstores[new_hash] = vs
            st.info(
                f"⚠️ **检测到重复内容，未重复导入。**\n\n"
                f"「{filename}」与知识库中已有的「{existing_name}」内容完全相同，"
                f"已复用现有索引，未将新文件写入知识库。"
            )
            return None, filename   # 返回 None 表示未新建条目

    # ── 情形 C：同名文件，内容不同（版本更新）─── 安全替换流程 ──────────
    is_replacement = dest_path.exists()
    old_hash       = hash_path(dest_path) if is_replacement else None

    # ── 边角情况：替换目标的新内容已以另一文件名存在于知识库 ────────────
    # 例：用户上传新版 report_v2.pdf，其内容恰好与 standard_iso.pdf 相同。
    # 若直接继续替换，manifest_add 会把 new_hash 的归属从 standard_iso.pdf
    # 覆盖为 report_v2.pdf，导致 standard_iso.pdf 在 source_pdfs 中变成无主文件。
    # 解决：统一走"重复内容未重复导入"语义，不触碰 manifest 或旧索引。
    if new_hash in manifest and manifest[new_hash].get("filename") != filename:
        existing_name = manifest[new_hash].get("filename", "已有文件")
        vs = load_index(new_hash)
        if vs:
            st.session_state.vectorstores[new_hash] = vs
            st.info(
                f"⚠️ **检测到重复内容，未重复导入。**\n\n"
                f"「{filename}」的新版本内容与知识库中已有的「{existing_name}」完全相同，"
                f"已复用现有索引。原文件「{dest_path.name}」及其知识库归属保持不变。"
            )
            return None, filename

    # Step 1：先把新文件写入临时路径（不影响旧版本）
    tmp_path = CACHE_DIR / f"_tmp_{new_hash}_{filename}"
    try:
        tmp_path.write_bytes(pdf_bytes)

        # Step 2：在临时路径上建索引（索引目录以 new_hash 命名，此时旧索引不受影响）
        with st.status(f"📄 导入「{filename}」…", expanded=True) as status:
            if is_replacement:
                status.write(f"🔄 检测到同名更新版本，正在安全替换中…")
            vs, pages, chunks, _quality = build_index(tmp_path, new_hash, filename, status)

            if vs:
                # Step 3：构建成功 → 正式提交替换
                dest_path.write_bytes(pdf_bytes)          # 覆盖旧源文件
                if is_replacement and old_hash and old_hash != new_hash:
                    _cleanup_old_entry(manifest, old_hash)  # 清理旧索引和 manifest
                manifest_add(manifest, new_hash, filename,
                             str(dest_path.relative_to(KB_DIR)), pages, chunks, _quality)
                save_manifest(manifest)
                clear_failed_import(filename)
                st.session_state.vectorstores[new_hash] = vs
                status.update(label=f"✅ 「{filename}」已导入知识库", state="complete")
                return new_hash, filename

            else:
                # Step 4：构建失败 → 旧版本完整保留，不做任何修改
                status.update(label=f"❌ 「{filename}」导入失败（未提取到文字）", state="error")
                ocr_installed = _load_ocr_engine() is not None
                if ocr_installed:
                    ocr_status_msg = "OCR 已启用但仍无法识别，可能是图像质量过低或 PDF 损坏。"
                else:
                    ocr_status_msg = (
                        "**OCR 未安装**，扫描件无法自动识别。\n\n"
                        "请在终端运行以下命令，然后重启应用并重新导入：\n\n"
                        "```\npip install rapidocr-onnxruntime numpy\n```"
                    )
                st.error(
                    "该 PDF 未提取到可用文字，可能是扫描件。\n\n"
                    + ocr_status_msg
                    + ("\n\n旧版本知识库已完整保留，未受影响。" if is_replacement else "")
                )
                # 记录失败供后续界面展示（_quality 来自 build_index 返回值）
                _ld = _quality.get("layer_diagnostics", {}) if _quality else {}
                _fail_note = "; ".join(
                    f"{eng}: {info.get('empty_pages', 0)} 页空"
                    for eng, info in _ld.items()
                    if isinstance(info, dict) and info.get("available")
                ) or "所有解析层均无输出"
                record_failed_import(filename, _fail_note)
                return None, filename

    finally:
        # 无论成功还是失败，清理临时文件
        if tmp_path.exists():
            tmp_path.unlink()


def import_md_to_kb(uploaded_file) -> tuple[str, str]:
    """
    将上传的 Markdown 文件保存到 source_pdfs/，建索引，更新 manifest。
    逻辑与 import_pdf_to_kb 一致，但无 OCR 相关逻辑，实现更简洁。
    返回 (file_hash, filename)。失败或跳过返回 (None, filename)。
    """
    manifest  = load_manifest()
    filename  = uploaded_file.name
    md_bytes  = uploaded_file.read()
    new_hash  = hash_bytes(md_bytes)
    dest_path = SOURCE_DIR / filename

    # 同内容已存在（无论文件名是否相同）
    if new_hash in manifest and (INDEX_DIR / new_hash).exists():
        existing_name = manifest[new_hash].get("filename", "已有文件")
        vs = load_index(new_hash)
        if vs:
            st.session_state.vectorstores[new_hash] = vs
            if existing_name == filename:
                st.toast(f"「{filename}」已在知识库中（内容未变），直接加载 ✅")
            else:
                st.info(
                    f"⚠️ **检测到重复内容，未重复导入。**\n\n"
                    f"「{filename}」与知识库中已有的「{existing_name}」内容完全相同，已复用现有索引。"
                )
            return new_hash, filename

    # 写入 source_pdfs/ 并建索引
    dest_path.write_bytes(md_bytes)
    with st.status(f"📄 导入「{filename}」…", expanded=True) as status:
        vs, pages, chunks, _quality = build_index(dest_path, new_hash, filename, status)
        if vs:
            manifest_add(manifest, new_hash, filename,
                         str(dest_path.relative_to(KB_DIR)), pages, chunks, _quality)
            save_manifest(manifest)
            clear_failed_import(filename)
            st.session_state.vectorstores[new_hash] = vs
            status.update(label=f"✅ 「{filename}」已导入知识库", state="complete")
            return new_hash, filename
        else:
            status.update(label=f"❌ 「{filename}」导入失败", state="error")
            st.error("该 Markdown 文件未能提取到有效内容段落，请检查文件格式或内容。")
            record_failed_import(filename, "Markdown 提取后无有效段落")
            # 构建失败时移除已写入的文件，保持 source_pdfs 干净
            if dest_path.exists():
                dest_path.unlink()
            return None, filename
# 检索：带分数全局排序
# =============================================================================
def retrieve_with_scores(question: str, vectorstores: dict,
                         k_per_store: int = 5, top_n: int = 8,
                         max_per_source: int = 4,
                         std_boost: float = 0.0) -> list:
    """
    从所有向量库分别取带分数的候选结果，全局按分数升序排序后返回 top_n 条。

    【分数语义说明】
    LangChain FAISS 默认使用 IndexFlatL2（欧氏距离），
    similarity_search_with_score() 返回 L2 距离值：
      - 分数越小 → 向量越接近 → 越相关
      - 因此全局排序用升序（reverse=False）
    即使 normalize_embeddings=True，返回值仍是 L2 距离，语义不变。

    【来源多样性控制】
    max_per_source 限制单个 PDF 最多贡献的 chunk 数（默认3），
    避免某份高相关 PDF 独占全部参考段落，确保多文档综合参考。

    【权威/规范文档轻微优先】
    std_boost > 0 时，识别为"规范类文档"的 chunk 在排序前将分数减去 std_boost，
    使其在 L2 升序中轻微前移（分数越小越靠前）。
    识别方式（内容优先，文件名作辅助）：
    1. chunk 内容中含有规范文体特征词（任何语言）→ 认定为规范类文档
    2. 内容未命中时，补充检查文件名是否含常见规范体系标识
    boost 值建议 0.05～0.15，过大会压掉真正相关的非规范文档。
    """
    # ── 内容级规范文体特征词（通用，中英文，不绑定任何标准编号）──────────────
    # 优先级：内容命中 > 文件名命中
    # 扩大内容检查窗口到 300 字，覆盖 chunk 开头区域（章节标题+首句通常在此）
    _STD_BODY_KW = (
        # 中文规范文体
        "本标准", "规范性引用文件", "术语和定义", "本文件规定",
        # 英文规范文体（通用，不绑定任何特定标准组织）
        "normative references", "terms and definitions",
        "this document specifies", "this standard specifies",
        "requirements and guidelines", "1 scope",
    )
    # 文件名关键词仅作辅助（仍保留，避免内容开头无特征词时遗漏）
    _STD_KW = ("GB", "ISO", "IEC", "EN ", "ASTM", "PAS", "IPCC", "PEF")

    def _is_std_doc(source: str, content: str) -> bool:
        """
        判断是否为规范/权威文档。
        内容优先：先检查 chunk 正文中是否含有规范文体特征词；
        内容未命中时，补充检查文件名是否含常见规范体系标识。
        任意一项命中即认定，两者均未命中则返回 False。
        """
        # 1. 内容优先：检查前 300 字的规范文体特征词（通用，语言无关）
        content_sample = content[:300].lower()
        if any(kw.lower() in content_sample for kw in _STD_BODY_KW):
            return True
        # 2. chunk 含有章节语义前缀（由 _detect_page_section_heading 注入）
        sec = content.split(']')[0].lstrip('[') if content.startswith('[') else ""
        if sec in ("Terms and Definitions", "Scope", "Normative References",
                   "Requirements", "术语和定义", "范围", "规范性引用"):
            return True
        # 3. 文件名辅助（补漏，不作为主要判断依据）
        src_upper = source.upper()
        if any(kw in src_upper for kw in _STD_KW):
            return True
        return False

    all_results = []  # [(doc, score), ...]
    for vs in vectorstores.values():
        try:
            results = vs.similarity_search_with_score(question, k=k_per_store)
            all_results.extend(results)
        except Exception:
            pass

    # 标准类轻微优先：对标准倾向文档在排序前小幅降低 L2 分数（前移）
    if std_boost > 0:
        boosted = []
        for doc, score in all_results:
            src     = doc.metadata.get("source", "")
            content = doc.page_content
            adj = score - std_boost if _is_std_doc(src, content) else score
            boosted.append((doc, adj))
        all_results = boosted

    # 全局升序排序：L2 距离越小越相关
    all_results.sort(key=lambda x: x[1], reverse=False)

    # 去重（以 page_content 前 80 字为 key）
    seen, unique = set(), []
    for doc, score in all_results:
        key = doc.page_content[:80]
        if key not in seen:
            seen.add(key)
            unique.append((doc, score))

    # 来源多样性控制：按相关度顺序遍历，每个来源最多取 max_per_source 条
    if max_per_source and max_per_source > 0:
        source_counts: dict = {}
        diverse = []
        for doc, score in unique:
            src = doc.metadata.get("source", "")
            cnt = source_counts.get(src, 0)
            if cnt < max_per_source:
                diverse.append((doc, score))
                source_counts[src] = cnt + 1
            if len(diverse) >= top_n:
                break
        return diverse

    return unique[:top_n]


# =============================================================================
# 文档级预筛选（轻量 doc-level shortlist）
# =============================================================================
def _doc_shortlist(vectorstores: dict, question: str, m: int) -> dict:
    """
    在 chunk 级检索之前，先做文档级预排序：
    对每个文档向量库取 k=1 的最优 chunk 分数，按 L2 分数升序排列，
    保留分数最低（最相关）的前 m 个文档，再交给 retrieve_with_scores 做完整检索。

    【适用场景】
    混合主题知识库（如 GaN 论文 + ISO 标准同时存在），中文问题 vs 英文文档时，
    bge-m3 的 doc-level 分数仍能区分主题，优于纯 lexical 字面匹配。

    【降级策略】
    若所有文档的最优 chunk 分数均相同（极少情况），或文档数 <= m，直接返回全部，
    不做筛选，确保不因预筛而丢失相关内容。

    【性能说明】
    每个 vectorstore 做 k=1 查询，FAISS 本地索引延迟可忽略不计；
    若 embedding 走远程 API，N 个文档会增加 N 次额外网络调用，属合理代价。
    """
    if len(vectorstores) <= m:
        return vectorstores  # 文档数不超过 m，直接全返回

    doc_best: dict[str, float] = {}
    for doc_hash, vs in vectorstores.items():
        try:
            results = vs.similarity_search_with_score(question, k=1)
            doc_best[doc_hash] = results[0][1] if results else float("inf")
        except Exception as _e:
            logging.warning("[DocShortlist] 文档 %s 查询失败（%s），记为 inf", doc_hash[:8], _e)
            doc_best[doc_hash] = float("inf")

    # ── 全 inf 降级：所有文档查询均失败 → 回退全库，不做筛选 ──────────────
    valid_scores = [s for s in doc_best.values() if s != float("inf")]
    if not valid_scores:
        logging.warning("[DocShortlist] 所有文档查询均失败（inf），回退全库检索，不做筛选")
        return vectorstores

    # 按 L2 升序，保留前 m 个（分数越小越相关）
    sorted_hashes = sorted(doc_best, key=lambda h: doc_best[h])[:m]
    shortlisted = {h: vectorstores[h] for h in sorted_hashes}

    logging.info(
        "[DocShortlist] %d → %d 文档（最优 L2=%.3f … %.3f）",
        len(vectorstores), len(shortlisted),
        doc_best.get(sorted_hashes[0], 0),
        doc_best.get(sorted_hashes[-1], 0),
    )
    return shortlisted
def rerank_chunks(query: str, candidates: list,
                  siliconflow_key: str, top_n: int = 5) -> tuple[list, bool]:
    """
    用 SiliconFlow rerank 接口对候选段落二次排序。
    candidates：[(doc, score), ...]
    返回 (reranked_list, success)：
    - reranked_list：按 relevance_score **降序**排列的 [(doc, rerank_score), ...]
    - success：True 表示 API 调用成功，False 表示失败（已退化为原始 L2 排序）
    失败时 reranked_list 保持原始 L2 升序，success=False。
    """
    if not siliconflow_key or not candidates:
        return candidates[:top_n], False

    documents = [doc.page_content for doc, _ in candidates]

    try:
        resp = requests.post(
            "https://api.siliconflow.cn/v1/rerank",
            headers={
                "Authorization": f"Bearer {siliconflow_key}",
                "Content-Type":  "application/json",
            },
            json={
                "model":     "BAAI/bge-reranker-v2-m3",
                "query":     query,
                "documents": documents,
                "top_n":     top_n,
            },
            timeout=15,
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
        if not results:
            return candidates[:top_n], False
        reranked = []
        for r in results:
            idx   = r["index"]
            rscore = r["relevance_score"]
            reranked.append((candidates[idx][0], rscore))
        # 显式降序排序：确保最高分（最相关）在前，与 UI "↑越高越相关" 一致
        reranked.sort(key=lambda x: x[1], reverse=True)
        return reranked, True
    except Exception as _rerank_exc:
        # rerank 失败，记录详细原因，退化为原始排序
        _exc_name = type(_rerank_exc).__name__
        _exc_msg  = str(_rerank_exc)[:120]
        logging.warning(
            "[rerank] triggered=True success=False candidates=%d exception=%s msg=%s",
            len(candidates), _exc_name, _exc_msg,
        )
        # 写入模块级变量，供调用处 UI 读取（保持返回签名 (list, bool) 不变）
        import sys
        sys.modules[__name__]._last_rerank_exc = _exc_name
        return candidates[:top_n], False


# =============================================================================
# 证据质量可解释性：chunk 分类 / 智能摘要 / 证据构成统计
# =============================================================================

# ── 各类型判断关键词 ────────────────────────────────────────────────────────
_EV_DEF_KW    = ("术语和定义", "是指", "定义为", "定义：", "定义是",
                 "definition", "means ", "refers to", "is defined")
_EV_SCOPE_KW  = ("本标准规定了", "本文件规定了", "适用于", "不适用于", "本标准适用",
                 "本文件适用", "范围", "this document specifies", "this standard specifies",
                 "specifies principles", "1 scope", "scope\n", "scope:")
_EV_REQ_KW    = ("应当", "不得", "须", "需要", "必须",
                 "shall", "should", "must", "required",
                 "不应", "不宜", "应满足", "应符合", "应遵循", "应按照",
                 "规定了", "要求")
_EV_REF_KW    = ("规范性引用文件", "normative references", "引用标准",
                 "参考文献", "bibliography")
_EV_NOTE_KW   = ("前言", "引言", "注：", "注1", "注2", "说明：",
                 "note:", "foreword", "introduction", "示例")

# 类型标签优先级（从高到低）
# 注意：范围/适用对象 优先于 要求条款，避免英文标准 scope 页因含 "requirements" 被误判
_EV_TYPES = [
    ("定义条款",      _EV_DEF_KW),
    ("范围/适用对象", _EV_SCOPE_KW),
    ("要求条款",      _EV_REQ_KW),
    ("规范性引用",    _EV_REF_KW),
    ("说明性内容",    _EV_NOTE_KW),
]

# 每种类型的 UI 标签（纯文字标签，不用 emoji 以保持视觉统一）
_EV_TYPE_LABELS: dict[str, str] = {
    "定义条款":      "[定义]",
    "要求条款":      "[要求]",
    "范围/适用对象": "[范围]",
    "规范性引用":    "[引用]",
    "说明性内容":    "[说明]",
    "普通段落":      "[正文]",
}

# UI 展示用 emoji + 中文（证据构成统计行）
_EV_TYPE_DISPLAY: dict[str, str] = {
    "定义条款":      "📖 定义条款",
    "要求条款":      "📋 要求条款",
    "范围/适用对象": "🎯 范围",
    "规范性引用":    "🔗 规范性引用",
    "说明性内容":    "💬 说明",
    "普通段落":      "📄 正文",
}


def _is_garbage_sentence(text: str) -> bool:
    """
    检测文本片段是否为脏文本（编号残片、标题页乱码、页眉页脚、PDF 抽取碎片等）。
    判断依据（任一满足即为脏）：
    - 长度过短（< 12 字符）
    - 字母/汉字占比低于 25%（大量数字/标点/空格）
    - 词数少于 3 个（无法构成有意义的句子）
    - 平均词长短于 2.0（乱码特征，如 "3ex. 1p. r1e."）
    - 章节号/点号密集（形如 "3. 1. 1" 或 "1.2.3.4"）
    - 纯大写且词数少（典型页眉，如 "INTERNATIONAL STANDARD ISO"）
    """
    t = text.strip()
    if len(t) < 12:
        return True
    # 字母/汉字占比
    alpha = sum(1 for c in t if c.isalpha() or '\u4e00' <= c <= '\u9fff')
    if alpha / max(len(t), 1) < 0.25:
        return True
    words = t.split()
    if len(words) < 3:
        return True
    avg_wlen = sum(len(w) for w in words) / len(words)
    if avg_wlen < 2.0:
        return True
    # 章节号密集：连续数字+点的模式占比过高（如 "3. 1. 1 Quantification"）
    dot_num_count = len(re.findall(r'\b\d+[\.\s]', t))
    if dot_num_count >= 3 and dot_num_count / max(len(words), 1) > 0.4:
        return True
    # 纯大写英文短文本（典型页眉：ISO 14067:2018(E)、INTERNATIONAL STANDARD 等）
    alpha_words = [w for w in words if w.isalpha()]
    if alpha_words and len(alpha_words) <= 6 and all(w.isupper() for w in alpha_words):
        return True
    # PDF license 水印行（各种格式）
    t_lower = t.lower()
    if ('licensed to' in t_lower and
            ('licence only' in t_lower or 'license only' in t_lower or 'single user' in t_lower)):
        return True
    # "Licensed to J&J / INVISION/..." 格式（短行，以 licensed to 开头，含 /）
    if t_lower.startswith('licensed to') and '/' in t and len(t) < 120:
        return True
    # ISO Store 订单记录行
    if 'iso store order' in t_lower or ('downloaded:' in t_lower and len(t) < 80):
        return True
    if 'copying and networking prohibited' in t_lower:
        return True
    # "© ISO 2006 – All rights reserved 37" 格式版权尾行
    if '©' in t and 'all rights reserved' in t_lower and len(t) < 80:
        return True
    return False


def filter_chunks_for_display(chunks: list, min_keep: int = 0) -> list:
    """
    对 chunks 做质量过滤，移除极端碎片和整体低质量段落。

    三重质量检测（全部通用规则，不依赖特定领域关键词）：
    1. 最小总长度：有效字符不足 80 字 → 拒绝（单行标题/封面页/页眉等）
    2. 整体脏文本：整段被 _is_garbage_sentence 判定为乱码/页眉 → 拒绝
    3. 行级质量：去脏行后有效内容不足 50 字 → 拒绝（极端碎片）

    min_keep：目标保留条数（0 = 不限制）。
    保底策略：优先用通过质量检查的 chunks，不强制补回低质量段落。
    若全部低质量，最多保留前 min(min_keep, 3) 条。
    """
    if not chunks:
        return chunks

    def _is_quality_ok(doc_score) -> bool:
        doc, _ = doc_score
        text = doc.page_content.strip()
        # 1. 最小总长度：不足 80 字直接拒绝（单行标题/页眉/封面页等）
        if len(text) < 80:
            return False
        # 2. 整体脏文本检测
        if _is_garbage_sentence(text):
            return False
        # 3. 行级：去脏行后有效内容不足 50 字
        raw_lines  = [l.strip() for l in text.split('\n') if l.strip()]
        good_lines = [l for l in raw_lines if not _is_garbage_sentence(l)]
        return len(' '.join(good_lines)) >= 50

    good = [c for c in chunks if _is_quality_ok(c)]
    if good:
        return good
    # 极端情况：全部低质量，最多保留前几条
    return chunks[:min(max(min_keep, 1), 3)]


def is_low_value_chunk(text: str) -> bool:
    """
    判断 chunk 是否为低价值内容（目录页、封面页、报告模板、版权/反馈页等），
    用于在送 LLM 前过滤，减少无效上下文干扰。
    返回 True = 低价值，建议过滤。

    识别规则（启发式，保守设计，不误删定义/要求条款）：
    1. 极短内容：有效字符不足 40 个
    2. 模板页：含"（模板）"且有大量空字段行
    3. 封面页：短行占比极高且总字数极少
    4. 目录页：多行以纯数字结尾（页码），占比超过 55%
    5. 版权/反馈/机构说明页：含版权声明、反馈联系方式、机构介绍等无证据价值内容
    """
    stripped = text.strip()
    if len(stripped) < 40:
        return True

    lines = [l.strip() for l in stripped.splitlines() if l.strip()]
    if not lines:
        return True

    # ── 1. 模板页检测 ──────────────────────────────────────────────────────
    has_template_marker = "（模板）" in stripped or "模板）" in stripped
    field_lines = sum(
        1 for l in lines
        if l.endswith("：") or l.endswith(":") or l in ("年", "月", "日", "（盖章）", "（签名）")
    )
    if has_template_marker and field_lines >= 3:
        return True

    # ── 2. 封面页检测 ──────────────────────────────────────────────────────
    short_lines = sum(1 for l in lines if len(l) <= 15)
    if len(lines) >= 4 and short_lines / len(lines) >= 0.80 and len(stripped) < 250:
        return True

    # ── 3. 目录页检测 ──────────────────────────────────────────────────────
    toc_lines = sum(
        1 for l in lines
        if re.search(r'[\u4e00-\u9fff\w]\s*\.{2,}\s*\d+\s*$', l)
        or re.search(r'[\u4e00-\u9fff\w]\s{2,}\d+\s*$', l)
    )
    if len(lines) >= 5 and toc_lines / len(lines) >= 0.55:
        return True

    # ── 4. 版权/反馈/机构说明页检测 ─────────────────────────────────────────
    # 此类页面文字清洁但证据价值极低，不应进入最终参考集合。
    # 检测特征：同时含有"版权/rights reserved"和"反馈/feedback/questions"等标志词
    t_lower = stripped.lower()
    _has_copyright = (
        '© iso' in t_lower or 'all rights reserved' in t_lower
        or '版权所有' in stripped or '©' in stripped
    )
    _has_feedback = (
        'feedback' in t_lower or 'questions on this document' in t_lower
        or 'national standards body' in t_lower or 'www.iso.org/members' in t_lower
        or '意见反馈' in stripped or '请将意见' in stripped
    )
    # 版权+反馈页：两类特征同时出现，且段落短（纯说明性内容）
    if _has_copyright and _has_feedback and len(stripped) < 600:
        return True
    # 纯版权声明页：只有版权声明没有实质内容
    if _has_copyright and len(stripped) < 200:
        return True

    # ── 5. 图注/表注页检测 ───────────────────────────────────────────────────
    # 短文本且主要内容是图注/表注格式（Figure X / 表X / Fig. 等）→ 低价值
    # 这类内容无法提供可用的文字证据，但向量相似度可能意外命中。
    _caption_pats = [
        re.compile(r'^(figure|fig\.?|table|chart)\s*[\d\u2014\-]', re.I),
        re.compile(r'^(图|表|图表)\s*\d+'),
        re.compile(r'^\d+\s*(figure|fig\.?|table)', re.I),
    ]
    _caption_line_n = sum(1 for l in lines if any(p.match(l) for p in _caption_pats))
    # 短段落中出现图注行：整体视为图注页
    if len(lines) <= 6 and _caption_line_n >= 1 and len(stripped) < 300:
        return True
    # 图注行占多数（任意长度）
    if len(lines) >= 2 and _caption_line_n / len(lines) >= 0.60:
        return True

    return False


def _score_query_alignment(candidates: list, question: str) -> list:
    """
    通用 query-to-chunk 对齐评分：从用户问题提取高信息量词，
    对关键词覆盖度低的段落做降权（加分，L2距离语义），提升最终集合与问题的对齐度。

    完全通用实现，不依赖任何特定领域关键词、标准编号或文件名：
    1. 分词：按空白/标点切分，过滤停用词和单字词
    2. 对每条候选统计问题关键词在段落中的覆盖比例
    3. 极低覆盖（≤15%）→ +0.08（明显降权，间接相关/背景段落）
    4. 低覆盖（≤35%）→ +0.04（轻微降权）
    5. 中覆盖（≤55%）→ 不调整
    6. 高覆盖（≥70%）→ -0.03（奖励强对齐）

    跨语言豁免：当问题主要为中文、而 chunk 主要为英文（或反之）时，
    字面覆盖率天然为 0，不反映语义相关性（embedding 已处理跨语言对齐）。
    此时跳过覆盖度惩罚，只保留奖励逻辑，避免误伤跨语言相关文档。
    """
    _STOPWORDS = {
        "的", "了", "在", "是", "和", "与", "或", "及", "对", "从", "到", "中", "有",
        "个", "该", "其", "这", "那", "但", "而", "以", "为", "被", "将", "当",
        "the", "a", "an", "of", "in", "to", "and", "or", "is", "are", "be",
        "this", "that", "with", "for", "on", "at", "by", "from", "as", "it",
        "its", "not", "can", "should", "may", "which", "how", "what", "when",
    }

    raw_words = re.split(r"[\s，。？！、；：「」【】,.?!;'\-/\\]+", question)
    kw_set = {w.lower() for w in raw_words
              if len(w) >= 2 and w.lower() not in _STOPWORDS}

    if not kw_set:
        return candidates

    # ── 中英术语桥接（参数/工艺类中文问题专用）────────────────────────────────
    # 当问题主要为中文时，把常见工艺参数中文词映射到对应英文术语，
    # 加入 kw_set 参与英文 chunk 的覆盖度计算，
    # 使「剂量」能命中英文 chunk 中的 dose/fluence，「退火」能命中 annealing 等。
    # 映射表保持通用，不绑定任何具体领域。
    # 只保留高信息量术语桥接；删除 条件/工艺/速率/压力 等泛义词，
    # 这些词在摘要/讨论/结论页中大量出现，会把低质量段落错误抬高。
    _ZH_EN_BRIDGE = {
        "剂量": ["dose", "fluence"],
        "注入": ["implantation", "implanted", "implant"],
        "退火": ["anneal", "annealing", "annealed"],
        "能量": ["energy"],
        "温度": ["temperature"],
        "时间": ["duration", "time"],
        "浓度": ["concentration"],
    }
    _q_len_bridge = max(len(question), 1)
    _q_zh_ratio_bridge = sum(1 for c in question if '\u4e00' <= c <= '\u9fff') / _q_len_bridge
    if _q_zh_ratio_bridge > 0.30:
        for zh_word, en_words in _ZH_EN_BRIDGE.items():
            if zh_word in question:
                kw_set.update(en_words)

    # ── 跨语言检测 ────────────────────────────────────────────────────────────
    # 判断问题是否主要为中文：中文字符占比 > 30%
    _q_len = max(len(question), 1)
    _q_zh_ratio = sum(1 for c in question if '\u4e00' <= c <= '\u9fff') / _q_len
    _is_zh_question = _q_zh_ratio > 0.30

    # 通用"前言/引言/背景介绍"段落特征检测（与问题词覆盖度结合使用）
    # 不写死任何关键词，只检测结构性特征：段落以标题类内容开头
    _INTRO_PATTERNS = (
        re.compile(r'^#+\s*(introduction|foreword|preface|background|overview|scope|前言|引言|背景|概述|范围)', re.I | re.M),
        re.compile(r'^#\s*\d+\.?\s*(introduction|scope|background)', re.I | re.M),
    )

    adjusted = []
    for doc, score in candidates:
        text       = doc.page_content
        text_lower = text.lower()
        matched    = sum(1 for kw in kw_set if kw in text_lower)
        coverage   = matched / len(kw_set)

        # ── 跨语言豁免：中文问题 vs 英文 chunk（或反之）────────────────────
        # bge-m3 的多语言 embedding 已处理跨语言语义对齐，字面覆盖率不可信。
        # 跨语言时跳过惩罚（只保留高覆盖奖励，如问题含少量英文专业词命中）。
        _t_len = max(len(text), 1)
        _t_zh_ratio = sum(1 for c in text if '\u4e00' <= c <= '\u9fff') / _t_len
        _is_cross_lang = _is_zh_question and _t_zh_ratio < 0.15  # 中文问 vs 英文 chunk

        if _is_cross_lang:
            # 跨语言：仅在有词命中时给轻微奖励，不惩罚低覆盖
            delta = -0.02 if coverage >= 0.30 else 0.0
        elif coverage <= 0.15:
            delta = +0.10   # 极低覆盖 → 显著降权
        elif coverage <= 0.35:
            delta = +0.06   # 低覆盖 → 明显降权
        elif coverage <= 0.55:
            delta = +0.02   # 中低覆盖 → 轻微降权
        elif coverage >= 0.75:
            delta = -0.05   # 高覆盖 → 明显优先
        elif coverage >= 0.60:
            delta = -0.03   # 中高覆盖 → 轻微优先
        else:
            delta = 0.0

        # 前言/引言/方法概述额外降权（覆盖度中等但属于背景性内容，仅同语言时生效）
        if not _is_cross_lang and coverage <= 0.50 and any(p.search(text) for p in _INTRO_PATTERNS):
            delta += 0.04  # 额外降权，让直接条款优先

        adjusted.append((doc, score + delta))

    adjusted.sort(key=lambda x: x[1])
    return adjusted


def _apply_def_q_boost(candidates: list, question: str = "") -> list:
    """
    针对定义/比较/异同类问题，对候选段落按通用维度做二次调分。

    只基于通用内容特征，不依赖特定领域关键词、标准编号或文件名硬编码，
    确保对未来不同知识库、不同问题类型保持通用性。

    维度一：证据类型（定义/范围/要求/说明/正文/引用）
      定义条款    -0.06  最核心，直接命中定义的段落
      范围/适用   -0.04  适用对象、边界说明
      要求条款    -0.03  直接规定，量化要求
      规范性引用  +0.02  引用列表，参考有用但非答案本体
      说明性内容  +0.04  方法论背景，非直接证据
      普通段落    +0.05  通用正文，间接相关

    维度二：采标关系语言（通用标准体系术语，检测于正文内容中）
      含 MOD/IDT/修改采用/等同采用 → -0.04（采标说明是异同类问题核心证据）

    维度三：文档类型（md转写 vs 原始文档）
      engine=="text"（md转写）→ +0.03（原始文档轻微优先）

    所有 delta 保持保守（总计 ≤ 0.10），不超过 std_boost(0.08) 的 1.3 倍。
    """
    _TYPE_BOOST = {
        "定义条款":      -0.06,
        "范围/适用对象": -0.04,
        "要求条款":      -0.03,
        "规范性引用":    +0.02,
        "说明性内容":    +0.04,
        "普通段落":      +0.05,
    }
    # 通用采标关系关键词（ISO/IEC/国标体系通用术语，不限于特定标准编号）
    _ADOPT_KW = (
        "修改采用", "等同采用",
        "MOD)", "(MOD", "MOD\n",
        "IDT)", "(IDT", "IDT\n",
        "modified from", "identical to",
        "is modified from", "is identical to",
    )

    adjusted = []
    for doc, score in candidates:
        engine  = doc.metadata.get("engine", "") or ""
        text    = doc.page_content
        ev_type = classify_chunk_evidence_type(text)
        delta   = _TYPE_BOOST.get(ev_type, 0.0)

        # 采标关系检测（通用：只看正文内容，不看文件名）
        if any(kw in text for kw in _ADOPT_KW):
            delta -= 0.04

        # md转写轻微降权（原始文档在同等分数下轻微优先）
        if engine == "text":
            delta += 0.03

        adjusted.append((doc, score + delta, ev_type))

    adjusted.sort(key=lambda x: x[1])
    return [(doc, score) for doc, score, _ in adjusted]


# 参数/工艺类问题：强/弱信号分离打分
# ── 强信号：明确数字+单位在同一局部窗口内 ───────────────────────────────────
# 只有同时包含数字和单位的明确参数对才算强信号。
# 关键：把原 _PROCESS_INPUT_PAT 中的"纯关键词"部分（dose/fluence/experimental 等）
# 移出，单独作为弱信号——避免"high fluence and low energy"这类无数值的总结语
# 和"25 keV"一样拿到高优先，从而压低结论/总结页被误排到前面的问题。
_PROCESS_STRONG_PAT = re.compile(
    r'(?:'
    # 能量：数字 + keV/MeV（允许科学计数法前缀，如 2×10² keV）
    r'\b\d+(?:\.\d+)?(?:\s*[×x]\s*10[\d\+\-]+)?\s*(?:keV|MeV)\b|'
    # 能量 range 风格：100–400 keV，150 to 200 keV
    r'\b\d+(?:\.\d+)?(?:\s*[×x]\s*10[\d\+\-]+)?\s*[–\-]\s*\d+(?:\.\d+)?(?:\s*[×x]\s*10[\d\+\-]+)?\s*(?:keV|MeV)\b|'
    r'\b\d+(?:\.\d+)?(?:\s*[×x]\s*10[\d\+\-]+)?\s+to\s+\d+(?:\.\d+)?(?:\s*[×x]\s*10[\d\+\-]+)?\s*(?:keV|MeV)\b|'
    # OCR变体：keV/MeV紧跟非数字（无 \b，覆盖 700keVIn 等合并写法）
    r'\d+(?:\.\d+)?(?:\s*[×x]\s*10[\d\+\-]+)?\s*(?:keV|MeV)(?=[^0-9]|$)|'
    # 剂量/fluence：数字 + 面密度单位（cm⁻²）
    r'\b\d+(?:\.\d+)?(?:\s*[×x]\s*10[\d\+\-]+)?\s*'
    r'(?:ions?/cm[²2]?|cm\^?-\s*2|cm-2|cm\s*-\s*2)\b|'
    # 剂量 range 风格：5×10^13 to 1×10^16 cm^-2，OCR 变体：cm22, cm 22, ions/cm2
    r'\b\d+(?:\.\d+)?(?:\s*[×x]\s*10[\d\+\-]+)?\s*[–\-]\s*\d+(?:\.\d+)?(?:\s*[×x]\s*10[\d\+\-]+)?\s*(?:ions?/cm[²2]?|cm\^?-\s*2|cm-2)\b|'
    r'\b\d+(?:\.\d+)?(?:\s*[×x]\s*10[\d\+\-]+)?\s+to\s+\d+(?:\.\d+)?(?:\s*[×x]\s*10[\d\+\-]+)?\s*(?:ions?/cm[²2]?|cm\^?-\s*2|cm-2)\b|'
    r'\b\d+(?:\.\d+)?(?:\s*[×x]\s*10[\d\+\-]+)?\s*(?:ions/cm2|cm22|cm\s+22)\b|'
    # OCR变体：上标合并（1013/1016）+ to连接 + cm紧跟（em-dash U+2212 或普通-）
    # 覆盖：5×1013to1×1016cm−2，1×1016cm−2，700keVInionsatFrangingfrom5×1013to...
    r'\d+[×x]\d{3,5}(?:to\d+[×x]\d{3,5})?\s*cm[\u2212\-]?\s*2\b|'
    r'\d+[×x]\d{3,5}\s*cm[\u2212\-]2\b|'
    # 退火温度+时间在同一短窗口内同现（~60字，确保是同一组工艺条件）
    r'\b\d+\s*(?:°C|℃|K)\b.{0,60}?\b\d+\s*(?:min|sec|s\b|h\b|hour)\b|'
    r'\b\d+\s*(?:min|sec|s\b|h\b|hour)\b.{0,60}?\b\d+\s*(?:°C|℃|K)\b|'
    # 温度列表风格：800, 900 and 1000°C
    r'\b\d+\s*(?:and|,)\s*\d+\s*(?:and\s*)?\d+\s*(?:°C|℃|K)\b'
    r')',
    re.IGNORECASE,
)

# ── 表格特征宽模式：仅用于 rescue pass 进候选池，不用于判断"已明确记录" ───────
# 目标：让含表头单位词（Energy (keV)、Dose (cm^-2)）或参数汇总表（Table I）的
# chunk 进入候选池，即使其中没有 prose exact pair（数字+单位连续出现）。
# 注意：本模式有意宽松，防止误召回时需在 prompt 约束层面拦截（任务 M 预抽取层负责）。
_TABLE_RESCUE_PAT = re.compile(
    r'(?:'
    # Table I/II 后 80 字内提及 energy/dose/fluence/implant（说明是参数汇总表）
    r'[Tt]able\s+[IVX\d]+.{0,80}?(?:energy|dose|fluence|implant)|'
    # 列头单位形式：Energy (keV)、Dose (cm^-2)、fluence (ions/cm)
    r'(?:energy|dose|fluence)\s*\(?\s*(?:keV|MeV|cm\^?-?\s*2|ions?\s*/\s*cm)\s*\)?|'
    # 隐式参数表标题：Implantation parameters/conditions/energy/dose
    r'[Ii]mplantation\s+(?:energy|dose|parameters?|conditions?)|'
    # E_impl 写法（常见于论文表格）
    r'\bE\s*impl\b|'
    # 同一 chunk 内单位词多次出现（≥2 次 keV/MeV/cm^-2），强烈暗示是参数表
    r'(?:(?:keV|MeV|cm\^?-?\s*2|ions?\s*/\s*cm).{0,60}?){2,}(?:keV|MeV|cm\^?-?\s*2|ions?\s*/\s*cm)'
    r')',
    re.IGNORECASE | re.DOTALL,
)

# ── 弱信号：纯关键词提及，主题相关但无具体数值 ──────────────────────────────
# dose/fluence/annealing 等词表明段落方向对，但不代表真的含有可用的工艺参数对。
# 弱信号只给轻微优先，防止"high fluence and low energy"式总结页抢占名额。
_PROCESS_WEAK_PAT = re.compile(
    r'\b(?:dose|fluence|ion\s+dose|implantation\s+dose|implant\s+dose|'
    r'fluence\s+of|implanted\s+with|annealing\s+at|annealed\s+at|'
    r'irradiation|ion\s+beam|ion\s+source|accelerat)\b',
    re.IGNORECASE,
)

# ── 第二层：结果表征参数（中性或轻微降权）────────────────────────────────────
# 这类数值是实验测量结果，与"得到了什么"相关，不等同于工艺输入条件
_RESULT_PARAM_PAT = re.compile(
    r'(?:'
    # 体积浓度（cm⁻³）：是测量结果，不是注入剂量
    r'\b\d+(?:\.\d+)?(?:\s*[×x]\s*10[\d\+\-]+)?\s*(?:cm\^?-\s*3|cm-3|cm\s*-\s*3)\b|'
    # 组分/原子百分比（%）: 通常是结果，不是输入剂量
    r'\b\d+(?:\.\d+)?\s*%\s*(?:In|Ga|Al|N|composition|content|atomic)\b|'
    r'\b(?:In|Ga|Al)\s+content\s+(?:of\s+)?\d+|'
    # 结果性讨论关键词（与方法段区分）
    r'\b(?:concentration\s+of|bandgap|PL\s+peak|photoluminescence|'
    r'hardness|resistivity|conductivity|mobility|carrier\s+density)\b'
    r')',
    re.IGNORECASE,
)

# 论文方法段章节特征（参数题的最优来源）
_METHOD_SECTION_PAT = re.compile(
    r'\b(?:experimental|experiment\b|materials?\s+and\s+methods?|'
    r'sample\s+preparation|implantation\s+conditions?|'
    r'ion\s+implantation|annealing\s+conditions?|procedure)\b',
    re.IGNORECASE,
)


# 论文总结/结论段特征（参数题专用：无明确数值参数对时轻度降权）
# 目的：避免含 "high fluence and low energy" 等定性总结的结论页排到方法段前面。
# 注意：只在 n_strong==0 时生效，含真实参数对的结论段不受影响。
_CONCLUSION_PAT = re.compile(
    r'^[\s\S]{0,200}(?:summary|conclusion|conclusions|discussion|'
    r'in\s+summary|in\s+conclusion|综述|结论|总结|讨论)',
    re.IGNORECASE,
)


def _apply_param_q_boost(candidates: list) -> list:
    """
    针对参数/工艺/实验条件类问题，对候选段落按强/弱信号做三层调分。

    【信号分层说明】
    强信号 — 明确数字+单位对（keV/MeV 能量、cm⁻² 剂量、温度+时间同现）：
      只有原文中真实存在连续的数字+单位组合才算强信号，
      避免"high fluence and low energy"（无具体数值）被误作工艺输入参数。
    弱信号 — 纯关键词提及（dose/fluence/annealing 等）：
      主题方向对，但无具体数值；只给轻微优先，不与强信号等权。
    结果参数 — cm⁻³ 浓度、组分%、bandgap/PL 等：
      实验测量结果，不是工艺输入，无强信号时轻微降权。

    【额外规则】
    方法段加权：含 Experimental/Methods 等章节标志的段落额外 -0.04 优先。
    总结/结论段降权：无明确参数对（n_strong==0）时，结论/摘要页降权，
      防止"in summary, high fluence was used"式段落抢占方法段名额。
      若候选集中存在含强信号的 chunk，summary 页降权幅度提高到 +0.08，
      确保强信号 chunk 必然排在无强信号的 summary 前面。

    所有 delta 保守（上限 ≤ 0.18），不越过 rerank 的调整量级。
    """
    # ── 预扫描：候选集中是否存在含强信号的 chunk ─────────────────────────
    _has_strong_elsewhere = any(
        len(_PROCESS_STRONG_PAT.findall(d.page_content)) >= 1
        for d, _ in candidates
    )

    adjusted = []
    for doc, score in candidates:
        text = doc.page_content

        n_strong  = len(_PROCESS_STRONG_PAT.findall(text))
        n_weak    = len(_PROCESS_WEAK_PAT.findall(text))
        n_result  = len(_RESULT_PARAM_PAT.findall(text))
        is_method = bool(_METHOD_SECTION_PAT.search(text[:600]))

        # ── 强信号：明确数字+单位参数对 ─────────────────────────────────────
        if n_strong >= 3:
            delta = -0.10   # 多个明确参数对：强力优先
        elif n_strong >= 2:
            delta = -0.07   # 明显参数密集
        elif n_strong >= 1:
            delta = -0.05   # 有明确参数对
        # ── 弱信号：纯关键词，主题相关但无具体数值 ──────────────────────────
        elif n_weak >= 2:
            delta = -0.02   # 方向对但无数值，轻微优先
        elif n_weak >= 1:
            delta = -0.01
        else:
            # 无工艺信号，看结果参数情况
            if n_result >= 3:
                delta = +0.05   # 浓度/组分页，轻微降权
            elif n_result >= 1:
                delta = +0.02
            else:
                delta = +0.03   # 纯概念段

        # ── 论文方法段额外加权（叠加）──────────────────────────────────────
        if is_method:
            delta -= 0.04

        # ── 总结/结论段降权（仅当无明确参数对时生效）────────────────────────
        # 若候选集中有强信号 chunk 存在，summary 页降权幅度加倍（+0.08 vs +0.04），
        # 确保含明确参数对的 chunk 必然排在无参数值的 summary/conclusion 页前面。
        if n_strong == 0 and _CONCLUSION_PAT.search(text):
            delta += 0.08 if _has_strong_elsewhere else 0.04

        adjusted.append((doc, score + delta))

    adjusted.sort(key=lambda x: x[1])
    return adjusted


def _fmt_score(score: float, is_rerank: bool) -> str:
    """
    自适应精度格式化分数显示。
    rerank 分（较小，通常 0~1 之间）：根据数值大小自动选择小数位数；
    向量 L2 距离（通常 0.5~1.5）：固定 3 位小数。
    """
    if not is_rerank:
        return f"{score:.3f}"
    # rerank 分自适应：小于 0.01 时显示 4 位，更小时用科学计数法
    if score >= 0.1:
        return f"{score:.3f}"
    elif score >= 0.001:
        return f"{score:.4f}"
    elif score > 0:
        return f"{score:.2e}"
    else:
        return "0.000"


def classify_chunk_evidence_type(text: str) -> str:
    """
    对 chunk 文本做轻量关键词分类，返回证据类型标签。
    优先级：定义条款 > 范围/适用对象 > 要求条款 > 规范性引用 > 说明性内容 > 普通段落。
    只检查前 400 字（标题/定义通常在段落开头），避免误判长段落末尾无关字词。
    """
    sample      = text[:400].lower()
    sample_orig = text[:400]
    for ev_type, kws in _EV_TYPES:
        for kw in kws:
            if kw.lower() in sample or kw in sample_orig:
                return ev_type
    return "普通段落"


# =============================================================================
# 建索引阶段：chunk 结构化元数据标注
# =============================================================================
# 注意：_annotate_chunk_metadata 定义于此（依赖 _EV_* 常量），
# 但被 build_index() 调用（定义在前面）。Python 在运行时解析函数引用，
# 只要该函数在 build_index 首次被调用前已完成定义即可，模块顺序加载保证这一点。

def _annotate_chunk_metadata(text: str) -> dict:
    """
    对 chunk 文本做轻量结构标注，生成建索引阶段的通用元数据。

    完全基于通用启发式规则，不依赖任何特定领域关键词、标准编号或文件名。

    返回 dict:
      section_role : str   - chunk 在文档中的结构角色
                             可取值：定义/要求/范围/示例/图注表注/前言背景/版权说明/规范性引用/普通正文
      noise_flags  : str   - 逗号分隔的噪声标记（空字符串表示无噪声）
                             可取值：watermark_like / caption_like / footer_like /
                                     url_dense / short_mixed_noise
      noise_ratio  : float - 估计的噪声内容占比（0.0~1.0）
    """
    t       = text.strip()
    t_lower = t.lower()
    lines   = [l.strip() for l in t.splitlines() if l.strip()]

    # ── noise_flags 检测 ────────────────────────────────────────────────────
    flags = []

    # 1. 水印行（各种格式的购买水印）
    if 'licensed to' in t_lower and (
            'licence only' in t_lower or 'license only' in t_lower
            or 'single user' in t_lower):
        flags.append('watermark_like')
    # "Licensed to J&J / INVISION/..." 格式（以 licensed to 开头，含 /，短行）
    if any(
        l.lower().startswith('licensed to') and '/' in l and len(l) < 120
        for l in lines
    ):
        flags.append('watermark_like')
    if any('iso store order' in l.lower() or 'downloaded:' in l.lower() for l in lines):
        flags.append('watermark_like')
    if 'copying and networking prohibited' in t_lower:
        flags.append('watermark_like')

    # 2. URL 密集（裸 URL 2+ 个，或 1 个且文本极短）
    _url_count = len(re.findall(r'https?://\S{5,}', t))
    if _url_count >= 2 or (_url_count >= 1 and len(t) < 300):
        flags.append('url_dense')

    # 3. 图注/表注型
    _cap_pats = [
        re.compile(r'^(figure|fig\.?|table|chart)\s*[\d\u2014\-]', re.I),
        re.compile(r'^(图|表|图表)\s*\d+'),
        re.compile(r'^\d+\s*(figure|fig\.?|table)', re.I),
    ]
    _cap_line_n = sum(1 for l in lines if any(p.match(l) for p in _cap_pats))
    if (_cap_line_n >= 1 and len(lines) <= 6 and len(t) < 350) or \
       (len(lines) >= 2 and _cap_line_n / len(lines) >= 0.55):
        flags.append('caption_like')

    # 4. 页脚残留（版权行/纯页码行/标准文号行混入正文）
    _footer_pats = [
        re.compile(r'©\s*(iso|iec|bsi|ansi|\d{4})', re.I),
        re.compile(r'all rights reserved', re.I),
        re.compile(r'^\s*iso\s*\d{4,5}[:\-]\d{4}', re.I),
        re.compile(r'^\d{1,4}\s*$'),           # 纯页码行
    ]
    _footer_line_n = sum(1 for l in lines if any(p.search(l) for p in _footer_pats))
    if _footer_line_n >= 1 and len(t) < 500:
        flags.append('footer_like')

    # 5. 短混合噪声（字母/汉字占比过低）
    _alpha_ratio = sum(
        1 for c in t if c.isalpha() or '\u4e00' <= c <= '\u9fff'
    ) / max(len(t), 1)
    if _alpha_ratio < 0.32 and len(t) > 30:
        flags.append('short_mixed_noise')

    # ── section_role 推断 ────────────────────────────────────────────────────
    # 图注/版权 → 优先判结构性角色（与证据类型无关）
    if 'caption_like' in flags:
        role = "图注表注"
    elif ('footer_like' in flags or 'watermark_like' in flags) and len(t) < 400:
        role = "版权说明"
    else:
        # 利用已有 _EV_* 常量做轻量关键词匹配（只看前 500 字）
        sample     = t[:500].lower()
        sample_raw = t[:500]
        if any(kw.lower() in sample or kw in sample_raw for kw in _EV_DEF_KW):
            role = "定义"
        elif any(kw.lower() in sample or kw in sample_raw for kw in _EV_SCOPE_KW):
            role = "范围"
        elif any(kw.lower() in sample or kw in sample_raw for kw in _EV_REQ_KW):
            role = "要求"
        elif any(kw.lower() in sample or kw in sample_raw for kw in _EV_REF_KW):
            role = "规范性引用"
        elif any(kw.lower() in sample or kw in sample_raw for kw in _EV_NOTE_KW):
            role = "前言背景"
        else:
            role = "普通正文"

    # ── noise_ratio 估算 ────────────────────────────────────────────────────
    if not flags:
        noise_ratio = 0.0
    else:
        # 结构性噪声行占比 × 加权
        noisy_lines = _footer_line_n + (_cap_line_n if 'caption_like' in flags else 0)
        line_noise  = noisy_lines / max(len(lines), 1)
        # 每个 flag 基础贡献 0.15，叠加不超过 0.7
        flag_base   = min(len(flags) * 0.15, 0.70)
        noise_ratio = round(min(1.0, line_noise * 0.5 + flag_base), 2)

    return {
        "section_role": role,
        "noise_flags":  ",".join(flags),
        "noise_ratio":  noise_ratio,
    }


def _apply_metadata_boost(candidates: list) -> list:
    """
    基于 chunk 建索引阶段标注的元数据（section_role / noise_flags / noise_ratio），
    对候选段落做轻量结构化降权。

    适用于所有问题类型（通用规则，不绑定任何领域关键词）。
    在 _score_query_alignment 之后调用，可与 _apply_def_q_boost 叠加使用。

    分数语义：L2 距离，delta > 0 = 降权（排后），delta < 0 = 优先（排前）。

    降权规则：
    - watermark_like flag   : +0.08（购买水印混入正文，应彻底压制）
    - caption_like flag     : +0.07（图注/表注，无可用文字证据）
    - footer_like flag      : +0.05（版权行/页码行混入正文）
    - url_dense flag        : +0.04（URL 密集，内容价值低）
    - short_mixed_noise flag: +0.03（字符组成混乱）
    - section_role=版权说明  : +0.06（补充：整体为版权说明类）
    - section_role=图注表注  : +0.06（补充：整体为图注类）
    - section_role=前言背景  : +0.02（轻微降权，非直接证据）
    - noise_ratio > 0.5     : +0.04（高噪声比例叠加惩罚）
    - noise_ratio > 0.3     : +0.02

    总 delta 上限 +0.18（保留最后的召回保底，避免因误判完全排除重要段落）。
    """
    _FLAG_DELTA: dict[str, float] = {
        'watermark_like':    +0.08,
        'caption_like':      +0.07,
        'footer_like':       +0.05,
        'url_dense':         +0.04,
        'short_mixed_noise': +0.03,
    }
    _ROLE_DELTA: dict[str, float] = {
        "版权说明": +0.06,
        "图注表注": +0.06,
        "前言背景": +0.02,
        "规范性引用": +0.01,
    }
    _MAX_DELTA = +0.18

    adjusted = []
    for doc, score in candidates:
        meta  = doc.metadata
        delta = 0.0

        # 基于 noise_flags（旧索引无此字段时静默跳过，不影响已有索引）
        flags_str = meta.get("noise_flags", "")
        if flags_str:
            for flag, d in _FLAG_DELTA.items():
                if flag in flags_str:
                    delta += d

        # 基于 section_role
        role = meta.get("section_role", "")
        if role:
            delta += _ROLE_DELTA.get(role, 0.0)

        # 基于 noise_ratio
        noise_ratio = meta.get("noise_ratio", 0.0)
        if noise_ratio > 0.5:
            delta += 0.04
        elif noise_ratio > 0.3:
            delta += 0.02

        # 上限保护：即使 chunk 很脏，也不完全"排出"视野
        delta = min(delta, _MAX_DELTA)

        adjusted.append((doc, score + delta))

    adjusted.sort(key=lambda x: x[1])
    return adjusted


def build_chunk_evidence_summary(text: str, ev_type: str, max_chars: int = 280) -> str:
    """
    为 chunk 生成智能摘要，优先提取信息密度最高的 1~2 句。

    改进策略（v2）：
    1. 先按换行分割，过滤脏行（纯编号/标题页残片/乱码）。
    2. 用不截断小数点/章节号的正则断句（不在数字后的句点处切分）。
    3. 定义/要求类：优先包含关键词的句子。
    4. 全部候选为脏文本时：回退到原始截断。
    5. 原始截断也是脏文本时：返回"质量提示"。
    """
    if len(text) <= max_chars:
        if _is_garbage_sentence(text):
            return "（该段文本质量较低，可能为标题页/页眉/乱码，建议展开查看完整内容）"
        return text

    # ── Step 1：按行分割，过滤脏行 ──────────────────────────────────────────
    raw_lines  = [l.strip() for l in text.split('\n') if l.strip()]
    good_lines = [l for l in raw_lines if not _is_garbage_sentence(l)]

    # ── Step 2：将干净行合并后断句（不在数字后的点处切分） ────────────────
    # 正则说明：句末标点需满足"前面不是数字"，避免切断 "3.1" "ISO 14067:2018(E)" 等
    combined = ' '.join(good_lines) if good_lines else text
    raw_sents = re.split(r'(?<![0-9])[。！？!?](?=\s|$)', combined)
    sentences  = [s.strip() for s in raw_sents if s.strip()]
    good_sents = [s for s in sentences if not _is_garbage_sentence(s)]

    # ── Step 3：定义/要求类优先找含关键词的句子 ─────────────────────────────
    if ev_type in ("定义条款", "要求条款") and good_sents:
        priority_kws = _EV_DEF_KW + _EV_REQ_KW
        for sent in good_sents:
            sl = sent.lower()
            if any(kw.lower() in sl or kw in sent for kw in priority_kws):
                if len(sent) <= max_chars:
                    idx = good_sents.index(sent)
                    out = sent
                    if idx + 1 < len(good_sents):
                        nxt = good_sents[idx + 1]
                        if len(out) + len(nxt) + 1 <= max_chars:
                            out = out + " " + nxt
                    return out
                return sent[:max_chars] + "…"

    # ── Step 4：通用策略，取前 1~2 个干净句子 ──────────────────────────────
    if good_sents:
        result = ""
        for sent in good_sents[:3]:
            candidate = (result + " " + sent).strip() if result else sent
            if len(candidate) <= max_chars:
                result = candidate
            else:
                if not result:
                    result = sent[:max_chars] + "…"
                break
        if result:
            return result

    # ── Step 5：干净行直接拼接（句子断句失败时）────────────────────────────
    if good_lines:
        result = ""
        for line in good_lines[:3]:
            candidate = (result + " " + line).strip() if result else line
            if len(candidate) <= max_chars:
                result = candidate
            else:
                if not result:
                    result = line[:max_chars] + "…"
                break
        if result:
            return result

    # ── Step 6：最终回退，原始截断 ──────────────────────────────────────────
    raw_fallback = text[:max_chars]
    if _is_garbage_sentence(raw_fallback):
        return "（该段文本质量较低，建议展开查看完整内容）"
    return raw_fallback + "…"


def summarize_evidence_mix(chunks: list) -> dict:
    """
    对本次检索结果的证据类型结构做统计。
    返回 {
        "counts":       {"定义条款": N, ...},   # 各类型数量（只含非零项）
        "has_direct":   bool,                   # 是否含定义/要求条款
        "summary_line": str,                    # 一句话人读摘要（用于 caption）
    }
    """
    counts: dict[str, int] = {}
    for doc, _ in chunks:
        ev_type = classify_chunk_evidence_type(doc.page_content)
        counts[ev_type] = counts.get(ev_type, 0) + 1

    has_direct = counts.get("定义条款", 0) + counts.get("要求条款", 0) > 0

    parts = []
    for ev_type, _ in _EV_TYPES:
        n = counts.get(ev_type, 0)
        if n:
            parts.append(f"{_EV_TYPE_DISPLAY[ev_type]} ×{n}")
    if counts.get("普通段落", 0):
        parts.append(f"{_EV_TYPE_DISPLAY['普通段落']} ×{counts['普通段落']}")
    summary_line = "  ".join(parts) if parts else "（无检索结果）"

    return {
        "counts":       {k: v for k, v in counts.items() if v > 0},
        "has_direct":   has_direct,
        "summary_line": summary_line,
    }



# =============================================================================
# 会话管理（sessions/ 目录，每次启动独立文件）
# =============================================================================
def init_session_file() -> Path:
    """为本次启动生成一个独立的会话文件路径。"""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return SESSION_DIR / f"session_{ts}.jsonl"

def load_session(session_file: Path) -> list[dict]:
    if not session_file.exists():
        return []
    history = []
    with open(session_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    history.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return history

def save_message_to_session(session_file: Path, role: str, content: str):
    record = {
        "role":    role,
        "content": content,
        "ts":      datetime.now().isoformat(timespec="seconds"),
    }
    with open(session_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

def clear_session(session_file: Path):
    if session_file.exists():
        session_file.unlink()
    st.session_state.messages = []
    st.session_state.chunks_history = []   # 参考段落缓存同步清空
    st.session_state.answer_meta_history = []  # 证据元数据同步清空


def list_sessions() -> list[Path]:
    """
    列出 sessions/ 目录下所有 jsonl 文件，按修改时间倒序（最新在前）。
    """
    files = sorted(
        SESSION_DIR.glob("*.jsonl"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return files


def export_messages_as_markdown(
    messages: list[dict],
    provider_name: str,
    model_name: str,
    meta_history: list | None = None,
    chunks_history: list | None = None,
) -> str:
    """
    将当前对话导出为 Markdown 字符串。
    meta_history：与 messages 中 assistant 消息对应的证据元数据列表，
    若提供则在每条助手回答前插入精简版证据说明。
    chunks_history：对应的参考段落列表（[(doc, score), ...] 的列表），
    若提供则在每条助手回答前附加参考段落原文（用于回查来源）。
    """
    ts  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# 知识库问答 · 对话记录",
        "",
        f"- **导出时间**：{ts}",
        f"- **Provider**：{provider_name}",
        f"- **模型**：{model_name}",
        f"- **消息数**：{len(messages)}",
        "",
        "---",
        "",
    ]
    _meta_iter   = iter(meta_history or [])
    _chunks_iter = iter(chunks_history or [])
    for msg in messages:
        role    = msg["role"]
        content = msg["content"]
        ts_str  = msg.get("ts", "")
        if role == "user":
            lines.append(f"## 🙋 用户  {ts_str}")
            lines.append("")
            lines.append(content)
        else:
            lines.append(f"## 🤖 助手  {ts_str}")
            lines.append("")
            # 精简版证据说明（仅助手消息）
            meta = next(_meta_iter, None)
            if meta:
                _cred = meta.get("cred_line", "")
                _ev   = meta.get("ev_summary", "")
                if _cred:
                    lines.append(f"> {_cred}")
                if _ev:
                    lines.append(f"> {_ev}")
                if _cred or _ev:
                    lines.append("")
            # 参考段落（可选，按用户开关决定是否包含）
            _cks_item = next(_chunks_iter, None)
            if _cks_item:
                # chunks_history 存储格式：(chunks_list, rerank_used) 元组，或 None
                _cks = _cks_item[0] if isinstance(_cks_item, tuple) else _cks_item
                if _cks:
                    lines.append("**参考段落：**")
                    lines.append("")
                    for _ci, (_cdoc, _cscore) in enumerate(_cks, 1):
                        _src  = _cdoc.metadata.get("source", "")
                        _pg   = _cdoc.metadata.get("page", "")
                        _text = _cdoc.page_content[:400] + ("…" if len(_cdoc.page_content) > 400 else "")
                        lines.append(f"**[{_ci}] {_src} · 第 {_pg} 页**")
                        lines.append("")
                        lines.append(_text)
                        lines.append("")
                    lines.append("---")
                    lines.append("")
            lines.append(content)
        lines.append("")
        lines.append("---")
        lines.append("")
    return "\n".join(lines)


# =============================================================================
# Prompt 构建
# =============================================================================
# 尾部模型标注的正则，用于从历史消息中剥离元数据（避免送给 LLM 时造成双重标注）
_MODEL_TAG_RE = re.compile(r"\n\n---\n\*模型：[^\n]+\*\s*$", re.MULTILINE)



def _strip_model_tag(content: str) -> str:
    """去除 assistant 历史消息末尾的模型标注，仅用于构建 LLM 上下文，不影响展示。"""
    return _MODEL_TAG_RE.sub("", content).rstrip()


def _truncate_chunk(text: str, max_chars: int) -> str:
    """截断单个参考段落到指定字符数，保留完整句子风格。"""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "…"


# 定义/比较类问题关键词，命中时触发结构化回答模板
_DEF_COMPARE_KEYWORDS = (
    # 定义/解释类
    "定义", "定義", "是什么", "是什麼", "什么是", "什麼是",
    "如何定义", "如何定義", "怎么定义", "区别", "區別",
    # 比较/异同类
    "异同", "異同", "比较", "比較", "差异", "差異",
    "不同", "是否规定", "是否規定", "有无规定", "有無規定",
    "有没有规定", "是否要求", "是否包含", "是否涵盖",
    # 原则/规定/准则类（新增）
    "原则", "原則", "准则", "準則", "规范", "規範",
    "规则", "規則", "依据", "依據", "标准要求",
    "principle", "criterion", "criteria", "guideline", "guidelines",
)

# 参数/工艺/实验条件类问题关键词，命中时触发参数抽取模板 + 自动 rerank
# 通用设计：不绑定任何特定领域（GaN/碳足迹等），覆盖所有涉及量化参数的问题类型
_PARAM_KEYWORDS = (
    # 中文通用参数词
    "能量", "剂量", "温度", "压力", "时间", "浓度", "尺寸", "速率",
    "条件", "参数", "工艺", "推荐方案", "实验条件", "工艺条件",
    "注入方案", "操作条件", "方案推荐",
    # 英文单位/技术词（通用，不绑定特定领域）
    "keV", "MeV", " eV", "°C", "cm-2", "cm²", "ions/", "nm ", " nm",
    " min", " sec", " MPa", " GPa", " kPa",
)


def build_messages(
    question: str,
    chunks: list,
    history: list[dict],
    max_history: int = 20,
    chunk_max_chars: int = 800,
    param_evidence: str = "",
) -> list[dict]:
    """
    chunks: [(doc, score), ...]
    history: 当前会话消息列表（不含本条问题）
    max_history: 传入 LLM 的最近历史条数上限（Groq 等有 TPM 限制的 provider 应缩短）
    chunk_max_chars: 单个参考段落截断字符数（Groq 等可传入更小值减少 token 消耗）
    param_evidence: 程序预抽取到的参数证据字符串（参数题专用，空字符串表示无）
    """
    if chunks:
        parts = []
        for i, (doc, score) in enumerate(chunks, 1):
            body = _truncate_chunk(doc.page_content, chunk_max_chars)
            parts.append(
                f"【段落{i} · {doc.metadata['source']} 第{doc.metadata['page']}页"
                f" · 排序分{score:.3f}】\n{body}"
            )
        context    = "\n\n---\n\n".join(parts)
        # 若有程序预抽取的参数证据，插在 RAG 段落之前，帮助 LLM 不遗漏已存在的数值
        _evidence_prefix = (
            f"\n\n【程序预检测到的参数证据（来自下方段落的规则扫描，供参考）】\n"
            f"{param_evidence}\n"
            f"【以上为程序预检测结果，请结合下方原始段落核实后使用】\n"
        ) if param_evidence else ""
        rag_section = (
            "\n\n【以下是从知识库中检索到的相关段落，请优先基于这些内容回答】\n\n"
            + _evidence_prefix
            + context
        )
    else:
        rag_section = ""

    # 检测问题类型，用于决定是否附加结构化模板要求
    # 参数类优先级高于定义/比较类（更具体，两者同时命中时用参数模板）
    _is_param      = any(kw in question for kw in _PARAM_KEYWORDS)
    _is_def_compare = (not _is_param) and any(kw in question for kw in _DEF_COMPARE_KEYWORDS)

    # ── 结构化模板（按问题类型选择）────────────────────────────────────
    if _is_param:
        # 参数/工艺/实验条件类：强制先列文献中已有数值，再分析，最后补充推断
        structured_template = (
            "\n\n【本题涉及实验参数、工艺条件或技术推荐，请严格按以下结构回答】\n\n"
            "### ① 检索段落中已明确记录的参数/条件\n"
            "直接列出段落里出现的**具体数值**（能量、剂量、温度、时间等），"
            "每项参数注明来源（文件名 + 页码）。\n"
            "**重要：不得以「未找到直接参数」跳过此节**——"
            "即使只有部分数值，也必须逐项列出；数值藏在段落中间也要提取出来。\n\n"
            "**【数值约束 — 最高优先级】**\n"
            "①节列出的每个参数必须是原文中**连续出现的数字+单位组合**"
            "（例如原文中确实出现\"25 keV\"或\"5×10¹⁵ cm⁻²\"这样的连续字符串）。\n"
            "- 严禁把不同句子或段落中的数字与单位拼合成参数对\n"
            "- 严禁把剂量/浓度前缀数字与其他位置出现的能量单位（keV）组合\n"
            "- 如果一个数字旁边没有明确单位，或单位来自其他句子，**不得写成已确认的参数**\n\n"
            "**【关键区分】工艺输入参数 vs 实验结果参数**：\n"
            "- 工艺输入参数（如能量 keV、剂量 ions/cm²、退火温度+时间）= 用户想要的答案，须优先列出\n"
            "- 实验结果参数（如浓度 cm⁻³、组分 %、PL 峰、硬度）= 实验测量结果，**不能替代剂量/能量作答**\n"
            "- 若检索段落中仅有浓度或组分数据而无注入剂量，必须在此明确标注：「该值为实验结果浓度，非注入剂量」\n\n"
            "### ② 对以上数值的整理与评估\n"
            "说明这些数值属于「文献报道的实验条件」还是「可推广的推荐值」，"
            "如有多篇文献报道，指出各自的参数差异及可能原因。\n\n"
            "### ③ 合理补充（若仍有参数缺口）\n"
            "对检索段落中确实未出现的参数，用「根据相关段落推断」「通常认为」等措辞明确标注，"
            "给出有信息量的估算范围，说明推断依据。"
        )
    elif _is_def_compare:
        structured_template = (
            "\n\n【本题涉及定义、比较或规定，请按以下三段结构回答。"
            "优先充分回答用户问题，再说明证据边界】\n\n"
            "### ① 检索段落中可以直接支持的内容\n"
            "引用段落中明确出现的定义条款或直接结论，注明来源（文件名 + 页码）。"
            "尽量说出能说的内容；若关键定义未见于检索段落，在②中补充说明。\n\n"
            "### ② 基于相关段落的合理补充\n"
            "在①的基础上，充分整理相关段落隐含的信息，并结合专业背景做有限分析。\n"
            "推断性内容用「根据相关段落推断」「通常认为」「可能」等措辞明确标注；\n"
            "这一部分应有实质性内容，不要仅用一两句话带过。\n\n"
            "### ③ 建议回查原文的部分\n"
            "简明列出仍需核查原文的问题，指出具体标准和章节。"
        )
    else:
        structured_template = ""

    system_content = (
        "你是一位专业的文档问答助手，基于知识库中的文档内容回答用户问题。\n\n"

        "【核心约束 — 证据使用规则，优先级最高】\n"
        "A. 以下内容可以作为「已确认事实」直接输出，并注明来源（文件名 + 页码）：\n"
        "   - 标准/规范/法规中的明确定义条款、要求条款、结论条款\n"
        "   - 论文/报告中明确给出的实验参数（如能量、剂量、温度、尺寸、时间等数值）\n"
        "   - 论文/报告中明确记录的实验结果、测量值、工艺条件\n"
        "   - 专利中明确描述的工艺步骤和参数范围\n"
        "B. 推断性内容必须使用「根据相关段落推断」「可能」「通常认为」等措辞，"
        "与直接证据在格式上明确区分。\n"
        "C. 不得把推断写成已确认事实，也不得捏造原文中不存在的数值或规定细节。\n"
        "D. 严禁使用「搜索结果1」「搜索结果2」「[1]」「[2]」等编号式伪引用——"
        "只能引用实际检索到的段落，并注明文件名和页码。\n\n"

        "【回答规范】\n"
        "1. 优先基于检索到的段落回答，并注明信息来源（文件名 + 页码）\n"
        "2. 若检索段落仅提供背景信息而非直接答案，应充分整理这些背景信息，\n"
        "   并在「合理补充」部分结合知识给出有信息量的分析，\n"
        "   清楚标注哪些来自检索段落、哪些是补充推断；\n"
        "   不要因为未命中直接条款就只输出极短的结论和回查建议\n"
        "3. 回答应有实质信息量：充分展开各要点，避免过于简短的泛泛结论\n"
        "4. 【格式要求】请使用纯 Markdown 格式输出，不要输出任何 HTML 标签"
        "（包括 <br>、<p>、<b> 等），列表请用 Markdown 的 - 或数字序号格式"
        f"{structured_template}"
        f"{rag_section}"
    )

    # 取最近 max_history 条历史，并对 assistant 消息剥离模型标注元数据
    recent   = history[-max_history:] if len(history) > max_history else history
    messages = [{"role": "system", "content": system_content}]
    for m in recent:
        c = _strip_model_tag(m["content"]) if m["role"] == "assistant" else m["content"]
        messages.append({"role": m["role"], "content": c})
    messages.append({"role": "user", "content": question})
    return messages


# =============================================================================
# 输出文本规范化
# =============================================================================
def clean_llm_output(text: str) -> str:
    """
    Clean model output artifacts, normalise to pure Markdown.
    - <think>...</think> blocks (and orphan tags) stripped — reasoning model bleed
    - <br>/<br/>/<br /> -> newline
    - Common inline/block HTML tags stripped
    - 3+ consecutive blank lines collapsed to 2
    """
    # Strip <think>...</think> blocks (may be multi-line; some models leak chain-of-thought)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    # Strip any orphan <think> or </think> tags left over
    text = re.sub(r"</?think>", "", text, flags=re.IGNORECASE)
    # Strip model-echoed warning blockquotes（模型有时会把系统提示里的警告格式原样写进正文）
    # 代码已在 _response_prefix 里统一添加这类提示，正文里的属于重复噪音
    text = re.sub(
        r"^>\s*⚠️\s*\*\*【(?:参考提示|重要提示)】\*\*.*$",
        "", text, flags=re.MULTILINE,
    )
    # <br> variants -> newline
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    # Strip common inline/block HTML tags (conservative, avoids < in math expressions)
    text = re.sub(
        r"</?(?:p|b|i|u|em|strong|span|div|li|ul|ol|h[1-6])\b[^>]*>",
        "", text, flags=re.IGNORECASE,
    )
    # Collapse 3+ consecutive blank lines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# =============================================================================
# LLM 流式调用
# =============================================================================
def stream_llm(client: OpenAI, model: str, messages: list[dict], max_tokens: int = 2000):
    """
    流式生成，逐 token yield 文本内容。
    最后依次 yield 两个诊断 sentinel（调用方用 isinstance(token, tuple) + continue 跳过）：
      ("__REASONING_FLAG__", bool)  —— 有 reasoning_content 且无 content（仅用于诊断）
      ("__FINISH_REASON__", reason) —— finish_reason；"length" 表示被 max_tokens 截断

    【reasoning_content 处理策略】
    部分推理模型（如智谱 GLM-4.7-flash）将全部输出放在 delta.reasoning_content，
    delta.content 始终为空。对于 QwQ / R1 等模型，reasoning_content 是思维链，
    content 是最终答案，两者都会出现。
    处理方式：缓冲 reasoning_content，仅在流结束时 _has_content=False 才 flush
    作为正文输出，确保 GLM-4.7-flash 等模型能正常显示回答。
    若 content 已出现，reasoning_buffer 被丢弃（QwQ/R1 场景：只展示最终答案）。
    """
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        stream=True,
        max_tokens=max_tokens,
        temperature=0.3,
    )
    _finish_reason    = None
    _has_content      = False
    _has_reasoning    = False
    _reasoning_buffer: list[str] = []  # 缓冲 reasoning_content，流结束后按需 flush

    for chunk in stream:
        if chunk.choices:
            choice = chunk.choices[0]
            _delta = choice.delta
            if _delta.content:
                _has_content = True
                _reasoning_buffer = []  # 有正文 → 丢弃 reasoning buffer（QwQ/R1 场景）
                yield _delta.content
            elif not _has_content and getattr(_delta, "reasoning_content", None):
                _has_reasoning = True
                _reasoning_buffer.append(_delta.reasoning_content)
                # 不立即 yield：等流结束确认无 content 再决定是否输出
            if choice.finish_reason:
                _finish_reason = choice.finish_reason

    # 若全程无 content 但有 reasoning buffer（GLM-4.7-flash 等）：
    # 不再直接 flush 为正文。reasoning_content 是模型内部思考过程，
    # 直接展示会误导用户（如输出"分析用户请求/起草回答/自我修正"等内容）。
    # 通过 __REASONING_CONTENT__ 哨兵把文本传给调用方，由调用方决定补救策略。
    if not _has_content and _reasoning_buffer:
        yield ("__REASONING_CONTENT__", "".join(_reasoning_buffer))

    # REASONING_FLAG：仅在 reasoning_content 参与了输出时为 True（用于诊断标注）
    yield ("__REASONING_FLAG__", _has_reasoning and not _has_content)
    yield ("__FINISH_REASON__", _finish_reason or "stop")


def call_llm_nonstream(
    client: OpenAI,
    model: str,
    messages: list[dict],
    max_tokens: int = 1500,
) -> tuple[str, str, str, bool]:
    """
    非流式调用 LLM，返回 (text, finish_reason, err_summary, has_reasoning)。
    has_reasoning: reasoning_content 被用作 fallback 正文（GLM-4.7-flash 等推理模型）。
    仅用于 Ollama Cloud 流式为空时的轻量 fallback，不作为主路径。
    """
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            stream=False,
            max_tokens=max_tokens,
            temperature=0.3,
        )
        choice = resp.choices[0] if resp.choices else None
        if choice:
            text      = choice.message.content or ""
            reason    = choice.finish_reason or "stop"
            reasoning = getattr(choice.message, "reasoning_content", None) or ""
            # 若 content 为空但 reasoning_content 有内容：
            # 不再把 reasoning 作为正文返回，避免把思考过程展示给用户。
            # 通过 has_reasoning=True 标记让调用方知道有 reasoning，由调用方决定补救。
            if not text.strip() and reasoning.strip():
                return "", reason, "", True   # has_reasoning=True；不返回 reasoning 文本
            has_reasoning = False
            return text, reason, "", has_reasoning
        return "", "stop", "non-stream: no choices in response", False
    except Exception as e:
        return "", "stop", f"non-stream error: {e}", False


def format_error(e: Exception, key_name: str) -> str:
    msg = str(e)
    if isinstance(e, APIStatusError):
        if e.status_code == 401:
            return f"❌ **API 密钥错误（401）**\n\n请检查 `{key_name}` 是否正确填写。"
        if e.status_code == 429:
            return "⏳ **调用频率超限（429）**\n\n当前 Provider 额度暂时耗尽，请稍候或切换其他 Provider。"
        if e.status_code in (500, 502, 503):
            return f"🔧 **服务暂时不可用（{e.status_code}）**\n\n请切换其他 Provider 或稍后重试。"
        return f"❌ **API 错误（{e.status_code}）**\n\n{msg}"
    if isinstance(e, APIConnectionError) or "connect" in msg.lower() or "timeout" in msg.lower():
        return (
            "🌐 **网络连接失败**\n\n"
            "• 该 Provider 可能需要科学上网（Groq / OpenRouter）\n"
            "• 或网络临时故障，请重试\n"
            "• 建议切换其他大陆直连 Provider"
        )
    return f"❌ **未知错误**\n\n{msg}"


# =============================================================================
# 主界面
# =============================================================================
def main():
    st.set_page_config(
        page_title="知识库问答助手",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # ── Session state 初始化 ────────────────────────────────────────────
    if "vectorstores" not in st.session_state:
        st.session_state.vectorstores = {}
    if "kb_loaded" not in st.session_state:
        st.session_state.kb_loaded = False
    if "session_file" not in st.session_state:
        st.session_state.session_file = init_session_file()
    if "messages" not in st.session_state:
        st.session_state.messages = load_session(st.session_state.session_file)
    # chunks_history：与 messages 并列的内存列表，每个 assistant 消息对应一项
    # 仅当前会话有效，不持久化；切换/清空会话时同步重置
    if "chunks_history" not in st.session_state:
        _asst_cnt = sum(1 for m in st.session_state.messages if m["role"] == "assistant")
        st.session_state.chunks_history = [None] * _asst_cnt
    if "answer_meta_history" not in st.session_state:
        _asst_cnt = sum(1 for m in st.session_state.messages if m["role"] == "assistant")
        st.session_state.answer_meta_history = [None] * _asst_cnt

    # ── 启动时自动扫描知识库（只做一次）──────────────────────────────────
    if not st.session_state.kb_loaded:
        loaded = scan_and_sync_kb()
        st.session_state.vectorstores.update(loaded)
        st.session_state.kb_loaded = True

    # ══════════════════════════════════════════════════════════════════
    # 侧边栏
    # ══════════════════════════════════════════════════════════════════
    with st.sidebar:
        st.title("📚 知识库问答")
        st.caption("持久化 RAG · 全局检索 · 向量召回")
        st.divider()

        # ── Provider & 模型选择 ──────────────────────────────────────
        st.subheader("⚙️ AI 提供商")
        available = get_available_providers()

        if not available:
            st.error(
                "❌ 未检测到任何 API 密钥\n\n"
                "请编辑 `.streamlit/secrets.toml`，填入至少一个密钥后重启应用。"
            )
            with st.expander("📋 需要哪些密钥？"):
                for name, cfg in CORE_PROVIDERS.items():
                    st.markdown(f"**{name}**")
                    st.code(f'{cfg["key_name"]} = "your_key_here"')
                    st.caption(f"注册：{cfg['register_url']}")
            st.stop()

        provider_name = st.selectbox(
            "选择提供商",
            options=list(available.keys()),
            help="在 secrets.toml 中配置对应密钥后，选项自动出现",
        )
        provider_cfg = available[provider_name]
        st.caption(f"ℹ️ {provider_cfg['note']}")

        model_name = st.selectbox(
            "选择模型",
            options=provider_cfg["models"],
            index=provider_cfg["models"].index(provider_cfg["default"]),
        )
        # 展示当前模型的简短说明
        _model_note = MODEL_NOTES.get(model_name, "")
        if _model_note:
            st.caption(_model_note)

        # ── Embedding 模型来源指示 ───────────────────────────────────
        # 显示固定四层回退顺序，帮助用户理解机制；
        # 同时显示查询阶段实际使用来源（由 _get_emb_label() 缓存返回）。
        # 建索引时的实际来源见知识库导入日志。
        _emb_label = _get_emb_label()
        st.caption(
            "🔢 **嵌入回退顺序**：硅基流动 → HF API → Ollama → HF本地"
        )
        st.caption(
            f"↳ 当前查询来源：**{_emb_label or '（检测中）'}**"
        )

        # ── OCR 状态指示 ─────────────────────────────────────────────
        _ocr_engine = _load_ocr_engine()
        if _ocr_engine is not None:
            st.success("🔍 OCR 已启用（RapidOCR，扫描件可自动识别）")
        else:
            st.caption(
                "🔍 OCR 未启用（扫描件无法识别）"
                " 安装方式：`pip install rapidocr-onnxruntime numpy`，重启后自动生效"
            )

        # ── rerank 状态指示 + 用户开关 ──────────────────────────────
        sf_key = get_secret("SILICONFLOW_API_KEY")
        if sf_key:
            _rerank_toggle = st.checkbox(
                "🔁 启用 rerank 精排",
                value=True,
                key="rerank_enabled",
                help=(
                    "**已配置 SiliconFlow Key，默认开启精排。**\n\n"
                    "开启时：所有问题均使用 bge-reranker-v2-m3 对候选段落精排，"
                    "提升关键 chunk 排名（尤其对参数/工艺/定义类问题效果明显）。\n\n"
                    "关闭时：仅使用向量相似度排序，速度更快，但排序精度略低。\n\n"
                    "注：精排会增加约 1~2 秒延迟；API 失败时自动退化为向量排序。"
                ),
            )
        else:
            st.caption("🔁 Rerank 未启用（配置 `SILICONFLOW_API_KEY` 后可手动开启）")

        # ── 检索段落数控制 ────────────────────────────────────────────
        # Streamlit 约束：widget key 对应的 state 在该 widget 渲染后不可手动写入。
        # 正确做法：用 reset_requested 标记，点击按钮时先 rerun，
        # 下一轮在 slider 渲染之前检查标记并重置 key，再清除标记。
        DEFAULT_FINAL_TOP_N = 6
        _SLIDER_KEY  = "final_top_n_slider"
        _RESET_FLAG  = "final_top_n_reset_requested"

        # 下一轮渲染时：若有重置请求，在 slider 创建前把 key 改回默认值
        if st.session_state.get(_RESET_FLAG, False):
            st.session_state[_SLIDER_KEY] = DEFAULT_FINAL_TOP_N
            st.session_state[_RESET_FLAG] = False

        # 首次初始化
        if _SLIDER_KEY not in st.session_state:
            st.session_state[_SLIDER_KEY] = DEFAULT_FINAL_TOP_N

        col_slider, col_reset = st.columns([3, 1])
        with col_slider:
            st.slider(
                "📎 参考段落数上限",
                min_value=3, max_value=10,
                key=_SLIDER_KEY,
                help=(
                    "每次回答最多展示的参考段落条数（目标值，实际可能因质量过滤而略少）。\n"
                    "多文档建议 6至8，单文档 4至6 即可。\n"
                    "注意：这是上限，不保证固定显示该数量。\n"
                    "参数题因强信号席位保留，实际展示条数可能略超该值。"
                ),
            )
        with col_reset:
            st.write("")   # 对齐用空行
            if st.button("恢复默认", help="恢复为默认值 6"):
                # 只设标记 + rerun；不在 slider 已渲染后直接写 widget key
                st.session_state[_RESET_FLAG] = True
                st.rerun()

        # ── 权威/规范文档优先检索开关 ────────────────────────────────
        _std_priority = st.checkbox(
            "📐 规范文档优先（高级）",
            value=False,
            key="std_priority_enabled",
            help=(
                "**仅对定义 / 规定 / 比较类问题可能生效，其他问题类型无效。**\n\n"
                "开启后，系统会对含有规范文体特征（如『术语和定义』『规范性引用文件』"
                "『范围』等章节结构）的文档给予轻微排序优先。\n\n"
                "适用场景：知识库以 ISO / GB / IEC 等标准文件为主，且问题以定义/规定类为主。\n\n"
                "混合主题知识库（如论文 + 标准混合）或参数/工艺类问题，建议保持关闭。"
            ),
        )

        # ── 定向检索：仅在指定文档中搜索 ────────────────────────────
        # 轻量版：多选知识库中的文档，检索时仅从选中文档的向量库中召回。
        # 全选（默认）= 全库检索；选部分文档 = 定向问答，适合"只查某份标准"场景。
        _all_doc_names = {
            h: meta.get("filename", h)
            for h, meta in load_manifest().items()
            if h in st.session_state.get("vectorstores", {})
        }
        if len(_all_doc_names) > 1:
            _selected_docs = st.multiselect(
                "🎯 定向检索范围（默认全部）",
                options=list(_all_doc_names.keys()),
                default=list(_all_doc_names.keys()),
                format_func=lambda h: _all_doc_names.get(h, h),
                key="scoped_doc_hashes",
                help=(
                    "默认全选 = 全库检索。\n\n"
                    "选择部分文档后，检索将只在选中的文档中进行，"
                    "适合『只查某份标准原文』或『对比两份文档』的场景。"
                ),
            )
        else:
            _selected_docs = list(_all_doc_names.keys())
            st.session_state["scoped_doc_hashes"] = _selected_docs

        st.divider()

        # ── 知识库状态 ───────────────────────────────────────────────
        st.subheader("📖 知识库状态")
        manifest       = load_manifest()
        failed_imports = load_failed_imports()
        n_docs         = len(st.session_state.vectorstores)

        if n_docs:
            st.success(f"✅ 已加载 {n_docs} 个文档")

            # ── 旧版索引全局提示横幅 ─────────────────────────────────────
            # 判断当前已加载的文档中是否有旧版索引（无 index_schema_version 字段）。
            # 旧版索引不含 section_role / noise_flags / noise_ratio 结构化元数据，
            # 无法享受 metadata-based 重排优化。
            _old_schema_docs = [
                manifest[h]["filename"]
                for h in st.session_state.vectorstores
                if h in manifest and manifest[h].get("index_schema_version", 0) < INDEX_SCHEMA_VERSION
            ]
            if _old_schema_docs:
                _old_names = "、".join(f"「{n}」" for n in _old_schema_docs[:3])
                _more      = f" 等共 {len(_old_schema_docs)} 个" if len(_old_schema_docs) > 3 else ""
                st.warning(
                    f"⚠️ **{_old_names}{_more}** 使用旧版索引，尚未启用结构化检索优化。\n\n"
                    "旧版索引不含噪声元数据（section_role / noise_flags），"
                    "检索时无法自动过滤图注页、版权残留等干扰内容。\n\n"
                    "建议展开「查看 / 管理文档」→ 点击对应文档的「🔄 重建索引」按钮。",
                    icon=None,
                )

            with st.expander("查看 / 管理文档", expanded=False):
                _pending_del = st.session_state.get("_pending_delete_hash")

                for h, meta in manifest.items():
                    if h not in st.session_state.vectorstores:
                        continue

                    # ── 文档基本信息 ──────────────────────────────
                    _file_type      = meta.get("file_type", "pdf")
                    _is_md          = _file_type == "md"
                    _total          = meta.get("pages", "?")
                    _extracted      = meta.get("extracted_pages", meta.get("pages", "?"))
                    _chunks         = meta.get("chunks", "?")
                    _date           = meta.get("indexed_at", "")[:10]
                    _qnote          = meta.get("quality_note", "")
                    _es             = meta.get("engine_stats", {})
                    _schema_ver     = meta.get("index_schema_version", 0)
                    _schema_badge   = (
                        "✅ 结构化检索 v1" if _schema_ver >= INDEX_SCHEMA_VERSION
                        else "⚠️ 旧版索引"
                    )

                    st.markdown(f"**{meta['filename']}**")
                    if _is_md:
                        # Markdown：用"段"语义，来自 raw_sections / valid_sections
                        _raw_sec   = meta.get("raw_sections", _total)
                        _valid_sec = meta.get("valid_sections", _extracted)
                        st.caption(
                            f"📄 总 {_raw_sec} 段，有效提取 {_valid_sec} 段  ·  "
                            f"✂️ {_chunks} 块  ·  🕐 {_date}  ·  {_schema_badge}"
                        )
                    else:
                        st.caption(
                            f"📄 总 {_total} 页，有效提取 {_extracted} 页  ·  "
                            f"✂️ {_chunks} 块  ·  🕐 {_date}  ·  {_schema_badge}"
                        )

                    # ── 引擎命中页数 + 提取类型标签 ────────────────
                    if _es:
                        _ep = []
                        if _es.get("pdfplumber"): _ep.append(f"pdfplumber {_es['pdfplumber']} 页")
                        if _es.get("pymupdf"):    _ep.append(f"PyMuPDF {_es['pymupdf']} 页")
                        if _es.get("pypdf"):      _ep.append(f"pypdf {_es['pypdf']} 页")
                        if _es.get("ocr"):        _ep.append(f"OCR {_es['ocr']} 页")
                        if _es.get("text"):       _ep.append(f"纯文本 {_es['text']} 段")
                        if _ep:
                            st.caption("引擎：" + " · ".join(_ep))

                        # 提取类型标签：固定一行，始终显示
                        _ocr_pages  = _es.get("ocr", 0)
                        _alt_pages  = _es.get("pymupdf", 0) + _es.get("pypdf", 0)
                        _text_segs  = _es.get("text", 0)
                        _total_ext  = max(int(_extracted) if str(_extracted).isdigit() else 0, 1)
                        if _text_segs > 0:
                            _label = "📝 纯文本 (Markdown)"
                        elif _ocr_pages >= _total_ext * 0.5:
                            _label = "🔬 OCR 为主"
                        elif _ocr_pages > 0:
                            _label = "🔀 混合提取"
                        elif _alt_pages > 0:
                            _label = "🔧 备用引擎提取"
                        else:
                            _label = "📝 文本提取为主"
                        st.info(f"提取类型：**{_label}**", icon=None)
                    else:
                        # 旧文档无 engine_stats 记录，提示用户重建以获取详情
                        st.info("提取类型：**ℹ️ 信息不足** — 该文档索引建立较早，尚未记录提取引擎信息；重建索引后可显示提取类型", icon=None)

                    # ── 质量提示 ──────────────────────────────────
                    _qfull = meta.get("quality_warning_full", "")
                    if _qfull:
                        # 有完整警告文本：用 expander 展开，避免截断
                        with st.expander("⚠️ 文档质量提醒（点击展开）", expanded=False):
                            st.warning(_qfull, icon=None)
                    elif _qnote:
                        # 旧版 manifest 只有短摘要（60字截断），明确提示需要重建
                        st.warning(
                            f"⚠️ {_qnote}\n\n"
                            "**完整质量提醒被截断**（旧版索引格式）。"
                            "点击「🔄 重建索引」后可查看完整说明。",
                            icon=None,
                        )

                    col_rb, col_del = st.columns(2)
                    with col_rb:
                        if st.button("🔄 重建索引", key=f"rebuild_{h}",
                                     use_container_width=True,
                                     help=(
                                         "重新提取文字并建立向量索引。\n\n"
                                         "**以下情况必须重建才能生效：**\n"
                                         "• PDF 水印清洗规则更新（如购买水印、版权页脚）\n"
                                         "• Markdown 噪音清洗规则更新\n"
                                         "• chunk 结构化元数据功能（新增 section_role / noise_flags）\n\n"
                                         "**其他适用场景：**\n"
                                         "• 安装或升级 OCR / PyMuPDF / pypdf 后重新提取\n"
                                         "• 索引损坏或 manifest 信息需要刷新\n\n"
                                         "⚠️ 旧索引不会自动应用新规则，需手动点击重建。"
                                     )):
                            rebuild_pdf_index(h)
                            st.rerun()
                    with col_del:
                        if _pending_del == h:
                            if st.button("⚠️ 确认移出", key=f"del_confirm_{h}",
                                         use_container_width=True, type="primary"):
                                delete_pdf_from_kb(h)
                                st.session_state.pop("_pending_delete_hash", None)
                                st.rerun()
                        else:
                            if st.button("📤 移出知识库", key=f"del_{h}",
                                         use_container_width=True,
                                         help="仅删除索引和缓存，不删除源文件（PDF 或 Markdown）"):
                                st.session_state["_pending_delete_hash"] = h
                                st.rerun()
                    st.divider()
        else:
            st.info(
                "知识库为空。\n\n"
                f"把 PDF 或 Markdown 文件放入 `{SOURCE_DIR}` 目录后重启应用，\n"
                "或直接通过下方上传入口导入。"
            )

        # ── 失败导入记录 ─────────────────────────────────────────
        if failed_imports:
            with st.expander(f"⚠️ 导入失败记录（{len(failed_imports)} 个）", expanded=False):
                for fname, fmeta in failed_imports.items():
                    st.markdown(f"**{fmeta['filename']}**")
                    st.caption(
                        f"🕐 {fmeta['last_attempt'][:10]}  ·  {fmeta['summary'][:120]}"
                    )
                    if st.button("🗑️ 清除记录", key=f"clr_fail_{fname}",
                                 use_container_width=True):
                        clear_failed_import(fname)
                        st.rerun()
                    st.divider()

        st.divider()

        # ── 导入新 PDF ───────────────────────────────────────────────
        st.subheader("📥 导入新文档")
        st.caption("上传后永久加入知识库，下次启动自动加载")
        st.caption(
            "💡 **文件质量建议**：优先使用 PDF 原文件。\n"
            "Markdown 文件会自动清洗 HTML 标签、LaTeX 公式等噪音，但若噪音过多（如 MinerU 导出），"
            "检索质量可能仍不如 PDF 直接提取。"
        )
        uploaded_files = st.file_uploader(
            "选择文件（PDF 或 Markdown，可多选）",
            type=["pdf", "md"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            for uf in uploaded_files:
                if uf.name.lower().endswith(".md"):
                    import_md_to_kb(uf)
                else:
                    import_pdf_to_kb(uf)

        st.divider()

        # ── 会话管理 ─────────────────────────────────────────────────
        st.subheader("💬 会话管理")

        # ── 恢复历史会话 ─────────────────────────────────────────────
        all_sessions = list_sessions()
        if len(all_sessions) > 1:
            session_names = ["（当前新会话）"] + [p.name for p in all_sessions
                                               if p != st.session_state.session_file]
            chosen = st.selectbox(
                "📂 切换到历史会话",
                options=session_names,
                index=0,
                help="选择后将加载该会话的对话记录到当前页面",
            )
            if chosen != "（当前新会话）":
                target_path = SESSION_DIR / chosen
                if st.button("✅ 加载所选会话", use_container_width=True):
                    loaded = load_session(target_path)
                    st.session_state.messages     = loaded
                    st.session_state.session_file = target_path
                    # 重置 chunks_history 和 answer_meta_history，为加载的历史消息中每条 assistant 占位
                    _ac = sum(1 for m in loaded if m["role"] == "assistant")
                    st.session_state.chunks_history      = [None] * _ac
                    st.session_state.answer_meta_history = [None] * _ac
                    st.rerun()

        st.caption(
            f"当前：`{st.session_state.session_file.name}`  ·  "
            f"共 {len(st.session_state.messages)} 条记录"
        )

        # 测试隔离提示：历史对话会注入到下一轮上下文，影响结果
        if len(st.session_state.messages) >= 4:
            st.info(
                "💡 **对比测试建议**：重复用不同设置（如检索范围、权威优先）测试同一问题时，"
                "建议先点「🗑️ 清空」后再问，避免历史回答影响当前结果。",
                icon=None,
            )

        # ── 自定义会话名称前缀 ────────────────────────────────────────
        # 当前文件名格式：session_YYYYMMDD_HHMMSS.jsonl
        # 允许用户在时间戳前加自定义前缀，例如 "碳足迹_20260418_191716.jsonl"
        _cur_stem   = st.session_state.session_file.stem  # 如 "session_20260418_191716"
        _ts_suffix  = _cur_stem.replace("session_", "", 1)  # 如 "20260418_191716"
        # 检查是否已有自定义前缀（非 "session_" 默认前缀）
        _parts = _cur_stem.split("_", 1)
        _cur_prefix = _parts[0] if len(_parts) == 2 and _parts[0] != "session" else ""

        with st.expander("✏️ 重命名当前会话", expanded=False):
            _new_prefix = st.text_input(
                "会话名称前缀（留空使用默认）",
                value=_cur_prefix,
                placeholder="例如：项目A、第一轮测试……",
                max_chars=30,
                key="session_rename_input",
                help=f"前缀 + 时间戳 = 最终文件名，例如输入「项目A」→「项目A_{_ts_suffix}.jsonl」",
            )
            if st.button("✅ 应用新名称", key="session_rename_btn",
                         use_container_width=True):
                _safe_prefix = re.sub(r'[\\/:*?"<>|]', '_', _new_prefix.strip())
                if _safe_prefix:
                    _new_stem = f"{_safe_prefix}_{_ts_suffix}"
                else:
                    _new_stem = f"session_{_ts_suffix}"
                _new_path = SESSION_DIR / f"{_new_stem}.jsonl"
                try:
                    st.session_state.session_file.rename(_new_path)
                    st.session_state.session_file = _new_path
                    st.success(f"✅ 已重命名为 `{_new_path.name}`")
                    st.rerun()
                except Exception as _e:
                    st.error(f"重命名失败：{_e}")

        # ── 导出 & 清空 ───────────────────────────────────────────────
        _include_chunks = st.checkbox(
            "📎 导出时包含参考段落",
            value=False,
            key="export_include_chunks",
            help="开启后，导出的 MD 文件中每条回答前会附上对应的参考段落原文（前400字），便于回查来源。文件会较大。",
        )
        col_exp, col_clr = st.columns(2)
        with col_exp:
            if st.session_state.messages:
                _export_chunks = (
                    st.session_state.get("chunks_history")
                    if _include_chunks else None
                )
                md_text   = export_messages_as_markdown(
                    st.session_state.messages,
                    provider_name,
                    model_name,
                    meta_history=st.session_state.get("answer_meta_history"),
                    chunks_history=_export_chunks,
                )
                fname = (
                    "chat_"
                    + st.session_state.session_file.stem.replace("session_", "")
                    + ".md"
                )
                st.download_button(
                    label="📥 导出 MD",
                    data=md_text.encode("utf-8"),
                    file_name=fname,
                    mime="text/markdown",
                    use_container_width=True,
                    help="将当前对话导出为 Markdown 文件",
                )
            else:
                st.button("📥 导出 MD", disabled=True, use_container_width=True)
        with col_clr:
            if st.button("🗑️ 清空", use_container_width=True):
                clear_session(st.session_state.session_file)
                st.rerun()

    # ══════════════════════════════════════════════════════════════════
    # 主区域：聊天界面
    # ══════════════════════════════════════════════════════════════════
    st.header("💬 知识库问答助手")

    if not st.session_state.vectorstores:
        st.info(
            f"📂 知识库为空，请先把 PDF 放入 `{SOURCE_DIR}` 目录，\n"
            "或使用左侧「导入新文档」上传 PDF 后刷新页面。"
        )
        st.stop()

    # 渲染历史消息（统一顺序：证据提示 → 参考段落 → 回答正文）
    _asst_render_idx = 0
    _ch_hist   = st.session_state.get("chunks_history", [])
    _meta_hist = st.session_state.get("answer_meta_history", [])
    for msg in st.session_state.messages:
        if msg["role"] == "assistant":
            # ── 证据提示区（先于回答 bubble 渲染，与生成时顺序一致）────────
            _meta = (_meta_hist[_asst_render_idx]
                     if _asst_render_idx < len(_meta_hist) else None)
            if _meta:
                if _meta.get("cred_line"):
                    st.info(_meta["cred_line"])
                if _meta.get("ev_summary"):
                    st.caption(_meta["ev_summary"])
                if _meta.get("ocr_warning"):
                    st.warning("⚠️ 本次回答主要基于 OCR 识别内容，文字可能存在识别错漏。")
                # weak_hit_msg 已包含在 msg["content"] 的前缀 blockquote 中，不重复显示

            # ── 参考段落（先于回答 bubble，默认折叠）────────────────────────
            _stored = (_ch_hist[_asst_render_idx]
                       if _asst_render_idx < len(_ch_hist) else None)
            if _stored:
                _s_chunks, _s_rerank = _stored
                # 历史渲染与当前轮一致：质量过滤后截取 final_top_n，不强制保留低质量段落
                _hist_top_n = st.session_state.get("final_top_n_slider", 6)
                _s_quality_ok = filter_chunks_for_display(_s_chunks, min_keep=0)
                _s_disp = _s_quality_ok[:_hist_top_n] if _s_quality_ok else _s_chunks[:_hist_top_n]
                if _s_disp:
                    _s_score_label = "精排分" if _s_rerank else "向量距离"
                    _s_label = (
                        f"📎 参考段落（共 {len(_s_disp)} 条"
                        + (f"，已 rerank 精排）" if _s_rerank else "，点击展开）")
                    )
                    with st.expander(_s_label, expanded=False):
                        for _si, (_sdoc, _sscore) in enumerate(_s_disp, 1):
                            _se     = _sdoc.metadata.get("engine", "")
                            _s_hdg  = _sdoc.metadata.get("section_heading", "")
                            if _se == "ocr":
                                _se_tag = " `[OCR识别]`"
                            elif _se == "text":
                                _se_tag = " `[Markdown转写]`"
                            elif _s_hdg in ("Figure", "Table", "图", "表"):
                                _se_tag = " `[图注/表注]`"
                            elif _se in ("pymupdf", "pypdf"):
                                _se_tag = f" `[{_se.upper()}]`"
                            else:
                                _se_tag = ""
                            _sev_type = classify_chunk_evidence_type(_sdoc.page_content)
                            _sev_lbl  = _EV_TYPE_LABELS.get(_sev_type, "[正文]")
                            st.markdown(
                                f"**[{_si}] {_sdoc.metadata['source']} · "
                                f"第 {_sdoc.metadata['page']} 页**"
                                f"{_se_tag}  {_s_score_label} `{_fmt_score(_sscore, _s_rerank)}`  `{_sev_lbl}`"
                            )
                            _s_preview = build_chunk_evidence_summary(_sdoc.page_content, _sev_type, max_chars=420)
                            st.text(_s_preview)
                            if _si < len(_s_disp):
                                st.divider()

            # ── 回答正文 bubble ──────────────────────────────────────────────
            with st.chat_message("assistant"):
                st.markdown(msg["content"])
            _asst_render_idx += 1
        else:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])


    # 聊天输入框
    question = st.chat_input("输入您的问题，按 Enter 发送…")

    if question:
        with st.chat_message("user"):
            st.markdown(question)
        st.session_state.messages.append({"role": "user", "content": question})
        save_message_to_session(st.session_state.session_file, "user", question)

        # ── 立即给用户反馈：检索阶段开始 ────────────────────────────────
        # 检索 + rerank 是网络请求，可能需要数秒；先显示状态提示避免用户感知无响应。
        _stage_placeholder = st.empty()
        _stage_placeholder.info("⏳ 正在检索知识库，整理参考段落…")

        # ── 检索：全局带分数排序 ─────────────────────────────────────
        # 权威/规范文档优先：定义/规定/比较类问题 + 侧边栏开关开启时，传入轻微加权值
        _is_def_q_pre   = any(kw in question for kw in _DEF_COMPARE_KEYWORDS)
        _is_param_q     = any(kw in question for kw in _PARAM_KEYWORDS)  # 参数/工艺/实验条件类
        _std_enabled    = st.session_state.get("std_priority_enabled", True)
        final_top_n = st.session_state.get("final_top_n_slider", 6)

        # ── 扩大候选池：检索比 final_top_n 更多的候选，为后续过滤留出余量 ──
        # 核心思路：低价值过滤 + 质量过滤 + rerank 会逐步消耗候选名额；
        # 若候选池只有 final_top_n 条，过滤掉1条就无从补位，导致展示不足6条。
        # 解法：先取 pool_size 条候选，过滤/调权后送 rerank/slice 取 final_top_n+2，
        #       质量过滤后再截取到 final_top_n，确保有足够余量被替换。
        #
        # 多文档知识库时的特别处理：
        # 当文档数量多时，固定的候选池（如10条）可能被少数文档的 chunk 填满，
        # 导致其他主题文档的相关 chunk 无法进入候选池（即使它们对当前问题更相关）。
        # 解决方案：让 pool_size 随文档数量扩展，确保每个文档至少有机会进入候选。
        _std_boost_val  = 0.08 if (_std_enabled and _is_def_q_pre) else 0.0

        # ── 定向检索：仅从用户选中的文档向量库中召回 ─────────────────
        # 读取侧边栏多选框状态；未选或全选时等同于全库检索。
        _scoped_hashes  = st.session_state.get("scoped_doc_hashes", [])
        _all_vs         = st.session_state.vectorstores
        # 三种情况：
        # 1. 全选（或未设置）→ 全库检索
        # 2. 部分选 → 定向检索
        # 3. 全部取消 → _active_vs 为空，后续检索返回空结果并给提示
        if not _scoped_hashes:
            # 全部取消勾选：给出明确提示，不执行检索
            st.warning("⚠️ 定向检索范围为空，请在侧边栏至少选择一个文档后再提问。")
            st.stop()
        elif len(_scoped_hashes) >= len(_all_vs):
            _active_vs = _all_vs  # 全选，走全库
        else:
            _active_vs = {h: vs for h, vs in _all_vs.items() if h in _scoped_hashes}

        _n_docs = max(len(_active_vs), 1)

        # ── 文档级预筛选：当前已禁用，避免远程 embedding 限流时拖垮主检索 ────
        # _doc_shortlist() 需要对每个文档各发一次 query embedding 请求（k=1），
        # 在 SF RPM 受限环境下会批量触发 403，导致全部 inf → 无候选 → 无答案。
        # 当前以 pool_size 动态扩展 + scoped 检索作为替代方案，不增加额外网络调用。
        # 若未来 embedding 切换到本地 Ollama / 本地 bge-m3，可重新启用 shortlist。
        _is_full_library = (len(_scoped_hashes) >= len(_all_vs))
        _did_shortlist   = False  # 保留变量供诊断日志使用，当前始终 False
        logging.info(
            "[检索模式] full_library=%s scoped_hashes=%d all_vs=%d active_vs=%d did_shortlist=%s",
            _is_full_library, len(_scoped_hashes), len(_all_vs), len(_active_vs), _did_shortlist,
        )
        # 记录本轮实际参与检索的文件名列表，用于区分"选漏文档"和"排序未抬上来"两类问题
        _manifest_data = json.loads(MANIFEST_FILE.read_text(encoding="utf-8")) if MANIFEST_FILE.exists() else {}
        _active_filenames = [
            _manifest_data.get(h, {}).get("filename", h[:8] + "…")
            for h in _active_vs
        ]
        logging.info("[检索模式] active_vs 文件名列表 (%d 个): %s",
                     len(_active_filenames), ", ".join(_active_filenames))

        # pool_size 随文档数量线性扩展：至少保证每个文档有 2 个候选名额，
        # 同时保留原有的固定下限（final_top_n+4，至少10条）。
        # 上限 60：避免单次检索过大影响延迟。
        _pool_size = min(max(_n_docs * 2, final_top_size := final_top_n + 4, 10), 60)
        del final_top_size  # 临时变量用完即删

        # 参数题：放宽每个向量库的初筛数量和单来源上限，
        # 避免参数页落在 embedding 排名 8 以外被踢出候选池，
        # 同时允许同一篇关键论文贡献更多 chunk（参数表页 + 实验条件页 + 退火页）。
        _k_per_store    = 16 if _is_param_q else 8
        _max_per_source = 8  if _is_param_q else 4

        candidates = retrieve_with_scores(
            question, _active_vs,
            k_per_store=_k_per_store, top_n=_pool_size,
            max_per_source=_max_per_source,
            std_boost=_std_boost_val,
        )


        # ── 参数题 rescue pass：补捞未进候选池的强信号 chunk ─────────────
        # 背景：即使 k_per_store=16，参数页（methods/table/appendix）的 embedding
        # 相似度排名仍可能落在初筛之外，导致后续所有调分逻辑无从生效。
        # 解法：仅对参数题，对每个 active_vs 取 k=30 候选做本地规则扫描，
        #       命中 _PROCESS_STRONG_PAT（明确数字+单位对）且不在候选池中的 chunk
        #       直接补入候选池，不依赖 embedding 排名。
        if _is_param_q and _active_vs:
            _existing_contents = {c[0].page_content for c in candidates}
            _rescue_chunks: list = []
            for _vs_key, _vs in _active_vs.items():
                try:
                    _rescue_pool = _vs.similarity_search_with_score(question, k=30)
                    for _rdoc, _rsc in _rescue_pool:
                        _rtxt = _rdoc.page_content
                        if _rtxt in _existing_contents:
                            continue  # 已在候选池，跳过
                        if (_PROCESS_STRONG_PAT.search(_rtxt)
                                or _TABLE_RESCUE_PAT.search(_rtxt)):
                            _rescue_chunks.append((_rdoc, _rsc))
                            _existing_contents.add(_rtxt)  # 防止同一 chunk 重复添加
                except Exception as _e_rescue:
                    logging.warning("[rescue] %s 补捞失败: %s", _vs_key[:8], _e_rescue)
            if _rescue_chunks:
                candidates = candidates + _rescue_chunks
                logging.info("[rescue] 参数题补捞 %d 个强信号 chunk（候选池 %d→%d）",
                             len(_rescue_chunks), len(candidates) - len(_rescue_chunks), len(candidates))

        # ── 低价值段落过滤（前移到 rerank/slice 之前）────────────────
        # 在候选集选 top_n 前先过滤，让低价值段落不占名额，使后续候选有机会补进。
        # 过滤后不足 final_top_n 的一半时，回退到原始候选（避免召回过窄）。
        _cand_total = len(candidates)
        _cand_filtered = [c for c in candidates if not is_low_value_chunk(c[0].page_content)]
        _cand_removed  = _cand_total - len(_cand_filtered)
        if len(_cand_filtered) < max(2, final_top_n // 2):
            # 过滤太激进，回退原始候选，仅在日志中记录
            logging.info("[Chunk过滤] 过滤后剩余不足，回退原始候选 (%d→%d)", _cand_total, len(_cand_filtered))
            _cand_filtered = candidates
        else:
            logging.info("[Chunk过滤] 低价值过滤 %d 条（%d→%d）", _cand_removed, _cand_total, len(_cand_filtered))

        # ── 通用 query-chunk 对齐评分（所有问题类型均启用）────────────────
        # 对问题关键词覆盖度极低的背景性段落做轻微降权，
        # 完全基于通用词汇覆盖，不依赖特定领域关键词。
        if _cand_filtered:
            _cand_filtered = _score_query_alignment(_cand_filtered, question)

        # ── 元数据驱动的结构化降权（所有问题类型均启用）──────────────────
        # 利用建索引阶段标注的 section_role / noise_flags / noise_ratio，
        # 对图注/表注、版权页脚残留、水印混入、URL 密集等"半脏半正文"内容降权。
        # 旧索引（无元数据字段）静默跳过，不影响已有知识库的正常运行。
        if _cand_filtered:
            _cand_filtered = _apply_metadata_boost(_cand_filtered)

        # ── 定义/比较类问题：按通用维度做二次调分优化排序 ─────────────────
        # 仅对 def/compare 问题启用（_is_def_q_pre 已在上方计算）。
        # 调分只基于内容类型、采标语言、文档类型，不依赖特定领域关键词。
        if _is_def_q_pre and _cand_filtered:
            _cand_filtered = _apply_def_q_boost(_cand_filtered)
            _top_types = [classify_chunk_evidence_type(d.page_content) for d, _ in _cand_filtered[:final_top_n]]
            logging.info("[检索质量] def_q调整后 top%d 类型分布: %s", final_top_n,
                         ", ".join(f"{t}×{_top_types.count(t)}" for t in dict.fromkeys(_top_types)))

        # ── 参数/工艺类问题：按数值/单位密度做二次调分，让含具体参数的 chunk 排前 ──
        # 仅对参数类问题启用，与 def_q_boost 互斥（参数类优先级更高，见 build_messages）。
        if _is_param_q and not _is_def_q_pre and _cand_filtered:
            _cand_filtered = _apply_param_q_boost(_cand_filtered)
            logging.info("[检索质量] param_q 数值密度调分完成，top%d 首条来源: %s",
                         final_top_n,
                         _cand_filtered[0][0].metadata.get("source", "?") if _cand_filtered else "?")

        # ── 检索质量日志（候选集各段类型+分数，帮助区分召回 vs 排序问题）──
        if _is_def_q_pre and logging.getLogger().isEnabledFor(logging.DEBUG):
            for _ci, (_cdoc, _cscore) in enumerate(_cand_filtered[:_pool_size], 1):
                _ctype = classify_chunk_evidence_type(_cdoc.page_content)
                logging.debug(
                    "[候选%d] %s 第%s页 type=%s score=%.3f",
                    _ci, _cdoc.metadata.get("source",""), _cdoc.metadata.get("page",""),
                    _ctype, _cscore,
                )

        # ── Rerank（可选，受用户开关 + 问题类型自动触发双重控制）──────────────
        # 触发条件（满足其一即启用，均需配置 SF key）：
        #   a) 用户手动勾选"启用 rerank 精排"开关
        #   b) 当前问题属于定义/比较/原则类（_is_def_q_pre），系统自动触发
        #   c) 当前问题属于参数/工艺/实验条件类（_is_param_q），系统自动触发
        # 自动触发不改变用户开关状态，重启后仍保持原始设置。
        _rerank_manual       = bool(sf_key and st.session_state.get("rerank_enabled", False))
        _rerank_auto         = bool(sf_key and (_is_def_q_pre or _is_param_q))  # 定义/比较/参数类自动精排
        _rerank_enabled_this = _rerank_manual or _rerank_auto
        _rerank_auto_only    = _rerank_auto and not _rerank_manual  # 仅自动触发（非用户手动）

        if _rerank_enabled_this and _cand_filtered:
            _stage_placeholder.info("⏳ 正在精排参考段落（rerank）…")
            _rerank_candidate_count = len(_cand_filtered)
            logging.info(
                "[rerank] triggered=True candidates=%d manual=%s auto=%s",
                _rerank_candidate_count, _rerank_manual, _rerank_auto,
            )
            _chunks_reranked, _rerank_ok = rerank_chunks(question, _cand_filtered, sf_key, top_n=len(_cand_filtered))
            rerank_used = _rerank_ok  # 只有 API 真正成功时才标记为精排模式
            _rerank_triggered = True
            if _rerank_ok:
                _rerank_exc_reason = ""
                logging.info("[rerank] success=True candidates=%d", _rerank_candidate_count)
            else:
                _rerank_exc_reason = getattr(__import__("sys").modules.get(__name__, None), "_last_rerank_exc", "unknown") or "unknown"
                logging.warning("[rerank] success=False candidates=%d exception=%s", _rerank_candidate_count, _rerank_exc_reason)
            # ── rerank 低分阈值过滤（仅精排成功时有意义）──────────────
            if _rerank_ok:
                _threshold = 0.01
                _above_threshold = [(d, s) for d, s in _chunks_reranked if s >= _threshold]
                if len(_above_threshold) >= 2:
                    _chunks_reranked = _above_threshold
                    logging.info("[Rerank阈值] 过滤低分段落 %d 条（<%.2f），剩余 %d 条",
                                 len(_cand_filtered) - len(_above_threshold), _threshold, len(_above_threshold))
        else:
            _chunks_reranked = list(_cand_filtered)
            rerank_used = False
            _rerank_triggered = False
            _rerank_exc_reason = ""

        # ── 质量过滤后顺延补位到 final_top_n ────────────────────────────
        # 从 rerank 后的全部候选中，逐条过滤低质量段落，取前 final_top_n 条。
        # 这样：质量差的段落被跳过，后面更好的候选自动补位，不再强制保留低质量段落。
        _chunks_quality_ok = filter_chunks_for_display(_chunks_reranked, min_keep=0)
        chunks = _chunks_quality_ok[:final_top_n] if _chunks_quality_ok else []
        _rerank_n = len(_cand_filtered)  # 供日志使用

        # ── 参数题席位保留：保证至少 2 条强信号 chunk 进入最终上下文 ─────────
        # 背景：即使 rescue pass 成功补捞了表格型参数 chunk，它们仍可能被
        # query alignment / metadata boost / rerank / quality filter 层层淘汰。
        # 解法：仅参数题时，从 _chunks_quality_ok 中找出命中 _PROCESS_STRONG_PAT 的 chunk，
        # 保证至少 PARAM_SEAT_MIN 条进入最终 chunks（不足时不强制补），
        # 剩余名额由原有排序填满，不改变现有排序逻辑。
        if _is_param_q and _chunks_quality_ok:
            _PARAM_SEAT_MIN = 2
            _in_chunks_set = {id(c[0]) for c in chunks}
            # 已在 chunks 里的强信号 chunk 数
            _strong_in_final = sum(
                1 for c in chunks if _PROCESS_STRONG_PAT.search(c[0].page_content)
            )
            if _strong_in_final < _PARAM_SEAT_MIN:
                # 从 quality_ok 里找还没进最终集的强信号 chunk，按原顺序补入
                _seats_needed = _PARAM_SEAT_MIN - _strong_in_final
                _extra_strong = [
                    c for c in _chunks_quality_ok
                    if id(c[0]) not in _in_chunks_set
                    and _PROCESS_STRONG_PAT.search(c[0].page_content)
                ][:_seats_needed]
                if _extra_strong:
                    # 方案B：前插替换——强信号 chunk 移至前部，踢掉末位弱信号
                    # 保证 chunks 总长度仍为 final_top_n，展示集/LLM 集天然一致
                    # 修复：之前追加末尾导致强信号 chunk 超出 _oc_top_n 截断范围，LLM 实际看不到
                    chunks = _extra_strong + chunks[:final_top_n - len(_extra_strong)]
                    logging.info(
                        "[席位保留] 参数题前插强信号 chunk %d 条（strong_in_final=%d < min=%d）",
                        len(_extra_strong), _strong_in_final, _PARAM_SEAT_MIN,
                    )

        logging.info(
            "[候选池] pool=%d → lv_filter=%d → rerank_all=%d → quality_ok=%d → final=%d rerank_auto=%s",
            _cand_total, len(_cand_filtered), _rerank_n, len(_chunks_quality_ok), len(chunks),
            _rerank_auto_only,
        )

        # 检索 + rerank 完成，清除阶段提示（后续证据信息会即时显示）
        _stage_placeholder.empty()

        # ── 硬拦截：chunks 为空时禁止 LLM 裸答，直接输出诊断消息 ─────────────
        # 防止模型在无 RAG 上下文时幻觉文献来源和参数数值。
        if not chunks:
            _empty_diag = [
                f"- 检索模式：{'全库' if _is_full_library else '定向（已选 ' + str(len(_active_vs)) + ' 个文档）'}",
                f"- 检索候选数：{_cand_total}（向量召回）→ {len(_cand_filtered)}（低价值过滤后）→ 0（质量过滤后）",
            ]
            if _cand_total == 0:
                _empty_diag.append("- ⚠️ 向量召回为空：可能原因是 **embedding API 限流（403）** 或知识库索引未加载")
                _empty_diag.append("- 建议：稍等片刻后重试；或检查终端日志中是否有 403 / RPM limit 报错")
            else:
                _empty_diag.append("- 向量召回有结果，但质量过滤后全部被淘汰（可能为纯图注/封面/目录页）")
                _empty_diag.append("- 建议：尝试定向检索（侧边栏选择相关文档），或调大「参考段落数上限」")

            _empty_msg = (
                "⚠️ **本次检索未找到可用参考段落，已阻止模型裸答。**\n\n"
                "**诊断信息：**\n"
                + "\n".join(_empty_diag)
                + "\n\n*（本条消息由系统生成，非模型回答）*"
            )
            with st.chat_message("assistant"):
                st.warning(_empty_msg)
            st.session_state.messages.append({"role": "assistant", "content": _empty_msg})
            save_message_to_session(st.session_state.session_file, "assistant", _empty_msg)
            st.session_state.chunks_history.append(None)
            st.session_state.answer_meta_history.append({})
            st.stop()

        # 提前计算问题类型和弱命中标记，确保后续 LLM 响应段可以安全引用
        # （若 chunks 为空，这两个变量仍有合理默认值）
        # _is_def_q_pre 已在检索前计算，此处直接复用
        _is_def_q = _is_def_q_pre
        _weak_hit = False  # 在 if chunks: 内根据分数决定是否更新为 True
        _answer_meta: dict = {}  # 证据元数据，回答完成后持久化到 answer_meta_history

        # ── 可信度信息 + 证据构成（先于参考段落展示，帮助用户定锚）──────────
        if chunks:
            # ── 计算展示集合（统计、expander、LLM 三者基于同一套）──────────
            # chunks 已经是"质量过滤 → 截取 final_top_n"后的最终集合，直接复用。
            _disp_chunks = list(chunks)

            # 参数题 + 全库模式：提示用户切换定向检索以提高参数命中率
            if _is_param_q and _is_full_library:
                st.caption(
                    "💡 当前为**全库检索**模式，参数/工艺类问题建议切换至"
                    "**定向检索**（侧边栏取消勾选不相关文档）以提高参数命中率。"
                )

            _src_set  = {doc.metadata.get("source", "") for doc, _ in _disp_chunks}
            _eng_cnt  = {}
            for doc, _ in _disp_chunks:
                _e = doc.metadata.get("engine", "") or "未知"
                # 统一归类：text/md类引擎归入"纯文本"桶
                if _e == "text":
                    _e = "纯文本"
                _eng_cnt[_e] = _eng_cnt.get(_e, 0) + 1
            _total_c  = len(_disp_chunks)
            _ocr_c    = _eng_cnt.get("ocr", 0)

            # 构建引擎分项标注，确保各分项之和 == _total_c（不遗漏任何桶）
            _eng_parts = []
            if _eng_cnt.get("pdfplumber"): _eng_parts.append(f"pdfplumber {_eng_cnt['pdfplumber']} 段")
            if _eng_cnt.get("pymupdf"):    _eng_parts.append(f"PyMuPDF {_eng_cnt['pymupdf']} 段")
            if _eng_cnt.get("pypdf"):      _eng_parts.append(f"pypdf {_eng_cnt['pypdf']} 段")
            if _eng_cnt.get("ocr"):        _eng_parts.append(f"OCR {_eng_cnt['ocr']} 段")
            if _eng_cnt.get("纯文本"):     _eng_parts.append(f"纯文本 {_eng_cnt['纯文本']} 段")
            if _eng_cnt.get("未知"):       _eng_parts.append(f"未知引擎 {_eng_cnt['未知']} 段")

            # 主可信度行（始终显示）
            _std_note  = "  ·  已启用权威文档优先" if _std_boost_val > 0 else ""
            _cred_line = (
                f"📚 本次引用 **{len(_src_set)}** 个文档的 **{_total_c}** 段内容"
                + (f"（{', '.join(_eng_parts)}）" if _eng_parts else "")
                + _std_note
            )
            st.info(_cred_line)

            # 证据构成 + 命中状态（仅定义/规定类问题，合并为一行 caption）
            # 证据类型统计基于 _disp_chunks（与展示层和统计行一致）
            _ev_mix    = summarize_evidence_mix(_disp_chunks)
            _ev_summary = ""
            if _is_def_q:
                _hit_note = (
                    "  ·  ✅ 含直接条款" if _ev_mix["has_direct"]
                    else "  ·  ⚠️ 未见直接条款，以下结论主要为推断"
                )
                _ev_summary = f"🔬 证据构成：{_ev_mix['summary_line']}{_hit_note}"
                st.caption(_ev_summary)

            # OCR 高占比警告
            _ocr_warning = _total_c > 0 and _ocr_c / _total_c >= 0.5
            if _ocr_warning:
                st.warning(
                    "⚠️ 本次回答主要基于 OCR 识别内容，"
                    "文字可能存在识别错漏，建议核对原始文件。"
                )

            # 弱命中警告（区分两种情况：背景性证据 vs 完全偏离）
            _best_score   = chunks[0][1]
            _l2_threshold = 0.45 if _is_def_q else 0.6
            _weak_hit = (
                (rerank_used     and _best_score < 0.3)
                or (not rerank_used and _best_score > _l2_threshold)
            )
            _weak_hit_msg = ""
            if _weak_hit and not _ev_mix.get("has_direct", False):
                # 区分"有背景性证据"和"几乎无命中"两种情况
                _has_some_relevant = (
                    _ev_mix.get("总数", 0) > 0
                    or any(t in ("定义条款", "要求条款", "范围/适用对象")
                           for t in (_ev_mix.get("types", {}) or {}))
                )
                if _has_some_relevant or (rerank_used and _best_score >= 0.15):
                    _weak_hit_msg = (
                        "📋 当前命中的主要是背景性证据，未找到直接相关条款。"
                        "以下回答会偏保守，建议结合原文核查关键结论。"
                    )
                else:
                    _weak_hit_msg = (
                        "📋 知识库中暂未找到与该问题直接匹配的条款，"
                        "以下内容主要基于相关背景材料整理，仅供参考。"
                    )
                # 注：不在此处直接调用 st.info/warning；
                # 弱命中提示通过 _prefix_parts 注入 display_text，在响应开始时统一显示一次。

            # 保存证据元数据（供历史渲染和 MD 导出使用）
            _answer_meta = {
                "cred_line":   _cred_line,
                "ev_summary":  _ev_summary,
                "ocr_warning": _ocr_warning,
                "weak_hit_msg": _weak_hit_msg,
            }

        # ── 显示检索来源（_disp_chunks 已在上方计算，直接复用）──────────────
        if chunks:
            # rerank分和向量距离语义相反，标签需区分
            _score_label = "精排分" if rerank_used else "向量距离"
            _score_note  = "↑越高越相关" if rerank_used else "↓越小越相关"
            if rerank_used:
                _rerank_label = (
                    "自动精排（定义/参数类问题）" if _rerank_auto_only else "已 rerank 精排"
                )
                label = f"📎 参考段落（共 {len(_disp_chunks)} 条，✅ {_rerank_label}  {_score_label} {_score_note}）"
            elif _rerank_triggered:
                # 触发了但失败，退化为向量排序
                _fail_hint = f"原因：{_rerank_exc_reason}" if _rerank_exc_reason else "原因不明"
                label = f"📎 参考段落（共 {len(_disp_chunks)} 条，⚠️ rerank 已触发但失败（{_fail_hint}），退化为向量排序  {_score_label} {_score_note}）"
            else:
                label = f"📎 参考段落（共 {len(_disp_chunks)} 条，— 向量排序（未触发精排）  {_score_label} {_score_note}）"
            with st.expander(label, expanded=False):
                for i, (doc, score) in enumerate(_disp_chunks, 1):
                    _engine  = doc.metadata.get("engine", "")
                    _sec_hdg = doc.metadata.get("section_heading", "")
                    # ── 来源类型标签（语义化，帮助用户判断可信度）──────────────
                    # 优先级：OCR 识别 > Markdown 转写 > 图注页(Figure) > 普通PDF正文
                    if _engine == "ocr":
                        _engine_tag = " `[OCR识别]`"
                    elif _engine == "text":
                        _engine_tag = " `[Markdown转写]`"
                    elif _sec_hdg in ("Figure", "Table", "图", "表"):
                        _engine_tag = " `[图注/表注]`"
                    elif _engine in ("pymupdf", "pypdf"):
                        _engine_tag = f" `[{_engine.upper()}]`"
                    else:
                        _engine_tag = ""  # pdfplumber 是默认，不显示标签
                    # 证据类型分类 + 标签（纯文字，风格统一）
                    _ev_type  = classify_chunk_evidence_type(doc.page_content)
                    _ev_label = _EV_TYPE_LABELS.get(_ev_type, "[正文]")
                    # 疑似低价值段落标记（此时已过滤，若仍出现说明是回补的边界情况）
                    _lv_badge = " `⚠️疑似低价值`" if is_low_value_chunk(doc.page_content) else ""
                    # 背景性证据标记：说明性内容/普通段落在 def/compare 问题中属间接相关
                    _bg_badge = ""
                    if _is_def_q and _ev_type in ("说明性内容", "普通段落"):
                        _bg_badge = " `📄背景性证据`"
                    st.markdown(
                        f"**[{i}] {doc.metadata['source']} · 第 {doc.metadata['page']} 页**"
                        f"{_engine_tag}  {_score_label} `{_fmt_score(score, rerank_used)}`  `{_ev_label}`{_lv_badge}{_bg_badge}"
                    )
                    # 高价值段落（定义/要求/范围）显示更长预览；背景性段落保持标准长度
                    _preview_chars = 520 if _ev_type in ("定义条款", "要求条款", "范围/适用对象") else 420
                    preview = build_chunk_evidence_summary(doc.page_content, _ev_type, max_chars=_preview_chars)
                    st.text(preview)
                    if i < len(_disp_chunks):
                        st.divider()

        # ── Provider 检测 ──────────────────────────────────────────────────
        is_groq         = "groq.com"   in provider_cfg.get("base_url", "")
        is_ollama_cloud = "ollama.com" in provider_cfg.get("base_url", "")
        is_zhipu        = "bigmodel.cn" in provider_cfg.get("base_url", "")

        # ── 送 LLM 前轻量过滤低价值段落（目录/封面/模板等） ─────────────────
        # 低价值段落已在 rerank 前过滤，_disp_chunks 即为清洁集合。
        # 直接复用，不重复过滤，三套集合（展示/统计/LLM）保持一致。
        _llm_chunks = list(_disp_chunks) if chunks else []

        # ── 参数题：程序级参数预抽取（任务 M）────────────────────────────────
        # 背景：即使参数值已在 raw chunk 中，LLM 面对 flattened table 格式时
        # 仍可能因格式不像 prose exact pair 而判断"未找到明确数值"。
        # 解法：扫描所有 final chunks，分两路提取证据并插入 prompt：
        #   1. prose exact pair（_PROCESS_STRONG_PAT 命中）→ 提取数值对
        #   2. 表格型参数 chunk（_TABLE_RESCUE_PAT 命中）→ 注入原始 snippet（200字）
        # 席位保留已改为前插替换，chunks 长度始终 ≤ final_top_n，口径与 LLM 输入完全一致。
        _param_evidence_str = ""
        if _is_param_q and chunks:
            _ev_dict: dict[str, list[str]] = {}  # source_page -> [matched strings]
            # 席位保留已改为前插替换，chunks 长度始终 ≤ final_top_n，直接扫全部
            for _ec_doc, _ in chunks:
                _ec_txt  = _ec_doc.page_content
                _ec_src  = _ec_doc.metadata.get("source", "未知来源")
                _ec_page = _ec_doc.metadata.get("page", "?")
                _ec_key  = f"{_ec_src} p.{_ec_page}"
                _ec_strong_matches = _PROCESS_STRONG_PAT.findall(_ec_txt)
                if _ec_strong_matches:
                    # prose exact pair：去重 + 最多保留 6 个（防止单页噪音占满 prompt）
                    _seen = set()
                    _dedup = []
                    for _m in _ec_strong_matches:
                        _m_strip = _m.strip()
                        if _m_strip and _m_strip not in _seen:
                            _seen.add(_m_strip)
                            _dedup.append(_m_strip)
                        if len(_dedup) >= 6:
                            break
                    if _dedup:
                        _ev_dict.setdefault(_ec_key, []).extend(_dedup)
                elif _TABLE_RESCUE_PAT.search(_ec_txt):
                    # 表格型参数 chunk：含列头单位或参数汇总表标题，但无 prose exact pair
                    # 直接注入原始 snippet（截 200 字），让 LLM 自行解读表格内容
                    _snippet = _ec_txt[:200].replace('\n', ' ')
                    _ev_dict.setdefault(_ec_key, []).append(f"[表格参数段落] {_snippet}…")
            if _ev_dict:
                _ev_lines = []
                for _ek, _evals in _ev_dict.items():
                    _ev_lines.append(f"- {_ek}：检测到 {', '.join(_evals)}")
                _param_evidence_str = "\n".join(_ev_lines)
                logging.info(
                    "[参数预抽取] 参数题从 %d 个来源检测到参数证据", len(_ev_dict)
                )


        # ── Groq 二级降载策略（优先保质量，413 时自动降一级重试）──────────
        # 实测 Groq gpt-oss-120b TPM 上限约 8000。
        # 策略：先用"保质量配置"发请求；若真触发 413，自动用"降载配置"重试一次。

        # 一级（默认）：优先保住回答质量
        _g1 = dict(max_history=8,  top_n=min(len(_llm_chunks), 5), chunk_chars=600, max_tok=1800)
        # 二级（降载）：413 触发后才使用
        _g2 = dict(max_history=6,  top_n=min(len(_llm_chunks), 4), chunk_chars=400, max_tok=1200)

        # Ollama Cloud 专用预算（两级，默认走一级，全空时降到二级再试一次）
        # 一级：定义/比较类问题用更大输出预算（2200），普通问题 2000
        # 说明：Ollama Cloud 官方限制通常 ≥4096 tokens，本机无本地限制，上调安全。
        _oc_max_tok = 2200 if (_is_def_q_pre or _is_param_q) else 2000
        # 参数类问题送 6 条 chunk（与展示条数对齐），避免关键参数段落因截断而模型看不见
        # 参数类 chunk 截断提升到 800 字（默认 500），防止剂量/退火条件埋在段落中后部被截掉
        _oc_top_n    = min(len(_llm_chunks), 6) if _is_param_q else min(len(_llm_chunks), 4)
        _oc_ch_chars = 1200 if _is_param_q else 500
        _oc  = dict(max_history=4,  top_n=_oc_top_n, chunk_chars=_oc_ch_chars, max_tok=_oc_max_tok)
        # 二级：stream+nonstream 均空后的保底重试（极简配置，尽量触发有效输出）
        _oc2 = dict(max_history=2,  top_n=min(len(_llm_chunks), 2), chunk_chars=350, max_tok=1000)

        def _build_for_level(level_cfg):
            ec = _llm_chunks[:level_cfg["top_n"]]
            return build_messages(
                question, ec,
                st.session_state.messages[:-1],
                max_history=level_cfg["max_history"],
                chunk_max_chars=level_cfg["chunk_chars"],
                param_evidence=_param_evidence_str,
            ), level_cfg["max_tok"]

        if is_groq:
            _msgs, _max_tok = _build_for_level(_g1)
        elif is_ollama_cloud:
            _msgs, _max_tok = _build_for_level(_oc)
        elif is_zhipu:
            # 智谱 Flash 系列：进一步收紧上下文，把更多预算留给输出。
            # max_history=3：少量历史；top_n=3：精选段落；chars=400：紧凑截断
            _zh_top_n = min(len(_llm_chunks), 3)
            _msgs = build_messages(
                question, _llm_chunks[:_zh_top_n],
                st.session_state.messages[:-1],
                max_history=3,
                chunk_max_chars=400,
                param_evidence=_param_evidence_str,
            )
            _max_tok = 1500
        else:
            _msgs = build_messages(
                question, chunks,
                st.session_state.messages[:-1],
                param_evidence=_param_evidence_str,
            )
            _max_tok = 2000

        # 用列表包装可变状态，让内嵌函数可以就地修改（避免 nonlocal 参数冲突）
        _ctx = {"messages": _msgs, "max_tok": _max_tok}

        # ── 上下文日志（方便排查请求负载问题）────────────────────────────
        # _chunks_sent：实际送入 messages 的 chunk 数（受 top_n / 过滤限制）
        # _chunks_total：检索+rerank 后的总 chunk 数（= len(chunks)）
        # _llm_chunks_n：低价值过滤后的 chunk 数（_llm_chunks）
        _history_used   = max(len(_msgs) - 2, 0)  # 减去 system + 当前 user
        _chunks_total   = len(chunks)
        _llm_chunks_n   = len(_llm_chunks)
        _sys_chars      = len(_msgs[0]["content"]) if _msgs else 0
        _hist_chars     = sum(len(m.get("content","")) for m in _msgs[1:-1])
        # 从各 provider 的 top_n 配置中取实际截取数
        if is_groq:
            _chunks_sent = _g1["top_n"]
        elif is_ollama_cloud:
            _chunks_sent = _oc["top_n"]
        elif is_zhipu:
            _chunks_sent = _zh_top_n
        else:
            _chunks_sent = _llm_chunks_n
        logging.info(
            "[LLM] provider=%s model=%s history_msgs=%d "
            "chunks_sent=%d/%d(filtered=%d) sys_chars=%d hist_chars=%d max_tok=%d std_boost=%.2f",
            provider_name, model_name, _history_used,
            _chunks_sent, _chunks_total, _llm_chunks_n,
            _sys_chars, _hist_chars, _max_tok, _std_boost_val,
        )

        # ── 构建 messages & 调用 LLM ────────────────────────────────
        api_key = get_secret(provider_cfg["key_name"])
        client  = OpenAI(api_key=api_key, base_url=provider_cfg["base_url"])

        with st.chat_message("assistant"):
            placeholder = st.empty()
            # 首 token 前显示等待提示，与检索阶段提示区分
            placeholder.markdown("⏳ *正在等待模型响应，请耐心等待…*")

            def _stream_with_retry(client, model_name, max_retry=1):
                """
                流式累积，并对以下情形做自动重试或 fallback（最多一次）：
                - SSE JSON 注入错误（openrouter/auto 偶发）
                - 413 请求过大（Groq TPM 超限，自动切换二级降载配置后重试）
                - Ollama Cloud 流式为空 → 非流式 fallback → 仍空 → 二级降载重试
                返回三元组 (text, finish_reason, err)。
                状态通过闭包外 _stream_status_out dict 回传：
                  "ok"           - 正常完成（含 nonstream_ok）
                  "stream_empty" - 所有尝试均无 content
                  "error"        - 抛出异常
                  had_tokens     - 流式曾有 token（clean 后可能仍空）
                  has_reasoning  - 只有 reasoning_content 无正文（推理模型特征）
                """
                for attempt in range(max_retry + 1):
                    try:
                        raw_chunks      = []
                        _finish_reason  = "stop"
                        _raw_tok_count  = 0   # 实际收到的正文 token 数（不含 sentinel）

                        for token in stream_llm(
                            client, model_name,
                            _ctx["messages"], max_tokens=_ctx["max_tok"],
                        ):
                            # 所有 sentinel tuple 统一用 continue 跳过（不追加到正文）
                            if isinstance(token, tuple):
                                if token[0] == "__FINISH_REASON__":
                                    _finish_reason = token[1] or "stop"
                                elif token[0] == "__REASONING_FLAG__":
                                    _stream_status_out["has_reasoning"] = token[1]
                                elif token[0] == "__REASONING_CONTENT__":
                                    # reasoning 文本不展示，仅存入状态供补救使用
                                    _stream_status_out["has_reasoning"] = True
                                continue
                            raw_chunks.append(token)
                            _raw_tok_count += 1
                            placeholder.markdown("".join(raw_chunks) + "▌")

                        full_text = "".join(raw_chunks)

                        # ── Ollama Cloud 专用 fallback 链 ────────────────────────
                        if is_ollama_cloud and _raw_tok_count == 0:
                            # Level 1 fallback：非流式重试（同一套预算）
                            placeholder.markdown("⚠️ *流式返回为空，尝试非流式模式…*")
                            ns_text, ns_reason, ns_err, ns_reasoning = call_llm_nonstream(
                                client, model_name, _ctx["messages"], _ctx["max_tok"]
                            )
                            if ns_text.strip():
                                _stream_status_out["status"] = "ok"
                                return ns_text, ns_reason, None
                            if ns_reasoning:
                                _stream_status_out["has_reasoning"] = True

                            # Level 2 fallback：更轻量的极简预算再试一次（仅 Ollama Cloud）
                            placeholder.markdown("⚠️ *仍无内容，正在以极简配置再试一次…*")
                            oc2_msgs, oc2_tok = _build_for_level(_oc2)
                            ns2_text, ns2_reason, ns2_err, ns2_reasoning = call_llm_nonstream(
                                client, model_name, oc2_msgs, oc2_tok
                            )
                            if ns2_text.strip():
                                _stream_status_out["status"] = "ok"
                                return ns2_text, ns2_reason, None
                            if ns2_reasoning:
                                _stream_status_out["has_reasoning"] = True

                            # 所有尝试均空，回传诊断
                            _stream_status_out["status"] = "stream_empty"
                            _detail_parts = []
                            if ns_err:   _detail_parts.append(ns_err)
                            if ns2_err:  _detail_parts.append(ns2_err)
                            _stream_status_out["detail"] = "; ".join(_detail_parts) or "all attempts empty"
                            return "", "stop", None

                        # ── 非 Ollama Cloud 或 Ollama Cloud 有正文时的正常路径 ──
                        if _raw_tok_count == 0:
                            _stream_status_out["status"] = "stream_empty"
                        else:
                            _stream_status_out["status"] = "ok"
                            _stream_status_out["had_tokens"] = True

                        return full_text, _finish_reason, None

                    except Exception as e:
                        err_msg = str(e)
                        is_413   = (
                            (hasattr(e, "status_code") and e.status_code == 413)
                            or "413" in err_msg
                            or "Request too large" in err_msg
                            or "TPM" in err_msg
                        )
                        is_sse   = "JSON error injected" in err_msg
                        if attempt < max_retry and (is_413 or is_sse):
                            if is_413 and is_groq:
                                # 413：切换到二级降载配置重建 messages
                                new_msgs, new_tok = _build_for_level(_g2)
                                _ctx["messages"] = new_msgs
                                _ctx["max_tok"]  = new_tok
                                placeholder.markdown("⚠️ *请求过大，正在自动降低上下文量重试…*")
                            else:
                                placeholder.markdown("⚠️ *流式传输出现异常，正在自动重试…*")
                            continue
                        _stream_status_out["status"] = "error"
                        _stream_status_out["detail"] = err_msg[:200]
                        return None, "stop", e
                return None, "stop", RuntimeError("未知重试失败")

            # _stream_status_out：闭包共享状态，区分空回复原因
            _stream_status_out: dict = {
                "status": "ok", "had_tokens": False,
                "has_reasoning": False, "detail": "",
            }

            try:
                raw_text, _finish_reason, err = _stream_with_retry(client, model_name)
                if err:
                    raise err

                # ── 智谱补救：只有 reasoning 无正文时，一次极简重试 ────────
                # 触发条件：智谱 + 无正文 + has_reasoning（说明模型给了思考但没给答案）
                # 补救策略：极简上下文 + 明确要求"只输出最终答案"
                if (is_zhipu
                        and not raw_text.strip()
                        and _stream_status_out.get("has_reasoning")):
                    placeholder.markdown("⏳ *模型返回了内部推理过程，正在补救请求最终答案…*")
                    try:
                        _rescue_refs = _llm_chunks[:2]  # 最多取 2 条最相关段落
                        _rescue_ref_text = "\n\n".join(
                            f"[{i+1}] {doc.metadata['source']} 第{doc.metadata['page']}页：\n"
                            + doc.page_content[:300]
                            for i, (doc, _) in enumerate(_rescue_refs)
                        ) if _rescue_refs else ""
                        _rescue_msgs = [
                            {"role": "system", "content": (
                                "你是一位专业的文档问答助手，基于知识库文档内容回答用户问题。\n"
                                "请直接输出最终答案，格式清晰，使用中文。\n"
                                "不要输出分析过程、推理步骤、自我审查或起草内容。"
                            )},
                            {"role": "user", "content": (
                                question
                                + (f"\n\n【参考资料】\n{_rescue_ref_text}" if _rescue_ref_text else "")
                            )},
                        ]
                        _rescue_buf = []
                        for _t in stream_llm(client, model_name, _rescue_msgs, max_tokens=1000):
                            if isinstance(_t, tuple):
                                continue
                            _rescue_buf.append(_t)
                            placeholder.markdown("".join(_rescue_buf) + "▌")
                        _rescue_text = "".join(_rescue_buf).strip()
                        if _rescue_text:
                            raw_text = _rescue_text
                            _stream_status_out["status"] = "ok"
                            _stream_status_out["had_tokens"] = True
                            _stream_status_out["has_reasoning"] = False
                            logging.info("[Zhipu补救] 成功，长度=%d", len(_rescue_text))
                        else:
                            logging.info("[Zhipu补救] 补救后仍为空")
                    except Exception as _rescue_err:
                        logging.info("[Zhipu补救] 失败：%s", _rescue_err)

                response_text = clean_llm_output(raw_text)

                # ── 空回答检测：模型返回空内容时给出明确提示 ─────────────
                _is_empty_response = not response_text.strip()

                # ── A: 系统提示前缀（稳定进 display_text / session / 导出 MD）──
                # _weak_hit / _is_def_q 在 chunks 块之前已赋值，默认 False
                _prefix_parts = []

                # 弱命中警告：通过 _prefix_parts 注入 display_text（进 export），只出现一次
                if _weak_hit and not _is_empty_response and _weak_hit_msg:
                    _prefix_parts.append(f"> {_weak_hit_msg}")
                # 定义/比较类：不再无条件加前缀 blockquote；
                # 证据边界已通过 system prompt 结构化模板约束，由模型在正文中体现。

                _response_prefix = ("\n\n".join(_prefix_parts) + "\n\n") if _prefix_parts else ""

                # ── 截断检测：finish_reason == "length" 说明 max_tokens 提前截断 ──
                # 扩展到所有 provider（不只是 Groq），Ollama 等也可能触发
                _truncation_notice = ""

                # ── 启发式截断检测（不依赖 finish_reason）─────────────────────────
                # 有些 provider（如 Ollama Cloud）流式接口不稳定返回 finish_reason，
                # 需要对回答内容本身做后验判断。
                def _heuristic_truncated(text: str, is_def_q: bool) -> bool:
                    """启发式判断回答是否被截断（provider 未稳定返回 finish_reason 时使用）。"""
                    if not text or len(text) < 50:
                        return False
                    t    = text.rstrip()
                    tail = t[-60:]   # 取末尾 60 字符做检测

                    # 1. 末尾停在引用编号中途（无句末标点）
                    #    通用规则：2个以上大写字母（任何机构/标准体系简称）后跟数字/冒号/斜杠，
                    #    末尾无句号。覆盖 ISO/IEC/GB/RFC/IEEE/FDA/ASTM/ICD/DSM 等各类文档引用。
                    if re.search(
                        r'\b[A-Z]{2,}[-\s/]?[\d][.\d:/]*\s*$',
                        tail
                    ) and not re.search(r'[。.）)】]\s*$', tail):
                        return True

                    # 2. 末尾字符是未闭合括号 / 开引号
                    if t and t[-1] in '（(《"\'【「':
                        return True

                    # 3. 最后一个非空行是孤立项目符号或列表序号（列表未完成）
                    _last_nonempty = t.rstrip('\n').split('\n')[-1].strip()
                    if re.match(r'^[-•①②③④⑤]\s*$', _last_nonempty):
                        return True
                    if re.match(r'^\d+[\.\)]\s*$', _last_nonempty):
                        return True

                    # 4. 定义/比较类问题：有①②但缺③（预期三段结构未完）
                    if is_def_q and '①' in t and '②' in t and '③' not in t:
                        return True

                    # 5. 末尾停在引导性标点或连词，明显话没说完
                    if re.search(
                        r'(，|；|\band\b|\bor\b|如|以及|包括|其中|此外|例如[：:]|如下[：:]|：|:)\s*$',
                        tail, re.I
                    ):
                        return True

                    return False

                _heuristic_cut = (
                    not _is_empty_response
                    and _finish_reason != "length"   # 已经被 finish_reason 覆盖时跳过
                    and _heuristic_truncated(response_text, _is_def_q)
                )
                _is_truncated = (
                    (_finish_reason == "length" and not _is_empty_response)
                    or _heuristic_cut
                )

                if _is_truncated:
                    # ── 通用轻量续写（所有 provider，仅续写一次）──────────────────
                    # 前提：有实质性回答内容（不对空回答续写）。
                    # 续写策略：明确告知"从截断处继续，不重复前文"，
                    # 续写用同一 client/model，max_tokens 给足输出空间。
                    _can_continue = bool(response_text.strip())
                    if _can_continue:
                        _cut_reason = "length" if _finish_reason == "length" else "heuristic"
                        logging.info("[续写] 触发通用续写 reason=%s provider=%s", _cut_reason, provider_name)
                        placeholder.markdown(response_text + "\n\n⏳ *正在自动续写…*")
                        try:
                            _cont_msgs = [
                                {"role": "system", "content": (
                                    "你是一个续写助手。用户将给你一段被截断的回答，"
                                    "请直接从截断处继续，不要重复已有内容，"
                                    "不要添加任何开场白，直接衔接正文。"
                                )},
                                {"role": "user", "content": (
                                    "以下回答因长度限制被截断，请从截断处继续完成，"
                                    "不要重复已有内容：\n\n" + response_text
                                )},
                            ]
                            # 续写预算：Ollama Cloud 给 1500，其他给 1200，不超原始预算
                            _cont_max_tok = min(_max_tok, 1500 if is_ollama_cloud else 1200)
                            _cont_chunks = []
                            for _t in stream_llm(client, model_name, _cont_msgs, max_tokens=_cont_max_tok):
                                if isinstance(_t, tuple):
                                    continue
                                _cont_chunks.append(_t)
                                placeholder.markdown(response_text + "".join(_cont_chunks) + "▌")
                            _cont_text = clean_llm_output("".join(_cont_chunks))
                            if _cont_text.strip():
                                response_text = response_text + "\n\n" + _cont_text
                                logging.info("[续写] 成功补全 %d 字", len(_cont_text))
                            else:
                                logging.info("[续写] 续写内容为空，保留原文")
                                _truncation_notice = (
                                    "\n\n---\n"
                                    "> ✂️ **【提示】** 本次回答因模型输出长度限制被截断，"
                                    "续写未能补全内容。建议减少参考段落数或切换其他模型重试。"
                                )
                        except Exception as _cont_err:
                            logging.info("[续写] 失败：%s", _cont_err)
                            _truncation_notice = (
                                "\n\n---\n"
                                "> ✂️ **【提示】** 本次回答因模型输出长度限制被截断，内容可能不完整。"
                                "建议：减少参考段落数（侧边栏滑块调低）或切换至其他模型重试。"
                            )
                    else:
                        _truncation_notice = (
                            "\n\n---\n"
                            "> ✂️ **【提示】** 本次回答因模型输出长度限制被截断，内容可能不完整。"
                            "建议：减少参考段落数（侧边栏滑块调低）或切换至其他模型重试。"
                        )

                # ── B: 结构后验（def/compare 检查 ① 标记；不重试，改追加编者注）
                # 空回答时跳过，避免"只有编者注没有正文"的怪异显示
                _structure_footer = ""
                if _is_empty_response:
                    # 根据流式状态区分空回复原因，给出更具体的提示
                    _status        = _stream_status_out.get("status", "ok")
                    _had_tokens    = _stream_status_out.get("had_tokens", False)
                    _has_reasoning = _stream_status_out.get("has_reasoning", False)
                    if _has_reasoning:
                        # 模型只返回了 reasoning_content 且补救请求也未得到正文
                        response_text = (
                            "*（模型仅输出了内部推理过程，未生成最终回答正文。"
                            "已尝试补救请求，但未能获得有效输出。"
                            "建议重试，或切换到其他模型（如魔塔 DeepSeek-V3.2）。）*"
                        )
                    elif _status == "stream_empty":
                        _detail = _stream_status_out.get("detail", "")
                        _detail_note = f"（{_detail}）" if _detail else ""
                        response_text = (
                            "*（模型经三轮尝试均未返回有效内容"
                            f"{_detail_note}。"
                            "可能原因：该模型对本工具的请求格式兼容性不足、"
                            "网络超时或服务暂时不可用。"
                            "建议重试，或切换其他模型。）*"
                        )
                    elif _had_tokens:
                        response_text = (
                            "*（模型返回了内容，但经清洗后为空。"
                            "可能是推理模型仅输出了内部推理（&lt;think&gt; 标签），"
                            "而无最终回答正文。建议切换其他模型重试。）*"
                        )
                    else:
                        response_text = (
                            "*（模型未返回有效内容。可能原因：网络超时、模型服务暂时不可用、"
                            "或该模型不支持当前请求格式。建议重试或切换其他模型。）*"
                        )
                elif _is_def_q and "①" not in response_text:
                    _structure_footer = (
                        "\n\n---\n"
                        "> 📋 **【编者注】** "
                        "本次回答未按 ①②③ 分段结构输出。"
                        "请对照上方证据说明自行区分直接条款引用与综合整理部分，"
                        "核心结论建议回查标准原文。"
                    )

                # 末尾附加本次 Provider / 模型信息（轻量元数据）
                model_tag    = f"\n\n---\n*模型：{provider_name} / {model_name}*"
                display_text = _response_prefix + response_text + _truncation_notice + _structure_footer + model_tag
                placeholder.markdown(display_text)
            except Exception as e:
                response_text = format_error(e, provider_cfg["key_name"])
                display_text  = response_text
                placeholder.markdown(display_text)

        st.session_state.messages.append({"role": "assistant", "content": display_text})
        save_message_to_session(st.session_state.session_file, "assistant", display_text)
        # 把本轮参考段落存入 chunks_history，供历史渲染时持久展示
        if "chunks_history" not in st.session_state:
            st.session_state.chunks_history = []
        st.session_state.chunks_history.append(
            (chunks, rerank_used) if chunks else None
        )
        # 把本轮证据元数据存入 answer_meta_history，供历史渲染和 MD 导出使用
        if "answer_meta_history" not in st.session_state:
            st.session_state.answer_meta_history = []
        st.session_state.answer_meta_history.append(
            _answer_meta if _answer_meta else None
        )
        # rerun 使侧边栏（导出 MD 按钮等）立即感知到新消息。
        st.rerun()


# =============================================================================
if __name__ == "__main__":
    main()

# score display helper (appended)
