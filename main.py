"""
RAG 文档问答聊天机器人（个人实践项目）

基于开源 RAG Chatbot 的结构进行二次学习，场景换成企业 IT 知识库：
上传 PDF / Word / md / txt 文档，系统完成加载、切分、embedding 向量化，
存入 ChromaDB；提问时先语义检索相关片段，再拼装提示词调用大模型生成回答，
并返回引用来源。另提供 SSE 流式问答接口。

接口：
  POST /upload       上传文档并入库
  POST /query        文档问答（与 /chat 等价）
  POST /chat/stream  流式问答（SSE）
  GET  /health       健康检查
  GET  /sources      查看知识库片段

没配 API key 也能跑：问答接口只返回检索到的原文片段。
运行：pip install -r requirements.txt && uvicorn main:app --reload
"""

import io
import json
import os
import re
import uuid
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from openai import OpenAI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

load_dotenv()

DATA_DIR = Path(__file__).parent / "data"
CHROMA_DIR = Path(__file__).parent / "chroma_db"
TOP_K = 3
# 中文小模型，100MB 左右，笔记本就能跑；换模型只改这一行
EMBED_MODEL = "BAAI/bge-small-zh-v1.5"
# 上传只接受这四种：真实公司文档基本就是 PDF 和 Word，md/txt 顺带支持
ALLOWED_SUFFIXES = {".pdf", ".docx", ".md", ".txt"}

app = FastAPI(title="RAG 文档问答聊天机器人")


class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    scores: list[float] | None = None  # 向量距离越小越相关，0 表示几乎一样
    model_used: str | None = None


# ---------- 第 1 步：切分 ----------
# 用 LangChain 的 RecursiveCharacterTextSplitter 切分：每块最多 500 字，
# 相邻块重叠 80 字，避免一句话被切断后上下文丢失；优先按段落、句号切。
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    _splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80,
        separators=["\n\n", "\n", "。", "；", "，", " ", ""],
    )
except ImportError:  # 没装 langchain-text-splitters 时退回按空行切段
    _splitter = None


def chunk_text(text: str, source: str) -> list[dict]:
    """把文档切成小块，每块带上来源文件名。太短的、纯标题行跳过。
    上传的文档和 data/ 里的示例文档用同一条规则。"""
    if _splitter is not None:
        parts = _splitter.split_text(text)
    else:
        parts = re.split(r"\n\s*\n", text)
    chunks = []
    for para in parts:
        para = para.strip()
        if len(para) < 10 or para.startswith("#"):  # 太短的、纯标题行跳过
            continue
        chunks.append({"text": para, "source": source})
    return chunks


def load_chunks() -> list[dict]:
    """读 data/ 下所有 .md/.txt，按空行切段，每块带上来源文件名。"""
    chunks = []
    for path in sorted(DATA_DIR.glob("*")):
        if path.suffix not in (".md", ".txt"):
            continue
        text = path.read_text(encoding="utf-8")
        chunks.extend(chunk_text(text, path.name))
    return chunks


CHUNKS = load_chunks()
# 本次运行中上传的文档先记在这里，/sources 才能立刻看到它们；
# 文件本身也存进了 data/，重启后会由 load_chunks 重新读进来。
DYNAMIC_CHUNKS: list[dict] = []

# ---------- 第 2 步：检索（向量版） ----------
# 模型第一次加载要下载约 100MB，之后走本地缓存，不用重复下载。
# 国内如果 huggingface.co 下载慢，可以先设环境变量走 ModelScope 镜像：
#   export HF_ENDPOINT=https://modelscope.cn
# 或者先用 modelscope 下好模型，再把 EMBED_MODEL 改成本地文件夹路径。
try:
    embedder = SentenceTransformer(EMBED_MODEL)
except Exception as e:  # 模型下不下来时给一句人话，而不是一堆 traceback
    raise SystemExit(
        "embedding 模型没加载上（第一次跑需要联网下载约 100MB 的 "
        f"{EMBED_MODEL}）。\n"
        "国内下载慢就先执行 export HF_ENDPOINT=https://modelscope.cn 再跑，"
        "或者确认网络后再试一次。\n"
        f"原始报错：{e}"
    )

client = chromadb.PersistentClient(path=str(CHROMA_DIR))
collection = client.get_or_create_collection(name="tickets")

if collection.count() == 0:
    # 只在库为空时建一次：把每块转成向量存进去
    collection.add(
        ids=[f"chunk-{i}" for i in range(len(CHUNKS))],
        documents=[c["text"] for c in CHUNKS],
        metadatas=[{"source": c["source"]} for c in CHUNKS],
        embeddings=embedder.encode(
            [c["text"] for c in CHUNKS], normalize_embeddings=True
        ).tolist(),
    )


def add_to_index(new_chunks: list[dict]) -> None:
    """把新切出来的块存进向量库。同一份文件名重复上传时，先删掉它旧的块，
    再存新的，避免一份文档在库里出现两份、检索时自己和自己抢排名。"""
    if not new_chunks:
        return
    source = new_chunks[0]["source"]
    try:
        collection.delete(where={"source": source})
    except Exception:
        pass  # 库里还没有这份文档时直接跳过
    collection.add(
        ids=[f"upload-{uuid.uuid4().hex[:8]}" for _ in new_chunks],
        documents=[c["text"] for c in new_chunks],
        metadatas=[{"source": c["source"]} for c in new_chunks],
        embeddings=embedder.encode(
            [c["text"] for c in new_chunks], normalize_embeddings=True
        ).tolist(),
    )


def retrieve(question: str, top_k: int = TOP_K) -> list[dict]:
    """把问题转成向量，在库里找语义最近的前 top_k 块。
    关键词不同但意思接近的问题（比如“脱机”和“没墨了”），也能找到同一份制度。"""
    q_vec = embedder.encode([question], normalize_embeddings=True).tolist()
    res = collection.query(query_embeddings=q_vec, n_results=top_k)
    hits = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        hits.append({"text": doc, "source": meta["source"], "distance": dist})
    return hits


# ---------- 新增功能 1：从上传的文件里读文字 ----------
def extract_text(filename: str, raw: bytes) -> str:
    """按后缀选读取方式，返回纯文本。读不出来（比如扫描版 PDF 没文字层）
    就返回空字符串，由调用方报一句人话。"""
    suffix = Path(filename).suffix.lower()
    if suffix in (".md", ".txt"):
        return raw.decode("utf-8", errors="ignore")
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw))
        # 每页算一块：页与页之间空一行，chunk_text 就会按页切分
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    if suffix == ".docx":
        from docx import Document

        doc = Document(io.BytesIO(raw))
        # 每个段落算一块：段落之间空一行，chunk_text 就会按段落切分
        return "\n\n".join(p.text for p in doc.paragraphs)
    return ""


# ---------- 第 3、4 步：拼提示词、调模型 ----------
def build_prompt(question: str, context: str) -> list[dict]:
    return [
        {
            "role": "system",
            "content": (
                "你是公司 IT 运维助手，只根据下面提供的制度内容回答问题；"
                "制度里没有的内容就说不知道，不要编造。回答要简短，先给结论再给步骤。\n\n"
                f"制度内容：\n{context}"
            ),
        },
        {"role": "user", "content": question},
    ]


def ask_model(question: str, context: str) -> tuple[str, str]:
    """返回 (回答, 用到的模型名)。没配 key 时返回空，由调用方降级处理。"""
    api_key = os.getenv("DEEPSEEK_API_KEY", "")
    if not api_key:
        return "", ""
    client = OpenAI(
        api_key=api_key,
        base_url=os.getenv("BASE_URL", "https://api.deepseek.com"),
    )
    model = os.getenv("MODEL", "deepseek-chat")
    resp = client.chat.completions.create(
        model=model,
        messages=build_prompt(question, context),
    )
    return resp.choices[0].message.content, model


def no_key_answer(context: str) -> str:
    """没配 key 时的降级回答：直接给检索到的制度原文。"""
    return (
        "还没配大模型 key，先给你检索到的制度原文（配好 key 后会由模型整理成回答）：\n\n"
        + context
        + "\n\n配 key 方法：复制 .env.example 为 .env，填入 DEEPSEEK_API_KEY 后重启服务。"
    )


# ---------- 新增功能 2：流式生成（SSE） ----------
def sse_event(payload: dict) -> str:
    """拼一条 SSE 事件。前端按行读，见到 type=done 就知道流结束了。"""
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def stream_answer(question: str, context: str, sources: list[str]):
    """流式生成器：有 key 就一边调模型一边吐 token，没 key 就把检索到的原文
    一段段吐出来——两种情况前端看到的都是字一个个出现，体验一样。"""
    api_key = os.getenv("DEEPSEEK_API_KEY", "")
    if api_key:
        try:
            client = OpenAI(
                api_key=api_key,
                base_url=os.getenv("BASE_URL", "https://api.deepseek.com"),
            )
            model = os.getenv("MODEL", "deepseek-chat")
            stream = client.chat.completions.create(
                model=model,
                messages=build_prompt(question, context),
                stream=True,  # 关键就这一行：不开 stream，模型会等整段答完才返回
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content or ""
                if delta:
                    yield sse_event({"type": "token", "text": delta})
        except Exception as e:
            yield sse_event({"type": "error", "text": f"模型调用失败：{e}"})
    else:
        # 没 key：把降级回答切成小段吐出来，演示流式效果
        answer = no_key_answer(context)
        for i in range(0, len(answer), 60):
            yield sse_event({"type": "token", "text": answer[i : i + 60]})
    yield sse_event({"type": "done", "sources": sources})


# ---------- 接口 ----------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "chunks": len(CHUNKS) + len(DYNAMIC_CHUNKS),
        "retrieval": "vector",
        "model": EMBED_MODEL,
        "features": ["query", "chat", "chat/stream", "upload"],
    }


@app.get("/sources")
def sources():
    """列出知识库里所有片段，方便检查切分结果（含本次运行上传的文档）。"""
    all_chunks = CHUNKS + DYNAMIC_CHUNKS
    return [{"source": c["source"], "text": c["text"][:80]} for c in all_chunks]


@app.post("/query", response_model=ChatResponse)
@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    hits = retrieve(req.question)
    if not hits:
        return ChatResponse(
            answer="知识库里没找到相关制度，你可以把相关文档放进 data/ 文件夹再问一次。",
            sources=[],
        )

    context = "\n---\n".join(h["text"] for h in hits)
    sources = [h["source"] for h in hits]
    scores = [round(h["distance"], 3) for h in hits]

    # 第 3、4 步：拼提示词并调模型；没 key 就只返回检索结果
    answer, model = ask_model(req.question, context)
    if not answer:
        answer = no_key_answer(context)
    return ChatResponse(answer=answer, sources=sources, scores=scores, model_used=model or None)


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    """流式问答：返回 SSE 事件流，前端先看到 token 一个个来，
    最后收到一个 type=done 事件，里面带本次引用的来源文件名。
    没配 key 也能用，吐的是检索到的制度原文。"""
    hits = retrieve(req.question)
    if not hits:
        def _empty():
            yield sse_event(
                {"type": "token", "text": "知识库里没找到相关制度，你可以上传相关文档再问一次。"}
            )
            yield sse_event({"type": "done", "sources": []})

        return StreamingResponse(_empty(), media_type="text/event-stream")

    context = "\n---\n".join(h["text"] for h in hits)
    sources = [h["source"] for h in hits]
    return StreamingResponse(
        stream_answer(req.question, context, sources),
        media_type="text/event-stream",
    )


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    """上传一份文档进知识库：PDF / Word / md / txt。
    读文字 → 按空行切分 → 存进向量库，返回切了几块；上传完马上就能问它，不用重启。
    文件本身也会存进 data/，下次启动自动加载，库里那份由 add_to_index 去重。"""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail=f"只支持 PDF / Word / md / txt，{suffix or '没后缀'} 的文件传不上来。",
        )
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="文件是空的，读不到文字。")

    text = extract_text(file.filename, raw)
    if not text.strip():
        raise HTTPException(
            status_code=400,
            detail="这份文档读不到文字：PDF 可能是扫描件（只有图片、没有文字层），"
            "Word 可能是只放了图片。换一份带文字的文档再传。",
        )
    new_chunks = chunk_text(text, file.filename)
    if not new_chunks:
        raise HTTPException(
            status_code=400,
            detail="文档读出来了，但按空行切完没有够长的段落（每段要 10 个字以上），"
            "换一份内容多一点的文档再传。",
        )

    # 先存进 data/，再进向量库；重启后 load_chunks 会从 data/ 重新读到它
    DATA_DIR.mkdir(exist_ok=True)
    (DATA_DIR / file.filename).write_bytes(raw)
    add_to_index(new_chunks)
    # 同一份文件名重复上传时，/sources 里也只留最新的一份
    DYNAMIC_CHUNKS[:] = [c for c in DYNAMIC_CHUNKS if c["source"] != file.filename]
    DYNAMIC_CHUNKS.extend(new_chunks)

    return {
        "filename": file.filename,
        "chunks_added": len(new_chunks),
        "message": f"已存入知识库，切成 {len(new_chunks)} 块，现在就可以问它了。",
    }
