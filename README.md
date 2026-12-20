# RAG 文档问答聊天机器人

个人实践项目。基于开源 RAG Chatbot 的结构进行二次学习，场景换成企业 IT 知识库：把打印机、AD 域账号、VPN 等高频故障处理文档做成可以上传、检索、问答的形式。

## 功能

- 上传 PDF / Word / md / txt 文档，自动加载、切分、embedding 向量化并存入 ChromaDB
- 提问时先语义检索相关片段，再拼装提示词调用大模型生成回答，并返回引用来源
- SSE 流式问答，一边生成一边返回
- 没配 API key 也能运行，问答接口返回检索到的原文片段

## 技术栈

Python · FastAPI · LangChain（RecursiveCharacterTextSplitter 文档切分，500 字/块、重叠 80 字）· ChromaDB · sentence-transformers（BAAI/bge-small-zh-v1.5）· DeepSeek API（OpenAI 兼容接口）

## 快速开始

```bash
pip install -r requirements.txt
cp .env.example .env   # 填入自己的 DEEPSEEK_API_KEY，不填也能跑检索演示
uvicorn main:app --reload
```

打开 http://127.0.0.1:8000/docs 在线试接口。第一次运行会下载约 100MB 的 embedding 模型；国内网络慢可以先设置 `HF_ENDPOINT=https://modelscope.cn`。

## 接口

| 接口 | 说明 |
|---|---|
| `POST /upload` | 上传文档（PDF / Word / md / txt），切分后存入向量库 |
| `POST /query` | 文档问答，返回回答、引用来源和向量距离 |
| `POST /chat/stream` | 流式问答（SSE），最后一条事件带引用来源 |
| `GET /health` | 健康检查，返回知识库片段数 |
| `GET /sources` | 查看知识库中的片段，检查切分结果 |

示例：

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "打印机脱机怎么办"}'
```

## 项目结构

```
main.py            全部后端：切分 → 向量检索 → 拼提示词 → 调用大模型
data/              示例知识库：打印机 / AD 域账号 / VPN 三份文档，上传的文档也存这里
requirements.txt   依赖
.env.example       API key 配置模板
chroma_db/         向量库本地文件，首次运行自动生成（不提交到仓库）
```

## 参考

- 结构参考：[Abrash-Official/Rag_Chatbot](https://github.com/Abrash-Official/Rag_Chatbot)（FastAPI + LangChain + ChromaDB 的 RAG 文档问答结构）
