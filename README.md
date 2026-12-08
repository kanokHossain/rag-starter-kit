# RAG Starter Kit

[![CI](https://github.com/kanokHossain/rag-starter-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/kanokHossain/rag-starter-kit/actions/workflows/ci.yml)
[![Release](https://github.com/kanokHossain/rag-starter-kit/actions/workflows/release.yml/badge.svg)](https://github.com/kanokHossain/rag-starter-kit/actions/workflows/release.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A small, production-minded **retrieval-augmented generation (RAG)** service you can read in an afternoon and run in a minute.

Ask questions over your own documents, get answers **with numbered citations**, and **measure answer quality with built-in evals** so changes to chunking, prompts or models are judged by numbers, not by feel.

- **FastAPI** HTTP API and a `rag` command line
- **Postgres + pgvector** with an HNSW cosine index (or an in-memory store for demos)
- **Any OpenAI-compatible model**: OpenAI, Ollama, vLLM, LM Studio
- **Offline mode**: runs and passes CI with no API key
- **Evals**: retrieval hit rate, keyword recall, latency p50/p95, token totals, and a CI quality gate

## How it works

```mermaid
flowchart LR
    subgraph Ingest
        F[".md / .txt / .pdf"] --> C["Chunk<br/>paragraph-aware, overlapping"]
        C --> E1["Embed"]
        E1 --> DB[("Postgres + pgvector<br/>HNSW cosine index")]
    end
    subgraph Ask
        Q["Question"] --> E2["Embed"]
        E2 --> S["Top-k search<br/>+ score threshold"]
        DB --> S
        S --> P["Prompt with<br/>numbered sources"]
        P --> L["LLM"]
        L --> A["Answer + citations"]
    end
```

1. **Chunking** keeps paragraphs together, splits long ones on sentences, and overlaps neighbouring chunks so an answer on a boundary is still found.
2. **Retrieval** embeds the question, takes the top-k chunks by cosine similarity and drops anything below a minimum score, so weak matches never reach the model.
3. **Answering** sends the numbered sources to the model with a strict prompt: answer only from the sources, cite them as `[1]`, and say "I don't know" otherwise.

## Quick start

### With Docker (API + Postgres)

```bash
git clone https://github.com/kanokHossain/rag-starter-kit.git
cd rag-starter-kit
cp .env.example .env          # optional: add your model settings
docker compose up --build
```

```bash
# index a document
curl -X POST localhost:8000/documents -H 'content-type: application/json' \
  -d '{"source": "refunds.md", "text": "Yearly plans can be refunded in full within 30 days."}'

# or upload a file (.md, .txt, .pdf)
curl -X POST localhost:8000/documents/upload -F file=@data/sample/security.md

# ask
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "Where is Business plan data stored?"}'
```

```json
{
  "question": "Where is Business plan data stored?",
  "text": "Workspaces on the Business plan choose whether their data is stored in the EU (Frankfurt) or the US (Virginia). [1]",
  "citations": [
    { "number": 1, "source": "security.md", "score": 0.4883, "snippet": "# Security and privacy ..." }
  ]
}
```

Interactive API docs are at <http://localhost:8000/docs>.

### Without Docker

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
rag eval evals/sample.yaml     # offline, no API key needed
rag serve                      # API on http://127.0.0.1:8000
```

## Container image

Every push to `main` publishes a multi-arch image (`linux/amd64`, `linux/arm64`) to GitHub Container Registry, tagged `latest` and with the short commit SHA. Version tags (`v1.2.3`) also publish `1.2.3`, `1.2` and `1`.

```bash
docker pull ghcr.io/kanokhossain/rag-starter-kit:latest
docker run --rm -p 8000:8000 ghcr.io/kanokhossain/rag-starter-kit:latest
```

## Use a real model

Everything is configured with `RAG_` environment variables or a `.env` file (see [`.env.example`](.env.example)).

**OpenAI**

```bash
RAG_PROVIDER=openai
RAG_API_KEY=sk-...
RAG_CHAT_MODEL=gpt-4o-mini
RAG_EMBED_MODEL=text-embedding-3-small
RAG_EMBED_DIM=1536
```

**Ollama (local and free)**

```bash
ollama pull llama3.1 && ollama pull nomic-embed-text
RAG_PROVIDER=openai
RAG_BASE_URL=http://localhost:11434/v1
RAG_CHAT_MODEL=llama3.1
RAG_EMBED_MODEL=nomic-embed-text
RAG_EMBED_DIM=768
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `RAG_PROVIDER` | `fake` | `fake` (offline) or `openai` (any OpenAI-compatible API) |
| `RAG_BASE_URL` | OpenAI | API base URL |
| `RAG_API_KEY` | empty | API key, if the provider needs one |
| `RAG_CHAT_MODEL` / `RAG_EMBED_MODEL` | `gpt-4o-mini` / `text-embedding-3-small` | Model names |
| `RAG_EMBED_DIM` | `1536` | Embedding size; must match the model |
| `RAG_STORE` | `memory` | `memory` or `pgvector` |
| `RAG_DATABASE_URL` | local Postgres | Used when `RAG_STORE=pgvector` |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `800` / `120` | Characters per chunk / shared between chunks |
| `RAG_TOP_K` | `4` | Chunks sent to the model |
| `RAG_MIN_SCORE` | `0.2` (`0.05` offline) | Minimum cosine similarity |

The embedding size is fixed when the table is created. Switching to a model with a different size gives a clear error; use a fresh database.

## Evals

An eval dataset is a YAML file of questions, the source that should be retrieved, and words the answer should contain:

```yaml
documents: ../data/sample
cases:
  - question: How long do I have to get a refund on a yearly plan?
    expected_sources: [refund-policy.md]
    expected_keywords: ["30 days"]
```

```console
$ rag eval evals/sample.yaml --min-hit-rate 0.9
indexed 4 files from data/sample
PASS  recall 1.00      0.4 ms  How long do I have to get a refund on a yearly plan?
PASS  recall 1.00      0.3 ms  Can I get my money back on a monthly subscription?
PASS  recall 1.00      0.4 ms  How much does the Team plan cost per user?
PASS  recall 0.00      0.3 ms  Which plan includes single sign-on and audit logs?
...
hit rate 100% · keyword recall 80% · p50 0.3 ms · p95 0.4 ms · tokens 5636
```

| Metric | What it tells you |
| --- | --- |
| **Hit rate** | Share of questions where an expected source was retrieved. Low = fix chunking, embeddings or `top_k`. |
| **Keyword recall** | Share of expected words found in the answer. Low with a good hit rate = fix the prompt or the model. |
| **Latency p50 / p95** | Typical and worst-case response time per question. |
| **Tokens** | Total prompt + completion tokens, for cost tracking. |

The numbers above come from the offline provider, which picks the single best-matching sentence. It retrieves well but cannot combine facts, so it misses two answers; a real model closes that gap. CI runs this eval on every push and **fails the build if the hit rate drops below 90%**. Add `--output report.json` to keep the full per-question report.

## Command line

```bash
rag ingest docs/ handbook.pdf      # index files or folders (needs RAG_STORE=pgvector to persist)
rag ask "What is the refund window?"
rag eval evals/sample.yaml --min-hit-rate 0.9 --output report.json
rag serve --port 8000
```

## Project layout

```
src/rag_kit/
  api.py         FastAPI app: /health, /documents, /documents/upload, /ask
  chunking.py    paragraph- and sentence-aware chunking with overlap
  providers.py   OpenAI-compatible client + offline fake embedder and answerer
  store.py       in-memory store and Postgres/pgvector store
  pipeline.py    ingest, retrieve, prompt, answer with citations
  evals.py       eval datasets and metrics
  cli.py         the `rag` command
data/sample/     example documents for a fictional note-taking app
evals/           example eval dataset
tests/           unit, API, eval and pgvector integration tests
```

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest                                                    # unit + API + eval tests
RAG_TEST_DATABASE_URL=postgresql://postgres:postgres@localhost:5432/rag pytest   # + pgvector
```

## Roadmap

- Hybrid search (pgvector + Postgres full-text) with rank fusion
- Re-ranking step before the prompt
- Streaming answers
- LLM-as-judge faithfulness metric in evals
- Per-document delete and re-index

Contributions and issues are welcome.

## License

[MIT](LICENSE) © Kanok Hossain
