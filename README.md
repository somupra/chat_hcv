# chat_hcv

A RAG (Retrieval-Augmented Generation) chat interface over **H.C. Verma's Concepts of Physics** using the [PageIndex](https://github.com/somu/PageIndex) hierarchical document indexing system.

## How it works

Each query runs a three-step pipeline:

```
User query
  ↓ [LLM] Tree search — selects relevant sections from the indexed ToC
  ↓ [DISK] PDF extraction — pulls raw text for those pages
  ↓ [LLM] Answer generation — streams a grounded answer token-by-token
```

**Optimisations included:**

| Feature | Behaviour |
|---|---|
| Conversation memory | Last 6 turns sent as context so follow-up questions resolve naturally |
| Follow-up detection | Keyword heuristic (`"solve that"`, `"give me the solution"`, …) skips tree search & PDF retrieval and reuses the previous context (⚡ SKIP) |
| Repeated-query cache | Identical tree-search queries return instantly from an in-memory cache (⚡ CACHE) |
| Streaming output | Answer tokens stream live; TTFT (time-to-first-token) shown in the profiler |

After each query a pipeline profiling table is printed showing time and type for every step.

## Setup

### 1. Clone and install dependencies

```bash
git clone <this-repo>
cd chat_hcv
pip install -r requirements.txt
```

### 2. Configure API keys

```bash
cp .env.example .env
# Edit .env and add your key for the backend you want to use
```

Supported backends and their environment variables:

| Backend | Env var | Default model |
|---|---|---|
| Gemini (default) | `GEMINI_API_KEY` | `gemini-2.5-flash` |
| OpenAI | `OPENAI_API_KEY` | `gpt-4o` |
| Anthropic | `ANTHROPIC_API_KEY` | `claude-opus-4-6` |
| Ollama (local) | — | any pulled model |

### 3. Add the PDF

Place the PDF next to `chat.py` and name it `hcv_1_p100.pdf`, or pass a custom path with `--pdf`.

The pre-built index (`results/hcv_1_p100_structure.json`) covers the first 100 pages of Volume 1.

## Usage

```bash
# Default (Gemini flash)
python chat.py

# Pick a different model / backend
python chat.py --model gemini-2.0-flash --backend gemini
python chat.py --model gpt-4o --backend openai
python chat.py --model claude-opus-4-6 --backend anthropic
python chat.py --model llama3 --backend ollama

# Custom structure / PDF
python chat.py --structure results/my_structure.json --pdf my_book.pdf
```

Type `exit` or `quit` to leave the chat.

## File layout

```
chat_hcv/
├── chat.py                          # main chat loop
├── results/
│   └── hcv_1_p100_structure.json   # pre-built PageIndex for HCV Vol.1 p1-100
├── pageindex/                       # vendored PageIndex library
│   ├── utils.py
│   ├── page_index.py
│   └── backends/
│       ├── openai_backend.py
│       ├── anthropic_backend.py
│       ├── gemini_backend.py
│       └── ollama_backend.py
├── requirements.txt
├── .env.example
└── .gitignore
```

## Building your own index

Use [PageIndex](https://github.com/somu/PageIndex) to index a different PDF:

```bash
python -m pageindex.page_index --pdf your_book.pdf --output results/your_structure.json
```

Then run:

```bash
python chat.py --structure results/your_structure.json --pdf your_book.pdf
```
