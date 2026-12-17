# PDF Chatbot – Local RAG with Ollama & LangChain

Ask questions about any PDF in natural language – **100% local and offline**.
No API keys, no cloud: your documents never leave your machine.

```
You: Which framework was used for the blood bank app?

Bot: The blood bank application was built with Django and SQLite.
     (Sources: page 2)
```

## Demo

Asking questions about a CV (answers come only from the document, with source pages):

![Demo: questions about skills, projects and studies](screenshots/demo-1.png)

Questions outside the document are declined, and questions in other languages are answered in that language:

![Demo: off-topic question and a question in German](screenshots/demo-2.png)

## How it works

This project uses **Retrieval-Augmented Generation (RAG)**:

```
PDF ──► split into chunks ──► embeddings ──► vector store
                                                  │
Question ──► embedding ──► similarity search ─────┘
                                │
                     top-k relevant chunks
                                │
                    LLM (Llama 3.2 via Ollama)
                                │
                     Answer + source pages
```

1. **Load & split** – the PDF is read page by page and split into overlapping chunks (1000 characters, 200 overlap).
2. **Embed** – each chunk is turned into a vector with the `nomic-embed-text` embedding model.
3. **Retrieve** – for each question, the most similar chunks are found in the vector store.
4. **Generate** – the local LLM answers **only** from those chunks and shows the source pages.

## Tech stack

- **Python 3.10+**
- **[Ollama](https://ollama.com)** – runs LLMs locally
- **[LangChain](https://python.langchain.com)** – prompt templates, chains, vector store, text splitting
- **pypdf** – PDF text extraction

## Setup

1. Install Ollama from [ollama.com/download](https://ollama.com/download), then pull the models:

   ```bash
   ollama pull llama3.2
   ollama pull nomic-embed-text
   ```

2. Clone the repo and install the dependencies:

   ```bash
   git clone https://github.com/<your-username>/pdf-chatbot.git
   cd pdf-chatbot
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

## Usage

```bash
python pdf_chat.py path/to/document.pdf
```

Options:

| Option | Default | Description |
|---|---|---|
| `--model` | `llama3.2` | Ollama chat model (e.g. `mistral`, `phi3`) |
| `--embed-model` | `nomic-embed-text` | Ollama embedding model |
| `--k` | `4` | Number of chunks retrieved per question |

Type `exit` to quit.

## Why local?

Many documents – contracts, internal reports, personal data – should not be uploaded to a cloud AI.
Running the model locally keeps the data private, which is especially relevant in regulated
industries like banking and healthcare.

## Limitations & ideas

- Scanned PDFs (images) are not supported – OCR could be added with Tesseract.
- The vector store lives in memory; [Chroma](https://www.trychroma.com) could persist it between runs.
- A web UI with Streamlit would make it easier to use.
- Chat history could be added so follow-up questions keep their context.
