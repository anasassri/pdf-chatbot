"""
PDF Chatbot – ask questions about any PDF using a local LLM.

Runs fully offline with Ollama + LangChain (Retrieval-Augmented Generation).

Usage:
    python pdf_chat.py path/to/document.pdf
    python pdf_chat.py document.pdf --model mistral --k 6
"""

import argparse
import sys
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant that answers questions about a PDF document.\n"
     "Use ONLY the context below. If the answer is not in the context, say that "
     "you cannot find it in the document. Answer in the language of the question.\n\n"
     "Context:\n{context}"),
    ("human", "{question}"),
])


def load_and_split(pdf_path: Path, chunk_size: int = 1000, overlap: int = 200) -> list[Document]:
    """Load a PDF and split it into overlapping text chunks."""
    reader = PdfReader(pdf_path)
    pages = [
        Document(page_content=page.extract_text() or "", metadata={"page": i, "source": pdf_path.name})
        for i, page in enumerate(reader.pages)
    ]
    if not any(p.page_content.strip() for p in pages):
        raise ValueError("No text found in the PDF (is it a scanned image?).")
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    return splitter.split_documents(pages)


def build_vector_store(chunks: list[Document], embeddings) -> InMemoryVectorStore:
    """Embed all chunks and store them in an in-memory vector store."""
    return InMemoryVectorStore.from_documents(chunks, embeddings)


def format_context(docs: list[Document]) -> str:
    """Join retrieved chunks into one context string with page labels."""
    return "\n\n".join(
        f"[Page {d.metadata.get('page', 0) + 1}]\n{d.page_content}" for d in docs
    )


def answer(question: str, store: InMemoryVectorStore, llm, k: int = 4) -> tuple[str, list[int]]:
    """Retrieve the k most relevant chunks and let the LLM answer from them."""
    docs = store.similarity_search(question, k=k)
    chain = PROMPT | llm | StrOutputParser()
    text = chain.invoke({"context": format_context(docs), "question": question})
    pages = sorted({d.metadata.get("page", 0) + 1 for d in docs})
    return text, pages


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with a PDF using a local LLM (Ollama).")
    parser.add_argument("pdf", type=Path, help="Path to the PDF file")
    parser.add_argument("--model", default="llama3.2", help="Ollama chat model (default: llama3.2)")
    parser.add_argument("--embed-model", default="nomic-embed-text",
                        help="Ollama embedding model (default: nomic-embed-text)")
    parser.add_argument("--k", type=int, default=4, help="Number of chunks to retrieve (default: 4)")
    args = parser.parse_args()

    if not args.pdf.is_file():
        sys.exit(f"File not found: {args.pdf}")

    print(f"Loading {args.pdf.name} ...")
    try:
        chunks = load_and_split(args.pdf)
        print(f"Split into {len(chunks)} chunks. Creating embeddings ...")
        store = build_vector_store(chunks, OllamaEmbeddings(model=args.embed_model))
    except ValueError as e:
        sys.exit(str(e))
    except Exception as e:  # mostly: Ollama not running or model not pulled
        sys.exit(f"Error: {e}\nIs Ollama running? Did you run 'ollama pull {args.embed_model}'?")

    llm = ChatOllama(model=args.model, temperature=0)
    print("Ready! Ask a question about the document (type 'exit' to quit).\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"exit", "quit", "q"}:
            break
        if not question:
            continue
        try:
            text, pages = answer(question, store, llm, k=args.k)
        except Exception as e:
            print(f"Error: {e}\nDid you run 'ollama pull {args.model}'?\n")
            continue
        print(f"\nBot: {text}\n     (Sources: page {', '.join(map(str, pages))})\n")

    print("Bye!")


if __name__ == "__main__":
    main()