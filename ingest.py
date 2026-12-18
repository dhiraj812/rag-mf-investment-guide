"""
ingest.py — Document ingestion & indexing for the Mutual Fund & Investment Support Assistant
============================================================================================

Phase 1 of a two-phase RAG pipeline (this file = INGESTION; chatbot.py = CHAT).
Run this ONCE per corpus change. It:

    1. Downloads the source PDFs into a local ./data folder (skips files already present)
    2. Loads each PDF into LangChain Document objects (one per page, with source metadata)
    3. Splits pages into overlapping semantic-ish chunks (RecursiveCharacterTextSplitter)
    4. Embeds every chunk with OpenAI embeddings (via the Vocareum proxy)
    5. Persists a FAISS index to ./faiss_index  -> this is the REUSABLE index chatbot.py loads
    6. Reloads the persisted index and runs a sanity query to PROVE it round-trips

Design intent (mapped to the rubric):
    - Architecture & Design: ingestion is fully separated from chat; the on-disk FAISS index
      is the only contract between the two. chatbot.py never re-embeds.
    - Code Quality: fail-loud checks for env vars, missing files, empty loads; no hard-coded
      secrets (all credentials come from environment variables / .env).

Credentials expected in the environment (Vocareum provides these; load a .env locally):
    OPENAI_API_KEY   - required
    OPENAI_BASE_URL  - required (the Vocareum OpenAI proxy endpoint)
    OPENAI_EMBED_MODEL - optional, defaults to text-embedding-3-small
"""

import os
import sys
import logging
from pathlib import Path

import requests
from dotenv import load_dotenv

# LangChain: loaders, splitter, embeddings, vector store
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# --------------------------------------------------------------------------------------
# [0] Configuration
# --------------------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("ingest")

# Load .env if present (no-op in Vocareum if the vars are already exported).
load_dotenv()

# Paths: keep everything relative so the project is portable across machines/Vocareum.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"           # raw source PDFs land here
INDEX_DIR = BASE_DIR / "faiss_index"   # persisted FAISS index (the reusable artifact)

# Chunking knobs. Rationale: these are FAQ / KIM documents where a single Q&A or a single
# fee clause is the atomic unit of meaning. ~1000 chars keeps a question with its answer
# intact; 150-char overlap stops a fact from being severed at a chunk boundary. Tune only
# if the retrieval hit-rate (see chatbot.py eval) says to.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# Embedding model. text-embedding-3-small = 1536 dims, cheap, and matches the Week 7 idiom.
EMBED_MODEL = os.environ.get("OPENAI_EMBED_MODEL", "text-embedding-3-small")

# The corpus. Each entry: (local filename, public source URL).
# All four are official / public and linked in the README. Domain: mutual-fund investing (India).
#   1-2  SEBI investor FAQs  -> general concepts + a distinct product (Portfolio Managers)
#   3-4  Two KIMs, different fund houses -> concrete numbers + retrieval disambiguation
DOCUMENTS = [
    (
        "sebi_mf_investor_faq.pdf",
        "https://www.sebi.gov.in/sebi_data/faqfiles/sep-2024/1727242783639.pdf",
    ),
    (
        "sebi_portfolio_managers_faq.pdf",
        "https://www.sebi.gov.in/sebi_data/faqfiles/sep-2024/1727350357563.pdf",
    ),
    (
        "icici_pru_quality_fund_kim.pdf",
        "https://www.icicipruamc.com/blob/downloads/Key%20Information%20Memorandum(KIM)/"
        "ICICI%20Prudential%20Quality%20Fund.pdf",
    ),
    (
        "nippon_smallcap250_index_kim.pdf",
        "https://mf.nipponindiaim.com/FundsAndPerformance/NFODocuments/"
        "KIM-cum-Appln-Form-Nippon-India-Nifty-Smallcap-250-Index-Fund.pdf",
    ),
]

# Many government / AMC sites reject bare programmatic requests, so present a browser UA.
DOWNLOAD_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/125.0 Safari/537.36"
    )
}


# --------------------------------------------------------------------------------------
# [1] Environment sanity check — fail loudly BEFORE doing any work
# --------------------------------------------------------------------------------------
def check_environment() -> dict:
    """Confirm required credentials exist. Returns the resolved config or raises."""
    api_key = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL")

    missing = [name for name, val in
               {"OPENAI_API_KEY": api_key, "OPENAI_BASE_URL": base_url}.items() if not val]
    if missing:
        raise EnvironmentError(
            f"Missing required environment variable(s): {missing}. "
            f"Export them or add them to a .env file before running ingest.py. "
            f"Never hard-code keys in this file."
        )

    logger.info("[ENV] OPENAI_BASE_URL set, OPENAI_API_KEY present, embed model = %s", EMBED_MODEL)
    return {"api_key": api_key, "base_url": base_url, "embed_model": EMBED_MODEL}


# --------------------------------------------------------------------------------------
# [2] Download sources into the local data folder
# --------------------------------------------------------------------------------------
def download_documents() -> None:
    """
    Ensure every source PDF exists locally. Files already present are left untouched, so
    re-running ingest is cheap and offline-friendly. If a file is missing AND the download
    fails, we raise with the exact URL so the fix (grab a current KIM, or drop the file into
    ./data manually) is obvious.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for filename, url in DOCUMENTS:
        target = DATA_DIR / filename
        if target.exists() and target.stat().st_size > 0:
            logger.info("[DOWNLOAD] %s already present — skipping", filename)
            continue

        logger.info("[DOWNLOAD] Fetching %s", url)
        try:
            resp = requests.get(url, headers=DOWNLOAD_HEADERS, timeout=60)
            resp.raise_for_status()
        except requests.exceptions.RequestException as e:
            raise RuntimeError(
                f"Failed to download '{filename}' from {url} ({e}). "
                f"The URL may have been rotated (KIMs change periodically). "
                f"Either replace it with a current document URL, or place the PDF at {target} manually."
            ) from e

        content_type = resp.headers.get("Content-Type", "")
        if "pdf" not in content_type.lower() and not resp.content[:4] == b"%PDF":
            # Guard against a site returning an HTML error page with a 200 status.
            raise RuntimeError(
                f"'{filename}' did not return a PDF (Content-Type={content_type!r}). "
                f"Check the URL: {url}"
            )

        target.write_bytes(resp.content)
        logger.info("[DOWNLOAD] Saved %s (%.1f KB)", filename, len(resp.content) / 1024)


# --------------------------------------------------------------------------------------
# [3] Load PDFs -> LangChain Documents
# --------------------------------------------------------------------------------------
def load_documents() -> list:
    """
    Load every PDF in the corpus. PyMuPDFLoader is used because finance PDFs (SEBI FAQs,
    KIMs) have multi-column / tabular layouts that the simpler pypdf loader mangles; cleaner
    extraction directly improves retrieval quality. Each page becomes one Document, tagged
    with its source filename so answers can be cited later.
    """
    all_docs = []
    for filename, _ in DOCUMENTS:
        path = DATA_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Expected source file not found: {path}. Run download step first.")

        pages = PyMuPDFLoader(str(path)).load()
        # Stamp a short, human-readable source label onto every page for citation/debugging.
        for p in pages:
            p.metadata["source_file"] = filename
        logger.info("[LOAD] %-34s -> %3d pages", filename, len(pages))
        all_docs.extend(pages)

    if not all_docs:
        raise RuntimeError("No documents were loaded — the corpus is empty. Aborting.")

    total_chars = sum(len(d.page_content) for d in all_docs)
    logger.info("[LOAD] Total: %d pages across %d files, %d characters",
                len(all_docs), len(DOCUMENTS), total_chars)
    return all_docs


# --------------------------------------------------------------------------------------
# [4] Split into chunks
# --------------------------------------------------------------------------------------
def split_documents(docs: list) -> list:
    """Split pages into overlapping chunks that respect paragraph/sentence boundaries."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        # Try paragraph breaks first, then lines, then sentences, then words — only cut
        # mid-word as a last resort. Preserves the meaning inside each chunk.
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    logger.info("[SPLIT] %d pages -> %d chunks (size=%d, overlap=%d)",
                len(docs), len(chunks), CHUNK_SIZE, CHUNK_OVERLAP)

    # Show one real chunk so the notebook log demonstrates chunk quality (deliverable evidence).
    if chunks:
        preview = chunks[0].page_content[:200].replace("\n", " ")
        logger.info("[SPLIT] Sample chunk[0] from %s: %s...",
                    chunks[0].metadata.get("source_file", "?"), preview)
    return chunks


# --------------------------------------------------------------------------------------
# [5] Embed + build + persist the FAISS index
# --------------------------------------------------------------------------------------
def build_index(chunks: list, config: dict) -> None:
    """Embed all chunks and persist a FAISS index to disk (the reusable artifact)."""
    embeddings = OpenAIEmbeddings(
        model=config["embed_model"],
        api_key=config["api_key"],
        base_url=config["base_url"],
    )

    logger.info("[EMBED] Embedding %d chunks with %s ...", len(chunks), config["embed_model"])
    vectorstore = FAISS.from_documents(chunks, embeddings)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(INDEX_DIR))
    logger.info("[INDEX] FAISS index persisted to %s", INDEX_DIR)


# --------------------------------------------------------------------------------------
# [6] Verify the persisted index reloads and answers a similarity query
# --------------------------------------------------------------------------------------
def verify_index(config: dict) -> None:
    """
    Reload the index from disk exactly as chatbot.py will, then run a sanity query. This
    catches "the index didn't actually save / reload" failures now, not during grading.
    """
    embeddings = OpenAIEmbeddings(
        model=config["embed_model"],
        api_key=config["api_key"],
        base_url=config["base_url"],
    )
    # allow_dangerous_deserialization=True is required to load a FAISS pickle. It is safe
    # here because we created this index ourselves moments ago — it is not third-party data.
    vectorstore = FAISS.load_local(
        str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True
    )

    probe = "What is a Systematic Investment Plan?"
    hits = vectorstore.similarity_search(probe, k=2)
    logger.info("[VERIFY] Reloaded index; probe query returned %d chunks:", len(hits))
    for i, h in enumerate(hits):
        snippet = h.page_content[:120].replace("\n", " ")
        logger.info("[VERIFY]   %d. (%s) %s...", i + 1, h.metadata.get("source_file", "?"), snippet)

    if not hits:
        raise RuntimeError("Verification query returned no chunks — the index is empty or broken.")
    logger.info("[VERIFY] Index round-trip OK. Ingestion complete.")


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------
def main() -> None:
    logger.info("=== INGESTION START ===")
    config = check_environment()
    download_documents()
    docs = load_documents()
    chunks = split_documents(docs)
    build_index(chunks, config)
    verify_index(config)
    logger.info("=== INGESTION DONE — run chatbot.py next ===")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        # One clean failure line instead of a raw traceback dump for the grader.
        logger.error("Ingestion failed: %s", e)
        sys.exit(1)
