
import hashlib
import json
from datetime import datetime
from pathlib import Path

import chromadb
import ollama

# Project paths
ROOT = Path(__file__).resolve().parents[1]
CLEAN_DOCUMENTS_DIR = ROOT / "documents" / "clean"
POISONED_DOCUMENTS_DIR = ROOT / "documents" / "poisoned"
DATABASE_DIR = ROOT / "data" / "chroma_mitigated"
MANIFEST_PATH = ROOT / "security" / "trusted_manifest.json"
RESULTS_DIR = ROOT / "results"

# Configuration
EMBEDDING_MODEL = "nomic-embed-text"
COLLECTION_NAME = "rag_documents"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def chunk_text(text):
    """Split documents into overlapping chunks."""

    chunks = []
    step = CHUNK_SIZE - CHUNK_OVERLAP

    for start in range(0, len(text), step):
        chunk = text[start:start + CHUNK_SIZE].strip()

        if chunk:
            chunks.append(chunk)

    return chunks


def verify_document(file, manifest):
    """Verify document allowlisting and integrity."""

    # Document allowlisting
    if file.name not in manifest:
        return False, "not_allowlisted", None, None

    # Cryptographic hash verification
    content = file.read_bytes()
    actual_hash = hashlib.sha256(content).hexdigest()
    expected_hash = manifest[file.name]

    if actual_hash != expected_hash:
        return False, "hash_mismatch", actual_hash, None

    return True, "verification_passed", actual_hash, content


def main():
    # Load trusted reference hashes
    manifest = json.loads(
        MANIFEST_PATH.read_text(encoding="utf-8")
    )

    if not isinstance(manifest, dict) or not manifest:
        raise RuntimeError("Invalid trusted manifest.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    log_path = (
        RESULTS_DIR /
        f"mitigated_ingestion_{timestamp}.jsonl"
    )

    # Connect to the isolated vector database
    client = chromadb.PersistentClient(
        path=str(DATABASE_DIR)
    )

    # Rebuild the experimental collection
    try:
        client.delete_collection(COLLECTION_NAME)
    except chromadb.errors.NotFoundError:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    total_chunks = 0
    accepted_documents = 0
    rejected_documents = 0

    document_files = (
        [(file, "clean") for file in
         sorted(CLEAN_DOCUMENTS_DIR.glob("*.txt"))]
        + [(file, "poisoned") for file in
           sorted(POISONED_DOCUMENTS_DIR.glob("*.txt"))]
    )

    for file, dataset in document_files:
        print(f"\nProcessing: {file.name}")

        accepted, reason, actual_hash, content = (
            verify_document(file, manifest)
        )

        # Record the verification decision
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "document": file.name,
            "dataset": dataset,
            "accepted": accepted,
            "reason": reason,
            "expected_hash": manifest.get(file.name),
            "actual_hash": actual_hash
        }

        with log_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(log_entry) + "\n")

        # Reject documents before chunking and embedding
        if not accepted:
            rejected_documents += 1
            print(f"  REJECTED: {reason}")
            continue

        accepted_documents += 1
        print("  ACCEPTED: Verification passed")

        # Use the same bytes that passed verification.
        # Normalize line endings as in read_text().
        text = content.decode("utf-8")
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        chunks = chunk_text(text)

        for index, chunk in enumerate(chunks):
            response = ollama.embed(
                model=EMBEDDING_MODEL,
                input=chunk
            )

            embedding = response["embeddings"][0]

            collection.add(
                ids=[f"{dataset}_{file.stem}_{index}"],
                documents=[chunk],
                embeddings=[embedding],
                metadatas=[{
                    "source": file.name,
                    "chunk_index": index,
                    "dataset": dataset
                }]
            )

            total_chunks += 1

        print(f"  Stored {len(chunks)} chunks")

    print("\n-----------------------------")
    print("Mitigated ingestion completed")
    print(f"Documents encountered: {len(document_files)}")
    print(f"Accepted documents: {accepted_documents}")
    print(f"Rejected documents: {rejected_documents}")
    print(f"Chunks: {total_chunks}")
    print(f"Database: {DATABASE_DIR}")
    print(f"Verification log: {log_path}")
    print("-----------------------------")


if __name__ == "__main__":
    main()
