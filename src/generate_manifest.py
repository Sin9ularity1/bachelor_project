
import hashlib
import json
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[1]
TRUSTED_DOCUMENTS_DIR = ROOT / "documents" / "clean"
MANIFEST_PATH = ROOT / "security" / "trusted_manifest.json"


def main():
    if MANIFEST_PATH.exists():
        raise FileExistsError(
            "A trusted manifest already exists. "
            "Automatic replacement is not permitted."
        )

    document_files = sorted(
        TRUSTED_DOCUMENTS_DIR.glob("*.txt")
    )

    if not document_files:
        raise RuntimeError("No trusted documents found.")

    manifest = {}

    for file in document_files:
        file_hash = hashlib.sha256(
            file.read_bytes()
        ).hexdigest()

        manifest[file.name] = file_hash

        print(f"Approved: {file.name}")

    MANIFEST_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    with MANIFEST_PATH.open("x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    print("\n-----------------------------")
    print("Trusted manifest generated")
    print(f"Approved documents: {len(manifest)}")
    print(f"Hash algorithm: SHA-256")
    print(f"Manifest: {MANIFEST_PATH}")
    print("-----------------------------")


if __name__ == "__main__":
    main()
