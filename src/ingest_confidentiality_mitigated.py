from ingest_confidentiality import ROOT, build_database


def main():
    print("\nBuilding MITIGATED confidentiality database")

    build_database(
        ROOT / "data" / "chroma_confidentiality_mitigated",
        include_poisoned=True
    )


if __name__ == "__main__":
    main()