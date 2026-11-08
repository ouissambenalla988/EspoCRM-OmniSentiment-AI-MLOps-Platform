"""
Verify local datasets in data/ directory.

SemEval 2014 data is included as JSON in the repository.
Amazon Reviews are downloaded on Colab (too large for repo).

Usage (Docker):
    docker compose run --rm task python scripts/download_data_local.py
"""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def check_semeval():
    """Verify SemEval 2014 JSON data files."""
    data_dir = PROJECT_ROOT / "data" / "semeval2014"
    total_sentences = 0
    total_aspects = 0

    for json_file in sorted(data_dir.glob("*.json")):
        with open(json_file, encoding="utf-8") as f:
            records = json.load(f)
        n_asp = sum(len(r["aspects"]) for r in records)
        total_sentences += len(records)
        total_aspects += n_asp
        print(f"  📄 {json_file.name}: {len(records)} sentences, {n_asp} aspects")

    if total_sentences == 0:
        print("  ❌ No JSON files found in data/semeval2014/")
        return False

    print(f"\n  📊 Total: {total_sentences} sentences, {total_aspects} aspects")
    return True


def check_amazon():
    """Check for Amazon Reviews data."""
    data_dir = PROJECT_ROOT / "data" / "amazon_reviews"
    data_dir.mkdir(parents=True, exist_ok=True)

    for ext in ["*.csv", "*.parquet", "*.json"]:
        files = list(data_dir.glob(ext))
        if files:
            for f in files:
                print(f"  ✅ {f.name} ({f.stat().st_size / 1024:.1f} KB)")
            return True

    print("  ⚠️  Pas encore de données Amazon localement.")
    print("     → Elles seront téléchargées sur Colab puis exportées dans le ZIP.")
    return False


if __name__ == "__main__":
    print("=" * 50)
    print("OmniSentiment — Vérification des données")
    print("=" * 50)

    print("\n📦 SemEval 2014 Task 4:")
    check_semeval()

    print("\n📦 Amazon Reviews:")
    check_amazon()

    print(f"\n📁 Dossier data/:")
    for p in sorted((PROJECT_ROOT / "data").rglob("*")):
        if p.is_file():
            print(f"   {p.relative_to(PROJECT_ROOT)} ({p.stat().st_size / 1024:.1f} KB)")
