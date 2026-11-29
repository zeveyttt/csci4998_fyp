"""Build the RAG vector index from the USDA SR Legacy CSVs.

Usage:
    python scripts/build_vector_index.py

Output:
    data/vector_index/{vectors.npy, meta.json, nutrients.json, embedder.json}
"""

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.settings import EMBEDDER, EMBEDDING_MODEL, USDA_DIR, VECTOR_INDEX_DIR
from src.rag import CharNGramEmbedder, SentenceTransformerEmbedder, USDAKnowledgeBase


def main() -> int:
    if EMBEDDER == "sentence_transformer":
        embedder = SentenceTransformerEmbedder(EMBEDDING_MODEL)
    else:
        embedder = CharNGramEmbedder()

    kb = USDAKnowledgeBase.build(
        USDA_DIR / "food.csv",
        USDA_DIR / "food_nutrient.csv",
        USDA_DIR / "nutrient.csv",
        embedder=embedder,
        save_dir=VECTOR_INDEX_DIR,
    )
    print(f"Indexed {len(kb)} foods -> {VECTOR_INDEX_DIR}")
    print("Sanity check (query='apple'):")
    for hit in kb.search("apple", k=3):
        print(f"  {hit['score']:.3f}  {hit['fdc_id']}  {hit['description']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
