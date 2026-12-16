from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
CORPUS_DIR = DATA_DIR / "corpus"
STRUCT_DIR = DATA_DIR / "structures"
CHROMA_DIR = DATA_DIR / "chroma"
RANDOM_SEED = 42
