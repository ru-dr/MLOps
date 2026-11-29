import sys
from pathlib import Path

# The lab imports modules flat (e.g. `from predict import ...`), as when run from src/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
