import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from oxyvision.models import Approach1DataDriven, Approach2PhysioConstrained
from oxyvision.features import FEATURE_COLUMNS

out_dir = ROOT / "outputs" / "exp01"
out_dir.mkdir(parents=True, exist_ok=True)

# Dummy data
N = 100
M = len(FEATURE_COLUMNS)
X_dummy = np.random.rand(N, M)
y_dummy = np.random.uniform(90, 100, N)

model_a1 = Approach1DataDriven()
model_a1.fit(X_dummy, y_dummy)
model_a1.save(out_dir / "model_a1.joblib")

model_a2 = Approach2PhysioConstrained()
model_a2.fit(X_dummy, y_dummy)
model_a2.save(out_dir / "model_a2.joblib")

print("Mock models generated successfully!")
