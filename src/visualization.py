import matplotlib.pyplot as plt
from data_preprocessing import *
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from main import *





plt.scatter(y_test, predictions, alpha=0.7)

plt.plot([0, 50], [0, 50], linestyle="--")

plt.xlabel("Actual MPG")
plt.ylabel("Predicted MPG")
plt.title("Predicted vs Actual MPG")
plt.show()