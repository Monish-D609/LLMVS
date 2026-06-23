import numpy as np
import matplotlib.pyplot as plt

scores = np.load("outputs/debug_scores/fold_0_pred.npy")

plt.figure(figsize=(10,4))

plt.plot(scores, linewidth=2)

plt.xlabel("Frame Index")
plt.ylabel("Importance Score")
plt.title("Predicted Frame Importance Scores")

plt.grid(True)

plt.savefig("importance_scores.png", dpi=300)

plt.show()