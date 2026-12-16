"""Redraw assets/training_curves.png from results/training_history.json.

    python scripts/make_charts.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    h = json.load(open(os.path.join(ROOT, "results", "training_history.json")))
    epochs = h.get("epochs", list(range(1, len(h["train_loss"]) + 1)))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4), dpi=150)
    a1.plot(epochs, h["train_loss"], color="#8fb0d6", lw=2, label="training")
    a1.plot(epochs, h["val_loss"], color="#1f3f66", lw=2, label="validation")
    a1.set_title("Loss", fontsize=10)
    a2.plot(epochs, h["train_acc"], color="#8fb0d6", lw=2, label="training")
    a2.plot(epochs, h["val_acc"], color="#1f3f66", lw=2, label="validation")
    best = max(range(len(h["val_acc"])), key=lambda i: h["val_acc"][i])
    a2.scatter([epochs[best]], [h["val_acc"][best]], color="#c0392b", zorder=3)
    a2.annotate(f"best: {h['val_acc'][best]:.2f}% (epoch {epochs[best]})", (epochs[best], h["val_acc"][best]),
                xytext=(-150, -45), textcoords="offset points", fontsize=8, color="#c0392b")
    a2.set_title("Accuracy (%)", fontsize=10)
    for a in (a1, a2):
        a.set_xlabel("Epoch")
        a.grid(alpha=0.3)
        a.spines[["top", "right"]].set_visible(False)
        a.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "assets", "training_curves.png"))
    print(f"best validation accuracy {h['val_acc'][best]:.2f}% at epoch {epochs[best]}")


if __name__ == "__main__":
    main()
