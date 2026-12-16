"""Re-check the saved model on the exact validation split used in training.

    python scripts/check_validation.py      # needs GTSRB/GTSRB/Training next to ImageClassification.py

ImageClassification.py seeds the random generators with 42 and then takes a random 80/20 split
of the training images, so the same validation set can be rebuilt here. This script:
  1. counts how many validation images come from a sign "track" (30 consecutive frames of one
     physical sign, file name TTTTT_FFFFF.ppm) that also has frames in the training split,
  2. measures accuracy on clean validation images (resize + normalise only, like the test set),
  3. measures accuracy on augmented validation images, which is what the training log reports,
     because the validation split is taken from the dataset that uses the training transform,
  4. compares the test predictions of this run with the ones submitted in April 2026,
  5. saves everything to results/validation_check.json.
"""
import json
import os
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import transforms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
import ImageClassification as IC  # noqa: E402

NORM = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
TRAIN_T = transforms.Compose([
    transforms.Resize((32, 32)), transforms.RandomCrop(32, padding=4),
    transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(), NORM])
CLEAN_T = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor(), NORM])


def predict(model, subset, dataset, transform, seed):
    dataset.transform = transform
    torch.manual_seed(seed)
    preds, labels = [], []
    with torch.no_grad():
        for x, y in DataLoader(subset, batch_size=256, shuffle=False):
            preds += model(x).argmax(1).tolist()
            labels += y.tolist()
    return np.array(preds), np.array(labels)


def read_labels(path):
    return [int(x) for x in open(path).read().split()]


def main():
    torch.manual_seed(IC.RANDOM_SEED)
    np.random.seed(IC.RANDOM_SEED)
    random.seed(IC.RANDOM_SEED)
    full = IC.GTSRBDataset(IC.TRAIN_DIR, transform=TRAIN_T, mode="train")
    n_train = int(0.8 * len(full))
    train_split, val_split = random_split(full, [n_train, len(full) - n_train])

    def track(i):
        return full.labels[i], os.path.basename(full.image_paths[i]).split("_")[0]
    train_tracks = {track(i) for i in train_split.indices}
    shared = sum(track(i) in train_tracks for i in val_split.indices)

    model = IC.CNN()
    model.load_state_dict(torch.load("model/best_model.pth", map_location="cpu"))
    model.eval()

    p, l = predict(model, val_split, full, CLEAN_T, seed=0)
    clean_acc = 100 * (p == l).mean()
    aug_accs = [100 * np.mean(np.equal(*predict(model, val_split, full, TRAIN_T, seed=100 + r))) for r in range(3)]

    cm = np.zeros((IC.NUM_CLASSES, IC.NUM_CLASSES), int)
    for pi, li in zip(p, l):
        cm[li, pi] += 1
    confusions = sorted(((int(i), int(j), int(cm[i, j])) for i in range(IC.NUM_CLASSES)
                         for j in range(IC.NUM_CLASSES) if i != j and cm[i, j]), key=lambda t: -t[2])

    now = read_labels("results/test_predictions.txt")
    april = read_labels("results/test_predictions_submitted_2026-04.txt")
    agree = 100 * np.mean(np.equal(now, april))

    out = {"n_train": len(train_split), "n_val": len(val_split),
           "val_images_from_tracks_also_in_train": shared,
           "val_acc_clean": round(clean_acc, 2), "val_errors_clean": int((p != l).sum()),
           "val_acc_augmented_runs": [round(a, 2) for a in aug_accs],
           "test_predictions_agreement_with_april_submission": round(agree, 2),
           "top_confusions_true_pred_count": confusions[:15],
           "per_class_acc_clean": [round(100 * x, 2) for x in cm.diagonal() / cm.sum(1)],
           "per_class_count": cm.sum(1).tolist()}
    json.dump(out, open("results/validation_check.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("per_class")}, indent=1))


if __name__ == "__main__":
    main()
