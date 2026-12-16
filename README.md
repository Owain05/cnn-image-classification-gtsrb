# CNN-Based Image Classification on GTSRB (基于CNN的图像分类)

A convolutional neural network in PyTorch that classifies German traffic signs into 43 classes (GTSRB dataset). Individual lab for the Deep Learning course (深度学习, Lab 1) at Beijing Institute of Technology, spring 2026.

![Training curves](assets/training_curves.png)

## Results

| | Submitted run (April 2026) | Re-run of the same code (December 2026) |
|---|---|---|
| Best validation accuracy | 99.91% (epoch 50) | 99.92% (epoch 44) |
| Training accuracy at epoch 50 | 99.51% | 99.47% |
| Test set (12,630 images) | predictions submitted, no labels | predictions saved, no labels |

The April numbers are from the lab report. That run's training log and model file weren't kept, so I re-ran the same code for 50 epochs on CPU. The only changes: the training and test calls, which were commented out in the submitted version, are switched back on, and outputs go to `results/` and `model/`. The re-run's log, model and predictions are in `results/` and `model/`. Every checkpoint of the April run (epochs 1, 5, 10, …, 50) is within 3 points of the re-run, and from epoch 15 on within 1 point.

### What the validation score does and doesn't show

- **Validation images overlap with training images.** GTSRB stores each physical sign as a *track*: 30 consecutive frames of the same sign. The random 80/20 split put frames from **every** validation track into the training split too (5,328 of 5,328 images). The validation score therefore mostly measures recognising near-copies of training images.
- **The two runs disagree on the test set.** Both models score about 99.9% on validation, but they give the same answer for only **86.3%** of the 12,630 test images. If both were 99.9% accurate on the test set, they would agree on at least 99.8%. So at least one of them gets roughly 7% of the test images or more wrong, and the validation score overstates how well the model handles signs it hasn't seen.
- **Validation images are augmented.** The validation split is taken from the dataset that uses the training transform (random crop, rotation, colour jitter), so the logged validation accuracy is measured on augmented images. On clean images (resize and normalise only, as for the test set), the saved model also scores 99.92%: 4 errors in 5,328.
- **Validation accuracy is above training accuracy** in all 50 epochs. Training accuracy is measured with dropout on and on augmented images, and the validation images overlap with the training data.

All of this comes from [`scripts/check_validation.py`](scripts/check_validation.py). The training script fixes the random seed (42), so the script can rebuild the exact validation split. Results are in [`results/validation_check.json`](results/validation_check.json).

## The model

```
input 3×32×32
→ conv 3×3, 64  → BN → ReLU → max-pool 2×2     (16×16)
→ conv 3×3, 128 → BN → ReLU → max-pool 2×2     (8×8)
→ conv 3×3, 256 → BN → ReLU → max-pool 2×2     (4×4)
→ flatten 4,096 → FC 512 → ReLU → dropout 0.5 → FC 43
```

- 2,491,435 parameters
- **Data:** each image is cropped to the sign using the ROI box in GTSRB's annotation files, then resized to 32×32. The course's copy of GTSRB has 26,640 training images in 43 classes (the IJCNN 2011 competition training set) and 12,630 test images without labels.
- **Augmentation (training):** random crop (padding 4), rotation ±10°, shift ±10%, scale 0.9–1.1, colour jitter 0.2. Normalised to mean 0.5, std 0.5.
- **Training:** Adam (lr 0.001, weight decay 1e-4), cross-entropy loss, batch size 64, 50 epochs. The learning rate decays by 0.95 every epoch (`ExponentialLR`), and the model with the best validation accuracy is kept.

## Run it

Put the dataset at `GTSRB/GTSRB/Training/<class>/` and `GTSRB/GTSRB/Final_Test/Images/` (the [official GTSRB layout](https://benchmark.ini.rub.de/gtsrb_dataset.html)). Then:

```bash
pip install -r requirements.txt
python ImageClassification.py         # train 50 epochs, save model/best_model.pth, predict the test set
python scripts/check_validation.py    # rebuild the validation split and re-check the saved model
python scripts/make_charts.py         # redraw assets/training_curves.png
```

Training took about 70 minutes on a 2-core CPU.

## What I'd change

- **Split by track, not by image**, so validation signs are signs the model has never seen
- **Validate on clean images** by giving the validation split the test-time transform
- **Score on the official GTSRB test labels**, which the course didn't provide

## Files

```
ImageClassification.py                          dataset, model, training, validation and test prediction
model/best_model.pth                            model from the re-run (best validation epoch, 44)
results/training_history.json                   loss and accuracy per epoch, re-run
results/training_validation_curves.png          curves drawn by ImageClassification.py, re-run
results/confusion_matrix.png                    validation confusion matrix drawn by ImageClassification.py, re-run
results/test_predictions.txt                    test predictions, re-run
results/test_predictions_submitted_2026-04.txt  test predictions submitted in April 2026
results/validation_check.json                   output of scripts/check_validation.py
scripts/check_validation.py                     rebuilds the validation split and re-checks the model
scripts/make_charts.py                          redraws the chart in this README
```
