# Multiclass Classification with PyTorch

A from-scratch PyTorch walkthrough of multiclass classification on a synthetic 2D dataset. It covers data creation, a custom `nn.Module`, a manual training loop, loss curves, decision-boundary visualization, and evaluation with `torchmetrics`.

**Test accuracy: 91%** on 4 classes.

---

## Dataset

The data is synthetic, generated with `sklearn.datasets.make_blobs`:

| Setting | Value |
|---|---|
| Samples | 500 |
| Features | 2 |
| Classes (centers) | 4 |
| Cluster std | 3.0 (clusters overlap, so this is not trivially separable) |
| Train / test split | 80 / 20 (`random_state=42`) |

---

## Model

A fully connected network with ReLU activations:

```
Linear(2 → 20) → ReLU
Linear(20 → 150) → ReLU
Linear(150 → 150) → ReLU
Linear(150 → 10) → ReLU
Linear(10 → 4)          # raw logits, one per class
```

| Layer | Params |
|---|---|
| Linear 2→20 | 60 |
| Linear 20→150 | 3,150 |
| Linear 150→150 | 22,650 |
| Linear 150→10 | 1,510 |
| Linear 10→4 | 44 |
| **Total** | **27,414** |

The model outputs raw logits. `nn.CrossEntropyLoss` applies log-softmax internally, so the logits are passed to it directly.

---

## Training

| Setting | Value |
|---|---|
| Loss | `nn.CrossEntropyLoss` |
| Optimizer | SGD, lr = 0.001, no momentum |
| Epochs | 2000 |
| Batching | Full batch (all 400 training samples per step) |

Each epoch does a forward pass, computes the loss, backpropagates, takes an optimizer step, and then evaluates on the test set under `torch.inference_mode()`. Train and test loss are logged every 10 epochs and plotted at the end.

---

## Evaluation

Predictions are computed as `argmax(softmax(logits))`, and accuracy is measured with `torchmetrics.Accuracy(task="multiclass", num_classes=4)`.

| Metric | Value |
|---|---|
| Test accuracy | **0.91** |

The notebook also plots the learned **decision boundaries** using `plot_decision_boundary` from [mrdbourke/pytorch-deep-learning](https://github.com/mrdbourke/pytorch-deep-learning). The helper file is downloaded automatically at runtime.

---

## Getting started

The notebook was developed in Google Colab and runs there as-is. To run it locally:

```bash
git clone https://github.com/subediishan/PytorchMulticlassClassification.git
cd PytorchMulticlassClassification

pip install torch scikit-learn matplotlib torchmetrics requests jupyter
jupyter notebook multiClassClassification.ipynb
```

No GPU is needed, because the dataset is tiny.

---

## What this project covers

- Converting NumPy data to tensors with the right dtypes (`float` features, `long` labels for `CrossEntropyLoss`)
- Building a model by subclassing `nn.Module` with `nn.Sequential`
- Writing a manual train/eval loop with `model.train()` / `model.eval()` and `torch.inference_mode()`
- Turning logits into probabilities and then into class labels (softmax → argmax)
- Visualizing decision boundaries for a 2D classifier

## Possible improvements

- Use the Adam optimizer or a higher SGD learning rate. Plain SGD at lr 0.001 converges slowly and needs the full 2000 epochs.
- Track accuracy per epoch alongside loss.
- Add a confusion matrix to see which overlapping clusters get confused.
- Try a smaller network. Four overlapping 2D blobs don't need 27k parameters.

## Tech stack

Python · PyTorch · scikit-learn · torchmetrics · Matplotlib
