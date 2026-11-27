# CIFAR-10 Image Classification

Adapted from Stanford CS231n. Implements a from-scratch vectorized k-NN, forward-pass SVM and cross-entropy losses, and a PyTorch CNN on CIFAR-10, then tests both classifiers on internet images.

## Structure
```
cifar10-assignment/
├── src/
│   ├── data.py         # loading, splitting, normalization, dataloaders
│   ├── knn.py          # k-NN classifier + cross-validation
│   ├── losses.py       # SVM hinge and cross-entropy (forward only)
│   ├── nn_model.py     # PyTorch network
│   ├── train.py        # training / evaluation loops, checkpoints
│   ├── inference.py    # preprocessing + prediction for custom images
│   └── utils.py        # plots, seeds, class names
├── notebooks/demo.ipynb
├── report/             # report.tex + figures/
├── test_images/
├── checkpoints/
└── requirements.txt
```

## Setup
```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## Run
1. `jupyter notebook notebooks/demo.ipynb`
2. Run all cells. CIFAR-10 downloads automatically into `data/`.
3. downloads ome images and place them in the test_images folder

Fixed seed (42) is used throughout for reproducibility.

## Pipeline
1. **Data**: train/val split, per-channel mean/std computed on train only.
2. **k-NN**: vectorized L2 distances (no loops), 5-fold CV over k.
3. **Losses**: vectorized SVM hinge and cross-entropy, sanity-checked.
4. **Neural network**: CNN trained with PyTorch, best checkpoint by validation accuracy.
5. **Internet images**: same resize and normalization, predictions from both models.

## Results
| Model | Test accuracy |
|---|---|
| k-NN (k = 1) | 28.2% |
| CNN | 78.9% |
