# Self-Pruning Neural Network (PyTorch)

This project trains a feedforward CIFAR-10 classifier with **learnable pruning gates**.  
Each weight has a corresponding gate score, and the model learns which connections to suppress during training.

## How L1 sparsity works here

For each `PrunableLinear` layer:

- `gates = sigmoid(gate_scores)`
- `pruned_weights = weight * gates`
- forward output uses `pruned_weights`

To encourage pruning, the training loss adds:

`Total Loss = CrossEntropyLoss + lambda * sum(gates)`

The `sum(gates)` term is an L1-style sparsity pressure on gate activations.  
Higher `lambda` pushes more gate values toward zero, increasing sparsity.

## Project files

- `main.py`: Complete training, evaluation, sparsity measurement, and plotting script.

## Requirements

- Python 3.9+
- PyTorch
- torchvision
- matplotlib

Install dependencies:

```bash
pip install torch torchvision matplotlib
```

## Run

```bash
python main.py
```

What it does:

- Downloads CIFAR-10
- Runs 3 experiments with `lambda` in `[0.0001, 0.001, 0.01]`
- Trains each model for 5 epochs with Adam
- Prints epoch metrics (loss, test accuracy, sparsity)
- Saves best checkpoint per lambda in `checkpoints/`
- Saves gate histograms in `plots/`
- Prints a final results table

## Results table (fill from run output)

| lambda | final_train_loss | test_acc(%) | sparsity(%) |
|---|---:|---:|---:|
| 0.0001 | TBD | TBD | TBD |
| 0.001 | TBD | TBD | TBD |
| 0.01 | TBD | TBD | TBD |

After running, copy the printed values into this table.
