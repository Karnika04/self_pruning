import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class PrunableLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        fan_in = self.weight.size(1)
        bound = 1 / fan_in**0.5
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = torch.sigmoid(self.gate_scores)
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)


class SelfPruningMLP(nn.Module):
    def __init__(self, input_dim: int = 32 * 32 * 3, num_classes: int = 10) -> None:
        super().__init__()
        self.fc1 = PrunableLinear(input_dim, 256)
        self.fc2 = PrunableLinear(256, 128)
        self.fc3 = PrunableLinear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


@dataclass
class ExperimentResult:
    lambda_value: float
    final_train_loss: float
    test_accuracy: float
    final_sparsity_percent: float
    best_checkpoint: str
    histogram_path: str


def build_dataloaders(batch_size: int = 64) -> Tuple[DataLoader, DataLoader]:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )

    train_dataset = datasets.CIFAR10(root="./data", train=True, transform=transform, download=True)
    test_dataset = datasets.CIFAR10(root="./data", train=False, transform=transform, download=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, test_loader


def get_prunable_layers(model: nn.Module) -> List[PrunableLinear]:
    return [m for m in model.modules() if isinstance(m, PrunableLinear)]


def sparsity_regularization(model: nn.Module) -> torch.Tensor:
    reg = torch.tensor(0.0, device=next(model.parameters()).device)
    for layer in get_prunable_layers(model):
        reg = reg + torch.sigmoid(layer.gate_scores).sum()
    return reg


def calculate_sparsity(model: nn.Module, threshold: float = 1e-2) -> float:
    all_gates = []
    for layer in get_prunable_layers(model):
        all_gates.append(torch.sigmoid(layer.gate_scores).detach().view(-1))

    gates = torch.cat(all_gates)
    sparse = (gates < threshold).sum().item()
    return 100.0 * sparse / gates.numel()


def train(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    lambda_sparse: float,
    epochs: int = 5,
    lr: float = 1e-3,
    checkpoint_dir: str = "checkpoints",
) -> float:
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_acc = 0.0
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, f"best_model_lambda_{lambda_sparse}.pt")
    final_epoch_loss = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            logits = model(images)
            ce_loss = criterion(logits, labels)
            sparse_loss = sparsity_regularization(model)
            loss = ce_loss + lambda_sparse * sparse_loss
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        final_epoch_loss = running_loss / len(train_loader)
        test_acc = evaluate(model, test_loader, device)
        epoch_sparsity = calculate_sparsity(model)
        print(
            f"Epoch {epoch}/{epochs} | lambda={lambda_sparse} | "
            f"loss={final_epoch_loss:.4f} | test_acc={test_acc:.2f}% | sparsity={epoch_sparsity:.2f}%"
        )

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), checkpoint_path)

    return final_epoch_loss


@torch.no_grad()
def evaluate(model: nn.Module, data_loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for images, labels in data_loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return 100.0 * correct / total


@torch.no_grad()
def plot_gate_histogram(model: nn.Module, lambda_value: float, output_dir: str = "plots") -> str:
    os.makedirs(output_dir, exist_ok=True)
    gates = []
    for layer in get_prunable_layers(model):
        gates.append(torch.sigmoid(layer.gate_scores).cpu().view(-1))
    gate_values = torch.cat(gates).numpy()

    plt.figure(figsize=(7, 4))
    plt.hist(gate_values, bins=50)
    plt.title(f"Gate Value Distribution (lambda={lambda_value})")
    plt.xlabel("Gate value")
    plt.ylabel("Count")
    plt.tight_layout()
    plot_path = os.path.join(output_dir, f"gate_hist_lambda_{lambda_value}.png")
    plt.savefig(plot_path)
    plt.close()
    return plot_path


def print_results_table(results: List[ExperimentResult]) -> None:
    print("\nResults:")
    header = f"{'lambda':<10} {'train_loss':<12} {'test_acc(%)':<12} {'sparsity(%)':<12}"
    print(header)
    print("-" * len(header))
    for res in results:
        print(
            f"{res.lambda_value:<10} "
            f"{res.final_train_loss:<12.4f} "
            f"{res.test_accuracy:<12.2f} "
            f"{res.final_sparsity_percent:<12.2f}"
        )


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, test_loader = build_dataloaders(batch_size=64)
    lambdas = [1e-4, 1e-3, 1e-2]
    results: List[ExperimentResult] = []

    for lambda_value in lambdas:
        print(f"\nStarting experiment with lambda={lambda_value}")
        model = SelfPruningMLP().to(device)
        final_train_loss = train(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            lambda_sparse=lambda_value,
            epochs=5,
            lr=1e-3,
        )
        test_acc = evaluate(model, test_loader, device)
        sparsity = calculate_sparsity(model)
        hist_path = plot_gate_histogram(model, lambda_value)
        best_ckpt = os.path.join("checkpoints", f"best_model_lambda_{lambda_value}.pt")

        results.append(
            ExperimentResult(
                lambda_value=lambda_value,
                final_train_loss=final_train_loss,
                test_accuracy=test_acc,
                final_sparsity_percent=sparsity,
                best_checkpoint=best_ckpt,
                histogram_path=hist_path,
            )
        )

    print_results_table(results)


if __name__ == "__main__":
    main()
