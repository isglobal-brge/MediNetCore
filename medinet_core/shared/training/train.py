"""
MediNet Core - Training Function

Deep Learning training with optional differential privacy.
"""

from typing import Dict, Any, Tuple, Optional
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

from medinet_core.shared.training.privacy import (
    configure_privacy,
    PrivacyConfig,
    is_privacy_available,
)


# Loss function mapping
LOSS_MAPPING = {
    "bce_with_logits": "BCEWithLogitsLoss",
    "cross_entropy": "CrossEntropyLoss",
    "mse": "MSELoss",
    "mae": "L1Loss",
    "bce": "BCELoss",
    "nll": "NLLLoss",
}


def train(
    net: nn.Module,
    trainloader: DataLoader,
    config: Dict[str, Any],
    partition_id: int = 0,
    verbose: bool = True,
    device: str = "cpu",
    enable_privacy: bool = True,
) -> Tuple[float, float, float, float, float]:
    """
    Train the model with optional differential privacy.

    Args:
        net: The PyTorch model
        trainloader: Training data loader
        config: Training configuration dictionary
        partition_id: Client/partition identifier
        verbose: Whether to print progress
        device: Device to train on ('cpu' or 'cuda')
        enable_privacy: Whether to enable differential privacy

    Returns:
        Tuple of (loss, accuracy, precision, recall, f1)
    """
    # Ensure train config exists
    if "train" not in config:
        config["train"] = {"epochs": 3}

    epochs = config["train"].get("epochs", 3)

    # Configure loss function
    loss_function = (
        config.get("model", {})
        .get("training", {})
        .get("loss_function", "bce_with_logits")
    )
    criterion_name = LOSS_MAPPING.get(loss_function, "BCEWithLogitsLoss")

    try:
        criterion_class = getattr(nn, criterion_name)
        criterion = criterion_class()
    except Exception:
        criterion = nn.BCEWithLogitsLoss()

    # Configure optimizer
    opt_config = config.get("model", {}).get("training", {}).get("optimizer", {})
    opt_type = opt_config.get("type", "Adam").capitalize()
    opt_params = {
        "lr": opt_config.get("learning_rate", 0.01),
        "weight_decay": opt_config.get("weight_decay", 0),
    }

    if verbose:
        print(f"Using optimizer: {opt_type} with params: {opt_params}")

    # Validate model has parameters
    model_params = list(net.parameters())
    if len(model_params) == 0:
        raise ValueError("Model has no parameters to optimize")

    try:
        opt_class = getattr(torch.optim, opt_type)
        optimizer = opt_class(net.parameters(), **opt_params)
    except Exception as e:
        if verbose:
            print(f"Error creating optimizer {opt_type}: {e}, falling back to Adam")
        optimizer = torch.optim.Adam(net.parameters(), lr=0.01)

    # Configure differential privacy if enabled
    if enable_privacy and is_privacy_available():
        dp_config = opt_config.get("differential_privacy", {})
        privacy_config = PrivacyConfig(
            noise_multiplier=dp_config.get("noise_multiplier", 1.0),
            max_grad_norm=dp_config.get("max_grad_norm", 1.0),
            random_seed=dp_config.get("random_seed", int(time.time())),
        )
        net, optimizer, trainloader = configure_privacy(
            net, optimizer, trainloader, privacy_config
        )

    net.train()
    net.to(device)

    # Training loop
    all_predictions = []
    all_targets = []
    total_loss = 0.0

    for epoch in range(epochs):
        epoch_loss = 0.0
        train_acc = 0.0
        train_batches = 0

        for batch_idx, (features, targets) in enumerate(trainloader):
            features = features.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            outputs = net(features)
            loss = criterion(outputs, targets.float().unsqueeze(1))
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            predictions = (torch.sigmoid(outputs) >= 0.5).float()
            correct = (predictions == targets.float().unsqueeze(1)).sum().item()
            train_acc += correct / len(targets)
            train_batches += 1

            # Save predictions from last epoch for metrics
            if epoch == epochs - 1:
                all_predictions.extend(predictions.cpu().numpy().flatten())
                all_targets.extend(targets.cpu().numpy().flatten())

        epoch_loss /= train_batches
        epoch_acc = train_acc / train_batches
        total_loss = epoch_loss

        if verbose:
            print(
                f"Epoch {epoch + 1}: train loss {round(epoch_loss, 3)}, "
                f"accuracy {round(epoch_acc, 3)}"
            )

    # Calculate final metrics
    try:
        all_predictions = np.array(all_predictions)
        all_targets = np.array(all_targets)

        tp = np.sum((all_predictions == 1) & (all_targets == 1))
        fp = np.sum((all_predictions == 1) & (all_targets == 0))
        fn = np.sum((all_predictions == 0) & (all_targets == 1))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * (precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        if verbose:
            print(
                f"Final metrics: precision={precision:.3f}, recall={recall:.3f}, f1={f1:.3f}"
            )

    except Exception as e:
        if verbose:
            print(f"Error calculating metrics: {e}")
        precision = recall = f1 = 0.0

    return total_loss, epoch_acc, precision, recall, f1
