"""
MediNet Core - Evaluation Function

Model evaluation/testing.
"""

from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def test(
    net: nn.Module,
    testloader: DataLoader,
    device: str = "cpu",
) -> Tuple[float, float]:
    """
    Evaluate the model.

    Args:
        net: The PyTorch model
        testloader: Testing data loader
        device: Device to evaluate on ('cpu' or 'cuda')

    Returns:
        Tuple of (loss, accuracy)
    """
    criterion = nn.BCEWithLogitsLoss()
    loss = 0.0
    test_acc = 0.0
    test_batches = 0

    net.eval()
    net.to(device)

    with torch.no_grad():
        for batch_idx, (features, targets) in enumerate(testloader):
            features = features.to(device)
            targets = targets.to(device)

            # Forward pass
            outputs = net(features)

            # Calculate loss
            loss += criterion(outputs, targets.float().unsqueeze(1)).item()

            # Calculate accuracy
            predictions = torch.sigmoid(outputs) >= 0.5
            correct = (predictions == targets.float().unsqueeze(1)).sum().item()
            test_acc += correct / len(targets)
            test_batches += 1

    # Calculate averages
    loss /= test_batches
    accuracy = test_acc / test_batches

    return loss, accuracy
