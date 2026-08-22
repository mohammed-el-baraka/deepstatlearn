"""
PyTorch training pipeline with early stopping, learning rate scheduling, and checkpointing.
"""

import os
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Any, Tuple, Optional


def train_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 0.003,
    weight_decay: float = 1e-4,
    patience: int = 8,
    save_path: Optional[str] = None,
    device: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Trains PyTorch neural network with AdamW, CosineAnnealingLR, Huber Loss, and early stopping.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    
    model = model.to(device)
    criterion = nn.HuberLoss(delta=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    # Convert datasets to tensors
    ds_train = torch.utils.data.TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    loader_train = torch.utils.data.DataLoader(ds_train, batch_size=batch_size, shuffle=True)

    ds_val = torch.utils.data.TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32),
    )
    loader_val = torch.utils.data.DataLoader(ds_val, batch_size=batch_size, shuffle=False)

    history = {"train_loss": [], "val_loss": [], "learning_rates": []}
    best_val_loss = float("inf")
    patience_counter = 0

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

    for epoch in range(epochs):
        model.train()
        train_batch_losses = []
        for bx, by in loader_train:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            preds = model(bx)
            loss = criterion(preds, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            train_batch_losses.append(loss.item())

        scheduler.step()
        epoch_train_loss = float(np.mean(train_batch_losses))

        # Validation loop
        model.eval()
        val_batch_losses = []
        with torch.no_grad():
            for bx, by in loader_val:
                bx, by = bx.to(device), by.to(device)
                preds = model(bx)
                loss = criterion(preds, by)
                val_batch_losses.append(loss.item())

        epoch_val_loss = float(np.mean(val_batch_losses))
        current_lr = float(optimizer.param_groups[0]["lr"])

        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(epoch_val_loss)
        history["learning_rates"].append(current_lr)

        if verbose and (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch+1:2d}/{epochs:2d}] | Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | LR: {current_lr:.6f}")

        # Checkpoint best weights
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            patience_counter = 0
            if save_path:
                torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                if verbose:
                    print(f"Early stopping triggered at epoch {epoch+1}. Best Val Loss: {best_val_loss:.4f}")
                break

    # Reload best checkpoint if saved
    if save_path and os.path.isfile(save_path):
        model.load_state_dict(torch.load(save_path, map_location=device))

    return {
        "model": model,
        "history": history,
        "best_val_loss": best_val_loss,
        "device": device,
    }
