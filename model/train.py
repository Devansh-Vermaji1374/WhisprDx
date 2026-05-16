import os
import pickle
import random

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

from config import CLASS_NAMES, CONFUSION_MATRIX_PATH, MODEL_DIR, MODEL_PATH, NUM_CLASSES, PROCESSED_DATA_PATH, SEQ_LENGTH
from model import WhisperDxModel


RANDOM_STATE = 42


def set_seed(seed=RANDOM_STATE):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def class_weights(y_train, device):
    counts = np.bincount(y_train.astype(int), minlength=NUM_CLASSES)
    weights = counts.sum() / np.maximum(counts, 1)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_model():
    set_seed()
    print("Loading preprocessed data...")
    with open(PROCESSED_DATA_PATH, "rb") as f:
        X_train, X_test, y_train, y_test = pickle.load(f)

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

    print(f"DEBUG tensor shapes: X_train={tuple(X_train_tensor.shape)}, X_test={tuple(X_test_tensor.shape)}")
    print(f"DEBUG train labels: {dict(zip(CLASS_NAMES, np.bincount(y_train.astype(int), minlength=NUM_CLASSES).tolist()))}")

    dataset_train = torch.utils.data.TensorDataset(X_train_tensor, y_train_tensor)
    generator = torch.Generator().manual_seed(RANDOM_STATE)
    loader_train = torch.utils.data.DataLoader(dataset_train, batch_size=32, shuffle=True, generator=generator)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WhisperDxModel(num_classes=NUM_CLASSES, seq_length=SEQ_LENGTH).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights(y_train, device))
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )

    epochs = int(os.getenv("WHISPERDX_EPOCHS", "40"))
    print(f"Training on {device} for {epochs} epochs across classes: {CLASS_NAMES}")
    
    best_loss = float("inf")
    patience = 5
    patience_counter = 0
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch_X, batch_y in loader_train:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)

            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            predicted = torch.argmax(outputs, dim=1)
            total += batch_y.size(0)
            correct += (predicted == batch_y).sum().item()

        avg_loss = total_loss / len(loader_train)
        acc = correct / max(total, 1)
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch [{epoch + 1}/{epochs}] Loss: {avg_loss:.4f} Accuracy: {acc:.4f} LR: {current_lr:.6f}")
        scheduler.step(avg_loss)
        
        # Early Stopping check
        if avg_loss < best_loss:
            best_loss = avg_loss
            patience_counter = 0
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"DEBUG: Saved best model with loss {best_loss:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"DEBUG: Early stopping at epoch {epoch + 1}")
                break

    # Load best model for evaluation
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))

    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test_tensor.to(device))
        probs = torch.softmax(test_outputs, dim=1).cpu().numpy()
        preds = np.argmax(probs, axis=1)

    acc_test = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="weighted", labels=np.arange(NUM_CLASSES))

    try:
        auc = roc_auc_score(y_test, probs, multi_class="ovr", labels=np.arange(NUM_CLASSES))
        print(f"Test Accuracy: {acc_test:.4f}, F1: {f1:.4f}, AUC-ROC: {auc:.4f}")
    except ValueError:
        print(f"Test Accuracy: {acc_test:.4f}, F1: {f1:.4f} (AUC-ROC skipped because a class is absent)")

    cm = confusion_matrix(y_test, preds, labels=np.arange(NUM_CLASSES))
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
    )
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.title("WhisperDx Confusion Matrix")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH)
    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved confusion matrix to {CONFUSION_MATRIX_PATH}")


if __name__ == "__main__":
    train_model()
