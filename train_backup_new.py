
"""
NeoVita — Real-Time Neonatal Cry-Based Distress Detection System

Training pipeline:
- Loads original WAV recordings from data/raw/
- Splits original recordings into training and validation sets
- Augments training recordings only
- Balances training samples to approximately 150 per class
- Calculates MFCC normalization statistics using ALL original
  training recordings
- Trains NeoVitaCNN using standard Cross Entropy Loss
- Saves the best model based on validation macro-F1
- Generates evaluation_report.json and confusion_matrix.csv

Important:
This is a research prototype, not a clinically validated classifier.
"""

from pathlib import Path
import json
import random

import numpy as np
import librosa
import soundfile as sf
import pandas as pd
import torch

from torch import nn
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from neovita.audio import (
    SAMPLE_RATE,
    extract_mfcc,
    prepare_waveform,
)

from neovita.model import NeoVitaCNN


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data" / "raw"
MODEL_DIR = ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "hungry",
    "belly_pain",
    "burping",
    "discomfort",
    "tired",
]

NUM_CLASSES = len(CLASSES)

SEED = 42
TARGET_PER_CLASS = 150

BATCH_SIZE = 16
EPOCHS = 40
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# 2. REPRODUCIBILITY
# --------------------------------------------------

def set_seed(seed=SEED):
    """Set random seeds for reproducible experiments."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed()


# --------------------------------------------------
# 3. LOAD AND PREPARE AUDIO
# --------------------------------------------------

def load_clip(path):
    """
    Load a WAV recording and prepare it.

    Output:
        Mono float32 waveform
        Sample rate: 22050 Hz
        Duration: 4 seconds
    """

    audio, sample_rate = sf.read(str(path))

    audio = prepare_waveform(audio, sample_rate)

    return audio


# --------------------------------------------------
# 4. AUDIO AUGMENTATION
# --------------------------------------------------

def augment(audio):
    """
    Apply light augmentation to training recordings only.

    Augmentations:
    - Pitch shifting
    - Time stretching
    - Gaussian noise
    """

    y = audio.copy()

    # Pitch shifting
    if random.random() < 0.6:
        steps = random.uniform(-2.0, 2.0)

        y = librosa.effects.pitch_shift(
            y,
            sr=SAMPLE_RATE,
            n_steps=steps,
        )

    # Time stretching
    if random.random() < 0.5:
        rate = random.uniform(0.85, 1.15)

        y = librosa.effects.time_stretch(
            y,
            rate=rate,
        )

    # Add light Gaussian noise
    if random.random() < 0.5:
        noise = np.random.normal(
            0,
            0.003,
            size=len(y),
        ).astype(np.float32)

        y = y + noise

    return prepare_waveform(y, SAMPLE_RATE)


# --------------------------------------------------
# 5. DATASET CLASS
# --------------------------------------------------

class FeatureDataset(Dataset):

    def __init__(
        self,
        records,
        target_per_class=TARGET_PER_CLASS,
        training=False,
    ):

        self.items = []
        self.training = training

        grouped = {
            category: []
            for category in CLASSES
        }

        # Group recordings by category
        for path, label in records:
            grouped[label].append(path)

        if training:

            for label in CLASSES:

                paths = grouped[label]

                if not paths:
                    raise ValueError(
                        f"No training recordings found for {label}"
                    )

                # Hungry recordings are capped at 150.
                # Minority classes are oversampled to 150.
                count = (
                    min(len(paths), target_per_class)
                    if label == "hungry"
                    else target_per_class
                )

                for i in range(count):

                    selected_path = random.choice(paths)

                    # Only generated copies are augmented.
                    do_augmentation = i >= len(paths)

                    self.items.append(
                        (
                            selected_path,
                            label,
                            do_augmentation,
                        )
                    )

        else:

            # Validation uses original recordings only.
            for label in CLASSES:

                for path in grouped[label]:

                    self.items.append(
                        (
                            path,
                            label,
                            False,
                        )
                    )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):

        path, label, do_augmentation = self.items[index]

        audio = load_clip(path)

        if self.training and do_augmentation:
            audio = augment(audio)

        features = extract_mfcc(audio)

        features = torch.from_numpy(features).float()

        # CNN expects [1, 40, 174].
        features = features.unsqueeze(0)

        label_index = CLASSES.index(label)

        return features, label_index


# --------------------------------------------------
# 6. LOAD ORIGINAL DATASET
# --------------------------------------------------

def load_records():

    records = []

    for label in CLASSES:

        folder = DATA_DIR / label

        if not folder.exists():
            print(f"Warning: folder not found: {folder}")
            continue

        wav_files = sorted(folder.glob("*.wav"))

        for path in wav_files:
            records.append((path, label))

    if not records:

        raise SystemExit(
            "No WAV files found.\n"
            "Expected folders: data/raw/<class_name>/*.wav"
        )

    labels = [
        label
        for _, label in records
    ]

    counts = {
        category: labels.count(category)
        for category in CLASSES
    }

    print("\nOriginal dataset counts:")

    for category, count in counts.items():
        print(f"{category:15s}: {count}")

    missing = [
        category
        for category in CLASSES
        if counts[category] < 2
    ]

    if missing:

        raise SystemExit(
            f"At least 2 original recordings are required "
            f"for every class. Problem classes: {missing}"
        )

    return records, counts


# --------------------------------------------------
# 7. CALCULATE NORMALIZATION STATISTICS
# --------------------------------------------------

def calculate_normalization(train_records):
    """
    Calculate mean and standard deviation from ALL original
    training recordings.

    Augmented recordings are not used here.
    Validation recordings are not used here.
    """

    print("\nCalculating MFCC normalization statistics...")

    all_features = []

    for index, (path, label) in enumerate(train_records):

        audio = load_clip(path)

        features = extract_mfcc(audio)

        all_features.append(features)

        if (index + 1) % 50 == 0:
            print(
                f"Processed {index + 1}/"
                f"{len(train_records)} training recordings"
            )

    all_features = np.stack(all_features)

    mfcc_mean = float(all_features.mean())

    mfcc_std = float(all_features.std() + 1e-6)

    print(f"MFCC mean: {mfcc_mean:.6f}")
    print(f"MFCC std:  {mfcc_std:.6f}")

    return mfcc_mean, mfcc_std


# --------------------------------------------------
# 8. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_model(model, loader, mfcc_mean, mfcc_std):

    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():

        for x, y in loader:

            x = (x - mfcc_mean) / mfcc_std

            x = x.to(DEVICE)

            logits = model(x)

            predictions = torch.argmax(
                logits,
                dim=1,
            )

            y_pred.extend(
                predictions.cpu().numpy().tolist()
            )

            y_true.extend(
                y.numpy().tolist()
            )

    accuracy = accuracy_score(y_true, y_pred)

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    return y_true, y_pred, accuracy, macro_f1


# --------------------------------------------------
# 9. MAIN TRAINING FUNCTION
# --------------------------------------------------

def main():

    print("=" * 55)
    print("NEOVITA CNN TRAINING")
    print("=" * 55)

    print(f"Device: {DEVICE}")

    # Load original recordings
    records, original_counts = load_records()

    labels = [
        label
        for _, label in records
    ]

    # Split ORIGINAL recordings before augmentation.
    train_records, val_records = train_test_split(
        records,
        test_size=0.20,
        random_state=SEED,
        stratify=labels,
    )

    print("\nOriginal recording split:")
    print(f"Training recordings:   {len(train_records)}")
    print(f"Validation recordings: {len(val_records)}")

    # Create datasets
    train_dataset = FeatureDataset(
        train_records,
        target_per_class=TARGET_PER_CLASS,
        training=True,
    )

    val_dataset = FeatureDataset(
        val_records,
        training=False,
    )

    print("\nTraining samples after balancing:")
    print(f"Total training samples: {len(train_dataset)}")

    print(f"Validation samples:     {len(val_dataset)}")

    # Data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    # Calculate normalization using original training recordings.
    mfcc_mean, mfcc_std = calculate_normalization(
        train_records
    )

    # Initialize CNN
    model = NeoVitaCNN(
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    # The training dataset is already balanced.
    # Do not apply inverse-frequency weights again.
    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        patience=4,
        factor=0.5,
    )

    best_f1 = -1.0
    best_epoch = 0
    best_state = None

    # --------------------------------------------------
    # 10. TRAINING LOOP
    # --------------------------------------------------

    print("\nStarting model training...\n")

    for epoch in range(EPOCHS):

        model.train()

        losses = []

        for x, y in train_loader:

            # Normalize features
            x = (x - mfcc_mean) / mfcc_std

            x = x.to(DEVICE)
            y = y.to(DEVICE)

            optimizer.zero_grad()

            logits = model(x)

            loss = criterion(logits, y)

            loss.backward()

            optimizer.step()

            losses.append(loss.item())

        # Validation after each epoch
        _, _, val_accuracy, val_macro_f1 = evaluate_model(
            model,
            val_loader,
            mfcc_mean,
            mfcc_std,
        )

        scheduler.step(val_macro_f1)

        average_loss = float(np.mean(losses))

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"loss={average_loss:.4f} | "
            f"val_acc={val_accuracy:.3f} | "
            f"macro_f1={val_macro_f1:.3f} | "
            f"lr={current_lr:.6f}"
        )

        # Save best model according to validation macro-F1
        if val_macro_f1 > best_f1:

            best_f1 = val_macro_f1
            best_epoch = epoch + 1

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    if best_state is None:

        raise RuntimeError(
            "Training failed: no valid model checkpoint was created."
        )

    # --------------------------------------------------
    # 11. EVALUATE BEST MODEL
    # --------------------------------------------------

    model.load_state_dict(best_state)

    model.to(DEVICE)

    y_true, y_pred, accuracy, macro_f1 = evaluate_model(
        model,
        val_loader,
        mfcc_mean,
        mfcc_std,
    )

    print("\n" + "=" * 55)
    print("FINAL VALIDATION RESULTS")
    print("=" * 55)

    print(f"Best epoch:       {best_epoch}")
    print(f"Accuracy:         {accuracy:.4f}")
    print(f"Macro-F1:         {macro_f1:.4f}")
    print(f"Validation clips: {len(y_true)}")

    print("\nClassification report:\n")

    report_text = classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASSES,
        zero_division=0,
    )

    print(report_text)

    # --------------------------------------------------
    # 12. SAVE MODEL
    # --------------------------------------------------

    model_path = MODEL_DIR / "neovita_cnn.pt"

    torch.save(
        {
            "model_state_dict": best_state,
            "mfcc_mean": mfcc_mean,
            "mfcc_std": mfcc_std,
            "class_names": CLASSES,
            "uncertainty_threshold": 0.45,
            "best_epoch": best_epoch,
            "training_note": (
                "Research prototype. Threshold 0.45 is provisional "
                "and has not been clinically validated."
            ),
        },
        model_path,
    )

    print(f"\nModel saved to: {model_path}")

    # --------------------------------------------------
    # 13. SAVE EVALUATION REPORT
    # --------------------------------------------------

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
    )

    evaluation_data = {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "best_epoch": int(best_epoch),
        "test_samples": int(len(y_true)),
        "classification_report": report_dict,
        "original_recording_counts": original_counts,
        "training_recordings": len(train_records),
        "validation_recordings": len(val_records),
        "normalization": {
            "mfcc_mean": mfcc_mean,
            "mfcc_std": mfcc_std,
        },
        "note": (
            "Metrics are calculated on original held-out recordings. "
            "Augmented samples are generated from training recordings only. "
            "This is not a clinically validated classifier."
        ),
    }

    report_path = MODEL_DIR / "evaluation_report.json"

    report_path.write_text(
        json.dumps(
            evaluation_data,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Evaluation report saved to: {report_path}")

    # --------------------------------------------------
    # 14. SAVE CONFUSION MATRIX
    # --------------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
    )

    confusion_df = pd.DataFrame(
        cm,
        index=CLASSES,
        columns=CLASSES,
    )

    confusion_path = MODEL_DIR / "confusion_matrix.csv"

    confusion_df.to_csv(confusion_path)

    print(f"Confusion matrix saved to: {confusion_path}")

    print("\n" + "=" * 55)
    print("NEOVITA TRAINING COMPLETED")
    print("=" * 55)

    print(
        "\nReminder: validation performance must be reported "
        "honestly. This prototype is not a medical diagnostic device."
    )


# --------------------------------------------------
# 15. PROGRAM ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()
