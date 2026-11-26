from pathlib import Path
import torch
import numpy as np
from neovita.model import NeoVitaCNN
from neovita.audio import extract_mfcc

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "neovita_cnn.pt"
CLASS_NAMES = ["hungry", "belly_pain", "burping", "discomfort", "tired"]

_predictor = None

class Predictor:
    def __init__(self, checkpoint_path=MODEL_PATH):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model = NeoVitaCNN(num_classes=len(CLASS_NAMES)).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.mean = float(checkpoint.get("mfcc_mean", 0.0))
        self.std = float(checkpoint.get("mfcc_std", 1.0)) or 1.0
        # Provisional UI threshold only. Tune using validation data before reporting.
        self.uncertainty_threshold = float(checkpoint.get("uncertainty_threshold", 0.45))

def load_predictor():
    global _predictor
    if _predictor is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError("Trained model not found. Run python train.py first.")
        _predictor = Predictor()
    return _predictor

def predict_audio(audio, predictor=None, sample_rate=22050):
    predictor = predictor or load_predictor()
    features = extract_mfcc(audio, sample_rate=sample_rate)
    features = (features - predictor.mean) / predictor.std
    x = torch.from_numpy(features).float().unsqueeze(0).unsqueeze(0).to(predictor.device)
    with torch.no_grad():
        logits = predictor.model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    idx = int(np.argmax(probs))
    confidence = float(probs[idx])
    return {
        "label": CLASS_NAMES[idx],
        "confidence": confidence,
        "probabilities": {name: float(probs[i]) for i, name in enumerate(CLASS_NAMES)},
        "uncertain": confidence < predictor.uncertainty_threshold,
    }
