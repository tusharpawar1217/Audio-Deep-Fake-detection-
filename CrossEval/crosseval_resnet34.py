#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════════════════
CROSS-EVALUATION: ResNet34 Model
Evaluates on Hindi eval dataset
═══════════════════════════════════════════════════════════════════════════════
"""

import os
import sys
import json
import warnings
import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import librosa
from tqdm import tqdm

warnings.filterwarnings('ignore')

from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, roc_auc_score, accuracy_score,
    precision_score, recall_score, f1_score,
    matthews_corrcoef
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

CHECKPOINT_PATH = r"E:\Tushar\models\Resnet34\outputs\checkpoints\ckpt_best.pth"
HINDI_EVAL_DIR = r"E:\Tushar\CrossEval\hindi_eval"
OUTPUT_DIR = r"E:\Tushar\CrossEval\Hindi_resnet34"

os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
AUDIO_EXT = {'.wav', '.flac', '.mp3', '.ogg', '.m4a'}

print("=" * 80)
print("CROSS-EVAL: ResNet34")
print("=" * 80)
print(f"Checkpoint: {CHECKPOINT_PATH}")
print(f"Hindi Eval: {HINDI_EVAL_DIR}")
print(f"Output: {OUTPUT_DIR}")
print(f"Device: {device}")
print("=" * 80)

# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════════

def extract_mel_spectrogram(audio_path, config):
    """Extract mel-spectrogram and convert to 3-channel image"""
    try:
        wav, sr = librosa.load(audio_path, sr=config['sample_rate'], mono=True)
    except:
        wav = np.zeros(int(config['max_duration'] * config['sample_rate']))
        sr = config['sample_rate']
    
    # Trim or pad
    target_len = int(config['max_duration'] * sr)
    if len(wav) < target_len:
        wav = np.pad(wav, (0, target_len - len(wav)))
    else:
        start = (len(wav) - target_len) // 2
        wav = wav[start:start + target_len]
    
    # Compute mel-spectrogram
    mel = librosa.feature.melspectrogram(
        y=wav,
        sr=sr,
        n_fft=config['n_fft'],
        hop_length=config['hop_length'],
        n_mels=config['n_mels']
    )
    
    # Convert to dB
    mel_db = librosa.power_to_db(mel, ref=np.max)
    
    # Normalize to [0, 1]
    mel_norm = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-8)
    
    # Resize to target size using interpolation
    from scipy.ndimage import zoom
    h_ratio = config['img_size'] / mel_norm.shape[0]
    w_ratio = config['img_size'] / mel_norm.shape[1]
    mel_resized = zoom(mel_norm, (h_ratio, w_ratio), order=1)
    
    # Convert to 3-channel RGB by repeating
    mel_rgb = np.stack([mel_resized] * 3, axis=0)  # (3, H, W)
    
    return mel_rgb.astype(np.float32)

# ═══════════════════════════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════════════════════════

class AudioDeepfakeDataset(Dataset):
    def __init__(self, root_dir, config):
        self.root_dir = root_dir
        self.config = config
        
        self.files = []
        for label_name, label in [('real', 0), ('fake', 1)]:
            label_dir = os.path.join(root_dir, label_name)
            if not os.path.exists(label_dir):
                continue
            for fname in Path(label_dir).rglob('*'):
                if fname.suffix.lower() in AUDIO_EXT:
                    self.files.append((str(fname), label))
        
        nr = sum(l == 0 for _, l in self.files)
        nf = sum(l == 1 for _, l in self.files)
        print(f"  Loaded {len(self.files)} files ({nr} real / {nf} fake)")
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        path, label = self.files[idx]
        mel_img = extract_mel_spectrogram(path, self.config)
        return torch.FloatTensor(mel_img), label

# ═══════════════════════════════════════════════════════════════════════════════
# MODEL ARCHITECTURE
# ═══════════════════════════════════════════════════════════════════════════════

class ResNetDeepfake(nn.Module):
    def __init__(self, arch='resnet34', pretrained=False, num_classes=2, dropout=0.3):
        super().__init__()
        
        if arch == 'resnet34':
            backbone = models.resnet34(pretrained=pretrained)
        elif arch == 'resnet18':
            backbone = models.resnet18(pretrained=pretrained)
        else:
            raise ValueError(f"Unsupported architecture: {arch}")
        
        # Get embedding dimension and replace FC with identity
        in_feat = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.embed_dim = in_feat
        
        # Classification head
        self.head = nn.Sequential(
            nn.LayerNorm(in_feat),
            nn.Dropout(dropout),
            nn.Linear(in_feat, in_feat // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(in_feat // 2, num_classes),
        )
    
    def forward(self, x):
        emb = self.backbone(x)
        return {'logits': self.head(emb), 'embedding': emb}

# ═══════════════════════════════════════════════════════════════════════════════
# METRICS & EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════

def compute_eer(labels, scores):
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    return float((fpr[idx] + fnr[idx]) / 2 * 100), float(thresholds[idx])

def compute_metrics(labels, preds, scores):
    cm = confusion_matrix(labels, preds)
    tn, fp, fn, tp = cm.ravel()
    
    metrics = {
        'accuracy': float(accuracy_score(labels, preds)),
        'precision': float(precision_score(labels, preds, pos_label=1, zero_division=0)),
        'recall': float(recall_score(labels, preds, pos_label=1, zero_division=0)),
        'f1_score': float(f1_score(labels, preds, pos_label=1, zero_division=0)),
        'f1_macro': float(f1_score(labels, preds, average='macro', zero_division=0)),
        'auc': float(roc_auc_score(labels, scores)),
        'mcc': float(matthews_corrcoef(labels, preds)),
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
        'specificity': float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        'sensitivity': float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
    }
    
    eer, eer_threshold = compute_eer(labels, scores)
    metrics['eer'] = eer
    metrics['eer_threshold'] = eer_threshold
    
    return metrics

@torch.no_grad()
def evaluate_model(model, loader, use_amp=True):
    model.eval()
    all_labels, all_scores, all_preds = [], [], []
    
    for imgs, labels in tqdm(loader, desc='  Evaluating'):
        imgs = imgs.to(device, non_blocking=True)
        
        with torch.amp.autocast('cuda', enabled=use_amp and device.type == 'cuda'):
            out = model(imgs)
        
        probs = F.softmax(out['logits'], dim=-1)[:, 1]
        preds = out['logits'].argmax(dim=-1)
        
        all_labels.extend(labels.cpu().numpy())
        all_scores.extend(probs.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
    
    return np.array(all_labels), np.array(all_scores), np.array(all_preds)

# ═══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════

def plot_confusion_matrix(cm, metrics, filename):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'])
    ax.set_title(f"Confusion Matrix\nAcc={metrics['accuracy']*100:.2f}% | "
                 f"F1={metrics['f1_macro']:.4f} | AUC={metrics['auc']:.4f}")
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

def plot_roc_curve(labels, scores, metrics, filename):
    fpr, tpr, _ = roc_curve(labels, scores)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, 'b-', lw=2, label=f"AUC = {metrics['auc']:.4f}")
    plt.plot([0, 1], [0, 1], 'k--', lw=1)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - ResNet34')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("\nLoading checkpoint...")
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"ERROR: Checkpoint not found: {CHECKPOINT_PATH}")
        return
    
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    config = checkpoint['config']
    
    print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"  Val EER: {checkpoint.get('val_eer', 'N/A')}")
    
    print("\nBuilding model...")
    model = ResNetDeepfake(
        arch=config['model_name'],
        pretrained=False,
        num_classes=config['num_classes']
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state'])
    print("  Model loaded OK")
    
    print("\nLoading Hindi eval dataset...")
    eval_ds = AudioDeepfakeDataset(HINDI_EVAL_DIR, config)
    eval_loader = DataLoader(eval_ds, batch_size=32, shuffle=False, 
                             num_workers=0, pin_memory=True)
    
    print("\nEvaluating...")
    labels, scores, preds = evaluate_model(model, eval_loader, use_amp=True)
    
    print("\nComputing metrics...")
    metrics = compute_metrics(labels, preds, scores)
    
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"Accuracy:  {metrics['accuracy']*100:.2f}%")
    print(f"F1-Score:  {metrics['f1_macro']:.4f}")
    print(f"AUC-ROC:   {metrics['auc']:.4f}")
    print(f"EER:       {metrics['eer']:.2f}%")
    print(f"MCC:       {metrics['mcc']:.4f}")
    print("=" * 80)
    
    print("\nSaving results...")
    
    results = {
        'model': 'ResNet34',
        'checkpoint': CHECKPOINT_PATH,
        'eval_dataset': HINDI_EVAL_DIR,
        'timestamp': datetime.datetime.now().isoformat(),
        'metrics': metrics,
        'config': config
    }
    
    with open(os.path.join(OUTPUT_DIR, 'metrics.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    cm = confusion_matrix(labels, preds)
    plot_confusion_matrix(cm, metrics, os.path.join(OUTPUT_DIR, 'confusion_matrix.png'))
    plot_roc_curve(labels, scores, metrics, os.path.join(OUTPUT_DIR, 'roc_curve.png'))
    
    report = classification_report(labels, preds, target_names=['Real', 'Fake'], digits=4)
    with open(os.path.join(OUTPUT_DIR, 'classification_report.txt'), 'w') as f:
        f.write("ResNet34 - Hindi Eval Dataset\n")
        f.write("=" * 80 + "\n\n")
        f.write(report)
        f.write("\n\nDetailed Metrics:\n")
        f.write("-" * 80 + "\n")
        for k, v in metrics.items():
            if isinstance(v, float):
                f.write(f"{k:20s}: {v:.4f}\n")
            else:
                f.write(f"{k:20s}: {v}\n")
    
    import pandas as pd
    pd.DataFrame({
        'true_label': labels,
        'pred_label': preds,
        'fake_score': scores
    }).to_csv(os.path.join(OUTPUT_DIR, 'predictions.csv'), index=False)
    
    print(f"\n[OK] Results saved to: {OUTPUT_DIR}")
    print("  - metrics.json")
    print("  - confusion_matrix.png")
    print("  - roc_curve.png")
    print("  - classification_report.txt")
    print("  - predictions.csv")

if __name__ == "__main__":
    main()
