#!/usr/bin/env python3
"""
Cross-Evaluation: ResNet34 (Marathi-trained) on Bengali eval dataset
"""

import os, sys, json, warnings, datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import librosa
from scipy.ndimage import zoom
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
import matplotlib.gridspec as gridspec
import seaborn as sns
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

CHECKPOINT_PATH = r"E:\Tushar\models\Resnet34\outputs\checkpoints\ckpt_best.pth"
BENGALI_EVAL_DIR = r"E:\Tushar\CrossEval\bengali_eval"
OUTPUT_DIR = r"E:\Tushar\CrossEval\bengali_resnet34_result"

os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
AUDIO_EXT = {'.wav', '.flac', '.mp3', '.ogg', '.m4a'}

print("=" * 80)
print("CROSS-EVAL: ResNet34  |  Marathi-trained -> Bengali eval")
print("=" * 80)
print(f"Checkpoint : {CHECKPOINT_PATH}")
print(f"Bengali Dir: {BENGALI_EVAL_DIR}")
print(f"Output Dir : {OUTPUT_DIR}")
print(f"Device     : {device}")
print("=" * 80)


# ============================================================
# FEATURE EXTRACTION  (Mel-spectrogram -> 3-channel RGB image)
# ============================================================

def extract_mel_spectrogram(audio_path, config):
    """Load audio, compute mel-spectrogram, return (3, H, W) float32 tensor."""
    try:
        wav, sr = librosa.load(audio_path, sr=config['sample_rate'], mono=True)
    except Exception:
        wav = np.zeros(int(config['max_duration'] * config['sample_rate']), dtype=np.float32)
        sr = config['sample_rate']

    target_len = int(config['max_duration'] * sr)
    if len(wav) < target_len:
        wav = np.pad(wav, (0, target_len - len(wav)))
    else:
        start = (len(wav) - target_len) // 2
        wav = wav[start: start + target_len]

    mel = librosa.feature.melspectrogram(
        y=wav, sr=sr,
        n_fft=config['n_fft'],
        hop_length=config['hop_length'],
        n_mels=config['n_mels'],
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_norm = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-8)

    img_size = config.get('img_size', 224)
    h_ratio = img_size / mel_norm.shape[0]
    w_ratio = img_size / mel_norm.shape[1]
    mel_resized = zoom(mel_norm, (h_ratio, w_ratio), order=1)

    mel_rgb = np.stack([mel_resized] * 3, axis=0)   # (3, H, W)
    return mel_rgb.astype(np.float32)

# ============================================================
# DATASET  (recursive rglob discovery)
# ============================================================

class BengaliAudioDataset(Dataset):
    def __init__(self, root, config):
        self.config = config
        self.files = []
        for label_name, label in [('real', 0), ('fake', 1)]:
            folder = Path(root) / label_name
            if not folder.exists():
                print(f"  WARNING: {folder} not found")
                continue
            for f in folder.rglob('*'):
                if f.suffix.lower() in AUDIO_EXT:
                    self.files.append((str(f), label))

        nr = sum(l == 0 for _, l in self.files)
        nf = sum(l == 1 for _, l in self.files)
        print(f"  Bengali dataset: {len(self.files)} files  ({nr} real / {nf} fake)")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path, label = self.files[idx]
        mel_img = extract_mel_spectrogram(path, self.config)
        return torch.FloatTensor(mel_img), label, path


# ============================================================
# MODEL ARCHITECTURE
# ============================================================

class ResNetDeepfake(nn.Module):
    def __init__(self, arch='resnet34', pretrained=False, num_classes=2, dropout=0.3):
        super().__init__()
        if arch == 'resnet34':
            backbone = models.resnet34(pretrained=pretrained)
        elif arch == 'resnet18':
            backbone = models.resnet18(pretrained=pretrained)
        else:
            raise ValueError(f"Unsupported architecture: {arch}")
        in_feat = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.embed_dim = in_feat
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

# ============================================================
# METRICS
# ============================================================

def compute_eer(labels, scores):
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    return float((fpr[idx] + fnr[idx]) / 2 * 100), float(thresholds[idx])

def compute_all_metrics(labels, preds, scores):
    cm = confusion_matrix(labels, preds)
    tn, fp, fn, tp = cm.ravel()
    eer, eer_thr = compute_eer(labels, scores)
    return {
        'accuracy':      float(accuracy_score(labels, preds)),
        'precision':     float(precision_score(labels, preds, pos_label=1, zero_division=0)),
        'recall':        float(recall_score(labels, preds, pos_label=1, zero_division=0)),
        'f1_score':      float(f1_score(labels, preds, pos_label=1, zero_division=0)),
        'f1_macro':      float(f1_score(labels, preds, average='macro', zero_division=0)),
        'auc':           float(roc_auc_score(labels, scores)),
        'mcc':           float(matthews_corrcoef(labels, preds)),
        'specificity':   float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        'sensitivity':   float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        'eer':           eer,
        'eer_threshold': eer_thr,
        'tp': int(tp), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn),
    }

# ============================================================
# EVALUATION LOOP
# ============================================================

@torch.no_grad()
def run_evaluation(model, loader):
    model.eval()
    all_labels, all_scores, all_preds, all_paths = [], [], [], []
    for imgs, labels, paths in tqdm(loader, desc='  Evaluating'):
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            out = model(imgs)
        probs = F.softmax(out['logits'], dim=-1)[:, 1]
        preds = out['logits'].argmax(dim=-1)
        all_labels.extend(labels.cpu().numpy())
        all_scores.extend(probs.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_paths.extend(paths)
    return (np.array(all_labels), np.array(all_scores),
            np.array(all_preds), all_paths)


# ============================================================
# VISUALIZATIONS
# ============================================================

BG = '#0F172A'
FG = '#E2E8F0'
ACC = '#38BDF8'
GRN = '#4ADE80'
RED = '#F87171'
YLW = '#FBBF24'
PRP = '#A78BFA'

def save_confusion_matrix(cm, metrics, path):
    fig, ax = plt.subplots(figsize=(8, 6), facecolor=BG)
    ax.set_facecolor(BG)
    cm_pct = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9) * 100
    annot = np.array([[f"{cm[i,j]}\n({cm_pct[i,j]:.1f}%)" for j in range(2)] for i in range(2)])
    sns.heatmap(cm, annot=annot, fmt='', cmap='Blues', ax=ax,
                xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'],
                linewidths=1, linecolor='#1E293B',
                annot_kws={'size': 14, 'color': 'white', 'weight': 'bold'})
    ax.set_title(f"Confusion Matrix  |  Bengali Eval\n"
                 f"Acc={metrics['accuracy']*100:.2f}%  F1={metrics['f1_macro']:.4f}  AUC={metrics['auc']:.4f}",
                 color=FG, fontsize=13, pad=12)
    ax.set_xlabel('Predicted Label', color=FG, fontsize=11)
    ax.set_ylabel('True Label', color=FG, fontsize=11)
    ax.tick_params(colors=FG)
    for spine in ax.spines.values():
        spine.set_edgecolor('#334155')
    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.set_tick_params(color=FG)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=FG)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close()
    print(f"  Saved: {path}")

def save_roc_curve(labels, scores, metrics, path):
    fpr, tpr, _ = roc_curve(labels, scores)
    fig, ax = plt.subplots(figsize=(8, 6), facecolor=BG)
    ax.set_facecolor(BG)
    ax.plot(fpr, tpr, color=ACC, lw=2.5, label=f"AUC = {metrics['auc']:.4f}")
    ax.plot([0, 1], [0, 1], color='#475569', lw=1.5, linestyle='--', label='Random')
    ax.fill_between(fpr, tpr, alpha=0.15, color=ACC)
    ax.set_xlabel('False Positive Rate', color=FG, fontsize=12)
    ax.set_ylabel('True Positive Rate', color=FG, fontsize=12)
    ax.set_title('ROC Curve  |  ResNet34  |  Bengali Eval', color=FG, fontsize=13)
    ax.legend(facecolor='#1E293B', edgecolor='#334155', labelcolor=FG, fontsize=11)
    ax.tick_params(colors=FG); ax.spines[:].set_edgecolor('#334155')
    ax.grid(alpha=0.2, color='#334155')
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close()
    print(f"  Saved: {path}")

def save_det_curve(labels, scores, metrics, path):
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    eer_val = metrics['eer'] / 100.0
    fig, ax = plt.subplots(figsize=(8, 6), facecolor=BG)
    ax.set_facecolor(BG)
    ax.plot(fpr * 100, fnr * 100, color=PRP, lw=2.5, label='DET Curve')
    ax.plot([eer_val * 100], [eer_val * 100], 'o', color=YLW, ms=10,
            label=f"EER = {metrics['eer']:.2f}%", zorder=5)
    ax.plot([0, 100], [0, 100], color='#475569', lw=1, linestyle='--')
    ax.set_xlabel('False Positive Rate (%)', color=FG, fontsize=12)
    ax.set_ylabel('False Negative Rate (%)', color=FG, fontsize=12)
    ax.set_title('DET Curve  |  ResNet34  |  Bengali Eval', color=FG, fontsize=13)
    ax.legend(facecolor='#1E293B', edgecolor='#334155', labelcolor=FG, fontsize=11)
    ax.tick_params(colors=FG); ax.spines[:].set_edgecolor('#334155')
    ax.grid(alpha=0.2, color='#334155')
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close()
    print(f"  Saved: {path}")

def save_score_distribution(labels, scores, path):
    real_scores = scores[labels == 0]
    fake_scores = scores[labels == 1]
    fig, ax = plt.subplots(figsize=(9, 5), facecolor=BG)
    ax.set_facecolor(BG)
    bins = np.linspace(0, 1, 50)
    ax.hist(real_scores, bins=bins, alpha=0.7, color=GRN, label=f'Real (n={len(real_scores)})', edgecolor='none')
    ax.hist(fake_scores, bins=bins, alpha=0.7, color=RED, label=f'Fake (n={len(fake_scores)})', edgecolor='none')
    ax.axvline(0.5, color=YLW, lw=2, linestyle='--', label='Threshold=0.5')
    ax.set_xlabel('Fake Probability Score', color=FG, fontsize=12)
    ax.set_ylabel('Count', color=FG, fontsize=12)
    ax.set_title('Score Distribution  |  ResNet34  |  Bengali Eval', color=FG, fontsize=13)
    ax.legend(facecolor='#1E293B', edgecolor='#334155', labelcolor=FG, fontsize=11)
    ax.tick_params(colors=FG); ax.spines[:].set_edgecolor('#334155')
    ax.grid(alpha=0.2, color='#334155')
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close()
    print(f"  Saved: {path}")

def save_metrics_dashboard(cm, labels, scores, metrics, path):
    """2x3 comprehensive dashboard with dark background."""
    fig = plt.figure(figsize=(20, 13), facecolor=BG)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)

    # Panel 1: Confusion Matrix
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(BG)
    cm_pct = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9) * 100
    annot = np.array([[f"{cm[i,j]}\n({cm_pct[i,j]:.1f}%)" for j in range(2)] for i in range(2)])
    sns.heatmap(cm, annot=annot, fmt='', cmap='Blues', ax=ax1,
                xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'],
                linewidths=1, linecolor='#1E293B',
                annot_kws={'size': 11, 'color': 'white', 'weight': 'bold'})
    ax1.set_title('Confusion Matrix', color=FG, fontsize=12, pad=8)
    ax1.set_xlabel('Predicted', color=FG); ax1.set_ylabel('True', color=FG)
    ax1.tick_params(colors=FG)

    # Panel 2: ROC Curve
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(BG)
    fpr, tpr, _ = roc_curve(labels, scores)
    ax2.plot(fpr, tpr, color=ACC, lw=2, label=f"AUC={metrics['auc']:.4f}")
    ax2.plot([0,1],[0,1],'--', color='#475569', lw=1)
    ax2.fill_between(fpr, tpr, alpha=0.12, color=ACC)
    ax2.set_title('ROC Curve', color=FG, fontsize=12, pad=8)
    ax2.set_xlabel('FPR', color=FG); ax2.set_ylabel('TPR', color=FG)
    ax2.legend(facecolor='#1E293B', edgecolor='#334155', labelcolor=FG, fontsize=9)
    ax2.tick_params(colors=FG); ax2.spines[:].set_edgecolor('#334155')
    ax2.grid(alpha=0.2, color='#334155')

    # Panel 3: DET Curve
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor(BG)
    fnr = 1.0 - tpr
    eer_v = metrics['eer'] / 100.0
    ax3.plot(fpr*100, fnr*100, color=PRP, lw=2, label='DET')
    ax3.plot([eer_v*100],[eer_v*100],'o', color=YLW, ms=9, label=f"EER={metrics['eer']:.2f}%")
    ax3.plot([0,100],[0,100],'--', color='#475569', lw=1)
    ax3.set_title('DET Curve', color=FG, fontsize=12, pad=8)
    ax3.set_xlabel('FPR (%)', color=FG); ax3.set_ylabel('FNR (%)', color=FG)
    ax3.legend(facecolor='#1E293B', edgecolor='#334155', labelcolor=FG, fontsize=9)
    ax3.tick_params(colors=FG); ax3.spines[:].set_edgecolor('#334155')
    ax3.grid(alpha=0.2, color='#334155')

    # Panel 4: Score Distribution
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.set_facecolor(BG)
    real_s = scores[labels == 0]; fake_s = scores[labels == 1]
    bins = np.linspace(0, 1, 40)
    ax4.hist(real_s, bins=bins, alpha=0.7, color=GRN, label=f'Real ({len(real_s)})')
    ax4.hist(fake_s, bins=bins, alpha=0.7, color=RED, label=f'Fake ({len(fake_s)})')
    ax4.axvline(0.5, color=YLW, lw=2, linestyle='--')
    ax4.set_title('Score Distribution', color=FG, fontsize=12, pad=8)
    ax4.set_xlabel('Fake Score', color=FG); ax4.set_ylabel('Count', color=FG)
    ax4.legend(facecolor='#1E293B', edgecolor='#334155', labelcolor=FG, fontsize=9)
    ax4.tick_params(colors=FG); ax4.spines[:].set_edgecolor('#334155')
    ax4.grid(alpha=0.2, color='#334155')

    # Panel 5: Metrics Bar Chart
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_facecolor(BG)
    bar_names  = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC', 'Specificity', 'Sensitivity', 'MCC']
    bar_values = [metrics['accuracy'], metrics['precision'], metrics['recall'],
                  metrics['f1_macro'], metrics['auc'], metrics['specificity'],
                  metrics['sensitivity'], (metrics['mcc']+1)/2]
    colors_bar = [ACC, GRN, YLW, PRP, RED, '#FB923C', '#34D399', '#F472B6']
    bars = ax5.barh(bar_names, bar_values, color=colors_bar, edgecolor='none', height=0.6)
    for bar, val in zip(bars, bar_values):
        ax5.text(min(val + 0.01, 0.97), bar.get_y() + bar.get_height()/2,
                 f'{val:.3f}', va='center', ha='left', color=FG, fontsize=9)
    ax5.set_xlim(0, 1.1)
    ax5.set_title('Metrics Overview', color=FG, fontsize=12, pad=8)
    ax5.tick_params(colors=FG); ax5.spines[:].set_edgecolor('#334155')
    ax5.grid(alpha=0.2, color='#334155', axis='x')

    # Panel 6: Summary Text
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor('#0D1B2A')
    ax6.axis('off')
    summary = (
        f"ResNet34\n"
        f"Cross-Language Evaluation\n"
        f"Marathi-trained -> Bengali\n"
        f"{'─'*30}\n"
        f"Accuracy   : {metrics['accuracy']*100:.2f}%\n"
        f"Precision  : {metrics['precision']:.4f}\n"
        f"Recall     : {metrics['recall']:.4f}\n"
        f"F1 (macro) : {metrics['f1_macro']:.4f}\n"
        f"AUC-ROC    : {metrics['auc']:.4f}\n"
        f"EER        : {metrics['eer']:.2f}%\n"
        f"MCC        : {metrics['mcc']:.4f}\n"
        f"Specificity: {metrics['specificity']:.4f}\n"
        f"Sensitivity: {metrics['sensitivity']:.4f}\n"
        f"{'─'*30}\n"
        f"TP={metrics['tp']}  TN={metrics['tn']}\n"
        f"FP={metrics['fp']}  FN={metrics['fn']}\n"
        f"{'─'*30}\n"
        f"Total: {metrics['tp']+metrics['tn']+metrics['fp']+metrics['fn']}"
    )
    ax6.text(0.05, 0.97, summary, transform=ax6.transAxes,
             fontsize=10, verticalalignment='top', color=FG,
             fontfamily='monospace',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#1E293B', edgecolor='#334155'))
    ax6.set_title('Summary', color=FG, fontsize=12, pad=8)

    fig.suptitle('ResNet34  |  Bengali Cross-Language Evaluation Dashboard',
                 color=FG, fontsize=15, fontweight='bold', y=0.98)

    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close()
    print(f"  Saved: {path}")


# ============================================================
# SAVE OUTPUTS
# ============================================================

def save_predictions_csv(paths, labels, preds, scores, out_path):
    rows = [{'file': p, 'true_label': int(l), 'true_class': 'real' if l == 0 else 'fake',
             'pred_label': int(pr), 'pred_class': 'real' if pr == 0 else 'fake',
             'fake_score': float(s), 'correct': int(l) == int(pr)}
            for p, l, pr, s in zip(paths, labels, preds, scores)]
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"  Saved: {out_path}")

def save_metrics_json(metrics, config, epoch, out_path):
    data = {
        'model': 'ResNet34',
        'trained_on': 'Marathi',
        'evaluated_on': 'Bengali',
        'checkpoint': CHECKPOINT_PATH,
        'eval_dir': BENGALI_EVAL_DIR,
        'timestamp': datetime.datetime.now().isoformat(),
        'epoch': epoch,
        'metrics': metrics,
        'config': config,
    }
    with open(out_path, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"  Saved: {out_path}")

def save_evaluation_report(metrics, labels, preds, config, epoch, out_path):
    report = classification_report(labels, preds, target_names=['Real', 'Fake'], digits=4)
    lines = [
        "=" * 70,
        "EVALUATION REPORT",
        "=" * 70,
        f"Model          : ResNet34",
        f"Trained on     : Marathi",
        f"Evaluated on   : Bengali (cross-language evaluation)",
        f"Checkpoint     : {CHECKPOINT_PATH}",
        f"Dataset dir    : {BENGALI_EVAL_DIR}",
        f"Timestamp      : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Epoch          : {epoch}",
        f"Device         : {device}",
        "",
        "─" * 70,
        "DATASET INFO",
        "─" * 70,
        f"Total samples  : {len(labels)}",
        f"Real samples   : {int((labels == 0).sum())}",
        f"Fake samples   : {int((labels == 1).sum())}",
        "",
        "─" * 70,
        "PERFORMANCE METRICS",
        "─" * 70,
        f"Accuracy       : {metrics['accuracy']*100:.4f}%",
        f"Precision      : {metrics['precision']:.4f}",
        f"Recall         : {metrics['recall']:.4f}",
        f"F1-Score       : {metrics['f1_score']:.4f}",
        f"F1-Macro       : {metrics['f1_macro']:.4f}",
        f"AUC-ROC        : {metrics['auc']:.4f}",
        f"EER            : {metrics['eer']:.4f}%",
        f"EER Threshold  : {metrics['eer_threshold']:.4f}",
        f"MCC            : {metrics['mcc']:.4f}",
        f"Specificity    : {metrics['specificity']:.4f}",
        f"Sensitivity    : {metrics['sensitivity']:.4f}",
        "",
        "─" * 70,
        "CONFUSION MATRIX",
        "─" * 70,
        f"                 Predicted Real   Predicted Fake",
        f"  Actual Real  :      {metrics['tn']:6d}           {metrics['fp']:6d}",
        f"  Actual Fake  :      {metrics['fn']:6d}           {metrics['tp']:6d}",
        f"",
        f"  TP={metrics['tp']}  TN={metrics['tn']}  FP={metrics['fp']}  FN={metrics['fn']}",
        "",
        "─" * 70,
        "CLASSIFICATION REPORT",
        "─" * 70,
        report,
        "=" * 70,
    ]
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f"  Saved: {out_path}")

# ============================================================
# MAIN
# ============================================================

def main():
    # ── Load checkpoint ──────────────────────────────────────
    print("\n[1/5] Loading checkpoint...")
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"  ERROR: Checkpoint not found: {CHECKPOINT_PATH}")
        sys.exit(1)

    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    config = ckpt['config']
    epoch  = ckpt.get('epoch', 'N/A')
    print(f"  Epoch    : {epoch}")
    print(f"  Val EER  : {ckpt.get('val_eer', 'N/A')}")

    # ── Build model ──────────────────────────────────────────
    print("\n[2/5] Building model...")
    model = ResNetDeepfake(
        arch=config.get('model_name', 'resnet34'),
        pretrained=False,
        num_classes=config.get('num_classes', 2),
        dropout=config.get('dropout', 0.3),
    ).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_params:,}")
    print("  Model loaded OK")

    # ── Load Bengali dataset ─────────────────────────────────
    print("\n[3/5] Loading Bengali eval dataset...")
    ds = BengaliAudioDataset(BENGALI_EVAL_DIR, config)
    if len(ds) == 0:
        print("  ERROR: No audio files found. Check BENGALI_EVAL_DIR.")
        sys.exit(1)
    loader = DataLoader(ds, batch_size=32, shuffle=False,
                        num_workers=0, pin_memory=True)

    # ── Evaluate ─────────────────────────────────────────────
    print("\n[4/5] Running evaluation...")
    labels, scores, preds, paths = run_evaluation(model, loader)

    # ── Compute metrics & save ───────────────────────────────
    print("\n[5/5] Computing metrics & saving outputs...")
    metrics = compute_all_metrics(labels, preds, scores)
    cm = confusion_matrix(labels, preds)

    save_confusion_matrix(cm, metrics,
        os.path.join(OUTPUT_DIR, 'confusion_matrix.png'))
    save_roc_curve(labels, scores, metrics,
        os.path.join(OUTPUT_DIR, 'roc_curve.png'))
    save_det_curve(labels, scores, metrics,
        os.path.join(OUTPUT_DIR, 'det_curve.png'))
    save_score_distribution(labels, scores,
        os.path.join(OUTPUT_DIR, 'score_distribution.png'))
    save_metrics_dashboard(cm, labels, scores, metrics,
        os.path.join(OUTPUT_DIR, 'metrics_dashboard.png'))
    save_predictions_csv(paths, labels, preds, scores,
        os.path.join(OUTPUT_DIR, 'predictions.csv'))
    save_metrics_json(metrics, config, epoch,
        os.path.join(OUTPUT_DIR, 'metrics.json'))
    save_evaluation_report(metrics, labels, preds, config, epoch,
        os.path.join(OUTPUT_DIR, 'evaluation_report.txt'))

    # ── Print summary ─────────────────────────────────────────
    print()
    print("=" * 70)
    print("  CROSS-LANGUAGE EVALUATION SUMMARY")
    print("  Model   : ResNet34")
    print("  Trained : Marathi   |   Evaluated : Bengali")
    print("=" * 70)
    print(f"  {'Metric':<20} {'Value':>12}")
    print(f"  {'-'*34}")
    print(f"  {'Accuracy':<20} {metrics['accuracy']*100:>11.2f}%")
    print(f"  {'Precision':<20} {metrics['precision']:>12.4f}")
    print(f"  {'Recall':<20} {metrics['recall']:>12.4f}")
    print(f"  {'F1-Score (macro)':<20} {metrics['f1_macro']:>12.4f}")
    print(f"  {'AUC-ROC':<20} {metrics['auc']:>12.4f}")
    print(f"  {'EER':<20} {metrics['eer']:>11.2f}%")
    print(f"  {'MCC':<20} {metrics['mcc']:>12.4f}")
    print(f"  {'Specificity':<20} {metrics['specificity']:>12.4f}")
    print(f"  {'Sensitivity':<20} {metrics['sensitivity']:>12.4f}")
    print(f"  {'-'*34}")
    print(f"  TP={metrics['tp']}  TN={metrics['tn']}  FP={metrics['fp']}  FN={metrics['fn']}")
    print("=" * 70)
    print(f"\n  Results saved to: {OUTPUT_DIR}")
    print("  Files: confusion_matrix.png, roc_curve.png, det_curve.png,")
    print("         score_distribution.png, metrics_dashboard.png,")
    print("         predictions.csv, metrics.json, evaluation_report.txt")
    print("=" * 70)

if __name__ == '__main__':
    main()
