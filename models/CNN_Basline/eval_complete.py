# ═══════════════════════════════════════════════════════════════
# MARATHI AUDIO DEEPFAKE DETECTION — EVALUATION SCRIPT
# Standalone evaluation on dev/eval sets with pre-trained model
# ═══════════════════════════════════════════════════════════════

import os, sys, random, math, time, warnings, datetime, shutil
warnings.filterwarnings("ignore")

import numpy  as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn            as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import torchaudio
import torchaudio.transforms  as T
import torchaudio.functional  as AF

# Ensure soundfile is available for audio loading
try:
    import soundfile
except ImportError:
    print("WARNING: soundfile not installed. Installing...")
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "soundfile"])

from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, roc_curve,
    f1_score, accuracy_score,
    precision_score, recall_score,
    matthews_corrcoef,
)

# ═══════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════

SEED = 42
random.seed(SEED);  np.random.seed(SEED)
torch.manual_seed(SEED);  torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark     = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg")

class CFG:
    # Audio
    SAMPLE_RATE   = 16000
    N_FFT         = 512
    HOP_LENGTH    = 256
    N_LFCC        = 60
    N_MELS        = 60
    MAX_LENGTH    = 100
    IN_CHANNELS   = 240

    # Model
    NUM_CLASSES   = 2
    CNN_CH        = 96
    DROPOUT       = 0.5
    CNN_DROPOUT   = 0.3

    # Evaluation
    BATCH_SIZE    = 4
    ACCUM_STEPS   = 8
    NUM_EPOCHS    = 40
    LR            = 2e-4
    WEIGHT_DECAY  = 3e-4
    WARMUP_EPOCHS = 4
    PATIENCE      = 12
    MIN_DELTA     = 0.03

    # Paths - UPDATED FOR LOCAL EVALUATION
    DRIVE_ROOT    = r"E:\Tushar\SwarPariksha"
    CKPT_DIR      = r"E:\Tushar\models\CNN_Basline"
    PLOT_DIR      = os.path.join(CKPT_DIR, "plots")
    BEST_CKPT     = r"E:\Tushar\models\CNN_Basline\best_cnn_baseline.pth"
    LAST_CKPT     = r"E:\Tushar\models\CNN_Basline\last_cnn_baseline.pth"
    RESULTS_TXT   = os.path.join(CKPT_DIR, "results.txt")

    LABEL_MAP     = {"real": 0, "fake": 1}
    CLASS_NAMES   = ["Real (bonafide)", "Fake (spoof)"]

cfg = CFG()

# ═══════════════════════════════════════════════════════════════
# DATASET SCANNER
# ═══════════════════════════════════════════════════════════════

def scan_split(split: str, cfg: CFG):
    records = []
    split_dir = Path(cfg.DRIVE_ROOT) / split
    for cls_name, lbl in cfg.LABEL_MAP.items():
        cls_dir = split_dir / cls_name
        if not cls_dir.is_dir():
            print(f"  WARNING: {split}/{cls_name} not found — skipping")
            continue
        files = sorted([
            f for f in cls_dir.rglob("*")
            if f.suffix.lower() in AUDIO_EXTS
        ])
        records.extend([(str(f), lbl) for f in files])

    real_n = sum(1 for _, l in records if l == 0)
    fake_n = sum(1 for _, l in records if l == 1)
    print(f"  [{split:5s}]  {len(records):6,} files  "
          f"|  real={real_n:,}  fake={fake_n:,}")
    return records

# ═══════════════════════════════════════════════════════════════
# FEATURE EXTRACTOR
# ═══════════════════════════════════════════════════════════════

class FeatureExtractor(nn.Module):
    def __init__(self, cfg: CFG):
        super().__init__()
        sr, nfft, hop = cfg.SAMPLE_RATE, cfg.N_FFT, cfg.HOP_LENGTH

        self.lfcc = T.LFCC(
            sample_rate = sr,
            n_lfcc      = cfg.N_LFCC,
            speckwargs  = {"n_fft": nfft, "hop_length": hop, "win_length": nfft}
        )
        self.mel    = T.MelSpectrogram(
            sample_rate=sr, n_fft=nfft, hop_length=hop,
            win_length=nfft, n_mels=cfg.N_MELS, f_min=20, f_max=sr//2,
        )
        self.amp2db = T.AmplitudeToDB(stype="power", top_db=80)
        self.max_len = cfg.MAX_LENGTH

    @staticmethod
    def _delta(feat: torch.Tensor, width: int = 9) -> torch.Tensor:
        C, T  = feat.shape
        pad   = width // 2
        fp    = F.pad(feat, (pad, pad), mode="replicate")
        denom = 2.0 * sum(i * i for i in range(1, pad + 1))
        delta = torch.zeros_like(feat)
        for i in range(1, pad + 1):
            delta += i * (fp[:, pad+i: pad+i+T] - fp[:, pad-i: pad-i+T])
        return delta / (denom + 1e-8)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        lfcc = self.lfcc(wav).squeeze(0)
        lfcc = (lfcc - lfcc.mean()) / (lfcc.std() + 1e-8)
        mel  = self.amp2db(self.mel(wav)).squeeze(0)
        mel  = (mel  - mel.mean())  / (mel.std()  + 1e-8)
        T_min = min(lfcc.shape[1], mel.shape[1])
        lfcc, mel = lfcc[:, :T_min], mel[:, :T_min]
        raw   = torch.cat([lfcc, mel], dim=0)
        delta = self._delta(raw)
        feat  = torch.cat([raw, delta], dim=0)
        
        # Interpolate to fixed length - need 4D input for bilinear
        feat  = F.interpolate(
            feat.unsqueeze(0).unsqueeze(0),  # [1, 1, C, T]
            size=(feat.shape[0], self.max_len),  # [C, max_len]
            mode="bilinear", align_corners=False,
        ).squeeze(0).squeeze(0)  # Back to [C, max_len]
        
        mu  = feat.mean(dim=-1, keepdim=True)
        std = feat.std(dim=-1, keepdim=True) + 1e-8
        return (feat - mu) / std

# ═══════════════════════════════════════════════════════════════
# DATASET CLASS
# ═══════════════════════════════════════════════════════════════

class DeepfakeDataset(Dataset):
    CLIP_SEC = 4

    def __init__(self, records, cfg: CFG, augment: bool = False):
        self.records   = records
        self.cfg       = cfg
        self.augment   = augment
        self.extractor = FeatureExtractor(cfg)
        self._cache: dict = {}

    def __len__(self):
        return len(self.records)

    def _load(self, path: str) -> torch.Tensor:
        # Use soundfile directly to avoid FFmpeg/torchcodec issues
        import soundfile as sf
        wav, sr = sf.read(path, dtype='float32')
        
        # Handle mono/stereo - soundfile returns (samples,) or (samples, channels)
        if wav.ndim == 1:
            wav = torch.from_numpy(wav).unsqueeze(0)  # (1, samples)
        else:
            wav = torch.from_numpy(wav).T  # (channels, samples)
            if wav.shape[0] > 1:
                wav = wav.mean(0, keepdim=True)
        
        if sr != self.cfg.SAMPLE_RATE:
            wav = AF.resample(wav, sr, self.cfg.SAMPLE_RATE)
        target = self.cfg.SAMPLE_RATE * self.CLIP_SEC
        if wav.shape[-1] < target:
            reps = math.ceil(target / wav.shape[-1])
            wav  = wav.repeat(1, reps)
        return wav[:, :target]

    def __getitem__(self, idx):
        path, label = self.records[idx]
        if idx not in self._cache:
            wav  = self._load(path)
            with torch.no_grad():
                feat = self.extractor(wav)
            self._cache[idx] = feat
        feat = self._cache[idx].unsqueeze(0)
        return feat, torch.tensor(label, dtype=torch.long)

# ═══════════════════════════════════════════════════════════════
# MODEL DEFINITION
# ═══════════════════════════════════════════════════════════════

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, pool=True, drop=0.3):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(drop),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2, 2))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)

class CNNBaseline(nn.Module):
    def __init__(self, cfg: CFG):
        super().__init__()
        ch = cfg.CNN_CH
        self.conv1 = ConvBlock(1,  ch, pool=True,  drop=cfg.CNN_DROPOUT)
        self.conv2 = ConvBlock(ch, ch, pool=True,  drop=cfg.CNN_DROPOUT)
        self.conv3 = ConvBlock(ch, ch, pool=False, drop=cfg.CNN_DROPOUT)
        self.gap    = nn.AdaptiveAvgPool2d((4, 4))
        flat_dim    = ch * 4 * 4
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.DROPOUT),
            nn.Linear(512, cfg.NUM_CLASSES),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.gap(x)
        return self.head(x)

# ═══════════════════════════════════════════════════════════════
# EVALUATION FUNCTION
# ═══════════════════════════════════════════════════════════════

def run_epoch(model, loader, phase="eval"):
    model.eval()
    total_loss = 0.0; correct = 0; n_samples = 0
    all_preds, all_labels, all_probs = [], [], []

    pbar = tqdm(loader, desc=f"  {phase:5s}", leave=False, dynamic_ncols=True)

    for x, y in pbar:
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)

        with torch.no_grad():
            logits = model(x)
            probs  = F.softmax(logits, dim=-1)
            preds  = probs.argmax(dim=-1)
            
            n_samples  += y.size(0)
            correct    += (preds == y).sum().item()
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(y.cpu().numpy().tolist())
            all_probs.extend(probs[:, 1].cpu().numpy().tolist())

        pbar.set_postfix(acc=f"{correct/n_samples:.4f}")

    acc = correct / n_samples
    f1  = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except Exception:
        auc = 0.0

    return {"loss": 0.0, "acc": acc, "f1": f1, "auc": auc,
            "preds": all_preds, "labels": all_labels, "probs": all_probs}

# ═══════════════════════════════════════════════════════════════
# COMPUTE EXTENDED METRICS
# ═══════════════════════════════════════════════════════════════

def compute_extended_metrics(m, split_name):
    labels = np.array(m["labels"])
    preds  = np.array(m["preds"])
    probs  = np.array(m["probs"])

    cm = confusion_matrix(labels, preds)
    TN, FP, FN, TP = cm.ravel()

    metrics = {
        "split"       : split_name,
        "accuracy"    : accuracy_score(labels, preds),
        "f1_macro"    : f1_score(labels, preds, average="macro",    zero_division=0),
        "f1_weighted" : f1_score(labels, preds, average="weighted", zero_division=0),
        "f1_real"     : f1_score(labels, preds, pos_label=0, average="binary", zero_division=0),
        "f1_fake"     : f1_score(labels, preds, pos_label=1, average="binary", zero_division=0),
        "precision_real" : precision_score(labels, preds, pos_label=0, average="binary", zero_division=0),
        "precision_fake" : precision_score(labels, preds, pos_label=1, average="binary", zero_division=0),
        "recall_real"    : recall_score(labels, preds, pos_label=0, average="binary", zero_division=0),
        "recall_fake"    : recall_score(labels, preds, pos_label=1, average="binary", zero_division=0),
        "auc"         : roc_auc_score(labels, probs) if len(np.unique(labels)) == 2 else 0.0,
        "loss"        : m["loss"],
        "mcc"         : matthews_corrcoef(labels, preds),
        "TP": int(TP), "TN": int(TN), "FP": int(FP), "FN": int(FN),
        "specificity" : TN / (TN + FP + 1e-9),
        "sensitivity" : TP / (TP + FN + 1e-9),
        "EER"         : None,
    }

    fpr, tpr, thresholds = roc_curve(labels, probs)
    fnr = 1 - tpr
    eer_idx = np.argmin(np.abs(fpr - fnr))
    metrics["EER"] = float((fpr[eer_idx] + fnr[eer_idx]) / 2)
    metrics["labels"] = labels
    metrics["preds"] = preds
    metrics["probs"] = probs

    return metrics

# ═══════════════════════════════════════════════════════════════
# RESULTS.TXT GENERATION
# ═══════════════════════════════════════════════════════════════

def count_model_parameters(model):
    """Detailed per-layer parameter count."""
    rows = []
    for name, param in model.named_parameters():
        rows.append({
            "layer"     : name,
            "shape"     : str(list(param.shape)),
            "params"    : param.numel(),
            "trainable" : param.requires_grad,
        })
    return rows

def write_results_txt(path, cfg, model, eval_metrics, dev_metrics, best_epoch, train_records, dev_records, eval_records):
    """Write a comprehensive human-readable results file."""
    now = datetime.datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    lines = []

    B = "=" * 70
    S = "-" * 70

    lines += [
        B,
        "  MARATHI AUDIO DEEPFAKE DETECTION - CNN BASELINE",
        f"  Generated : {now}",
        B, "",
    ]

    # 1. Training Configuration
    lines += [
        "1. TRAINING CONFIGURATION " + "-"*42,
        f"  Model            : CNNBaseline (3xConvBlock + FC head)",
        f"  Input shape      : [B, 1, {cfg.IN_CHANNELS}, {cfg.MAX_LENGTH}]",
        f"  Features         : LFCC({cfg.N_LFCC}) + STFT-Mel({cfg.N_MELS}) + Delta",
        f"  Sample rate      : {cfg.SAMPLE_RATE} Hz",
        f"  Clip duration    : 4 s  ({cfg.SAMPLE_RATE*4:,} samples)",
        f"  N_FFT            : {cfg.N_FFT}",
        f"  Hop length       : {cfg.HOP_LENGTH}",
        f"  CNN channels     : {cfg.CNN_CH}",
        f"  Dropout (FC)     : {cfg.DROPOUT}",
        f"  Dropout (Conv)   : {cfg.CNN_DROPOUT}",
        f"  Batch size       : {cfg.BATCH_SIZE}",
        f"  Best epoch       : {best_epoch}",
        f"  Device           : {DEVICE}",
        S, "",
    ]

    # 2. Dataset Statistics
    lines += ["2. DATASET STATISTICS " + "-"*46]
    for split, records in [("Train", train_records), ("Dev", dev_records), ("Eval", eval_records)]:
        real_n = sum(1 for _, l in records if l == 0)
        fake_n = sum(1 for _, l in records if l == 1)
        ratio  = fake_n / (real_n + 1e-9)
        lines.append(f"  {split:5s} :  total={len(records):6,}  "
                     f"real={real_n:6,}  fake={fake_n:6,}  "
                     f"fake/real={ratio:.2f}")
    lines += [S, ""]

    # 3. Model Parameter Count
    param_rows = count_model_parameters(model)
    total_p = sum(r["params"] for r in param_rows)
    train_p = sum(r["params"] for r in param_rows if r["trainable"])
    lines += [
        "3. MODEL PARAMETERS " + "-"*48,
        f"  Total parameters     : {total_p:>12,}",
        f"  Trainable parameters : {train_p:>12,}",
        f"  Non-trainable        : {total_p-train_p:>12,}",
        f"  Model size (FP32)    : {total_p*4/1e6:>10.2f} MB",
        S, "",
    ]

    # 4. Confusion Matrices
    for m, split_name in [(eval_metrics, "EVAL"), (dev_metrics, "DEV")]:
        cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
        cm_pct = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9) * 100
        lines += [
            f"4. CONFUSION MATRIX - {split_name} SET " + "-"*(46-len(split_name)),
            "",
            "              Predicted",
            "              Real (0)    Fake (1)",
            f"  True Real  |  {cm[0,0]:6d}    |  {cm[0,1]:6d}    |"
            f"  ({cm_pct[0,0]:.1f}% / {cm_pct[0,1]:.1f}%)",
            f"  True Fake  |  {cm[1,0]:6d}    |  {cm[1,1]:6d}    |"
            f"  ({cm_pct[1,0]:.1f}% / {cm_pct[1,1]:.1f}%)",
            "",
            f"  TP={m['TP']}  TN={m['TN']}  FP={m['FP']}  FN={m['FN']}",
            S, "",
        ]

    # 5. Comprehensive Metrics
    lines += ["5. COMPREHENSIVE METRICS " + "-"*43]
    header = f"  {'Metric':<28} {'Eval':>10}  {'Dev':>10}"
    lines += [header, "  " + "-"*50]

    metric_pairs = [
        ("Accuracy",           "accuracy"),
        ("F1 (macro)",         "f1_macro"),
        ("F1 (weighted)",      "f1_weighted"),
        ("F1 - Real class",    "f1_real"),
        ("F1 - Fake class",    "f1_fake"),
        ("Precision - Real",   "precision_real"),
        ("Precision - Fake",   "precision_fake"),
        ("Recall - Real",      "recall_real"),
        ("Recall - Fake",      "recall_fake"),
        ("AUC-ROC",            "auc"),
        ("MCC",                "mcc"),
        ("Sensitivity (TPR)",  "sensitivity"),
        ("Specificity (TNR)",  "specificity"),
        ("EER",                "EER"),
        ("Loss",               "loss"),
    ]
    for label, key in metric_pairs:
        ev = eval_metrics[key]
        dv = dev_metrics[key]
        lines.append(f"  {label:<28} {ev:>10.4f}  {dv:>10.4f}")

    lines += [S, ""]

    # 6. Classification Report
    lines += ["6. CLASSIFICATION REPORT - EVAL SET " + "-"*32]
    rep = classification_report(
        eval_metrics["labels"],
        eval_metrics["preds"],
        target_names=cfg.CLASS_NAMES, digits=4
    )
    for line in rep.split("\n"):
        lines.append("  " + line)
    lines += [S, ""]

    lines += [
        B,
        "  END OF RESULTS",
        B,
    ]

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\nResults saved to: {path}")

# ═══════════════════════════════════════════════════════════════
# CONFUSION MATRIX VISUALIZATION
# ═══════════════════════════════════════════════════════════════

def plot_confusion_matrix(m_ext, split_name, filename, cfg):
    """Plot confusion matrix with metrics."""
    cm = np.array([[m_ext["TN"], m_ext["FP"]],
                   [m_ext["FN"], m_ext["TP"]]])
    cm_pct = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9) * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        f"Confusion Matrix - {split_name} Set\n"
        f"Accuracy={m_ext['accuracy']*100:.2f}%  "
        f"F1(macro)={m_ext['f1_macro']:.4f}  "
        f"AUC={m_ext['auc']:.4f}  "
        f"MCC={m_ext['mcc']:.4f}",
        fontsize=13
    )

    # Raw counts
    ax0 = axes[0]
    annot_raw = np.array([
        [f"TN\n{cm[0,0]:,}", f"FP\n{cm[0,1]:,}"],
        [f"FN\n{cm[1,0]:,}", f"TP\n{cm[1,1]:,}"]
    ])
    sns.heatmap(
        cm, annot=annot_raw, fmt="", cmap="Blues",
        xticklabels=cfg.CLASS_NAMES,
        yticklabels=cfg.CLASS_NAMES,
        ax=ax0, linewidths=1.0, linecolor="white",
        cbar_kws={"shrink": 0.8},
        annot_kws={"size": 13, "weight": "bold"},
    )
    ax0.set_title("Counts (TP / TN / FP / FN)", fontsize=11)
    ax0.set_xlabel("Predicted"); ax0.set_ylabel("True")

    # Percentages
    ax1 = axes[1]
    annot_pct = np.array([
        [f"{cm_pct[0,0]:.1f}%", f"{cm_pct[0,1]:.1f}%"],
        [f"{cm_pct[1,0]:.1f}%", f"{cm_pct[1,1]:.1f}%"]
    ])
    sns.heatmap(
        cm_pct, annot=annot_pct, fmt="", cmap="RdYlGn",
        xticklabels=cfg.CLASS_NAMES,
        yticklabels=cfg.CLASS_NAMES,
        ax=ax1, linewidths=1.0, linecolor="white",
        vmin=0, vmax=100,
        cbar_kws={"shrink": 0.8, "label": "%"},
        annot_kws={"size": 13, "weight": "bold"},
    )
    ax1.set_title("Row-Normalized (%)", fontsize=11)
    ax1.set_xlabel("Predicted"); ax1.set_ylabel("True")

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved {os.path.basename(filename)}")

# ═══════════════════════════════════════════════════════════════
# MAIN EXECUTION
# ═══════════════════════════════════════════════════════════════

def main():
    os.makedirs(cfg.PLOT_DIR, exist_ok=True)

    print("="*60)
    print("  MARATHI AUDIO DEEPFAKE DETECTION — EVALUATION")
    print("="*60)
    print(f"Device       : {DEVICE}")
    print(f"Dataset root : {cfg.DRIVE_ROOT}")
    print(f"Best ckpt    : {cfg.BEST_CKPT}")
    print(f"Output dir   : {cfg.CKPT_DIR}")
    print("="*60)

    # Scan dataset
    print("\nScanning dataset ...")
    train_records = scan_split("train", cfg)
    dev_records   = scan_split("dev",   cfg)
    eval_records  = scan_split("eval",  cfg)
    print(f"  Total : {len(train_records)+len(dev_records)+len(eval_records):,} files\n")

    # Build dataloaders (num_workers=0 for Windows compatibility)
    print("Building DataLoaders ...")
    dev_ds   = DeepfakeDataset(dev_records,   cfg, augment=False)
    eval_ds  = DeepfakeDataset(eval_records,  cfg, augment=False)
    dev_loader  = DataLoader(dev_ds,  batch_size=cfg.BATCH_SIZE, shuffle=False, 
                             drop_last=False, num_workers=0, pin_memory=False)
    eval_loader = DataLoader(eval_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, 
                             drop_last=False, num_workers=0, pin_memory=False)
    print(f"  dev  : {len(dev_loader)} batches")
    print(f"  eval : {len(eval_loader)} batches\n")

    # Load model
    model = CNNBaseline(cfg).to(DEVICE)
    total_p = sum(p.numel() for p in model.parameters())
    print(f"Model loaded: CNNBaseline | Total params: {total_p:,}\n")

    # Load checkpoint
    print(f"Loading checkpoint: {cfg.BEST_CKPT}")
    ckpt = torch.load(cfg.BEST_CKPT, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["state"])
    best_epoch = ckpt["epoch"] + 1
    print(f"  Loaded from epoch {best_epoch}\n")

    # Evaluate
    print("Running evaluation on eval set ...")
    eval_m = run_epoch(model, eval_loader, phase="eval")

    print("Running evaluation on dev set ...")
    dev_m  = run_epoch(model, dev_loader,  phase="dev")

    print(f"\n{'='*54}")
    print(f"  FINAL EVAL RESULTS")
    print(f"{'='*54}")
    print(f"  Accuracy  : {eval_m['acc']*100:.2f}%")
    print(f"  F1 (macro): {eval_m['f1']:.4f}")
    print(f"  AUC       : {eval_m['auc']:.4f}")
    print(f"{'='*54}\n")

    print(classification_report(
        eval_m["labels"], eval_m["preds"],
        target_names=cfg.CLASS_NAMES, digits=4
    ))

    # Save predictions
    pd.DataFrame({
        "true_label": eval_m["labels"],
        "pred_label": eval_m["preds"],
        "fake_prob" : eval_m["probs"],
    }).to_csv(os.path.join(cfg.CKPT_DIR, "eval_predictions.csv"), index=False)
    print(f"Saved eval_predictions.csv\n")

    # Compute extended metrics
    eval_ext = compute_extended_metrics(eval_m, "Eval")
    dev_ext  = compute_extended_metrics(dev_m,  "Dev")

    print("Extended metrics computed.\n")
    print(f"EVAL: Acc={eval_ext['accuracy']*100:.2f}% F1={eval_ext['f1_macro']:.4f} "
          f"AUC={eval_ext['auc']:.4f} MCC={eval_ext['mcc']:.4f} EER={eval_ext['EER']:.4f}")
    print(f"DEV:  Acc={dev_ext['accuracy']*100:.2f}% F1={dev_ext['f1_macro']:.4f} "
          f"AUC={dev_ext['auc']:.4f} MCC={dev_ext['mcc']:.4f} EER={dev_ext['EER']:.4f}\n")

    # Generate results.txt
    print("Generating results.txt ...")
    write_results_txt(cfg.RESULTS_TXT, cfg, model, eval_ext, dev_ext, best_epoch,
                      train_records, dev_records, eval_records)

    # Generate confusion matrix plots
    print("\nGenerating confusion matrix plots ...")
    plot_confusion_matrix(eval_ext, "Eval", 
                         os.path.join(cfg.PLOT_DIR, "confusion_matrix_eval.png"), cfg)
    plot_confusion_matrix(dev_ext, "Dev", 
                         os.path.join(cfg.PLOT_DIR, "confusion_matrix_dev.png"), cfg)

    print("\n" + "="*60)
    print("  EVALUATION COMPLETE")
    print("="*60)
    print(f"Results saved to: {cfg.CKPT_DIR}")
    print(f"  - results.txt")
    print(f"  - eval_predictions.csv")
    print(f"  - confusion_matrix_eval.png")
    print(f"  - confusion_matrix_dev.png")
    print("="*60)

if __name__ == '__main__':
    main()
