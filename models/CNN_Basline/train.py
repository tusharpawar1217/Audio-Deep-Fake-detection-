# ╔══════════════════════════════════════════════════════════════╗
# ║  MARATHI AUDIO DEEPFAKE DETECTION — CNN BASELINE  v2         ║
# ║  Google Colab + T4 GPU + Google Drive                        ║
# ║  NEW IN v2:                                                  ║
# ║    • Auto-unzip  full_disjoint_dataset.zip  from Drive       ║
# ║    • Saves all results + model parameters to results.txt     ║
# ║    • Enhanced confusion matrix with precision/recall/F1      ║
# ║    • Rich visualisation dashboard                            ║
# ╚══════════════════════════════════════════════════════════════╝


# ═══════════════════════════════════════════════════════════════
# CELL 1 ── CHECK GPU
# Runtime ▸ Change runtime type ▸ T4 GPU  (do this FIRST)
# ═══════════════════════════════════════════════════════════════
# %%
import subprocess, sys

gpu_info = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
print(gpu_info.stdout if gpu_info.returncode == 0
      else "⚠  No GPU found — go to Runtime ▸ Change runtime type ▸ T4 GPU")

import torch
print(f"\nPyTorch  : {torch.__version__}")
print(f"CUDA     : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU      : {torch.cuda.get_device_name(0)}")
    print(f"VRAM     : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nDevice   : {DEVICE}")


# ═══════════════════════════════════════════════════════════════
# CELL 2 ── INSTALL DEPENDENCIES
# ═══════════════════════════════════════════════════════════════
# %%
subprocess.run([
    sys.executable, "-m", "pip", "install", "-q",
    "torchaudio", "librosa", "soundfile",
    "scikit-learn", "seaborn", "matplotlib",
    "pandas", "numpy", "tqdm"
], check=True)
print("Dependencies installed ✓")


# ═══════════════════════════════════════════════════════════════
# CELL 3 ── MOUNT GOOGLE DRIVE
# ═══════════════════════════════════════════════════════════════
# %%
from google.colab import drive
drive.mount("/content/drive", force_remount=False)
print("Google Drive mounted at /content/drive ✓")


# ═══════════════════════════════════════════════════════════════
# CELL 4 ── UNZIP DATASET FROM DRIVE
#
# Your Drive contains:  full_disjoint_dataset.zip  (5.07 GB)
# This cell extracts it to /content/full_disjoint_dataset/
# so subsequent cells work without editing any paths.
#
# If you have already extracted it, set FORCE_UNZIP = False
# to skip extraction and save time.
# ═══════════════════════════════════════════════════════════════
# %%
import os, zipfile, time

# ── ✏  Only edit these two lines if your zip has a different name/location ──
ZIP_PATH   = "/content/drive/MyDrive/full_disjoint_dataset.zip"
EXTRACT_TO = "/content"           # will create /content/full_disjoint_dataset/
FORCE_UNZIP = False               # set True to re-extract even if folder exists

DRIVE_ROOT = os.path.join(EXTRACT_TO, "full_disjoint_dataset")
AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg")

def extract_dataset(zip_path, extract_to, force=False):
    """Unzip with progress reporting."""
    if not os.path.exists(zip_path):
        raise FileNotFoundError(
            f"ZIP not found: {zip_path}\n"
            f"  Check your Drive path — current Drive contents:\n"
            f"  {os.listdir('/content/drive/MyDrive')}"
        )

    out_dir = os.path.join(extract_to, "full_disjoint_dataset")
    if os.path.isdir(out_dir) and not force:
        print(f"  ✓  Already extracted at  {out_dir}  (set FORCE_UNZIP=True to redo)")
        return out_dir

    print(f"  Extracting  {zip_path}  → {extract_to}")
    print(f"  File size : {os.path.getsize(zip_path)/1e9:.2f} GB  (this may take ~5–10 min)")
    t0 = time.time()

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        total = len(names)
        for i, name in enumerate(names):
            zf.extract(name, extract_to)
            if i % 500 == 0:
                pct = 100 * i / total
                elapsed = time.time() - t0
                print(f"    {pct:5.1f}%  ({i:,}/{total:,})  [{elapsed:.0f}s]",
                      end="\r")

    elapsed = time.time() - t0
    print(f"\n  Extraction complete in {elapsed:.0f}s ✓")
    return out_dir

DRIVE_ROOT = extract_dataset(ZIP_PATH, EXTRACT_TO, force=FORCE_UNZIP)

# ── Output / checkpoint paths (inside /content — fast SSD) ──
CKPT_DIR = "/content/checkpoints"
PLOT_DIR = "/content/plots"
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

# ── Verify folder structure ──────────────────────────────────
print("\n" + "=" * 56)
print("  PATH VERIFICATION")
print("=" * 56)
all_ok = True
for split in ["train", "dev", "eval"]:
    for cls in ["fake", "real"]:
        p = os.path.join(DRIVE_ROOT, split, cls)
        if os.path.isdir(p):
            n = len([f for f in os.listdir(p) if f.lower().endswith(AUDIO_EXTS)])
            print(f"  ✓  {split:5s}/{cls:4s}  →  {n:6,} audio files")
        else:
            print(f"  ✗  {split:5s}/{cls:4s}  →  NOT FOUND  ({p})")
            all_ok = False

print()
if all_ok:
    print("  All folders found — ready to train ✓")
else:
    print("  ⚠  Fix missing folders before running training cells.")


# ═══════════════════════════════════════════════════════════════
# CELL 5 ── IMPORTS & CONFIG
# ═══════════════════════════════════════════════════════════════
# %%
import random, math, time, warnings, datetime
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

from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, roc_curve,
    f1_score, accuracy_score,
    precision_score, recall_score,
    matthews_corrcoef,
)

# ── Reproducibility ──────────────────────────────────────────
SEED = 42
random.seed(SEED);  np.random.seed(SEED)
torch.manual_seed(SEED);  torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark     = False

# ── Configuration ────────────────────────────────────────────
class CFG:
    # Audio
    SAMPLE_RATE   = 16000
    N_FFT         = 512
    HOP_LENGTH    = 256
    N_LFCC        = 60
    N_MELS        = 60
    MAX_LENGTH    = 100
    IN_CHANNELS   = 240        # 60 LFCC + 60 Mel + 120 Δ

    # Model
    NUM_CLASSES   = 2
    CNN_CH        = 96
    DROPOUT       = 0.5
    CNN_DROPOUT   = 0.3

    # Training
    BATCH_SIZE    = 4
    ACCUM_STEPS   = 8          # effective batch = 32
    NUM_EPOCHS    = 40
    LR            = 2e-4
    WEIGHT_DECAY  = 3e-4
    WARMUP_EPOCHS = 4
    PATIENCE      = 12
    MIN_DELTA     = 0.03

    # Runtime
    NUM_WORKERS   = 2
    PIN_MEMORY    = True

    # Paths
    DRIVE_ROOT    = DRIVE_ROOT
    CKPT_DIR      = CKPT_DIR
    PLOT_DIR      = PLOT_DIR
    BEST_CKPT     = os.path.join(CKPT_DIR, "best_cnn_baseline.pth")
    LAST_CKPT     = os.path.join(CKPT_DIR, "last_cnn_baseline.pth")
    RESULTS_TXT   = os.path.join(CKPT_DIR, "results.txt")

    LABEL_MAP     = {"real": 0, "fake": 1}
    CLASS_NAMES   = ["Real (bonafide)", "Fake (spoof)"]

cfg = CFG()
print("Configuration ready.")
print(f"  SAMPLE_RATE : {cfg.SAMPLE_RATE} Hz")
print(f"  IN_CHANNELS : {cfg.IN_CHANNELS}")
print(f"  Eff. batch  : {cfg.BATCH_SIZE} × {cfg.ACCUM_STEPS} = "
      f"{cfg.BATCH_SIZE * cfg.ACCUM_STEPS}")


# ═══════════════════════════════════════════════════════════════
# CELL 6 ── DATASET SCANNER
# ═══════════════════════════════════════════════════════════════
# %%
def scan_split(split: str, cfg: CFG):
    records = []
    split_dir = Path(cfg.DRIVE_ROOT) / split
    for cls_name, lbl in cfg.LABEL_MAP.items():
        cls_dir = split_dir / cls_name
        if not cls_dir.is_dir():
            print(f"  ⚠  {split}/{cls_name} not found — skipping")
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

print("Scanning dataset …")
train_records = scan_split("train", cfg)
dev_records   = scan_split("dev",   cfg)
eval_records  = scan_split("eval",  cfg)
print(f"\n  Total : {len(train_records)+len(dev_records)+len(eval_records):,} files")


# ═══════════════════════════════════════════════════════════════
# CELL 7 ── FEATURE EXTRACTOR
# ═══════════════════════════════════════════════════════════════
# %%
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
        feat  = F.interpolate(
            feat.unsqueeze(0),
            size=(feat.shape[1], self.max_len),
            mode="bilinear", align_corners=False,
        ).squeeze(0)
        mu  = feat.mean(dim=-1, keepdim=True)
        std = feat.std(dim=-1, keepdim=True) + 1e-8
        return (feat - mu) / std

_fe   = FeatureExtractor(cfg)
_wav  = torch.randn(1, cfg.SAMPLE_RATE * 4)
_feat = _fe(_wav)
assert _feat.shape == (240, 100), f"Bad shape: {_feat.shape}"
print(f"FeatureExtractor output : {_feat.shape}  ✓  (expected [240, 100])")
del _fe, _wav, _feat


# ═══════════════════════════════════════════════════════════════
# CELL 8 ── DATASET CLASS
# ═══════════════════════════════════════════════════════════════
# %%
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
        wav, sr = torchaudio.load(path)
        if wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)
        if sr != self.cfg.SAMPLE_RATE:
            wav = AF.resample(wav, sr, self.cfg.SAMPLE_RATE)
        target = self.cfg.SAMPLE_RATE * self.CLIP_SEC
        if wav.shape[-1] < target:
            reps = math.ceil(target / wav.shape[-1])
            wav  = wav.repeat(1, reps)
        return wav[:, :target]

    def _augment(self, wav: torch.Tensor) -> torch.Tensor:
        wav = wav * 10 ** (random.uniform(-6, 6) / 20)
        snr   = random.uniform(20, 40)
        sp    = wav.pow(2).mean()
        noise = torch.randn_like(wav)
        np_   = noise.pow(2).mean() + 1e-9
        wav   = wav + noise * (sp / (np_ * 10 ** (snr / 10))).sqrt()
        wav   = torch.roll(wav, random.randint(0, self.cfg.SAMPLE_RATE // 5), -1)
        return wav.clamp(-1.0, 1.0)

    def __getitem__(self, idx):
        path, label = self.records[idx]
        if idx not in self._cache:
            wav  = self._load(path)
            if self.augment:
                wav = self._augment(wav)
            with torch.no_grad():
                feat = self.extractor(wav)
            self._cache[idx] = feat
        feat = self._cache[idx].unsqueeze(0)
        return feat, torch.tensor(label, dtype=torch.long)


def make_loaders(cfg: CFG):
    kw = dict(batch_size=cfg.BATCH_SIZE,
              num_workers=cfg.NUM_WORKERS,
              pin_memory=cfg.PIN_MEMORY)
    train_ds = DeepfakeDataset(train_records, cfg, augment=True)
    dev_ds   = DeepfakeDataset(dev_records,   cfg, augment=False)
    eval_ds  = DeepfakeDataset(eval_records,  cfg, augment=False)
    return (
        DataLoader(train_ds, shuffle=True,  drop_last=True,  **kw),
        DataLoader(dev_ds,   shuffle=False, drop_last=False, **kw),
        DataLoader(eval_ds,  shuffle=False, drop_last=False, **kw),
    )

print("Building DataLoaders …")
train_loader, dev_loader, eval_loader = make_loaders(cfg)
print(f"  train : {len(train_loader)} batches")
print(f"  dev   : {len(dev_loader)} batches")
print(f"  eval  : {len(eval_loader)} batches")


# ═══════════════════════════════════════════════════════════════
# CELL 9 ── CNN BASELINE MODEL
# ═══════════════════════════════════════════════════════════════
# %%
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

    def predict_proba(self, x):
        return F.softmax(self.forward(x), dim=-1)


model = CNNBaseline(cfg).to(DEVICE)

total_p = sum(p.numel() for p in model.parameters())
train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"CNNBaseline  |  Total params: {total_p:,}  |  Trainable: {train_p:,}")

with torch.no_grad():
    _x   = torch.randn(2, 1, cfg.IN_CHANNELS, cfg.MAX_LENGTH).to(DEVICE)
    _out = model(_x)
    print(f"Forward pass : input {list(_x.shape)} → logits {list(_out.shape)}  ✓")
del _x, _out


# ═══════════════════════════════════════════════════════════════
# CELL 10 ── LOSS / OPTIMIZER / SCHEDULER
# ═══════════════════════════════════════════════════════════════
# %%
_labels = np.array([l for _, l in train_records])
_counts = np.bincount(_labels)
_w      = 1.0 / _counts
_w      = _w / _w.sum() * len(_counts)
class_weights = torch.tensor(_w, dtype=torch.float32).to(DEVICE)
print(f"Class weights  real={class_weights[0]:.4f}  fake={class_weights[1]:.4f}")

criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
optimizer = torch.optim.AdamW(
    model.parameters(), lr=cfg.LR,
    weight_decay=cfg.WEIGHT_DECAY, betas=(0.9, 0.999),
)

def lr_lambda(epoch):
    if epoch < cfg.WARMUP_EPOCHS:
        return (epoch + 1) / cfg.WARMUP_EPOCHS
    prog = (epoch - cfg.WARMUP_EPOCHS) / max(1, cfg.NUM_EPOCHS - cfg.WARMUP_EPOCHS)
    return 0.5 * (1.0 + math.cos(math.pi * prog))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
scaler    = torch.cuda.amp.GradScaler(enabled=DEVICE.type == "cuda")
print("Optimizer, scheduler, AMP scaler — ready ✓")


# ═══════════════════════════════════════════════════════════════
# CELL 11 ── TRAINING UTILITIES
# ═══════════════════════════════════════════════════════════════
# %%
class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.0):
        self.patience  = patience
        self.min_delta = min_delta
        self.best      = float("inf")
        self.counter   = 0
        self.stop      = False

    def step(self, val_loss) -> bool:
        if val_loss < self.best - self.min_delta:
            self.best    = val_loss
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.stop = True
        return False


def save_ckpt(path, model, optimizer, scheduler, epoch, metrics):
    torch.save({"epoch": epoch, "state": model.state_dict(),
                "optim": optimizer.state_dict(),
                "sched": scheduler.state_dict(),
                "metrics": metrics}, path)


def load_ckpt(path, model, optimizer, scheduler):
    ckpt = torch.load(path, map_location=DEVICE)
    model.load_state_dict(ckpt["state"])
    optimizer.load_state_dict(ckpt["optim"])
    scheduler.load_state_dict(ckpt["sched"])
    return ckpt["epoch"], ckpt["metrics"]


def run_epoch(loader, phase="train"):
    is_train = (phase == "train")
    model.train() if is_train else model.eval()

    total_loss = 0.0; correct = 0; n_samples = 0
    all_preds, all_labels, all_probs = [], [], []

    optimizer.zero_grad()
    pbar = tqdm(loader, desc=f"  {phase:5s}", leave=False, dynamic_ncols=True)

    for step, (x, y) in enumerate(pbar):
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)

        amp_ctx = torch.cuda.amp.autocast() if is_train else torch.no_grad()
        with amp_ctx:
            logits = model(x)
            loss   = criterion(logits, y) / cfg.ACCUM_STEPS

        if is_train:
            scaler.scale(loss).backward()
            if (step + 1) % cfg.ACCUM_STEPS == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

        with torch.no_grad():
            probs  = F.softmax(logits.detach(), dim=-1)
            preds  = probs.argmax(dim=-1)
            n_samples  += y.size(0)
            total_loss += loss.item() * cfg.ACCUM_STEPS * y.size(0)
            correct    += (preds == y).sum().item()
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(y.cpu().numpy().tolist())
            all_probs.extend(probs[:, 1].cpu().numpy().tolist())

        pbar.set_postfix(
            loss=f"{total_loss/n_samples:.4f}",
            acc =f"{correct/n_samples:.4f}"
        )

    avg_loss = total_loss / n_samples
    acc      = correct    / n_samples
    f1       = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except Exception:
        auc = 0.0

    return {"loss": avg_loss, "acc": acc, "f1": f1, "auc": auc,
            "preds": all_preds, "labels": all_labels, "probs": all_probs}

print("Training utilities defined ✓")


# ═══════════════════════════════════════════════════════════════
# CELL 12 ── TRAINING LOOP
# ═══════════════════════════════════════════════════════════════
# %%
history = {k: [] for k in [
    "train_loss","train_acc","train_f1","train_auc",
    "val_loss","val_acc","val_f1","val_auc","lr",
]}
early_stop  = EarlyStopping(patience=cfg.PATIENCE, min_delta=cfg.MIN_DELTA)
start_epoch = 0

if os.path.exists(cfg.LAST_CKPT):
    print(f"Resuming from  {cfg.LAST_CKPT}")
    start_epoch, _ = load_ckpt(cfg.LAST_CKPT, model, optimizer, scheduler)
    start_epoch   += 1

print(f"\n{'='*62}")
print(f"  TRAINING  [epochs {start_epoch+1} → {cfg.NUM_EPOCHS}]")
print(f"{'='*62}")

TRAIN_START = time.time()

for epoch in range(start_epoch, cfg.NUM_EPOCHS):
    t0     = time.time()
    cur_lr = optimizer.param_groups[0]["lr"]

    tr = run_epoch(train_loader, phase="train")
    va = run_epoch(dev_loader,   phase="val")
    scheduler.step()

    for k in ["loss","acc","f1","auc"]:
        history[f"train_{k}"].append(tr[k])
        history[f"val_{k}"].append(va[k])
    history["lr"].append(cur_lr)

    dt = time.time() - t0
    print(f"Ep {epoch+1:03d}/{cfg.NUM_EPOCHS}  "
          f"TL={tr['loss']:.4f} TA={tr['acc']:.4f}  "
          f"VL={va['loss']:.4f} VA={va['acc']:.4f}  "
          f"VF1={va['f1']:.4f} VAUC={va['auc']:.4f}  "
          f"lr={cur_lr:.2e}  [{dt:.0f}s]")

    is_best = early_stop.step(va["loss"])
    save_ckpt(cfg.LAST_CKPT, model, optimizer, scheduler,
              epoch, {"train": tr, "val": va})
    if is_best:
        save_ckpt(cfg.BEST_CKPT, model, optimizer, scheduler,
                  epoch, {"train": tr, "val": va})
        print(f"           ✓ Best checkpoint saved (val_loss={early_stop.best:.4f})")

    if early_stop.stop:
        print(f"\nEarly stopping at epoch {epoch+1}.")
        break

TRAIN_END = time.time()
print("\nTraining complete ✓")


# ═══════════════════════════════════════════════════════════════
# CELL 13 ── EVALUATE ON EVAL + DEV SET
# ═══════════════════════════════════════════════════════════════
# %%
print(f"Loading best checkpoint: {cfg.BEST_CKPT}")
ckpt = torch.load(cfg.BEST_CKPT, map_location=DEVICE)
model.load_state_dict(ckpt["state"])
best_epoch = ckpt["epoch"] + 1
print(f"  From epoch {best_epoch}  val_loss={ckpt['metrics']['val']['loss']:.4f}")

print("\nRunning evaluation on eval set …")
eval_m = run_epoch(eval_loader, phase="eval")

print("\nRunning evaluation on dev set …")
dev_m  = run_epoch(dev_loader,  phase="dev")

print(f"\n{'='*54}")
print(f"  FINAL EVAL RESULTS")
print(f"{'='*54}")
print(f"  Accuracy  : {eval_m['acc']*100:.2f}%")
print(f"  F1 (macro): {eval_m['f1']:.4f}")
print(f"  AUC       : {eval_m['auc']:.4f}")
print(f"  Loss      : {eval_m['loss']:.4f}")
print()
print(classification_report(
    eval_m["labels"], eval_m["preds"],
    target_names=cfg.CLASS_NAMES, digits=4
))

pd.DataFrame({
    "true_label": eval_m["labels"],
    "pred_label": eval_m["preds"],
    "fake_prob" : eval_m["probs"],
}).to_csv(os.path.join(cfg.CKPT_DIR, "eval_predictions.csv"), index=False)
print(f"Saved  eval_predictions.csv")


# ═══════════════════════════════════════════════════════════════
# CELL 14 ── SAVE FULL RESULTS + PARAMETERS TO results.txt
# ═══════════════════════════════════════════════════════════════
# %%
def compute_extended_metrics(m, split_name):
    """Compute comprehensive metrics including per-class and overall."""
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
        "EER"         : None,    # computed below
    }

    # EER (Equal Error Rate)
    fpr, tpr, thresholds = roc_curve(labels, probs)
    fnr = 1 - tpr
    eer_idx = np.argmin(np.abs(fpr - fnr))
    metrics["EER"] = float((fpr[eer_idx] + fnr[eer_idx]) / 2)

    return metrics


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


def write_results_txt(path, cfg, model, history,
                      eval_metrics, dev_metrics, best_epoch):
    """Write a comprehensive human-readable results file."""
    now = datetime.datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    lines = []

    B = "═" * 70
    S = "─" * 70

    lines += [
        B,
        "  MARATHI AUDIO DEEPFAKE DETECTION — CNN BASELINE",
        f"  Generated : {now}",
        B, "",
    ]

    # ── 1. Training Configuration ─────────────────────────────
    lines += [
        "┌─ 1. TRAINING CONFIGURATION " + "─"*42,
        f"│  Model            : CNNBaseline (3×ConvBlock + FC head)",
        f"│  Input shape      : [B, 1, {cfg.IN_CHANNELS}, {cfg.MAX_LENGTH}]",
        f"│  Features         : LFCC({cfg.N_LFCC}) + STFT-Mel({cfg.N_MELS}) + Delta",
        f"│  Sample rate      : {cfg.SAMPLE_RATE} Hz",
        f"│  Clip duration    : 4 s  ({cfg.SAMPLE_RATE*4:,} samples)",
        f"│  N_FFT            : {cfg.N_FFT}",
        f"│  Hop length       : {cfg.HOP_LENGTH}",
        f"│  CNN channels     : {cfg.CNN_CH}",
        f"│  Dropout (FC)     : {cfg.DROPOUT}",
        f"│  Dropout (Conv)   : {cfg.CNN_DROPOUT}",
        f"│  Batch size       : {cfg.BATCH_SIZE}  (accum {cfg.ACCUM_STEPS}x → eff. {cfg.BATCH_SIZE*cfg.ACCUM_STEPS})",
        f"│  Epochs           : {cfg.NUM_EPOCHS}",
        f"│  LR               : {cfg.LR}",
        f"│  Weight decay     : {cfg.WEIGHT_DECAY}",
        f"│  Warmup epochs    : {cfg.WARMUP_EPOCHS}",
        f"│  Early stop pat.  : {cfg.PATIENCE}  (min_delta={cfg.MIN_DELTA})",
        f"│  Seed             : {SEED}",
        f"│  Device           : {DEVICE}",
        "└" + "─"*69, "",
    ]

    # ── 2. Dataset Statistics ─────────────────────────────────
    lines += ["┌─ 2. DATASET STATISTICS " + "─"*46]
    for split, records in [("Train", train_records),
                            ("Dev",   dev_records),
                            ("Eval",  eval_records)]:
        real_n = sum(1 for _, l in records if l == 0)
        fake_n = sum(1 for _, l in records if l == 1)
        ratio  = fake_n / (real_n + 1e-9)
        lines.append(f"│  {split:5s} :  total={len(records):6,}  "
                     f"real={real_n:6,}  fake={fake_n:6,}  "
                     f"fake/real={ratio:.2f}")
    lines += ["└" + "─"*69, ""]

    # ── 3. Model Parameter Count ──────────────────────────────
    param_rows = count_model_parameters(model)
    total_p = sum(r["params"] for r in param_rows)
    train_p = sum(r["params"] for r in param_rows if r["trainable"])
    lines += [
        "┌─ 3. MODEL PARAMETERS " + "─"*48,
        f"│  Total parameters     : {total_p:>12,}",
        f"│  Trainable parameters : {train_p:>12,}",
        f"│  Non-trainable        : {total_p-train_p:>12,}",
        f"│  Model size (FP32)    : {total_p*4/1e6:>10.2f} MB",
        "│",
        f"│  {'Layer':<45} {'Shape':<25} {'Params':>9}",
        "│  " + "─"*67,
    ]
    for row in param_rows:
        lines.append(f"│  {row['layer']:<45} {row['shape']:<25} {row['params']:>9,}")
    lines += ["└" + "─"*69, ""]

    # ── 4. Training History (epoch table) ─────────────────────
    n_ep = len(history["train_loss"])
    best_val_ep = int(np.argmin(history["val_loss"])) + 1
    lines += [
        "┌─ 4. TRAINING HISTORY " + "─"*48,
        f"│  Epochs trained  : {n_ep}  (best val_loss at epoch {best_val_ep})",
        f"│  Training time   : {(TRAIN_END - TRAIN_START)/60:.1f} min",
        "│",
        f"│  {'Ep':>4}  {'T-Loss':>8}  {'T-Acc':>7}  {'T-F1':>7}  "
        f"{'V-Loss':>8}  {'V-Acc':>7}  {'V-F1':>7}  {'V-AUC':>7}  {'LR':>10}",
        "│  " + "─"*80,
    ]
    for i in range(n_ep):
        marker = " ◀ best" if (i + 1) == best_val_ep else ""
        lines.append(
            f"│  {i+1:4d}  "
            f"{history['train_loss'][i]:8.4f}  "
            f"{history['train_acc'][i]:7.4f}  "
            f"{history['train_f1'][i]:7.4f}  "
            f"{history['val_loss'][i]:8.4f}  "
            f"{history['val_acc'][i]:7.4f}  "
            f"{history['val_f1'][i]:7.4f}  "
            f"{history['val_auc'][i]:7.4f}  "
            f"{history['lr'][i]:10.2e}"
            f"{marker}"
        )
    lines += ["└" + "─"*69, ""]

    # ── 5. Confusion Matrices ─────────────────────────────────
    for m, split_name in [(eval_metrics, "EVAL"), (dev_metrics, "DEV")]:
        cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
        cm_pct = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9) * 100
        lines += [
            f"┌─ 5. CONFUSION MATRIX — {split_name} SET " + "─"*(46-len(split_name)),
            "│",
            "│              Predicted",
            "│              Real (0)    Fake (1)",
            f"│  True Real  │  {cm[0,0]:6d}    │  {cm[0,1]:6d}    │"
            f"  ({cm_pct[0,0]:.1f}% / {cm_pct[0,1]:.1f}%)",
            f"│  True Fake  │  {cm[1,0]:6d}    │  {cm[1,1]:6d}    │"
            f"  ({cm_pct[1,0]:.1f}% / {cm_pct[1,1]:.1f}%)",
            "│",
            f"│  TP={m['TP']}  TN={m['TN']}  FP={m['FP']}  FN={m['FN']}",
            "└" + "─"*69, "",
        ]

    # ── 6. Comprehensive Metrics ──────────────────────────────
    lines += ["┌─ 6. COMPREHENSIVE METRICS " + "─"*43]
    header = f"│  {'Metric':<28} {'Eval':>10}  {'Dev':>10}"
    lines += [header, "│  " + "─"*50]

    metric_pairs = [
        ("Accuracy",           "accuracy"),
        ("F1 (macro)",         "f1_macro"),
        ("F1 (weighted)",      "f1_weighted"),
        ("F1 — Real class",    "f1_real"),
        ("F1 — Fake class",    "f1_fake"),
        ("Precision — Real",   "precision_real"),
        ("Precision — Fake",   "precision_fake"),
        ("Recall — Real",      "recall_real"),
        ("Recall — Fake",      "recall_fake"),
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
        lines.append(f"│  {label:<28} {ev:>10.4f}  {dv:>10.4f}")

    lines += ["└" + "─"*69, ""]

    # ── 7. Classification Report ──────────────────────────────
    lines += ["┌─ 7. CLASSIFICATION REPORT — EVAL SET " + "─"*32]
    rep = classification_report(
        eval_metrics["labels"] if "labels" in eval_metrics else [],
        eval_metrics["preds"]  if "preds"  in eval_metrics else [],
        target_names=cfg.CLASS_NAMES, digits=4
    )
    for line in rep.split("\n"):
        lines.append("│  " + line)
    lines += ["└" + "─"*69, ""]

    lines += [
        B,
        "  END OF RESULTS",
        B,
    ]

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"  results.txt saved  →  {path}")


# Compute extended metrics
eval_ext = compute_extended_metrics(eval_m, "Eval")
eval_ext["labels"] = eval_m["labels"]
eval_ext["preds"]  = eval_m["preds"]

dev_ext  = compute_extended_metrics(dev_m,  "Dev")
dev_ext["labels"]  = dev_m["labels"]
dev_ext["preds"]   = dev_m["preds"]

write_results_txt(cfg.RESULTS_TXT, cfg, model, history,
                  eval_ext, dev_ext, best_epoch)

# Also copy to Drive for persistence
import shutil
drive_results = os.path.join(cfg.DRIVE_ROOT, "results.txt")
shutil.copy(cfg.RESULTS_TXT, drive_results)
print(f"  Mirrored to Drive  →  {drive_results}")


# ═══════════════════════════════════════════════════════════════
# CELL 15 ── VISUALISATIONS  (11 plots)
# ═══════════════════════════════════════════════════════════════
# %%
sns.set_style("whitegrid")
plt.rcParams.update({
    "figure.dpi"         : 150,
    "font.size"          : 10,
    "axes.titlesize"     : 11,
    "axes.titleweight"   : "bold",
    "axes.spines.top"    : False,
    "axes.spines.right"  : False,
    "savefig.bbox"       : "tight",
    "savefig.pad_inches" : 0.15,
})

PCOLORS = {"train":"#3B8BD4","val":"#E8593C","real":"#3B8BD4","fake":"#E8593C"}
EP_AX   = list(range(1, len(history["train_loss"]) + 1))

def save_fig(fname):
    p = os.path.join(cfg.PLOT_DIR, fname)
    plt.savefig(p); plt.close()
    print(f"  Saved  {fname}")
    return p


# ── Plot 1 — Training curves ─────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
fig.suptitle("CNN Baseline — Training History", fontsize=13)
for ax, tr_k, va_k, title, ylab in zip(
    axes.flat,
    ["train_loss","train_acc","train_f1","train_auc"],
    ["val_loss","val_acc","val_f1","val_auc"],
    ["Loss","Accuracy","Macro F1","ROC-AUC"],
    ["Cross-Entropy","Accuracy","F1","AUC"],
):
    ax.plot(EP_AX, history[tr_k], lw=1.8,
            color=PCOLORS["train"], label="Train")
    ax.plot(EP_AX, history[va_k], lw=1.8,
            color=PCOLORS["val"],   label="Val (dev)")
    # Mark best epoch
    best_ep = int(np.argmin(history["val_loss"]))
    ax.axvline(best_ep+1, color="gray", lw=1, ls=":", alpha=0.8, label=f"Best ep={best_ep+1}")
    ax.set_title(title); ax.set_xlabel("Epoch"); ax.set_ylabel(ylab)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3, ls="--")
plt.tight_layout()
save_fig("01_training_curves.png")


# ── Plot 2 — Learning rate ────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(EP_AX, history["lr"], color="#1D9E75", lw=1.8)
ax.set_title("Learning Rate Schedule"); ax.set_xlabel("Epoch"); ax.set_ylabel("LR")
ax.grid(True, alpha=0.3, ls="--")
plt.tight_layout()
save_fig("02_lr_schedule.png")


# ── Plot 3 & 4 — ENHANCED Confusion Matrices ─────────────────
def plot_enhanced_confusion(m_ext, split_name, filename):
    """
    4-panel enhanced confusion matrix:
      [0] Raw counts heatmap
      [1] Row-normalised % heatmap
      [2] Per-class Precision / Recall / F1 bar chart
      [3] Summary metrics table
    """
    cm = np.array([[m_ext["TN"], m_ext["FP"]],
                   [m_ext["FN"], m_ext["TP"]]])
    cm_pct = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9) * 100

    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(
        f"Enhanced Confusion Matrix — {split_name} Set\n"
        f"Accuracy={m_ext['accuracy']*100:.2f}%  "
        f"F1(macro)={m_ext['f1_macro']:.4f}  "
        f"AUC={m_ext['auc']:.4f}  "
        f"MCC={m_ext['mcc']:.4f}",
        fontsize=13, y=0.98
    )

    gs = gridspec.GridSpec(2, 3, figure=fig,
                           hspace=0.45, wspace=0.38)

    # ── Panel A: Raw count heatmap ────────────────────────────
    ax0 = fig.add_subplot(gs[0, 0])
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
    ax0.set_title("A  Counts (TP / TN / FP / FN)", fontsize=10)
    ax0.set_xlabel("Predicted"); ax0.set_ylabel("True")

    # Colour cells: TP/TN → green tint, FP/FN → red tint
    for (r, c), val in np.ndenumerate(cm):
        color = "#c8f5c8" if r == c else "#ffc8c8"
        ax0.add_patch(plt.Rectangle((c, r), 1, 1,
                      fill=True, color=color, alpha=0.18, zorder=0))

    # ── Panel B: Row-normalised % heatmap ─────────────────────
    ax1 = fig.add_subplot(gs[0, 1])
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
    ax1.set_title("B  Row-Normalised (%)", fontsize=10)
    ax1.set_xlabel("Predicted"); ax1.set_ylabel("True")

    # ── Panel C: Per-class P / R / F1 bar chart ───────────────
    ax2 = fig.add_subplot(gs[0, 2])
    metrics_data = {
        "Precision": [m_ext["precision_real"], m_ext["precision_fake"]],
        "Recall"   : [m_ext["recall_real"],    m_ext["recall_fake"]],
        "F1-Score" : [m_ext["f1_real"],         m_ext["f1_fake"]],
    }
    x   = np.arange(2)
    w   = 0.25
    bar_colors = ["#3B8BD4","#E8593C","#1D9E75"]
    for i, (mname, vals) in enumerate(metrics_data.items()):
        bars = ax2.bar(x + i*w, vals, w, label=mname,
                       color=bar_colors[i], alpha=0.85, edgecolor="white")
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 0.01,
                     f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    ax2.set_xticks(x + w); ax2.set_xticklabels(cfg.CLASS_NAMES, fontsize=9)
    ax2.set_ylim(0, 1.18); ax2.set_ylabel("Score")
    ax2.set_title("C  Per-Class Precision / Recall / F1", fontsize=10)
    ax2.legend(fontsize=8); ax2.grid(True, axis="y", alpha=0.3, ls="--")

    # ── Panel D: ROC curve ────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    fpr, tpr, _ = roc_curve(m_ext["labels"], m_ext["probs"] if "probs" in m_ext else [])
    # patch: recompute from stored preds/labels
    _probs = eval_m["probs"] if split_name == "Eval" else dev_m["probs"]
    fpr, tpr, _ = roc_curve(m_ext["labels"], _probs)
    fnr = 1 - tpr
    eer_idx = np.argmin(np.abs(fpr - fnr))
    ax3.plot(fpr, tpr, lw=2.2, color="#3B8BD4",
             label=f"AUC={m_ext['auc']:.4f}")
    ax3.scatter([fpr[eer_idx]], [tpr[eer_idx]], s=80, color="red",
                zorder=5, label=f"EER={m_ext['EER']:.4f}")
    ax3.plot([0,1],[0,1], "--", color="gray", lw=1)
    ax3.set_title("D  ROC Curve"); ax3.set_xlabel("FPR"); ax3.set_ylabel("TPR")
    ax3.set_xlim([0,1]); ax3.set_ylim([0,1.02])
    ax3.legend(fontsize=9); ax3.grid(True, alpha=0.3, ls="--")

    # ── Panel E: Score distribution ───────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    lbls  = np.array(m_ext["labels"])
    _probs_arr = np.array(_probs)
    for cls_i, cls_name, color in [
        (0, "Real", PCOLORS["real"]),
        (1, "Fake", PCOLORS["fake"]),
    ]:
        ax4.hist(_probs_arr[lbls == cls_i], bins=40, alpha=0.65,
                 label=cls_name, color=color,
                 edgecolor="none", density=True)
    ax4.axvline(0.5, color="black", lw=1.2, ls="--", label="θ=0.5")
    ax4.set_title("E  Fake-Score Distribution P(fake)")
    ax4.set_xlabel("P(fake)"); ax4.set_ylabel("Density")
    ax4.legend(fontsize=9); ax4.grid(True, alpha=0.3, ls="--")

    # ── Panel F: Summary metrics table ────────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.axis("off")
    table_data = [
        ["Metric", "Value"],
        ["Accuracy",    f"{m_ext['accuracy']*100:.2f}%"],
        ["F1 macro",    f"{m_ext['f1_macro']:.4f}"],
        ["F1 weighted", f"{m_ext['f1_weighted']:.4f}"],
        ["AUC-ROC",     f"{m_ext['auc']:.4f}"],
        ["MCC",         f"{m_ext['mcc']:.4f}"],
        ["Sensitivity", f"{m_ext['sensitivity']:.4f}"],
        ["Specificity", f"{m_ext['specificity']:.4f}"],
        ["EER",         f"{m_ext['EER']:.4f}"],
        ["TP",          f"{m_ext['TP']:,}"],
        ["TN",          f"{m_ext['TN']:,}"],
        ["FP",          f"{m_ext['FP']:,}"],
        ["FN",          f"{m_ext['FN']:,}"],
        ["Loss",        f"{m_ext['loss']:.4f}"],
    ]
    tbl = ax5.table(
        cellText  = table_data[1:],
        colLabels = table_data[0],
        cellLoc   = "center",
        loc       = "center",
        bbox      = [0, 0, 1, 1],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2C3E50")
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#EBF5FB")
        cell.set_edgecolor("#CCCCCC")
    ax5.set_title("F  Summary Metrics", fontsize=10, pad=4)

    save_fig(filename)


plot_enhanced_confusion(eval_ext, "Eval", "03_enhanced_confusion_eval.png")
eval_ext["probs"] = eval_m["probs"]   # attach for dev plot
dev_ext["probs"]  = dev_m["probs"]
plot_enhanced_confusion(dev_ext,  "Dev",  "04_enhanced_confusion_dev.png")


# ── Plot 5 — ROC overlay ─────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 6))
for m_ext, label, color in [
    (eval_ext, "Eval", "#3B8BD4"),
    (dev_ext,  "Dev",  "#E8593C"),
]:
    fpr, tpr, _ = roc_curve(m_ext["labels"],
                             eval_m["probs"] if label=="Eval" else dev_m["probs"])
    ax.plot(fpr, tpr, lw=2, color=color,
            label=f"{label}  AUC={m_ext['auc']:.4f}")

ax.plot([0,1],[0,1], "--", color="gray", lw=1, label="Random")
ax.set_title("ROC Curve — Eval vs Dev")
ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
ax.set_xlim([0,1]); ax.set_ylim([0,1.02])
ax.legend(fontsize=10); ax.grid(True, alpha=0.3, ls="--")
plt.tight_layout()
save_fig("05_roc_overlay.png")


# ── Plot 6 — Score distribution ──────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("Fake-Score Distribution  P(fake)", fontsize=12)
for ax, m, split in [(axes[0], dev_m, "Dev"), (axes[1], eval_m, "Eval")]:
    lbls  = np.array(m["labels"])
    probs = np.array(m["probs"])
    for cls_i, cls_name, color in [
        (0, "Real (bonafide)", PCOLORS["real"]),
        (1, "Fake (spoof)",    PCOLORS["fake"]),
    ]:
        ax.hist(probs[lbls == cls_i], bins=40, alpha=0.65,
                label=cls_name, color=color, edgecolor="none", density=True)
    ax.axvline(0.5, color="black", lw=1.2, ls="--", label="θ=0.5")
    ax.set_title(f"{split} Set"); ax.set_xlabel("P(fake)"); ax.set_ylabel("Density")
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3, ls="--")
plt.tight_layout()
save_fig("06_score_distribution.png")


# ── Plot 7 & 8 — Per-class P/R/F1 ────────────────────────────
def plot_per_class(m, title, filename):
    rep  = classification_report(
        m["labels"], m["preds"],
        output_dict=True, target_names=cfg.CLASS_NAMES, zero_division=0
    )
    mets   = ["precision", "recall", "f1-score"]
    x      = np.arange(len(cfg.CLASS_NAMES))
    w      = 0.25
    colors = ["#3B8BD4", "#E8593C", "#1D9E75"]
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (met, col) in enumerate(zip(mets, colors)):
        vals = [rep[c][met] for c in cfg.CLASS_NAMES]
        bars = ax.bar(x + i*w, vals, w, label=met.capitalize(),
                      color=col, alpha=0.85, edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.01,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x + w); ax.set_xticklabels(cfg.CLASS_NAMES, fontsize=10)
    ax.set_ylim(0, 1.15); ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend(fontsize=9); ax.grid(True, axis="y", alpha=0.3, ls="--")
    plt.tight_layout()
    save_fig(filename)

plot_per_class(eval_m, "Per-class Metrics — Eval Set", "07_per_class_eval.png")
plot_per_class(dev_m,  "Per-class Metrics — Dev Set",  "08_per_class_dev.png")


# ── Plot 9 — Feature map ──────────────────────────────────────
try:
    _idx  = random.randint(0, len(eval_records) - 1)
    _path, _lbl = eval_records[_idx]
    _wav, _sr   = torchaudio.load(_path)
    if _wav.shape[0] > 1: _wav = _wav.mean(0, keepdim=True)
    if _sr != cfg.SAMPLE_RATE:
        _wav = AF.resample(_wav, _sr, cfg.SAMPLE_RATE)
    _t = cfg.SAMPLE_RATE * 4
    if _wav.shape[-1] < _t:
        _wav = _wav.repeat(1, math.ceil(_t / _wav.shape[-1]))
    _wav  = _wav[:, :_t]
    _fe   = FeatureExtractor(cfg)
    _feat = _fe(_wav).numpy()
    cls_str = cfg.CLASS_NAMES[_lbl]

    fig, axes = plt.subplots(3, 1, figsize=(13, 9))
    fig.suptitle(f"Feature Map — sample label: {cls_str}", fontsize=12)
    for ax, (s, e, title) in zip(
        axes,
        [(0,  60,  "LFCC  (ch 0–59)"),
         (60, 120,  "STFT-Mel  (ch 60–119)"),
         (120,240,  "Δ Delta  (ch 120–239)")]
    ):
        im = ax.imshow(_feat[s:e], aspect="auto", origin="lower",
                       cmap="magma", interpolation="nearest")
        ax.set_title(title); ax.set_xlabel("Time frames"); ax.set_ylabel("Feature dim")
        plt.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    plt.tight_layout()
    save_fig("09_feature_map.png")
except Exception as e:
    print(f"  Feature map skipped: {e}")


# ── Plot 10 — Class balance ───────────────────────────────────
splits     = ["Train","Dev","Eval"]
real_counts= [sum(1 for _,l in r if l==0)
              for r in [train_records, dev_records, eval_records]]
fake_counts= [sum(1 for _,l in r if l==1)
              for r in [train_records, dev_records, eval_records]]
x  = np.arange(len(splits)); w = 0.35
fig, ax = plt.subplots(figsize=(7, 4))
b1 = ax.bar(x - w/2, real_counts, w, label="Real",
            color=PCOLORS["real"], alpha=0.85, edgecolor="white")
b2 = ax.bar(x + w/2, fake_counts, w, label="Fake",
            color=PCOLORS["fake"], alpha=0.85, edgecolor="white")
for bar in list(b1) + list(b2):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + max(real_counts+fake_counts)*0.01,
            f"{int(bar.get_height()):,}",
            ha="center", va="bottom", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(splits, fontsize=11)
ax.set_ylabel("Number of files"); ax.set_title("Class Balance per Split")
ax.legend(fontsize=10); ax.grid(True, axis="y", alpha=0.3, ls="--")
plt.tight_layout()
save_fig("10_class_balance.png")


# ── Plot 11 — Metrics dashboard (Eval vs Dev radar-style) ────
fig, ax = plt.subplots(figsize=(9, 5))
metric_names = ["Accuracy","F1 macro","F1 fake","AUC","Sensitivity","Specificity","1-EER"]
eval_vals = [
    eval_ext["accuracy"], eval_ext["f1_macro"], eval_ext["f1_fake"],
    eval_ext["auc"], eval_ext["sensitivity"], eval_ext["specificity"],
    1 - eval_ext["EER"],
]
dev_vals = [
    dev_ext["accuracy"], dev_ext["f1_macro"], dev_ext["f1_fake"],
    dev_ext["auc"], dev_ext["sensitivity"], dev_ext["specificity"],
    1 - dev_ext["EER"],
]
x = np.arange(len(metric_names))
w = 0.35
b1 = ax.bar(x - w/2, eval_vals, w, color="#3B8BD4", alpha=0.85,
            label="Eval", edgecolor="white")
b2 = ax.bar(x + w/2, dev_vals,  w, color="#E8593C", alpha=0.85,
            label="Dev",  edgecolor="white")
for bar in list(b1) + list(b2):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.005,
            f"{bar.get_height():.3f}",
            ha="center", va="bottom", fontsize=7.5, rotation=45)
ax.set_xticks(x); ax.set_xticklabels(metric_names, fontsize=9)
ax.set_ylim(0, 1.22); ax.set_ylabel("Score")
ax.set_title("Key Metrics Dashboard — Eval vs Dev")
ax.legend(fontsize=10); ax.grid(True, axis="y", alpha=0.3, ls="--")
plt.tight_layout()
save_fig("11_metrics_dashboard.png")


# ── Copy all plots to Drive ───────────────────────────────────
drive_plot_dir = os.path.join(cfg.DRIVE_ROOT, "plots")
os.makedirs(drive_plot_dir, exist_ok=True)
for f in os.listdir(cfg.PLOT_DIR):
    if f.endswith(".png"):
        shutil.copy(os.path.join(cfg.PLOT_DIR, f),
                    os.path.join(drive_plot_dir, f))
print(f"\nAll plots mirrored to Drive → {drive_plot_dir}")


# ── Final summary ─────────────────────────────────────────────
print(f"\n{'='*62}")
print(f"  ALL OUTPUTS")
print(f"{'='*62}")
print(f"  Checkpoints : {cfg.CKPT_DIR}")
print(f"  results.txt : {drive_results}")
print(f"  Plots       : {drive_plot_dir}")
print(f"\n  EVAL   acc={eval_ext['accuracy']*100:.2f}%  "
      f"f1={eval_ext['f1_macro']:.4f}  "
      f"auc={eval_ext['auc']:.4f}  "
      f"mcc={eval_ext['mcc']:.4f}  "
      f"eer={eval_ext['EER']:.4f}")
print(f"  DEV    acc={dev_ext['accuracy']*100:.2f}%  "
      f"f1={dev_ext['f1_macro']:.4f}  "
      f"auc={dev_ext['auc']:.4f}  "
      f"mcc={dev_ext['mcc']:.4f}  "
      f"eer={dev_ext['EER']:.4f}")
print(f"{'='*62}")