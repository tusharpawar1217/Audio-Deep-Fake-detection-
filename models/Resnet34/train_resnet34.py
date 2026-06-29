#!/usr/bin/env python3
"""
ResNet34 Audio Deepfake Detection Training Script
Converts mel spectrograms to images and trains a ResNet34 classifier
"""

import os
import sys
import json
import time
import math
import random
import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as tvm

try:
    import librosa
    from tqdm.auto import tqdm
    from sklearn.metrics import (
        roc_curve, roc_auc_score, accuracy_score,
        confusion_matrix, classification_report
    )
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install with: pip install librosa soundfile seaborn scikit-learn tqdm")
    sys.exit(1)


# ============================================================================
# Configuration
# ============================================================================
def get_config():
    """Default configuration"""
    return dict(
        model_name='resnet34',
        pretrained=True,
        num_classes=2,
        sample_rate=16000,
        n_mels=128,
        n_fft=512,
        hop_length=160,
        win_length=400,
        max_duration=4.0,
        img_size=224,
        epochs=40,
        batch_size=32,
        lr=1e-3,
        weight_decay=1e-4,
        warmup_epochs=2,
        grad_clip=5.0,
        label_smoothing=0.05,
        mixup_alpha=0.2,
        save_every=5,
        save_best=True,
        seed=42,
        num_workers=0,
        use_amp=True,
    )


# ============================================================================
# Dataset
# ============================================================================
AUDIO_EXT = {'.wav', '.flac', '.mp3', '.ogg', '.m4a'}


class AudioDeepfakeDataset(Dataset):
    """
    Loads audio from split/{real,fake}/ folders.
    Returns log-mel spectrogram as 3-channel image (3, n_mels, img_size)
    Label: 0=real  1=fake
    """
    def __init__(self, root, cfg, augment=False):
        self.cfg = cfg
        self.augment = augment
        self.sr = cfg['sample_rate']
        self.max_len = int(cfg['max_duration'] * cfg['sample_rate'])
        self.img_h = cfg['n_mels']
        self.img_w = cfg['img_size']
        self.samples: List[Tuple[str, int]] = []
        
        for label, sub in [(0, 'real'), (1, 'fake')]:
            folder = Path(root) / sub
            if not folder.exists():
                print(f'  WARNING: {folder} not found')
                continue
            for f in folder.rglob('*'):
                if f.suffix.lower() in AUDIO_EXT:
                    self.samples.append((str(f), label))
        
        random.shuffle(self.samples)
        nr = sum(l == 0 for _, l in self.samples)
        nf = sum(l == 1 for _, l in self.samples)
        print(f'  [{Path(root).name}] {len(self.samples)} files ({nr} real / {nf} fake)')

    def _load(self, path):
        wav, _ = librosa.load(path, sr=self.sr, mono=True)
        if len(wav) < self.max_len:
            wav = np.pad(wav, (0, self.max_len - len(wav)))
        else:
            start = random.randint(0, len(wav) - self.max_len) if self.augment \
                    else (len(wav) - self.max_len) // 2
            wav = wav[start:start + self.max_len]
        return wav

    def _aug_wav(self, wav):
        if random.random() < 0.4:
            snr = random.uniform(15, 35)
            sp = np.mean(wav ** 2) + 1e-9
            wav = wav + np.random.randn(len(wav)) * np.sqrt(sp / (10 ** (snr / 10)))
        if random.random() < 0.3:
            wav = np.roll(wav, random.randint(0, self.sr // 4))
        if random.random() < 0.3:
            wav = wav * random.uniform(0.7, 1.3)
        return wav.astype(np.float32)

    def _mel(self, wav):
        mel = librosa.feature.melspectrogram(
            y=wav, sr=self.sr,
            n_fft=self.cfg['n_fft'], hop_length=self.cfg['hop_length'],
            win_length=self.cfg['win_length'], n_mels=self.cfg['n_mels'],
            fmin=20, fmax=7600)
        lm = librosa.power_to_db(mel, ref=np.max)
        lm = np.array([np.interp(np.linspace(0, lm.shape[1] - 1, self.img_w),
                                  np.arange(lm.shape[1]), row) for row in lm],
                      dtype=np.float32)
        mn, mx = lm.min(), lm.max()
        return (lm - mn) / (mx - mn + 1e-9)

    def _spec_aug(self, mel):
        for _ in range(2):
            f = random.randint(0, 20)
            f0 = random.randint(0, self.img_h - f)
            mel[f0:f0 + f, :] = 0
        for _ in range(2):
            t = random.randint(0, 30)
            t0 = random.randint(0, self.img_w - t)
            mel[:, t0:t0 + t] = 0
        return mel

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        wav = self._load(path)
        if self.augment:
            wav = self._aug_wav(wav)
        mel = self._mel(wav)
        if self.augment:
            mel = self._spec_aug(mel)
        img = np.stack([mel, mel, mel], axis=0)
        return torch.tensor(img), torch.tensor(label, dtype=torch.long)


# ============================================================================
# Model
# ============================================================================
class ResNetDeepfake(nn.Module):
    """ResNet backbone for binary deepfake detection"""
    def __init__(self, arch='resnet34', pretrained=True, num_classes=2, dropout=0.3):
        super().__init__()
        W = {
            'resnet18': tvm.ResNet18_Weights.IMAGENET1K_V1,
            'resnet34': tvm.ResNet34_Weights.IMAGENET1K_V1,
            'resnet50': tvm.ResNet50_Weights.IMAGENET1K_V2
        }
        backbone = getattr(tvm, arch)(weights=W.get(arch) if pretrained else None)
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
        print(f'  Architecture : {arch}')
        print(f'  Pretrained   : {pretrained}')
        print(f'  Embed dim    : {in_feat}')
        print(f'  Params       : {sum(p.numel() for p in self.parameters()):,}')

    def forward(self, x):
        emb = self.backbone(x)
        return {'logits': self.head(emb), 'embedding': emb}


# ============================================================================
# Loss & Metrics
# ============================================================================
def compute_eer(labels, scores):
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    return float((fpr[idx] + fnr[idx]) / 2 * 100), float(thresholds[idx])


def compute_tdcf(labels, scores, p=0.05, cm=1.0, cfa=10.0):
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    cost = cm * p * fnr + cfa * (1 - p) * fpr
    norm = min(cm * p, cfa * (1 - p))
    return float(np.min(cost) / norm)


class LabelSmoothCE(nn.Module):
    def __init__(self, smoothing=0.05, weight=None):
        super().__init__()
        self.s = smoothing
        self.w = weight

    def forward(self, logits, targets):
        lp = F.log_softmax(logits, dim=-1)
        n = logits.size(-1)
        td = torch.full_like(lp, self.s / (n - 1))
        td.scatter_(1, targets.unsqueeze(1), 1.0 - self.s)
        loss = -(td * lp).sum(dim=-1)
        if self.w is not None:
            loss = loss * self.w[targets]
        return loss.mean()


# ============================================================================
# Training Functions
# ============================================================================
def mixup(x, y, alpha=0.2):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


def train_epoch(model, loader, criterion, optimizer, scheduler, scaler, config, device, epoch):
    model.train()
    total_loss, all_lbl, all_scr = 0.0, [], []
    pbar = tqdm(loader, desc=f'Epoch {epoch:03d} [Train]', leave=False)
    
    for imgs, labels in pbar:
        imgs, labels = imgs.to(device), labels.to(device)
        imgs, ya, yb, lam = mixup(imgs, labels, config['mixup_alpha'])
        optimizer.zero_grad()
        
        with torch.amp.autocast('cuda', enabled=config['use_amp']):
            out = model(imgs)
            loss = lam * criterion(out['logits'], ya) + (1 - lam) * criterion(out['logits'], yb)
        
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'])
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        
        total_loss += loss.item()
        probs = F.softmax(out['logits'].detach(), dim=-1)[:, 1]
        all_lbl.extend(labels.cpu().numpy())
        all_scr.extend(probs.cpu().numpy())
        pbar.set_postfix(loss=f'{loss.item():.4f}', lr=f'{scheduler.get_last_lr()[0]:.2e}')
    
    avg_loss = total_loss / len(loader)
    acc = accuracy_score(all_lbl, (np.array(all_scr) > 0.5).astype(int)) * 100
    eer, _ = compute_eer(np.array(all_lbl), np.array(all_scr))
    return avg_loss, acc, eer


@torch.no_grad()
def eval_epoch(model, loader, criterion, config, device, desc='Dev'):
    model.eval()
    total_loss, all_lbl, all_scr, all_pred = 0.0, [], [], []
    
    for imgs, labels in tqdm(loader, desc=f'        [{desc}]', leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        
        with torch.amp.autocast('cuda', enabled=config['use_amp']):
            out = model(imgs)
            loss = criterion(out['logits'], labels)
        
        total_loss += loss.item()
        probs = F.softmax(out['logits'], dim=-1)[:, 1]
        preds = out['logits'].argmax(dim=-1)
        all_lbl.extend(labels.cpu().numpy())
        all_scr.extend(probs.cpu().numpy())
        all_pred.extend(preds.cpu().numpy())
    
    L, S, P = np.array(all_lbl), np.array(all_scr), np.array(all_pred)
    avg_loss = total_loss / len(loader)
    acc = accuracy_score(L, P) * 100
    eer, thr = compute_eer(L, S)
    auc = roc_auc_score(L, S) * 100
    tdcf = compute_tdcf(L, S)
    return avg_loss, acc, eer, auc, tdcf, L, S, P


# ============================================================================
# Checkpoint Management
# ============================================================================
def save_checkpoint(model, optimizer, scheduler, scaler, epoch, config, output_dir, tag='last', extra=None):
    ckpt_dir = os.path.join(output_dir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    path = os.path.join(ckpt_dir, f'ckpt_{tag}.pth')
    
    payload = {
        'epoch': epoch,
        'model_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'scheduler_state': scheduler.state_dict(),
        'scaler_state': scaler.state_dict(),
        'config': config
    }
    
    if extra:
        payload.update(extra)
    
    torch.save(payload, path)
    print(f'  Saved checkpoint → {path}')
    return path


def save_history(history, output_dir):
    with open(os.path.join(output_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)


def save_final_results(history, eval_results, output_dir):
    """Save final evaluation results"""
    results = {
        'training_history': history,
        'final_evaluation': {
            'loss': float(eval_results[0]),
            'accuracy': float(eval_results[1]),
            'eer': float(eval_results[2]),
            'auc': float(eval_results[3]),
            'tdcf': float(eval_results[4]),
        }
    }
    
    with open(os.path.join(output_dir, 'final_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    # Save classification report
    L, S, P = eval_results[5], eval_results[6], eval_results[7]
    report = classification_report(L, P, target_names=['real', 'fake'])
    with open(os.path.join(output_dir, 'classification_report.txt'), 'w') as f:
        f.write(report)
    
    # Save confusion matrix
    cm = confusion_matrix(L, P)
    np.savetxt(os.path.join(output_dir, 'confusion_matrix.txt'), cm, fmt='%d')
    
    print(f'\n{"="*75}')
    print('FINAL EVALUATION RESULTS')
    print(f'{"="*75}')
    print(f'Accuracy: {eval_results[1]:.2f}%')
    print(f'EER:      {eval_results[2]:.2f}%')
    print(f'AUC:      {eval_results[3]:.2f}%')
    print(f'TDCF:     {eval_results[4]:.4f}')
    print(f'\nClassification Report:')
    print(report)
    print(f'Confusion Matrix:')
    print(cm)
    print(f'{"="*75}\n')


# ============================================================================
# Main Training Loop
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description='Train ResNet34 for Audio Deepfake Detection')
    parser.add_argument('--dataset', type=str, required=True,
                        help='Path to dataset root (contains train/dev/eval folders)')
    parser.add_argument('--output', type=str, default='./outputs',
                        help='Output directory for checkpoints and results')
    parser.add_argument('--epochs', type=int, default=10,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    
    args = parser.parse_args()
    
    # Setup
    CONFIG = get_config()
    CONFIG['epochs'] = args.epochs
    CONFIG['batch_size'] = args.batch_size
    CONFIG['lr'] = args.lr
    
    random.seed(CONFIG['seed'])
    np.random.seed(CONFIG['seed'])
    torch.manual_seed(CONFIG['seed'])
    torch.cuda.manual_seed_all(CONFIG['seed'])
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'\n✅ Device: {device}')
    if device.type == 'cuda':
        print(f'   GPU: {torch.cuda.get_device_name(0)}')
        print(f'   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
    
    # Dataset paths
    DATASET_ROOT = args.dataset
    OUTPUT_DIR = args.output
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    TRAIN_DIR = os.path.join(DATASET_ROOT, 'train')
    DEV_DIR = os.path.join(DATASET_ROOT, 'dev')
    EVAL_DIR = os.path.join(DATASET_ROOT, 'eval')
    
    # Validate dataset
    print('\nChecking Dataset Paths...')
    for split, d in [('train', TRAIN_DIR), ('dev', DEV_DIR), ('eval', EVAL_DIR)]:
        if os.path.exists(d):
            real_path = os.path.join(d, 'real')
            fake_path = os.path.join(d, 'fake')
            real_count = len(os.listdir(real_path)) if os.path.exists(real_path) else 0
            fake_count = len(os.listdir(fake_path)) if os.path.exists(fake_path) else 0
            print(f'  ✅ {split:6s}: Found {real_count} real and {fake_count} fake files.')
        else:
            print(f'  ❌ {split:6s}: NOT FOUND at {d}')
            sys.exit(1)
    
    # Build datasets
    print('\nBuilding datasets...')
    train_ds = AudioDeepfakeDataset(TRAIN_DIR, CONFIG, augment=True)
    dev_ds = AudioDeepfakeDataset(DEV_DIR, CONFIG, augment=False)
    eval_ds = AudioDeepfakeDataset(EVAL_DIR, CONFIG, augment=False)
    
    train_loader = DataLoader(train_ds, batch_size=CONFIG['batch_size'], shuffle=True,
                              num_workers=CONFIG['num_workers'], pin_memory=True, drop_last=True)
    dev_loader = DataLoader(dev_ds, batch_size=CONFIG['batch_size'], shuffle=False,
                            num_workers=CONFIG['num_workers'], pin_memory=True)
    eval_loader = DataLoader(eval_ds, batch_size=CONFIG['batch_size'], shuffle=False,
                             num_workers=CONFIG['num_workers'], pin_memory=True)
    
    # Build model
    print('\nBuilding model...')
    model = ResNetDeepfake(
        arch=CONFIG['model_name'],
        pretrained=CONFIG['pretrained'],
        num_classes=CONFIG['num_classes'],
    ).to(device)
    
    # Loss & optimizer
    counts = np.bincount([l for _, l in train_ds.samples])
    cw = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32).to(device)
    print(f'\nClass weights: real={cw[0]:.3f}  fake={cw[1]:.3f}')
    
    criterion = LabelSmoothCE(smoothing=CONFIG['label_smoothing'], weight=cw)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['lr'], weight_decay=CONFIG['weight_decay'])
    
    def lr_lambda(step):
        wu = CONFIG['warmup_epochs'] * len(train_loader)
        tot = CONFIG['epochs'] * len(train_loader)
        if step < wu:
            return step / max(wu, 1)
        p = (step - wu) / max(tot - wu, 1)
        return 0.5 * (1 + math.cos(math.pi * p))
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler('cuda', enabled=CONFIG['use_amp'])
    
    # Training history
    history = {
        'train_loss': [], 'train_acc': [], 'train_eer': [],
        'dev_loss': [], 'dev_acc': [], 'dev_eer': [], 'dev_auc': [],
    }
    best_eer_val = float('inf')
    start_epoch = 1
    
    # Training loop
    print(f'\nTraining {CONFIG["epochs"]} epochs on {device}\n')
    print(f'{"Ep":>4} {"T-Loss":>8} {"T-Acc%":>7} {"T-EER%":>7}  '
          f'{"D-Loss":>8} {"D-Acc%":>7} {"D-EER%":>7} {"D-AUC%":>7} {"Flag":>10}')
    print('─' * 75)
    
    for epoch in range(start_epoch, CONFIG['epochs'] + 1):
        t0 = time.time()
        tL, tA, tE = train_epoch(model, train_loader, criterion, optimizer, scheduler, scaler, CONFIG, device, epoch)
        dL, dA, dE, dAUC, dDCF, _, _, _ = eval_epoch(model, dev_loader, criterion, CONFIG, device, 'Dev')
        
        history['train_loss'].append(tL)
        history['train_acc'].append(tA)
        history['train_eer'].append(tE)
        history['dev_loss'].append(dL)
        history['dev_acc'].append(dA)
        history['dev_eer'].append(dE)
        history['dev_auc'].append(dAUC)
        save_history(history, OUTPUT_DIR)
        
        flag = ''
        if CONFIG['save_best'] and dE < best_eer_val:
            best_eer_val = dE
            save_checkpoint(model, optimizer, scheduler, scaler, epoch, CONFIG, OUTPUT_DIR,
                            tag='best', extra={'val_eer': dE, 'val_auc': dAUC})
            flag = 'BEST'
        if epoch % CONFIG['save_every'] == 0:
            save_checkpoint(model, optimizer, scheduler, scaler, epoch, CONFIG, OUTPUT_DIR, tag=f'ep{epoch:03d}')
            if not flag:
                flag = 'saved'
        
        elapsed = time.time() - t0
        print(f'{epoch:>4d} {tL:>8.4f} {tA:>6.2f}% {tE:>6.2f}%  '
              f'{dL:>8.4f} {dA:>6.2f}% {dE:>6.2f}% {dAUC:>6.2f}% {flag:>10}  ({elapsed:.0f}s)')
    
    save_checkpoint(model, optimizer, scheduler, scaler, CONFIG['epochs'], CONFIG, OUTPUT_DIR, tag='last')
    print(f'\nTraining complete! Best Dev EER = {best_eer_val:.2f}%')
    
    # Final evaluation
    print('\nRunning final evaluation on test set...')
    eval_results = eval_epoch(model, eval_loader, criterion, CONFIG, device, 'Eval')
    save_final_results(history, eval_results, OUTPUT_DIR)
    
    print(f'\nAll results saved to: {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
