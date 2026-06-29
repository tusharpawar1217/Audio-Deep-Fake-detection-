#!/usr/bin/env python
# coding: utf-8

# In[17]:


# ╔══════════════════════════════════════════════════════════════════╗
# ║  CELL 1 — GPU Check & Install Dependencies                      ║
# ╚══════════════════════════════════════════════════════════════════╝
import torch
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'\n✅ Device: {device}')
if device.type == 'cuda':
    print(f'   GPU : {torch.cuda.get_device_name(0)}')
    print(f'   VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB')


# In[18]:


# ╔══════════════════════════════════════════════════════════════════╗
# ║  CELL 2 — Local Path Configuration                              ║
# ╚══════════════════════════════════════════════════════════════════╝
import os

DATASET_ROOT = r'E:\Tushar\archive\full_disjoint_dataset'
OUTPUT_DIR   = r'E:\Tushar\model\cnnbilstem\outputs'
CKPT_DIR     = r'E:\Tushar\model\cnnbilstem\outputs\checkpoints'

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CKPT_DIR,   exist_ok=True)

TRAIN_DIR = os.path.join(DATASET_ROOT, 'train')
DEV_DIR   = os.path.join(DATASET_ROOT, 'dev')
EVAL_DIR  = os.path.join(DATASET_ROOT, 'eval')

print('Checking Dataset Paths...')
for split, d in [('train', TRAIN_DIR), ('dev', DEV_DIR), ('eval', EVAL_DIR)]:
    if os.path.exists(d):
        real_path = os.path.join(d, 'real')
        fake_path = os.path.join(d, 'fake')
        rc = len(os.listdir(real_path)) if os.path.exists(real_path) else 0
        fc = len(os.listdir(fake_path)) if os.path.exists(fake_path) else 0
        print(f'  ✅ {split:6s}: {rc} real / {fc} fake')
    else:
        print(f'  ❌ {split:6s}: NOT FOUND at {d}')

print(f'\nDATASET_ROOT: {DATASET_ROOT}')


# In[19]:


# ╔══════════════════════════════════════════════════════════════════╗
# ║  CELL 3 — Hyperparameters & Config                              ║
# ╚══════════════════════════════════════════════════════════════════╝
import random
import numpy as np

CONFIG = dict(
    # ── Audio ──────────────────────────────────────
    sample_rate    = 16000,     # 16 kHz as required
    max_duration   = 4.0,       # seconds → 64000 samples
    n_fft          = 512,
    hop_length     = 160,       # 10ms @ 16kHz
    win_length     = 400,       # 25ms @ 16kHz

    # ── Mel Spectrogram ────────────────────────────
    n_mels         = 80,        # mel filterbank bins
    fmin           = 20,
    fmax           = 7600,

    # ── LFCC ───────────────────────────────────────
    n_linear_filters = 128,     # linear filterbank size
    n_lfcc         = 60,        # LFCC coefficients

    # ── Delta features ─────────────────────────────
    delta_width    = 9,         # window for delta computation
    use_delta      = True,      # append delta
    use_delta2     = True,      # append delta-delta

    # ── CNN-BiLSTM-Attention Model ─────────────────
    cnn_channels   = [6, 32, 64, 128, 256],  # 6 input channels
    lstm_hidden    = 256,
    lstm_layers    = 2,
    lstm_dropout   = 0.3,
    attn_heads     = 4,
    num_classes    = 2,
    dropout        = 0.4,

    # ── Training ───────────────────────────────────
    epochs         = 30,
    batch_size     = 32,
    lr             = 1e-3,
    weight_decay   = 1e-4,
    warmup_epochs  = 2,
    grad_clip      = 5.0,
    label_smoothing= 0.05,
    mixup_alpha    = 0.2,
    save_every     = 5,
    save_best      = True,
    seed           = 42,
    num_workers    = 0,
    use_amp        = True,
)

# ── Fixed seeds ────────────────────────────────────
random.seed(CONFIG['seed'])
np.random.seed(CONFIG['seed'])
torch.manual_seed(CONFIG['seed'])
torch.cuda.manual_seed_all(CONFIG['seed'])

# Derived constants
MAX_SAMPLES = int(CONFIG['max_duration'] * CONFIG['sample_rate'])  # 64000
T_FRAMES    = MAX_SAMPLES // CONFIG['hop_length']                  # ~400 time frames
# 6 input channels = [mel, Δmel, ΔΔmel, lfcc, Δlfcc, ΔΔlfcc]
N_CHANNELS  = 6

print('Config loaded:')
for k, v in CONFIG.items():
    print(f'  {k:<22} = {v}')
print(f'\n  MAX_SAMPLES = {MAX_SAMPLES}  |  T_FRAMES ≈ {T_FRAMES}')
print(f'  Input tensor shape: ({N_CHANNELS}, {CONFIG["n_mels"]}, {T_FRAMES})')


# In[20]:


# ╔══════════════════════════════════════════════════════════════════╗
# ║  CELL 4 — Feature Extraction                                    ║
# ║  LFCC + Mel Spectrogram + Delta + Delta-Delta (6 channels)      ║
# ╚══════════════════════════════════════════════════════════════════╝
import librosa
import numpy as np
from scipy.fftpack import dct

# ──────────────────────────────────────────────────────────────────
#  1. Linear Filterbank (for LFCC)
# ──────────────────────────────────────────────────────────────────
def build_linear_filterbank(sr: int, n_fft: int, n_filters: int) -> np.ndarray:
    """
    Build a triangular linear filterbank evenly spaced in Hz.
    Returns shape: (n_filters, n_fft//2 + 1)
    """
    freqs        = np.linspace(0, sr / 2.0, n_fft // 2 + 1)
    filter_freqs = np.linspace(0, sr / 2.0, n_filters + 2)
    filters      = np.zeros((n_filters, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_filters):
        f_lo  = filter_freqs[i]
        f_mid = filter_freqs[i + 1]
        f_hi  = filter_freqs[i + 2]
        up    = (freqs - f_lo)  / (f_mid - f_lo  + 1e-12)
        down  = (f_hi  - freqs) / (f_hi  - f_mid + 1e-12)
        filters[i] = np.maximum(0.0, np.minimum(up, down))
    return filters


# Pre-build the linear filterbank once
_LINEAR_FB = build_linear_filterbank(
    CONFIG['sample_rate'], CONFIG['n_fft'], CONFIG['n_linear_filters']
)


# ──────────────────────────────────────────────────────────────────
#  2. LFCC computation
# ──────────────────────────────────────────────────────────────────
def compute_lfcc(wav: np.ndarray, cfg: dict) -> np.ndarray:
    """
    Compute LFCC (Linear Frequency Cepstral Coefficients).
    Returns shape: (n_lfcc, T)
    """
    power_spec = np.abs(
        librosa.stft(
            wav,
            n_fft      = cfg['n_fft'],
            hop_length = cfg['hop_length'],
            win_length = cfg['win_length'],
        )
    ) ** 2                                    # (n_fft//2+1, T)

    linear_spec = _LINEAR_FB @ power_spec     # (n_linear_filters, T)
    linear_spec = np.maximum(linear_spec, 1e-9)
    log_spec    = np.log(linear_spec)         # (n_linear_filters, T)

    # DCT-II to obtain cepstrum
    lfcc = dct(log_spec, type=2, axis=0, norm='ortho')[:cfg['n_lfcc']]  # (n_lfcc, T)
    return lfcc.astype(np.float32)


# ──────────────────────────────────────────────────────────────────
#  3. Mel Spectrogram
# ──────────────────────────────────────────────────────────────────
def compute_mel(wav: np.ndarray, cfg: dict) -> np.ndarray:
    """
    Compute log-Mel spectrogram.
    Returns shape: (n_mels, T)
    """
    mel = librosa.feature.melspectrogram(
        y          = wav,
        sr         = cfg['sample_rate'],
        n_fft      = cfg['n_fft'],
        hop_length = cfg['hop_length'],
        win_length = cfg['win_length'],
        n_mels     = cfg['n_mels'],
        fmin       = cfg['fmin'],
        fmax       = cfg['fmax'],
    )                                         # (n_mels, T)
    log_mel = librosa.power_to_db(mel, ref=np.max)  # (n_mels, T)
    return log_mel.astype(np.float32)


# ──────────────────────────────────────────────────────────────────
#  4. Delta & Delta-Delta
# ──────────────────────────────────────────────────────────────────
def compute_deltas(feat: np.ndarray, width: int = 9) -> tuple:
    """
    Compute delta and delta-delta features.
    Args:
        feat  : (n_features, T)
        width : context window (must be odd, ≥ 3)
    Returns:
        delta  : (n_features, T)
        delta2 : (n_features, T)  — delta of delta
    """
    delta  = librosa.feature.delta(feat, width=width, order=1)
    delta2 = librosa.feature.delta(feat, width=width, order=2)
    return delta.astype(np.float32), delta2.astype(np.float32)


# ──────────────────────────────────────────────────────────────────
#  5. Normalise a single feature map to [0, 1]
# ──────────────────────────────────────────────────────────────────
def _norm(x: np.ndarray) -> np.ndarray:
    mn, mx = x.min(), x.max()
    return ((x - mn) / (mx - mn + 1e-9)).astype(np.float32)


# ──────────────────────────────────────────────────────────────────
#  6. Master extractor → 6-channel tensor
# ──────────────────────────────────────────────────────────────────
def extract_features(wav: np.ndarray, cfg: dict, target_T: int) -> np.ndarray:
    """
    Full pipeline:
      (a) Log-Mel  + Δ + ΔΔ   → 3 channels  (n_mels × T)
      (b) LFCC     + Δ + ΔΔ   → 3 channels  (n_mels × T)  [LFCC resized to n_mels]

    Returns: np.ndarray  shape (6, n_mels, target_T)
    """
    # ── Mel branch ──────────────────────────────────
    mel       = compute_mel(wav, cfg)                       # (n_mels, T)
    d_mel,   dd_mel   = compute_deltas(mel,  cfg['delta_width'])

    # ── LFCC branch ─────────────────────────────────
    lfcc      = compute_lfcc(wav, cfg)                      # (n_lfcc, T)
    d_lfcc,  dd_lfcc  = compute_deltas(lfcc, cfg['delta_width'])

    # ── Resize LFCC freq axis → n_mels so all channels share same H ─
    def resize_freq(feat, target_h):
        """Interpolate along freq axis: (F, T) → (target_h, T)"""
        if feat.shape[0] == target_h:
            return feat
        out = np.zeros((target_h, feat.shape[1]), dtype=np.float32)
        for t in range(feat.shape[1]):
            out[:, t] = np.interp(
                np.linspace(0, feat.shape[0] - 1, target_h),
                np.arange(feat.shape[0]),
                feat[:, t]
            )
        return out

    n_mels = cfg['n_mels']
    lfcc   = resize_freq(lfcc,    n_mels)
    d_lfcc = resize_freq(d_lfcc,  n_mels)
    dd_lfcc= resize_freq(dd_lfcc, n_mels)

    # ── Normalise each channel ───────────────────────
    channels = [_norm(mel), _norm(d_mel), _norm(dd_mel),
                _norm(lfcc), _norm(d_lfcc), _norm(dd_lfcc)]

    # ── Adjust time axis to target_T ────────────────
    def resize_time(feat, target_t):
        T = feat.shape[1]
        if T == target_t:
            return feat
        elif T < target_t:
            pad = target_t - T
            return np.pad(feat, ((0, 0), (0, pad)), mode='edge')
        else:
            return feat[:, :target_t]

    channels = [resize_time(c, target_T) for c in channels]
    return np.stack(channels, axis=0)   # (6, n_mels, target_T)


print('✅ Feature extraction functions defined.')
print('   Channels: [Mel, ΔMel, ΔΔMel, LFCC, ΔLFCC, ΔΔLFCC]')
print(f'   Output shape per sample: (6, {CONFIG["n_mels"]}, {T_FRAMES})')


# In[21]:


# ╔══════════════════════════════════════════════════════════════════╗
# ║  CELL 5 — Dataset Class                                         ║
# ╚══════════════════════════════════════════════════════════════════╝
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import List, Tuple

AUDIO_EXT = {'.wav', '.flac', '.mp3', '.ogg', '.m4a'}


class AudioDeepfakeDataset(Dataset):
    """
    Loads audio from split/{real,fake}/ folders.

    Returns:
        feat  : FloatTensor  (6, n_mels, T)  — 6-channel feature map
                channels = [Mel, ΔMel, ΔΔMel, LFCC, ΔLFCC, ΔΔLFCC]
        label : LongTensor   scalar  — 0=real, 1=fake
    """

    def __init__(self, root: str, cfg: dict, augment: bool = False):
        self.cfg      = cfg
        self.augment  = augment
        self.sr       = cfg['sample_rate']
        self.max_len  = int(cfg['max_duration'] * cfg['sample_rate'])
        self.target_T = self.max_len // cfg['hop_length']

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
        print(f'  [{Path(root).name}]  {len(self.samples)} files  '
              f'({nr} real / {nf} fake)  augment={augment}')

    # ── Audio loading & trimming ─────────────────────────────────────
    def _load(self, path: str) -> np.ndarray:
        wav, _ = librosa.load(path, sr=self.sr, mono=True)
        if len(wav) < self.max_len:
            wav = np.pad(wav, (0, self.max_len - len(wav)))
        else:
            if self.augment:
                start = random.randint(0, len(wav) - self.max_len)
            else:
                start = (len(wav) - self.max_len) // 2
            wav = wav[start: start + self.max_len]
        return wav.astype(np.float32)

    # ── Waveform-level augmentation ──────────────────────────────────
    def _aug_wav(self, wav: np.ndarray) -> np.ndarray:
        # Additive Gaussian noise
        if random.random() < 0.4:
            snr = random.uniform(15, 35)
            sp  = np.mean(wav ** 2) + 1e-9
            wav = wav + np.random.randn(len(wav)) * np.sqrt(sp / (10 ** (snr / 10)))
        # Random time shift
        if random.random() < 0.3:
            wav = np.roll(wav, random.randint(0, self.sr // 4))
        # Amplitude jitter
        if random.random() < 0.3:
            wav = wav * random.uniform(0.7, 1.3)
        # Speed perturbation (slight stretch)
        if random.random() < 0.25:
            rate  = random.uniform(0.9, 1.1)
            wav   = librosa.effects.time_stretch(wav, rate=rate)
            wav   = wav[:self.max_len] if len(wav) > self.max_len else \
                    np.pad(wav, (0, self.max_len - len(wav)))
        return wav.astype(np.float32)

    # ── SpecAugment on 2D feature map ────────────────────────────────
    def _spec_aug(self, feat: np.ndarray) -> np.ndarray:
        """
        Apply SpecAugment (frequency + time masking) to each channel.
        feat: (6, n_mels, T)
        """
        C, H, W = feat.shape
        # Frequency masking
        for _ in range(2):
            f  = random.randint(0, H // 8)
            f0 = random.randint(0, H - f)
            feat[:, f0:f0 + f, :] = 0
        # Time masking
        for _ in range(2):
            t  = random.randint(0, W // 10)
            t0 = random.randint(0, W - t)
            feat[:, :, t0:t0 + t] = 0
        return feat

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        wav  = self._load(path)
        if self.augment:
            wav = self._aug_wav(wav)
        feat = extract_features(wav, self.cfg, self.target_T)  # (6, n_mels, T)
        if self.augment:
            feat = self._spec_aug(feat)
        return (torch.tensor(feat, dtype=torch.float32),
                torch.tensor(label, dtype=torch.long))


print('Building datasets...')
train_ds = AudioDeepfakeDataset(TRAIN_DIR, CONFIG, augment=True)
dev_ds   = AudioDeepfakeDataset(DEV_DIR,   CONFIG, augment=False)
eval_ds  = AudioDeepfakeDataset(EVAL_DIR,  CONFIG, augment=False)

train_loader = DataLoader(train_ds, batch_size=CONFIG['batch_size'],
                          shuffle=True,  num_workers=CONFIG['num_workers'],
                          pin_memory=True, drop_last=True)
dev_loader   = DataLoader(dev_ds,   batch_size=CONFIG['batch_size'],
                          shuffle=False, num_workers=CONFIG['num_workers'],
                          pin_memory=True)
eval_loader  = DataLoader(eval_ds,  batch_size=CONFIG['batch_size'],
                          shuffle=False, num_workers=CONFIG['num_workers'],
                          pin_memory=True)

print(f'\nLoaders: train={len(train_ds)}  dev={len(dev_ds)}  eval={len(eval_ds)}')


# In[22]:


# ╔══════════════════════════════════════════════════════════════════╗
# ║  CELL 6 — CNN-BiLSTM-Attention Model                            ║
# ║                                                                  ║
# ║  Input  : (B, 6, n_mels, T)                                     ║
# ║  CNN    : local spectro-temporal feature extraction              ║
# ║  BiLSTM : sequence modelling over time                           ║
# ║  Attn   : multi-head self-attention over time steps              ║
# ║  Head   : classification logits                                  ║
# ╚══════════════════════════════════════════════════════════════════╝

class CNNBlock(nn.Module):
    """Conv2d → BatchNorm → GELU → optional pooling."""
    def __init__(self, in_ch, out_ch, kernel=3, stride=1, pad=1, pool_freq=True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=pad, bias=False)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.act  = nn.GELU()
        # Pool only along frequency axis (dim=-2); keep time dim intact
        self.pool = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)) if pool_freq else nn.Identity()

    def forward(self, x):
        return self.pool(self.act(self.bn(self.conv(x))))


class MultiHeadAttention(nn.Module):
    """Lightweight scaled dot-product attention over time steps."""
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, T, D)
        attn_out, attn_weights = self.attn(x, x, x)   # self-attention
        x = self.norm(x + self.drop(attn_out))         # residual
        return x, attn_weights


class CNNBiLSTMAttention(nn.Module):
    """
    Full CNN → BiLSTM → Multi-Head Attention → Classifier

    Architecture summary
    ────────────────────
    CNN stage (4 blocks, pool freq axis each block):
      (B,  6, 80, T) →
      (B, 32, 40, T) →
      (B, 64, 20, T) →
      (B,128, 10, T) →
      (B,256,  5, T)  → AdaptivePool freq→4  → (B,256, 4, T)

    Reshape: (B, T, 256×4=1024)

    BiLSTM(1024 → 256, 2 layers): (B, T, 512)

    Multi-head Attention (4 heads): (B, T, 512) → weighted pool → (B, 512)

    Head: 512 → 256 → 2
    """

    def __init__(self, cfg: dict):
        super().__init__()

        C   = cfg
        chs = C['cnn_channels']           # [6, 32, 64, 128, 256]
        self.n_mels = C['n_mels']         # 80

        # ── CNN encoder ──────────────────────────────────────────────
        cnn_layers = []
        for i in range(len(chs) - 1):
            pool = (i < len(chs) - 2)     # pool all blocks except last
            cnn_layers.append(CNNBlock(chs[i], chs[i + 1], pool_freq=pool))
        self.cnn = nn.Sequential(*cnn_layers)

        # After 3 freq-halving pools: 80→40→20→10 (last block no pool)
        # Then collapse to 4 freq bins:
        self.freq_pool = nn.AdaptiveAvgPool2d((4, None))  # (B, 256, 4, T)

        lstm_in    = chs[-1] * 4          # 256 × 4 = 1024
        lstm_hid   = C['lstm_hidden']     # 256
        lstm_out   = lstm_hid * 2         # 512  (bidirectional)

        # ── BiLSTM ───────────────────────────────────────────────────
        self.lstm = nn.LSTM(
            input_size    = lstm_in,
            hidden_size   = lstm_hid,
            num_layers    = C['lstm_layers'],
            batch_first   = True,
            bidirectional = True,
            dropout       = C['lstm_dropout'] if C['lstm_layers'] > 1 else 0.0,
        )

        # ── Multi-Head Attention ─────────────────────────────────────
        self.attn  = MultiHeadAttention(
            embed_dim = lstm_out,
            num_heads = C['attn_heads'],
            dropout   = 0.1,
        )
        # Learned query vector for global pooling over T
        self.query = nn.Linear(lstm_out, 1)

        # ── Classifier head ──────────────────────────────────────────
        drop = C['dropout']
        self.head = nn.Sequential(
            nn.LayerNorm(lstm_out),
            nn.Dropout(drop),
            nn.Linear(lstm_out, lstm_out // 2),
            nn.GELU(),
            nn.Dropout(drop * 0.75),
            nn.Linear(lstm_out // 2, C['num_classes']),
        )

        self._init_weights()

        total = sum(p.numel() for p in self.parameters())
        train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f'  Architecture  : CNN-BiLSTM-Attention')
        print(f'  CNN channels  : {chs}')
        print(f'  BiLSTM        : {lstm_in}→{lstm_hid}×2  layers={C["lstm_layers"]}')
        print(f'  Attention     : {lstm_out}d, {C["attn_heads"]} heads')
        print(f'  Total params  : {total:,}')
        print(f'  Trainable     : {train:,}')

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)
        # Orthogonal init for LSTM weights
        for name, param in self.lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
                # Set forget gate bias to 1
                n = param.size(0)
                param.data[n // 4: n // 2].fill_(1.0)

    def forward(self, x: torch.Tensor) -> dict:
        """
        x: (B, 6, n_mels, T)
        """
        B = x.size(0)

        # ── CNN ──────────────────────────────────────────────────────
        x = self.cnn(x)                        # (B, 256, ~10, T)
        x = self.freq_pool(x)                  # (B, 256,   4, T)

        # ── Reshape → sequence ───────────────────────────────────────
        B, C, F, T = x.shape
        x = x.permute(0, 3, 1, 2)             # (B, T, C, F)
        x = x.contiguous().view(B, T, C * F)  # (B, T, C×F)

        # ── BiLSTM ───────────────────────────────────────────────────
        x, _ = self.lstm(x)                    # (B, T, lstm_hid×2)

        # ── Multi-head attention ──────────────────────────────────────
        x, attn_w = self.attn(x)              # (B, T, lstm_out)

        # ── Attention-weighted pooling over T ─────────────────────────
        scores = self.query(x).squeeze(-1)     # (B, T)
        weights = torch.softmax(scores, dim=-1) # (B, T)
        emb = (weights.unsqueeze(-1) * x).sum(dim=1)  # (B, lstm_out)

        # ── Classify ─────────────────────────────────────────────────
        logits = self.head(emb)               # (B, num_classes)

        return {
            'logits'      : logits,
            'embedding'   : emb,
            'attn_weights': attn_w,
            'time_weights': weights,
        }


print('Building model...')
model = CNNBiLSTMAttention(CONFIG).to(device)
with torch.no_grad():
    dummy = torch.zeros(2, 6, CONFIG['n_mels'], T_FRAMES, device=device)
    out   = model(dummy)
    print(f'\n  Sanity check passed!')
    print(f'  logits shape : {out["logits"].shape}')  # (2, 2)
    print(f'  embed  shape : {out["embedding"].shape}')


# In[23]:


# ╔══════════════════════════════════════════════════════════════════╗
# ║  CELL 7 — Loss, Optimizer, Scheduler                            ║
# ╚══════════════════════════════════════════════════════════════════╝
import math
from sklearn.metrics import roc_curve, roc_auc_score, accuracy_score
from sklearn.metrics import confusion_matrix, classification_report


# ── Metrics ──────────────────────────────────────────────────────────
def compute_eer(labels: np.ndarray, scores: np.ndarray) -> tuple:
    """Equal Error Rate (%) and decision threshold."""
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    return float((fpr[idx] + fnr[idx]) / 2 * 100), float(thresholds[idx])


def compute_tdcf(labels: np.ndarray, scores: np.ndarray,
                  p: float = 0.05, cm: float = 1.0, cfa: float = 10.0) -> float:
    """Normalised minimum tandem-DCF (ASVspoof metric)."""
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr  = 1.0 - tpr
    cost = cm * p * fnr + cfa * (1 - p) * fpr
    norm = min(cm * p, cfa * (1 - p))
    return float(np.min(cost) / norm)


# ── Label-smoothed cross-entropy ──────────────────────────────────────
class LabelSmoothCE(nn.Module):
    def __init__(self, smoothing: float = 0.05, weight=None):
        super().__init__()
        self.s = smoothing
        self.w = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        lp = F.log_softmax(logits, dim=-1)
        n  = logits.size(-1)
        td = torch.full_like(lp, self.s / (n - 1))
        td.scatter_(1, targets.unsqueeze(1), 1.0 - self.s)
        loss = -(td * lp).sum(dim=-1)
        if self.w is not None:
            loss = loss * self.w[targets]
        return loss.mean()


# ── Class-balanced weights ────────────────────────────────────────────
counts = np.bincount([l for _, l in train_ds.samples])
cw     = torch.tensor(
    counts.sum() / (len(counts) * counts), dtype=torch.float32
).to(device)
print(f'Class weights: real={cw[0]:.3f}  fake={cw[1]:.3f}')

criterion = LabelSmoothCE(smoothing=CONFIG['label_smoothing'], weight=cw)

# ── Optimizer ────────────────────────────────────────────────────────
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr           = CONFIG['lr'],
    weight_decay = CONFIG['weight_decay'],
)

# ── Cosine LR schedule with linear warm-up ───────────────────────────
def lr_lambda(step: int) -> float:
    wu  = CONFIG['warmup_epochs'] * len(train_loader)
    tot = CONFIG['epochs']        * len(train_loader)
    if step < wu:
        return step / max(wu, 1)
    p = (step - wu) / max(tot - wu, 1)
    return 0.5 * (1 + math.cos(math.pi * p))


scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
scaler    = torch.amp.GradScaler('cuda', enabled=CONFIG['use_amp'])

print('✅ Optimizer, scheduler, loss ready.')


# In[24]:


# ╔══════════════════════════════════════════════════════════════════╗
# ║  CELL 8 — Checkpoint & History Utilities                        ║
# ╚══════════════════════════════════════════════════════════════════╝
import json
import time

history = {
    'train_loss': [], 'train_acc': [], 'train_eer': [],
    'dev_loss':   [], 'dev_acc':   [], 'dev_eer':   [], 'dev_auc': [],
}
best_eer_val = float('inf')


def save_checkpoint(epoch: int, tag: str = 'last', extra: dict = None) -> str:
    path = os.path.join(CKPT_DIR, f'ckpt_{tag}.pth')
    payload = {
        'epoch'          : epoch,
        'model_state'    : model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'scheduler_state': scheduler.state_dict(),
        'scaler_state'   : scaler.state_dict(),
        'history'        : history,
        'best_eer'       : best_eer_val,
        'config'         : CONFIG,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    print(f'  💾 Saved → {path}')
    return path


def load_checkpoint(path: str) -> int:
    global best_eer_val
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt['model_state'])
    optimizer.load_state_dict(ckpt['optimizer_state'])
    scheduler.load_state_dict(ckpt['scheduler_state'])
    scaler.load_state_dict(ckpt['scaler_state'])
    history.update(ckpt.get('history', history))
    best_eer_val = ckpt.get('best_eer', float('inf'))
    print(f'  ✅ Loaded epoch={ckpt["epoch"]}  best_eer={best_eer_val:.2f}%')
    return ckpt['epoch']


def save_history():
    with open(os.path.join(OUTPUT_DIR, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)


print('✅ Checkpoint utilities ready.')


# In[25]:


# ╔══════════════════════════════════════════════════════════════════╗
# ║  CELL 9 — Train & Eval Epoch Functions                          ║
# ╚══════════════════════════════════════════════════════════════════╝
from tqdm.auto import tqdm


def mixup_batch(x, y, alpha=0.2):
    """Apply Mixup augmentation to a batch."""
    if alpha <= 0:
        return x, y, y, 1.0
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


def train_epoch(epoch: int) -> tuple:
    model.train()
    total_loss, all_lbl, all_scr = 0.0, [], []
    pbar = tqdm(train_loader, desc=f'Epoch {epoch:03d} [Train]', leave=False)

    for feats, labels in pbar:
        feats, labels = feats.to(device), labels.to(device)
        feats, ya, yb, lam = mixup_batch(feats, labels, CONFIG['mixup_alpha'])

        optimizer.zero_grad()
        with torch.amp.autocast('cuda', enabled=CONFIG['use_amp']):
            out  = model(feats)
            loss = lam * criterion(out['logits'], ya) + \
                   (1 - lam) * criterion(out['logits'], yb)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), CONFIG['grad_clip'])
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item()
        probs = F.softmax(out['logits'].detach(), dim=-1)[:, 1]
        all_lbl.extend(labels.cpu().numpy())
        all_scr.extend(probs.cpu().numpy())
        pbar.set_postfix(
            loss=f'{loss.item():.4f}',
            lr=f'{scheduler.get_last_lr()[0]:.2e}'
        )

    avg_loss = total_loss / len(train_loader)
    L, S = np.array(all_lbl), np.array(all_scr)
    acc  = accuracy_score(L, (S > 0.5).astype(int)) * 100
    eer, _ = compute_eer(L, S)
    return avg_loss, acc, eer


@torch.no_grad()
def eval_epoch(loader, desc: str = 'Dev') -> tuple:
    model.eval()
    total_loss, all_lbl, all_scr, all_pred = 0.0, [], [], []

    for feats, labels in tqdm(loader, desc=f'        [{desc}]', leave=False):
        feats, labels = feats.to(device), labels.to(device)
        with torch.amp.autocast('cuda', enabled=CONFIG['use_amp']):
            out  = model(feats)
            loss = criterion(out['logits'], labels)
        total_loss += loss.item()
        probs = F.softmax(out['logits'], dim=-1)[:, 1]
        preds = out['logits'].argmax(dim=-1)
        all_lbl.extend(labels.cpu().numpy())
        all_scr.extend(probs.cpu().numpy())
        all_pred.extend(preds.cpu().numpy())

    L, S, P = np.array(all_lbl), np.array(all_scr), np.array(all_pred)
    avg_loss = total_loss / len(loader)
    acc      = accuracy_score(L, P) * 100
    eer, thr = compute_eer(L, S)
    auc      = roc_auc_score(L, S) * 100
    tdcf     = compute_tdcf(L, S)
    return avg_loss, acc, eer, auc, tdcf, L, S, P

                                                                                                                                                              
print('✅ Train/eval functions ready.')


# In[ ]:


# ╔══════════════════════════════════════════════════════════════════╗
# ║  CELL 10 — Main Training Loop                                   ║
# ╚══════════════════════════════════════════════════════════════════╝

# Optional: resume from existing checkpoint
RESUME_FROM = None  # e.g.  '/kaggle/working/outputs/checkpoints/ckpt_best.pth'

start_epoch = 1
if RESUME_FROM and os.path.exists(RESUME_FROM):
    start_epoch = load_checkpoint(RESUME_FROM) + 1
    print(f'Resuming from epoch {start_epoch}')

print(f'Training {CONFIG["epochs"]} epochs on {device}')
print(f'Model: CNN-BiLSTM-Attention  |  Features: Mel+Δ+ΔΔ  LFCC+Δ+ΔΔ  |  SR={CONFIG["sample_rate"]}Hz\n')
header = (f'{"Ep":>4} {"T-Loss":>8} {"T-Acc%":>7} {"T-EER%":>7}  '
          f'{"D-Loss":>8} {"D-Acc%":>7} {"D-EER%":>7} {"D-AUC%":>7} {"Flag":>8}')
print(header)
print('─' * 80)

for epoch in range(start_epoch, CONFIG['epochs'] + 1):
    t0 = time.time()

    tL, tA, tE                        = train_epoch(epoch)
    dL, dA, dE, dAUC, dDCF, _, _, _  = eval_epoch(dev_loader, 'Dev')

    history['train_loss'].append(tL);  history['train_acc'].append(tA)
    history['train_eer'].append(tE)
    history['dev_loss'].append(dL);    history['dev_acc'].append(dA)
    history['dev_eer'].append(dE);     history['dev_auc'].append(dAUC)
    save_history()

    flag = ''
    if CONFIG['save_best'] and dE < best_eer_val:
        best_eer_val = dE
        save_checkpoint(epoch, tag='best',
                        extra={'val_eer': dE, 'val_auc': dAUC, 'val_acc': dA})
        flag = '★ BEST'
    if epoch % CONFIG['save_every'] == 0:
        save_checkpoint(epoch, tag=f'ep{epoch:03d}')
        if not flag: flag = 'saved'

    elapsed = time.time() - t0
    print(f'{epoch:>4d} {tL:>8.4f} {tA:>6.2f}% {tE:>6.2f}%  '
          f'{dL:>8.4f} {dA:>6.2f}% {dE:>6.2f}% {dAUC:>6.2f}%  '
          f'{flag:>8}  ({elapsed:.0f}s)')

save_checkpoint(CONFIG['epochs'], tag='last')
print(f'\n✅ Training complete!  Best Dev EER = {best_eer_val:.2f}%')


# In[3]:


# ╔══════════════════════════════════════════════════════════════════╗
# ║  CELL 11 — Training Curves                                      ║
# ╚══════════════════════════════════════════════════════════════════╝
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size'  : 11,
    'axes.grid'  : True,
    'grid.alpha' : 0.3,
})

BG   = '#0F172A'
CARD = '#1E293B'
GRID = '#334155'
TXT  = '#F1F5F9'
STXT = '#94A3B8'
C    = {'train': '#3B82F6', 'dev': '#F97316',
         'best': '#EF4444',  'auc': '#A78BFA'}

E       = range(1, len(history['train_loss']) + 1)
best_ep = int(np.argmin(history['dev_eer'])) + 1

fig = plt.figure(figsize=(22, 14))
fig.patch.set_facecolor(BG)
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.48, wspace=0.35)

def style_ax(ax):
    ax.set_facecolor(CARD)
    for sp in ax.spines.values(): sp.set_color(GRID)
    ax.tick_params(colors=STXT)
    ax.xaxis.label.set_color(STXT)
    ax.yaxis.label.set_color(STXT)
    ax.title.set_color(TXT)
    ax.grid(color=GRID)

# Loss
ax = fig.add_subplot(gs[0, 0]); style_ax(ax)
ax.plot(E, history['train_loss'], color=C['train'], lw=2, label='Train')
ax.plot(E, history['dev_loss'],   color=C['dev'],   lw=2, label='Dev')
ax.set_title('Loss', fontsize=13, fontweight='bold')
ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
ax.legend(facecolor=CARD, labelcolor=TXT, edgecolor=GRID)

# Accuracy
ax = fig.add_subplot(gs[0, 1]); style_ax(ax)
ax.plot(E, history['train_acc'], color=C['train'], lw=2, label='Train')
ax.plot(E, history['dev_acc'],   color=C['dev'],   lw=2, label='Dev')
ax.set_title('Accuracy', fontsize=13, fontweight='bold')
ax.set_xlabel('Epoch'); ax.set_ylabel('Accuracy (%)')
ax.legend(facecolor=CARD, labelcolor=TXT, edgecolor=GRID)

# EER
ax = fig.add_subplot(gs[0, 2]); style_ax(ax)
ax.plot(E, history['train_eer'], color=C['train'], lw=2, label='Train EER')
ax.plot(E, history['dev_eer'],   color=C['dev'],   lw=2, label='Dev EER')
ax.axvline(best_ep, color=C['best'], ls='--', lw=1.5, label=f'Best@ep{best_ep}')
ax.set_title('EER (↓ lower is better)', fontsize=13, fontweight='bold')
ax.set_xlabel('Epoch'); ax.set_ylabel('EER (%)')
ax.legend(facecolor=CARD, labelcolor=TXT, edgecolor=GRID)

# Dev AUC
ax = fig.add_subplot(gs[1, 0]); style_ax(ax)
ax.plot(E, history['dev_auc'], color=C['auc'], lw=2, label='Dev AUC')
ax.set_title('Dev AUC (↑)', fontsize=13, fontweight='bold')
ax.set_xlabel('Epoch'); ax.set_ylabel('AUC (%)')
ax.legend(facecolor=CARD, labelcolor=TXT, edgecolor=GRID)

# EER vs AUC dual axis
ax5  = fig.add_subplot(gs[1, 1]); style_ax(ax5)
ax5.set_xlabel('Epoch', color=STXT); ax5.set_ylabel('EER (%)', color=STXT)
l1   = ax5.plot(E, history['dev_eer'],  color=C['dev'],   lw=2, label='EER ↓')
ax5b = ax5.twinx()
ax5b.tick_params(colors=STXT); ax5b.yaxis.label.set_color(STXT)
l2   = ax5b.plot(E, history['dev_auc'], color=C['auc'],   lw=2, label='AUC ↑')
ax5b.set_ylabel('AUC (%)', color=STXT)
lns  = l1 + l2
ax5.legend(lns, [l.get_label() for l in lns],
            facecolor=CARD, labelcolor=TXT, edgecolor=GRID)
ax5.set_title('Dev EER vs AUC', fontsize=13, fontweight='bold')
ax5.title.set_color(TXT)

# Summary panel
ax6 = fig.add_subplot(gs[1, 2])
ax6.set_facecolor(CARD); ax6.axis('off')
for sp in ax6.spines.values(): sp.set_color(GRID)
summary_txt = (
    f'Training Summary\n\n'
    f'Model         : CNN-BiLSTM-Attention\n'
    f'Features      : Mel+Δ+ΔΔ, LFCC+Δ+ΔΔ\n'
    f'Channels      : 6  |  SR: {CONFIG["sample_rate"]} Hz\n'
    f'Epochs run    : {len(list(E))}\n\n'
    f'Best epoch    : {best_ep}\n'
    f'Best Dev EER  : {min(history["dev_eer"]):.2f}%\n'
    f'Best Dev AUC  : {max(history["dev_auc"]):.2f}%\n'
    f'Best Dev Acc  : {max(history["dev_acc"]):.2f}%\n\n'
    f'Final TrLoss  : {history["train_loss"][-1]:.4f}\n'
    f'Final DevLoss : {history["dev_loss"][-1]:.4f}'
)
ax6.text(0.06, 0.95, summary_txt,
          transform=ax6.transAxes,
          color=TXT, fontsize=10.5, va='top', fontfamily='monospace')
ax6.set_facecolor(CARD)

fig.suptitle(
    'CNN-BiLSTM-Attention — Audio Deepfake Detection  |  LFCC + Mel + Δ + ΔΔ',
    fontsize=15, fontweight='bold', color='#F8FAFC', y=0.995
)
out = os.path.join(OUTPUT_DIR, 'training_curves.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=BG)
plt.show()
print(f'✅ Saved: {out}')


# In[ ]:


# ╔══════════════════════════════════════════════════════════════════╗
# ║  CELL 12 — Full Evaluation on EVAL + DEV Sets                   ║
# ╚══════════════════════════════════════════════════════════════════╝

# Load best checkpoint before final evaluation
best_ckpt = os.path.join(CKPT_DIR, 'ckpt_best.pth')
if os.path.exists(best_ckpt):
    print('Loading best checkpoint...')
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state'])
    print(f'  Epoch {ckpt["epoch"]}  EER={ckpt.get("val_eer","?"):.2f}%'
          f'  AUC={ckpt.get("val_auc","?"):.2f}%')
else:
    print('⚠️  No best checkpoint found, using current weights.')

print('\nEvaluating EVAL set...')
eL, eA, eE, eAUC, eDCF, e_lbl, e_scr, e_pred = eval_epoch(eval_loader, 'Eval')
print('Evaluating DEV  set...')
dL, dA, dE, dAUC, dDCF, d_lbl, d_scr, d_pred = eval_epoch(dev_loader,  'Dev')

print('\n' + '=' * 55)
print('  EVALUATION RESULTS — CNN-BiLSTM-Attention')
print('=' * 55)
for name, acc, eer, auc, tdcf in [
    ('EVAL', eA, eE, eAUC, eDCF),
    ('DEV',  dA, dE, dAUC, dDCF),
]:
    print(f'  [{name}]')
    print(f'    Accuracy  : {acc:.2f}%')
    print(f'    EER       : {eer:.2f}%')
    print(f'    AUC-ROC   : {auc:.2f}%')
    print(f'    t-DCF     : {tdcf:.4f}')
    print()

# Classification reports
for name, lbl, pred, acc, eer in [
    ('EVAL', e_lbl, e_pred, eA, eE),
    ('DEV',  d_lbl, d_pred, dA, dE),
]:
    rpt = classification_report(lbl, pred, target_names=['Real', 'Fake'])
    print(f'{name} Report:\n{rpt}')
    p = os.path.join(OUTPUT_DIR, f'report_{name.lower()}.txt')
    with open(p, 'w') as f:
        f.write(f'Model: CNN-BiLSTM-Attention\n'
                f'Features: Mel+Δ+ΔΔ  LFCC+Δ+ΔΔ  (6 channels)\n'
                f'SR: {CONFIG["sample_rate"]} Hz\n'
                f'Accuracy: {acc:.2f}%  EER: {eer:.2f}%\n\n{rpt}')
    print(f'  Saved: {p}')


# In[ ]:


# ╔══════════════════════════════════════════════════════════════════╗
# ║  CELL 13 — Confusion Matrices                                   ║
# ╚══════════════════════════════════════════════════════════════════╝
import seaborn as sns

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.patch.set_facecolor(BG)

for ax, lbl, pred, title, acc, eer in [
    (axes[0], e_lbl, e_pred, 'EVAL Set', eA, eE),
    (axes[1], d_lbl, d_pred, 'DEV Set',  dA, dE),
]:
    cm  = confusion_matrix(lbl, pred)
    cmn = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
    ann = np.array([
        [f'{v:.1f}%\n({cm[i, j]})' for j, v in enumerate(r)]
        for i, r in enumerate(cmn)
    ])
    ax.set_facecolor(CARD)
    sns.heatmap(
        cmn, annot=ann, fmt='', ax=ax, cmap='Blues',
        xticklabels=['Real', 'Fake'],
        yticklabels=['Real', 'Fake'],
        linewidths=0.5, linecolor=GRID,
        cbar_kws={'label': 'Recall %'},
    )
    ax.set_title(
        f'Confusion Matrix — {title}\nAcc={acc:.1f}%  EER={eer:.1f}%',
        color=TXT, fontsize=13
    )
    ax.set_xlabel('Predicted', color=STXT)
    ax.set_ylabel('True', color=STXT)
    ax.tick_params(colors=STXT)

plt.suptitle('Confusion Matrices — CNN-BiLSTM-Attention',
              color='#F8FAFC', fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
p = os.path.join(OUTPUT_DIR, 'confusion_matrices.png')
plt.savefig(p, dpi=150, bbox_inches='tight', facecolor=BG)
plt.show()
print(f'✅ Saved: {p}')


# In[ ]:


# ╔══════════════════════════════════════════════════════════════════╗
# ║  CELL 14 — ROC, DET Curves & Score Distributions               ║
# ╚══════════════════════════════════════════════════════════════════╝

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.patch.set_facecolor(BG)

# ── ROC Curve ────────────────────────────────────────────────────────
ax = axes[0]; ax.set_facecolor(CARD)
for sp in ax.spines.values(): sp.set_color(GRID)
ax.tick_params(colors=STXT)
ax.set_xlabel('False Positive Rate', color=STXT)
ax.set_ylabel('True Positive Rate',  color=STXT)
ax.title.set_color(TXT); ax.grid(color=GRID)
for name, lbl, scr, col in [
    ('Eval', e_lbl, e_scr, '#3B82F6'),
    ('Dev',  d_lbl, d_scr, '#F97316'),
]:
    fpr, tpr, _ = roc_curve(lbl, scr)
    auc = roc_auc_score(lbl, scr)
    ax.plot(fpr, tpr, color=col, lw=2, label=f'{name} AUC={auc*100:.1f}%')
ax.plot([0, 1], [0, 1], '--', color=GRID, lw=1)
ax.set_title('ROC Curve', fontsize=13, fontweight='bold')
ax.legend(facecolor=CARD, labelcolor=TXT, edgecolor=GRID)

# ── DET Curve ─────────────────────────────────────────────────────────
ax2 = axes[1]; ax2.set_facecolor(CARD)
for sp in ax2.spines.values(): sp.set_color(GRID)
ax2.tick_params(colors=STXT)
ax2.set_xlabel('FPR (%)', color=STXT)
ax2.set_ylabel('FNR (%)', color=STXT)
ax2.title.set_color(TXT); ax2.grid(color=GRID)
for name, lbl, scr, col, eer in [
    ('Eval', e_lbl, e_scr, '#3B82F6', eE),
    ('Dev',  d_lbl, d_scr, '#F97316', dE),
]:
    fpr, tpr, _ = roc_curve(lbl, scr)
    ax2.plot(fpr * 100, (1 - tpr) * 100, color=col, lw=2,
              label=f'{name} EER={eer:.1f}%')
ax2.plot([0, 100], [0, 100], '--', color=GRID, lw=1, label='EER line')
ax2.set_title('DET Curve', fontsize=13, fontweight='bold')
ax2.legend(facecolor=CARD, labelcolor=TXT, edgecolor=GRID)

# ── Score Distributions ───────────────────────────────────────────────
ax3 = axes[2]; ax3.set_facecolor(CARD)
for sp in ax3.spines.values(): sp.set_color(GRID)
ax3.tick_params(colors=STXT)
ax3.set_xlabel('P(fake)', color=STXT)
ax3.set_ylabel('Density', color=STXT)
ax3.title.set_color(TXT); ax3.grid(color=GRID)
for name, lbl, scr in [('Eval', e_lbl, e_scr), ('Dev', d_lbl, d_scr)]:
    for cls, col, lab in [
        (0, '#10B981', f'{name} Real'),
        (1, '#EF4444', f'{name} Fake'),
    ]:
        ax3.hist(scr[lbl == cls], bins=50, alpha=0.45,
                  color=col, label=lab, density=True, histtype='stepfilled')
ax3.set_title('Score Distributions', fontsize=13, fontweight='bold')
ax3.legend(facecolor=CARD, labelcolor=TXT, edgecolor=GRID, fontsize=8)

plt.suptitle('ROC / DET / Score Analysis — CNN-BiLSTM-Attention',
              color='#F8FAFC', fontsize=14, fontweight='bold')
plt.tight_layout()
p = os.path.join(OUTPUT_DIR, 'roc_det_scores.png')
plt.savefig(p, dpi=150, bbox_inches='tight', facecolor=BG)
plt.show()
print(f'✅ Saved: {p}')


# In[ ]:


# ╔══════════════════════════════════════════════════════════════════╗
# ║  CELL 15 — Confidence Analysis + Feature Map Visualisation      ║
# ╚══════════════════════════════════════════════════════════════════╝

# ── 15a. Confidence distributions ────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor(BG)

for ax, name, lbl, scr, pred in [
    (axes[0], 'EVAL', e_lbl, e_scr, e_pred),
    (axes[1], 'DEV',  d_lbl, d_scr, d_pred),
]:
    ax.set_facecolor(CARD)
    for sp in ax.spines.values(): sp.set_color(GRID)
    ax.tick_params(colors=STXT)
    ax.set_xlabel('Confidence P(fake)', color=STXT)
    ax.set_ylabel('Density', color=STXT)
    ax.title.set_color(TXT); ax.grid(color=GRID)
    correct   = scr[lbl == pred]
    incorrect = scr[lbl != pred]
    ax.hist(correct,   bins=40, alpha=0.6, color='#22C55E',
             label=f'Correct ({len(correct)})',   density=True)
    ax.hist(incorrect, bins=40, alpha=0.6, color='#EF4444',
             label=f'Incorrect ({len(incorrect)})', density=True)
    acc = accuracy_score(lbl, pred) * 100
    ax.set_title(f'{name} Confidence  Acc={acc:.1f}%', fontsize=12, fontweight='bold')
    ax.legend(facecolor=CARD, labelcolor=TXT, edgecolor=GRID)

plt.suptitle('Prediction Confidence Distribution',
              color='#F8FAFC', fontsize=14, fontweight='bold')
plt.tight_layout()
p = os.path.join(OUTPUT_DIR, 'confidence_analysis.png')
plt.savefig(p, dpi=150, bbox_inches='tight', facecolor=BG)
plt.show()
print(f'✅ Saved: {p}')


# ── 15b. Feature map visualisation (one sample) ──────────────────────
print('\nGenerating feature map visualisation...')
sample_wav, _ = librosa.load(train_ds.samples[0][0], sr=CONFIG['sample_rate'], mono=True)
sample_wav    = np.pad(sample_wav, (0, max(0, MAX_SAMPLES - len(sample_wav))))
sample_wav    = sample_wav[:MAX_SAMPLES]

feat6 = extract_features(sample_wav, CONFIG, T_FRAMES)  # (6, n_mels, T)

ch_labels = ['Mel-Spec', 'Δ Mel',   'ΔΔ Mel',
              'LFCC',     'Δ LFCC',  'ΔΔ LFCC']
ch_cmaps  = ['inferno', 'viridis', 'plasma',
              'magma',  'cividis', 'twilight']

fig, axes = plt.subplots(2, 3, figsize=(18, 8))
fig.patch.set_facecolor(BG)

for i, ax in enumerate(axes.flat):
    ax.set_facecolor(CARD)
    im = ax.imshow(
        feat6[i],
        aspect='auto', origin='lower',
        cmap=ch_cmaps[i], interpolation='nearest'
    )
    plt.colorbar(im, ax=ax)
    ax.set_title(ch_labels[i], color=TXT, fontsize=12, fontweight='bold')
    ax.set_xlabel('Time Frame', color=STXT)
    ax.set_ylabel('Freq / Coeff', color=STXT)
    ax.tick_params(colors=STXT)

fig.suptitle(
    'Feature Map Visualisation (one sample)\n'
    'Columns: Mel, Δ, ΔΔ  |  Rows: Mel (top) / LFCC (bottom)',
    color='#F8FAFC', fontsize=14, fontweight='bold'
)
plt.tight_layout()
p = os.path.join(OUTPUT_DIR, 'feature_maps.png')
plt.savefig(p, dpi=150, bbox_inches='tight', facecolor=BG)
plt.show()
print(f'✅ Saved: {p}')


# In[ ]:


# ╔══════════════════════════════════════════════════════════════════╗
# ║  CELL 16 — Attention Weight Visualisation                       ║
# ╚══════════════════════════════════════════════════════════════════╝
import torch

model.eval()
n_viz = min(4, len(eval_ds))

fig, axes = plt.subplots(n_viz, 2, figsize=(16, 3 * n_viz))
fig.patch.set_facecolor(BG)

for i in range(n_viz):
    feat, lbl = eval_ds[i]
    with torch.no_grad():
        out = model(feat.unsqueeze(0).to(device))
    tw   = out['time_weights'].squeeze().cpu().numpy()  # (T,)
    pred = out['logits'].argmax(dim=-1).item()

    # Left: Mel channel
    ax_mel = axes[i, 0]
    ax_mel.set_facecolor(CARD)
    ax_mel.imshow(feat[0].numpy(), aspect='auto', origin='lower', cmap='inferno')
    ax_mel.set_title(
        f'Sample {i}  |  True={["Real","Fake"][lbl]}  Pred={["Real","Fake"][pred]}',
        color=TXT, fontsize=11
    )
    ax_mel.set_xlabel('Time Frame', color=STXT)
    ax_mel.set_ylabel('Mel Bin',    color=STXT)
    ax_mel.tick_params(colors=STXT)

    # Right: Attention weights over time
    ax_attn = axes[i, 1]
    ax_attn.set_facecolor(CARD)
    for sp in ax_attn.spines.values(): sp.set_color(GRID)
    ax_attn.fill_between(range(len(tw)), tw, alpha=0.7, color='#A78BFA')
    ax_attn.plot(tw, color='#A78BFA', lw=1.5)
    ax_attn.set_title('Attention Weights over Time', color=TXT, fontsize=11)
    ax_attn.set_xlabel('Time Frame', color=STXT)
    ax_attn.set_ylabel('Weight', color=STXT)
    ax_attn.tick_params(colors=STXT)
    ax_attn.grid(color=GRID, alpha=0.3)

plt.suptitle('Attention Visualisation — CNN-BiLSTM-Attention',
              color='#F8FAFC', fontsize=14, fontweight='bold')
plt.tight_layout()
p = os.path.join(OUTPUT_DIR, 'attention_visualisation.png')
plt.savefig(p, dpi=150, bbox_inches='tight', facecolor=BG)
plt.show()
print(f'✅ Saved: {p}')


# In[ ]:


# ╔══════════════════════════════════════════════════════════════════╗
# ║  CELL 17 — Save Full Results JSON + Summary TXT                 ║
# ╚══════════════════════════════════════════════════════════════════╝
import datetime

results = {
    'timestamp' : datetime.datetime.now().isoformat(),
    'model'     : 'CNN-BiLSTM-Attention',
    'features'  : 'Mel + Δ + ΔΔ  +  LFCC + Δ + ΔΔ  (6 channels)',
    'sample_rate': CONFIG['sample_rate'],
    'config'    : CONFIG,
    'eval_set'  : {
        'accuracy': round(eA, 4), 'eer': round(eE, 4),
        'auc': round(eAUC, 4),    't_dcf': round(eDCF, 6),
        'loss': round(eL, 6),
    },
    'dev_set'   : {
        'accuracy': round(dA, 4), 'eer': round(dE, 4),
        'auc': round(dAUC, 4),    't_dcf': round(dDCF, 6),
        'loss': round(dL, 6),
    },
    'training_history': history,
}
with open(os.path.join(OUTPUT_DIR, 'results.json'), 'w') as f:
    json.dump(results, f, indent=2)

summary_lines = [
    '=' * 55,
    ' AUDIO DEEPFAKE DETECTION — RESULTS SUMMARY',
    '=' * 55,
    f'Model     : CNN-BiLSTM-Attention',
    f'Features  : Mel+Δ+ΔΔ  LFCC+Δ+ΔΔ  (6 channels)',
    f'SR        : {CONFIG["sample_rate"]} Hz',
    f'Timestamp : {results["timestamp"]}',
    '',
    'EVAL SET', '-' * 30,
    f'  Accuracy  : {eA:.2f}%',
    f'  EER       : {eE:.2f}%',
    f'  AUC-ROC   : {eAUC:.2f}%',
    f'  t-DCF     : {eDCF:.4f}',
    '',
    'DEV SET', '-' * 30,
    f'  Accuracy  : {dA:.2f}%',
    f'  EER       : {dE:.2f}%',
    f'  AUC-ROC   : {dAUC:.2f}%',
    f'  t-DCF     : {dDCF:.4f}',
]
txt = '\n'.join(summary_lines)
with open(os.path.join(OUTPUT_DIR, 'summary.txt'), 'w') as f:
    f.write(txt)
print(txt)


# In[ ]:


# ╔══════════════════════════════════════════════════════════════════╗
# ║  CELL 18 — Auto-Download: Zip Everything from Kaggle Working    ║
# ║            Directory (checkpoints + results + plots)            ║
# ╚══════════════════════════════════════════════════════════════════╝
import zipfile
import shutil

ZIP_PATH = '/kaggle/working/deepfake_cnn_bilstm_attention_results.zip'

print('Output files:')
all_files = []
for root, dirs, fnames in os.walk('/kaggle/working/outputs'):
    for fn in sorted(fnames):
        fp = os.path.join(root, fn)
        all_files.append(fp)
        size_kb = os.path.getsize(fp) / 1024
        print(f'  {os.path.relpath(fp, "/kaggle/working"):55s}  {size_kb:>8.1f} KB')

print(f'\nZipping {len(all_files)} files → {ZIP_PATH}')

with zipfile.ZipFile(ZIP_PATH, 'w', zipfile.ZIP_DEFLATED) as zf:
    for fp in all_files:
        arcname = os.path.relpath(fp, '/kaggle/working')
        zf.write(fp, arcname)

zip_size_mb = os.path.getsize(ZIP_PATH) / 1e6
print(f'\n✅ ZIP created: {ZIP_PATH}  ({zip_size_mb:.1f} MB)')
print('   ↳ Download from the "Output" tab in the right sidebar.')
print()
print('Individual files also available in /kaggle/working/outputs/')
print('  • checkpoints/ckpt_best.pth    — best model weights')
print('  • checkpoints/ckpt_last.pth    — final epoch weights')
print('  • training_curves.png          — loss / acc / EER / AUC')
print('  • confusion_matrices.png')
print('  • roc_det_scores.png')
print('  • confidence_analysis.png')
print('  • feature_maps.png             — 6-channel feature vis')
print('  • attention_visualisation.png  — per-sample attn weights')
print('  • results.json')
print('  • summary.txt')


# In[ ]:


# ╔══════════════════════════════════════════════════════════════════╗
# ║  CELL 19 — Emergency Save (run any time to back up current      ║
# ║            state mid-training)                                  ║
# ╚══════════════════════════════════════════════════════════════════╝
ep_now = len(history['train_loss'])
print(f'Emergency save at epoch {ep_now}...')
save_checkpoint(ep_now, tag='emergency')
save_history()
print(f'\n✅ Emergency backup saved to {CKPT_DIR}/')


# In[ ]:


# ╔══════════════════════════════════════════════════════════════════╗
# ║  CELL 20 — Resume from Checkpoint (optional)                    ║
# ╚══════════════════════════════════════════════════════════════════╝

# Set this to the checkpoint you want to resume from:
EVAL_CKPT = os.path.join(CKPT_DIR, 'ckpt_best.pth')

if os.path.exists(EVAL_CKPT):
    ckpt = torch.load(EVAL_CKPT, map_location=device)
    model.load_state_dict(ckpt['model_state'])
    if 'history' in ckpt:
        history.update(ckpt['history'])
    print(f'Loaded epoch {ckpt["epoch"]}  '
          f'val_eer={ckpt.get("val_eer","?"):.2f}%  '
          f'val_auc={ckpt.get("val_auc","?"):.2f}%')
    print('→ Re-run cells 12-18 to evaluate and download.')
else:
    print(f'Checkpoint not found at {EVAL_CKPT}')


# In[ ]:


from IPython.display import Javascript, display

# Ensure the filename matches your actual zip file
zip_filename = 'deepfake_cnn_bilstm_attention_results.zip'

# JavaScript to create a temporary link and trigger a click
js_download = f"""
var link = document.createElement('a');
link.href = '{zip_filename}';
link.download = '{zip_filename}';
document.body.appendChild(link);
link.click();
document.body.removeChild(link);
"""

# Execute the script
display(Javascript(js_download))
print(f"✅ Automatic download triggered for: {zip_filename}")

