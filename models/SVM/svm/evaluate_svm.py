#!/usr/bin/env python3
"""
Comprehensive SVM Model Evaluation Script
Evaluates the trained SVM model on eval and dev datasets
Generates confusion matrices, ROC curves, and detailed metrics
"""

import os
import warnings
import pickle
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import librosa
from pathlib import Path
from tqdm.auto import tqdm
from datetime import datetime

from sklearn.metrics import (
    roc_curve, roc_auc_score, accuracy_score,
    confusion_matrix, classification_report,
    precision_recall_curve, f1_score,
    precision_score, recall_score
)

warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════

# Paths to evaluate
EVAL_PATH = r'E:\Tushar\SwarPariksha\eval'
DEV_PATH = r'E:\Tushar\SwarPariksha\dev'

# Model path
MODEL_PATH = 'svm_model.pkl'

# Output directory
OUTPUT_DIR = 'svm_evaluation_results'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Audio extensions
AUDIO_EXT = {'.wav', '.flac', '.mp3', '.ogg', '.m4a'}

# Visualization colors
BG = '#0F172A'
CARD = '#1E293B'
GRID = '#334155'
TXT = '#F8FAFC'
STXT = '#94A3B8'
GRN = '#10B981'
RED = '#EF4444'
BLU = '#3B82F6'
PURPLE = '#A855F7'
ORANGE = '#F97316'

# ═══════════════════════════════════════════════════════════════════════
# FEATURE EXTRACTION FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════

def load_audio(path: str, sr: int, max_dur: float, pre_emph: float) -> np.ndarray:
    """Load, resample, pre-emphasise, pad/trim audio."""
    y, _ = librosa.load(path, sr=sr, mono=True)
    # Pre-emphasis
    y = librosa.effects.preemphasis(y, coef=pre_emph)
    # Pad or trim to fixed length
    max_samples = int(sr * max_dur)
    if len(y) < max_samples:
        y = np.pad(y, (0, max_samples - len(y)))
    else:
        y = y[:max_samples]
    return y


def stats(mat: np.ndarray) -> np.ndarray:
    """Return concatenated mean and std across time axis (axis=1)."""
    return np.concatenate([mat.mean(axis=1), mat.std(axis=1)])


def extract_features(path: str, cfg: dict) -> np.ndarray:
    """
    Extract audio features: Log-Mel Spectrogram + LFCC + deltas
    """
    sr = cfg['sample_rate']
    n_fft = cfg['n_fft']
    hop = cfg['hop_length']
    win = cfg['win_length']
    n_mels = cfg['n_mels']
    n_lfcc = cfg['n_lfcc']
    fmin = cfg['fmin']
    fmax = cfg['fmax']

    y = load_audio(path, sr, cfg['max_duration'], cfg['pre_emphasis'])

    # ── Log-Mel Spectrogram ───────────────────────────────────────────
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop,
        win_length=win, n_mels=n_mels, fmin=fmin, fmax=fmax
    )
    log_mel = librosa.power_to_db(mel_spec, ref=np.max)
    mel_d1 = librosa.feature.delta(log_mel, order=1)
    mel_d2 = librosa.feature.delta(log_mel, order=2)

    # ── LFCC ─────────────────────────────────────────────────────────
    S_mag = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop, win_length=win))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    
    lin_centers = np.linspace(fmin, fmax, n_lfcc + 2)
    lin_fb2 = np.zeros((n_lfcc, len(freqs)))
    for i in range(n_lfcc):
        lo = lin_centers[i]
        mid = lin_centers[i + 1]
        hi = lin_centers[i + 2]
        up = np.maximum(0, (freqs - lo) / (mid - lo + 1e-9))
        down = np.maximum(0, (hi - freqs) / (hi - mid + 1e-9))
        lin_fb2[i] = np.minimum(up, down)
    
    lin_energy = lin_fb2 @ S_mag
    log_lin = np.log(lin_energy + 1e-9)
    
    from scipy.fft import dct
    lfcc = dct(log_lin, type=2, axis=0, norm='ortho')[:n_lfcc]
    lfcc_d1 = librosa.feature.delta(lfcc, order=1)
    lfcc_d2 = librosa.feature.delta(lfcc, order=2)

    # ── Aggregate: mean + std over time ──────────────────────────────
    feat = np.concatenate([
        stats(log_mel),
        stats(mel_d1),
        stats(mel_d2),
        stats(lfcc),
        stats(lfcc_d1),
        stats(lfcc_d2),
    ])
    return feat.astype(np.float32)


def collect_split(split_dir: str, cfg: dict) -> tuple:
    """Return (X, y, filenames) numpy arrays for a given split directory."""
    X, y, filenames = [], [], []
    
    for label, cls in [(0, 'real'), (1, 'fake')]:
        cls_dir = os.path.join(split_dir, cls)
        if not os.path.exists(cls_dir):
            print(f'  WARNING: {cls_dir} not found, skipping.')
            continue
        
        files = sorted([
            os.path.join(cls_dir, f)
            for f in os.listdir(cls_dir)
            if Path(f).suffix.lower() in AUDIO_EXT
        ])
        
        print(f'  Processing {cls}: {len(files)} files')
        
        for fp in tqdm(files, desc=f'  {cls}', leave=False):
            try:
                feat = extract_features(fp, cfg)
                X.append(feat)
                y.append(label)
                filenames.append(os.path.basename(fp))
            except Exception as e:
                print(f'    SKIP {os.path.basename(fp)}: {e}')
    
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32), filenames


# ═══════════════════════════════════════════════════════════════════════
# EVALUATION FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════

def compute_eer(y_true: np.ndarray, scores: np.ndarray) -> tuple:
    """
    Equal Error Rate (%) — score = P(fake). Returns (EER, threshold)
    EER is the point where False Positive Rate (FPR) equals False Negative Rate (FNR)
    """
    fpr, tpr, thresholds = roc_curve(y_true, scores, pos_label=1)
    fnr = 1 - tpr
    
    # Find the index where |FPR - FNR| is minimized (closest to equal)
    idx = np.nanargmin(np.abs(fpr - fnr))
    
    # EER is the average of FPR and FNR at the crossing point
    eer = float((fpr[idx] + fnr[idx]) / 2 * 100)
    
    # Get the threshold at EER point
    eer_threshold = float(thresholds[idx]) if idx < len(thresholds) else 0.5
    
    return eer, eer_threshold


def evaluate_model(model, scaler, pca, X, y, split_name='split'):
    """Comprehensive model evaluation"""
    print(f'\n{"="*60}')
    print(f'Evaluating on {split_name}')
    print(f'{"="*60}')
    
    # Transform features
    X_scaled = scaler.transform(X)
    if pca is not None:
        X_scaled = pca.transform(X_scaled)
    
    # Predictions
    proba = model.predict_proba(X_scaled)[:, 1]  # P(fake)
    preds = model.predict(X_scaled)
    
    # Metrics
    acc = accuracy_score(y, preds) * 100
    auc = roc_auc_score(y, proba) * 100
    eer, eer_threshold = compute_eer(y, proba)
    precision = precision_score(y, preds) * 100
    recall = recall_score(y, preds) * 100
    f1 = f1_score(y, preds) * 100
    
    # Confusion matrix
    cm = confusion_matrix(y, preds)
    tn, fp, fn, tp = cm.ravel()
    
    # Specificity and Sensitivity
    specificity = (tn / (tn + fp)) * 100 if (tn + fp) > 0 else 0
    sensitivity = (tp / (tp + fn)) * 100 if (tp + fn) > 0 else 0
    
    # False Positive Rate and False Negative Rate
    fpr_val = (fp / (fp + tn)) * 100 if (fp + tn) > 0 else 0
    fnr_val = (fn / (fn + tp)) * 100 if (fn + tp) > 0 else 0
    
    # Classification report
    report = classification_report(y, preds, target_names=['Real', 'Fake'], digits=4)
    
    # Print results
    print(f'\n📊 METRICS:')
    print(f'  Accuracy      : {acc:.2f}%')
    print(f'  Precision     : {precision:.2f}%')
    print(f'  Recall        : {recall:.2f}%')
    print(f'  F1-Score      : {f1:.2f}%')
    print(f'  AUC-ROC       : {auc:.2f}%')
    print(f'  EER           : {eer:.2f}% (threshold: {eer_threshold:.4f})')
    print(f'  Specificity   : {specificity:.2f}%')
    print(f'  Sensitivity   : {sensitivity:.2f}%')
    print(f'  FPR           : {fpr_val:.2f}%')
    print(f'  FNR           : {fnr_val:.2f}%')
    
    print(f'\n📋 CONFUSION MATRIX:')
    print(f'  True Negatives  (TN): {tn}')
    print(f'  False Positives (FP): {fp}')
    print(f'  False Negatives (FN): {fn}')
    print(f'  True Positives  (TP): {tp}')
    
    print(f'\n📈 CLASSIFICATION REPORT:')
    print(report)
    
    return {
        'acc': acc, 'eer': eer, 'auc': auc,
        'precision': precision, 'recall': recall, 'f1': f1,
        'specificity': specificity, 'sensitivity': sensitivity,
        'fpr': fpr_val, 'fnr': fnr_val,
        'cm': cm, 'proba': proba, 'preds': preds, 'y': y,
        'eer_threshold': eer_threshold,
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)
    }


# ═══════════════════════════════════════════════════════════════════════
# VISUALIZATION FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════

def plot_confusion_matrix(cm, title, filename):
    """Plot and save confusion matrix"""
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(CARD)
    
    # Plot heatmap
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'],
        ax=ax, cbar_kws={'label': 'Count'}, linewidths=1, linecolor=GRID,
        annot_kws={'size': 14, 'weight': 'bold'}
    )
    
    ax.set_title(title, color=TXT, fontweight='bold', fontsize=14, pad=15)
    ax.set_xlabel('Predicted Label', color=STXT, fontsize=12)
    ax.set_ylabel('True Label', color=STXT, fontsize=12)
    ax.tick_params(colors=STXT)
    
    for spine in ax.spines.values():
        spine.set_color(GRID)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor=BG)
    plt.close()
    print(f'  ✓ Saved: {filename}')


def plot_roc_curve(results_dict, filename):
    """Plot ROC curves for multiple datasets"""
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(CARD)
    
    colors = [BLU, GRN, PURPLE, ORANGE]
    
    for idx, (name, res) in enumerate(results_dict.items()):
        fpr, tpr, _ = roc_curve(res['y'], res['proba'])
        color = colors[idx % len(colors)]
        
        ax.plot(fpr, tpr, color=color, lw=2.5,
                label=f"{name}: AUC={res['auc']:.2f}%, EER={res['eer']:.2f}%")
        ax.fill_between(fpr, tpr, alpha=0.1, color=color)
    
    # Diagonal line
    ax.plot([0, 1], [0, 1], '--', color=GRID, lw=2, label='Random Classifier')
    
    ax.set_title('ROC Curves - Model Performance Comparison', 
                 color=TXT, fontweight='bold', fontsize=14, pad=15)
    ax.set_xlabel('False Positive Rate (FPR)', color=STXT, fontsize=12)
    ax.set_ylabel('True Positive Rate (TPR)', color=STXT, fontsize=12)
    ax.tick_params(colors=STXT)
    ax.grid(color=GRID, alpha=0.3, linestyle='--')
    
    for spine in ax.spines.values():
        spine.set_color(GRID)
    
    legend = ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=TXT, 
                      fontsize=10, loc='lower right')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor=BG)
    plt.close()
    print(f'  ✓ Saved: {filename}')


def plot_precision_recall_curve(results_dict, filename):
    """Plot Precision-Recall curves"""
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(CARD)
    
    colors = [BLU, GRN, PURPLE, ORANGE]
    
    for idx, (name, res) in enumerate(results_dict.items()):
        precision, recall, _ = precision_recall_curve(res['y'], res['proba'])
        color = colors[idx % len(colors)]
        
        ax.plot(recall, precision, color=color, lw=2.5,
                label=f"{name}: F1={res['f1']:.2f}%")
        ax.fill_between(recall, precision, alpha=0.1, color=color)
    
    ax.set_title('Precision-Recall Curves', 
                 color=TXT, fontweight='bold', fontsize=14, pad=15)
    ax.set_xlabel('Recall', color=STXT, fontsize=12)
    ax.set_ylabel('Precision', color=STXT, fontsize=12)
    ax.tick_params(colors=STXT)
    ax.grid(color=GRID, alpha=0.3, linestyle='--')
    
    for spine in ax.spines.values():
        spine.set_color(GRID)
    
    legend = ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=TXT, 
                      fontsize=10, loc='lower left')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor=BG)
    plt.close()
    print(f'  ✓ Saved: {filename}')


def plot_metrics_comparison(results_dict, filename):
    """Plot bar chart comparing metrics across datasets"""
    metrics = ['acc', 'precision', 'recall', 'f1', 'specificity', 'sensitivity']
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Specificity', 'Sensitivity']
    
    fig, ax = plt.subplots(figsize=(14, 8))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(CARD)
    
    x = np.arange(len(metric_names))
    width = 0.35 if len(results_dict) == 2 else 0.25
    
    colors = [BLU, GRN, PURPLE, ORANGE]
    
    for idx, (name, res) in enumerate(results_dict.items()):
        values = [res[m] for m in metrics]
        offset = width * (idx - len(results_dict)/2 + 0.5)
        ax.bar(x + offset, values, width, label=name, 
               color=colors[idx % len(colors)], edgecolor=GRID, linewidth=1.5)
    
    ax.set_title('Performance Metrics Comparison', 
                 color=TXT, fontweight='bold', fontsize=14, pad=15)
    ax.set_ylabel('Score (%)', color=STXT, fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, color=STXT, fontsize=11)
    ax.tick_params(colors=STXT)
    ax.grid(axis='y', color=GRID, alpha=0.3, linestyle='--')
    ax.set_ylim([0, 105])
    
    for spine in ax.spines.values():
        spine.set_color(GRID)
    
    legend = ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=TXT, 
                      fontsize=11, loc='lower right')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor=BG)
    plt.close()
    print(f'  ✓ Saved: {filename}')


def plot_score_distribution(results_dict, filename):
    """Plot distribution of prediction scores"""
    fig, axes = plt.subplots(1, len(results_dict), figsize=(7*len(results_dict), 6))
    fig.patch.set_facecolor(BG)
    
    if len(results_dict) == 1:
        axes = [axes]
    
    colors_map = {0: BLU, 1: RED}
    
    for idx, (name, res) in enumerate(results_dict.items()):
        ax = axes[idx]
        ax.set_facecolor(CARD)
        
        # Separate scores by true label
        real_scores = res['proba'][res['y'] == 0]
        fake_scores = res['proba'][res['y'] == 1]
        
        ax.hist(real_scores, bins=50, alpha=0.6, color=BLU, label='Real', edgecolor=GRID)
        ax.hist(fake_scores, bins=50, alpha=0.6, color=RED, label='Fake', edgecolor=GRID)
        
        # Add EER threshold line
        ax.axvline(res['eer_threshold'], color=GRN, linestyle='--', 
                   linewidth=2, label=f"EER Threshold: {res['eer_threshold']:.3f}")
        
        ax.set_title(f'{name} - Score Distribution', 
                     color=TXT, fontweight='bold', fontsize=12)
        ax.set_xlabel('Prediction Score (P(Fake))', color=STXT, fontsize=11)
        ax.set_ylabel('Frequency', color=STXT, fontsize=11)
        ax.tick_params(colors=STXT)
        ax.grid(color=GRID, alpha=0.3, linestyle='--')
        
        for spine in ax.spines.values():
            spine.set_color(GRID)
        
        legend = ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=TXT, fontsize=10)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor=BG)
    plt.close()
    print(f'  ✓ Saved: {filename}')


# ═══════════════════════════════════════════════════════════════════════
# MAIN EXECUTION
# ═══════════════════════════════════════════════════════════════════════

def main():
    print('='*60)
    print('SVM MODEL COMPREHENSIVE EVALUATION')
    print('='*60)
    
    # Load model
    print(f'\n📦 Loading model from: {MODEL_PATH}')
    with open(MODEL_PATH, 'rb') as f:
        model_data = pickle.load(f)
    
    svm = model_data['svm']
    scaler = model_data['scaler']
    pca = model_data.get('pca', None)
    config = model_data['config']
    
    print(f'  ✓ Model loaded successfully')
    print(f'  ✓ Config: {config["n_mels"]} mels, {config["n_lfcc"]} lfcc')
    print(f'  ✓ PCA: {"Enabled" if pca else "Disabled"}')
    
    # Extract features and evaluate
    results = {}
    
    # Evaluate on EVAL set
    if os.path.exists(EVAL_PATH):
        print(f'\n📂 Processing EVAL dataset: {EVAL_PATH}')
        X_eval, y_eval, _ = collect_split(EVAL_PATH, config)
        print(f'  ✓ Extracted features: {X_eval.shape}')
        results['EVAL'] = evaluate_model(svm, scaler, pca, X_eval, y_eval, 'EVAL')
    else:
        print(f'\n⚠️  EVAL path not found: {EVAL_PATH}')
    
    # Evaluate on DEV set
    if os.path.exists(DEV_PATH):
        print(f'\n📂 Processing DEV dataset: {DEV_PATH}')
        X_dev, y_dev, _ = collect_split(DEV_PATH, config)
        print(f'  ✓ Extracted features: {X_dev.shape}')
        results['DEV'] = evaluate_model(svm, scaler, pca, X_dev, y_dev, 'DEV')
    else:
        print(f'\n⚠️  DEV path not found: {DEV_PATH}')
    
    if not results:
        print('\n❌ No datasets found to evaluate!')
        return
    
    # Generate visualizations
    print(f'\n🎨 Generating visualizations...')
    
    # Individual confusion matrices
    for name, res in results.items():
        plot_confusion_matrix(
            res['cm'], 
            f'{name} Set - Confusion Matrix',
            os.path.join(OUTPUT_DIR, f'confusion_matrix_{name.lower()}.png')
        )
    
    # ROC curves
    plot_roc_curve(results, os.path.join(OUTPUT_DIR, 'roc_curves_comparison.png'))
    
    # Precision-Recall curves
    plot_precision_recall_curve(results, os.path.join(OUTPUT_DIR, 'precision_recall_curves.png'))
    
    # Metrics comparison
    plot_metrics_comparison(results, os.path.join(OUTPUT_DIR, 'metrics_comparison.png'))
    
    # Score distributions
    plot_score_distribution(results, os.path.join(OUTPUT_DIR, 'score_distributions.png'))
    
    # Save detailed results
    print(f'\n💾 Saving results...')
    
    # JSON results
    json_results = {
        'timestamp': datetime.now().isoformat(),
        'model_path': MODEL_PATH,
        'config': config,
        'datasets': {}
    }
    
    for name, res in results.items():
        json_results['datasets'][name] = {
            'accuracy': round(res['acc'], 2),
            'precision': round(res['precision'], 2),
            'recall': round(res['recall'], 2),
            'f1_score': round(res['f1'], 2),
            'auc': round(res['auc'], 2),
            'eer': round(res['eer'], 2),
            'specificity': round(res['specificity'], 2),
            'sensitivity': round(res['sensitivity'], 2),
            'fpr': round(res['fpr'], 2),
            'fnr': round(res['fnr'], 2),
            'confusion_matrix': {
                'tn': res['tn'],
                'fp': res['fp'],
                'fn': res['fn'],
                'tp': res['tp']
            }
        }
    
    json_path = os.path.join(OUTPUT_DIR, 'evaluation_results.json')
    with open(json_path, 'w') as f:
        json.dump(json_results, f, indent=2)
    print(f'  ✓ Saved: {json_path}')
    
    # Text summary
    summary_lines = [
        '='*70,
        'SVM MODEL EVALUATION SUMMARY',
        '='*70,
        f'Timestamp: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}',
        f'Model: {MODEL_PATH}',
        '',
        'CONFIGURATION:',
        f'  Sample Rate    : {config["sample_rate"]} Hz',
        f'  Max Duration   : {config["max_duration"]} seconds',
        f'  N-Mels         : {config["n_mels"]}',
        f'  N-LFCC         : {config["n_lfcc"]}',
        f'  SVM Kernel     : {config["svm_kernel"]}',
        f'  SVM C          : {config["svm_C"]}',
        f'  PCA            : {"Enabled" if pca else "Disabled"}',
        '',
    ]
    
    for name, res in results.items():
        summary_lines.extend([
            f'{name} SET RESULTS:',
            '-'*70,
            f'  Accuracy       : {res["acc"]:.2f}%',
            f'  Precision      : {res["precision"]:.2f}%',
            f'  Recall         : {res["recall"]:.2f}%',
            f'  F1-Score       : {res["f1"]:.2f}%',
            f'  AUC-ROC        : {res["auc"]:.2f}%',
            f'  EER            : {res["eer"]:.2f}%',
            f'  Specificity    : {res["specificity"]:.2f}%',
            f'  Sensitivity    : {res["sensitivity"]:.2f}%',
            f'  FPR            : {res["fpr"]:.2f}%',
            f'  FNR            : {res["fnr"]:.2f}%',
            '',
            f'  Confusion Matrix:',
            f'    True Negatives  (TN): {res["tn"]}',
            f'    False Positives (FP): {res["fp"]}',
            f'    False Negatives (FN): {res["fn"]}',
            f'    True Positives  (TP): {res["tp"]}',
            '',
        ])
    
    summary_lines.append('='*70)
    summary_text = '\n'.join(summary_lines)
    
    summary_path = os.path.join(OUTPUT_DIR, 'evaluation_summary.txt')
    with open(summary_path, 'w') as f:
        f.write(summary_text)
    print(f'  ✓ Saved: {summary_path}')
    
    print(f'\n✅ EVALUATION COMPLETE!')
    print(f'📁 All results saved to: {OUTPUT_DIR}/')
    print(f'\n{summary_text}')


if __name__ == '__main__':
    main()
