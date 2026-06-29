#!/usr/bin/env python3
"""
ResNet34 Audio Deepfake Detection - Comprehensive Evaluation Script
Evaluates on both dev and eval sets with full metrics and visualizations
"""

import os
import sys
import json
import warnings
import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from tqdm.auto import tqdm

from sklearn.metrics import (
    roc_curve, roc_auc_score, det_curve,
    accuracy_score, confusion_matrix, 
    classification_report, f1_score,
    precision_score, recall_score,
    matthews_corrcoef
)

warnings.filterwarnings('ignore')

# Add parent directory to path to import training modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train_resnet34 import AudioDeepfakeDataset, ResNetDeepfake, get_config

# ============================================================================
# Configuration
# ============================================================================
class EvalConfig:
    # Paths
    DATASET_ROOT = r"E:\Tushar\SwarPariksha"
    CHECKPOINT = r"E:\Tushar\models\Resnet34\outputs\checkpoints\ckpt_best.pth"
    OUTPUT_DIR = r"E:\Tushar\models\Resnet34\finaltest\r1"
    
    # Evaluation settings
    BATCH_SIZE = 32
    NUM_WORKERS = 0
    USE_AMP = True
    
    # Class names
    CLASS_NAMES = ['Real (bonafide)', 'Fake (spoof)']

cfg = EvalConfig()
os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

# ============================================================================
# Metrics Computation
# ============================================================================
def compute_eer(labels, scores):
    """Compute Equal Error Rate"""
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    eer = float((fpr[idx] + fnr[idx]) / 2)
    threshold = float(thresholds[idx])
    return eer, threshold, fpr, tpr, fnr


def compute_extended_metrics(labels, scores, preds, split_name):
    """Compute comprehensive metrics"""
    # Basic metrics
    accuracy = accuracy_score(labels, preds)
    f1_macro = f1_score(labels, preds, average='macro', zero_division=0)
    f1_weighted = f1_score(labels, preds, average='weighted', zero_division=0)
    
    # Per-class metrics
    f1_real = f1_score(labels, preds, pos_label=0, average='binary', zero_division=0)
    f1_fake = f1_score(labels, preds, pos_label=1, average='binary', zero_division=0)
    precision_real = precision_score(labels, preds, pos_label=0, average='binary', zero_division=0)
    precision_fake = precision_score(labels, preds, pos_label=1, average='binary', zero_division=0)
    recall_real = recall_score(labels, preds, pos_label=0, average='binary', zero_division=0)
    recall_fake = recall_score(labels, preds, pos_label=1, average='binary', zero_division=0)
    
    # Advanced metrics
    auc = roc_auc_score(labels, scores)
    mcc = matthews_corrcoef(labels, preds)
    
    # EER
    eer, eer_threshold, fpr, tpr, fnr = compute_eer(labels, scores)
    
    # Confusion matrix
    cm = confusion_matrix(labels, preds)
    tn, fp, fn, tp = cm.ravel()
    
    # Sensitivity and Specificity
    sensitivity = tp / (tp + fn + 1e-9)
    specificity = tn / (tn + fp + 1e-9)
    
    metrics = {
        'split': split_name,
        'accuracy': float(accuracy),
        'f1_macro': float(f1_macro),
        'f1_weighted': float(f1_weighted),
        'f1_real': float(f1_real),
        'f1_fake': float(f1_fake),
        'precision_real': float(precision_real),
        'precision_fake': float(precision_fake),
        'recall_real': float(recall_real),
        'recall_fake': float(recall_fake),
        'auc': float(auc),
        'eer': float(eer),
        'eer_threshold': float(eer_threshold),
        'mcc': float(mcc),
        'sensitivity': float(sensitivity),
        'specificity': float(specificity),
        'TP': int(tp),
        'TN': int(tn),
        'FP': int(fp),
        'FN': int(fn),
        'labels': labels,
        'preds': preds,
        'scores': scores,
        'fpr': fpr,
        'tpr': tpr,
        'fnr': fnr,
    }
    
    return metrics


# ============================================================================
# Evaluation
# ============================================================================
@torch.no_grad()
def evaluate_model(model, loader, device, use_amp=True):
    """Evaluate model on dataset"""
    model.eval()
    all_labels, all_scores, all_preds = [], [], []
    
    for imgs, labels in tqdm(loader, desc='  Evaluating', leave=False):
        imgs = imgs.to(device, non_blocking=True)
        
        with torch.amp.autocast('cuda', enabled=use_amp):
            out = model(imgs)
        
        probs = F.softmax(out['logits'], dim=-1)[:, 1]
        preds = out['logits'].argmax(dim=-1)
        
        all_labels.extend(labels.cpu().numpy())
        all_scores.extend(probs.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
    
    return np.array(all_labels), np.array(all_scores), np.array(all_preds)


# ============================================================================
# Visualization Functions
# ============================================================================
def plot_confusion_matrix(m_ext, split_name, filename):
    """Plot confusion matrix with metrics"""
    cm = np.array([[m_ext['TN'], m_ext['FP']],
                   [m_ext['FN'], m_ext['TP']]])
    cm_pct = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9) * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        f"Confusion Matrix - {split_name} Set\n"
        f"Accuracy={m_ext['accuracy']*100:.2f}%  "
        f"F1(macro)={m_ext['f1_macro']:.4f}  "
        f"AUC={m_ext['auc']:.4f}  "
        f"EER={m_ext['eer']:.4f}",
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
    ax0.set_xlabel("Predicted")
    ax0.set_ylabel("True")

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
    ax1.set_xlabel("Predicted")
    ax1.set_ylabel("True")

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved {os.path.basename(filename)}")


def plot_roc_curves(eval_ext, dev_ext, filename):
    """Plot ROC curves for both dev and eval sets"""
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Eval ROC
    ax.plot(eval_ext['fpr'], eval_ext['tpr'], lw=2.5, 
            color='#3B8BD4', label=f"Eval (AUC={eval_ext['auc']:.4f})")
    
    # Dev ROC
    ax.plot(dev_ext['fpr'], dev_ext['tpr'], lw=2.5,
            color='#E8593C', label=f"Dev (AUC={dev_ext['auc']:.4f})")
    
    # Diagonal
    ax.plot([0, 1], [0, 1], '--', color='gray', lw=1.5, label='Random')
    
    # EER points
    eer_idx_eval = np.argmin(np.abs(eval_ext['fpr'] - eval_ext['fnr']))
    eer_idx_dev = np.argmin(np.abs(dev_ext['fpr'] - dev_ext['fnr']))
    ax.scatter([eval_ext['fpr'][eer_idx_eval]], [eval_ext['tpr'][eer_idx_eval]], 
               s=100, color='#3B8BD4', marker='o', zorder=5, 
               label=f"Eval EER={eval_ext['eer']:.4f}")
    ax.scatter([dev_ext['fpr'][eer_idx_dev]], [dev_ext['tpr'][eer_idx_dev]], 
               s=100, color='#E8593C', marker='s', zorder=5,
               label=f"Dev EER={dev_ext['eer']:.4f}")
    
    ax.set_xlabel('False Positive Rate (FPR)', fontsize=12)
    ax.set_ylabel('True Positive Rate (TPR)', fontsize=12)
    ax.set_title('ROC Curves - Dev vs Eval', fontsize=14, fontweight='bold')
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.legend(fontsize=10, loc='lower right')
    ax.grid(True, alpha=0.3, ls='--')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved {os.path.basename(filename)}")


def plot_det_curves(eval_ext, dev_ext, filename):
    """Plot DET curves for both dev and eval sets"""
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Compute DET curves
    eval_fpr_det, eval_fnr_det, _ = det_curve(eval_ext['labels'], eval_ext['scores'])
    dev_fpr_det, dev_fnr_det, _ = det_curve(dev_ext['labels'], dev_ext['scores'])
    
    # Plot
    ax.plot(eval_fpr_det * 100, eval_fnr_det * 100, lw=2.5,
            color='#3B8BD4', label=f"Eval (EER={eval_ext['eer']*100:.2f}%)")
    ax.plot(dev_fpr_det * 100, dev_fnr_det * 100, lw=2.5,
            color='#E8593C', label=f"Dev (EER={dev_ext['eer']*100:.2f}%)")
    
    # EER line
    ax.plot([0, 100], [0, 100], '--', color='gray', lw=1.5, label='EER line')
    
    ax.set_xlabel('False Positive Rate (%)', fontsize=12)
    ax.set_ylabel('False Negative Rate (%)', fontsize=12)
    ax.set_title('DET Curves - Dev vs Eval', fontsize=14, fontweight='bold')
    ax.set_xlim([0, 50])
    ax.set_ylim([0, 50])
    ax.legend(fontsize=10, loc='upper right')
    ax.grid(True, alpha=0.3, ls='--')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved {os.path.basename(filename)}")


def plot_score_distribution(eval_ext, dev_ext, filename):
    """Plot score distribution for both sets"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Score Distribution - P(fake)', fontsize=14, fontweight='bold')
    
    for ax, m_ext, split_name in [(axes[0], dev_ext, 'Dev'), (axes[1], eval_ext, 'Eval')]:
        labels = m_ext['labels']
        scores = m_ext['scores']
        
        real_scores = scores[labels == 0]
        fake_scores = scores[labels == 1]
        
        ax.hist(real_scores, bins=50, alpha=0.65, label='Real', 
                color='#3B8BD4', edgecolor='none', density=True)
        ax.hist(fake_scores, bins=50, alpha=0.65, label='Fake', 
                color='#E8593C', edgecolor='none', density=True)
        ax.axvline(0.5, color='black', lw=1.2, ls='--', label='θ=0.5')
        ax.set_title(f'{split_name} Set', fontsize=12)
        ax.set_xlabel('P(fake)', fontsize=11)
        ax.set_ylabel('Density', fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, ls='--')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved {os.path.basename(filename)}")


def plot_metrics_comparison(eval_ext, dev_ext, filename):
    """Plot metrics comparison bar chart"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    metric_names = ['Accuracy', 'F1 macro', 'F1 fake', 'AUC', 'Sensitivity', 'Specificity', '1-EER']
    eval_vals = [
        eval_ext['accuracy'], eval_ext['f1_macro'], eval_ext['f1_fake'],
        eval_ext['auc'], eval_ext['sensitivity'], eval_ext['specificity'],
        1 - eval_ext['eer'],
    ]
    dev_vals = [
        dev_ext['accuracy'], dev_ext['f1_macro'], dev_ext['f1_fake'],
        dev_ext['auc'], dev_ext['sensitivity'], dev_ext['specificity'],
        1 - dev_ext['eer'],
    ]
    
    x = np.arange(len(metric_names))
    w = 0.35
    b1 = ax.bar(x - w/2, eval_vals, w, color='#3B8BD4', alpha=0.85,
                label='Eval', edgecolor='white')
    b2 = ax.bar(x + w/2, dev_vals, w, color='#E8593C', alpha=0.85,
                label='Dev', edgecolor='white')
    
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.005,
                f"{bar.get_height():.3f}",
                ha='center', va='bottom', fontsize=7.5, rotation=45)
    
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontsize=10)
    ax.set_ylim(0, 1.22)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Key Metrics Dashboard - Eval vs Dev', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, axis='y', alpha=0.3, ls='--')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved {os.path.basename(filename)}")



# ============================================================================
# Report Generation
# ============================================================================
def save_metrics_report(eval_ext, dev_ext, checkpoint_info, filename):
    """Save comprehensive metrics report to text file"""
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    lines = []
    lines.append("=" * 80)
    lines.append("RESNET34 - COMPREHENSIVE EVALUATION REPORT")
    lines.append(f"Generated: {now}")
    lines.append("=" * 80)
    lines.append("")
    
    # Model info
    lines.append("MODEL INFORMATION")
    lines.append("-" * 80)
    lines.append(f"Architecture: ResNet34")
    lines.append(f"Checkpoint Epoch: {checkpoint_info.get('epoch', 'N/A')}")
    if 'val_eer' in checkpoint_info:
        lines.append(f"Validation EER: {checkpoint_info['val_eer']:.2f}%")
    lines.append("-" * 80)
    lines.append("")
    
    # Summary table
    lines.append("EVALUATION METRICS SUMMARY")
    lines.append("-" * 80)
    lines.append(f"{'Metric':<30} {'Eval Set':>15} {'Dev Set':>15}")
    lines.append("-" * 80)
    
    metrics_to_report = [
        ("Accuracy", "accuracy"),
        ("F1 Score (Macro)", "f1_macro"),
        ("F1 Score (Weighted)", "f1_weighted"),
        ("F1 - Real Class", "f1_real"),
        ("F1 - Fake Class", "f1_fake"),
        ("Precision - Real", "precision_real"),
        ("Precision - Fake", "precision_fake"),
        ("Recall - Real", "recall_real"),
        ("Recall - Fake", "recall_fake"),
        ("AUC-ROC", "auc"),
        ("EER (Equal Error Rate)", "eer"),
        ("MCC (Matthews Corr Coef)", "mcc"),
        ("Sensitivity (TPR)", "sensitivity"),
        ("Specificity (TNR)", "specificity"),
    ]
    
    for label, key in metrics_to_report:
        eval_val = eval_ext[key]
        dev_val = dev_ext[key]
        if key == "accuracy":
            lines.append(f"{label:<30} {eval_val*100:>14.2f}% {dev_val*100:>14.2f}%")
        else:
            lines.append(f"{label:<30} {eval_val:>15.4f} {dev_val:>15.4f}")
    
    lines.append("-" * 80)
    lines.append("")
    
    # Confusion matrices
    for split_name, m_ext in [("EVAL", eval_ext), ("DEV", dev_ext)]:
        lines.append(f"CONFUSION MATRIX - {split_name} SET")
        lines.append("-" * 80)
        cm = np.array([[m_ext['TN'], m_ext['FP']],
                       [m_ext['FN'], m_ext['TP']]])
        cm_pct = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9) * 100
        
        lines.append("              Predicted")
        lines.append("              Real (0)    Fake (1)")
        lines.append(f"  True Real  |  {cm[0,0]:6d}    |  {cm[0,1]:6d}    |  "
                    f"({cm_pct[0,0]:.1f}% / {cm_pct[0,1]:.1f}%)")
        lines.append(f"  True Fake  |  {cm[1,0]:6d}    |  {cm[1,1]:6d}    |  "
                    f"({cm_pct[1,0]:.1f}% / {cm_pct[1,1]:.1f}%)")
        lines.append("")
        lines.append(f"  TP={m_ext['TP']}  TN={m_ext['TN']}  FP={m_ext['FP']}  FN={m_ext['FN']}")
        lines.append("-" * 80)
        lines.append("")
    
    # Classification reports
    for split_name, m_ext in [("EVAL", eval_ext), ("DEV", dev_ext)]:
        lines.append(f"CLASSIFICATION REPORT - {split_name} SET")
        lines.append("-" * 80)
        rep = classification_report(
            m_ext['labels'], m_ext['preds'],
            target_names=cfg.CLASS_NAMES, digits=4
        )
        lines.extend(rep.split("\n"))
        lines.append("-" * 80)
        lines.append("")
    
    lines.append("=" * 80)
    lines.append("END OF REPORT")
    lines.append("=" * 80)
    
    with open(filename, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    
    print(f"  Saved {os.path.basename(filename)}")


# ============================================================================
# Main Execution
# ============================================================================
def main():
    print("=" * 80)
    print("RESNET34 - COMPREHENSIVE EVALUATION")
    print("=" * 80)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Dataset root: {cfg.DATASET_ROOT}")
    print(f"Checkpoint: {cfg.CHECKPOINT}")
    print(f"Output dir: {cfg.OUTPUT_DIR}")
    print("=" * 80)
    
    # Load checkpoint
    print("\nLoading checkpoint...")
    if not os.path.exists(cfg.CHECKPOINT):
        print(f"ERROR: Checkpoint not found at {cfg.CHECKPOINT}")
        return
    
    checkpoint = torch.load(cfg.CHECKPOINT, map_location=device)
    config = checkpoint['config']
    checkpoint_info = {
        'epoch': checkpoint.get('epoch', 'N/A'),
        'val_eer': checkpoint.get('val_eer', None)
    }
    print(f"  Epoch: {checkpoint_info['epoch']}")
    if checkpoint_info['val_eer'] is not None:
        print(f"  Val EER: {checkpoint_info['val_eer']:.2f}%")
    
    # Build model
    print("\nBuilding model...")
    model = ResNetDeepfake(
        arch=config['model_name'],
        pretrained=False,
        num_classes=config['num_classes'],
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state'])
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Model loaded: ResNet34 | Total params: {total_params:,}")
    
    # Load datasets
    print("\nLoading datasets...")
    dev_dir = os.path.join(cfg.DATASET_ROOT, 'dev')
    eval_dir = os.path.join(cfg.DATASET_ROOT, 'eval')
    
    dev_ds = AudioDeepfakeDataset(dev_dir, config, augment=False)
    eval_ds = AudioDeepfakeDataset(eval_dir, config, augment=False)
    
    dev_loader = DataLoader(
        dev_ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
        num_workers=cfg.NUM_WORKERS, pin_memory=True
    )
    eval_loader = DataLoader(
        eval_ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
        num_workers=cfg.NUM_WORKERS, pin_memory=True
    )
    
    print(f"  Dev set: {len(dev_ds)} samples ({len(dev_loader)} batches)")
    print(f"  Eval set: {len(eval_ds)} samples ({len(eval_loader)} batches)")
    
    # Evaluate on eval set
    print("\nEvaluating on eval set...")
    eval_labels, eval_scores, eval_preds = evaluate_model(
        model, eval_loader, device, cfg.USE_AMP
    )
    
    # Evaluate on dev set
    print("Evaluating on dev set...")
    dev_labels, dev_scores, dev_preds = evaluate_model(
        model, dev_loader, device, cfg.USE_AMP
    )
    
    # Compute extended metrics
    print("\nComputing extended metrics...")
    eval_ext = compute_extended_metrics(eval_labels, eval_scores, eval_preds, "Eval")
    dev_ext = compute_extended_metrics(dev_labels, dev_scores, dev_preds, "Dev")
    
    print(f"\n{'=' * 80}")
    print("EVALUATION RESULTS")
    print(f"{'=' * 80}")
    print(f"EVAL: Acc={eval_ext['accuracy']*100:.2f}% | F1={eval_ext['f1_macro']:.4f} | "
          f"AUC={eval_ext['auc']:.4f} | EER={eval_ext['eer']:.4f}")
    print(f"DEV:  Acc={dev_ext['accuracy']*100:.2f}% | F1={dev_ext['f1_macro']:.4f} | "
          f"AUC={dev_ext['auc']:.4f} | EER={dev_ext['eer']:.4f}")
    print(f"{'=' * 80}\n")
    
    # Generate visualizations
    print("Generating visualizations...")
    plot_confusion_matrix(eval_ext, "Eval",
                         os.path.join(cfg.OUTPUT_DIR, "confusion_matrix_eval.png"))
    plot_confusion_matrix(dev_ext, "Dev",
                         os.path.join(cfg.OUTPUT_DIR, "confusion_matrix_dev.png"))
    plot_roc_curves(eval_ext, dev_ext,
                   os.path.join(cfg.OUTPUT_DIR, "roc_curves.png"))
    plot_det_curves(eval_ext, dev_ext,
                   os.path.join(cfg.OUTPUT_DIR, "det_curves.png"))
    plot_score_distribution(eval_ext, dev_ext,
                           os.path.join(cfg.OUTPUT_DIR, "score_distribution.png"))
    plot_metrics_comparison(eval_ext, dev_ext,
                           os.path.join(cfg.OUTPUT_DIR, "metrics_comparison.png"))
    
    # Save metrics report
    print("\nSaving metrics report...")
    save_metrics_report(eval_ext, dev_ext, checkpoint_info,
                       os.path.join(cfg.OUTPUT_DIR, "evaluation_metrics.txt"))
    
    # Save predictions
    print("\nSaving predictions...")
    pd.DataFrame({
        "true_label": eval_labels,
        "pred_label": eval_preds,
        "fake_prob": eval_scores,
    }).to_csv(os.path.join(cfg.OUTPUT_DIR, "eval_predictions.csv"), index=False)
    
    pd.DataFrame({
        "true_label": dev_labels,
        "pred_label": dev_preds,
        "fake_prob": dev_scores,
    }).to_csv(os.path.join(cfg.OUTPUT_DIR, "dev_predictions.csv"), index=False)
    
    # Save metrics as JSON
    metrics_json = {
        'eval': {k: v for k, v in eval_ext.items() if not isinstance(v, np.ndarray)},
        'dev': {k: v for k, v in dev_ext.items() if not isinstance(v, np.ndarray)},
        'checkpoint': checkpoint_info
    }
    with open(os.path.join(cfg.OUTPUT_DIR, "metrics.json"), 'w') as f:
        json.dump(metrics_json, f, indent=2)
    
    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE")
    print("=" * 80)
    print(f"Results saved to: {cfg.OUTPUT_DIR}")
    print("  - evaluation_metrics.txt")
    print("  - confusion_matrix_eval.png")
    print("  - confusion_matrix_dev.png")
    print("  - roc_curves.png")
    print("  - det_curves.png")
    print("  - score_distribution.png")
    print("  - metrics_comparison.png")
    print("  - eval_predictions.csv")
    print("  - dev_predictions.csv")
    print("  - metrics.json")
    print("=" * 80)


if __name__ == '__main__':
    main()
