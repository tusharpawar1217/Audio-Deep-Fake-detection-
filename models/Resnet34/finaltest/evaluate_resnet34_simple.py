#!/usr/bin/env python3
"""
ResNet34 Audio Deepfake Detection - Simple Evaluation Script
Basic evaluation with minimal preprocessing
"""

import os
import sys
import warnings
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, roc_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# Add parent directory to import training modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train_resnet34 import AudioDeepfakeDataset, ResNetDeepfake

# ============================================================================
# Configuration
# ============================================================================
DATASET_ROOT = r"E:\Tushar\SwarPariksha"
CHECKPOINT = r"E:\Tushar\models\Resnet34\outputs\checkpoints\ckpt_best.pth"
OUTPUT_DIR = r"E:\Tushar\models\Resnet34\finaltest\simple_results"
BATCH_SIZE = 32
NUM_WORKERS = 0

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================================
# Simple EER Calculation
# ============================================================================
def compute_eer(labels, scores):
    """
    Calculate Equal Error Rate (EER) - Correct Formula
    EER is the point where False Positive Rate (FPR) = False Negative Rate (FNR)
    """
    # Get FPR, TPR, and thresholds from ROC curve
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    
    # Calculate FNR (False Negative Rate) = 1 - TPR
    fnr = 1 - tpr
    
    # Find the point where |FPR - FNR| is minimum
    eer_idx = np.nanargmin(np.abs(fpr - fnr))
    
    # EER is the average of FPR and FNR at that point
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
    eer_threshold = float(thresholds[eer_idx])
    
    return eer, eer_threshold

# ============================================================================
# Plot Confusion Matrix
# ============================================================================
def plot_confusion_matrix(cm, title, filename):
    """Save confusion matrix as image with blue-to-white color scheme"""
    import matplotlib.colors as mcolors
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Normalize values for color mapping (0 to 1)
    cm_normalized = cm.astype('float') / cm.max()
    
    # Create blue-to-white colormap
    cmap = mcolors.LinearSegmentedColormap.from_list('blue_white', ['white', '#1f77b4'])
    
    # Create text annotations
    labels = [['TN', 'FP'], ['FN', 'TP']]
    
    # Plot cells with blue-to-white gradient
    for i in range(2):
        for j in range(2):
            # Get color based on value (darker blue = higher value)
            color = cmap(cm_normalized[i, j])
            
            ax.add_patch(plt.Rectangle((j, i), 1, 1, 
                                       facecolor=color, 
                                       edgecolor='#333333', 
                                       linewidth=2))
            
            # Determine text color (white for dark backgrounds, black for light)
            text_color = 'white' if cm_normalized[i, j] > 0.5 else 'black'
            
            # Add text
            ax.text(j + 0.5, i + 0.5, 
                   f'{labels[i][j]}\n{cm[i, j]:,}',
                   ha='center', va='center',
                   fontsize=16, fontweight='bold',
                   color=text_color)
    
    # Set axis properties
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_aspect('equal')
    ax.invert_yaxis()
    
    # Labels
    ax.set_xticks([0.5, 1.5])
    ax.set_yticks([0.5, 1.5])
    ax.set_xticklabels(['Real (0)', 'Fake (1)'], fontsize=12)
    ax.set_yticklabels(['Real (0)', 'Fake (1)'], fontsize=12)
    ax.set_xlabel('Predicted', fontsize=13, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=13, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {os.path.basename(filename)}")

# ============================================================================
# Simple Evaluation
# ============================================================================
@torch.no_grad()
def evaluate(model, loader, device):
    """Simple evaluation - no amp, no advanced features"""
    model.eval()
    
    all_labels = []
    all_scores = []
    all_preds = []
    
    print("  Running inference...")
    for imgs, labels in tqdm(loader, desc="  Progress"):
        imgs = imgs.to(device)
        
        # Forward pass
        out = model(imgs)
        
        # Get predictions
        probs = F.softmax(out['logits'], dim=-1)[:, 1]  # P(fake)
        preds = out['logits'].argmax(dim=-1)
        
        # Store results
        all_labels.extend(labels.cpu().numpy())
        all_scores.extend(probs.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
    
    return np.array(all_labels), np.array(all_scores), np.array(all_preds)

# ============================================================================
# Main
# ============================================================================
def main():
    print("=" * 60)
    print("ResNet34 - Simple Evaluation")
    print("=" * 60)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Load checkpoint
    print("\nLoading model...")
    checkpoint = torch.load(CHECKPOINT, map_location=device)
    config = checkpoint['config']
    
    # Build model
    model = ResNetDeepfake(
        arch=config['model_name'],
        pretrained=False,
        num_classes=config['num_classes'],
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state'])
    print(f"  Model: ResNet34")
    print(f"  Checkpoint epoch: {checkpoint.get('epoch', 'N/A')}")
    
    # Load datasets
    print("\nLoading datasets...")
    dev_dir = os.path.join(DATASET_ROOT, 'dev')
    eval_dir = os.path.join(DATASET_ROOT, 'eval')
    
    # Simple datasets without augmentation
    dev_dataset = AudioDeepfakeDataset(dev_dir, config, augment=False)
    eval_dataset = AudioDeepfakeDataset(eval_dir, config, augment=False)
    
    dev_loader = DataLoader(
        dev_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False,
        num_workers=NUM_WORKERS
    )
    
    eval_loader = DataLoader(
        eval_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False,
        num_workers=NUM_WORKERS
    )
    
    print(f"  Dev set: {len(dev_dataset)} samples")
    print(f"  Eval set: {len(eval_dataset)} samples")
    
    # Evaluate on eval set
    print("\nEvaluating on EVAL set...")
    eval_labels, eval_scores, eval_preds = evaluate(model, eval_loader, device)
    
    # Evaluate on dev set
    print("\nEvaluating on DEV set...")
    dev_labels, dev_scores, dev_preds = evaluate(model, dev_loader, device)
    
    # Calculate metrics
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    
    # EVAL metrics
    eval_acc = accuracy_score(eval_labels, eval_preds)
    eval_auc = roc_auc_score(eval_labels, eval_scores)
    eval_eer, eval_eer_threshold = compute_eer(eval_labels, eval_scores)
    eval_cm = confusion_matrix(eval_labels, eval_preds)
    
    print("\nEVAL SET:")
    print(f"  Accuracy:      {eval_acc*100:.2f}%")
    print(f"  AUC:           {eval_auc:.4f}")
    print(f"  EER:           {eval_eer:.4f} ({eval_eer*100:.2f}%)")
    print(f"  EER Threshold: {eval_eer_threshold:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"    [[TN={eval_cm[0,0]:>5}  FP={eval_cm[0,1]:>5}]")
    print(f"     [FN={eval_cm[1,0]:>5}  TP={eval_cm[1,1]:>5}]]")
    
    # DEV metrics
    dev_acc = accuracy_score(dev_labels, dev_preds)
    dev_auc = roc_auc_score(dev_labels, dev_scores)
    dev_eer, dev_eer_threshold = compute_eer(dev_labels, dev_scores)
    dev_cm = confusion_matrix(dev_labels, dev_preds)
    
    print("\nDEV SET:")
    print(f"  Accuracy:      {dev_acc*100:.2f}%")
    print(f"  AUC:           {dev_auc:.4f}")
    print(f"  EER:           {dev_eer:.4f} ({dev_eer*100:.2f}%)")
    print(f"  EER Threshold: {dev_eer_threshold:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"    [[TN={dev_cm[0,0]:>5}  FP={dev_cm[0,1]:>5}]")
    print(f"     [FN={dev_cm[1,0]:>5}  TP={dev_cm[1,1]:>5}]]")
    
    # Save simple results
    print("\n" + "=" * 60)
    print("Saving results...")
    
    # Save text results
    results_file = os.path.join(OUTPUT_DIR, "results.txt")
    with open(results_file, 'w') as f:
        f.write("ResNet34 Simple Evaluation Results\n")
        f.write("=" * 60 + "\n\n")
        
        f.write("EVAL SET:\n")
        f.write(f"  Accuracy:      {eval_acc*100:.2f}%\n")
        f.write(f"  AUC:           {eval_auc:.4f}\n")
        f.write(f"  EER:           {eval_eer:.4f} ({eval_eer*100:.2f}%)\n")
        f.write(f"  EER Threshold: {eval_eer_threshold:.4f}\n")
        f.write(f"  Confusion Matrix:\n")
        f.write(f"    TN={eval_cm[0,0]:>5}  FP={eval_cm[0,1]:>5}\n")
        f.write(f"    FN={eval_cm[1,0]:>5}  TP={eval_cm[1,1]:>5}\n\n")
        
        f.write("DEV SET:\n")
        f.write(f"  Accuracy:      {dev_acc*100:.2f}%\n")
        f.write(f"  AUC:           {dev_auc:.4f}\n")
        f.write(f"  EER:           {dev_eer:.4f} ({dev_eer*100:.2f}%)\n")
        f.write(f"  EER Threshold: {dev_eer_threshold:.4f}\n")
        f.write(f"  Confusion Matrix:\n")
        f.write(f"    TN={dev_cm[0,0]:>5}  FP={dev_cm[0,1]:>5}\n")
        f.write(f"    FN={dev_cm[1,0]:>5}  TP={dev_cm[1,1]:>5}\n")
    
    print(f"  Saved: {os.path.basename(results_file)}")
    
    # Save confusion matrix plots
    eval_cm_file = os.path.join(OUTPUT_DIR, "confusion_matrix_eval.png")
    plot_confusion_matrix(
        eval_cm, 
        f"Confusion Matrix - EVAL\nAcc={eval_acc*100:.2f}% | AUC={eval_auc:.4f} | EER={eval_eer:.4f}",
        eval_cm_file
    )
    
    dev_cm_file = os.path.join(OUTPUT_DIR, "confusion_matrix_dev.png")
    plot_confusion_matrix(
        dev_cm,
        f"Confusion Matrix - DEV\nAcc={dev_acc*100:.2f}% | AUC={dev_auc:.4f} | EER={dev_eer:.4f}",
        dev_cm_file
    )
    
    print("=" * 60)
    print("Done!")
    print("=" * 60)

if __name__ == '__main__':
    main()
