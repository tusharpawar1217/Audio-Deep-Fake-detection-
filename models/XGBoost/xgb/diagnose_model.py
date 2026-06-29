"""
Diagnostic script to verify model and scaler are working correctly
All results are saved in the current directory
"""
import numpy as np
import joblib
import xgboost as xgb
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, confusion_matrix

print("=" * 80)
print("XGBOOST MODEL DIAGNOSTICS")
print("=" * 80)

# Load the original training data
print("\n1. Loading original training data...")
X_dev_original = np.load('X_dev.npy')
y_dev_original = np.load('y_dev.npy')
X_eval_original = np.load('X_eval.npy')
y_eval_original = np.load('y_eval.npy')

print(f"   Dev set: X={X_dev_original.shape}, y={y_dev_original.shape}")
print(f"   Eval set: X={X_eval_original.shape}, y={y_eval_original.shape}")
print(f"   Dev labels: {np.bincount(y_dev_original)} (0=real, 1=fake)")
print(f"   Eval labels: {np.bincount(y_eval_original)} (0=real, 1=fake)")

# Load model and scaler
print("\n2. Loading model and scaler...")
model = xgb.Booster()
model.load_model('xgb_deepfake_model.json')
print("   Model loaded successfully")

scaler = joblib.load('feature_scaler.pkl')
print(f"   Scaler loaded successfully")
print(f"   Scaler expects {scaler.n_features_in_} features")
print(f"   Scaler mean shape: {scaler.mean_.shape}")
print(f"   Scaler scale shape: {scaler.scale_.shape}")

# Test on original dev data
print("\n3. Testing on ORIGINAL dev data (should match report_dev.txt)...")
X_dev_scaled = scaler.transform(X_dev_original)
feature_names = [f'f{i}' for i in range(X_dev_scaled.shape[1])]
dmatrix_dev = xgb.DMatrix(X_dev_scaled, feature_names=feature_names)
scores_dev = model.predict(dmatrix_dev)
preds_dev = (scores_dev > 0.5).astype(int)

accuracy_dev = np.mean(preds_dev == y_dev_original)
print(f"   Dev Accuracy: {accuracy_dev*100:.2f}%")
print(f"   Score range: [{scores_dev.min():.4f}, {scores_dev.max():.4f}]")
print(f"   Score mean: {scores_dev.mean():.4f}")
print(f"   Predicted labels: {np.bincount(preds_dev)} (0=real, 1=fake)")

# Compute EER for dev
fpr_dev, tpr_dev, thresholds_dev = roc_curve(y_dev_original, scores_dev, pos_label=1)
fnr_dev = 1.0 - tpr_dev
idx_dev = np.nanargmin(np.abs(fpr_dev - fnr_dev))
eer_dev = float((fpr_dev[idx_dev] + fnr_dev[idx_dev]) / 2)

dev_ext = {
    'accuracy': accuracy_dev,
    'eer': eer_dev,
    'scores': scores_dev,
    'preds': preds_dev,
    'labels': y_dev_original
}

# Test on original eval data
print("\n4. Testing on ORIGINAL eval data (should match report_eval.txt)...")
X_eval_scaled = scaler.transform(X_eval_original)
dmatrix_eval = xgb.DMatrix(X_eval_scaled, feature_names=feature_names)
scores_eval = model.predict(dmatrix_eval)
preds_eval = (scores_eval > 0.5).astype(int)

accuracy_eval = np.mean(preds_eval == y_eval_original)
print(f"   Eval Accuracy: {accuracy_eval*100:.2f}%")
print(f"   Score range: [{scores_eval.min():.4f}, {scores_eval.max():.4f}]")
print(f"   Score mean: {scores_eval.mean():.4f}")
print(f"   Predicted labels: {np.bincount(preds_eval)} (0=real, 1=fake)")

# Compute EER for eval
fpr_eval, tpr_eval, thresholds_eval = roc_curve(y_eval_original, scores_eval, pos_label=1)
fnr_eval = 1.0 - tpr_eval
idx_eval = np.nanargmin(np.abs(fpr_eval - fnr_eval))
eer_eval = float((fpr_eval[idx_eval] + fnr_eval[idx_eval]) / 2)

eval_ext = {
    'accuracy': accuracy_eval,
    'eer': eer_eval,
    'scores': scores_eval,
    'preds': preds_eval,
    'labels': y_eval_original
}

# Show confusion matrix for dev set
print("\n5. Dev Set Confusion Matrix:")
cm_dev = confusion_matrix(y_dev_original, preds_dev)
print(f"   [[TN={cm_dev[0,0]}  FP={cm_dev[0,1]}]")
print(f"    [FN={cm_dev[1,0]}  TP={cm_dev[1,1]}]]")

print("\n6. Eval Set Confusion Matrix:")
cm_eval = confusion_matrix(y_eval_original, preds_eval)
print(f"   [[TN={cm_eval[0,0]}  FP={cm_eval[0,1]}]")
print(f"    [FN={cm_eval[1,0]}  TP={cm_eval[1,1]}]]")

print("\n" + "=" * 80)
print("Expected from report_dev.txt:")
print("  Accuracy: 93.25%")
print("  Confusion Matrix: TN=2173, FP=114, FN=275, TP=3199")
print("\nExpected from report_eval.txt:")
print("  Accuracy: 85.49%")
print("  Confusion Matrix: TN=2127, FP=160, FN=676, TP=2798")
print("=" * 80)

# Feature statistics check
print("\n7. Feature Statistics Check:")
print(f"   Dev feature range: [{X_dev_original.min():.4f}, {X_dev_original.max():.4f}]")
print(f"   Dev feature mean: {X_dev_original.mean():.4f}")
print(f"   Dev feature std: {X_dev_original.std():.4f}")
print(f"\n   After scaling:")
print(f"   Dev scaled range: [{X_dev_scaled.min():.4f}, {X_dev_scaled.max():.4f}]")
print(f"   Dev scaled mean: {X_dev_scaled.mean():.4f}")
print(f"   Dev scaled std: {X_dev_scaled.std():.4f}")

print("\n" + "=" * 80)
print("DIAGNOSTICS COMPLETE")
print("=" * 80)

# Create confusion matrix visualization
print("\n8. Creating Confusion Matrix Visualizations...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('XGBoost Model - Confusion Matrices', fontsize=16, fontweight='bold')

# Dev set confusion matrix
cm_dev_norm = cm_dev.astype('float') / cm_dev.sum(axis=1)[:, np.newaxis] * 100

sns.heatmap(cm_dev, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'],
            cbar_kws={'label': 'Count'})
axes[0].set_title(f'Dev Set - Confusion Matrix\nAcc={dev_ext["accuracy"]*100:.2f}% EER={dev_ext["eer"]*100:.2f}%',
                  fontsize=12, fontweight='bold')
axes[0].set_ylabel('True Label', fontsize=11)
axes[0].set_xlabel('Predicted Label', fontsize=11)

# Add percentage annotations
for i in range(2):
    for j in range(2):
        text = axes[0].text(j + 0.5, i + 0.7, f'({cm_dev_norm[i, j]:.1f}%)',
                          ha="center", va="center", color="darkblue", fontsize=9)

# Eval set confusion matrix
cm_eval_norm = cm_eval.astype('float') / cm_eval.sum(axis=1)[:, np.newaxis] * 100

sns.heatmap(cm_eval, annot=True, fmt='d', cmap='Oranges', ax=axes[1],
            xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'],
            cbar_kws={'label': 'Count'})
axes[1].set_title(f'Eval Set - Confusion Matrix\nAcc={eval_ext["accuracy"]*100:.2f}% EER={eval_ext["eer"]*100:.2f}%',
                  fontsize=12, fontweight='bold')
axes[1].set_ylabel('True Label', fontsize=11)
axes[1].set_xlabel('Predicted Label', fontsize=11)

# Add percentage annotations
for i in range(2):
    for j in range(2):
        text = axes[1].text(j + 0.5, i + 0.7, f'({cm_eval_norm[i, j]:.1f}%)',
                          ha="center", va="center", color="darkorange", fontsize=9)

plt.tight_layout()
plt.savefig('diagnostic_confusion_matrices.png', dpi=150, bbox_inches='tight')
print("   ✓ Saved: diagnostic_confusion_matrices.png")

# Create comparison visualization
fig2, axes2 = plt.subplots(2, 2, figsize=(14, 12))
fig2.suptitle('XGBoost Model - Diagnostic Analysis', fontsize=16, fontweight='bold')

# 1. Prediction score distributions
axes2[0, 0].hist(scores_dev[y_dev_original == 0], bins=50, alpha=0.6, label='Real', color='green', edgecolor='black')
axes2[0, 0].hist(scores_dev[y_dev_original == 1], bins=50, alpha=0.6, label='Fake', color='red', edgecolor='black')
axes2[0, 0].axvline(x=0.5, color='black', linestyle='--', linewidth=2, label='Threshold')
axes2[0, 0].set_xlabel('Prediction Score', fontsize=11)
axes2[0, 0].set_ylabel('Frequency', fontsize=11)
axes2[0, 0].set_title('Dev Set - Score Distribution', fontsize=12, fontweight='bold')
axes2[0, 0].legend()
axes2[0, 0].grid(True, alpha=0.3)

axes2[0, 1].hist(scores_eval[y_eval_original == 0], bins=50, alpha=0.6, label='Real', color='green', edgecolor='black')
axes2[0, 1].hist(scores_eval[y_eval_original == 1], bins=50, alpha=0.6, label='Fake', color='red', edgecolor='black')
axes2[0, 1].axvline(x=0.5, color='black', linestyle='--', linewidth=2, label='Threshold')
axes2[0, 1].set_xlabel('Prediction Score', fontsize=11)
axes2[0, 1].set_ylabel('Frequency', fontsize=11)
axes2[0, 1].set_title('Eval Set - Score Distribution', fontsize=12, fontweight='bold')
axes2[0, 1].legend()
axes2[0, 1].grid(True, alpha=0.3)

# 2. Confusion matrices (normalized)
sns.heatmap(cm_dev_norm, annot=True, fmt='.1f', cmap='RdYlGn', ax=axes2[1, 0],
            xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'],
            vmin=0, vmax=100, cbar_kws={'label': 'Percentage (%)'})
axes2[1, 0].set_title('Dev Set - Normalized Confusion Matrix (%)', fontsize=12, fontweight='bold')
axes2[1, 0].set_ylabel('True Label', fontsize=11)
axes2[1, 0].set_xlabel('Predicted Label', fontsize=11)

sns.heatmap(cm_eval_norm, annot=True, fmt='.1f', cmap='RdYlGn', ax=axes2[1, 1],
            xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'],
            vmin=0, vmax=100, cbar_kws={'label': 'Percentage (%)'})
axes2[1, 1].set_title('Eval Set - Normalized Confusion Matrix (%)', fontsize=12, fontweight='bold')
axes2[1, 1].set_ylabel('True Label', fontsize=11)
axes2[1, 1].set_xlabel('Predicted Label', fontsize=11)

plt.tight_layout()
plt.savefig('diagnostic_detailed_analysis.png', dpi=150, bbox_inches='tight')
print("   ✓ Saved: diagnostic_detailed_analysis.png")

# Create metrics comparison bar chart
fig3, ax = plt.subplots(figsize=(10, 6))

metrics_names = ['Accuracy', 'Precision\n(Real)', 'Recall\n(Real)', 'Precision\n(Fake)', 'Recall\n(Fake)']
dev_values = [
    dev_ext['accuracy'] * 100,
    (cm_dev[0, 0] / (cm_dev[0, 0] + cm_dev[1, 0] + 1e-9)) * 100,  # Precision real
    (cm_dev[0, 0] / (cm_dev[0, 0] + cm_dev[0, 1] + 1e-9)) * 100,  # Recall real
    (cm_dev[1, 1] / (cm_dev[0, 1] + cm_dev[1, 1] + 1e-9)) * 100,  # Precision fake
    (cm_dev[1, 1] / (cm_dev[1, 0] + cm_dev[1, 1] + 1e-9)) * 100,  # Recall fake
]
eval_values = [
    eval_ext['accuracy'] * 100,
    (cm_eval[0, 0] / (cm_eval[0, 0] + cm_eval[1, 0] + 1e-9)) * 100,
    (cm_eval[0, 0] / (cm_eval[0, 0] + cm_eval[0, 1] + 1e-9)) * 100,
    (cm_eval[1, 1] / (cm_eval[0, 1] + cm_eval[1, 1] + 1e-9)) * 100,
    (cm_eval[1, 1] / (cm_eval[1, 0] + cm_eval[1, 1] + 1e-9)) * 100,
]

x = np.arange(len(metrics_names))
width = 0.35

bars1 = ax.bar(x - width/2, dev_values, width, label='Dev Set', color='steelblue', edgecolor='black')
bars2 = ax.bar(x + width/2, eval_values, width, label='Eval Set', color='coral', edgecolor='black')

# Add value labels on bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

ax.set_xlabel('Metrics', fontsize=12, fontweight='bold')
ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
ax.set_title('XGBoost Model - Performance Metrics Comparison', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics_names, fontsize=10)
ax.legend(fontsize=11)
ax.grid(True, axis='y', alpha=0.3)
ax.set_ylim([0, 105])

plt.tight_layout()
plt.savefig('diagnostic_metrics_comparison.png', dpi=150, bbox_inches='tight')
print("   ✓ Saved: diagnostic_metrics_comparison.png")

print("\n" + "=" * 80)
print("VISUALIZATION COMPLETE")
print("=" * 80)
print("Generated files:")
print("  1. diagnostic_confusion_matrices.png")
print("  2. diagnostic_detailed_analysis.png")
print("  3. diagnostic_metrics_comparison.png")
print("=" * 80)
