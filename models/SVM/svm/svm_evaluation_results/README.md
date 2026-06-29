# SVM Audio Deepfake Detection - Evaluation Results

## 📁 Generated Files

### 📊 Visualization Files (PNG Images)
1. **confusion_matrix_eval.png** - Confusion matrix heatmap for EVAL dataset
2. **confusion_matrix_dev.png** - Confusion matrix heatmap for DEV dataset  
3. **roc_curves_comparison.png** - ROC curves comparing EVAL and DEV performance
4. **precision_recall_curves.png** - Precision-Recall curves for both datasets
5. **metrics_comparison.png** - Bar chart comparing all performance metrics
6. **score_distributions.png** - Distribution of prediction scores by class

### 📄 Report Files
1. **comprehensive_evaluation_report.txt** - ⭐ **MAIN DETAILED REPORT**
   - Complete model architecture and configuration
   - Detailed confusion matrix breakdown (TP, TN, FP, FN)
   - All evaluation metrics with interpretations
   - Comparative analysis between EVAL and DEV sets
   - Recommendations and next steps

2. **evaluation_summary.txt** - Concise summary of results

3. **evaluation_results.json** - Structured results in JSON format

4. **README.md** - This file

---

## 📈 Quick Results Summary

### EVAL Set Performance ✅
- **Accuracy**: 92.55%
- **AUC-ROC**: 99.36%
- **EER**: 5.06%
- **Confusion Matrix**:
  - TN: 2,254 | FP: 33
  - FN: 396   | TP: 3,078

### DEV Set Performance ⚠️
- **Accuracy**: 58.69%
- **AUC-ROC**: 97.42%
- **EER**: 7.45%
- **Confusion Matrix**:
  - TN: 2,279 | FP: 8
  - FN: 2,372 | TP: 1,102

---

## 🔍 Key Findings

1. **EVAL Set**: Excellent performance with 92.55% accuracy
2. **DEV Set**: Significant performance drop (58.69% accuracy)
3. **Main Issue**: High False Negative Rate (68.28%) on DEV set
4. **Root Cause**: Likely domain shift between training and DEV data

---

## 📖 How to Use These Files

1. **For Quick Overview**: Read `evaluation_summary.txt`
2. **For Complete Analysis**: Read `comprehensive_evaluation_report.txt`
3. **For Visualizations**: Open the PNG image files
4. **For Programmatic Access**: Parse `evaluation_results.json`

---

## 🛠️ Model Configuration

- **Features**: Log-Mel Spectrogram (80 bands) + LFCC (60 coefficients) + Deltas
- **Total Features**: 840 → 244 (after PCA)
- **Kernel**: RBF (Radial Basis Function)
- **Sample Rate**: 16,000 Hz
- **Audio Duration**: 4.0 seconds

---

Generated: 2026-04-26
Model: svm_model.pkl
