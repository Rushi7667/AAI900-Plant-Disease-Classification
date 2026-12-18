# Deep Learning for Plant Disease Classification Under Different Image Conditions

**AAI-900 - Final Research Project | Stevens Institute of Technology**

**Student:** Rushi Lunagariya, M.S. in Applied Artificial Intelligence  
**Project Advisor:** Prof. Yu-Dong Yao  
**Department:** Electrical and Computer Engineering

## Overview

This project investigates the reliability of deep learning for plant disease classification when the quality of an input image changes. An ImageNet-pretrained EfficientNet-B0 classifier is trained on the PlantVillage dataset and evaluated under Gaussian noise, Gaussian blur, brightness variation, and contrast variation.

The classifier achieves **99.56% accuracy on clean test images**, but its performance drops to **10.82% under severe Gaussian noise** in the final evaluation. Some incorrect predictions remain highly confident, including cases where diseased leaves are classified as healthy.

To address this problem, the project implements **Quality-Aware Selective Prediction (QASP)**, an error-estimation and rejection mechanism that combines image-quality measurements with predictive uncertainty. QASP leaves the original classifier unchanged and decides whether to accept its prediction or withhold it for further inspection.

## Key Findings

- **99.56%** clean test accuracy and **99.23%** macro F1-score.
- **0.9222** pooled error-detection AUROC for QASP, compared with 0.9167 for entropy and 0.9070 for maximum softmax probability.
- At the 75% validation coverage target, QASP achieves **83.89% selective accuracy at 75.09% actual test coverage**.
- At this same operating point, QASP intercepts **6,464 of 8,835 disease-to-healthy errors (73.16%)** in the pooled test mixture.
- A paired cluster bootstrap supports the pooled AUROC improvement over entropy, while the overall AURC difference remains inconclusive.

## Research Objectives

1. Establish a reliable clean-image classification baseline.
2. Measure performance degradation across multiple corruption types and severities.
3. Examine prediction confidence, calibration, uncertainty, and classwise failure patterns.
4. Investigate whether image-quality features improve the detection of incorrect predictions.
5. Evaluate the coverage–accuracy trade-off and interception of disease-to-healthy errors.

## Dataset

The project uses the color subset of the **[PlantVillage dataset](https://github.com/spMohanty/PlantVillage-Dataset)**.

| Split | Images | Percentage |
| --- | ---: | ---: |
| Training | 37,877 | 69.75% |
| Validation | 8,159 | 15.02% |
| Test | 8,269 | 15.23% |
| **Total** | **54,305** | **100.00%** |

- 38 classes: 26 disease classes and 12 healthy classes.
- RGB images resized to 224 × 224 pixels.
- Known leaf identifiers are used for group-aware splitting; remaining images are split using stratified sampling.
- The original split and class-index mapping are maintained throughout the experiments. Because leaf-group annotations are incomplete, overlap between unannotated leaves cannot be ruled out entirely.

The saved [dataset split](results/results/dataset_split.csv) is used to reproduce the original experiment.

## Baseline Model

| Configuration | Value |
| --- | --- |
| Architecture | EfficientNet-B0 |
| Initialization | ImageNet pretrained weights |
| Output classes | 38 |
| Input size | 224 × 224 × 3 |
| Optimizer | AdamW |
| Initial learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Batch size | 32 |
| Loss function | Cross-entropy |
| Training epochs | 15 |
| Selected checkpoint | Epoch 12 (lowest validation loss) |
| Model parameters | 4,056,226 |

All classifier parameters remain frozen during the final QASP experiment.

![Training and validation accuracy](results/results/efficientnet_b0_accuracy.png)

## Methodology

### 1. Image Degradation and Robustness Evaluation

The same original images are evaluated under nine final conditions: one clean condition and eight synthetically degraded conditions. Earlier experiments explore additional severity levels and are reported separately.

![Examples of image degradation](figures/figures/final_quality_aware/quality_corruption_examples.png)

### 2. Quality-Aware Selective Prediction (QASP)

QASP uses two sources of information from each input:

- **Model uncertainty:** normalized predictive entropy computed from temperature-scaled softmax probabilities (final temperature: 1.065730).
- **Image quality:** six measurements extracted before ImageNet normalization.

| Image-quality feature | Measurement |
| --- | --- |
| Sharpness | Laplacian variance |
| Noise proxy | Robust high-frequency residual statistic |
| Brightness | Mean grayscale intensity |
| Contrast | Grayscale intensity standard deviation |
| Dark pixel ratio | Fraction of grayscale pixels at or below 0.05 |
| Bright pixel ratio | Fraction of grayscale pixels at or above 0.95 |

The seven inputs are transformed through log scaling of sharpness and noise, feature standardization, degree-2 polynomial expansion, and a second standardization. The resulting 35 features are passed to an L2-regularized logistic regression estimator trained to distinguish correct from incorrect classifier predictions.

```mermaid
flowchart TD
    A["RGB leaf image (224 × 224)"] --> B["Six image-quality features"]
    A --> C["ImageNet normalization"]
    C --> D["Frozen EfficientNet-B0"]
    D --> E["Temperature scaling and normalized entropy"]
    B --> F["Feature concatenation"]
    E --> F
    F --> G["Feature transformation and 35 polynomial terms"]
    G --> H["Logistic regression error score"]
    H --> I{"Score ≤ threshold?"}
    I -->|Yes| J["Accept original class prediction"]
    I -->|No| K["Abstain: request better image or review"]
```

Neither the actual disease label nor the type of corruption is provided to the estimator during inference. The predicted class is not altered by QASP.

### 3. Validation and Test Protocol

| Partition | Original images | Observations across nine conditions |
| --- | ---: | ---: |
| Parameter fitting | 5,662 | 50,958 |
| Threshold selection | 2,497 | 22,473 |
| Final test | 8,269 | 74,421 |

The temperature is fitted on clean images from the parameter-fitting subset, and the error estimators are fitted using all nine conditions from that subset. The separate threshold-selection subset provides fixed thresholds for target coverages of 25%, 50%, 75%, and 90%. No parameters or thresholds are refitted on the test set.

## Experimental Results

### Classification Performance Under Image Degradation

The following results are from the **final QASP evaluation protocol**, before any predictions are rejected. Each condition contains 8,269 test images.

| Condition | Severity | Accuracy (%) | Macro F1 (%) |
| --- | --- | ---: | ---: |
| Clean | - | 99.56 | 99.23 |
| Gaussian noise | σ = 0.05 | 85.11 | 81.56 |
| Gaussian noise | σ = 0.10 | 10.82 | 5.41 |
| Gaussian blur | Radius 1 | 96.48 | 95.45 |
| Gaussian blur | Radius 3 | 36.44 | 25.72 |
| Reduced brightness | 0.25× | 68.36 | 63.87 |
| Increased brightness | 2.00× | 78.74 | 71.45 |
| Reduced contrast | 0.50× | 96.13 | 93.30 |
| Reduced contrast | 0.25× | 38.23 | 35.88 |

Pooled accept-all classification accuracy across all nine equally weighted conditions is **67.76%**. Noise is especially damaging, with accuracy falling by nearly 89 percentage points at σ = 0.10 compared with the clean baseline.

### Error Detection and Selective Prediction

QASP is compared against three baseline scoring methods:

- **MSP:** one minus the maximum temperature-scaled softmax probability.
- **Entropy:** normalized predictive entropy.
- **Quality-only:** logistic estimator using image-quality features without entropy.

| Method | Pooled AUROC ↑ | Pooled AURC ↓ |
| --- | ---: | ---: |
| MSP | 0.906991 | 0.088787 |
| Entropy | 0.916657 | 0.085979 |
| Quality-only | 0.833879 | 0.126204 |
| **QASP** | **0.922218** | **0.085925** |

AUROC is the area under the receiver operating characteristic curve; higher values indicate better error ranking. AURC is the area under the risk–coverage curve; lower values indicate better ranking for selective prediction.

![Test error detection ROC curves](figures/figures/final_quality_aware/final_test_roc.png)

![Test risk-coverage curves](figures/figures/final_quality_aware/final_test_risk_coverage.png)

### Disease-to-Healthy Error Interception

A disease-to-healthy (D2H) error occurs when an observation from one of the 26 disease classes is predicted as any of the 12 healthy classes.

The following compares fixed policies derived at the **75% validation coverage target**, with actual coverage measured on the test mixture.

| Method | Test coverage (%) | Selective accuracy (%) | Accepted D2H errors | D2H errors intercepted (%) |
| --- | ---: | ---: | ---: | ---: |
| Accept all | 100.00 | 67.76 | 8,835 | 0.00 |
| MSP | 74.84 | 82.45 | 3,163 | 64.20 |
| Entropy | 74.76 | 83.50 | 2,580 | 70.80 |
| Quality-only | 75.22 | 80.33 | 2,406 | 72.77 |
| **QASP** | **75.09** | **83.89** | **2,371** | **73.16** |

QASP retains 74.23% of all genuinely diseased observations and 99.98% of clean test inputs at this operating point. It accepts 209 fewer D2H errors than entropy, although the realized coverage values are slightly different. Selective accuracy is measured only on accepted predictions; rejected predictions are not corrected.

![Disease-to-healthy error interception](figures/figures/final_quality_aware/final_disease_to_healthy.png)

### Statistical Analysis

A paired cluster bootstrap with 2,000 iterations and 3,119 sampling clusters accounts for recorded leaf groups and repeated corruption variants. Positive differences in the table favor QASP.

| Comparison | Metric | Difference | 95% confidence interval |
| --- | --- | ---: | --- |
| QASP vs. entropy (overall) | AUROC | +0.005561 | [0.003982, 0.007107] |
| QASP vs. entropy (overall) | AURC | +0.000054 | [-0.000761, 0.000844] |
| QASP vs. MSP (overall) | AUROC | +0.015227 | [0.013449, 0.016941] |
| QASP vs. entropy (noise σ = 0.10) | AUROC | +0.025250 | [0.018691, 0.032511] |

The overall AUROC improvement over entropy is supported by the interval, but the overall AURC comparison is inconclusive because its interval includes zero. QASP is also weaker than entropy at the strictest coverage target and in most within-condition AUROC comparisons.

![Paired bootstrap AUROC comparisons](figures/figures/final_quality_aware/final_bootstrap_auroc.png)

## Supporting Experiments

The research also includes:

- Extended Gaussian blur, noise, brightness, and contrast severity sweeps.
- Classwise confusion matrices, prediction collapse, and high-confidence errors.
- Gradient-weighted class activation mapping (Grad-CAM) for qualitative attribution analysis.
- Temperature scaling and calibration metrics, including expected calibration error, negative log likelihood, and Brier score.
- Monte Carlo dropout uncertainty analysis.

These experiments support the development of the final QASP framework. Earlier noise experiments and final seeded noise realizations are distinct and should not be merged.

## Repository Structure

```text
AAI900-Plant-Disease-Classification/
├── notebooks/
│   ├── Baseline_Training.ipynb
│   ├── AAI900_Week_Robustness_Evaluation.ipynb
│   ├── AAI900_GradCAM_Explainability.ipynb
│   ├── AAI900_Gaussian_Blur_Analysis.ipynb
│   ├── AAI900_MC_Dropout_Uncertainty.ipynb
│   ├── AAI900_Oct18_Calibration_Analysis (1).ipynb
│   └── AAI900_Final_Quality_Aware_Selective_Prediction (1).ipynb
├── figures/
│   └── figures/
│       ├── Robustness/
│       ├── brightness/
│       ├── contrast/
│       ├── gaussian_blur/
│       ├── gradcam/
│       └── final_quality_aware/
└── results/
    └── results/
        ├── dataset_split.csv
        ├── efficientnet_b0_training_history.csv
        ├── calibration/
        ├── confusion_analysis/
        ├── gaussian_blur/
        ├── brightness/
        ├── contrast/
        ├── mc_dropout/
        ├── multi_level_noise/
        └── final_quality_aware/
```

### Important Artifacts

| File | Description |
| --- | --- |
| [Baseline training notebook](notebooks/Baseline_Training.ipynb) | Dataset partitioning and EfficientNet-B0 training |
| [Final QASP notebook](notebooks/AAI900_Final_Quality_Aware_Selective_Prediction%20%281%29.ipynb) | Quality extraction, calibration, fitting, fixed thresholds, test evaluation, and bootstrap |
| [Final test summary](results/results/final_quality_aware/final_test_summary.csv) | Condition-specific classification metrics |
| [Method comparison](results/results/final_quality_aware/final_test_method_comparison.csv) | AUROC, AURC, and risk at matched coverage |
| [Fixed-policy results](results/results/final_quality_aware/final_fixed_policy_results.csv) | Coverage, selective accuracy, and D2H results |
| [Bootstrap summary](results/results/final_quality_aware/final_bootstrap_summary.csv) | Paired differences and confidence intervals |
| [Rejection thresholds](results/results/final_quality_aware/fixed_rejection_thresholds.csv) | Validation-derived policy thresholds |
| [QASP estimator](results/results/final_quality_aware/qasp_estimator.joblib) | Fitted quality-aware error estimator |
| [Temperature configuration](results/results/final_quality_aware/temperature_config.json) | Final temperature, partition sizes, and seed |

## Reproducing the Experiments

### Environment

The notebooks were developed for Google Colab with PyTorch. A CUDA-enabled GPU is recommended for training and inference.

Libraries used in the final notebook include PyTorch, Torchvision, NumPy, pandas, Matplotlib, Pillow, OpenCV, scikit-learn, SciPy, tqdm, and joblib. In a fresh Python environment, these can be installed with:

```bash
pip install torch torchvision numpy pandas matplotlib pillow opencv-python scikit-learn scipy tqdm joblib jupyter
```

This is a suggested dependency list, not an exact version-pinned environment.

### Steps

1. Clone this repository:

   ```bash
   git clone https://github.com/Rushi7667/AAI900-Plant-Disease-Classification.git
   cd AAI900-Plant-Disease-Classification
   ```

2. Obtain the PlantVillage color dataset separately. The final notebook expects a dataset archive named `PlantVillage-Dataset.zip` or an already extracted dataset.
3. Use the original `dataset_split.csv` from the repository and the trained EfficientNet-B0 checkpoint `efficientnet_b0_clean_best.pth`. The checkpoint is not included at the expected root checkpoint path; use the original saved checkpoint when available, or run the baseline training notebook to generate one.
4. Open the final QASP notebook in Colab. Mount Google Drive if using the original setup and update `ROOT`, `DATASET_ROOT`, `ZIP_PATH`, `CHECKPOINT`, and `SPLIT_CSV` to point to the actual files. The notebook's original Drive paths differ from the nested result and figure folders in this repository.
5. Execute the notebook sequentially. It extracts validation features, fits the temperature and estimators, selects thresholds, evaluates the test conditions, and generates statistical comparisons. The final protocol uses seed 2026 and a fixed per-image noise seed.
6. Compare regenerated outputs with the saved CSV tables and plots. Retraining the baseline or changing software/hardware versions may produce different numerical results.

The saved results and figures can also be examined without rerunning model training or inference.

## Limitations and Future Work

- Evaluation uses controlled synthetic degradations, not naturally captured field imagery.
- Findings are conditional on one trained classifier, one curated dataset, and an equally weighted mixture of image conditions.
- The original test images informed earlier robustness experiments and final condition choices, so they are not an untouched external benchmark.
- The bootstrap intervals are conditional on the fitted models and do not account for retraining variability or multiple comparisons.
- A matched-complexity entropy-only learned estimator and deployment latency were not evaluated.
- QASP provides an abstention score, not a verified probability of error on real-world field images. It does not restore images or correct rejected predictions.

Future work includes external agricultural datasets, naturally degraded images, repeated model training, additional abstention baselines, and evaluation of the review process for rejected cases.

## Conclusion

High accuracy on clean leaf images does not necessarily translate into dependable classification when image quality deteriorates. In the final controlled evaluation, combining image-quality statistics with predictive uncertainty improved pooled error detection and reduced accepted disease-to-healthy errors at the 75% validation coverage target. The benefit was not uniform across all conditions or coverage levels. The results support quality-aware abstention as an additional reliability mechanism rather than a universal correction for image degradation.

---

**Keywords:** Plant Disease Classification · EfficientNet-B0 · PlantVillage · Image Corruption · Quality-Aware Selective Prediction · Uncertainty Estimation · Confidence Calibration · Risk–Coverage Analysis
