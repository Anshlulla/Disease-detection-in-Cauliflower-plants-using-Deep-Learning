# Plant Disease Classification

A comprehensive machine learning project for classifying plant leaf diseases using image data and multiple modeling approaches. This research project explores classical machine learning, deep learning, and transfer learning techniques to identify four disease types in plant leaves.

## 🎯 Project Overview

This project aims to classify plant leaf images into four categories:
- **Bacterial Spot Rot** - Bacterial infection characterized by visible spots
- **Black Rot** - Fungal disease causing dark lesions
- **Downy Mildew** - Fungal disease affecting leaf undersides
- **No disease** - Healthy leaves (control class)

### Key Features
- **Data Augmentation**: 17 different augmentation techniques applied to original images
- **Multiple Modeling Approaches**: Classical ML, Custom CNN, CBAM CNN, and Transfer Learning
- **Complete Pipeline**: From exploratory data analysis to model comparison
- **Data Integrity Checks**: Leakage detection and re-splitting functionality
- **Reproducibility**: Fixed random seeds and documented workflows

## 📁 Project Structure

```
ResearchProject/
├── README.md                      # This file
├── requirements.txt               # Python dependencies
├── pyproject.toml                 # Project configuration
│
├── notebooks/                     # Jupyter notebooks (main workflow)
│   ├── 01_EDA.ipynb              # Exploratory Data Analysis
│   ├── 02_fix_leakage_resplit.ipynb  # Data validation and re-splitting
│   ├── 03_preprocessing.ipynb     # Data pipeline and normalization
│   ├── 04_classical_ml.ipynb      # Sklearn models (SVM, RandomForest, etc.)
│   ├── 05_custom_cnn.ipynb        # Custom CNN architecture
│   ├── 06_cnn_cbam.ipynb          # CNN with Channel and Spatial Attention
│   ├── 07_transfer_learning_efficientnetb0.ipynb  # Transfer Learning model
│   └── 08_model_comparison.ipynb  # Comparative analysis of all models
│
├── data/                          # Dataset directory
│   ├── dataset/                   # Original train/val/test split
│   │   ├── train/                 # Training images by class
│   │   ├── val/                   # Validation images by class
│   │   └── test/                  # Test images by class
│   │
│   ├── split/                     # Re-split dataset (clean of leakage)
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   │
│   └── augmentation/              # Augmented training images
│       └── augmentation/
│           └── [Disease Classes]/
│               ├── brightness_adjusted/
│               ├── contrast_adjusted/
│               ├── cropped/
│               ├── flipped_horizontal/
│               ├── flipped_vertical/
│               ├── gaussian_noise/
│               ├── high_pass/
│               ├── hist_equalized/
│               ├── jittered/
│               ├── laplacian/
│               ├── poisson_noise/
│               ├── rotated/
│               ├── salt_pepper_noise/
│               ├── saturation_adjusted/
│               ├── sobel/
│               ├── translated/
│               └── unsharp_mask/
│
└── outputs/                       # Model outputs and results
    ├── models/                    # Trained model checkpoints
    └── plots/                     # Visualization outputs
```

## 🔄 Workflow

### 1. **Exploratory Data Analysis (01_EDA.ipynb)**
   - Dataset overview and statistics
   - Class distribution analysis
   - Leakage detection (ensuring clean train/val/test splits)
   - Image visualization and metadata extraction

### 2. **Data Validation & Re-splitting (02_fix_leakage_resplit.ipynb)**
   - Identifies and addresses data leakage issues
   - Creates clean splits from original images
   - Ensures no data point appears in multiple splits

### 3. **Data Preprocessing (03_preprocessing.ipynb)**
   - Builds TensorFlow data pipeline
   - Image resizing (224×224) and normalization
   - Batch generation and data augmentation
   - Class weight computation for imbalanced datasets

### 4. **Classical Machine Learning (04_classical_ml.ipynb)**
   - Feature extraction from images
   - Models: SVM, Random Forest, Logistic Regression, etc.
   - Baseline performance comparison

### 5. **Custom CNN (05_custom_cnn.ipynb)**
   - Custom convolutional neural network architecture
   - Training from scratch with TensorFlow/Keras
   - Performance metrics and validation

### 6. **CNN with CBAM (06_cnn_cbam.ipynb)**
   - Custom CNN with Channel and Spatial Attention Mechanisms
   - Attention-based feature refinement
   - Improved model interpretability

### 7. **Transfer Learning - EfficientNetB0 (07_transfer_learning_efficientnetb0.ipynb)**
   - Fine-tuning pre-trained EfficientNetB0 model
   - Leveraging ImageNet weights
   - Best-performing approach

### 8. **Model Comparison (08_model_comparison.ipynb)**
   - Comprehensive evaluation of all approaches
   - Performance metrics (accuracy, precision, recall, F1)
   - Confusion matrices and ROC analysis
   - Recommendations based on results

## 🛠️ Installation & Setup

### Requirements
- Python ≥ 3.12
- See [requirements.txt](requirements.txt) for all dependencies

### Setup Instructions

1. **Clone the repository** (if applicable)
   ```bash
   git clone <repository_url>
   cd ResearchProject
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   Or using `uv` (faster):
   ```bash
   uv pip install -r requirements.txt
   ```

4. **Setup Jupyter kernel** (if not already installed)
   ```bash
   python -m ipykernel install --user --name researchproject --display-name "ResearchProject"
   ```

## 📦 Key Dependencies

| Package | Purpose |
|---------|---------|
| **TensorFlow** | Deep learning framework |
| **scikit-learn** | Classical ML models and metrics |
| **OpenCV** | Image processing |
| **Pillow** | Image I/O and manipulation |
| **NumPy** | Numerical computations |
| **Pandas** | Data manipulation and analysis |
| **Matplotlib & Seaborn** | Data visualization |
| **scikit-image** | Advanced image processing |
| **tqdm** | Progress bars |

## 🚀 Quick Start

### Run All Notebooks in Order
```bash
jupyter notebook notebooks/
```

### Run a Specific Notebook
```bash
jupyter notebook notebooks/01_EDA.ipynb
```

### Select the Correct Kernel
When running notebooks, ensure you're using the "ResearchProject" kernel or the Python environment where dependencies are installed.

## 📊 Data Augmentation Techniques

The following augmentation techniques are applied to training data:
1. **Brightness Adjustment** - Varies image brightness
2. **Contrast Adjustment** - Modifies image contrast
3. **Crop** - Random cropping
4. **Horizontal Flip** - Mirror reflection
5. **Vertical Flip** - Vertical reflection
6. **Gaussian Noise** - Random noise addition
7. **High Pass Filter** - Edge enhancement
8. **Histogram Equalization** - Contrast stretching
9. **Jitter** - Random pixel shifts
10. **Laplacian** - Edge detection
11. **Poisson Noise** - Shot noise
12. **Rotation** - Random rotation
13. **Salt & Pepper Noise** - Impulse noise
14. **Saturation Adjustment** - Color intensity variation
15. **Sobel** - Edge detection
16. **Translation** - Spatial shifting
17. **Unsharp Mask** - Sharpening filter

## 📈 Expected Results

Each modeling approach is evaluated on test data with the following metrics:
- **Accuracy** - Overall correctness
- **Precision** - True positives / (true positives + false positives)
- **Recall** - True positives / (true positives + false negatives)
- **F1-Score** - Harmonic mean of precision and recall
- **Confusion Matrix** - Class-specific performance
- **ROC-AUC** - Area under the receiver operating characteristic curve

## 🔍 Key Findings & Notes

- **Leakage Detection**: The original dataset contained data leakage. Notebook 02 addresses this by creating clean splits from original images only.
- **Imbalanced Classes**: Classical ML notebooks compute class weights to handle potential imbalance.
- **Transfer Learning**: EfficientNetB0 typically provides the best accuracy due to pre-trained ImageNet weights.
- **CBAM Attention**: Provides better interpretability through attention visualization.
- **Augmentation Impact**: Data augmentation significantly improves model generalization.

## 📝 File Conventions

- **Notebooks**: Sequentially numbered (01_, 02_, ...) for execution order
- **Data Directories**: Organized by class name (Bacterial_Spot_Rot, Black_Rot, Downy_Mildew, No_disease)
- **Outputs**: Models saved with timestamp and notebook name; plots saved as PNG

## 📄 License

This is a research project. Please include appropriate attribution when using or adapting this work.

**Last Updated**: May 2026  
**Project Status**: Active