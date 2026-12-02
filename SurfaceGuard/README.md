# SurfaceGuard AI
### Industrial Steel Surface Defect Inspection & Edge Feature Quantization Pipeline

SurfaceGuard AI is a Python-based machine learning project for classifying industrial steel surface defects using the NEU-DET dataset. It combines image ingestion, annotation parsing, preprocessing, handcrafted feature extraction, machine learning model comparison, evaluation, and 8-bit input-feature quantization.

This project was extended for **Advanced Python for Machine Learning — Assignment 53**, with demonstrations covering five advanced Python units.

---

## 1. Project Features

### Main Image Classification Pipeline

- Industrial image ingestion and validation.
- Corrupt image and resolution mismatch detection.
- Pascal VOC XML annotation parsing.
- Grayscale image preprocessing and normalization.
- Extraction of 37 handcrafted image features.
- Random Forest and Support Vector Machine (SVM) training.
- Validation-based model selection.
- Classification reports and confusion matrix generation.
- 8-bit min-max quantization of input feature vectors.
- Automated unit testing using pytest.

### Advanced Python Demonstrations

- Object-oriented programming and custom exception handling.
- Pandas joins, GroupBy aggregation, and reshaping.
- Patsy formula-based design matrices.
- Statsmodels OLS regression and residual diagnostics.
- Scikit-learn pipelines.
- NumPy strides, broadcasting, and advanced operations.
- Numba vectorization and parallel kernels.
- Structured arrays, memory mapping, and HDF5.
- Seaborn and Matplotlib visualizations.
- PySpark RDD and DataFrame operations.
- Catalyst execution-plan inspection.
- PyTorch neural-network training.
- Python wheel packaging.

---

## 2. Dataset

This project uses the **NEU Surface Defect Database (NEU-DET)**.

Dataset details:

- Total images: 1,800
- Image resolution: 200 × 200 pixels
- Number of classes: 6

### Defect Categories

1. Crazing
2. Inclusion
3. Patches
4. Pitted Surface
5. Rolled-in Scale
6. Scratches

### Dataset Split

| Split | Images |
|---|---:|
| Training | 1,260 |
| Validation | 270 |
| Testing | 270 |
| **Total** | **1,800** |

The split manifest is stored at `data/manifests/split.csv`.

Duplicate groups were kept together during splitting to reduce duplicate-related data leakage.

**Note:** The NEU-DET dataset is not included in the submission ZIP. It must be provided separately.

---

## 3. Technologies Used

- Python 3.12
- NumPy
- Pandas
- Pillow
- Matplotlib
- Scikit-learn
- Joblib
- Pytest
- Patsy
- Statsmodels
- Numba
- h5py
- Seaborn
- PySpark
- PyTorch
- Setuptools and Wheel

---

## 4. Project Structure

```text
Assignment/
│
├── src/
│   └── surfaceguard/
│       ├── __init__.py
│       ├── annotations.py
│       ├── exceptions.py
│       ├── features.py
│       ├── ingestion.py
│       ├── ml_pipeline.py
│       ├── preprocessing.py
│       │
│       └── rubric/
│           ├── __init__.py
│           ├── unit1_oop.py
│           ├── unit2_statistics.py
│           ├── unit3_numpy_numba.py
│           ├── unit4_storage.py
│           └── unit5_spark_dl.py
│
├── tests/
│   ├── test_annotations.py
│   ├── test_features.py
│   ├── test_industrial_camera.py
│   └── test_preprocessing.py
│
├── data/
│   └── manifests/
│       └── split.csv
│
├── inspection/
├── artifacts/
│   └── rubric/
│
├── scripts/
│   └── run_rubric_demo.py
│
├── dist/
│   └── surfaceguard-0.1.0-py3-none-any.whl
│
├── pyproject.toml
└── README.md
```

---

## 5. Installation

### Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Assignment
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with the actual repository URL.

### Create a Virtual Environment

```bash
python -m venv .venv
```

### Install Dependencies

Install the project with development and rubric dependencies:

```bash
python -m pip install -e ".[dev,rubric]"
```

Alternatively, install the dependency groups separately:

```bash
python -m pip install -e ".[dev]"
python -m pip install -e ".[rubric]"
```

### Windows PowerShell Note

If PowerShell prevents virtual environment activation because of its execution policy, you can run Python directly without activating the environment:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

### Java Requirement

Unit V uses PySpark and requires a working Java installation. Java 17 was used during development and testing.

---

## 6. Running the Main Machine Learning Pipeline

Place the NEU-DET dataset on your computer and provide its directory and the split manifest.

```powershell
python -m surfaceguard.ml_pipeline --dataset "PATH_TO_NEU-DET" --manifest ".\data\manifests\split.csv" --output ".\artifacts"
```

Replace `PATH_TO_NEU-DET` with the local dataset directory.

The pipeline performs the following steps:

1. Loads training, validation, and testing image paths.
2. Validates and ingests images.
3. Parses the associated XML annotations.
4. Preprocesses images into grayscale representations.
5. Extracts 37 handcrafted image features.
6. Trains Random Forest and SVM classifiers.
7. Compares model performance using validation data.
8. Selects the best-performing model.
9. Evaluates the selected model on the held-out test set.
10. Evaluates inference using quantized input features.
11. Saves the trained model and evaluation results.

---

## 7. Main Model Evaluation

The current experiment selected the SVM classifier based on validation macro F1-score.

### Test Results

| Metric | Test Result |
|---|---:|
| Accuracy | 99.63% |
| Macro Precision | 99.64% |
| Macro Recall | 99.63% |
| Macro F1-score | 99.63% |

### Validation Comparison

| Model | Validation Accuracy |
|---|---:|
| Random Forest | 97.41% |
| SVM | 98.15% |

These results are from the current NEU-DET experiment and its held-out test split. They are not a guarantee of performance on other datasets or production images.

---

## 8. Feature Quantization

SurfaceGuard applies min-max linear quantization to the extracted input feature vectors.

- Original representation: floating-point values.
- Quantized representation: unsigned 8-bit integers (`uint8`).
- Quantization precision: 8 bits per feature.
- Quantized features are dequantized before being passed to the trained classifier.

In the current experiment, quantized-feature inference retained the same test accuracy of 99.63%.

**Important:** This demonstrates input-feature quantization, not quantization of SVM model parameters or a complete deployment-ready edge model.

---

## 9. Assignment 53 — Five-Unit Rubric Coverage

### Unit I — Object-Oriented Programming and Data Wrangling

Implemented in `unit1_oop.py`.

- Abstract base classes.
- Custom processor hierarchy.
- Processor factory pattern.
- Custom exception handling.
- CSV file input and output.
- Pandas relational joins.
- GroupBy aggregation.
- Pivot-based reshaping.

### Unit II — Statistical Modeling and Machine Learning

Implemented in `unit2_statistics.py`.

- Patsy formula-based design matrices.
- Categorical variables and interaction terms.
- Statsmodels OLS regression.
- Residual diagnostics, including Durbin-Watson and Jarque-Bera statistics.
- Scikit-learn Pipeline.
- StandardScaler and Logistic Regression.

The Unit II classifier is a metadata-based demonstration using annotation-related features. It is separate from the primary image-classification pipeline.

**Scope note:** ARIMA is not implemented because the NEU-DET dataset consists of static images and does not provide a suitable time-series structure.

### Unit III — NumPy and Numba

Implemented in `unit3_numpy_numba.py`.

- NumPy array strides.
- Zero-copy strided views.
- Broadcasting.
- Memory layout demonstrations.
- `reduceat`, `outer`, and `accumulate`.
- Numba `@vectorize`.
- Numba `@guvectorize`.

### Unit IV — Efficient Storage and Visualization

Implemented in `unit4_storage.py`.

- Structured NumPy arrays.
- Parallel Numba kernels using `@njit`.
- NumPy memory-mapped storage using `np.memmap`.
- HDF5 persistence using h5py.
- Multi-panel diagnostic visualizations.
- Seaborn and Matplotlib.

### Unit V — Distributed Processing and Deep Learning

Implemented in `unit5_spark_dl.py`.

- PySpark RDD transformations and actions.
- Spark DataFrame operations and aggregation.
- Catalyst execution-plan inspection.
- PyTorch neural-network training.
- Model and result persistence.

The Unit V neural network uses metadata-based features and is a separate demonstration, not the primary image classifier.

---

## 10. Running the Five Rubric Demonstrations

From the project root, execute:

```powershell
python .\scripts\run_rubric_demo.py
```

This runs all five unit demonstrations.

To execute Units I–IV without starting Spark:

```powershell
python .\scripts\run_rubric_demo.py --skip-spark
```

Generated demonstration outputs are saved in:

```text
artifacts/rubric/
```

The output directory contains reports, metrics, visualizations, storage files, Spark execution-plan information, and the PyTorch model.

---

## 11. Running the Tests

Run the automated test suite:

```bash
python -m pytest -v
```

Or use the shorter command:

```bash
python -m pytest -q
```

**Verified test result: 70 passed.**

---

## 12. Building the Python Wheel

The project supports Python wheel packaging.

Build the distributable wheel using:

```bash
python -m build --wheel
```

The generated wheel is saved inside:

```text
dist/
```

The submission includes:

`surfaceguard-0.1.0-py3-none-any.whl`

---

## 13. Generated Outputs

The main pipeline generates evaluation and model artifacts inside `artifacts/`.

The rubric demonstrations generate additional outputs inside `artifacts/rubric/`.

Examples include:

| Output | Description |
|---|---|
| `surfaceguard_model.joblib` | Trained model bundle and quantization parameters |
| `metrics.json` | Model evaluation metrics |
| `classification_report.txt` | Per-class classification metrics |
| `confusion_matrix.png` | Classification performance visualization |
| `unit1_groupby_summary.csv` | Unit I aggregation output |
| `unit2_ols_summary.txt` | Unit II regression summary |
| `unit3_numpy_results.npz` | Unit III NumPy results |
| `unit4_dataset.h5` | Unit IV HDF5 storage output |
| `unit4_diagnostic_dashboard.png` | Unit IV visualization |
| `unit5_catalyst_plan.txt` | Unit V Spark execution plan |
| `unit5_pytorch_model.pt` | Unit V PyTorch model |

---

## 14. Reproducibility Notes

- The NEU-DET dataset must be provided separately.
- The split manifest records training, validation, and testing assignments.
- Duplicate groups are kept together during splitting.
- Random seeds are specified in the model demonstrations where applicable.
- Generated reports, models, diagnostic plots, and rubric outputs are stored under `artifacts/`.
- Unit V requires Java in addition to Python dependencies.
- PySpark may display platform-specific Hadoop warnings on Windows; these do not necessarily indicate execution failure.

---

## 15. Scope and Limitations

- The primary implementation performs image-level, single-label classification using the dataset's filename class.
- It does not currently perform object detection or defect localization.
- XML annotations are parsed separately and are not used as the primary image-level training targets.
- Feature quantization applies to input feature vectors rather than model weights.
- Unit II and Unit V are metadata-based demonstrations, not image-based neural-network classifiers.
- ARIMA is not implemented.
- Evaluation results are specific to the current dataset split and experimental setup.

---

## 16. Future Improvements

- Integrate object-level defect localization.
- Explore CNN-based feature extraction.
- Implement model-weight quantization.
- Optimize inference for edge hardware.
- Evaluate on additional industrial surface datasets.
- Develop a real-time industrial inspection interface.

---

**Project:** SurfaceGuard AI  
**Folder:** Assignment  
**Assignment:** Advanced Python for Machine Learning — Assignment 53  
**Domain:** Machine Learning | Computer Vision | Industrial Quality Inspection  
**Language:** Python