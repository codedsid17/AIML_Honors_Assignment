# SurfaceGuard AI

### Industrial Steel Surface Defect Inspection & Edge Feature Quantization Pipeline



SurfaceGuard AI is a Python-based machine learning pipeline designed to classify surface defects in steel images from the NEU-DET dataset.



The project combines image ingestion, XML annotation parsing, image preprocessing, handcrafted feature extraction, machine learning model comparison, evaluation and 8-bit feature quantization.



## 1. Features



- Industrial image ingestion and validation.

- Corrupt image and resolution mismatch detection.

- Pascal VOC XML annotation parsing.

- Grayscale image preprocessing and normalization.

- Extraction of 37 handcrafted image features.

- Random Forest and Support Vector Machine (SVM) model training.

- Validation-based model selection.

- Classification metrics and confusion matrix generation.

- 8-bit min-max quantization of input feature vectors.

- Automated unit testing with pytest.



## 2. Dataset



This project uses the NEU Surface Defect Database (NEU-DET).



Dataset details:

- Total images: 1,800

- Image resolution: 200 Ã— 200 pixels

- Number of classes: 6



Defect categories:

1. Crazing

2. Inclusion

3. Patches

4. Pitted Surface

5. Rolled-in Scale

6. Scratches



### Dataset split



| Split | Images |

|---|---:|

| Training | 1,260 |

| Validation | 270 |

| Testing | 270 |

| **Total** | **1,800** |



The split manifest is stored at `data/manifests/split.csv`. Duplicate groups were kept together during splitting to reduce duplicate-related data leakage.



## 3. Technologies Used



- Python 3.12

- NumPy

- Pandas

- Pillow

- Matplotlib

- Scikit-learn

- Joblib

- Pytest



## 4. Project Structure



```text

SurfaceGuard/

â”‚

â”œâ”€â”€ src/

â”‚   â””â”€â”€ surfaceguard/

â”‚       â”œâ”€â”€ __init__.py

â”‚       â”œâ”€â”€ annotations.py

â”‚       â”œâ”€â”€ exceptions.py

â”‚       â”œâ”€â”€ features.py

â”‚       â”œâ”€â”€ ingestion.py

â”‚       â”œâ”€â”€ ml_pipeline.py

â”‚       â””â”€â”€ preprocessing.py

â”‚

â”œâ”€â”€ tests/

â”‚   â”œâ”€â”€ test_annotations.py

â”‚   â”œâ”€â”€ test_features.py

â”‚   â”œâ”€â”€ test_industrial_camera.py

â”‚   â””â”€â”€ test_preprocessing.py

â”‚

â”œâ”€â”€ data/

â”‚   â””â”€â”€ manifests/

â”‚       â””â”€â”€ split.csv

â”‚

â”œâ”€â”€ inspection/

â”œâ”€â”€ artifacts/

â”œâ”€â”€ scripts/

â”œâ”€â”€ pyproject.toml

â””â”€â”€ README.md

```



## 5. Installation



Clone the repository:



```bash

git clone YOUR_GITHUB_REPOSITORY_URL

cd SurfaceGuard

```



Create a virtual environment:



```bash

python -m venv .venv

```



Activate it on Windows PowerShell:



```powershell

.\.venv\\Scripts\\Activate.ps1

```



Install the project and development dependencies:



```bash

python -m pip install -e ".[dev]"

```



## 6. Running the Tests



Run the automated test suite:



```bash

python -m pytest -v

```



Current test result:



**70 passed**



## 7. Running the Machine Learning Pipeline



Place the NEU-DET dataset on your computer and provide its directory and the split manifest.



Example:



```powershell

python -m surfaceguard.ml_pipeline --dataset "PATH_TO_NEU-DET" --manifest ".\\data\\manifests\\split.csv" --output ".\\artifacts"

```



The pipeline performs the following steps:



1. Loads training, validation and testing images.

2. Validates and ingests the images.

3. Extracts handcrafted image features.

4. Trains Random Forest and SVM classifiers.

5. Compares validation performance.

6. Selects the best-performing model.

7. Evaluates the selected model on the test set.

8. Evaluates inference using quantized input features.

9. Saves the trained model and evaluation results.



## 8. Model Evaluation



The current experiment selected the SVM classifier based on validation macro F1-score.



| Metric | Test Result |

|---|---:|

| Accuracy | 99.63% |

| Macro Precision | 99.64% |

| Macro Recall | 99.63% |

| Macro F1-score | 99.63% |



Validation comparison:



| Model | Validation Accuracy |

|---|---:|

| Random Forest | 97.41% |

| SVM | 98.15% |



These results are from the current NEU-DET experiment and are not a guarantee of performance on other datasets or production images.



## 9. Feature Quantization



SurfaceGuard applies min-max linear quantization to the extracted input feature vectors.



- Original feature representation: floating point.

- Quantized representation: unsigned 8-bit integers (`uint8`).

- Quantization precision: 8 bits per feature.

- Quantized features are dequantized before being passed to the trained classifier.



In the current experiment, quantized-feature inference retained the same test accuracy of 99.63%.



**Note:** This demonstrates input-feature quantization, not quantization of the SVM model parameters or a complete deployment-ready edge model.



## 10. Generated Outputs



The pipeline generates the following files inside `artifacts/`:



| File | Description |

|---|---|

| `surfaceguard_model.joblib` | Trained model bundle and quantization parameters |

| `metrics.json` | Model evaluation metrics |

| `classification_report.txt` | Per-class precision, recall and F1-score |

| `confusion_matrix.png` | Visualization of classification performance |



## 11. Scope and Limitations



- The current implementation performs image-level, single-label classification using the dataset's filename class.

- It does not currently perform object detection or defect localization.

- XML annotations are parsed separately and are not used as the model's image-level training targets.

- Quantization currently applies to input feature vectors rather than model weights.

- Evaluation results are specific to the dataset split and experimental setup.



## 12. Future Improvements



- Integrate object-level defect localization.

- Explore CNN-based feature extraction.

- Implement model-weight quantization.

- Optimize inference for edge hardware.

- Evaluate on additional industrial surface datasets.

- Develop a real-time industrial inspection interface.



---



**Project:** SurfaceGuard AI  

**Domain:** Machine Learning | Computer Vision | Industrial Quality Inspection  

**Language:** Python


## Advanced Python for Machine Learning — Assignment 53

### Project Overview

SurfaceGuard AI is an industrial steel surface defect inspection and edge feature quantization pipeline developed using the NEU-DET dataset. It combines image ingestion, annotation parsing, preprocessing, handcrafted feature extraction, machine learning classification, and rubric demonstrations covering five advanced Python units.

### Dataset

The project uses the NEU-DET steel surface defect dataset, containing 1,800 images across six defect categories:

- Crazing
- Inclusion
- Patches
- Pitted surface
- Rolled-in scale
- Scratches

The dataset is not bundled with the submission. Place the dataset separately and use the generated split manifest at `data/manifests/split.csv`.

### Main Image Classification Pipeline

The primary image classification pipeline:

1. Validates image ingestion and image resolution.
2. Parses Pascal VOC XML annotations.
3. Converts images to grayscale and normalizes them.
4. Extracts 37 handcrafted image features.
5. Trains Random Forest and SVM classifiers.
6. Selects a model using validation macro F1.
7. Evaluates the selected model on the held-out test set.
8. Evaluates uint8 feature quantization.

**Recorded test performance:** 99.63% accuracy and 0.9963 macro F1 on the project's held-out test split. These are the recorded results from the current experiment, not a guarantee of performance on other datasets.

Feature quantization is applied to input feature vectors; this is not model-weight quantization.

### Five-Unit Rubric Coverage

**Unit I — Object-Oriented Programming and Data Wrangling**
- Abstract base classes and processor factory
- Custom exception handling
- CSV file input/output
- Pandas relational joins
- GroupBy aggregation and pivot reshaping

**Unit II — Statistical Modeling and Machine Learning**
- Patsy formula-based design matrices and interaction terms
- Statsmodels OLS regression and residual diagnostics
- Scikit-learn Pipeline with StandardScaler and Logistic Regression

The Unit II classifier is a metadata-based demonstration using annotation counts, not the primary image classifier.

**Unit III — NumPy and Numba**
- Array strides and zero-copy strided views
- Broadcasting and memory layout
- NumPy reduceat, outer, and accumulate operations
- Numba vectorize and guvectorize demonstrations

**Unit IV — Efficient Storage and Visualization**
- Structured NumPy arrays
- Parallel Numba kernel
- NumPy memory-mapped storage
- HDF5 persistence
- Multi-panel diagnostic visualization

**Unit V — Distributed Processing and Deep Learning**
- PySpark RDD transformations and actions
- Spark DataFrame aggregation
- Catalyst execution-plan inspection
- PyTorch neural-network training

The Unit V neural network is a metadata-based demonstration, not the primary image classifier.

### Installation

Create and activate a Python environment, then install the package:

```bash
python -m pip install .
```

Install the additional rubric dependencies:

```bash
python -m pip install ".[rubric]"
```

For development and testing:

```bash
python -m pip install ".[dev]"
```

Unit V requires Java and a working PySpark environment.

### Run the Main Image Pipeline

```bash
python -m surfaceguard.ml_pipeline --dataset PATH_TO_NEU_DET --manifest data/manifests/split.csv --output artifacts
```

Replace `PATH_TO_NEU_DET` with the local NEU-DET dataset directory.

### Run the Five Rubric Demonstrations

From the project root:

```bash
python scripts/run_rubric_demo.py
```

To run Units I–IV without starting Spark:

```bash
python scripts/run_rubric_demo.py --skip-spark
```

Generated outputs are saved in `artifacts/rubric/`.

### Run Tests

```bash
python -m pytest -q
```

The current verified test suite contains 70 passing tests.

### Build the Python Wheel

```bash
python -m build --wheel
```

The distributable wheel is generated in the `dist/` directory.

### Reproducibility Notes

- The dataset must be provided separately.
- The split manifest records the train, validation, and test assignments.
- Random seeds are specified in the model demonstrations where applicable.
- Generated reports, model artifacts, diagnostic plots, and rubric outputs are stored under `artifacts/`.
- PySpark Unit V requires Java in addition to Python dependencies.