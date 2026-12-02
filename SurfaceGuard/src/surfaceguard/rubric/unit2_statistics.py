from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import patsy
import statsmodels.formula.api as smf

from statsmodels.stats.stattools import (
    durbin_watson,
    jarque_bera
)

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


def run_unit2(manifest_path, output_dir):

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(manifest_path)

    df["n_boxes"] = pd.to_numeric(
        df["n_boxes"], errors="coerce"
    ).fillna(0)

    df["n_distinct_labels"] = pd.to_numeric(
        df["n_distinct_labels"], errors="coerce"
    ).fillna(1)

    df = df.dropna(subset=["filename_class"]).copy()

    # Patsy design matrix with categorical interactions.
    formula = (
        "n_boxes ~ C(filename_class) * C(split)"
    )

    y_matrix, X_matrix = patsy.dmatrices(
        formula,
        data=df,
        return_type="dataframe"
    )

    (output / "unit2_patsy_design.json").write_text(
        json.dumps({
            "formula": formula,
            "rows": int(X_matrix.shape[0]),
            "columns": list(X_matrix.columns)
        }, indent=4),
        encoding="utf-8"
    )

    # Statsmodels OLS.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ols_model = smf.ols(
            formula=formula,
            data=df
        ).fit()

    jb_stat, jb_pvalue, skew, kurtosis = jarque_bera(
        ols_model.resid
    )

    diagnostics = {
        "r_squared": float(ols_model.rsquared),
        "adjusted_r_squared": float(ols_model.rsquared_adj),
        "durbin_watson": float(
            durbin_watson(ols_model.resid)
        ),
        "jarque_bera_statistic": float(jb_stat),
        "jarque_bera_pvalue": float(jb_pvalue),
        "residual_skew": float(skew),
        "residual_kurtosis": float(kurtosis)
    }

    (output / "unit2_ols_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=4),
        encoding="utf-8"
    )

    (output / "unit2_ols_summary.txt").write_text(
        ols_model.summary().as_text(),
        encoding="utf-8"
    )

    # Leak-free Scikit-learn pipeline.
    features = df[
        ["n_boxes", "n_distinct_labels"]
    ].to_numpy(dtype=np.float64)

    encoder = LabelEncoder()

    labels = encoder.fit_transform(
        df["filename_class"].astype(str)
    )

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=1500,
            class_weight="balanced"
        ))
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    metrics = {
        "test_accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "training_samples": len(y_train),
        "testing_samples": len(y_test),
        "pipeline": [
            "StandardScaler",
            "LogisticRegression"
        ],
        "note": (
            "This is a metadata-based statistical demonstration, "
            "not the primary image classifier."
        )
    }

    (output / "unit2_metrics.json").write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8"
    )

    (output / "unit2_classification_report.txt").write_text(
        classification_report(y_test, predictions, zero_division=0),
        encoding="utf-8"
    )

    return {
        "patsy_columns": X_matrix.shape[1],
        **diagnostics,
        **metrics
    }

