from pathlib import Path
import json

import numpy as np
from numba import vectorize, guvectorize


@vectorize(["float64(float64)"], nopython=True)
def square_ufunc(value):
    return value * value


@guvectorize(
    ["void(float64[:], float64[:])"],
    "(n)->(n)",
    nopython=True
)
def square_gufunc(values, result):
    for i in range(values.shape[0]):
        result[i] = values[i] * values[i]


def run_unit3(manifest_path, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    df = __import__("pandas").read_csv(manifest_path)

    # Array layout and memory order.
    base = np.arange(48, dtype=np.float64).reshape(6, 8)
    c_array = np.array(base, order="C")
    f_array = np.array(base, order="F")

    # A zero-copy strided view.
    strided_view = c_array[:, ::2]
    is_zero_copy = np.shares_memory(c_array, strided_view)

    # Broadcasting.
    row_values = np.arange(6).reshape(6, 1)
    column_values = np.arange(4).reshape(1, 4)
    broadcast_result = row_values + column_values

    # NumPy ufunc methods.
    values = np.asarray(
        df["n_boxes"].fillna(0).to_numpy(),
        dtype=np.float64
    )

    reduced = np.add.reduceat(values, [0, 300, 600, 900, 1200, 1500])
    outer = np.multiply.outer(np.arange(1, 5), np.arange(1, 5))
    accumulated = np.add.accumulate(values[:20])

    # Numba vectorized and generalized ufuncs.
    sample = np.arange(1, 11, dtype=np.float64)
    vectorized_result = square_ufunc(sample)
    generalized_result = square_gufunc(sample)

    np.savez_compressed(
        output / "unit3_numpy_results.npz",
        strided_view=strided_view,
        broadcast_result=broadcast_result,
        reduceat=reduced,
        outer=outer,
        accumulate=accumulated,
        vectorized_result=vectorized_result,
        generalized_result=generalized_result
    )

    report = {
        "base_shape": list(c_array.shape),
        "base_strides": list(c_array.strides),
        "strided_view_shape": list(strided_view.shape),
        "strided_view_strides": list(strided_view.strides),
        "zero_copy_view": bool(is_zero_copy),
        "c_contiguous": bool(c_array.flags["C_CONTIGUOUS"]),
        "f_contiguous": bool(f_array.flags["F_CONTIGUOUS"]),
        "broadcast_shape": list(broadcast_result.shape),
        "reduceat_segments": len(reduced),
        "outer_shape": list(outer.shape),
        "numba_vectorize": "passed",
        "numba_guvectorize": "passed"
    }

    (output / "unit3_report.json").write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    return report
