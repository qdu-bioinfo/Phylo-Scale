import csv
import json

import numpy as np
import pandas as pd


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_samples(path, *, unique_ids=True):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        if "sample_id" not in header:
            raise ValueError(f"{path}: missing sample_id column.")
        if len(set(header)) != len(header) or any(not name.strip() for name in header):
            raise ValueError(f"{path}: blank or duplicate header.")
        for row in reader:
            if row and len(row) != len(header):
                raise ValueError(f"{path}: row {reader.line_num} does not match the header.")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if frame.empty or frame.sample_id.str.strip().eq("").any():
        raise ValueError(f"{path}: expected nonempty sample IDs.")
    if unique_ids and frame.sample_id.duplicated().any():
        raise ValueError(f"{path}: duplicate sample IDs.")
    return frame


def read_abundance(path):
    frame = read_samples(path).set_index("sample_id")
    if frame.shape[1] < 2:
        raise ValueError(f"{path}: expected at least two abundance features.")
    values = frame.apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float32)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{path}: abundances must be finite and nonnegative.")
    return pd.DataFrame(values, index=frame.index, columns=frame.columns)


def read_labels(path, ids, class_names):
    labels = read_samples(path).set_index("sample_id")
    if list(labels.columns) != ["label"] or set(labels.index) != set(ids):
        raise ValueError("Labels CSV must have sample_id,label and match the abundance sample IDs.")
    labels = labels.loc[ids, "label"]
    class_to_id = {name: k for k, name in enumerate(class_names)}
    if set(labels) == set(class_to_id):
        return labels.map(class_to_id)
    if set(labels) == {str(k) for k in class_to_id.values()}:
        return labels.astype(int)
    raise ValueError(f"Expected all five labels {', '.join(class_names)}, or codes 0 through 4.")
