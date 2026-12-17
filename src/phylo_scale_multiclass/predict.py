import csv

import numpy as np
import pandas as pd
import torch

from .dataset import transform_abundance
from .io_utils import read_abundance, read_json
from .metrics import CLASS_NAMES
from .model import predict_proba
from .train import build_model


def predict(args):
    if args.batch_size < 1:
        raise ValueError("Prediction batch size must be positive.")
    completion_path = args.run_dir / "COMPLETE.json"
    if not completion_path.is_file():
        raise ValueError("The run is incomplete: COMPLETE.json is missing.")
    folds = read_json(completion_path)["folds"]
    if len(folds) == 1:
        if args.fold is not None and args.fold != folds[0]:
            raise ValueError("This run has only one trained model, from fold 1.")
        model_dir = args.run_dir / "model"
    elif args.fold in folds:
        model_dir = args.run_dir / f"fold_{args.fold}"
    else:
        raise ValueError("Choose a trained --fold explicitly for five-fold runs.")

    abundance = read_abundance(args.abundance)
    prepared = args.run_dir / "prepared"
    features = pd.read_csv(
        prepared / "otu_names.txt", header=None, dtype=str, keep_default_na=False
    ).iloc[:, 0].tolist()
    missing = sorted(set(features) - set(abundance.columns))
    extra = sorted(set(abundance.columns) - set(features))
    if missing or extra:
        raise ValueError(f"Prediction features differ from training: missing={missing[:10]}, extra={extra[:10]}")
    device = torch.device(args.device)
    checkpoint = torch.load(model_dir / "best_model.pth", map_location=device, weights_only=True)
    if checkpoint["class_names"] != CLASS_NAMES:
        raise ValueError("Checkpoint class order does not match the five-class model.")
    cfg = checkpoint["config"]
    model = build_model(cfg, prepared, device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    values = abundance[features].to_numpy(dtype=np.float32)
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(values), args.batch_size):
            x = np.stack([
                transform_abundance(row, cfg["abundance_transform"])
                for row in values[start:start + args.batch_size]
            ])
            probabilities.extend(predict_proba(model(torch.from_numpy(x).to(device))).cpu().tolist())
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sample_id", "pred_class", *(f"prob_{name}" for name in CLASS_NAMES)))
        for sample_id, row in zip(abundance.index, probabilities):
            writer.writerow((sample_id, CLASS_NAMES[int(np.argmax(row))], *row))
    print(f"Saved {len(probabilities)} predictions to: {args.output}")
