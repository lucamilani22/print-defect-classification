"""Run frozen-image retrieval using a user-supplied manifest."""
import csv
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

from src.retrieval import predict


def run(config_path):
    import torch
    from PIL import Image
    from sklearn.metrics import f1_score
    from transformers import AutoImageProcessor, AutoModel

    config = tomllib.loads(config_path.read_text())
    manifest = (config_path.parent / config["manifest"]).resolve()
    groups = {"reference": [], "query": []}
    seen = set()
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            path = (manifest.parent / row[config["path_column"]]).resolve(strict=True)
            label = row[config["label_column"]].strip()
            if path in seen or not label:
                raise ValueError("Each image needs a unique path and a nonempty label")
            seen.add(path)
            groups[row[config["split_column"]]].append((path, label))
    if not all(groups.values()):
        raise ValueError("Include both reference and query rows")
    bank, query = groups.values()
    if {label for _, label in query} - {label for _, label in bank}:
        raise ValueError("Every query class needs a reference")
    device = config["device"]
    processor = AutoImageProcessor.from_pretrained(config["model"])
    model = AutoModel.from_pretrained(config["model"]).to(device).eval()
    size = config["batch_size"]
    if size < 1:
        raise ValueError("batch_size must be positive")

    @torch.inference_mode()
    def batches(rows):
        for start in range(0, len(rows), size):
            images = []
            for path, _ in rows[start:start + size]:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            inputs = processor(images=images, return_tensors="pt").to(device)
            yield model(**inputs).last_hidden_state[:, 0].cpu().float().numpy()

    features = np.concatenate(list(batches(bank)))
    labels = [label for _, label in bank]
    predictions = np.concatenate([
        predict(features, labels, batch, config["method"], config["beta"])
        for batch in batches(query)
    ])
    truth = [label for _, label in query]
    metrics = {"macro_f1": float(f1_score(truth, predictions, average="macro")),
               "query_count": len(query), "reference_count": len(bank)}
    output = config_path.parent / config["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
