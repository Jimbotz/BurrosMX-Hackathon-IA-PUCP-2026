"""Train the validated P17B MoE recipe and export one Kaggle prediction CSV."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from ronda8 import BASE, ROOT, RUNS

sys.path.insert(0, str(ROOT))
from modelo_p17b import CorridaP17B


TEACHERS = ("p17b_control_moe_s0", "p17b_control_warp_s0")
STUDENTS = ("p17b_distill_moe_s0", "p17b_distill_moe_s1")
TEACHER_PATH = RUNS / "p17b_teacher_full.npy"
OUTPUT = RUNS / "submission_p17b_moe_distill.csv"


def fit(name, family, seed, device, distilled=False):
    folder = RUNS / f"full_{name}"
    expected = ("DONE", "args.json", "model.pt", "stats.npz", "result.json", "test_pred.npy")
    if all((folder / filename).is_file() for filename in expected):
        return
    folder.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-u", "train/exp_r16.py", *BASE, "--name", folder.name, "--full",
           "--arch_r6", family, "--seed", str(seed), "--p17-method", "control",
           "--p17-decoder", "shared", "--device", device, "--threads", "3",
           "--bs", "8", "--predict_bs", "8"]
    if distilled:
        cmd += ["--distill_r10", str(TEACHER_PATH.relative_to(ROOT)), "--distill_alpha", ".5"]
    print("INICIO", folder.name, flush=True)
    with (folder / "console.log").open("a") as log:
        subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    if not all((folder / filename).is_file() for filename in expected):
        raise RuntimeError(f"Salida incompleta: {folder.name}")
    print("FIN", folder.name, flush=True)


def build_teacher(device):
    if TEACHER_PATH.exists():
        return
    with np.load(ROOT / "data/train.npz") as data:
        X, times = data["X"], data["times"].astype(str)
    teachers = [CorridaP17B(RUNS / f"full_{name}", dev=device) for name in TEACHERS]
    predictions = np.mean([model.predecir(X, times) for model in teachers], axis=0, dtype=np.float32)
    if predictions.shape != (len(X), 70, 35, 4) or not np.isfinite(predictions).all():
        raise ValueError("Predicciones del maestro no válidas")
    temporary = TEACHER_PATH.with_suffix(".tmp.npy")
    np.save(temporary, predictions)
    temporary.replace(TEACHER_PATH)


def validate(path):
    sample = pd.read_csv(ROOT / "data/sample_submission.csv")
    result = pd.read_csv(path)
    if (result.shape != (646800, 5) or list(result.columns) != ["id", "RH", "T", "U", "V"]
            or not result.id.equals(sample.id) or not result.id.is_unique
            or not np.isfinite(result.iloc[:, 1:].to_numpy()).all()
            or not result.RH.between(0, 100).all()):
        raise ValueError(f"Formato de submission no válido: {path}")
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu", "mps"])
    parser.add_argument("--validate", type=Path)
    args = parser.parse_args()
    if args.validate:
        print("CSV válido. SHA-256", validate(args.validate))
        return
    for name, family in zip(TEACHERS, ("moe", "warp")):
        fit(name, family, 0, args.device)
    build_teacher(args.device)
    for seed, name in enumerate(STUDENTS):
        fit(name, "moe", seed, args.device, distilled=True)
    temporary = OUTPUT.with_suffix(".tmp")
    subprocess.run([sys.executable, "train/promedio.py", "--names", *STUDENTS,
                    "--csv", str(temporary)], cwd=ROOT, check=True)
    checksum = validate(temporary)
    temporary.replace(OUTPUT)
    metadata = {"file": OUTPUT.name, "rows": 646800, "columns": ["id", "RH", "T", "U", "V"],
                "sha256": checksum, "teachers": TEACHERS, "students": STUDENTS,
                "student_weights": [0.5, 0.5]}
    OUTPUT.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    print("CSV válido", OUTPUT, checksum, flush=True)


if __name__ == "__main__":
    main()
