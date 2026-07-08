#!/usr/bin/env python3
"""
Training pipeline for IASC historical target data.

The detector in iasc_asteroid_finder.py remains the first-stage source finder.
This script builds a supervised second-stage classifier from historical team and
official target reports:

1. Extract the shared IASC archive and nested formal image-set zips.
2. Parse target IDs and MPC observation lines from PDF/TXT reports.
3. Run the existing finder over the extracted FITS image sets.
4. Match generated tracklets to historical target observations.
5. Split examples by image set into train/val/test.
6. Train a small numpy logistic classifier and save a JSON model.

The classifier is intentionally lightweight and reproducible. It is designed to
improve precision after the rule-based finder, not replace the astrometric
workflow.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    from pypdf import PdfReader
except Exception:  # pragma: no cover - optional dependency warning at runtime
    PdfReader = None


TARGET_RE = re.compile(r"\b[A-Z]{2,4}\d{4}\b")
DATASET_RE = re.compile(r"\b([A-Z]{1,4}\d{1,4}[_\-. ]?p\d{1,3})\b", re.IGNORECASE)
MPC_OBS_RE = re.compile(
    r"^\s*([A-Z]{2,4}\d{4})\s+"
    r"C(\d{4})\s+(\d{2})\s+(\d{2}\.\d{5,6})"
    r"(\d{2})\s+(\d{2})\s+(\d{2}\.\d+)"
    r"([+-]\d{2})\s+(\d{2})\s+(\d{2}\.\d+)"
)

FEATURE_COLUMNS = [
    "score",
    "fit_rms_px",
    "speed_px_hr",
    "mean_snr",
    "min_snr",
    "track_span_px",
    "mag_span",
    "median_radius_px",
    "median_positive_pixels",
    "obs_count",
    "angle_sin",
    "angle_cos",
    "has_large_motion_exception",
    "has_large_motion_recovered",
    "has_direction_consistent",
]


@dataclass
class Observation:
    target_id: str
    ra_deg: float
    dec_deg: float
    source_file: str
    dataset: str = ""
    raw_line: str = ""


@dataclass
class TargetRecord:
    target_id: str
    dataset: str = ""
    team_seen: bool = False
    official_seen: bool = False
    source_files: List[str] = field(default_factory=list)
    observations: List[Observation] = field(default_factory=list)


@dataclass
class CandidateTrack:
    dataset: str
    designation: str
    rows: List[Dict[str, str]]
    source_csv: str

    @property
    def notes(self) -> str:
        return self.rows[0].get("notes", "") if self.rows else ""


def normalize_dataset_name(text: str) -> str:
    text = text.strip().replace("-", "_").replace(".", "_").replace(" ", "_")
    return re.sub(r"_+", "_", text).upper()


def safe_extract_zip(zip_path: Path, dest: Path) -> None:
    validate_zip_file(zip_path)
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if not str(target).startswith(str(dest.resolve())):
                raise RuntimeError(f"Unsafe zip member path: {member.filename}")
        zf.extractall(dest)


def validate_zip_file(zip_path: Path) -> None:
    if not zip_path.exists():
        raise FileNotFoundError(f"Archive not found: {zip_path}")
    with zip_path.open("rb") as f:
        head = f.read(4)
        f.seek(0, 2)
        size = f.tell()
        tail_size = min(size, 65557)
        f.seek(max(0, size - tail_size))
        tail = f.read(tail_size)
    if head != b"PK\x03\x04":
        raise RuntimeError(f"{zip_path} does not start with a ZIP local-file header.")
    if b"PK\x05\x06" not in tail and b"PK\x06\x06" not in tail:
        raise RuntimeError(
            f"{zip_path} looks truncated: ZIP end-of-central-directory record was not found. "
            "Please re-download or re-export the archive, then replace the file in training_data/raw/."
        )


def read_pdf_text(path: Path) -> str:
    if PdfReader is None:
        return ""
    try:
        reader = PdfReader(str(path))
        chunks: List[str] = []
        for page in reader.pages:
            chunks.append(page.extract_text() or "")
        return "\n".join(chunks)
    except Exception as exc:
        print(f"Warning: could not read PDF text from {path}: {exc}")
        return ""


def read_document_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return read_pdf_text(path)
    if path.suffix.lower() in {".txt", ".csv", ".md"}:
        try:
            return path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            return path.read_text(errors="ignore")
    return ""


def classify_document(path: Path) -> str:
    name = path.name.lower()
    official_terms = [
        "official",
        "verified",
        "verification",
        "confirmed",
        "preliminary",
        "released",
        "approval",
        "approved",
        "authority",
        "核实",
        "官方",
        "确认",
        "发布",
    ]
    team_terms = [
        "team",
        "submission",
        "summary",
        "self",
        "疑似",
        "汇总",
        "提交",
        "截图",
        "小组",
    ]
    if any(term in name for term in official_terms):
        return "official"
    if any(term in name for term in team_terms):
        return "team"
    return "unknown"


def ra_to_deg(hh: str, mm: str, ss: str) -> float:
    return (float(hh) + float(mm) / 60.0 + float(ss) / 3600.0) * 15.0


def dec_to_deg(dd: str, mm: str, ss: str) -> float:
    sign = -1.0 if dd.startswith("-") else 1.0
    return sign * (abs(float(dd)) + float(mm) / 60.0 + float(ss) / 3600.0)


def angular_sep_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    ra1_rad = math.radians(ra1)
    dec1_rad = math.radians(dec1)
    ra2_rad = math.radians(ra2)
    dec2_rad = math.radians(dec2)
    cosd = (
        math.sin(dec1_rad) * math.sin(dec2_rad)
        + math.cos(dec1_rad) * math.cos(dec2_rad) * math.cos(ra1_rad - ra2_rad)
    )
    cosd = max(-1.0, min(1.0, cosd))
    return math.degrees(math.acos(cosd)) * 3600.0


def nearby_dataset_in_text(line: str, current: str = "") -> str:
    match = DATASET_RE.search(line)
    if match:
        return normalize_dataset_name(match.group(1))
    return current


def parse_targets_from_document(path: Path, kind: str) -> Dict[Tuple[str, str], TargetRecord]:
    text = read_document_text(path)
    records: Dict[Tuple[str, str], TargetRecord] = {}
    current_dataset = ""
    if not text.strip():
        return records

    for line in text.splitlines():
        current_dataset = nearby_dataset_in_text(line, current_dataset)
        obs_match = MPC_OBS_RE.match(line)
        if obs_match:
            target_id = obs_match.group(1)
            dataset = current_dataset
            ra = ra_to_deg(obs_match.group(5), obs_match.group(6), obs_match.group(7))
            dec = dec_to_deg(obs_match.group(8), obs_match.group(9), obs_match.group(10))
            key = (target_id, dataset)
            rec = records.setdefault(key, TargetRecord(target_id=target_id, dataset=dataset))
            rec.source_files.append(str(path))
            rec.observations.append(
                Observation(
                    target_id=target_id,
                    ra_deg=ra,
                    dec_deg=dec,
                    source_file=str(path),
                    dataset=dataset,
                    raw_line=line.strip(),
                )
            )
            if kind == "official":
                rec.official_seen = True
            elif kind == "team":
                rec.team_seen = True
            continue

        for target_id in TARGET_RE.findall(line):
            dataset = current_dataset
            key = (target_id, dataset)
            rec = records.setdefault(key, TargetRecord(target_id=target_id, dataset=dataset))
            rec.source_files.append(str(path))
            if kind == "official":
                rec.official_seen = True
            elif kind == "team":
                rec.team_seen = True

    return records


def merge_target_records(records: Iterable[TargetRecord]) -> Dict[Tuple[str, str], TargetRecord]:
    merged: Dict[Tuple[str, str], TargetRecord] = {}
    official_ids_without_dataset: set[str] = set()
    official_keys: set[Tuple[str, str]] = set()
    for rec in records:
        if rec.official_seen:
            if rec.dataset:
                official_keys.add((rec.target_id, rec.dataset))
            else:
                official_ids_without_dataset.add(rec.target_id)
        key = (rec.target_id, rec.dataset)
        out = merged.setdefault(key, TargetRecord(target_id=rec.target_id, dataset=rec.dataset))
        out.team_seen = out.team_seen or rec.team_seen
        out.official_seen = out.official_seen or rec.official_seen
        out.source_files.extend(rec.source_files)
        out.observations.extend(rec.observations)

    for rec in merged.values():
        if rec.target_id in official_ids_without_dataset or (rec.target_id, rec.dataset) in official_keys:
            rec.official_seen = True
        rec.source_files = sorted(set(rec.source_files))
    return merged


def parse_report_documents(extracted_root: Path, prepared_root: Path) -> Path:
    doc_paths = [
        p
        for p in extracted_root.rglob("*")
        if p.is_file() and p.suffix.lower() in {".pdf", ".txt", ".csv", ".md"}
    ]
    all_records: List[TargetRecord] = []
    doc_index_rows: List[Dict[str, str]] = []
    for path in doc_paths:
        kind = classify_document(path)
        records = parse_targets_from_document(path, kind)
        all_records.extend(records.values())
        doc_index_rows.append(
            {
                "path": str(path),
                "kind": kind,
                "target_records": str(len(records)),
                "pdf_text_available": str(path.suffix.lower() != ".pdf" or PdfReader is not None),
            }
        )

    prepared_root.mkdir(parents=True, exist_ok=True)
    doc_index_path = prepared_root / "document_index.csv"
    with doc_index_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "kind", "target_records", "pdf_text_available"])
        writer.writeheader()
        writer.writerows(doc_index_rows)

    merged = merge_target_records(all_records)
    labels_path = prepared_root / "target_labels.csv"
    with labels_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "target_id",
                "dataset",
                "team_seen",
                "official_seen",
                "observation_count",
                "source_files",
            ],
        )
        writer.writeheader()
        for rec in sorted(merged.values(), key=lambda r: (r.dataset, r.target_id)):
            writer.writerow(
                {
                    "target_id": rec.target_id,
                    "dataset": rec.dataset,
                    "team_seen": int(rec.team_seen),
                    "official_seen": int(rec.official_seen),
                    "observation_count": len(rec.observations),
                    "source_files": ";".join(rec.source_files),
                }
            )

    obs_path = prepared_root / "target_observations.csv"
    with obs_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["target_id", "dataset", "ra_deg", "dec_deg", "source_file", "raw_line"],
        )
        writer.writeheader()
        for rec in sorted(merged.values(), key=lambda r: (r.dataset, r.target_id)):
            for obs in rec.observations:
                writer.writerow(
                    {
                        "target_id": obs.target_id,
                        "dataset": obs.dataset,
                        "ra_deg": f"{obs.ra_deg:.8f}",
                        "dec_deg": f"{obs.dec_deg:.8f}",
                        "source_file": obs.source_file,
                        "raw_line": obs.raw_line,
                    }
                )
    return labels_path


def extract_archive_tree(archive: Optional[Path], extracted_root: Path, image_sets_root: Path) -> None:
    if archive:
        if not archive.exists():
            raise FileNotFoundError(f"Archive not found: {archive}")
        print(f"Extracting main archive: {archive}")
        if extracted_root.exists():
            shutil.rmtree(extracted_root)
        safe_extract_zip(archive, extracted_root)

    image_sets_root.mkdir(parents=True, exist_ok=True)
    formal_zips = [p for p in extracted_root.rglob("*.zip") if "formal" in p.name.lower()]
    for zip_path in formal_zips:
        date_name = zip_path.parent.parent.name if zip_path.parent.name else zip_path.stem
        dest = image_sets_root / date_name
        print(f"Extracting image-set archive: {zip_path} -> {dest}")
        safe_extract_zip(zip_path, dest)


def has_fits_files(path: Path) -> bool:
    return any(p.suffix.lower() in {".fit", ".fits", ".fts"} for p in path.iterdir() if p.is_file())


def find_image_set_dirs(root: Path) -> List[Path]:
    if not root.exists():
        return []
    return sorted([p for p in root.rglob("*") if p.is_dir() and has_fits_files(p)])


def write_image_set_index(image_sets_root: Path, prepared_root: Path) -> Path:
    rows = []
    for path in find_image_set_dirs(image_sets_root):
        fits_count = sum(1 for p in path.iterdir() if p.suffix.lower() in {".fit", ".fits", ".fts"})
        rows.append(
            {
                "dataset": normalize_dataset_name(path.name),
                "path": str(path),
                "fits_count": fits_count,
            }
        )
    prepared_root.mkdir(parents=True, exist_ok=True)
    out = prepared_root / "image_set_index.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "path", "fits_count"])
        writer.writeheader()
        writer.writerows(rows)
    return out


def run_finder(image_sets_root: Path, finder_output: Path, prefix: str) -> None:
    script = Path(__file__).with_name("iasc_asteroid_finder.py")
    cmd = [
        sys.executable,
        str(script),
        "--root",
        str(image_sets_root),
        "--output",
        str(finder_output),
        "--prefix",
        prefix,
        "--known",
        "off",
        "--orbit-backend",
        "none",
        "--no-submission-doc",
    ]
    print("Running finder:")
    print(" ".join(f'"{part}"' if " " in part else part for part in cmd))
    subprocess.run(cmd, check=True)


def read_target_records(prepared_root: Path) -> Dict[Tuple[str, str], TargetRecord]:
    labels_path = prepared_root / "target_labels.csv"
    obs_path = prepared_root / "target_observations.csv"
    records: Dict[Tuple[str, str], TargetRecord] = {}
    if labels_path.exists():
        with labels_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (row["target_id"], row.get("dataset", ""))
                records[key] = TargetRecord(
                    target_id=row["target_id"],
                    dataset=row.get("dataset", ""),
                    team_seen=row.get("team_seen", "0") == "1",
                    official_seen=row.get("official_seen", "0") == "1",
                    source_files=row.get("source_files", "").split(";") if row.get("source_files") else [],
                )
    if obs_path.exists():
        with obs_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (row["target_id"], row.get("dataset", ""))
                rec = records.setdefault(key, TargetRecord(target_id=row["target_id"], dataset=row.get("dataset", "")))
                rec.observations.append(
                    Observation(
                        target_id=row["target_id"],
                        dataset=row.get("dataset", ""),
                        ra_deg=float(row["ra_deg"]),
                        dec_deg=float(row["dec_deg"]),
                        source_file=row.get("source_file", ""),
                        raw_line=row.get("raw_line", ""),
                    )
                )
    return records


def load_candidate_tracks(finder_output: Path) -> List[CandidateTrack]:
    tracks: List[CandidateTrack] = []
    for csv_path in sorted(finder_output.rglob("*_candidates.csv")):
        dataset = normalize_dataset_name(csv_path.parent.name)
        grouped: Dict[str, List[Dict[str, str]]] = {}
        with csv_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                designation = row.get("designation", "") or f"rejected_{len(grouped)}"
                grouped.setdefault(designation, []).append(row)
        for designation, rows in grouped.items():
            tracks.append(CandidateTrack(dataset=dataset, designation=designation, rows=rows, source_csv=str(csv_path)))
    return tracks


def track_mean_match_arcsec(track: CandidateTrack, record: TargetRecord) -> float:
    if not track.rows or not record.observations:
        return float("inf")
    distances: List[float] = []
    obs = record.observations
    for idx, row in enumerate(track.rows):
        ra = float(row["ra_deg"])
        dec = float(row["dec_deg"])
        if idx < len(obs):
            distances.append(angular_sep_arcsec(ra, dec, obs[idx].ra_deg, obs[idx].dec_deg))
        else:
            distances.append(min(angular_sep_arcsec(ra, dec, o.ra_deg, o.dec_deg) for o in obs))
    return float(sum(distances) / max(1, len(distances)))


def match_track_to_label(
    track: CandidateTrack,
    records: Dict[Tuple[str, str], TargetRecord],
    max_arcsec: float,
) -> Tuple[Optional[TargetRecord], float]:
    candidates = [
        rec
        for rec in records.values()
        if rec.observations and (not rec.dataset or rec.dataset == track.dataset)
    ]
    best: Optional[TargetRecord] = None
    best_sep = float("inf")
    for rec in candidates:
        sep = track_mean_match_arcsec(track, rec)
        if sep < best_sep:
            best = rec
            best_sep = sep
    if best is not None and best_sep <= max_arcsec:
        return best, best_sep
    return None, best_sep


def stable_split(dataset: str) -> str:
    value = int(hashlib.sha1(dataset.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    if value < 0.70:
        return "train"
    if value < 0.85:
        return "val"
    return "test"


def float_field(row: Dict[str, str], name: str, default: float = 0.0) -> float:
    try:
        return float(row.get(name, "") or default)
    except ValueError:
        return default


def features_for_track(track: CandidateTrack) -> Dict[str, float]:
    first = track.rows[0]
    notes = first.get("notes", "")
    angle = math.radians(float_field(first, "motion_angle_deg"))
    return {
        "score": float_field(first, "score"),
        "fit_rms_px": float_field(first, "fit_rms_px", 99.0),
        "speed_px_hr": float_field(first, "speed_px_hr"),
        "mean_snr": float_field(first, "mean_snr", np.mean([float_field(r, "snr") for r in track.rows])),
        "min_snr": float_field(first, "min_snr", min(float_field(r, "snr") for r in track.rows)),
        "track_span_px": float_field(first, "track_span_px"),
        "mag_span": float_field(first, "mag_span", 99.0),
        "median_radius_px": float_field(first, "median_radius_px"),
        "median_positive_pixels": float_field(first, "median_positive_pixels"),
        "obs_count": float(len(track.rows)),
        "angle_sin": math.sin(angle),
        "angle_cos": math.cos(angle),
        "has_large_motion_exception": float("large_motion_direction_exception" in notes),
        "has_large_motion_recovered": float("large_motion_recovered" in notes),
        "has_direction_consistent": float("direction_consistent" in notes),
    }


def build_training_examples(
    finder_output: Path,
    prepared_root: Path,
    max_match_arcsec: float,
    include_unmatched_negatives: bool,
) -> Path:
    records = read_target_records(prepared_root)
    tracks = load_candidate_tracks(finder_output)
    rows: List[Dict[str, str]] = []
    for track in tracks:
        matched, sep = match_track_to_label(track, records, max_match_arcsec)
        if matched is None and not include_unmatched_negatives:
            continue
        label = 1 if matched and matched.official_seen else 0
        feature_values = features_for_track(track)
        out: Dict[str, str] = {
            "dataset": track.dataset,
            "split": stable_split(track.dataset),
            "designation": track.designation,
            "source_csv": track.source_csv,
            "matched_target_id": matched.target_id if matched else "",
            "match_sep_arcsec": f"{sep:.3f}" if math.isfinite(sep) else "",
            "team_seen": str(int(bool(matched and matched.team_seen))),
            "official_seen": str(int(bool(matched and matched.official_seen))),
            "label": str(label),
            "notes": track.notes,
        }
        for name in FEATURE_COLUMNS:
            out[name] = f"{feature_values[name]:.8g}"
        rows.append(out)

    out_path = prepared_root / "tracklet_training_examples.csv"
    fieldnames = [
        "dataset",
        "split",
        "designation",
        "source_csv",
        "matched_target_id",
        "match_sep_arcsec",
        "team_seen",
        "official_seen",
        "label",
        "notes",
        *FEATURE_COLUMNS,
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def load_examples(path: Path) -> Tuple[List[Dict[str, str]], np.ndarray, np.ndarray]:
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    if not rows:
        return rows, np.zeros((0, len(FEATURE_COLUMNS))), np.zeros((0,))
    x = np.array([[float(row[name]) for name in FEATURE_COLUMNS] for row in rows], dtype=np.float64)
    y = np.array([float(row["label"]) for row in rows], dtype=np.float64)
    return rows, x, y


def fit_logistic_classifier(
    x: np.ndarray,
    y: np.ndarray,
    epochs: int,
    learning_rate: float,
    l2: float,
) -> Dict[str, object]:
    if x.shape[0] == 0:
        raise RuntimeError("No training examples found.")
    if len(set(y.tolist())) < 2:
        raise RuntimeError("Training labels contain only one class; need both official and rejected examples.")

    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-6] = 1.0
    xs = (x - mean) / std
    weights = np.zeros(xs.shape[1], dtype=np.float64)
    bias = 0.0
    positive_weight = float((len(y) - y.sum()) / max(y.sum(), 1.0))
    sample_weight = np.where(y > 0.5, positive_weight, 1.0)

    for _ in range(epochs):
        logits = xs @ weights + bias
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))
        err = (probs - y) * sample_weight
        denom = max(1.0, sample_weight.sum())
        grad_w = (xs.T @ err) / denom + l2 * weights
        grad_b = float(err.sum() / denom)
        weights -= learning_rate * grad_w
        bias -= learning_rate * grad_b

    return {
        "feature_columns": FEATURE_COLUMNS,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "weights": weights.tolist(),
        "bias": bias,
    }


def predict_proba(model: Dict[str, object], x: np.ndarray) -> np.ndarray:
    if x.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64)
    mean = np.array(model["mean"], dtype=np.float64)
    std = np.array(model["std"], dtype=np.float64)
    weights = np.array(model["weights"], dtype=np.float64)
    bias = float(model["bias"])
    xs = (x - mean) / std
    logits = xs @ weights + bias
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))


def metrics_at_threshold(y: np.ndarray, p: np.ndarray, threshold: float) -> Dict[str, float]:
    pred = p >= threshold
    truth = y > 0.5
    tp = int(np.sum(pred & truth))
    fp = int(np.sum(pred & ~truth))
    tn = int(np.sum(~pred & ~truth))
    fn = int(np.sum(~pred & truth))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def choose_threshold(y: np.ndarray, p: np.ndarray, recall_floor: float) -> float:
    if y.shape[0] == 0:
        return 0.5
    best = (0.5, -1.0, -1.0, -1.0)
    for threshold in np.linspace(0.05, 0.95, 91):
        m = metrics_at_threshold(y, p, float(threshold))
        if m["recall"] >= recall_floor:
            score = (m["precision"], m["f1"], float(threshold))
        else:
            score = (m["recall"] - recall_floor, m["f1"], float(threshold))
        if score > (best[1], best[2], best[3]):
            best = (float(threshold), score[0], score[1], score[2])
    return best[0]


def train_and_evaluate(
    examples_path: Path,
    model_path: Path,
    report_path: Path,
    epochs: int,
    learning_rate: float,
    l2: float,
    recall_floor: float,
) -> None:
    rows, x, y = load_examples(examples_path)
    if not rows:
        raise RuntimeError(f"No examples in {examples_path}")

    train_idx = np.array([i for i, row in enumerate(rows) if row["split"] == "train"], dtype=int)
    val_idx = np.array([i for i, row in enumerate(rows) if row["split"] == "val"], dtype=int)
    test_idx = np.array([i for i, row in enumerate(rows) if row["split"] == "test"], dtype=int)
    if train_idx.size == 0:
        raise RuntimeError("No train split examples. Check dataset names and labels.")
    if val_idx.size == 0:
        val_idx = train_idx

    model = fit_logistic_classifier(x[train_idx], y[train_idx], epochs, learning_rate, l2)
    val_probs = predict_proba(model, x[val_idx])
    threshold = choose_threshold(y[val_idx], val_probs, recall_floor)
    model["threshold"] = threshold
    model["training_examples"] = int(train_idx.size)
    model["validation_examples"] = int(val_idx.size)
    model["test_examples"] = int(test_idx.size)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text(json.dumps(model, indent=2), encoding="utf-8")

    report_rows = []
    for split_name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        probs = predict_proba(model, x[idx])
        m = metrics_at_threshold(y[idx], probs, threshold)
        m["split"] = split_name
        m["examples"] = int(idx.size)
        report_rows.append(m)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "examples", "threshold", "tp", "fp", "tn", "fn", "precision", "recall", "f1"],
        )
        writer.writeheader()
        writer.writerows(report_rows)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare and train IASC target classifier")
    parser.add_argument("--archive", default=None, help="Historical IASC zip archive, e.g. training_data/raw/IASC info.zip")
    parser.add_argument("--work-root", default="training_data", help="Working folder for extracted data and generated tables")
    parser.add_argument("--finder-output", default=None, help="Finder output folder; default: <work-root>/finder_outputs")
    parser.add_argument("--model-out", default="trained_models/iasc_tracklet_classifier.json")
    parser.add_argument("--prefix", default="TRN", help="Temporary designation prefix for finder runs")
    parser.add_argument("--prepare-only", action="store_true", help="Only extract and parse labels")
    parser.add_argument("--run-finder", action="store_true", help="Run iasc_asteroid_finder.py over extracted image sets")
    parser.add_argument("--train-only", action="store_true", help="Use existing prepared tables and finder outputs")
    parser.add_argument("--include-unmatched-negatives", action="store_true", help="Treat unmatched finder candidates as negatives")
    parser.add_argument("--max-match-arcsec", type=float, default=8.0)
    parser.add_argument("--epochs", type=int, default=2500)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=0.001)
    parser.add_argument("--recall-floor", type=float, default=0.95)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    project_root = Path(__file__).resolve().parent
    work_root = (project_root / args.work_root).resolve()
    archive = Path(args.archive).resolve() if args.archive else None
    extracted_root = work_root / "extracted"
    image_sets_root = work_root / "image_sets"
    prepared_root = work_root / "prepared"
    finder_output = Path(args.finder_output).resolve() if args.finder_output else work_root / "finder_outputs"
    model_path = (project_root / args.model_out).resolve()
    report_path = model_path.with_name(model_path.stem + "_evaluation.csv")

    if PdfReader is None:
        print("Warning: pypdf is not installed; PDF target parsing will be skipped.")

    if not args.train_only:
        extract_archive_tree(archive, extracted_root, image_sets_root)
        index_path = write_image_set_index(image_sets_root, prepared_root)
        labels_path = parse_report_documents(extracted_root, prepared_root)
        print(f"Wrote image-set index: {index_path}")
        print(f"Wrote target labels: {labels_path}")

    if args.prepare_only:
        return 0

    if args.run_finder:
        run_finder(image_sets_root, finder_output, args.prefix)

    examples_path = build_training_examples(
        finder_output=finder_output,
        prepared_root=prepared_root,
        max_match_arcsec=args.max_match_arcsec,
        include_unmatched_negatives=args.include_unmatched_negatives,
    )
    print(f"Wrote training examples: {examples_path}")

    train_and_evaluate(
        examples_path=examples_path,
        model_path=model_path,
        report_path=report_path,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        l2=args.l2,
        recall_floor=args.recall_floor,
    )
    print(f"Wrote model: {model_path}")
    print(f"Wrote evaluation: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
