"""Compare a 1D CNN with XGBoost on all 423 combined ACS/FCS features.

Primary comparison: the original five shuffled, stratified event-level folds.
Supplementary check: held-out source samples for the four target classes with
replicated source groups. M2c and M2d each have one source sample, so their
source-held-out performance cannot be measured with this data.
Only aggregate metrics are written. No raw features or row-level predictions
are saved.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits
from torch import nn

HERE = Path(__file__).resolve().parents[1]
ANALYSIS = HERE.parent / "Analysis" / "20260918_MM_unsupervised"
BASE_DEFAULT = ANALYSIS / "concat_gate_acs_event_features.csv"
EXPANDED_DEFAULT = ANALYSIS / "concat_gate_acs_expanded_image_features.csv"
METADATA_DEFAULT = ANALYSIS / "concat_gate_acs_expanded_image_features.json"
PRIOR_DEFAULT = ANALYSIS / "concat_gate_acs_expanded_model_metrics.json"
OUT_DEFAULT = HERE / "experiments" / "results" / "cnn_423"
TARGETS = ["M0", "M1", "M2a", "M2b", "M2c", "M2d"]
LINEAGE_KEYS = [
    "concat_row_index",
    "concat_event_id",
    "source_sample_id",
    "source_event_id",
    "target",
]
COMMON_CLASS_IDS = [0, 1, 2, 3]
SOURCE_GROUP_SPLITS = [
    ["M0_2", "M1_2", "M2a_2", "M2b_1_2"],
    ["M0", "M1", "M2a", "M2b_1"],
]


def signed_log(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log1p(np.abs(values))


def load_combined_features(base_path: Path, expanded_path: Path,
                           metadata_path: Path):
    base = pd.read_csv(base_path)
    expanded = pd.read_csv(expanded_path)
    metadata = json.loads(metadata_path.read_text())
    expanded_names = metadata["feature_columns"]
    if metadata.get("complete_event_export") is not True:
        raise ValueError("Expanded table is not marked as a complete event export.")
    if len(expanded_names) != 359 or len(set(expanded_names)) != 359:
        raise ValueError("Expected the 359 validated expanded ACS feature names.")
    if metadata.get("event_count") != len(base) or len(expanded) != len(base):
        raise ValueError("Feature tables must contain the same complete event cohort.")
    for table in (base, expanded):
        if not set(LINEAGE_KEYS).issubset(table.columns):
            raise ValueError("A table is missing its event lineage columns.")
        if table[LINEAGE_KEYS].isna().any().any() or table.duplicated(
            ["concat_event_id", "source_sample_id", "source_event_id"]
        ).any():
            raise ValueError("Missing or duplicate event keys.")
    pd.testing.assert_frame_equal(
        base[LINEAGE_KEYS], expanded[LINEAGE_KEYS],
        check_dtype=False, check_names=True,
    )
    base_features = [
        c for c in base.columns
        if c not in LINEAGE_KEYS and c != "mask_pixel_count_matches_fcs"
    ]
    if len(base_features) != 64:
        raise ValueError(f"Expected 64 baseline ACS/FCS columns, found {len(base_features)}.")
    if len(set(base_features + expanded_names)) != 423:
        raise ValueError("The combined ACS/FCS set must have exactly 423 unique features.")
    features = base[base_features].join(expanded[expanded_names])
    X = features.to_numpy(dtype=np.float64)
    if not np.isfinite(X).all():
        raise ValueError("The input table contains nonfinite values.")
    targets = base["target"].astype(str).to_numpy()
    if set(targets) != set(TARGETS):
        raise ValueError(f"Expected the six gates {TARGETS}.")
    encoder = LabelEncoder().fit(TARGETS)
    y = encoder.transform(targets)
    groups = base["source_sample_id"].astype(str).to_numpy()
    if features.shape[1] != 423:
        raise ValueError("The final model matrix does not have 423 columns.")
    return X, y, groups, features.columns.to_list(), encoder


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int, kernel: int, dropout: float):
        super().__init__()
        pad = kernel // 2
        self.layers = nn.Sequential(
            nn.Conv1d(channels, channels, kernel, padding=pad, bias=False),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout1d(dropout),
            nn.Conv1d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.activation = nn.GELU()

    def forward(self, value):
        return self.activation(value + self.layers(value))


class FeatureCNN(nn.Module):
    """Feature-aware 1D CNN with a direct dense path over the 423 values."""

    def __init__(self, feature_count=423, class_count=6, dropout=0.25):
        super().__init__()
        self.feature_identity = nn.Parameter(torch.randn(1, 16, feature_count) * 0.02)
        self.convolution = nn.Sequential(
            nn.Conv1d(17, 32, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
            ResidualConvBlock(32, 5, dropout),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 48, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(48),
            nn.GELU(),
            ResidualConvBlock(48, 5, dropout),
            nn.MaxPool1d(2),
            nn.Conv1d(48, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            ResidualConvBlock(64, 3, dropout),
            nn.AdaptiveAvgPool1d(15),
            nn.Flatten(),
            nn.Linear(64 * 15, 128),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.dense_skip = nn.Sequential(
            nn.Linear(feature_count, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, class_count),
        )

    def forward(self, values):
        identities = values.unsqueeze(1) * self.feature_identity
        convolution_input = torch.cat((values.unsqueeze(1), identities), dim=1)
        local_features = self.convolution(convolution_input)
        global_features = self.dense_skip(values)
        return self.classifier(torch.cat((local_features, global_features), dim=1))


def choose_device(requested: str) -> torch.device:
    if requested == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        raise RuntimeError("Requested CUDA device is not available.")
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if requested == "auto" and torch.backends.mps.is_available():
        return torch.device("mps")
    if requested not in ("auto", "cpu"):
        raise RuntimeError(f"Requested device {requested} is not available.")
    return torch.device("cpu")


def fit_scaler(train_x: np.ndarray):
    transformed = signed_log(train_x)
    mean = transformed.mean(axis=0)
    scale = transformed.std(axis=0)
    scale[scale < 1e-7] = 1.0
    return mean.astype(np.float32), scale.astype(np.float32)


def transform_split(train_x, valid_x, test_x):
    mean, scale = fit_scaler(train_x)
    train = np.clip((signed_log(train_x) - mean) / scale, -8, 8)
    valid = np.clip((signed_log(valid_x) - mean) / scale, -8, 8)
    test = np.clip((signed_log(test_x) - mean) / scale, -8, 8)
    return train.astype(np.float32), valid.astype(np.float32), test.astype(np.float32)


def train_cnn(train_x, train_y, valid_x, valid_y, device,
              seed: int, max_epochs: int, patience: int,
              dropout: float, learning_rate: float, weight_decay: float,
              noise_std: float, label_smoothing: float):
    torch.manual_seed(seed)
    if device.type == "mps":
        torch.mps.manual_seed(seed)
    elif device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    model = FeatureCNN(feature_count=train_x.shape[1], dropout=dropout).to(device)
    counts = np.bincount(train_y, minlength=len(TARGETS))
    weights = len(train_y) / (len(TARGETS) * np.maximum(counts, 1))
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(
        weight=class_weights, label_smoothing=label_smoothing
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, min_lr=2e-5
    )
    x_train = torch.from_numpy(train_x).to(device)
    y_train = torch.from_numpy(train_y.astype(np.int64)).to(device)
    x_valid = torch.from_numpy(valid_x).to(device)
    y_valid = torch.from_numpy(valid_y.astype(np.int64)).to(device)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    best_score = -1.0
    best_epoch = 0
    best_state = None
    stale_epochs = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        ordering = torch.randperm(len(y_train), device=device, generator=generator)
        weighted_loss = 0.0
        for start in range(0, len(ordering), 128):
            indices = ordering[start:start + 128]
            batch = x_train[indices]
            batch = batch + torch.randn_like(batch) * noise_std
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch), y_train[indices])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            weighted_loss += float(loss.detach()) * len(indices)

        model.eval()
        with torch.no_grad():
            validation_logits = model(x_valid).float()
            validation_predictions = validation_logits.argmax(dim=1).cpu().numpy()
            validation_f1 = f1_score(
                valid_y, validation_predictions, labels=list(range(len(TARGETS))),
                average="macro", zero_division=0,
            )
        scheduler.step(validation_f1)
        history.append((weighted_loss / len(y_train), validation_f1))
        if validation_f1 > best_score + 1e-5:
            best_score = float(validation_f1)
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            break

    if best_state is None:
        raise RuntimeError("CNN training did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    return model, best_epoch, best_score, history


def cnn_predict_proba(model, values, device):
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(values).to(device)).float()
        return torch.softmax(logits, dim=1).cpu().numpy()


def tune_class_offsets(valid_probabilities, valid_y, tune_classes=None):
    """Tune logit offsets on the inner validation partition for the scored labels."""
    logits = np.log(np.clip(valid_probabilities, 1e-8, 1.0))
    offsets = np.zeros(logits.shape[1], dtype=np.float64)
    tune_classes = list(range(logits.shape[1])) if tune_classes is None else list(tune_classes)

    def score(candidate):
        predictions = (logits + candidate).argmax(axis=1)
        return f1_score(
            valid_y, predictions, labels=tune_classes,
            average="macro", zero_division=0,
        )

    best_score = score(offsets)
    step = 0.5
    while step >= 0.0625:
        improved = True
        while improved:
            improved = False
            for class_id in tune_classes:
                best_offset = offsets[class_id]
                local_best = best_score
                for candidate_offset in np.arange(-2.0, 2.0 + step / 2, step):
                    candidate = offsets.copy()
                    candidate[class_id] = candidate_offset
                    candidate_score = score(candidate)
                    if candidate_score > local_best + 1e-8:
                        local_best = candidate_score
                        best_offset = candidate_offset
                if local_best > best_score + 1e-8:
                    offsets[class_id] = best_offset
                    best_score = local_best
                    improved = True
        step /= 2
    return offsets, float(best_score)


def make_internal_validation(train_idx, y, groups, seed):
    """Hold out one whole available group for each of M0/M1/M2a/M2b."""
    train_groups = groups[train_idx]
    validation_groups = []
    for class_id in COMMON_CLASS_IDS:
        candidates = sorted(set(train_groups[y[train_idx] == class_id]))
        candidates = [
            group for group in candidates
            if np.sum((train_groups == group) & (y[train_idx] == class_id)) > 0
            and np.sum((train_groups != group) & (y[train_idx] == class_id)) > 0
        ]
        if not candidates:
            # The group-held-out outer split can leave one source for a class.
            # Inner validation then samples rows from the training partition.
            return train_test_split(
                train_idx, test_size=0.18, random_state=seed, stratify=y[train_idx]
            )
        validation_groups.append(candidates[seed % len(candidates)])
    valid_mask = np.isin(train_groups, validation_groups)
    fit_idx, valid_idx = train_idx[~valid_mask], train_idx[valid_mask]
    if len(set(y[valid_idx])) != len(COMMON_CLASS_IDS):
        return train_test_split(
            train_idx, test_size=0.18, random_state=seed, stratify=y[train_idx]
        )
    return fit_idx, valid_idx


def score_split(name, fold, y_true, y_pred, labels, class_names, trained_epochs=0):
    return {
        "protocol": name,
        "fold": fold,
        "test_events": int(len(y_true)),
        "macro_f1_all_six": float(f1_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        )),
        "macro_f1_supported_classes": float(f1_score(
            y_true, y_pred, labels=COMMON_CLASS_IDS,
            average="macro", zero_division=0
        )),
        "balanced_accuracy_all_six": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "trained_epochs": int(trained_epochs),
    }


def run(args):
    X, y, groups, feature_names, encoder = load_combined_features(
        args.base, args.expanded, args.metadata
    )
    device = choose_device(args.device)
    labels = list(range(len(TARGETS)))
    print(f"events={len(y)} features={X.shape[1]} groups={len(np.unique(groups))} "
          f"device={device}", flush=True)
    print(f"class_counts={dict(zip(encoder.classes_, np.bincount(y).tolist()))}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    per_class_rows = []
    event_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for fold, (train_idx, test_idx) in enumerate(event_cv.split(X, y), start=1):
        fit_idx, valid_idx = train_test_split(
            train_idx, test_size=0.18, random_state=100 + fold,
            stratify=y[train_idx],
        )
        x_fit, x_valid, x_test = transform_split(
            X[fit_idx], X[valid_idx], X[test_idx]
        )
        ensemble_probabilities = []
        validation_probabilities = []
        seed_epochs = []
        seed_validation_f1 = []
        for replicate in range(args.ensemble_seeds):
            model, epoch, valid_f1, _ = train_cnn(
                x_fit, y[fit_idx], x_valid, y[valid_idx], device,
                seed=42 + fold * 100 + replicate, max_epochs=args.max_epochs,
                patience=args.patience, dropout=args.dropout,
                learning_rate=args.learning_rate, weight_decay=args.weight_decay,
                noise_std=args.noise_std, label_smoothing=args.label_smoothing,
            )
            ensemble_probabilities.append(cnn_predict_proba(model, x_test, device))
            validation_probabilities.append(cnn_predict_proba(model, x_valid, device))
            seed_epochs.append(epoch)
            seed_validation_f1.append(valid_f1)
        validation_probability = np.mean(validation_probabilities, axis=0)
        offsets, tuned_validation_f1 = tune_class_offsets(
            validation_probability, y[valid_idx]
        )
        test_probability = np.mean(ensemble_probabilities, axis=0)
        predictions = (np.log(np.clip(test_probability, 1e-8, 1.0)) + offsets).argmax(axis=1)
        rows.append(score_split(
            "stratified_event_5fold", fold, y[test_idx], predictions,
            labels, encoder.classes_, round(float(np.mean(seed_epochs)), 2),
        ))
        rows[-1]["ensemble_seeds"] = args.ensemble_seeds
        rows[-1]["validation_tuned_macro_f1"] = tuned_validation_f1
        rows[-1]["validation_class_logit_offsets"] = json.dumps(offsets.tolist())
        p, r, f, support = precision_recall_fscore_support(
            y[test_idx], predictions, labels=labels, zero_division=0
        )
        for class_index, class_name in enumerate(encoder.classes_):
            per_class_rows.append({
                "protocol": "stratified_event_5fold",
                "fold": fold,
                "class": class_name,
                "precision": float(p[class_index]),
                "recall": float(r[class_index]),
                "f1": float(f[class_index]),
                "support": int(support[class_index]),
                "training_epochs_mean": float(np.mean(seed_epochs)),
                "inner_validation_macro_f1_mean": float(np.mean(seed_validation_f1)),
            })
        print(f"event fold {fold}: macro-F1 all6={rows[-1]['macro_f1_all_six']:.4f}, "
              f"epochs={epoch}", flush=True)

    repeated_groups = {"M0", "M0_2", "M1", "M1_2", "M2a", "M2a_2",
                       "M2b_1", "M2b_1_2", "M2b_5"}
    source_splits = [] if args.event_only else SOURCE_GROUP_SPLITS
    for fold, held_groups in enumerate(source_splits, start=1):
        if not set(held_groups).issubset(repeated_groups):
            raise ValueError("A source-held-out fold includes an unsupported sample.")
        test_mask = np.isin(groups, held_groups)
        train_idx = np.flatnonzero(~test_mask)
        test_idx = np.flatnonzero(test_mask)
        fit_idx, valid_idx = train_test_split(
            train_idx, test_size=0.18, random_state=90 + fold,
            stratify=y[train_idx],
        )
        x_fit, x_valid, x_test = transform_split(
            X[fit_idx], X[valid_idx], X[test_idx]
        )
        ensemble_probabilities = []
        validation_probabilities = []
        seed_epochs = []
        seed_validation_f1 = []
        for replicate in range(args.ensemble_seeds):
            model, epoch, valid_f1, _ = train_cnn(
                x_fit, y[fit_idx], x_valid, y[valid_idx], device,
                seed=142 + fold * 100 + replicate, max_epochs=args.max_epochs,
                patience=args.patience, dropout=args.dropout,
                learning_rate=args.learning_rate, weight_decay=args.weight_decay,
                noise_std=args.noise_std, label_smoothing=args.label_smoothing,
            )
            ensemble_probabilities.append(cnn_predict_proba(model, x_test, device))
            validation_probabilities.append(cnn_predict_proba(model, x_valid, device))
            seed_epochs.append(epoch)
            seed_validation_f1.append(valid_f1)
        validation_probability = np.mean(validation_probabilities, axis=0)
        offsets, tuned_validation_f1 = tune_class_offsets(
            validation_probability, y[valid_idx], tune_classes=COMMON_CLASS_IDS
        )
        test_probability = np.mean(ensemble_probabilities, axis=0)
        cnn_predictions = (np.log(np.clip(test_probability, 1e-8, 1.0)) + offsets).argmax(axis=1)
        rows.append(score_split(
            "source_heldout_four_replicated_classes", fold, y[test_idx],
            cnn_predictions, labels, encoder.classes_,
            round(float(np.mean(seed_epochs)), 2),
        ))
        rows[-1]["ensemble_seeds"] = args.ensemble_seeds
        rows[-1]["validation_tuned_macro_f1"] = tuned_validation_f1
        rows[-1]["validation_class_logit_offsets"] = json.dumps(offsets.tolist())
        p, r, f, support = precision_recall_fscore_support(
            y[test_idx], cnn_predictions, labels=labels, zero_division=0
        )
        for class_index, class_name in enumerate(encoder.classes_):
            per_class_rows.append({
                "protocol": "source_heldout_four_replicated_classes",
                "fold": fold,
                "class": class_name,
                "precision": float(p[class_index]),
                "recall": float(r[class_index]),
                "f1": float(f[class_index]),
                "support": int(support[class_index]),
                "training_epochs_mean": float(np.mean(seed_epochs)),
                "inner_validation_macro_f1_mean": float(np.mean(seed_validation_f1)),
            })
        print(f"group fold {fold}: macro-F1 six={rows[-1]['macro_f1_all_six']:.4f}, "
              f"common4={rows[-1]['macro_f1_supported_classes']:.4f}, "
              f"epochs={epoch}", flush=True)

    source_scores = [row["macro_f1_supported_classes"] for row in rows
                     if row["protocol"] == "source_heldout_four_replicated_classes"]
    summary = {
        "model": "1D residual CNN over the ordered combined FCS, ACS-base and ACS-expanded feature vector",
        "features": len(feature_names),
        "events": len(y),
        "source_groups": int(len(np.unique(groups))),
        "target_classes": list(encoder.classes_),
        "class_counts": {
            name: int(count) for name, count in zip(encoder.classes_, np.bincount(y))
        },
        "device": str(device),
        "torch_version": torch.__version__,
        "ensemble_seeds": args.ensemble_seeds,
        "architecture": {
            "input": "423 ordered numeric features, signed log1p then training-only standard scaling, clipped to [-8,8]",
            "blocks": "32, 48, 64 channel Conv1d residual blocks with max-pooling",
            "classifier": "learned per-feature identity embedding, two pooled CNN stages, 128-unit dense skip branch, six logits",
            "optimizer": f"AdamW, lr {args.learning_rate}, weight decay {args.weight_decay}, class-weighted cross entropy, label smoothing {args.label_smoothing}",
            "regularization": f"dropout {args.dropout}, standardized Gaussian feature augmentation {args.noise_std}",
            "training_feature_noise_std": args.noise_std,
            "decision_rule": "Per-class logit offsets tuned only on inner validation labels, for six-class event CV and four supported classes in source-held-out CV",
            "stopping": f"best internal validation macro-F1 on M0/M1/M2a/M2b; max {args.max_epochs} epochs, patience {args.patience}",
        },
        "event_split": "Five-fold StratifiedKFold shuffle=True random_state=42. Events from the same source sample can occur in train and test.",
        "source_split": {
            "description": "Two predeclared held-out source folds for M0, M1, M2a and M2b. M2c and M2d each have one source group and remain in training, so generalization to new M2c/M2d source samples is untested.",
            "held_groups": SOURCE_GROUP_SPLITS,
            "macro_f1_supported_classes": ["M0", "M1", "M2a", "M2b"],
        },
        "baseline": {
            "published_combined_423_xgboost_event_cv_macro_f1": 0.463461068259947,
            "published_fold_macro_f1": [0.4641748491673947, 0.47558198987716693,
                                        0.45804215362515094, 0.4655777816798452,
                                        0.4539285669501773],
            "source": "concat_gate_acs_expanded_model_metrics.json, original project archive",
        },
        "fold_scores": rows,
        "event_cv_mean_macro_f1_all_six": float(np.mean([
            row["macro_f1_all_six"] for row in rows
            if row["protocol"] == "stratified_event_5fold"
        ])),
        "event_cv_std_macro_f1_all_six": float(np.std([
            row["macro_f1_all_six"] for row in rows
            if row["protocol"] == "stratified_event_5fold"
        ])),
        "source_heldout_mean_macro_f1_supported_classes": (
            float(np.mean(source_scores)) if source_scores else None
        ),
    }
    with (args.out / "cnn_423_summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    with (args.out / "cnn_423_fold_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (args.out / "cnn_423_per_class.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=per_class_rows[0].keys())
        writer.writeheader()
        writer.writerows(per_class_rows)
    print(json.dumps({
        "event_cv_mean_macro_f1_all_six": summary["event_cv_mean_macro_f1_all_six"],
        "published_xgboost_macro_f1": summary["baseline"]["published_combined_423_xgboost_event_cv_macro_f1"],
        "source_heldout_mean_macro_f1_supported_classes":
            summary["source_heldout_mean_macro_f1_supported_classes"],
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE_DEFAULT)
    parser.add_argument("--expanded", type=Path, default=EXPANDED_DEFAULT)
    parser.add_argument("--metadata", type=Path, default=METADATA_DEFAULT)
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--ensemble-seeds", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.002)
    parser.add_argument("--noise-std", type=float, default=0.035)
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument("--event-only", action="store_true",
                        help="Run only the five stratified event-level folds.")
    arguments = parser.parse_args()
    torch.set_num_threads(arguments.threads)
    with threadpool_limits(limits=arguments.threads):
        run(arguments)
