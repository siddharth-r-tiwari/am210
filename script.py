# ---------------------------------------------------------
# Imports
# ---------------------------------------------------------

import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

@dataclass
class Config:
    # Root folder containing 7dpf, 21dpf
    data_root: str = "."

    # VR experiments we are using.
    # 7 dpf:
    #   1: monocular dots (varying angular size)
    #   5: vertical size varies, horizontal constant at 9°
    #   6: horizontal size varies, vertical constant at 9°
    # 21 dpf:
    #   1: dot radius constant, distance to border varies
    #   2: sign-based orientation (vertical vs horizontal)
    datasets_by_age: Dict[int, List[int]] = field(default_factory=lambda: {
        7:  [1, 5, 6],
        21: [1, 2],
    })

    # Retinal grid resolution
    n_theta: int = 40  # azimuth bins
    n_phi: int = 40    # elevation bins

    # Approximate field of view (deg)
    fov_az_deg: float = 180.0
    fov_el_deg: float = 180.0

    # Heading threshold for defining a "turn" (degrees)
    heading_threshold_deg: float = 5.0

    # File extension for Exp_info
    exp_info_ext: str = "xlsx"

    # Regularization strength for logistic regression
    logreg_C: float = 1.0

    # Cross-validation parameters
    cv_n_splits: int = 5

    # Bootstrap parameters
    n_bootstrap: int = 100
    bootstrap_top_k: int = 5

    normalize_occupancy: bool = False
    dot_diameter_deg_21: float = 10.0

    debug_exp_info: bool = True
    debug_occupancy_examples: bool = True
    max_debug_occupancy_per_dataset: int = 3

    # Random seed
    random_state: int = 0


# ---------------------------------------------------------
# Path builder
# ---------------------------------------------------------

def vr_experiment_path(age: int, dataset_id: int, cfg: Config) -> Dict[str, str]:
    """
    Maps (age, dataset_id) to file names.
    """
    base = os.path.join(cfg.data_root, f"{age}dpf")
    exp_info_name = f"Exp_info{dataset_id}.{cfg.exp_info_ext}"
    return {
        "data_mat": os.path.join(base, f"data{dataset_id}.mat"),
        "info_mat": os.path.join(base, f"info{dataset_id}.mat"),
        "exp_info_file": os.path.join(base, exp_info_name),
    }


# ---------------------------------------------------------
# Loading a single experiment
# ---------------------------------------------------------

def load_vr_experiment(age: int, dataset_id: int, cfg: Config):
    """
    Loads x, y, theta, info variables, and Exp_info stimulus table.
    """

    paths = vr_experiment_path(age, dataset_id, cfg)

    data = loadmat(paths["data_mat"])
    info = loadmat(paths["info_mat"])

    x = np.array(data["x"])
    y = np.array(data["y"])
    theta = np.array(data["body_ori"])   # degrees

    info_clean = {k: v.squeeze() for k, v in info.items() if not k.startswith("__")}

    if cfg.exp_info_ext.lower() == "xlsx":
        exp_info = pd.read_excel(paths["exp_info_file"])
    elif cfg.exp_info_ext.lower() in ("tab", "tsv"):
        exp_info = pd.read_csv(paths["exp_info_file"], sep="\t")
    else:
        raise ValueError(f"Unsupported Exp_info extension: {cfg.exp_info_ext}")

    if cfg.debug_exp_info:
        print(
            f"  [DEBUG] Age {age}dpf dataset {dataset_id}: "
            f"Exp_info columns = {list(exp_info.columns)}"
        )
        print(exp_info.head(3))

    return x, y, theta, info_clean, exp_info


# ---------------------------------------------------------
# Behavior: turning labels
# ---------------------------------------------------------

def wrap_angle_deg(angle: float) -> float:
    """Wrap angle into [-180, 180)."""
    return (angle + 180) % 360 - 180


def compute_heading_change(theta_window: np.ndarray) -> float:
    """
    Compute signed heading change (deg) over the window.
    """
    start = theta_window[0]
    end = theta_window[-1]
    delta = wrap_angle_deg(end - start)
    return float(delta)


def compute_trial_labels(theta: np.ndarray,
                         info: dict,
                         heading_threshold_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert 4D theta(time, stim, trial, fish) into:

        y_labels(stim, trial, fish): {0,1} or np.nan (for no clear decision)
        valid_mask(stim, trial, fish): bool

    Here y_labels encodes:
        y = 1 if Δθ > threshold  (right turn)
        y = 0 if Δθ < -threshold (left turn)

    The mapping from "right/left" to "away-from–stimulated-eye"
    is done later when we know which eye was stimulated.
    """

    T, S, R, F = theta.shape

    trial_time = np.array(info["trial_time"]).reshape(-1)

    if "stim_start" in info:
        t0 = float(np.array(info["stim_start"]).reshape(-1)[0])
    elif "stimulus_start" in info:
        t0 = float(np.array(info["stimulus_start"]).reshape(-1)[0])
    else:
        raise KeyError(
            "Could not find stimulus start time in info.mat "
            "(looked for 'stim_start' or 'stimulus_start')."
        )

    if "stim_end" in info:
        t1 = float(np.array(info["stim_end"]).reshape(-1)[0])
    elif "stimulus_end" in info:
        t1 = float(np.array(info["stimulus_end"]).reshape(-1)[0])
    else:
        raise KeyError(
            "Could not find stimulus end time in info.mat "
            "(looked for 'stim_end' or 'stimulus_end')."
        )

    window_idx = np.where((trial_time >= t0) & (trial_time <= t1))[0]
    if len(window_idx) == 0:
        raise ValueError(
            f"Stimulus window [{t0},{t1}] has no timepoints in trial_time."
        )

    y_labels = np.full((S, R, F), np.nan, dtype=float)
    valid_mask = np.zeros((S, R, F), dtype=bool)

    for s in range(S):
        for r in range(R):
            for f in range(F):
                w = theta[window_idx, s, r, f]
                delta = compute_heading_change(w)
                if abs(delta) <= heading_threshold_deg:
                    continue
                valid_mask[s, r, f] = True
                y_labels[s, r, f] = 1.0 if delta > 0 else 0.0

    return y_labels, valid_mask


# ---------------------------------------------------------
# Retinal occupancy builder
# ---------------------------------------------------------

def _infer_eye_and_size_from_row(row: pd.Series,
                                 age: int,
                                 dataset_id: int) -> Tuple[str, float, str]:
    """
    Infer which eye is stimulated and the 'size' parameter from an Exp_info row.

    Returns:
        eye_label: "L" or "R"
        size_value: float (absolute value, degrees-like)
        debug_reason: str
    """

    right_raw = row.get("Right", np.nan)
    left_raw = row.get("Left", np.nan)

    right_val = float(right_raw) if pd.notnull(right_raw) else 0.0
    left_val = float(left_raw) if pd.notnull(left_raw) else 0.0

    eye_label = None
    raw_val = None

    # 21 dpf dataset 2 uses sign to encode orientation
    if age == 21 and dataset_id == 2:
        if right_val != 0 and left_val == 0:
            eye_label = "R"
            raw_val = right_val
        elif left_val != 0 and right_val == 0:
            eye_label = "L"
            raw_val = left_val
        else:
            return "", 0.0, "BINOCULAR_OR_INVALID_21DPF2"
    else:
        if right_val > 0 and left_val == 0:
            eye_label = "R"
            raw_val = right_val
        elif left_val > 0 and right_val == 0:
            eye_label = "L"
            raw_val = left_val
        else:
            return "", 0.0, "BINOCULAR_OR_INVALID"

    size_value = abs(float(raw_val))
    return eye_label, size_value, "OK"


def _parse_geometry_from_header(row: pd.Series) -> Tuple[str, float, str]:
    """
    Parse the description column header to determine geometry.

    Returns:
        variable_dim: "vertical" or "horizontal"
        constant_val: float (e.g. 9.0)
        status: "OK" or error message
    """
    desc_col = None
    for col in row.index:
        if col not in ["Right", "Left"] and isinstance(col, str):
            desc_col = col
            break

    if not desc_col:
        return "", 0.0, "NO_DESCRIPTION_COLUMN"

    desc_lower = desc_col.lower()

    match = re.search(r"constant at (\d+(\.\d+)?)", desc_lower)
    if not match:
        return "", 0.0, f"NO_CONSTANT_VALUE_IN_HEADER: {desc_col}"

    constant_val = float(match.group(1))

    if "vertical size is constant" in desc_lower or "vertical sizes is constant" in desc_lower:
        variable_dim = "horizontal"
    elif "horizontal size is constant" in desc_lower or "horizontal sizes is constant" in desc_lower:
        variable_dim = "vertical"
    else:
        return "", 0.0, f"AMBIGUOUS_DIMENSION_IN_HEADER: {desc_col}"

    return variable_dim, constant_val, "OK"


def build_occupancy_image_from_exp_info_row(
    row: pd.Series,
    cfg: Config,
    dataset_id: int,
    age: int
) -> Tuple[np.ndarray, str, str]:
    """
    Given a single row of Exp_info (one stimulus condition),
    construct a retinal occupancy image O(phi, theta) for the stimulated eye.

    Returns:
        occupancy: np.ndarray of shape (cfg.n_phi, cfg.n_theta), nonnegative
        eye_label: str, e.g. "L" or "R"
        reason:    str, "OK" or explanation for skipping
    """

    eye_label, size_value, status = _infer_eye_and_size_from_row(row, age, dataset_id)
    if status != "OK":
        return None, eye_label, status

    az_half = cfg.fov_az_deg / 2.0
    el_half = cfg.fov_el_deg / 2.0

    az_edges = np.linspace(-az_half, az_half, cfg.n_theta + 1)
    el_edges = np.linspace(-el_half, el_half, cfg.n_phi + 1)

    az_centers = 0.5 * (az_edges[:-1] + az_edges[1:])
    el_centers = 0.5 * (el_edges[:-1] + el_edges[1:])
    AZ, EL = np.meshgrid(az_centers, el_centers)

    def add_ellipse(occupancy: np.ndarray,
                    az_c: float,
                    el_c: float,
                    az_width: float,
                    el_height: float):
        a = az_width / 2.0
        b = el_height / 2.0
        inside = ((AZ - az_c) ** 2 / (a ** 2 + 1e-9) +
                  (EL - el_c) ** 2 / (b ** 2 + 1e-9)) <= 1.0
        occupancy += inside.astype(float)

    occupancy = np.zeros((cfg.n_phi, cfg.n_theta), dtype=float)

    # ------------------------------------------------------
    # Dataset-specific logic
    # ------------------------------------------------------

    # 21 dpf dataset 1: dot radius constant, distance to border varies.
    # Here size_value is interpreted as distance from vertical border (deg).
    if age == 21 and dataset_id == 1:
        distance_deg = size_value
        dot_diam = cfg.dot_diameter_deg_21

        if eye_label == "L":
            # Left border at -az_half; move inward by distance_deg.
            az_c = -az_half + distance_deg
        else:  # eye_label == "R"
            # Right border at +az_half; move inward by distance_deg.
            az_c = az_half - distance_deg

        el_c = 0.0
        add_ellipse(occupancy, az_c, el_c, dot_diam, dot_diam)

    # 7 dpf dataset 1: stationary dots, monocular, varying angular size.
    elif age == 7 and dataset_id == 1:
        dot_size = float(size_value)  # diameter in degrees
        az_c, el_c = 0.0, 0.0
        add_ellipse(occupancy, az_c, el_c, dot_size, dot_size)

    else:
        # Everything else: ellipses with vertical/horizontal sizes.
        var_dim, const_val, parse_status = _parse_geometry_from_header(row)

        az_width = 0.0
        el_height = 0.0

        if parse_status == "OK":
            if var_dim == "vertical":
                el_height = size_value
                az_width = const_val
            elif var_dim == "horizontal":
                az_width = size_value
                el_height = const_val
        else:
            if age == 7:
                if dataset_id == 5:
                    az_width = 9.0
                    el_height = size_value
                elif dataset_id == 6:
                    az_width = size_value
                    el_height = 9.0
                else:
                    return None, eye_label, (
                        f"UNKNOWN_7DPF_DATASET_{dataset_id}_AND_PARSE_FAILED: "
                        f"{parse_status}"
                    )
            elif age == 21:
                if dataset_id == 2:
                    # Mixed vertical/horizontal via sign of raw value already
                    # handled in _infer_eye_and_size_from_row. Here size_value
                    # is the extent along the varying axis.
                    r_raw = float(row.get("Right", 0))
                    l_raw = float(row.get("Left", 0))
                    raw_val = r_raw if r_raw != 0 else l_raw
                    if raw_val > 0:
                        # positive -> vertical varies, horizontal constant 23°
                        az_width = 23.0
                        el_height = size_value
                    else:
                        # negative -> horizontal varies, vertical constant 23°
                        az_width = size_value
                        el_height = 23.0
                else:
                    return None, eye_label, f"UNKNOWN_21DPF_DATASET_{dataset_id}"
            else:
                return None, eye_label, f"PARSE_FAILED: {parse_status}"

        add_ellipse(occupancy, 0.0, 0.0, az_width, el_height)

    # Optional normalization
    if cfg.normalize_occupancy and occupancy.sum() > 0:
        occupancy /= occupancy.sum()

    if cfg.debug_occupancy_examples:
        nz = occupancy.sum()
        print(
            f"      [GEOM] Age={age}, ds={dataset_id}, eye={eye_label}, "
            f"size_param={size_value:.2f}, occupancy_sum={nz:.3f}"
        )

    return occupancy, eye_label, "OK"


# ---------------------------------------------------------
# Trial statistics & behavior summaries
# ---------------------------------------------------------

@dataclass
class TrialStatsRecord:
    age: int
    dataset_id: int
    n_stimuli: int
    n_trials: int
    n_fish: int
    n_events_total: int
    n_events_valid: int
    n_events_L: int
    n_events_R: int


@dataclass
class BehaviorSummaryRecord:
    age: int
    dataset_id: int
    eye: str
    size_param: float
    n_away: int
    n_towards: int


# ---------------------------------------------------------
# Build monocular design matrix for one age
# ---------------------------------------------------------

def build_monocular_design_for_age(age: int, cfg: Config):
    """
    For a given age, loop over all selected datasets, and build:

        X_by_eye = {"L": X_L, "R": X_R},
        y_by_eye = {"L": y_L, "R": y_R},

    where X_e has shape (n_samples_e, n_pixels) and y_e has shape (n_samples_e,).

    Labels y_e are now:
        y = 1  -> turn AWAY from stimulated eye
        y = 0  -> turn TOWARDS stimulated eye

    Also returns:
        stats_records: list of TrialStatsRecord
        behavior_records: list of BehaviorSummaryRecord
    """

    datasets = cfg.datasets_by_age[age]

    n_pixels = cfg.n_theta * cfg.n_phi
    X_L_list, y_L_list = [], []
    X_R_list, y_R_list = [], []
    stats_records: List[TrialStatsRecord] = []
    behavior_records: List[BehaviorSummaryRecord] = []

    for dataset_id in datasets:
        print(f"  Age {age}dpf: loading dataset {dataset_id}...")
        x, y, theta, info, exp_info = load_vr_experiment(age, dataset_id, cfg)

        y_labels, valid_mask = compute_trial_labels(
            theta, info, cfg.heading_threshold_deg
        )
        T, S, R, F = theta.shape
        print(f"    theta shape = {theta.shape} (T,S,R,F)")

        if len(exp_info) < S:
            print(
                f"    [WARNING] Exp_info has {len(exp_info)} rows, "
                f"but theta has {S} stimuli."
            )
            print("              Using the first S rows; double-check indexing.")

        valid_total = 0
        valid_L = 0
        valid_R = 0
        debug_occ_count = 0

        # Behavior counts per (eye, size_param)
        beh_counts_ds: Dict[Tuple[str, float], List[int]] = {}

        for s in range(S):
            exp_row = exp_info.iloc[s]

            occupancy, eye_label, reason = build_occupancy_image_from_exp_info_row(
                exp_row, cfg, dataset_id, age
            )
            if occupancy is None:
                if reason != "BINOCULAR_OR_INVALID":
                    print(
                        f"    [DEBUG] Skipping stimulus {s} in dataset {dataset_id} "
                        f"(reason: {reason})"
                    )
                continue

            # also extract size_param for behavior summaries
            _, size_value, _ = _infer_eye_and_size_from_row(exp_row, age, dataset_id)

            occ_flat = occupancy.reshape(-1)

            if cfg.debug_occupancy_examples and debug_occ_count < cfg.max_debug_occupancy_per_dataset:
                debug_occ_count += 1
                _plot_debug_occupancy(
                    occupancy,
                    age,
                    dataset_id,
                    s,
                    eye_label,
                    cfg
                )

            for r in range(R):
                for f in range(F):
                    if not valid_mask[s, r, f]:
                        continue
                    y_val = y_labels[s, r, f]
                    if np.isnan(y_val):
                        continue

                    # y_val = 1 (right turn), 0 (left turn)
                    # Convert to "away-from–stimulated-eye":
                    if eye_label == "L":
                        # away = right
                        y_away = y_val
                    elif eye_label == "R":
                        # away = left
                        y_away = 1.0 - y_val
                    else:
                        continue

                    valid_total += 1

                    key = (eye_label, float(size_value))
                    if key not in beh_counts_ds:
                        beh_counts_ds[key] = [0, 0]  # [n_away, n_towards]
                    if y_away == 1.0:
                        beh_counts_ds[key][0] += 1
                    else:
                        beh_counts_ds[key][1] += 1

                    if eye_label == "L":
                        X_L_list.append(occ_flat)
                        y_L_list.append(y_away)
                        valid_L += 1
                    elif eye_label == "R":
                        X_R_list.append(occ_flat)
                        y_R_list.append(y_away)
                        valid_R += 1

        print(
            f"    Dataset {dataset_id}: valid L events={valid_L}, "
            f"valid R events={valid_R}, total valid={valid_total}"
        )

        stats_records.append(
            TrialStatsRecord(
                age=age,
                dataset_id=dataset_id,
                n_stimuli=S,
                n_trials=R,
                n_fish=F,
                n_events_total=S * R * F,
                n_events_valid=valid_total,
                n_events_L=valid_L,
                n_events_R=valid_R,
            )
        )

        # convert behavior counts to records
        for (eye_label, size_value), (n_away, n_tow) in beh_counts_ds.items():
            behavior_records.append(
                BehaviorSummaryRecord(
                    age=age,
                    dataset_id=dataset_id,
                    eye=eye_label,
                    size_param=float(size_value),
                    n_away=int(n_away),
                    n_towards=int(n_tow),
                )
            )

        print(
            f"    Collected so far (L): {len(X_L_list)} samples, "
            f"(R): {len(X_R_list)} samples"
        )

    X_by_eye = {}
    y_by_eye = {}

    if len(X_L_list) > 0:
        X_by_eye["L"] = np.vstack(X_L_list)
        y_by_eye["L"] = np.array(y_L_list, dtype=float)
    else:
        X_by_eye["L"] = np.zeros((0, n_pixels))
        y_by_eye["L"] = np.zeros((0,), dtype=float)

    if len(X_R_list) > 0:
        X_by_eye["R"] = np.vstack(X_R_list)
        y_by_eye["R"] = np.array(y_R_list, dtype=float)
    else:
        X_by_eye["R"] = np.zeros((0, n_pixels))
        y_by_eye["R"] = np.zeros((0,), dtype=float)

    print(
        f"  [SUMMARY] Age {age}dpf: "
        f"{X_by_eye['L'].shape[0]} L-eye trials, "
        f"{X_by_eye['R'].shape[0]} R-eye trials."
    )
    return X_by_eye, y_by_eye, stats_records, behavior_records


def _plot_debug_occupancy(occupancy: np.ndarray,
                          age: int,
                          dataset_id: int,
                          stim_index: int,
                          eye_label: str,
                          cfg: Config):
    """
    Save a quick debug plot of a single occupancy pattern.
    """
    plt.figure(figsize=(3, 3))
    az_half = cfg.fov_az_deg / 2.0
    el_half = cfg.fov_el_deg / 2.0
    extent = [-az_half, az_half, -el_half, el_half]
    plt.imshow(occupancy, origin="lower", extent=extent, cmap="Greys")
    plt.title(f"Age {age}dpf, ds {dataset_id}, stim {stim_index}, eye {eye_label}")
    plt.xlabel("Azimuth (deg)")
    plt.ylabel("Elevation (deg)")
    outdir = "debug_occupancy"
    os.makedirs(outdir, exist_ok=True)
    fname = os.path.join(
        outdir,
        f"occ_age{age}_ds{dataset_id}_stim{stim_index}_eye{eye_label}.png"
    )
    plt.tight_layout()
    plt.savefig(fname)
    plt.close()
    print(f"    [DEBUG] Saved occupancy debug image to {fname}")


# ---------------------------------------------------------
# Logistic kernel fit + SVD + metrics + bootstrap
# ---------------------------------------------------------

@dataclass
class KernelFitResult:
    age: int
    eye: str
    model: LogisticRegression
    K: np.ndarray
    singular_values: np.ndarray
    U: np.ndarray
    Vt: np.ndarray
    cv_metrics: Dict[str, float] = field(default_factory=dict)
    bootstrap_singular_values: np.ndarray = None
    bootstrap_kernel_corrs: np.ndarray = None


def fit_kernel_logistic(
    X: np.ndarray,
    y: np.ndarray,
    cfg: Config,
    age: int,
    eye: str
) -> KernelFitResult:
    """
    Fit a logistic regression model:

        logit p(y=1) = alpha + <K, O>

    where y=1 means "turn away from stimulated eye" and O is the
    flattened occupancy image for that eye.
    """

    n_samples, n_pixels = X.shape
    print(
        f"  Fitting kernel for age {age}dpf, eye {eye}: "
        f"{n_samples} samples, {n_pixels} pixels."
    )

    if n_samples == 0:
        raise ValueError(f"No samples for age {age}, eye {eye}.")

    model = LogisticRegression(
        penalty="l2",
        C=cfg.logreg_C,
        solver="lbfgs",
        max_iter=1000,
        random_state=cfg.random_state,
    )

    model.fit(X, y)

    coef_flat = model.coef_.reshape(-1)
    intercept = model.intercept_[0]
    print(f"    Intercept (alpha_a^{eye}): {intercept:.3f}")
    print(
        f"    Coefficient min/max: {coef_flat.min():.4g}, "
        f"{coef_flat.max():.4g}"
    )

    K = coef_flat.reshape(cfg.n_phi, cfg.n_theta)
    U, S, Vt = np.linalg.svd(K, full_matrices=False)
    print(f"    Singular values (first 5): {S[:5]}")

    return KernelFitResult(
        age=age,
        eye=eye,
        model=model,
        K=K,
        singular_values=S,
        U=U,
        Vt=Vt,
    )


def evaluate_cv_metrics(
    X: np.ndarray,
    y: np.ndarray,
    cfg: Config,
    age: int,
    eye: str
) -> Dict[str, float]:
    """
    Cross-validated accuracy, log-loss, ROC AUC.
    """

    n_samples = X.shape[0]
    metrics = {"n_samples": float(n_samples)}

    if n_samples < 2:
        print(f"    [CV] Not enough samples for CV (n={n_samples}).")
        metrics.update({"accuracy": np.nan, "log_loss": np.nan, "roc_auc": np.nan})
        return metrics

    n_splits = min(cfg.cv_n_splits, n_samples)
    if n_splits < 2:
        print(f"    [CV] Not enough splits for CV (n_splits={n_splits}).")
        metrics.update({"accuracy": np.nan, "log_loss": np.nan, "roc_auc": np.nan})
        return metrics

    print(f"    [CV] Age {age}dpf, eye {eye}: {n_splits}-fold stratified CV")

    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=cfg.random_state
    )

    base_model = LogisticRegression(
        penalty="l2",
        C=cfg.logreg_C,
        solver="lbfgs",
        max_iter=1000,
        random_state=cfg.random_state,
    )

    y_proba = cross_val_predict(
        base_model, X, y, cv=skf, method="predict_proba"
    )[:, 1]
    y_proba = np.clip(y_proba, 1e-6, 1 - 1e-6)
    y_pred = (y_proba >= 0.5).astype(float)

    acc = accuracy_score(y, y_pred)
    ll = log_loss(y, y_proba)
    try:
        auc = roc_auc_score(y, y_proba)
    except ValueError:
        auc = np.nan

    metrics.update({"accuracy": float(acc), "log_loss": float(ll), "roc_auc": float(auc)})

    print(
        f"    [CV] accuracy={acc:.3f}, log_loss={ll:.3f}, ROC AUC={auc:.3f}"
    )

    return metrics


def bootstrap_kernel_stability(
    X: np.ndarray,
    y: np.ndarray,
    base_result: KernelFitResult,
    cfg: Config,
    age: int,
    eye: str
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Bootstrap resampling of trials for stability of singular values and kernels.

    Returns:
        boot_S: (n_bootstrap, top_k) normalized singular values
        boot_corrs: (n_bootstrap,) kernel correlations with full-data kernel
    """

    n_samples, n_pixels = X.shape

    if cfg.n_bootstrap <= 0 or n_samples < 2:
        print("    [BOOT] Skipping bootstrap (n_bootstrap <= 0 or too few samples).")
        return None, None

    top_k = min(cfg.bootstrap_top_k, min(cfg.n_phi, cfg.n_theta))
    boot_S = np.zeros((cfg.n_bootstrap, top_k))
    boot_corrs = np.zeros(cfg.n_bootstrap)

    rng = np.random.RandomState(cfg.random_state + age + (0 if eye == "L" else 1))

    k_full = base_result.K.reshape(-1)
    k_full_centered = k_full - k_full.mean()
    denom_full = np.linalg.norm(k_full_centered)

    print(
        f"    [BOOT] Age {age}dpf, eye {eye}: "
        f"{cfg.n_bootstrap} bootstrap resamples, top_k={top_k}"
    )

    for b in range(cfg.n_bootstrap):
        idx = rng.choice(n_samples, size=n_samples, replace=True)
        Xb = X[idx]
        yb = y[idx]

        model = LogisticRegression(
            penalty="l2",
            C=cfg.logreg_C,
            solver="lbfgs",
            max_iter=1000,
            random_state=cfg.random_state,
        )
        model.fit(Xb, yb)

        coef_flat = model.coef_.reshape(-1)
        Kb = coef_flat.reshape(cfg.n_phi, cfg.n_theta)

        U_b, S_b, Vt_b = np.linalg.svd(Kb, full_matrices=False)
        if S_b.sum() > 0:
            S_norm = S_b / S_b.sum()
        else:
            S_norm = S_b

        boot_S[b, :] = S_norm[:top_k]

        k_b = Kb.reshape(-1)
        k_b_centered = k_b - k_b.mean()
        denom_b = np.linalg.norm(k_b_centered)
        if denom_b == 0 or denom_full == 0:
            corr = np.nan
        else:
            corr = np.dot(k_full_centered, k_b_centered) / (denom_full * denom_b)
        boot_corrs[b] = corr

    return boot_S, boot_corrs


# ---------------------------------------------------------
# Plotting
# ---------------------------------------------------------

def plot_results(results: List[KernelFitResult], cfg: Config):
    """
    Plot kernels and singular values from the full-data fits.
    """
    if not results:
        print("No results to plot.")
        return

    ages = sorted(list(set(r.age for r in results)))
    eyes = ["L", "R"]

    fig, axes = plt.subplots(
        len(ages),
        2,
        figsize=(8, 3 * len(ages)),
        squeeze=False
    )
    fig.suptitle("Reconstructed Kernels by Age and Eye")

    az_half = cfg.fov_az_deg / 2.0
    el_half = cfg.fov_el_deg / 2.0
    extent = [-az_half, az_half, -el_half, el_half]

    for i, age in enumerate(ages):
        for j, eye in enumerate(eyes):
            ax = axes[i, j]
            res = next(
                (r for r in results if r.age == age and r.eye == eye),
                None
            )
            if res is None:
                ax.text(0.5, 0.5, "No Data", ha="center", va="center")
                ax.axis("off")
                continue

            im = ax.imshow(res.K, origin="lower", extent=extent, cmap="RdBu_r")
            ax.set_title(f"Age {age} dpf - Eye {eye}")
            ax.set_xlabel("Azimuth (deg)")
            ax.set_ylabel("Elevation (deg)")
            plt.colorbar(im, ax=ax)

    plt.tight_layout()
    plt.savefig("kernels.png")
    plt.close()
    print("Saved kernels.png")

    plt.figure(figsize=(6, 4))
    for res in results:
        S = res.singular_values
        if S.sum() > 0:
            S = S / S.sum()
        label = f"{res.age}dpf-{res.eye}"
        plt.plot(S[:10], "o-", label=label)

    plt.title("Normalized Singular Values (full-data fits)")
    plt.xlabel("Component Index")
    plt.ylabel("Normalized singular value")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("singular_values.png")
    plt.close()
    print("Saved singular_values.png")


def plot_cv_metrics(results: List[KernelFitResult]):
    """
    Plot cross-validated accuracy and ROC AUC for each age/eye.
    """
    if not results:
        print("No results for CV metrics plot.")
        return

    labels = [f"{r.age}dpf-{r.eye}" for r in results]
    acc = [r.cv_metrics.get("accuracy", np.nan) for r in results]
    auc = [r.cv_metrics.get("roc_auc", np.nan) for r in results]

    x = np.arange(len(results))
    width = 0.35

    plt.figure(figsize=(7, 4))
    plt.bar(x - width / 2, acc, width, label="Accuracy")
    plt.bar(x + width / 2, auc, width, label="ROC AUC")
    plt.xticks(x, labels, rotation=45)
    plt.ylim(0.0, 1.0)
    plt.ylabel("Score")
    plt.title("Cross-validated performance by age and eye\n(y=1: away from stimulated eye)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("cv_metrics.png")
    plt.close()
    print("Saved cv_metrics.png")


def plot_bootstrap_singular_values(results: List[KernelFitResult], cfg: Config):
    """
    Plot mean ± 95% CI of normalized singular values across bootstrap samples.
    """
    boot_results = [r for r in results if r.bootstrap_singular_values is not None]
    if not boot_results:
        print("No bootstrap results to plot.")
        return

    ages = sorted(list(set(r.age for r in boot_results)))
    eyes = ["L", "R"]
    fig, axes = plt.subplots(
        len(ages),
        2,
        figsize=(8, 3 * len(ages)),
        squeeze=False
    )
    fig.suptitle("Bootstrap-normalized singular values (mean ± 95% CI)")

    for i, age in enumerate(ages):
        for j, eye in enumerate(eyes):
            ax = axes[i, j]
            res = next(
                (r for r in boot_results if r.age == age and r.eye == eye),
                None
            )
            if res is None or res.bootstrap_singular_values is None:
                ax.text(0.5, 0.5, "No Data", ha="center", va="center")
                ax.axis("off")
                continue

            bs = res.bootstrap_singular_values
            K = bs.shape[1]
            x = np.arange(K)
            mean = np.nanmean(bs, axis=0)
            lower = np.nanpercentile(bs, 2.5, axis=0)
            upper = np.nanpercentile(bs, 97.5, axis=0)

            ax.plot(x, mean, "o-")
            ax.fill_between(x, lower, upper, alpha=0.3)
            ax.set_title(f"Age {age} dpf - Eye {eye}")
            ax.set_xlabel("Component index")
            ax.set_ylabel("Normalized singular value")
            ax.grid(True)

    plt.tight_layout()
    plt.savefig("singular_values_bootstrap.png")
    plt.close()
    print("Saved singular_values_bootstrap.png")


def plot_behavior_curves(behavior_records: List[BehaviorSummaryRecord]):
    """
    Plot empirical P(away) vs size_param for each age/eye/dataset.
    Saves behavior_curves.png.
    """
    if not behavior_records:
        print("No behavior records to plot.")
        return

    # Group by (age, eye)
    grouped = defaultdict(list)
    for rec in behavior_records:
        grouped[(rec.age, rec.eye)].append(rec)

    ages = sorted(set(age for age, _ in grouped.keys()))
    eyes = ["L", "R"]

    fig, axes = plt.subplots(
        len(ages),
        2,
        figsize=(8, 3 * len(ages)),
        squeeze=False
    )
    fig.suptitle("Empirical P(away) vs size_param")

    for i, age in enumerate(ages):
        for j, eye in enumerate(eyes):
            ax = axes[i, j]
            recs = [r for (a, e), rs in grouped.items() if a == age and e == eye for r in rs]
            if not recs:
                ax.text(0.5, 0.5, "No Data", ha="center", va="center")
                ax.axis("off")
                continue

            # Further group by dataset_id
            ds_group = defaultdict(list)
            for r in recs:
                ds_group[r.dataset_id].append(r)

            for ds_id, ds_recs in sorted(ds_group.items()):
                ds_recs_sorted = sorted(ds_recs, key=lambda r: r.size_param)
                sizes = [r.size_param for r in ds_recs_sorted]
                p_away = [
                    r.n_away / (r.n_away + r.n_towards)
                    if (r.n_away + r.n_towards) > 0 else np.nan
                    for r in ds_recs_sorted
                ]
                ax.plot(sizes, p_away, "o-", label=f"ds{ds_id}")

            ax.set_title(f"Age {age} dpf - Eye {eye}")
            ax.set_xlabel("size_param (deg or distance)")
            ax.set_ylabel("P(away)")
            ax.set_ylim(0, 1)
            ax.grid(True)
            ax.legend()

    plt.tight_layout()
    plt.savefig("behavior_curves.png")
    plt.close()
    print("Saved behavior_curves.png")


def save_summary_tables(
    trial_stats: List[TrialStatsRecord],
    results: List[KernelFitResult],
    behavior_records: List[BehaviorSummaryRecord],
):
    """
    Save CSV summaries:
      - trial_structure.csv
      - cv_metrics.csv
      - bootstrap_singular_values_summary.csv
      - behavior_summary.csv
    """

    if trial_stats:
        df_trials = pd.DataFrame([ts.__dict__ for ts in trial_stats])
        df_trials.to_csv("trial_structure.csv", index=False)
        print("Saved trial_structure.csv")

    if results:
        rows = []
        for r in results:
            row = {"age": r.age, "eye": r.eye}
            row.update(r.cv_metrics)
            rows.append(row)
        df_cv = pd.DataFrame(rows)
        df_cv.to_csv("cv_metrics.csv", index=False)
        print("Saved cv_metrics.csv")

        boot_rows = []
        for r in results:
            bs = r.bootstrap_singular_values
            if bs is None:
                continue
            mean = np.nanmean(bs, axis=0)
            std = np.nanstd(bs, axis=0)
            low = np.nanpercentile(bs, 2.5, axis=0)
            high = np.nanpercentile(bs, 97.5, axis=0)
            for k in range(bs.shape[1]):
                boot_rows.append({
                    "age": r.age,
                    "eye": r.eye,
                    "component": k,
                    "mean": mean[k],
                    "std": std[k],
                    "ci2.5": low[k],
                    "ci97.5": high[k],
                })

        if boot_rows:
            df_boot = pd.DataFrame(boot_rows)
            df_boot.to_csv("bootstrap_singular_values_summary.csv", index=False)
            print("Saved bootstrap_singular_values_summary.csv")

    if behavior_records:
        df_beh = pd.DataFrame([b.__dict__ for b in behavior_records])
        df_beh["p_away"] = df_beh["n_away"] / (df_beh["n_away"] + df_beh["n_towards"])
        df_beh.to_csv("behavior_summary.csv", index=False)
        print("Saved behavior_summary.csv")


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():
    cfg = Config()

    all_results: List[KernelFitResult] = []
    all_trial_stats: List[TrialStatsRecord] = []
    all_behavior_records: List[BehaviorSummaryRecord] = []

    for age in sorted(cfg.datasets_by_age.keys()):
        print(f"\n=== Age {age} dpf ===")
        X_by_eye, y_by_eye, stats_records, beh_records_age = build_monocular_design_for_age(age, cfg)
        all_trial_stats.extend(stats_records)
        all_behavior_records.extend(beh_records_age)

        for eye in ("L", "R"):
            X = X_by_eye[eye]
            y = y_by_eye[eye]
            if X.shape[0] == 0:
                print(
                    f"  No monocular samples for eye {eye} at age {age}, "
                    f"skipping."
                )
                continue

            result = fit_kernel_logistic(X, y, cfg, age, eye)

            result.cv_metrics = evaluate_cv_metrics(X, y, cfg, age, eye)

            boot_S, boot_corr = bootstrap_kernel_stability(X, y, result, cfg, age, eye)
            result.bootstrap_singular_values = boot_S
            result.bootstrap_kernel_corrs = boot_corr
            if boot_corr is not None:
                mean_corr = np.nanmean(boot_corr)
                print(f"    [BOOT] mean kernel corr = {mean_corr:.3f}")

            all_results.append(result)

    print("\n=== Summary of singular values by age and eye (normalized, top-3) ===")
    for res in all_results:
        S = res.singular_values
        total = S.sum()
        norm_S = S / total if total > 0 else S
        print(
            f"Age {res.age}dpf, eye {res.eye}: "
            f"top-3 singular values (normalized) = {norm_S[:3]}"
        )

    plot_results(all_results, cfg)
    plot_cv_metrics(all_results)
    if cfg.n_bootstrap > 0:
        plot_bootstrap_singular_values(all_results, cfg)

    plot_behavior_curves(all_behavior_records)
    save_summary_tables(all_trial_stats, all_results, all_behavior_records)

    print("\nDONE.")


if __name__ == "__main__":
    main()
