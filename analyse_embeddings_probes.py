
import argparse
import csv
import json
import os
import pickle
from datetime import datetime

import numpy as np
import torch

try:
    import wandb
except ImportError:
    wandb = None


# ============================================================
# Configuration
# ============================================================

DEVICE = torch.device("cpu")
COMPUTE_DTYPE = torch.float32
CHUNK_SIZE = 32768

STRATEGIES = ("orthogonal", "diagonal", "random")


def configure_compute(device="auto", dtype="float32", cpu_threads=4):
    global DEVICE, COMPUTE_DTYPE

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but CUDA is unavailable.")

    DEVICE = torch.device(device)
    COMPUTE_DTYPE = torch.float64 if dtype == "float64" else torch.float32

    if cpu_threads and cpu_threads > 0:
        torch.set_num_threads(int(cpu_threads))
        try:
            from threadpoolctl import threadpool_limits
            threadpool_limits(limits=int(cpu_threads))
        except ImportError:
            pass

    if DEVICE.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    return str(DEVICE)


def as_tensor(value, dtype=None):
    if isinstance(value, torch.Tensor):
        return value.to(device=DEVICE, dtype=dtype or COMPUTE_DTYPE)

    return torch.as_tensor(
        value,
        device=DEVICE,
        dtype=dtype or COMPUTE_DTYPE,
    )


def tensor_to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()

    return np.asarray(value)


def scalar(value):
    return (
        float(value.detach().item())
        if isinstance(value, torch.Tensor)
        else float(value)
    )


# ============================================================
# General utilities
# ============================================================

def login_wandb():
    if wandb is None:
        raise RuntimeError("W&B requested but wandb is not installed.")

    api_key = os.environ.get("WANDB_API_KEY", "").strip()

    if not api_key:
        raise RuntimeError("Set WANDB_API_KEY in the environment.")

    success = wandb.login(
        key=api_key,
        relogin=True,
        timeout=60,
    )

    if not success:
        raise RuntimeError("W&B authentication failed.")


def wb_log(data):
    if wandb is not None and wandb.run is not None:
        wandb.log(data)


def json_safe(value):
    if isinstance(value, dict):
        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]

    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if np.isfinite(value) else None

    return value


def save_json(path, data):
    parent = os.path.dirname(path)

    if parent:
        os.makedirs(parent, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            json_safe(data),
            f,
            indent=2,
            allow_nan=False,
        )


def safe_mean(values):
    values = np.asarray(values, dtype=float)

    if not values.size:
        return None

    result = float(np.mean(values))
    return result if np.isfinite(result) else None


def write_csv(path, fieldnames, rows):
    parent = os.path.dirname(path)

    if parent:
        os.makedirs(parent, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow({
                key: json_safe(row.get(key))
                for key in fieldnames
            })


# ============================================================
# Loading embeddings and labels
# ============================================================

def load_embeddings(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    ext = os.path.splitext(path)[1].lower()

    if ext == ".pkl":
        with open(path, "rb") as f:
            payload = pickle.load(f)

        if not isinstance(payload, dict):
            raise ValueError("Pickle payload must be a dictionary.")

        return payload

    if ext == ".npz":
        with np.load(path, allow_pickle=True) as data:
            return {
                key: data[key]
                for key in data.files
            }

    raise ValueError("Embeddings must be .pkl or .npz")


def select_embedding_matrix(payload):
    if "image_embeds" not in payload:
        raise KeyError("Embedding payload is missing image_embeds.")

    source = np.asarray(payload["image_embeds"])

    if source.ndim != 2 or not source.size:
        raise ValueError(
            f"Expected non-empty 2D image_embeds; got {source.shape}."
        )

    X = torch.as_tensor(
        np.ascontiguousarray(source),
        device=DEVICE,
        dtype=COMPUTE_DTYPE,
    )

    if not bool(torch.isfinite(X).all()):
        raise ValueError(
            "image_embeds contains NaN or infinite values."
        )

    # This centred matrix is used for representation-geometry analyses.
    # Probe accuracy is evaluated separately on the original cached matrix.
    X = X - X.mean(dim=0, keepdim=True)

    info = {
        "type": "image_embeds",
        "sample_count": int(X.shape[0]),
        "hidden_dim": int(X.shape[1]),
        "centering": "global_sample_mean_subtracted",
        "geometry_embedding_centering": (
            "global_sample_mean_subtracted"
        ),
        "accuracy_embedding_centering": "none",
        "compute_device": str(DEVICE),
        "compute_dtype": str(COMPUTE_DTYPE).replace("torch.", ""),
    }

    return X, info


def infer_heads_from_payload(payload):
    values = payload.get("values")

    if isinstance(values, dict) and values:
        return sorted(values.keys())

    heads = [
        key[len("values_"):]
        for key in payload
        if isinstance(key, str) and key.startswith("values_")
    ]

    return sorted(set(heads))


def _explicit_class_ids_for_head(payload, head):
    candidates = []

    for key in (
        "class_ids",
        "original_class_ids",
        "label_ids",
        "class_id_values",
    ):
        value = payload.get(key)

        if isinstance(value, dict):
            candidates.append(value.get(head))

    meta = payload.get("meta")

    if isinstance(meta, dict):
        for key in (
            "class_ids",
            "original_class_ids",
            "label_ids",
            "class_id_values",
        ):
            value = meta.get(key)

            if isinstance(value, dict):
                candidates.append(value.get(head))

        head_meta = meta.get(head)

        if isinstance(head_meta, dict):
            for key in (
                "class_ids",
                "original_class_ids",
                "label_ids",
                "class_id_values",
            ):
                candidates.append(head_meta.get(key))

    for candidate in candidates:
        if candidate is None:
            continue

        arr = np.asarray(candidate)

        if (
            arr.ndim != 1
            or not np.issubdtype(arr.dtype, np.integer)
        ):
            raise ValueError(
                f"Invalid explicit class IDs for {head}."
            )

        return arr.astype(np.int64, copy=False)

    return None


def get_y_and_values_for_head(payload, head):
    raw_y = None
    values_list = None

    if (
        isinstance(payload.get("y"), dict)
        and isinstance(payload.get("values"), dict)
    ):
        if head in payload["y"] and head in payload["values"]:
            raw_y = np.asarray(payload["y"][head])
            values_list = list(payload["values"][head])

    if raw_y is None:
        y_key = f"y_{head}"
        values_key = f"values_{head}"

        if y_key not in payload or values_key not in payload:
            raise KeyError(
                f"Missing labels or values for factor {head}."
            )

        raw_y = np.asarray(payload[y_key])
        values_list = list(payload[values_key])

    if raw_y.ndim != 1:
        raise ValueError(
            f"Labels for {head} must be one-dimensional."
        )

    if not np.issubdtype(raw_y.dtype, np.integer):
        if (
            not np.all(np.isfinite(raw_y))
            or not np.all(raw_y == np.floor(raw_y))
        ):
            raise ValueError(
                f"Labels for {head} must be integer class IDs."
            )

    y = raw_y.astype(np.int64, copy=False)

    if y.size and y.min() < 0:
        raise ValueError(
            f"Negative class ID found for {head}."
        )

    if not values_list:
        raise ValueError(
            f"No class values supplied for {head}."
        )

    observed = np.unique(y)

    # --------------------------------------------------------
    # MPI3D axis-label handling
    # --------------------------------------------------------
    # MPI3D retains original axis IDs when downsampling.
    # With 10 retained bins, the vocabulary can be:
    #
    # [0, 4, 9, 13, 17, 22, 26, 30, 35, 39]
    #
    # The labels in y use these original IDs, whereas analysis
    # operations such as bincount and means indexing require
    # contiguous indices 0-9.
    #
    # Use the values list as the original-ID mapping. This check
    # happens BEFORE the ordinary vocabulary-range check because
    # a subset of observed sparse IDs could otherwise accidentally
    # fall below len(values_list) and be treated as contiguous.
    # --------------------------------------------------------

    is_mpi3d_axis = head in (
        "horizontal-axis",
        "vertical-axis",
    )

    if is_mpi3d_axis:
        candidate_ids = np.asarray(values_list)

        if (
            candidate_ids.ndim == 1
            and np.issubdtype(
                candidate_ids.dtype,
                np.integer,
            )
        ):
            candidate_ids = candidate_ids.astype(
                np.int64,
                copy=False,
            )

            contiguous_ids = np.arange(
                len(candidate_ids),
                dtype=np.int64,
            )

            if not np.array_equal(
                candidate_ids,
                contiguous_ids,
            ):
                explicit_ids = _explicit_class_ids_for_head(
                    payload,
                    head,
                )

                if explicit_ids is None:
                    explicit_ids = candidate_ids

                if (
                    len(explicit_ids) != len(values_list)
                    or len(np.unique(explicit_ids)) != len(explicit_ids)
                ):
                    raise ValueError(
                        f"Invalid explicit class-ID mapping for {head}."
                    )

                id_to_index = {
                    int(class_id): i
                    for i, class_id in enumerate(explicit_ids)
                }

                unknown = sorted(
                    set(map(int, observed)) - set(id_to_index)
                )

                if unknown:
                    raise ValueError(
                        f"Unknown class IDs for {head}: {unknown[:10]}"
                    )

                y = np.fromiter(
                    (
                        id_to_index[int(value)]
                        for value in y
                    ),
                    dtype=np.int64,
                    count=len(y),
                )

                return y, values_list

    # Standard case: labels are already contiguous.
    if not y.size or int(y.max()) < len(values_list):
        return y, values_list

    # For other datasets or factors, use an explicit saved mapping
    # whenever labels fall outside the vocabulary range.
    explicit_ids = _explicit_class_ids_for_head(
        payload,
        head,
    )

    if explicit_ids is None:
        raise ValueError(
            f"Labels for {head} use IDs outside the vocabulary range, "
            "but no explicit class_ids/original_class_ids/label_ids "
            "mapping was found."
        )

    if (
        len(explicit_ids) != len(values_list)
        or len(np.unique(explicit_ids)) != len(explicit_ids)
    ):
        raise ValueError(
            f"Invalid explicit class-ID mapping for {head}."
        )

    id_to_index = {
        int(class_id): i
        for i, class_id in enumerate(explicit_ids)
    }

    unknown = sorted(
        set(map(int, observed)) - set(id_to_index)
    )

    if unknown:
        raise ValueError(
            f"Unknown class IDs for {head}: {unknown[:10]}"
        )

    y = np.fromiter(
        (id_to_index[int(value)] for value in y),
        dtype=np.int64,
        count=len(y),
    )

    return y, values_list


def validate_embedding_label_lengths(payload, embedding_count, heads):
    """Check all factor label arrays against the embedding row count."""

    errors = []

    for head in heads:
        y, _ = get_y_and_values_for_head(payload, head)

        if len(y) != embedding_count:
            errors.append(
                f"{head}: {len(y)} labels versus "
                f"{embedding_count} embedding rows"
            )

    if errors:
        raise ValueError(
            "Embedding/label row-count mismatch:\n  "
            + "\n  ".join(errors)
        )


# ============================================================
# Loading strategy-specific probe JSON and weights
# ============================================================

def load_probes_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_head_weights(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    with np.load(path, allow_pickle=True) as data:
        return {
            key: data[key]
            for key in data.files
        }


def resolve_weights_path(meta, probes_json_path, strategy, head):
    configured = meta.get("weights_path")

    if isinstance(configured, str):
        if os.path.exists(configured):
            return configured

        relative = os.path.join(
            os.path.dirname(probes_json_path),
            configured,
        )

        if os.path.exists(relative):
            return relative

    prefix = os.path.splitext(probes_json_path)[0]

    candidates = [
        f"{prefix}_{strategy}_{head}.npz",
        f"{prefix}_{head}.npz",
    ]

    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate

    return None


def load_strategy_probes(probes_json, strategy, probes_json_path):
    strategy_data = (
        probes_json.get("strategies") or {}
    ).get(strategy)

    if not isinstance(strategy_data, dict):
        raise KeyError(
            f"Probe JSON has no strategies['{strategy}'] entry. "
            "Expected strategies.orthogonal, strategies.diagonal, "
            "and strategies.random."
        )

    probes = strategy_data.get("probes") or {}

    weights = {}
    weight_paths = {}
    missing_weights = {}

    for head, meta in probes.items():
        if not isinstance(meta, dict):
            missing_weights[head] = (
                "Probe metadata is not a dictionary."
            )
            continue

        path = resolve_weights_path(
            meta,
            probes_json_path,
            strategy,
            head,
        )

        if path is None:
            missing_weights[head] = (
                "Could not locate saved classifier weights."
            )
            continue

        weights[head] = load_head_weights(path)
        weight_paths[head] = path

    return (
        strategy_data,
        probes,
        weights,
        weight_paths,
        missing_weights,
    )


# ============================================================
# Split loading and validation
# ============================================================

def load_sampling_split(probes_json, probes_json_path):
    split_path = probes_json.get("split_path")

    if not split_path:
        return None, "No split_path in probe JSON."

    candidates = [split_path]

    if not os.path.isabs(split_path):
        candidates.append(
            os.path.join(
                os.path.dirname(probes_json_path),
                split_path,
            )
        )

    for candidate in candidates:
        if os.path.exists(candidate):
            with np.load(candidate, allow_pickle=True) as data:
                split = {
                    key: np.asarray(data[key])
                    for key in data.files
                }

            return split, candidate

    return None, f"Split file not found: {split_path}"


def get_split_array(all_split_arrays, candidate_keys):
    """Return the first matching split array key."""

    for key in candidate_keys:
        if key in all_split_arrays:
            return np.asarray(all_split_arrays[key])

    return None


def get_strategy_split(all_split_arrays, strategy):
    """Support both short and explicit example-index split keys."""

    if all_split_arrays is None:
        return None

    train_candidates = (
        f"{strategy}_train",
        f"{strategy}_train_examples",
    )

    train = get_split_array(
        all_split_arrays,
        train_candidates,
    )

    if train is None:
        raise KeyError(
            f"Split file is missing both '{strategy}_train' and "
            f"'{strategy}_train_examples'."
        )

    validation = get_split_array(
        all_split_arrays,
        ("validation", "validation_examples"),
    )

    test = get_split_array(
        all_split_arrays,
        ("test", "test_examples"),
    )

    if validation is None:
        raise KeyError(
            "Split file is missing validation or validation_examples."
        )

    if test is None:
        raise KeyError(
            "Split file is missing test or test_examples."
        )

    return {
        "train": np.asarray(train),
        "validation": np.asarray(validation),
        "test": np.asarray(test),
    }


def _combination_set(array):
    array = np.asarray(array)

    if array.size == 0:
        return set()

    if array.ndim != 2:
        raise ValueError(
            f"Expected a 2D combination array; got {array.shape}."
        )

    return {
        tuple(row.tolist())
        for row in array
    }


def _check_saved_combinations(
    result,
    all_split_arrays,
    key,
    expected,
    description,
):
    if key not in all_split_arrays:
        result["split_validation_errors"].append(
            f"Split file is missing '{key}'."
        )
        return False

    saved = np.asarray(all_split_arrays[key])
    expected = np.asarray(expected)

    if saved.ndim != 2 or expected.ndim != 2:
        result["split_validation_errors"].append(
            f"Saved {description} in '{key}' must be a "
            "two-dimensional combination array."
        )
        return False

    saved_unique = np.unique(saved, axis=0)
    expected_unique = np.unique(expected, axis=0)

    saved_has_duplicates = len(saved_unique) != len(saved)
    expected_has_duplicates = len(expected_unique) != len(expected)

    combinations_match = (
        saved_unique.shape == expected_unique.shape
        and np.array_equal(saved_unique, expected_unique)
    )

    if (
        saved_has_duplicates
        or expected_has_duplicates
        or not combinations_match
    ):
        problems = []

        if saved_has_duplicates:
            problems.append(
                "saved array contains duplicate combinations"
            )

        if expected_has_duplicates:
            problems.append(
                "reconstructed array contains duplicate combinations"
            )

        if not combinations_match:
            problems.append(
                "saved and reconstructed combination sets differ"
            )

        result["split_validation_errors"].append(
            f"Saved {description} in '{key}' is invalid: "
            + "; ".join(problems)
            + "."
        )
        return False

    return True


def _validated_row_indices(result, values, description, n_examples):
    """Validate row indices before converting them to int64."""

    indices = np.asarray(values)

    if indices.ndim != 1:
        result["split_validation_errors"].append(
            f"{description} indices must be one-dimensional."
        )
        return None

    if not np.issubdtype(indices.dtype, np.integer):
        try:
            finite = np.all(np.isfinite(indices))
            integral = np.all(indices == np.floor(indices))
        except (TypeError, ValueError):
            finite = False
            integral = False

        if not finite or not integral:
            result["split_validation_errors"].append(
                f"{description} indices must be integers."
            )
            return None

    indices = indices.astype(np.int64, copy=False)

    if indices.size and (
        indices.min() < 0 or indices.max() >= n_examples
    ):
        result["split_validation_errors"].append(
            f"{description} indices are outside "
            f"[0, {n_examples - 1}]."
        )
        return None

    if len(np.unique(indices)) != len(indices):
        result["split_validation_errors"].append(
            f"{description} indices contain duplicates."
        )

    return indices


def _validate_saved_combination_metadata(
    result,
    payload,
    all_split_arrays,
    combinations,
    inverse,
    strategy_train_combinations,
):
    """Audit combination arrays written by train_probe.py."""

    if "combos" in all_split_arrays:
        saved_combos = np.asarray(all_split_arrays["combos"])

        if (
            saved_combos.shape != combinations.shape
            or not np.array_equal(saved_combos, combinations)
        ):
            result["split_validation_errors"].append(
                "Saved 'combos' does not match the unique combinations "
                "derived from the factor labels."
            )
    else:
        result["split_validation_errors"].append(
            "Split file is missing 'combos'."
        )

    if "inverse" in all_split_arrays:
        saved_inverse = np.asarray(all_split_arrays["inverse"])

        if (
            saved_inverse.shape != inverse.shape
            or not np.array_equal(saved_inverse, inverse)
        ):
            result["split_validation_errors"].append(
                "Saved 'inverse' does not match the inverse mapping "
                "derived from the factor labels."
            )
    else:
        result["split_validation_errors"].append(
            "Split file is missing 'inverse'."
        )

    for strategy in STRATEGIES:
        train_key = f"{strategy}_train_combinations"

        if strategy not in strategy_train_combinations:
            continue

        expected = strategy_train_combinations[strategy]

        _check_saved_combinations(
            result,
            all_split_arrays,
            train_key,
            expected,
            f"{strategy} training combinations",
        )

    union_key = "training_union_combinations"

    if union_key in all_split_arrays:
        expected_union = (
            np.unique(
                np.concatenate(
                    [
                        strategy_train_combinations[strategy]
                        for strategy in STRATEGIES
                    ],
                    axis=0,
                ),
                axis=0,
            )
            if strategy_train_combinations
            else np.empty(
                (0, combinations.shape[1]),
                dtype=combinations.dtype,
            )
        )

        _check_saved_combinations(
            result,
            all_split_arrays,
            union_key,
            expected_union,
            "training union combinations",
        )
    else:
        result["split_validation_errors"].append(
            "Split file is missing 'training_union_combinations'."
        )

    for name, candidate_keys in (
        (
            "evaluation_pool_combinations",
            ("evaluation_pool_examples",),
        ),
        (
            "validation_combinations",
            ("validation", "validation_examples"),
        ),
        (
            "test_combinations",
            ("test", "test_examples"),
        ),
    ):
        row_indices = get_split_array(
            all_split_arrays,
            candidate_keys,
        )

        if row_indices is None:
            result["split_validation_errors"].append(
                f"Cannot audit '{name}': corresponding row indices "
                "are missing."
            )
            continue

        row_indices = _validated_row_indices(
            result,
            row_indices,
            name,
            len(inverse),
        )

        if row_indices is None:
            continue

        expected = (
            np.unique(
                combinations[inverse[row_indices]],
                axis=0,
            )
            if row_indices.size
            else np.empty(
                (0, combinations.shape[1]),
                dtype=combinations.dtype,
            )
        )

        _check_saved_combinations(
            result,
            all_split_arrays,
            name,
            expected,
            name,
        )


def build_sampling_robustness_metadata(
    payload,
    probes_json,
    split,
    strategy,
    sampler_metadata=None,
    all_split_arrays=None,
):
    """Audit actual row and combination splits."""

    sampling_metadata = probes_json.get(
        "sampling_details",
        probes_json.get("sampling", {}),
    )

    if not isinstance(sampling_metadata, dict):
        sampling_metadata = {}

    saved_heads = sampling_metadata.get("heads")

    if saved_heads is None:
        heads = infer_heads_from_payload(payload)
    else:
        if (
            not isinstance(saved_heads, (list, tuple))
            or not saved_heads
        ):
            raise ValueError(
                "Saved sampling metadata 'heads' must be a "
                "non-empty list or tuple."
            )

        heads = list(saved_heads)

        if any(
            not isinstance(head, str) or not head
            for head in heads
        ):
            raise ValueError(
                "Saved sampling metadata 'heads' contains "
                "an invalid factor name."
            )

        if len(set(heads)) != len(heads):
            raise ValueError(
                "Saved sampling metadata 'heads' contains duplicates."
            )

        payload_heads = set(infer_heads_from_payload(payload))

        missing_heads = [
            head for head in heads
            if head not in payload_heads
        ]

        if missing_heads:
            raise ValueError(
                "Saved sampling metadata contains factor names "
                "that are missing from the embedding payload: "
                f"{missing_heads}"
            )

    if not heads:
        raise ValueError(
            "No factor heads could be inferred for the split audit."
        )

    label_columns = [
        get_y_and_values_for_head(payload, head)[0]
        for head in heads
    ]

    n = len(label_columns[0])

    if any(len(values) != n for values in label_columns):
        raise ValueError(
            "Factor label arrays have inconsistent lengths."
        )

    combinations, inverse = np.unique(
        np.stack(label_columns, axis=1),
        axis=0,
        return_inverse=True,
    )

    result = {
        "strategy": strategy,
        "factor_names": heads,
        "n_examples": int(n),
        "n_unique_combinations": int(len(combinations)),
        "sampler_metadata": sampler_metadata or {},
        "split_valid": False,
        "split_validation_errors": [],
        "split_sizes": {},
        "n_combinations": {},
        "combination_disjointness": {},
        "factor_value_support": {},
        "is_compositional_split": False,
    }

    if split is None:
        result["split_validation_errors"].append(
            "No split arrays available."
        )
        return result

    arrays = {}

    for name in ("train", "validation", "test"):
        if name not in split:
            result["split_validation_errors"].append(
                f"Missing {name} indices."
            )
            continue

        idx = np.asarray(split[name])

        if idx.ndim != 1:
            result["split_validation_errors"].append(
                f"{name} indices must be one-dimensional."
            )
            continue

        if not np.issubdtype(idx.dtype, np.integer):
            try:
                finite = np.all(np.isfinite(idx))
                integral = np.all(idx == np.floor(idx))
            except (TypeError, ValueError):
                finite = False
                integral = False

            if not finite or not integral:
                result["split_validation_errors"].append(
                    f"{name} indices must be integers."
                )
                continue

        idx = idx.astype(np.int64, copy=False)

        if idx.size and (
            idx.min() < 0 or idx.max() >= n
        ):
            result["split_validation_errors"].append(
                f"{name} indices are outside [0, {n - 1}]."
            )
            continue

        if len(np.unique(idx)) != len(idx):
            result["split_validation_errors"].append(
                f"{name} contains duplicate row indices."
            )

        arrays[name] = idx
        result["split_sizes"][name] = int(len(idx))

    # --------------------------------------------------------
    # Row-level disjointness
    # --------------------------------------------------------

    split_names = ("train", "validation", "test")

    for i, first in enumerate(split_names):
        for second in split_names[i + 1:]:
            if first in arrays and second in arrays:
                overlap = np.intersect1d(
                    arrays[first],
                    arrays[second],
                )

                result["combination_disjointness"][
                    f"{first}_{second}_row_disjoint"
                ] = bool(len(overlap) == 0)

                if len(overlap):
                    result["split_validation_errors"].append(
                        f"{first} and {second} share row indices."
                    )

    # --------------------------------------------------------
    # Actual combinations for this strategy's row splits
    # --------------------------------------------------------

    combo_sets = {}

    for name, idx in arrays.items():
        combos = (
            np.unique(combinations[inverse[idx]], axis=0)
            if idx.size
            else np.empty(
                (0, len(heads)),
                dtype=combinations.dtype,
            )
        )

        combo_sets[name] = combos
        result["n_combinations"][name] = int(len(combos))

    # --------------------------------------------------------
    # Read all three training sets from the saved NPZ
    # --------------------------------------------------------

    strategy_train_combinations = {}
    all_strategy_train_rows = {}

    if all_split_arrays is not None:
        for train_strategy in STRATEGIES:
            train_rows = get_split_array(
                all_split_arrays,
                (
                    f"{train_strategy}_train",
                    f"{train_strategy}_train_examples",
                ),
            )

            if train_rows is None:
                result["split_validation_errors"].append(
                    f"Split file is missing training rows for "
                    f"{train_strategy}."
                )
                continue

            train_rows = _validated_row_indices(
                result,
                train_rows,
                f"{train_strategy} training",
                n,
            )

            if train_rows is None:
                continue

            all_strategy_train_rows[train_strategy] = train_rows

            train_combos = (
                np.unique(
                    combinations[inverse[train_rows]],
                    axis=0,
                )
                if train_rows.size
                else np.empty(
                    (0, len(heads)),
                    dtype=combinations.dtype,
                )
            )

            strategy_train_combinations[train_strategy] = train_combos

    else:
        if "train" in arrays:
            strategy_train_combinations[strategy] = combo_sets["train"]
            all_strategy_train_rows[strategy] = arrays["train"]

    # --------------------------------------------------------
    # Training union and held-out combination disjointness
    # --------------------------------------------------------

    if all_strategy_train_rows:
        union_train_rows = np.unique(
            np.concatenate(
                list(all_strategy_train_rows.values())
            )
        )

        union_train_combinations = (
            np.unique(
                combinations[inverse[union_train_rows]],
                axis=0,
            )
            if union_train_rows.size
            else np.empty(
                (0, len(heads)),
                dtype=combinations.dtype,
            )
        )

        union_train_set = _combination_set(
            union_train_combinations
        )

        result["n_combinations"]["training_union"] = int(
            len(union_train_combinations)
        )

        result["n_training_union_examples"] = int(
            len(union_train_rows)
        )

        result["combination_disjointness"][
            "training_union_rows_count"
        ] = int(len(union_train_rows))

        for heldout in ("validation", "test"):
            if heldout not in combo_sets:
                continue

            heldout_set = _combination_set(
                combo_sets[heldout]
            )

            disjoint = (
                len(union_train_set.intersection(heldout_set)) == 0
            )

            result["combination_disjointness"][
                f"{heldout}_combinations_disjoint_from_training_union"
            ] = bool(disjoint)

            if not disjoint:
                result["split_validation_errors"].append(
                    f"{heldout} contains combinations present in "
                    "the union of the three training sets."
                )

    # --------------------------------------------------------
    # Validation/test disjointness
    # --------------------------------------------------------

    if (
        "validation" in combo_sets
        and "test" in combo_sets
    ):
        val_set = _combination_set(combo_sets["validation"])
        test_set = _combination_set(combo_sets["test"])

        disjoint = len(val_set.intersection(test_set)) == 0

        result["combination_disjointness"][
            "validation_test_combinations_disjoint"
        ] = bool(disjoint)

        if not disjoint:
            result["split_validation_errors"].append(
                "Validation and test contain overlapping combinations."
            )

    # --------------------------------------------------------
    # Factor-value coverage for this strategy's training set
    # --------------------------------------------------------

    train_values = {}

    if "train" in arrays:
        train_values = {
            head: set(
                map(
                    int,
                    np.unique(
                        label_columns[j][arrays["train"]]
                    ),
                )
            )
            for j, head in enumerate(heads)
        }

    for heldout in ("validation", "test"):
        if heldout not in arrays or "train" not in arrays:
            continue

        support = {}

        for j, head in enumerate(heads):
            heldout_values = set(
                map(
                    int,
                    np.unique(
                        label_columns[j][arrays[heldout]]
                    ),
                )
            )

            missing = sorted(
                heldout_values - train_values.get(head, set())
            )

            support[head] = {
                "n_train_values": len(
                    train_values.get(head, set())
                ),
                "n_heldout_values": len(heldout_values),
                "unsupported_heldout_class_ids": missing,
                "supported": len(missing) == 0,
            }

            if missing:
                result["split_validation_errors"].append(
                    f"{heldout} contains unseen values for "
                    f"{head}: {missing[:10]}"
                )

        result["factor_value_support"][heldout] = support

    # --------------------------------------------------------
    # Validate saved combination metadata
    # --------------------------------------------------------

    if all_split_arrays is not None:
        _validate_saved_combination_metadata(
            result,
            payload,
            all_split_arrays,
            combinations,
            inverse,
            strategy_train_combinations,
        )

    # --------------------------------------------------------
    # Final status
    # --------------------------------------------------------

    required_splits_present = all(
        name in arrays
        for name in ("train", "validation", "test")
    )

    result["split_valid"] = bool(
        required_splits_present
        and not result["split_validation_errors"]
    )

    support_ok = all(
        all(
            entry["supported"]
            for entry in result["factor_value_support"].get(
                part,
                {},
            ).values()
        )
        for part in ("validation", "test")
    ) and all(
        part in result["factor_value_support"]
        for part in ("validation", "test")
    )

    combo_disjoint = all(
        result["combination_disjointness"].get(
            f"{part}_combinations_disjoint_from_training_union"
        ) is True
        for part in ("validation", "test")
    )

    val_test_disjoint = (
        result["combination_disjointness"].get(
            "validation_test_combinations_disjoint"
        ) is True
    )

    nonempty = all(
        result["split_sizes"].get(part, 0) > 0
        for part in ("train", "validation", "test")
    )

    result["all_heldout_factor_values_seen_in_train"] = bool(
        support_ok
    )

    result["heldout_combinations_disjoint_from_training_union"] = bool(
        combo_disjoint
    )

    result["is_compositional_split"] = bool(
        result["split_valid"]
        and nonempty
        and support_ok
        and combo_disjoint
        and val_test_disjoint
    )

    return result


# ============================================================
# Concept-value means
# ============================================================

def compute_concept_value_means_from_matrix(
    X_use,
    payload,
    heads=None,
    center_per_concept=True,
):
    X = as_tensor(X_use)
    n, dim = X.shape

    if heads is None:
        heads = infer_heads_from_payload(payload)

    raw = {}
    centered = {}

    for head in heads:
        y_np, values = get_y_and_values_for_head(
            payload,
            head,
        )

        if len(y_np) != n:
            raise ValueError(
                f"Labels for {head} do not match embedding count."
            )

        y = torch.as_tensor(
            y_np,
            device=DEVICE,
            dtype=torch.long,
        )

        num_classes = len(values)

        counts = torch.bincount(
            y,
            minlength=num_classes,
        )

        sums = torch.zeros(
            (num_classes, dim),
            device=DEVICE,
            dtype=X.dtype,
        )

        sums.index_add_(0, y, X)

        means = (
            sums
            / counts.clamp_min(1).to(X.dtype).unsqueeze(1)
        )

        active = counts > 0

        factor_mean = (
            means[active].mean(dim=0)
            if bool(active.any())
            else torch.zeros(
                dim,
                device=DEVICE,
                dtype=X.dtype,
            )
        )

        directions = means.clone()

        if center_per_concept and bool(active.any()):
            directions[active] -= factor_mean

        directions[~active] = 0

        raw[head] = {
            "labels": list(values),
            "means": tensor_to_numpy(means),
            "counts": tensor_to_numpy(counts).astype(np.int64),
        }

        centered[head] = {
            "labels": list(values),
            "means": tensor_to_numpy(directions),
            "counts": tensor_to_numpy(counts).astype(np.int64),
            "factor_mean": tensor_to_numpy(factor_mean),
        }

    return raw, centered


# ============================================================
# Dimensionality and orthogonality
# ============================================================

def k_at_threshold(evr, threshold=0.95):
    evr = np.asarray(evr, dtype=float)

    if not evr.size:
        return 0

    return min(
        int(
            np.searchsorted(
                np.cumsum(evr),
                threshold,
                side="left",
            )
        ) + 1,
        len(evr),
    )


def norm_rows(matrix, eps=1e-12):
    matrix = as_tensor(matrix)

    norms = torch.linalg.vector_norm(
        matrix,
        dim=1,
        keepdim=True,
    )

    valid = norms[:, 0] > eps

    output = torch.zeros_like(matrix)
    output[valid] = matrix[valid] / norms[valid]

    return output, valid


def compute_means_metrics_and_orthogonality(
    vocab,
    prefix="",
):
    metrics = {
        "k95_means": {},
        "k95_normalized": {},
        "active_value_counts": {},
        "pairwise_pairs": [],
        "avg_same_concept_abs_cos": None,
        "std_same_concept_abs_cos": None,
        "n_same_concept_pairs": 0,
        "avg_cross_concept_abs_cos": None,
        "std_cross_concept_abs_cos": None,
        "n_cross_concept_pairs": 0,
        "value_direction_labels": [],
        "value_direction_cosine_matrix": [],
    }

    heads = list(vocab)
    normalized = {}
    direction_labels = []
    direction_vectors = []

    for head, info in vocab.items():
        counts = np.asarray(
            info["counts"],
            dtype=np.int64,
        )

        active = counts > 0
        means = as_tensor(
            np.asarray(info["means"])[active]
        )

        n_values = int(active.sum())

        metrics["active_value_counts"][head] = n_values

        if n_values <= 1:
            k95 = 0
        else:
            centred = means - means.mean(
                dim=0,
                keepdim=True,
            )

            singular_values = torch.linalg.svdvals(centred)
            variance = singular_values.square()
            total = scalar(variance.sum())

            evr = (
                tensor_to_numpy(variance / total)
                if total > 0
                else []
            )

            k95 = (
                k_at_threshold(evr)
                if total > 0
                else 0
            )

        metrics["k95_means"][head] = int(k95)

        metrics["k95_normalized"][head] = (
            float(k95 / n_values)
            if n_values
            else None
        )

        vectors, valid = norm_rows(means)
        normalized[head] = vectors[valid]

        labels = info.get(
            "labels",
            list(range(len(counts))),
        )

        active_indices = np.flatnonzero(active)
        valid_indices = tensor_to_numpy(valid).astype(bool)

        for idx in active_indices[valid_indices]:
            direction_labels.append({
                "factor": head,
                "value": str(labels[idx]),
            })

        direction_vectors.extend(vectors[valid].unbind(0))

        if prefix:
            wb_log({
                f"{prefix}/{head}/k95_means": int(k95),
                f"{prefix}/{head}/k95_normalized": (
                    metrics["k95_normalized"][head]
                ),
            })

    within = []
    cross = []

    for i, head_a in enumerate(heads):
        va = normalized[head_a]

        for head_b in heads[i:]:
            vb = normalized[head_b]

            if not va.shape[0] or not vb.shape[0]:
                values = torch.empty(0, device=DEVICE)
            else:
                similarities = torch.abs(va @ vb.T)

                if head_a == head_b:
                    indices = torch.triu_indices(
                        similarities.shape[0],
                        similarities.shape[1],
                        offset=1,
                        device=DEVICE,
                    )

                    values = similarities[
                        indices[0],
                        indices[1],
                    ]
                else:
                    values = similarities.reshape(-1)

            mean_value = (
                scalar(values.mean())
                if values.numel()
                else None
            )

            std_value = (
                scalar(values.std(unbiased=True))
                if values.numel() > 1
                else (
                    0.0
                    if values.numel() == 1
                    else None
                )
            )

            metrics["pairwise_pairs"].append({
                "factor_a": head_a,
                "factor_b": head_b,
                "mean_abs_cos": mean_value,
                "std_value_pair_abs_cos": std_value,
                "pair_type": (
                    "within_concept"
                    if head_a == head_b
                    else "cross_concept"
                ),
            })

            if mean_value is not None:
                (
                    within
                    if head_a == head_b
                    else cross
                ).append(mean_value)

    metrics["avg_same_concept_abs_cos"] = safe_mean(within)

    metrics["std_same_concept_abs_cos"] = (
        float(np.std(within, ddof=1))
        if len(within) > 1
        else (
            0.0
            if len(within) == 1
            else None
        )
    )

    metrics["n_same_concept_pairs"] = len(within)

    metrics["avg_cross_concept_abs_cos"] = safe_mean(cross)

    metrics["std_cross_concept_abs_cos"] = (
        float(np.std(cross, ddof=1))
        if len(cross) > 1
        else (
            0.0
            if len(cross) == 1
            else None
        )
    )

    metrics["n_cross_concept_pairs"] = len(cross)

    if direction_vectors:
        stacked = torch.stack(direction_vectors)
        matrix = torch.abs(stacked @ stacked.T)

        metrics["value_direction_labels"] = direction_labels
        metrics["value_direction_cosine_matrix"] = (
            tensor_to_numpy(matrix).tolist()
        )

    if prefix:
        wb_log({
            f"{prefix}/avg_same_concept_abs_cos": (
                metrics["avg_same_concept_abs_cos"]
            ),
            f"{prefix}/avg_cross_concept_abs_cos": (
                metrics["avg_cross_concept_abs_cos"]
            ),
        })

    return metrics


# ============================================================
# Factorisation R²
# ============================================================

def compute_linear_factorization_r2_from_matrix(
    Xc,
    payload,
    vocab,
    heads=None,
    spectrum_top_k=50,
):
    X = as_tensor(Xc)
    n, dim = X.shape

    if heads is None:
        heads = list(vocab)

    factor_data = []

    for head in heads:
        means = as_tensor(vocab[head]["means"])
        y_np, _ = get_y_and_values_for_head(payload, head)

        if len(y_np) != n:
            raise ValueError(
                f"Labels for {head} do not match embeddings."
            )

        y = torch.as_tensor(
            y_np,
            device=DEVICE,
            dtype=torch.long,
        )

        factor_data.append((means, y))

    covariance = (
        X.to(torch.float64).T @ X.to(torch.float64)
    ) / max(n - 1, 1)

    eigenvalues, vectors = torch.linalg.eigh(covariance)

    order = torch.argsort(eigenvalues, descending=True)

    eigenvalues = torch.clamp(eigenvalues[order], min=0)
    vectors = vectors[:, order]

    max_eigenvalue = (
        scalar(eigenvalues.max())
        if eigenvalues.numel()
        else 0
    )

    keep = (
        eigenvalues > max_eigenvalue * 1e-12
        if max_eigenvalue > 0
        else torch.zeros_like(eigenvalues, dtype=torch.bool)
    )

    if not bool(keep.any()):
        return {
            "r2": None,
            "sse": 0.0,
            "sst": 0.0,
            "r2_whitened": None,
            "sse_whitened": None,
            "sst_whitened": None,
            "whitening_rank": 0,
            "residual_spectrum": {
                "singular_values": [],
                "variance_fraction": [],
                "cumulative_variance_fraction": [],
                "k95_residual": 0,
                "total_residual_variance": 0.0,
            },
        }

    basis = vectors[:, keep].to(dtype=X.dtype)
    inv_sqrt = torch.rsqrt(eigenvalues[keep]).to(dtype=X.dtype)
    rank = int(keep.sum().item())

    sse = torch.zeros((), device=DEVICE, dtype=X.dtype)
    sst = torch.zeros_like(sse)
    sse_w = torch.zeros_like(sse)
    sst_w = torch.zeros_like(sse)

    residual_gram = torch.zeros(
        (rank, rank),
        device=DEVICE,
        dtype=torch.float64,
    )

    for start in range(0, n, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, n)

        X_chunk = X[start:end]
        reconstruction = torch.zeros_like(X_chunk)

        for means, y in factor_data:
            reconstruction += means[y[start:end]]

        residual = X_chunk - reconstruction

        sse += residual.square().sum()
        sst += X_chunk.square().sum()

        Xw = (X_chunk @ basis) * inv_sqrt
        Xhat_w = (reconstruction @ basis) * inv_sqrt
        residual_w = Xw - Xhat_w

        sse_w += residual_w.square().sum()
        sst_w += Xw.square().sum()

        residual_w64 = residual_w.to(torch.float64)
        residual_gram += residual_w64.T @ residual_w64

    sse_value = scalar(sse)
    sst_value = scalar(sst)
    sse_w_value = scalar(sse_w)
    sst_w_value = scalar(sst_w)

    r2 = (
        1 - sse_value / sst_value
        if sst_value > 0
        else None
    )

    r2_w = (
        1 - sse_w_value / sst_w_value
        if sst_w_value > 0
        else None
    )

    residual_eigenvalues = torch.linalg.eigvalsh(
        (residual_gram + residual_gram.T) * 0.5
    )

    residual_variance = torch.clamp(
        residual_eigenvalues.flip(0),
        min=0,
    )

    total_variance = scalar(residual_variance.sum())

    fractions = (
        residual_variance / total_variance
        if total_variance > 0
        else torch.zeros_like(residual_variance)
    )

    cumulative = torch.cumsum(fractions, dim=0)
    singular_values = torch.sqrt(residual_variance)

    keep_k = min(
        max(int(spectrum_top_k), 0),
        len(singular_values),
    )

    fraction_np = tensor_to_numpy(fractions)

    k95 = (
        k_at_threshold(fraction_np)
        if total_variance > 0
        else 0
    )

    return {
        "r2": r2,
        "sse": sse_value,
        "sst": sst_value,
        "r2_whitened": r2_w,
        "sse_whitened": sse_w_value,
        "sst_whitened": sst_w_value,
        "whitening_rank": rank,
        "residual_spectrum": {
            "singular_values": tensor_to_numpy(
                singular_values[:keep_k]
            ).tolist(),
            "variance_fraction": fraction_np[:keep_k].tolist(),
            "cumulative_variance_fraction": (
                tensor_to_numpy(cumulative[:keep_k]).tolist()
            ),
            "k95_residual": int(k95),
            "total_residual_variance": total_variance,
        },
    }


# ============================================================
# Probe metrics and saved-weight evaluation
# ============================================================

def compute_probe_performance_metrics(
    probes,
    heads,
    prefix="",
):
    result = {
        "probe_train_top1": {},
        "probe_val_top1": {},
        "probe_test_top1": {},
        "probe_test_seen_class_top1": {},
        "probe_test_seen_class_fraction": {},
        "num_classes": {},
    }

    for head in heads:
        meta = probes.get(head, {})

        if not isinstance(meta, dict):
            continue

        for source_key, target_key in (
            ("train_top1", "probe_train_top1"),
            ("val_top1", "probe_val_top1"),
            ("test_top1", "probe_test_top1"),
            ("test_seen_class_top1", "probe_test_seen_class_top1"),
            ("test_seen_class_fraction", "probe_test_seen_class_fraction"),
        ):
            value = meta.get(source_key)

            if value is not None:
                result[target_key][head] = float(value)

        if meta.get("num_classes") is not None:
            result["num_classes"][head] = int(meta["num_classes"])

    for metric in (
        "probe_train_top1",
        "probe_val_top1",
        "probe_test_top1",
        "probe_test_seen_class_top1",
        "probe_test_seen_class_fraction",
    ):
        result[f"avg_{metric}"] = safe_mean(
            list(result[metric].values())
        )

    for metric, values in result.items():
        if isinstance(values, dict):
            for head, value in values.items():
                wb_log({
                    f"{prefix}/{head}/{metric}": value
                })

    return result


def recompute_test_accuracy_from_saved_weights(
    payload,
    split,
    head_to_weights,
    heads,
):
    output = {
        "per_head": {},
        "mean": None,
        "status": "not_computed",
        "evaluation_input": (
            "original uncentred payload['image_embeds']"
        ),
        "accuracy_embedding_centering": "none",
    }

    if split is None or "test" not in split:
        output["reason"] = "No test indices available."
        return output

    X = np.asarray(payload["image_embeds"])
    raw_test_idx = np.asarray(split["test"])

    if raw_test_idx.ndim != 1:
        output["reason"] = "Test indices must be one-dimensional."
        return output

    if not np.issubdtype(raw_test_idx.dtype, np.integer):
        try:
            finite = np.all(np.isfinite(raw_test_idx))
            integral = np.all(raw_test_idx == np.floor(raw_test_idx))
        except (TypeError, ValueError):
            finite = False
            integral = False

        if not finite or not integral:
            output["reason"] = "Test indices must be integers."
            return output

    test_idx = raw_test_idx.astype(np.int64, copy=False)

    if test_idx.size and (
        test_idx.min() < 0
        or test_idx.max() >= len(X)
    ):
        output["reason"] = (
            "Test indices are outside the embedding matrix."
        )
        return output

    if len(np.unique(test_idx)) != len(test_idx):
        output["reason"] = "Test indices contain duplicates."
        return output

    scores = []

    for head in heads:
        weights = head_to_weights.get(head)

        if weights is None:
            output["per_head"][head] = {
                "accuracy": None,
                "status": "skipped",
                "reason": "Weights not found.",
            }
            continue

        W = np.asarray(weights.get("W"))
        bias = weights.get("b", weights.get("bias"))

        if W.ndim != 2 or bias is None:
            output["per_head"][head] = {
                "accuracy": None,
                "status": "skipped",
                "reason": "Expected W and b/bias arrays.",
            }
            continue

        bias = np.asarray(bias).reshape(-1)

        if (
            W.shape[1] != X.shape[1]
            or W.shape[0] != len(bias)
        ):
            output["per_head"][head] = {
                "accuracy": None,
                "status": "skipped",
                "reason": "Incompatible W/b dimensions.",
            }
            continue

        y, values = get_y_and_values_for_head(payload, head)

        if W.shape[0] != len(values):
            output["per_head"][head] = {
                "accuracy": None,
                "status": "skipped",
                "reason": (
                    "Classifier output count does not match "
                    "class vocabulary."
                ),
            }
            continue

        if not test_idx.size:
            output["per_head"][head] = {
                "accuracy": None,
                "status": "skipped",
                "reason": "Empty test split.",
            }
            continue

        logits = X[test_idx] @ W.T + bias[None, :]
        predictions = np.argmax(logits, axis=1)

        accuracy = float(
            np.mean(predictions == y[test_idx])
        )

        output["per_head"][head] = {
            "accuracy": accuracy,
            "status": "computed",
            "n_test_examples": int(len(test_idx)),
            "evaluation_input": (
                "raw image_embeds with saved W and b/bias"
            ),
            "accuracy_embedding_centering": "none",
        }

        scores.append(accuracy)

    output["mean"] = safe_mean(scores)
    output["status"] = "computed" if scores else "not_computed"

    return output


def get_r2_per_concept_probe_span(
    X_use,
    payload,
    raw_vocab,
    head_to_weights,
    heads,
):
    X = as_tensor(X_use)

    results = {}
    skipped = {}

    for head in heads:
        weights = head_to_weights.get(head)

        if weights is None:
            skipped[head] = "Missing probe weights."
            continue

        W = np.asarray(weights.get("W"), dtype=np.float64)
        counts = np.asarray(raw_vocab[head]["counts"])

        if W.ndim != 2 or W.shape[0] != len(counts):
            skipped[head] = (
                "Probe weight rows do not match class count."
            )
            continue

        if W.shape[1] != X.shape[1]:
            skipped[head] = (
                "Probe weight dimension does not match embeddings."
            )
            continue

        W_active = as_tensor(
            W[counts > 0],
            dtype=torch.float64,
        )

        if not W_active.numel():
            skipped[head] = "No active classes."
            continue

        _, singular_values, Vh = torch.linalg.svd(
            W_active,
            full_matrices=False,
        )

        tolerance = (
            singular_values.max() * 1e-12
            if singular_values.numel()
            else 0
        )

        rank = int(
            (singular_values > tolerance).sum().item()
        )

        if rank == 0:
            skipped[head] = (
                "Probe matrix has zero numerical rank."
            )
            continue

        basis = Vh[:rank].T.to(dtype=X.dtype)

        y_np, _ = get_y_and_values_for_head(payload, head)

        y = torch.as_tensor(
            y_np,
            device=DEVICE,
            dtype=torch.long,
        )

        coordinates = X @ basis
        means = as_tensor(raw_vocab[head]["means"]) @ basis

        residual = coordinates - means[y]
        sse = residual.square().sum()

        centred = coordinates - coordinates.mean(
            dim=0,
            keepdim=True,
        )

        sst = centred.square().sum()

        results[head] = (
            float(1 - sse / sst)
            if scalar(sst) > 0
            else None
        )

    return {
        "per_head": results,
        "average": safe_mean([
            value
            for value in results.values()
            if value is not None
        ]),
        "skipped_heads": skipped,
        "means_convention": "raw_class_means",
    }


# ============================================================
# Joint probe subspace and projection
# ============================================================

def build_joint_probe_projection(
    X,
    raw_vocab,
    head_to_weights,
    heads,
):
    rows = []
    skipped = {}

    for head in heads:
        weights = head_to_weights.get(head)

        if weights is None:
            skipped[head] = "Missing weights."
            continue

        W = np.asarray(weights.get("W"), dtype=np.float64)
        active = np.asarray(raw_vocab[head]["counts"]) > 0

        if W.ndim != 2 or W.shape[0] != len(active):
            skipped[head] = (
                "Weight rows do not match class count."
            )
            continue

        if W.shape[1] != X.shape[1]:
            skipped[head] = (
                "Weight dimension does not match embeddings."
            )
            continue

        if not np.all(np.isfinite(W)):
            skipped[head] = (
                "Weights contain non-finite values."
            )
            continue

        if np.any(active):
            rows.extend(W[active])

    if not rows:
        raise RuntimeError(
            "No compatible probe weight vectors found for this strategy."
        )

    W_total = as_tensor(
        np.stack(rows),
        dtype=torch.float64,
    )

    _, singular_values, Vh = torch.linalg.svd(
        W_total,
        full_matrices=False,
    )

    tolerance = (
        singular_values.max() * 1e-12
        if singular_values.numel()
        else 0
    )

    rank = int(
        (singular_values > tolerance).sum().item()
    )

    if rank == 0:
        raise RuntimeError(
            "Joint probe matrix has zero numerical rank."
        )

    basis = (
        Vh[:rank].T
        .to(dtype=X.dtype)
        .contiguous()
    )

    projected = torch.empty_like(X)

    for start in range(0, X.shape[0], CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, X.shape[0])
        coordinates = X[start:end] @ basis
        projected[start:end] = coordinates @ basis.T

    return projected, {
        "rank": rank,
        "embedding_dimension": int(X.shape[1]),
        "number_of_weight_vectors": int(W_total.shape[0]),
        "weight_heads_skipped": skipped,
        "basis_convention": (
            "SVD row-span of active raw classifier weight rows."
        ),
    }


# ============================================================
# CSV exports
# ============================================================

def export_strategy_csvs(
    csv_dir,
    heads,
    probe_metrics,
    span_metrics,
    raw_metrics,
    centered_metrics,
    projected_raw_metrics,
    projected_centered_metrics,
    factorisation,
    robustness,
):
    os.makedirs(csv_dir, exist_ok=True)

    # Linear probe metrics
    probe_rows = []

    for head in heads:
        probe_rows.append({
            "factor": head,
            "train_top1": probe_metrics["probe_train_top1"].get(head),
            "val_top1": probe_metrics["probe_val_top1"].get(head),
            "test_top1": probe_metrics["probe_test_top1"].get(head),
            "seen_class_test_top1": probe_metrics[
                "probe_test_seen_class_top1"
            ].get(head),
            "num_classes": probe_metrics["num_classes"].get(head),
        })

    write_csv(
        os.path.join(csv_dir, "linear_probes.csv"),
        [
            "factor",
            "train_top1",
            "val_top1",
            "test_top1",
            "seen_class_test_top1",
            "num_classes",
        ],
        probe_rows,
    )

    # Probe-span R²
    span_rows = []

    for head in heads:
        span_rows.append({
            "factor": head,
            "probe_span_r2": span_metrics["per_head"].get(head),
            "status": (
                "computed"
                if head in span_metrics["per_head"]
                else "skipped"
            ),
            "skipped_reason": span_metrics["skipped_heads"].get(head),
        })

    write_csv(
        os.path.join(csv_dir, "probe_span_r2.csv"),
        [
            "factor",
            "probe_span_r2",
            "status",
            "skipped_reason",
        ],
        span_rows,
    )

    # Factorisation metrics
    factor_rows = []

    for name, value in factorisation.items():
        factor_rows.append({
            "factorisation": name,
            "r2": value.get("r2"),
            "r2_whitened": value.get("r2_whitened"),
            "sse": value.get("sse"),
            "sst": value.get("sst"),
            "sse_whitened": value.get("sse_whitened"),
            "sst_whitened": value.get("sst_whitened"),
            "whitening_rank": value.get("whitening_rank"),
        })

    write_csv(
        os.path.join(csv_dir, "factorisation.csv"),
        [
            "factorisation",
            "r2",
            "r2_whitened",
            "sse",
            "sst",
            "sse_whitened",
            "sst_whitened",
            "whitening_rank",
        ],
        factor_rows,
    )

    # Orthogonality metrics across all four spaces
    metric_spaces = (
        ("raw", raw_metrics),
        ("centered", centered_metrics),
        ("projected_raw", projected_raw_metrics),
        ("projected_centered", projected_centered_metrics),
    )

    pair_rows = []

    for space, metrics in metric_spaces:
        for pair in metrics.get("pairwise_pairs", []):
            pair_rows.append({
                "space": space,
                **pair,
            })

    write_csv(
        os.path.join(csv_dir, "orthogonality_pairs.csv"),
        [
            "space",
            "factor_a",
            "factor_b",
            "pair_type",
            "mean_abs_cos",
            "std_value_pair_abs_cos",
        ],
        pair_rows,
    )

    # Dimensionality metrics across all four spaces
    dim_rows = []

    for space, metrics in metric_spaces:
        for head, k95 in metrics.get("k95_means", {}).items():
            dim_rows.append({
                "space": space,
                "factor": head,
                "k95": k95,
                "n_active_values": metrics[
                    "active_value_counts"
                ].get(head),
                "k95_normalized": metrics[
                    "k95_normalized"
                ].get(head),
            })

    write_csv(
        os.path.join(csv_dir, "factor_dimensionality.csv"),
        [
            "space",
            "factor",
            "k95",
            "n_active_values",
            "k95_normalized",
        ],
        dim_rows,
    )

    # Compositional generalisation
    comp_rows = []

    for head in heads:
        comp_rows.append({
            "factor": head,
            "test_top1": probe_metrics["probe_test_top1"].get(head),
            "seen_class_test_top1": probe_metrics[
                "probe_test_seen_class_top1"
            ].get(head),
            "is_valid_compositional_split": robustness.get(
                "is_compositional_split"
            ),
        })

    comp_rows.append({
        "factor": "__mean__",
        "test_top1": probe_metrics.get("avg_probe_test_top1"),
        "seen_class_test_top1": probe_metrics.get(
            "avg_probe_test_seen_class_top1"
        ),
        "is_valid_compositional_split": robustness.get(
            "is_compositional_split"
        ),
    })

    write_csv(
        os.path.join(csv_dir, "compositional_generalization.csv"),
        [
            "factor",
            "test_top1",
            "seen_class_test_top1",
            "is_valid_compositional_split",
        ],
        comp_rows,
    )

    save_json(
        os.path.join(csv_dir, "sampling_robustness.json"),
        robustness,
    )


# ============================================================
# Main analysis
# ============================================================

def _main_impl():
    global CHUNK_SIZE

    parser = argparse.ArgumentParser(
        description=(
            "Analyse embeddings and strategy-specific linear probes."
        )
    )

    parser.add_argument("--emb-path", required=True)
    parser.add_argument("--probes-json", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--wandb", action="store_true")

    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
    )

    parser.add_argument(
        "--compute-dtype",
        choices=["float32", "float64"],
        default="float32",
    )

    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=32768)

    args = parser.parse_args()

    CHUNK_SIZE = max(1, int(args.chunk_size))

    active_device = configure_compute(
        args.device,
        args.compute_dtype,
        args.cpu_threads,
    )

    print(
        f"Numerical backend: {active_device} "
        f"({args.compute_dtype})"
    )

    if args.wandb:
        login_wandb()

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        wandb.init(
            project=os.environ.get(
                "WANDB_PROJECT",
                "public3-complinearity-analysis",
            ),
            name=f"analysis_{stamp}",
            reinit=True,
            config={
                "emb_path": args.emb_path,
                "probes_json": args.probes_json,
                "compute_device": active_device,
                "compute_dtype": args.compute_dtype,
            },
        )

    # Load data
    payload = load_embeddings(args.emb_path)
    probes_json = load_probes_json(args.probes_json)
    probes_json_path = args.probes_json

    # X is globally centred and is used for geometry analyses only.
    X, embedding_source = select_embedding_matrix(payload)
    n_images, embedding_dim = X.shape

    payload_heads = infer_heads_from_payload(payload)

    if not payload_heads:
        raise ValueError(
            "No factor heads could be inferred from the embedding payload."
        )

    validate_embedding_label_lengths(
        payload,
        n_images,
        payload_heads,
    )

    strategy_json = probes_json.get("strategies")

    if not isinstance(strategy_json, dict):
        raise ValueError(
            "Probe JSON does not contain the new 'strategies' structure. "
            "Expected probes_json['strategies']['orthogonal'], "
            "probes_json['strategies']['diagonal'], and "
            "probes_json['strategies']['random']."
        )

    missing_strategies = [
        strategy
        for strategy in STRATEGIES
        if strategy not in strategy_json
    ]

    if missing_strategies:
        raise ValueError(
            f"Probe JSON is missing strategies: {missing_strategies}"
        )

    all_split_arrays, split_status = load_sampling_split(
        probes_json,
        probes_json_path,
    )

    if all_split_arrays is None:
        raise RuntimeError(
            f"Could not load the saved sampling split: {split_status}"
        )

    # Output directories
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if args.output_dir:
        output_parent = args.output_dir
    else:
        output_parent = os.path.join(
            os.path.dirname(args.emb_path),
            "probes",
            "analysis_plots",
        )

    os.makedirs(output_parent, exist_ok=True)

    base_dir = os.path.join(output_parent, timestamp)
    suffix = 1

    while os.path.exists(base_dir):
        base_dir = os.path.join(
            output_parent,
            f"{timestamp}_{suffix:02d}",
        )
        suffix += 1

    os.makedirs(base_dir)

    raw_dir = os.path.join(base_dir, "raw")
    projected_root = os.path.join(base_dir, "projected")
    probes_root = os.path.join(base_dir, "probes")
    csv_root = os.path.join(base_dir, "csv")
    plots_dir = os.path.join(base_dir, "plots")

    for directory in (
        raw_dir,
        projected_root,
        probes_root,
        csv_root,
        plots_dir,
    ):
        os.makedirs(directory, exist_ok=True)

    for strategy in STRATEGIES:
        for root in (
            projected_root,
            probes_root,
            csv_root,
        ):
            os.makedirs(
                os.path.join(root, strategy),
                exist_ok=True,
            )

    # Model metadata
    payload_meta = payload.get("meta", {})

    if not isinstance(payload_meta, dict):
        payload_meta = {}

    dataset = payload_meta.get("dataset")

    if not dataset:
        base_name = os.path.splitext(
            os.path.basename(args.emb_path)
        )[0]

        if "_embeddings_" in base_name:
            dataset = base_name.split("_embeddings_", 1)[0]

    pretrained_used = (
        payload_meta.get("pretrained_used")
        or payload_meta.get("used_pretrained_tag")
        or payload_meta.get("pretrained")
    )

    model_info = {
        "emb_path": args.emb_path,
        "probes_json": probes_json_path,
        "num_images": int(n_images),
        "embedding_dimension": int(embedding_dim),
        "factor_names": payload_heads,
        "dataset": dataset,
        "model_name": (
            payload_meta.get("model_name")
            or payload_meta.get("model")
            or payload_meta.get("clip_variant")
            or payload_meta.get("backbone")
        ),
        "backend": (
            payload_meta.get("backend")
            or payload_meta.get("framework")
            or payload_meta.get("provider")
        ),
        "pretrained": pretrained_used,
        "pretrained_requested": payload_meta.get(
            "pretrained_requested"
        ),
        "caption_types": payload_meta.get("caption_types"),
        "model_signature": payload_meta.get("model_signature"),
        "embedding_source": embedding_source,
        "accuracy_embedding_centering": "none",
        "geometry_embedding_centering": (
            "global_sample_mean_subtracted"
        ),
        "compute_device": active_device,
        "compute_dtype": args.compute_dtype,
        "split_path": split_status,
        "analysis_timestamp": timestamp,
        "analysis_output_dir": base_dir,
    }

    save_json(
        os.path.join(base_dir, "run_metadata.json"),
        model_info,
    )

    if wandb is not None and wandb.run is not None:
        wandb.config.update(
            json_safe(model_info),
            allow_val_change=True,
        )

    print(f"Embeddings: {args.emb_path}")
    print(f"Probe metadata: {probes_json_path}")
    print(
        f"Images: {n_images}; "
        f"embedding dimension: {embedding_dim}"
    )
    print(f"Factors: {', '.join(payload_heads)}")

    # Raw embedding geometry metrics: computed once.
    raw_vocab, centered_vocab = (
        compute_concept_value_means_from_matrix(
            X,
            payload,
            heads=payload_heads,
        )
    )

    raw_metrics = compute_means_metrics_and_orthogonality(
        raw_vocab,
        prefix="raw",
    )

    centered_metrics = compute_means_metrics_and_orthogonality(
        centered_vocab,
        prefix="raw_centered",
    )

    raw_factorisation = (
        compute_linear_factorization_r2_from_matrix(
            X,
            payload,
            raw_vocab,
        )
    )

    centered_factorisation = (
        compute_linear_factorization_r2_from_matrix(
            X,
            payload,
            centered_vocab,
        )
    )

    save_json(
        os.path.join(raw_dir, "raw_mean_metrics.json"),
        raw_metrics,
    )

    save_json(
        os.path.join(raw_dir, "centered_mean_metrics.json"),
        centered_metrics,
    )

    save_json(
        os.path.join(raw_dir, "raw_mean_factorisation.json"),
        raw_factorisation,
    )

    save_json(
        os.path.join(raw_dir, "centered_factorisation.json"),
        centered_factorisation,
    )

    # Strategy-specific analysis
    strategy_results = {}

    sampler_metadata = probes_json.get(
        "sampling_details",
        probes_json.get("sampling", {}),
    )

    if not isinstance(sampler_metadata, dict):
        sampler_metadata = {}

    for strategy in STRATEGIES:
        print(f"\n{'=' * 60}")
        print(f"Analysing strategy: {strategy}")
        print(f"{'=' * 60}")

        (
            strategy_data,
            strategy_probes,
            head_to_weights,
            weight_paths,
            missing_weights,
        ) = load_strategy_probes(
            probes_json,
            strategy,
            probes_json_path,
        )

        split = get_strategy_split(
            all_split_arrays,
            strategy,
        )

        strategy_heads = [
            head
            for head in payload_heads
            if head in strategy_probes
        ]

        if not strategy_heads:
            strategy_heads = payload_heads

        strategy_sampler_metadata = (
            sampler_metadata.get(strategy, {})
            if isinstance(
                sampler_metadata.get(strategy, {}),
                dict,
            )
            else {}
        )

        robustness = build_sampling_robustness_metadata(
            payload,
            probes_json,
            split,
            strategy,
            sampler_metadata=strategy_sampler_metadata,
            all_split_arrays=all_split_arrays,
        )

        robustness["split_status"] = split_status

        # Probe-JSON metrics and saved-weight accuracy
        probe_metrics = compute_probe_performance_metrics(
            strategy_probes,
            strategy_heads,
            prefix=f"{strategy}/probes",
        )

        recomputed = recompute_test_accuracy_from_saved_weights(
            payload,
            split,
            head_to_weights,
            strategy_heads,
        )

        probe_metrics["test_accuracy_source"] = "strategy_probe_json"

        probe_metrics["accuracy_embedding_centering"] = "none"
        probe_metrics["recomputed_accuracy_embedding_centering"] = "none"

        probe_metrics["probe_test_top1_from_json"] = dict(
            probe_metrics["probe_test_top1"]
        )

        probe_metrics["probe_test_top1_recomputed"] = {
            head: item.get("accuracy")
            for head, item in recomputed["per_head"].items()
        }

        probe_metrics["avg_probe_test_top1_recomputed"] = (
            recomputed["mean"]
        )

        probe_metrics["recomputed_test_accuracy_details"] = recomputed

        # Per-strategy probe-span R²
        span_metrics = get_r2_per_concept_probe_span(
            X,
            payload,
            raw_vocab,
            head_to_weights,
            strategy_heads,
        )

        # Per-strategy joint probe subspace
        try:
            X_projected, subspace_metadata = (
                build_joint_probe_projection(
                    X,
                    raw_vocab,
                    head_to_weights,
                    strategy_heads,
                )
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to build the joint probe projection "
                f"for strategy '{strategy}': "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        # Projected concept means and metrics
        (
            projected_raw_vocab,
            projected_centered_vocab,
        ) = compute_concept_value_means_from_matrix(
            X_projected,
            payload,
            heads=payload_heads,
        )

        projected_raw_metrics = (
            compute_means_metrics_and_orthogonality(
                projected_raw_vocab,
                prefix=f"{strategy}/projected_raw",
            )
        )

        projected_centered_metrics = (
            compute_means_metrics_and_orthogonality(
                projected_centered_vocab,
                prefix=f"{strategy}/projected_centered",
            )
        )

        projected_raw_factorisation = (
            compute_linear_factorization_r2_from_matrix(
                X_projected,
                payload,
                projected_raw_vocab,
            )
        )

        projected_centered_factorisation = (
            compute_linear_factorization_r2_from_matrix(
                X_projected,
                payload,
                projected_centered_vocab,
            )
        )

        # Save strategy-specific outputs
        strategy_projected_dir = os.path.join(
            projected_root,
            strategy,
        )

        strategy_probes_dir = os.path.join(
            probes_root,
            strategy,
        )

        strategy_csv_dir = os.path.join(
            csv_root,
            strategy,
        )

        save_json(
            os.path.join(strategy_probes_dir, "metrics.json"),
            probe_metrics,
        )

        save_json(
            os.path.join(strategy_probes_dir, "probe_span_r2.json"),
            span_metrics,
        )

        save_json(
            os.path.join(strategy_probes_dir, "sampling_robustness.json"),
            robustness,
        )

        save_json(
            os.path.join(strategy_probes_dir, "probe_subspace.json"),
            subspace_metadata,
        )

        save_json(
            os.path.join(strategy_projected_dir, "raw_mean_metrics.json"),
            projected_raw_metrics,
        )

        save_json(
            os.path.join(
                strategy_projected_dir,
                "centered_mean_metrics.json",
            ),
            projected_centered_metrics,
        )

        save_json(
            os.path.join(
                strategy_projected_dir,
                "raw_factorisation.json",
            ),
            projected_raw_factorisation,
        )

        save_json(
            os.path.join(
                strategy_projected_dir,
                "centered_factorisation.json",
            ),
            projected_centered_factorisation,
        )

        # Export strategy-specific CSVs
        factorisation_for_csv = {
            "raw_means": raw_factorisation,
            "centered_means": centered_factorisation,
            "projected_raw_means": projected_raw_factorisation,
            "projected_centered_means": (
                projected_centered_factorisation
            ),
        }

        export_strategy_csvs(
            strategy_csv_dir,
            strategy_heads,
            probe_metrics,
            span_metrics,
            raw_metrics,
            centered_metrics,
            projected_raw_metrics,
            projected_centered_metrics,
            factorisation_for_csv,
            robustness,
        )

        # Comparison-friendly strategy summary
        strategy_results[strategy] = {
            "probe_metadata": strategy_data,
            "probe_metrics": probe_metrics,
            "probe_span": span_metrics,
            "recomputed_test_accuracy": recomputed,
            "sampling_robustness": robustness,
            "probe_subspace": subspace_metadata,
            "factorisation": {
                "raw_means": raw_factorisation,
                "centered_means": centered_factorisation,
                "projected_raw_means": projected_raw_factorisation,
                "projected_centered_means": (
                    projected_centered_factorisation
                ),
            },
            "orthogonality": {
                "raw_means": raw_metrics,
                "centered_means": centered_metrics,
                "projected_raw_means": projected_raw_metrics,
                "projected_centered_means": projected_centered_metrics,
            },
            "dimensionality": {
                "raw_means": raw_metrics.get("k95_means", {}),
                "centered_means": centered_metrics.get("k95_means", {}),
                "projected_raw_means": (
                    projected_raw_metrics.get("k95_means", {})
                ),
                "projected_centered_means": (
                    projected_centered_metrics.get("k95_means", {})
                ),
            },
            "weights_paths": weight_paths,
            "missing_weights": missing_weights,
            "split_sizes": {
                key: int(len(value))
                for key, value in split.items()
            },
            "output_directories": {
                "projected": strategy_projected_dir,
                "probes": strategy_probes_dir,
                "csv": strategy_csv_dir,
            },
        }

        print(
            f"{strategy}: mean probe test accuracy = "
            f"{probe_metrics.get('avg_probe_test_top1')}"
        )

        print(
            f"{strategy}: recomputed test accuracy = "
            f"{recomputed.get('mean')}"
        )

        print(
            f"{strategy}: probe subspace rank = "
            f"{subspace_metadata['rank']}"
        )

        print(
            f"{strategy}: valid compositional split = "
            f"{robustness['is_compositional_split']}"
        )

        if robustness["split_validation_errors"]:
            print(
                f"{strategy}: split audit reported "
                f"{len(robustness['split_validation_errors'])} "
                "issue(s):"
            )

            for error in robustness["split_validation_errors"]:
                print(f"  - {error}")

        del X_projected

    # Strategy comparison summary
    comparison_rows = []

    for strategy in STRATEGIES:
        result = strategy_results[strategy]
        metrics = result["probe_metrics"]
        robustness = result["sampling_robustness"]
        subspace = result["probe_subspace"]

        comparison_rows.append({
            "strategy": strategy,
            "mean_train_accuracy": metrics.get("avg_probe_train_top1"),
            "mean_validation_accuracy": metrics.get("avg_probe_val_top1"),
            "mean_test_accuracy": metrics.get("avg_probe_test_top1"),
            "mean_seen_class_test_accuracy": metrics.get(
                "avg_probe_test_seen_class_top1"
            ),
            "mean_recomputed_test_accuracy": result[
                "recomputed_test_accuracy"
            ].get("mean"),
            "probe_span_r2": result["probe_span"].get("average"),
            "projected_centered_factorisation_r2": result[
                "factorisation"
            ]["projected_centered_means"].get("r2"),
            "projected_centered_factorisation_r2_whitened": (
                result["factorisation"][
                    "projected_centered_means"
                ].get("r2_whitened")
            ),
            "probe_subspace_rank": subspace.get("rank"),
            "n_train_examples": robustness["split_sizes"].get("train"),
            "n_validation_examples": robustness[
                "split_sizes"
            ].get("validation"),
            "n_test_examples": robustness["split_sizes"].get("test"),
            "n_train_combinations": robustness[
                "n_combinations"
            ].get("train"),
            "n_validation_combinations": robustness[
                "n_combinations"
            ].get("validation"),
            "n_test_combinations": robustness[
                "n_combinations"
            ].get("test"),
            "is_compositional_split": robustness.get(
                "is_compositional_split"
            ),
        })

    write_csv(
        os.path.join(csv_root, "strategy_comparison.csv"),
        list(comparison_rows[0].keys()),
        comparison_rows,
    )

    # Top-level analysis summary
    analysis_summary = {
        "metadata": model_info,
        "sampling": {
            "split_path": split_status,
            "sampler_metadata": sampler_metadata,
            "strategies": list(STRATEGIES),
            "split_key_compatibility": [
                "orthogonal_train",
                "diagonal_train",
                "random_train",
                "orthogonal_train_examples",
                "diagonal_train_examples",
                "random_train_examples",
                "validation",
                "test",
                "validation_examples",
                "test_examples",
            ],
        },
        "embedding_centering": {
            "accuracy": "none",
            "geometry": "global_sample_mean_subtracted",
            "note": (
                "Probe accuracy uses the original cached image_embeds. "
                "Global sample-mean subtraction is used only for "
                "representation-geometry analyses."
            ),
        },
        "raw_embedding_metrics": {
            "raw_mean_metrics": raw_metrics,
            "centered_mean_metrics": centered_metrics,
            "raw_mean_factorisation": raw_factorisation,
            "centered_mean_factorisation": centered_factorisation,
        },
        "strategies": strategy_results,
        "strategy_comparison": comparison_rows,
        "notes": [
            (
                "Raw embedding metrics are computed once because the "
                "original embedding matrix is shared across all strategies."
            ),
            (
                "Projected metrics, probe-span metrics, joint probe "
                "subspaces, and projected factorisation metrics are "
                "computed separately for each strategy."
            ),
            (
                "Validation and test indices are shared across strategies; "
                "training indices and probe weights are strategy-specific."
            ),
            (
                "Saved classifier test accuracy is recomputed using the "
                "raw, uncentred image_embeds matrix, matching the "
                "classifier input."
            ),
            (
                "The split audit checks actual row indices, saved unique "
                "combination arrays, the inverse mapping, strategy-specific "
                "training combinations, and held-out combination "
                "disjointness from the union of all three training sets."
            ),
            (
                "Held-out factor-value support is checked separately for "
                "each strategy's own training set."
            ),
            (
                "No requirement is imposed that validation and test exactly "
                "partition the evaluation pool, or that the evaluation "
                "pool exactly complement the union of training sets."
            ),
            (
                "CSV exports include raw, centred, projected-raw, and "
                "projected-centred orthogonality and dimensionality metrics."
            ),
            (
                "Accuracy uses uncentred cached embeddings; globally "
                "centred embeddings are used only for geometry analyses."
            ),
            (
                "MPI3D horizontal-axis and vertical-axis original class IDs "
                "are converted to contiguous vocabulary indices for "
                "analysis. The original embedding payload is not modified."
            ),
        ],
    }

    save_json(
        os.path.join(base_dir, "analysis_summary.json"),
        analysis_summary,
    )

    print("\nAnalysis completed.")
    print(f"All results saved to: {base_dir}")

    print(
        "Summary: "
        f"{os.path.join(base_dir, 'analysis_summary.json')}"
    )

    print(
        "Strategy comparison: "
        f"{os.path.join(csv_root, 'strategy_comparison.csv')}"
    )


def main():
    try:
        _main_impl()
    finally:
        if wandb is not None and wandb.run is not None:
            try:
                wandb.finish()
            except Exception as exc:
                print(
                    "Warning: W&B finalization failed: "
                    f"{type(exc).__name__}: {exc}"
                )


if __name__ == "__main__":
    main()
