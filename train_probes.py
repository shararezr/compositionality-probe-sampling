import argparse
import csv
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import pickle
import tempfile

import numpy as np
import torch
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR

try:
    import wandb
except ImportError:
    wandb = None

from tqdm.auto import tqdm

from .probe_sampling import make_sampling_splits


STRATEGIES = ("orthogonal", "diagonal", "random")


# ============================================================
# General utilities
# ============================================================

def login_wandb():
    """W&B is optional."""
    if wandb is None:
        return

    api_key = os.environ.get("WANDB_API_KEY")
    if api_key:
        os.environ["WANDB_API_KEY"] = api_key


def json_safe(value):
    """Convert numpy and torch objects into JSON-compatible values."""
    if isinstance(value, dict):
        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()

    if isinstance(value, Path):
        return str(value)

    return value


def load_embeddings(path):
    """Load an embedding manifest from PKL or NPZ."""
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
            payload = {
                key: data[key]
                for key in data.files
            }

        if "meta_json" in payload:
            try:
                payload["meta"] = json.loads(
                    str(payload["meta_json"].item())
                )
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"Could not decode meta_json in {path}"
                ) from exc

        return payload

    raise ValueError("Unsupported embedding format. Use .pkl or .npz.")


def get_output_paths(
    emb_path,
    out_dir,
    lr,
    random_init=False,
    random_seed=None,
):
    """Return the JSON results path and output prefix."""
    emb_stem = os.path.splitext(
        os.path.basename(emb_path)
    )[0]

    if random_init and "_rand" not in emb_stem:
        suffix = (
            f"_s{random_seed}"
            if random_seed is not None
            else ""
        )
        emb_stem = f"{emb_stem}_rand{suffix}"

    probes_dir = out_dir or os.path.join(
        os.path.dirname(emb_path),
        "_probes",
    )

    os.makedirs(probes_dir, exist_ok=True)

    lr_tag = f"lr{str(lr).replace('.', 'p')}"
    prefix = os.path.join(
        probes_dir,
        f"_probes_{emb_stem}_{lr_tag}",
    )

    return f"{prefix}.json", prefix


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# Dataset reconstruction
# ============================================================

def reconstruct_dataset(dataset_config):
    """
    Reconstruct the exact dataset used by get_embeddings.py.

    All datasets are created with transform=None. Image preprocessing
    is applied separately by ReconstructedImageRows.
    """
    from complinearity.datasets.mpi3d_dataset import MPI3DDataset
    from complinearity.datasets.pug_dataset import RestrictedPUGDataset
    from complinearity.datasets.clean_dsprites_dataset import (
        CleanDSpritesDataset,
    )

    try:
        from complinearity.datasets.dsprites_dataset import DSpritesDataset
    except ModuleNotFoundError as exc:
        if exc.name != "complinearity.datasets.dsprites_dataset":
            raise
        DSpritesDataset = None

    if not isinstance(dataset_config, dict):
        raise ValueError(
            "The embedding metadata does not contain a valid "
            "'dataset_config' dictionary."
        )

    dataset_name = str(
        dataset_config.get("dataset", "")
    ).strip().lower()

    if dataset_name == "clean_dsprites":
        path = dataset_config.get("npz_path")

        if not path:
            raise ValueError(
                "Missing npz_path in clean_dsprites dataset_config."
            )

        return CleanDSpritesDataset(
            npz_path=path,
            transform=None,
        )

    if dataset_name == "mpi3d":
        path = dataset_config.get("data_path")

        if not path:
            raise ValueError(
                "Missing data_path in MPI3D dataset_config."
            )

        return MPI3DDataset(
            data_path=path,
            transform=None,
            pos_keep_bins=int(
                dataset_config.get("pos_keep_bins", 10)
            ),
        )

    if dataset_name == "pug":
        csv_path = dataset_config.get("csv_path")
        images_folder = dataset_config.get("images_folder")

        if not csv_path or not images_folder:
            raise ValueError(
                "PUG reconstruction requires csv_path and "
                "images_folder in dataset_config."
            )

        return RestrictedPUGDataset(
            csv_path=csv_path,
            images_folder=images_folder,
            filter_conditions=dataset_config.get(
                "filter_conditions"
            ),
            exclude_conditions=dataset_config.get(
                "exclude_conditions"
            ),
            transform=None,
        )

    if dataset_name == "dsprites":
        if DSpritesDataset is None:
            raise ValueError(
                "Original dSprites reconstruction was requested, "
                "but complinearity.datasets.dsprites_dataset "
                "could not be imported."
            )

        path = dataset_config.get("npz_path")

        if not path:
            raise ValueError(
                "Missing npz_path in dSprites dataset_config."
            )

        orientation = dataset_config.get(
            "orientation_keep_deg",
            [0.0, 90.0],
        )

        return DSpritesDataset(
            npz_path=path,
            use_colors=bool(
                dataset_config.get("use_colors", True)
            ),
            num_colors=int(
                dataset_config.get("num_colors", 10)
            ),
            orientation_keep_deg=tuple(orientation),
            pos_keep_bins=int(
                dataset_config.get("pos_keep_bins", 10)
            ),
            transform=None,
        )

    raise ValueError(
        f"Unsupported dataset in dataset_config: {dataset_name!r}"
    )


class ReconstructedImageRows:
    """
    Return preprocessed images in the exact embedding-file row order.

    The new get_embeddings.py saves dataset_rows as an explicit mapping.
    This class uses that mapping rather than assuming that the embedding
    row number is necessarily the underlying dataset index.
    """

    def __init__(
        self,
        dataset,
        dataset_rows,
        preprocess,
    ):
        from complinearity.embedding_utils import prepare_image

        self.dataset = dataset
        self.dataset_rows = np.asarray(
            dataset_rows,
            dtype=np.int64,
        )
        self.preprocess = preprocess
        self.prepare_image = prepare_image

        if self.dataset_rows.ndim != 1:
            raise ValueError(
                "dataset_rows must be a one-dimensional array."
            )

        if len(self.dataset_rows) != len(dataset):
            raise ValueError(
                "The saved dataset_rows array has "
                f"{len(self.dataset_rows)} entries, but the "
                f"reconstructed dataset contains {len(dataset)} rows."
            )

        if np.any(self.dataset_rows < 0):
            raise ValueError(
                "dataset_rows contains negative indices."
            )

        if np.any(self.dataset_rows >= len(dataset)):
            raise ValueError(
                "dataset_rows contains indices outside the "
                "reconstructed dataset."
            )

    def __len__(self):
        return len(self.dataset_rows)

    def __getitem__(self, index):
        dataset_index = int(self.dataset_rows[index])
        sample = self.dataset[dataset_index]

        if not isinstance(sample, dict) or "image" not in sample:
            raise ValueError(
                "Reconstructed dataset items must be dictionaries "
                "containing an 'image' field."
            )

        image = sample["image"]

        return self.prepare_image(
            image,
            self.preprocess,
        )


class LegacyImageRows:
    """
    Compatibility loader for older payloads containing image_paths
    or imgs. New embedding files should use dataset reconstruction.
    """

    def __init__(self, payload, manifest_dir, preprocess):
        from complinearity.embedding_utils import prepare_image

        self.prepare_image = prepare_image
        self.preprocess = preprocess
        self.manifest_dir = Path(manifest_dir)

        self.paths = payload.get("image_paths")
        self.images = payload.get("imgs")

        if (self.paths is None) == (self.images is None):
            raise ValueError(
                "Legacy image payloads must contain exactly one of "
                "'image_paths' or 'imgs'."
            )

    def __len__(self):
        return (
            len(self.images)
            if self.paths is None
            else len(self.paths)
        )

    def __getitem__(self, index):
        if self.paths is None:
            image = self.images[index]
        else:
            from PIL import Image

            path = (
                self.manifest_dir
                / os.fsdecode(self.paths[index])
            )

            with Image.open(path) as opened:
                image = opened.copy()

        return self.prepare_image(
            image,
            self.preprocess,
        )


def verify_reconstructed_dataset(
    dataset,
    payload,
    dataset_label,
    heads,
    dataset_rows,
):
    """
    Check reconstructed row count, row mapping and labels against
    the labels saved by get_embeddings.py.
    """
    n_samples = len(dataset_rows)

    if len(dataset) < 1:
        raise ValueError("Reconstructed dataset is empty.")

    if len(dataset_rows) != n_samples:
        raise ValueError("Invalid dataset_rows length.")

    if "num_samples" in payload.get("meta", {}):
        expected = int(payload["meta"]["num_samples"])

        if expected != n_samples:
            raise ValueError(
                f"Embedding metadata records {expected} samples, "
                f"but dataset_rows contains {n_samples}."
            )

    if dataset_label == "pug":
        attrs = getattr(dataset, "df", None)

        if attrs is None:
            raise ValueError(
                "Reconstructed PUG dataset has no dataframe."
            )

        reconstructed = []

        for row in dataset_rows:
            sample = dataset[int(row)]

            if "attrs" not in sample:
                raise ValueError(
                    "Reconstructed PUG samples do not contain attrs."
                )

            values = sample["attrs"]

            if isinstance(values, torch.Tensor):
                values = values.detach().cpu().numpy()

            reconstructed.append(
                np.asarray(values, dtype=np.int64)
            )

        attrs = np.stack(reconstructed, axis=0)

        pug_heads = [
            "world-name",
            "character-name",
            "character-scale",
            "character-texture",
        ]

        for column, head in enumerate(pug_heads):
            if head not in heads:
                continue

            saved = payload.get(f"y_{head}")

            if saved is None and isinstance(payload.get("y"), dict):
                saved = payload["y"].get(head)

            if saved is None:
                raise ValueError(
                    f"Missing saved PUG labels for {head!r}."
                )

            if not np.array_equal(
                np.asarray(saved, dtype=np.int64),
                attrs[:, column],
            ):
                raise RuntimeError(
                    f"Reconstructed PUG labels for {head!r} do not "
                    "match the saved embedding labels. Check the "
                    "CSV, filtering conditions and row ordering."
                )

        saved_attrs = payload.get("attrs")

        if saved_attrs is not None:
            if not np.array_equal(
                np.asarray(saved_attrs, dtype=np.int64),
                attrs,
            ):
                raise RuntimeError(
                    "Reconstructed PUG attrs do not match the "
                    "saved attrs matrix."
                )

        return

    banks = dataset.labels_y_for_heads(
        heads=heads,
        expand_colors=True,
    )

    for head in heads:
        if head not in banks:
            raise ValueError(
                f"Reconstructed dataset did not return labels "
                f"for head {head!r}."
            )

        reconstructed = np.asarray(
            banks[head],
            dtype=np.int64,
        )[dataset_rows]

        saved = payload.get(f"y_{head}")

        if saved is None and isinstance(payload.get("y"), dict):
            saved = payload["y"].get(head)

        if saved is None:
            raise ValueError(
                f"Missing saved labels for head {head!r}."
            )

        saved = np.asarray(saved, dtype=np.int64)

        if not np.array_equal(reconstructed, saved):
            raise RuntimeError(
                f"Reconstructed labels for {head!r} do not match "
                "the saved labels. Check dataset settings, factor "
                "ordering and row filtering."
            )


def build_image_inputs(
    payload,
    meta,
    preprocess,
    emb_path,
    heads,
):
    """
    Build image inputs using the new dataset_config manifest.

    Legacy image_paths/imgs payloads remain supported.
    """
    dataset_rows = payload.get("dataset_rows")

    if dataset_rows is None:
        raise ValueError(
            "This embedding file does not contain dataset_rows. "
            "Regenerate it using the updated get_embeddings.py "
            "before running image-based encoder training."
        )

    dataset_config = payload.get("dataset_config")

    if dataset_config is None:
        dataset_config = meta.get("dataset_config")

    if dataset_config is None:
        raise ValueError(
            "This embedding file does not contain dataset_config. "
            "Regenerate it using the updated get_embeddings.py."
        )

    dataset_rows = np.asarray(
        dataset_rows,
        dtype=np.int64,
    )

    if dataset_rows.ndim != 1:
        raise ValueError(
            "dataset_rows must be one-dimensional."
        )

    dataset_label = str(
        meta.get("dataset", dataset_config.get("dataset", ""))
    ).strip().lower()

    dataset = reconstruct_dataset(dataset_config)

    if len(dataset_rows) != int(
        dataset_config.get("num_samples", len(dataset_rows))
    ):
        raise ValueError(
            "dataset_rows length does not match the "
            "num_samples recorded in dataset_config."
        )

    if len(dataset_rows) != len(dataset):
        raise ValueError(
            "Reconstructed dataset length does not match the "
            "embedding manifest. "
            f"Reconstructed: {len(dataset)}; "
            f"manifest rows: {len(dataset_rows)}."
        )

    verify_reconstructed_dataset(
        dataset=dataset,
        payload=payload,
        dataset_label=dataset_label,
        heads=heads,
        dataset_rows=dataset_rows,
    )

    inputs = ReconstructedImageRows(
        dataset=dataset,
        dataset_rows=dataset_rows,
        preprocess=preprocess,
    )

    print(
        f"[dataset] reconstructed {dataset_label}: "
        f"{len(inputs)} rows"
    )

    return inputs


# ============================================================
# Probe model
# ============================================================

class MultiHeadProbes(nn.Module):
    def __init__(self, in_dim, head_to_num_classes):
        super().__init__()

        self.heads = nn.ModuleDict({
            head: nn.Linear(in_dim, n_classes, bias=True)
            for head, n_classes in head_to_num_classes.items()
        })

    def forward(self, x):
        return {
            head: layer(x)
            for head, layer in self.heads.items()
        }


# ============================================================
# Split validation
# ============================================================

def validate_split_indices(split, n_samples):
    """Validate train, validation and test example indices."""
    required = {"train", "validation", "test"}

    missing = required.difference(split.keys())

    if missing:
        raise ValueError(
            f"Sampling split is missing keys: {sorted(missing)}"
        )

    arrays = {}

    for name in required:
        indices = np.asarray(split[name])

        if indices.ndim != 1:
            raise ValueError(
                f"Split {name!r} must be one-dimensional."
            )

        if not np.issubdtype(indices.dtype, np.integer):
            raise ValueError(
                f"Split {name!r} must contain integer indices."
            )

        if np.any(indices < 0) or np.any(indices >= n_samples):
            raise ValueError(
                f"Split {name!r} contains out-of-range indices."
            )

        if len(np.unique(indices)) != len(indices):
            raise ValueError(
                f"Split {name!r} contains duplicate indices."
            )

        arrays[name] = indices.astype(np.int64)

    if len(arrays["train"]) == 0:
        raise ValueError("The training split is empty.")

    train = set(arrays["train"].tolist())
    validation = set(arrays["validation"].tolist())
    test = set(arrays["test"].tolist())

    if train.intersection(validation):
        raise ValueError("Training and validation overlap.")

    if train.intersection(test):
        raise ValueError("Training and test overlap.")

    if validation.intersection(test):
        raise ValueError("Validation and test overlap.")

    return {
        name: torch.as_tensor(
            indices,
            dtype=torch.long,
        )
        for name, indices in arrays.items()
    }


# ============================================================
# Joint probe training
# ============================================================

def train_all_heads_joint(
    X,
    head_to_y,
    head_to_values,
    lr,
    weight_decay,
    epochs,
    batch_size,
    seed,
    val_split=0.05,
    log_every=10,
    head_name_prefix="",
    cosine_decay=False,
    eta_min=0.0,
    split=None,
    encoder=None,
    encoder_lr=None,
):
    """
    Jointly train all linear probe heads.

    If encoder is None:
        X contains cached embeddings.

    If encoder is supplied:
        X contains preprocessed images and the encoder produces
        features during training.

    If encoder_lr is supplied:
        The encoder is fine-tuned end-to-end.
    """
    set_seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if not head_to_y:
        raise ValueError("No concept heads supplied.")

    n_samples = len(X)

    if n_samples == 0:
        raise ValueError("Input dataset is empty.")

    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    if encoder is None:
        X = torch.as_tensor(
            np.asarray(X, dtype=np.float32),
            device=device,
        )
    else:
        encoder.to(device)
        encoder.requires_grad_(encoder_lr is not None)
        encoder.zero_grad(set_to_none=True)
        encoder.eval()

    def features(indices, track_grad=False):
        if encoder is None:
            return X[indices.to(device)]

        images = torch.stack([
            X[int(idx)]
            for idx in indices.tolist()
        ]).to(device)

        with torch.set_grad_enabled(track_grad):
            return encoder.encode_image(images).float()

    # --------------------------------------------------------
    # Splits
    # --------------------------------------------------------

    if split is None:
        if not 0 <= val_split < 1:
            raise ValueError(
                "val_split must be in [0, 1)."
            )

        generator = torch.Generator().manual_seed(seed)

        indices = torch.randperm(
            n_samples,
            generator=generator,
        )

        n_val = int(val_split * n_samples)

        val_idx = indices[:n_val]
        train_idx = indices[n_val:]
        test_idx = None

    else:
        validated = validate_split_indices(
            split,
            n_samples,
        )

        train_idx = validated["train"]
        val_idx = validated["validation"]
        test_idx = validated["test"]

    if len(train_idx) == 0:
        raise ValueError("Training split is empty.")

    # --------------------------------------------------------
    # Targets
    # --------------------------------------------------------

    heads = list(head_to_y)
    targets = {}

    for head, labels in head_to_y.items():
        labels = np.asarray(labels)

        if labels.shape != (n_samples,):
            raise ValueError(
                f"Labels for {head!r} must have shape "
                f"({n_samples},), got {labels.shape}."
            )

        if not np.issubdtype(labels.dtype, np.integer):
            raise ValueError(
                f"Labels for {head!r} must be integer class IDs."
            )

        if np.any(labels < 0):
            raise ValueError(
                f"Labels for {head!r} contain negative IDs."
            )

        targets[head] = torch.as_tensor(
            labels,
            dtype=torch.long,
            device=device,
        )

    # --------------------------------------------------------
    # Probe model
    # --------------------------------------------------------

    with torch.no_grad():
        in_dim = int(features(train_idx[:1]).shape[-1])

    model = MultiHeadProbes(
        in_dim,
        {
            head: len(head_to_values[head])
            for head in heads
        },
    ).to(device)

    parameter_groups = [{
        "params": model.parameters(),
        "lr": lr,
    }]

    if encoder_lr is not None:
        if encoder is None:
            raise ValueError(
                "encoder_lr was supplied without an encoder."
            )

        parameter_groups.append({
            "params": encoder.parameters(),
            "lr": encoder_lr,
        })

    optimizer = torch.optim.Adam(
        parameter_groups,
        weight_decay=weight_decay,
    )

    scheduler = None

    if cosine_decay:
        if eta_min > min(
            lr,
            encoder_lr if encoder_lr is not None else lr,
        ):
            raise ValueError(
                "eta_min cannot exceed the smallest optimizer "
                "learning rate."
            )

        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=max(1, epochs),
            eta_min=eta_min,
        )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    @torch.no_grad()
    def predict(indices):
        model.eval()

        if encoder is not None:
            encoder.eval()

        predictions = {
            head: []
            for head in heads
        }

        if len(indices) == 0:
            return {
                head: torch.empty(
                    0,
                    dtype=torch.long,
                    device=device,
                )
                for head in heads
            }

        for batch in indices.split(batch_size):
            batch_features = features(batch)

            logits = model(batch_features)

            for head in heads:
                predictions[head].append(
                    logits[head].argmax(dim=1)
                )

        return {
            head: torch.cat(values)
            for head, values in predictions.items()
        }

    # --------------------------------------------------------
    # Best checkpoints
    # --------------------------------------------------------

    best_state = {}
    best_val = {
        head: float("-inf")
        for head in heads
    }

    best_encoder = None
    best_joint = float("-inf")
    best_epoch = (
        None
        if encoder_lr is not None
        else {
            head: None
            for head in heads
        }
    )

    # Keep a final checkpoint as a fallback. This ensures that
    # training still returns valid parameters if validation is empty.
    final_model_state = None
    final_encoder_state = None

    pbar = tqdm(
        range(1, epochs + 1),
        desc=f"Train ({head_name_prefix or 'joint'})",
        dynamic_ncols=True,
    )

    # --------------------------------------------------------
    # Epoch loop
    # --------------------------------------------------------

    for epoch in pbar:
        model.train()

        if encoder_lr is not None:
            encoder.train()
        elif encoder is not None:
            encoder.eval()

        epoch_generator = torch.Generator().manual_seed(
            seed + epoch
        )

        permutation = torch.randperm(
            len(train_idx),
            generator=epoch_generator,
        )

        shuffled = train_idx[permutation]

        loss_sum = 0.0

        for batch in shuffled.split(batch_size):
            optimizer.zero_grad(set_to_none=True)

            batch_features = features(
                batch,
                track_grad=encoder_lr is not None,
            )

            logits = model(batch_features)
            device_indices = batch.to(device)

            loss = sum(
                nn.functional.cross_entropy(
                    logits[head],
                    targets[head][device_indices],
                )
                for head in heads
            )

            loss.backward()
            optimizer.step()

            loss_sum += float(loss.detach()) * len(batch)

        final_model_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

        if encoder_lr is not None:
            final_encoder_state = {
                key: value.detach().cpu().clone()
                for key, value in encoder.state_dict().items()
            }

        post = {
            "loss": f"{loss_sum / len(train_idx):.4f}"
        }

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        should_validate = (
            len(val_idx) > 0
            and (
                epoch % max(1, log_every) == 0
                or epoch == epochs
            )
        )

        if should_validate:
            predictions = predict(val_idx)

            scores = {
                head: float(
                    (
                        predictions[head]
                        == targets[head][val_idx.to(device)]
                    ).float().mean()
                )
                for head in heads
            }

            if encoder_lr is not None:
                joint_score = float(
                    np.mean(list(scores.values()))
                )

                if joint_score > best_joint:
                    best_joint = joint_score
                    best_val = scores
                    best_epoch = epoch

                    best_encoder = {
                        key: value.detach().cpu().clone()
                        for key, value in encoder.state_dict().items()
                    }

                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }

            else:
                for head, score in scores.items():
                    if score > best_val[head]:
                        best_val[head] = score
                        best_epoch[head] = epoch

                        best_state[head] = {
                            key: value.detach().cpu().clone()
                            for key, value
                            in model.heads[head].state_dict().items()
                        }

            if wandb is not None and wandb.run is not None:
                for head, score in scores.items():
                    wandb.log({
                        f"{head_name_prefix}{head}/val_acc_epoch": score,
                        f"{head_name_prefix}{head}/epoch": epoch,
                    })

            post["val"] = f"{np.mean(list(scores.values())):.4f}"

        if scheduler is not None:
            scheduler.step()

        pbar.set_postfix(post)

    # --------------------------------------------------------
    # Restore selected checkpoint
    # --------------------------------------------------------

    if encoder_lr is not None:
        if best_encoder is not None:
            encoder.load_state_dict(best_encoder)
            model.load_state_dict(best_state)
        else:
            # No validation examples: retain the final epoch.
            encoder.load_state_dict(final_encoder_state)
            model.load_state_dict(final_model_state)

    else:
        if best_state:
            for head, state in best_state.items():
                model.heads[head].load_state_dict(state)

    # --------------------------------------------------------
    # Final evaluation
    # --------------------------------------------------------

    predictions_train = predict(train_idx)

    predictions_val = (
        predict(val_idx)
        if len(val_idx)
        else None
    )

    predictions_test = (
        predict(test_idx)
        if test_idx is not None and len(test_idx)
        else None
    )

    train_rows = train_idx.cpu().numpy()

    test_rows = (
        test_idx.cpu().numpy()
        if test_idx is not None
        else None
    )

    output = {}

    for head in heads:
        state = model.heads[head].state_dict()

        train_targets = targets[head][train_idx.to(device)]

        output[head] = {
            "train_acc": float(
                (
                    predictions_train[head]
                    == train_targets
                ).float().mean()
            ),

            "val_acc": (
                float(
                    (
                        predictions_val[head]
                        == targets[head][val_idx.to(device)]
                    ).float().mean()
                )
                if predictions_val is not None
                else None
            ),

            "weights": state["weight"].detach().cpu().numpy(),
            "bias": state["bias"].detach().cpu().numpy(),

            "best_epoch": (
                best_epoch[head]
                if isinstance(best_epoch, dict)
                else best_epoch
            ),
        }

        if predictions_test is not None:
            labels = np.asarray(head_to_y[head])

            train_classes = np.unique(labels[train_rows])
            test_labels = labels[test_rows]

            seen = np.isin(
                test_labels,
                train_classes,
            )

            correct = (
                predictions_test[head]
                == targets[head][test_idx.to(device)]
            )

            seen_mask = torch.as_tensor(
                seen,
                device=device,
                dtype=torch.bool,
            )

            output[head].update({
                "test_acc": float(correct.float().mean()),

                "test_seen_class_acc": (
                    float(correct[seen_mask].float().mean())
                    if seen.any()
                    else None
                ),

                "test_seen_class_fraction": float(seen.mean()),

                "missing_train_classes": np.setdiff1d(
                    np.unique(labels),
                    train_classes,
                ).tolist(),
            })

    return output


# ============================================================
# Saving outputs
# ============================================================

def _save_encoder_embeddings(
    encoder,
    inputs,
    device,
    batch_size,
    out_prefix,
    meta,
    emb_source,
    encoder_lr,
    args,
    random_init,
    random_seed,
    random_std,
    head_to_y,
    head_to_values,
):
    """Save embeddings produced by a trained encoder."""
    encoder.eval()

    embeddings = []

    loader = torch.utils.data.DataLoader(
        inputs,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    with torch.inference_mode():
        for images in loader:
            embeddings.append(
                encoder.encode_image(
                    images.to(device)
                ).float().cpu().numpy()
            )

    if not embeddings:
        raise ValueError("No images were available to encode.")

    emb_path = f"{out_prefix}_embeddings.npz"

    trained_meta = {
        **meta,
        **emb_source,
        "encoder_mode": args.encoder_mode,
        "encoder_trained": encoder_lr is not None,
        "encoder_lr": encoder_lr,
        "probe_seed": args.seed,
        "initialization_random_init": random_init,
        "initialization_random_seed": random_seed,
        "initialization_random_std": random_std,
    }

    np.savez_compressed(
        emb_path,
        image_embeds=np.concatenate(
            embeddings,
            axis=0,
        ),
        meta_json=np.array([
            json.dumps(
                json_safe(trained_meta),
                default=str,
            )
        ]),
        **{
            f"y_{head}": labels
            for head, labels in head_to_y.items()
        },
        **{
            f"values_{head}": np.asarray(values)
            for head, values in head_to_values.items()
        },
    )

    return emb_path


def _save_probe_weights(
    joint_out,
    heads,
    head_to_values,
    out_prefix,
):
    """Save one NPZ file per probe head."""
    paths = {}

    for head in heads:
        if head not in joint_out:
            continue

        result = joint_out[head]
        path = f"{out_prefix}_{head}.npz"

        np.savez_compressed(
            path,
            W=result["weights"],
            b=result["bias"],
            values=np.asarray(
                head_to_values[head],
                dtype=object,
            ),
            head=np.array([head], dtype=object),
        )

        paths[head] = path

    return paths


def sampling_json_summary(details):
    """Return a compact JSON-compatible sampling summary."""
    summary = {}

    keys = [
        "heads",
        "n_examples",
        "n_unique_combinations",
        "eligible_pool_sizes",
        "common_n_train",
        "n_training_union",
        "n_evaluation_pool",
        "n_validation_combinations",
        "n_test_combinations",
        "coverage",
    ]

    for key in keys:
        if key in details:
            summary[key] = json_safe(details[key])

    for strategy in STRATEGIES:
        if strategy not in details:
            continue

        source = details[strategy]
        item = {}

        for key in (
            "reference_by_factor",
            "n_eligible",
            "delta",
            "n_selected",
        ):
            if key in source:
                item[key] = json_safe(source[key])

        summary[strategy] = item

    return summary


def save_sampling_splits(
    out_prefix,
    splits,
    details,
    heads,
):
    """Save example-level splits and combination-level diagnostics."""
    path = f"{out_prefix}_split.npz"

    validated = {
        strategy: {
            name: np.asarray(indices, dtype=np.int64)
            for name, indices in split.items()
        }
        for strategy, split in splits.items()
    }

    arrays = {}

    for strategy in STRATEGIES:
        for name in ("train", "validation", "test"):
            arrays[f"{strategy}_{name}_examples"] = (
                validated[strategy][name]
            )

    reference_validation = validated["orthogonal"]["validation"]
    reference_test = validated["orthogonal"]["test"]

    arrays.update({
        "orthogonal_train": validated["orthogonal"]["train"],
        "diagonal_train": validated["diagonal"]["train"],
        "random_train": validated["random"]["train"],
        "validation": reference_validation,
        "test": reference_test,
    })

    training_union = np.unique(
        np.concatenate([
            validated[s]["train"]
            for s in STRATEGIES
        ])
    )

    evaluation_pool = np.setdiff1d(
        np.arange(
            len(details["inverse"]),
            dtype=np.int64,
        ),
        training_union,
    )

    arrays["training_union_examples"] = training_union
    arrays["evaluation_pool_examples"] = evaluation_pool
    arrays["validation_examples"] = reference_validation
    arrays["test_examples"] = reference_test

    # Combination-level information.
    for key in (
        "combos",
        "inverse",
    ):
        if key in details:
            arrays[key] = np.asarray(details[key])

    if "eligible_combinations" in details:
        for strategy in STRATEGIES:
            arrays[
                f"{strategy}_eligible_combinations"
            ] = np.asarray(
                details["eligible_combinations"][strategy]
            )

    if "training_combinations" in details:
        for strategy in STRATEGIES:
            arrays[
                f"{strategy}_train_combinations"
            ] = np.asarray(
                details["training_combinations"][strategy]
            )

    if "training_union" in details:
        arrays["training_union_combinations"] = np.asarray(
            details["training_union"]
        )

    if "evaluation_pool" in details:
        arrays["evaluation_pool_combinations"] = np.asarray(
            details["evaluation_pool"]
        )

    if "validation_combinations" in details:
        arrays["validation_combinations"] = np.asarray(
            details["validation_combinations"]
        )

    if "test_combinations" in details:
        arrays["test_combinations"] = np.asarray(
            details["test_combinations"]
        )

    # Preserve diagnostic arrays used by the analysis scripts.
    if "orthogonal" in details:
        if "reference" in details["orthogonal"]:
            arrays["orthogonal_reference"] = np.asarray(
                details["orthogonal"]["reference"]
            )

    if "diagonal" in details:
        for source, target in (
            ("distances", "diagonal_distances"),
            ("diagonal_position", "diagonal_positions"),
            (
                "normalized_combinations",
                "diagonal_normalized_combinations",
            ),
        ):
            if source in details["diagonal"]:
                arrays[target] = np.asarray(
                    details["diagonal"][source]
                )

    np.savez_compressed(path, **arrays)

    return path


# ============================================================
# Results CSV
# ============================================================

def log_sampling_results_csv(
    csv_path,
    results,
    meta,
    args,
):
    """Append per-strategy metrics to a locked CSV file."""
    if not csv_path:
        return

    os.makedirs(
        os.path.dirname(csv_path) or ".",
        exist_ok=True,
    )

    fields = [
        "experiment_id",
        "dataset",
        "embedding_file",
        "embedding_model",
        "seed",
        "strategy",
        "mean_test_top1",
        "n_train",
        "n_validation",
        "n_test",
        "epochs",
        "batch_size",
        "lr",
        "encoder_mode",
        "encoder_lr",
        "sampling_config",
    ]

    experiment = {
        "embedding_file": args.emb_path,
        "seed": args.seed,
        "sampling": results.get("train_cfg", {}).get("sampling"),
        "validation_fraction": args.validation_fraction,
        "test_fraction": args.test_fraction,
        "lr": args.lr,
        "encoder_mode": args.encoder_mode,
        "encoder_lr": args.encoder_lr,
    }

    experiment_id = sha256(
        json.dumps(
            experiment,
            sort_keys=True,
            default=str,
        ).encode()
    ).hexdigest()[:16]

    rows = []

    for strategy in STRATEGIES:
        strategy_result = results.get(
            "strategies",
            {},
        ).get(strategy)

        if strategy_result is None:
            continue

        rows.append({
            "experiment_id": experiment_id,
            "dataset": meta.get("dataset"),
            "embedding_file": args.emb_path,
            "embedding_model": meta.get("model_signature"),
            "seed": args.seed,
            "strategy": strategy,
            "mean_test_top1": strategy_result.get(
                "mean_test_top1"
            ),
            "n_train": strategy_result.get("train_size"),
            "n_validation": strategy_result.get(
                "validation_size"
            ),
            "n_test": strategy_result.get("test_size"),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "encoder_mode": args.encoder_mode,
            "encoder_lr": (
                args.encoder_lr
                if args.encoder_mode == "trainable"
                else None
            ),
            "sampling_config": json.dumps(
                json_safe(
                    results.get("train_cfg", {}).get("sampling")
                ),
                sort_keys=True,
            ),
        })

    if not rows:
        return

    with open(csv_path, "a+", newline="") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)

        f.seek(0)
        is_empty = not f.read(1)

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore",
        )

        if is_empty:
            writer.writeheader()

        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())

        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


# ============================================================
# Main
# ============================================================

def main():
    login_wandb()

    parser = argparse.ArgumentParser(
        description=(
            "Train jointly optimised linear probes using cached "
            "embeddings or reconstructed image datasets."
        )
    )

    parser.add_argument(
        "--emb-path",
        type=str,
        required=True,
        help="Path to the embedding PKL or NPZ file.",
    )

    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--heads",
        type=str,
        default="auto",
    )

    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument(
        "--val-split",
        type=float,
        default=0.95,
        help=(
            "Fraction used for validation in the non-sampling "
            "workflow."
        ),
    )

    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.9,
    )

    parser.add_argument(
        "--sampling-config",
        type=argparse.FileType("r"),
        default=None,
    )

    parser.add_argument(
        "--results-csv",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--image-backend",
        choices=["clip", "openclip", "dino", "timm"],
        default=None,
    )

    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--pretrained", type=str, default=None)

    parser.add_argument(
        "--encoder-mode",
        choices=["frozen", "trainable"],
        default="frozen",
    )

    parser.add_argument(
        "--encoder-lr",
        type=float,
        default=1e-5,
    )

    parser.add_argument(
        "--no-cosine-decay",
        dest="cosine_decay",
        action="store_false",
        default=True,
    )

    parser.add_argument(
        "--eta-min",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--wandb",
        action="store_true",
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Argument validation
    # --------------------------------------------------------

    sampling = None

    if args.sampling_config is not None:
        with args.sampling_config as f:
            sampling = json.load(f)

        if not isinstance(sampling, dict):
            parser.error(
                "--sampling-config must contain a JSON object."
            )

    if args.encoder_mode == "trainable":
        if args.image_backend is None:
            parser.error(
                "Trainable encoder mode requires --image-backend."
            )

        if sampling is None:
            parser.error(
                "Trainable encoder mode requires --sampling-config "
                "for the three-strategy experiment."
            )

    if args.image_backend is not None:
        if sampling is None:
            parser.error(
                "--image-backend requires --sampling-config."
            )

        if args.model_name is None:
            parser.error(
                "--image-backend requires --model-name."
            )

    if args.epochs < 1:
        parser.error("--epochs must be positive.")

    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")

    if not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be positive and finite.")

    if (
        args.encoder_mode == "trainable"
        and (
            not np.isfinite(args.encoder_lr)
            or args.encoder_lr <= 0
        )
    ):
        parser.error(
            "--encoder-lr must be positive and finite."
        )

    if not np.isfinite(args.eta_min) or args.eta_min < 0:
        parser.error(
            "--eta-min must be nonnegative and finite."
        )

    if not 0 <= args.val_split < 1:
        parser.error("--val-split must be in [0, 1).")

    if not 0 <= args.validation_fraction <= 1:
        parser.error(
            "--validation-fraction must be in [0, 1]."
        )

    if not 0 <= args.test_fraction <= 1:
        parser.error(
            "--test-fraction must be in [0, 1]."
        )

    if (
        args.validation_fraction + args.test_fraction
        > 1.0 + 1e-12
    ):
        parser.error(
            "validation_fraction + test_fraction cannot exceed 1."
        )

    if args.wandb and wandb is None:
        parser.error(
            "--wandb was requested but wandb is not installed."
        )

    # --------------------------------------------------------
    # Load embedding manifest
    # --------------------------------------------------------

    payload = load_embeddings(args.emb_path)
    meta = payload.get("meta")

    if not isinstance(meta, dict):
        raise ValueError(
            "Embedding file must contain a valid metadata dictionary."
        )

    dataset_label = str(
        meta.get("dataset", "")
    ).strip().lower()

    random_init = bool(
        meta.get("random_init", False)
    )

    random_seed = meta.get("random_seed")
    random_std = float(
        meta.get("random_std", 0.02)
    )

    if random_init and random_seed is None:
        raise ValueError(
            "Randomly initialised source embeddings must record "
            "their random_seed."
        )

    if not np.isfinite(random_std) or random_std <= 0:
        raise ValueError(
            "Source random_std must be positive and finite."
        )

    heads_by_dataset = {
        "dsprites": [
            "shape",
            "size",
            "orientation",
            "posx",
            "posy",
            "color",
        ],
        "clean_dsprites": [
            "color",
            "shape",
            "size",
            "orientation",
            "posx",
            "posy",
        ],
        "mpi3d": [
            "object-color",
            "object-shape",
            "object-size",
            "camera-height",
            "background-color",
            "horizontal-axis",
            "vertical-axis",
        ],
        "pug": [
            "world-name",
            "character-name",
            "character-scale",
            "character-texture",
        ],
    }

    if args.heads == "auto":
        if dataset_label not in heads_by_dataset:
            raise ValueError(
                f"Unsupported dataset {dataset_label!r}. "
                f"Expected one of {sorted(heads_by_dataset)}."
            )

        heads = heads_by_dataset[dataset_label]

    else:
        heads = [
            item.strip()
            for item in args.heads.split(",")
        ]

        if (
            not all(heads)
            or len(heads) != len(set(heads))
        ):
            raise ValueError(
                "--heads must contain distinct non-empty names."
            )

    # --------------------------------------------------------
    # Set up image encoder or cached embeddings
    # --------------------------------------------------------

    encoder = None
    encoder_lr = None
    preprocess = None
    inputs = None

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    emb_source = {
        "type": "image_embeds",
        "encoder_mode": args.encoder_mode,
    }

    if args.image_backend is not None:
        from complinearity.embedding_utils import (
            load_backend,
            normalize_pretrained_input,
        )

        source_backend = meta.get("backend")
        source_model = meta.get("model_name")

        if (
            source_backend is not None
            and source_backend != args.image_backend
        ):
            raise ValueError(
                f"Requested backend {args.image_backend!r} does not "
                f"match source backend {source_backend!r}."
            )

        if (
            source_model is not None
            and source_model != args.model_name
        ):
            raise ValueError(
                f"Requested model {args.model_name!r} does not "
                f"match source model {source_model!r}."
            )

        pretrained_requested = args.pretrained

        if pretrained_requested is None:
            pretrained_requested = meta.get(
                "pretrained_requested",
                meta.get("pretrained_used"),
            )

        pretrained_input = normalize_pretrained_input(
            pretrained_requested,
            args.image_backend,
        )

        set_seed(args.seed)

        encoder, preprocess, pretrained_tag = load_backend(
            args.image_backend,
            args.model_name,
            pretrained_input,
            device,
            random_init=random_init,
            random_seed=random_seed,
            random_std=random_std,
        )

        if encoder is None:
            raise ValueError(
                "The selected backend did not return an encoder."
            )

        if args.encoder_mode == "trainable":
            encoder = encoder.float()
            encoder_lr = args.encoder_lr
        else:
            encoder.requires_grad_(False)
            encoder.eval()

        inputs = build_image_inputs(
            payload=payload,
            meta=meta,
            preprocess=preprocess,
            emb_path=args.emb_path,
            heads=heads,
        )

        emb_source.update({
            "type": "images",
            "backend": args.image_backend,
            "model_name": args.model_name,
            "pretrained": pretrained_tag,
            "pretrained_requested": pretrained_requested,
            "random_init": random_init,
            "random_seed": random_seed,
            "random_std": random_std,
            "encoder_lr": encoder_lr,
            "encoder_trainable": encoder_lr is not None,
            "initialization": meta.get("initialization"),
        })

    else:
        if args.encoder_mode == "trainable":
            raise ValueError(
                "Trainable encoder mode requires image inputs."
            )

        if "image_embeds" not in payload:
            raise ValueError(
                "No image_embeds array found in the payload."
            )

        inputs = np.asarray(
            payload["image_embeds"],
            dtype=np.float32,
        )

        if inputs.ndim != 2:
            raise ValueError(
                "image_embeds must be a two-dimensional matrix."
            )

        if not np.all(np.isfinite(inputs)):
            raise ValueError(
                "image_embeds contains non-finite values."
            )

    # --------------------------------------------------------
    # Output directories and experiment ID
    # --------------------------------------------------------

    out_dir = args.out_dir

    if sampling is not None:
        experiment = {
            "sampling": sampling,
            "validation_fraction": args.validation_fraction,
            "test_fraction": args.test_fraction,
            "heads": heads,
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "cosine_decay": args.cosine_decay,
            "eta_min": args.eta_min,
            "encoder": emb_source,
        }

        experiment_id = sha256(
            json.dumps(
                experiment,
                sort_keys=True,
                default=str,
            ).encode()
        ).hexdigest()[:12]

        base_dir = out_dir or os.path.join(
            os.path.dirname(args.emb_path),
            "_probes",
        )

        out_dir = os.path.join(
            base_dir,
            f"sampling_{experiment_id}",
        )

    out_json, out_prefix = get_output_paths(
        args.emb_path,
        out_dir,
        args.lr,
        random_init=random_init,
        random_seed=random_seed,
    )

    # --------------------------------------------------------
    # Load labels and class values
    # --------------------------------------------------------

    y_map = (
        payload.get("y")
        if isinstance(payload.get("y"), dict)
        else None
    )

    values_map = (
        payload.get("values")
        if isinstance(payload.get("values"), dict)
        else None
    )

    head_to_y = {}
    head_to_values = {}

    # PUG attrs has five columns, but only the first four
    # correspond to probe heads.
    if dataset_label == "pug" and "attrs" in payload:
        attrs = np.asarray(payload["attrs"])

        if attrs.ndim != 2 or attrs.shape[1] != 5:
            raise ValueError(
                "PUG attrs must have shape (N, 5)."
            )

        if len(attrs) != len(inputs):
            raise ValueError(
                "PUG attrs row count does not match input row count."
            )

        if not np.issubdtype(attrs.dtype, np.integer):
            raise ValueError(
                "PUG attrs must contain integer class IDs."
            )

        if np.any(attrs < 0):
            raise ValueError(
                "PUG attrs contains negative class IDs."
            )

        if len(np.unique(attrs[:, 4])) != 1:
            raise ValueError(
                "PUG camera-yaw should be constant after filtering."
            )

        pug_heads = [
            "world-name",
            "character-name",
            "character-scale",
            "character-texture",
        ]

        y_map = {
            head: attrs[:, index].astype(np.int64)
            for index, head in enumerate(pug_heads)
        }

    # --------------------------------------------------------
    # Construct target arrays
    # --------------------------------------------------------

    for head in heads:
        labels = None
        values = None

        if y_map is not None and head in y_map:
            labels = np.asarray(
                y_map[head],
                dtype=np.int64,
            )

        if labels is None:
            key = f"y_{head}"

            if key in payload:
                labels = np.asarray(
                    payload[key],
                    dtype=np.int64,
                )

        if values_map is not None and head in values_map:
            if len(values_map[head]):
                values = list(values_map[head])

        if values is None:
            key = f"values_{head}"

            if key in payload and len(payload[key]):
                values = list(payload[key])

        if labels is None:
            raise ValueError(
                f"Missing labels for probe head {head!r}."
            )

        if labels.shape != (len(inputs),):
            raise ValueError(
                f"Labels for {head!r} have shape {labels.shape}; "
                f"expected ({len(inputs)},)."
            )

        if np.any(labels < 0):
            raise ValueError(
                f"Labels for {head!r} contain negative class IDs."
            )

        if values is None or len(values) == 0:
            values = [
                int(value)
                for value in np.unique(labels)
            ]

        # MPI3D labels can be non-contiguous. Remap them to
        # contiguous class indices while retaining original IDs
        # in head_to_values.
        if dataset_label == "mpi3d":
            original_ids = [
                int(value)
                for value in values
            ]

            if len(original_ids) != len(set(original_ids)):
                raise ValueError(
                    f"Duplicate class IDs in values for {head!r}."
                )

            value_to_index = {
                value: index
                for index, value in enumerate(original_ids)
            }

            unknown = (
                set(np.unique(labels).tolist())
                - set(value_to_index)
            )

            if unknown:
                raise ValueError(
                    f"Labels for {head!r} contain IDs absent "
                    f"from values: {sorted(unknown)}"
                )

            labels = np.asarray(
                [
                    value_to_index[int(value)]
                    for value in labels
                ],
                dtype=np.int64,
            )

        if np.max(labels) >= len(values):
            raise ValueError(
                f"Head {head!r} contains class ID "
                f"{int(np.max(labels))}, but has only "
                f"{len(values)} values."
            )

        head_to_y[head] = labels
        head_to_values[head] = values

    if not head_to_y:
        raise ValueError("No valid probe heads were constructed.")

    # --------------------------------------------------------
    # Results structure
    # --------------------------------------------------------

    results = {
        "emb_path": args.emb_path,
        "heads": heads,
        "train_cfg": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "val_split": (
                args.val_split
                if sampling is None
                else args.validation_fraction
            ),
            "validation_fraction": (
                args.validation_fraction
                if sampling is not None
                else None
            ),
            "test_fraction": (
                args.test_fraction
                if sampling is not None
                else None
            ),
            "cosine_decay": args.cosine_decay,
            "eta_min": args.eta_min,
            "encoder_mode": args.encoder_mode,
            "encoder_lr": encoder_lr,
            "embedding_source": emb_source,
            "sampling": sampling,
        },
        "embedding_source": emb_source,
        "probes": {
            head: {
                "num_classes": len(head_to_values[head])
            }
            for head in heads
        },
    }

    # --------------------------------------------------------
    # W&B
    # --------------------------------------------------------

    wb = None

    if args.wandb:
        base = os.path.basename(args.emb_path)

        run_name = (
            f"probes_{dataset_label}_"
            f"{os.path.splitext(base)[0]}"
        )

        project = os.environ.get(
            "WANDB_PROJECT",
            "public-complinearity-probes",
        )

        entity = os.environ.get(
            "WANDB_ENTITY"
        )

        wb = wandb.init(
            project=project,
            entity=entity,
            name=run_name,
            config=json_safe({
                "emb_path": args.emb_path,
                "heads": heads,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "seed": args.seed,
                "sampling": sampling,
                "meta": meta,
                "embedding_source": emb_source,
            }),
            reinit=True,
        )

    # ========================================================
    # Training
    # ========================================================

    try:
        # ----------------------------------------------------
        # Three-strategy compositional sampling workflow
        # ----------------------------------------------------

        if sampling is not None:
            splits, sampling_details = make_sampling_splits(
                head_to_y,
                sampling,
                seed=args.seed,
                validation_fraction=args.validation_fraction,
                test_fraction=args.test_fraction,
                return_details=True,
            )

            if set(splits) != set(STRATEGIES):
                raise ValueError(
                    "Unexpected strategies returned by "
                    f"make_sampling_splits: {sorted(splits)}"
                )

            # Validate every example-level split.
            validated_splits = {}

            for strategy in STRATEGIES:
                validated = validate_split_indices(
                    splits[strategy],
                    len(inputs),
                )

                validated_splits[strategy] = {
                    name: tensor.cpu().numpy()
                    for name, tensor in validated.items()
                }

            # ------------------------------------------------
            # Shared validation/test sets
            # ------------------------------------------------

            reference_val = (
                validated_splits["orthogonal"]["validation"]
            )

            reference_test = (
                validated_splits["orthogonal"]["test"]
            )

            for strategy in ("diagonal", "random"):
                if not np.array_equal(
                    validated_splits[strategy]["validation"],
                    reference_val,
                ):
                    raise RuntimeError(
                        f"{strategy} does not use the shared "
                        "validation set."
                    )

                if not np.array_equal(
                    validated_splits[strategy]["test"],
                    reference_test,
                ):
                    raise RuntimeError(
                        f"{strategy} does not use the shared test set."
                    )

            # ------------------------------------------------
            # Verify no strategy trains on evaluation examples
            # ------------------------------------------------

            training_union = np.unique(
                np.concatenate([
                    validated_splits[strategy]["train"]
                    for strategy in STRATEGIES
                ])
            )

            if np.intersect1d(
                training_union,
                reference_val,
            ).size:
                raise RuntimeError(
                    "Training examples overlap shared validation."
                )

            if np.intersect1d(
                training_union,
                reference_test,
            ).size:
                raise RuntimeError(
                    "Training examples overlap shared test."
                )

            evaluation_pool = np.setdiff1d(
                np.arange(len(inputs), dtype=np.int64),
                training_union,
            )

            # ------------------------------------------------
            # Verify sampling factor order
            # ------------------------------------------------

            if list(sampling_details["heads"]) != list(heads):
                raise RuntimeError(
                    "Sampling factor order does not match probe "
                    "head order. "
                    f"Sampling: {sampling_details['heads']}; "
                    f"probes: {heads}"
                )

            combos = np.asarray(
                sampling_details["combos"]
            )

            if (
                combos.ndim != 2
                or combos.shape[1] != len(heads)
            ):
                raise RuntimeError(
                    f"Unexpected combinations shape {combos.shape}; "
                    f"expected (N, {len(heads)})."
                )

            # ------------------------------------------------
            # Save splits and sampling diagnostics
            # ------------------------------------------------

            split_path = save_sampling_splits(
                out_prefix=out_prefix,
                splits=validated_splits,
                details=sampling_details,
                heads=heads,
            )

            results["split_path"] = split_path

            results["sampling_details"] = (
                sampling_json_summary(sampling_details)
            )

            results["split_sizes"] = {
                strategy: {
                    name: int(len(indices))
                    for name, indices
                    in validated_splits[strategy].items()
                }
                for strategy in STRATEGIES
            }

            results["training_union_examples"] = int(
                len(training_union)
            )

            results["evaluation_pool_examples"] = int(
                len(evaluation_pool)
            )

            results["strategies"] = {}

            # ------------------------------------------------
            # Save identical initial encoder state
            # ------------------------------------------------

            initial_encoder_state = None

            if encoder is not None:
                initial_encoder_state = {
                    key: value.detach().cpu().clone()
                    for key, value in encoder.state_dict().items()
                }

            # ------------------------------------------------
            # Train each strategy
            # ------------------------------------------------

            for strategy in STRATEGIES:
                print(
                    "\n"
                    + "=" * 65
                    + f"\nTraining strategy: {strategy}\n"
                    + "=" * 65
                )

                set_seed(args.seed)

                # Crucial: every strategy starts from exactly
                # the same initial encoder parameters.
                if encoder is not None:
                    encoder.load_state_dict(
                        initial_encoder_state
                    )

                strategy_prefix = (
                    f"{out_prefix}_{strategy}"
                )

                strategy_split = validated_splits[strategy]

                strategy_out = train_all_heads_joint(
                    X=inputs,
                    head_to_y=head_to_y,
                    head_to_values=head_to_values,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    seed=args.seed,
                    val_split=args.validation_fraction,
                    log_every=max(1, args.epochs // 10),
                    head_name_prefix=f"{strategy}/",
                    cosine_decay=args.cosine_decay,
                    eta_min=args.eta_min,
                    split=strategy_split,
                    encoder=encoder,
                    encoder_lr=encoder_lr,
                )

                strategy_results = {
                    "train_size": int(
                        len(strategy_split["train"])
                    ),
                    "validation_size": int(
                        len(strategy_split["validation"])
                    ),
                    "test_size": int(
                        len(strategy_split["test"])
                    ),
                    "probes": {},
                }

                # --------------------------------------------
                # Save probe weights
                # --------------------------------------------

                weights_paths = _save_probe_weights(
                    strategy_out,
                    heads,
                    head_to_values,
                    strategy_prefix,
                )

                # --------------------------------------------
                # Save strategy-specific encoder embeddings
                # --------------------------------------------

                if encoder is not None:
                    strategy_emb_path = _save_encoder_embeddings(
                        encoder=encoder,
                        inputs=inputs,
                        device=device,
                        batch_size=args.batch_size,
                        out_prefix=strategy_prefix,
                        meta=meta,
                        emb_source=emb_source,
                        encoder_lr=encoder_lr,
                        args=args,
                        random_init=random_init,
                        random_seed=random_seed,
                        random_std=random_std,
                        head_to_y=head_to_y,
                        head_to_values=head_to_values,
                    )

                    strategy_results["emb_path"] = (
                        strategy_emb_path
                    )

                    if encoder_lr is not None:
                        checkpoint_path = (
                            f"{strategy_prefix}_encoder.pt"
                        )

                        torch.save(
                            encoder.state_dict(),
                            checkpoint_path,
                        )

                        strategy_results[
                            "encoder_checkpoint"
                        ] = checkpoint_path

                # --------------------------------------------
                # Per-head metrics
                # --------------------------------------------

                test_scores = []

                for head in heads:
                    if head not in strategy_out:
                        continue

                    probe = strategy_out[head]

                    probe_result = {
                        "num_classes": len(
                            head_to_values[head]
                        ),
                        "train_top1": float(
                            probe["train_acc"]
                        ),
                        "val_top1": (
                            float(probe["val_acc"])
                            if probe["val_acc"] is not None
                            else None
                        ),
                        "test_top1": probe.get("test_acc"),
                        "test_seen_class_top1": probe.get(
                            "test_seen_class_acc"
                        ),
                        "test_seen_class_fraction": probe.get(
                            "test_seen_class_fraction"
                        ),
                        "missing_train_classes": probe.get(
                            "missing_train_classes",
                            [],
                        ),
                        "weights_path": weights_paths.get(head),
                        "epochs": args.epochs,
                        "best_epoch": probe.get("best_epoch"),
                    }

                    strategy_results["probes"][head] = (
                        probe_result
                    )

                    if probe.get("test_acc") is not None:
                        test_scores.append(
                            probe["test_acc"]
                        )

                    if wb is not None:
                        wandb.log({
                            f"{strategy}/{head}/probe_top1":
                                probe["train_acc"],
                            f"{strategy}/{head}/val_top1":
                                probe["val_acc"],
                            f"{strategy}/{head}/test_top1":
                                probe.get("test_acc"),
                        })

                strategy_results["mean_test_top1"] = (
                    float(np.mean(test_scores))
                    if test_scores
                    else None
                )

                results["strategies"][strategy] = (
                    strategy_results
                )

                print(
                    f"[{strategy}] mean test accuracy: "
                    f"{strategy_results['mean_test_top1']}"
                )

            # Restore the original initial encoder after all
            # strategies have been trained and saved.
            if encoder is not None:
                encoder.load_state_dict(
                    initial_encoder_state
                )

            results["mean_test_top1_by_strategy"] = {
                strategy: results["strategies"][strategy][
                    "mean_test_top1"
                ]
                for strategy in STRATEGIES
            }

        # ----------------------------------------------------
        # Original non-sampling workflow
        # ----------------------------------------------------

        else:
            joint_out = train_all_heads_joint(
                X=inputs,
                head_to_y=head_to_y,
                head_to_values=head_to_values,
                lr=args.lr,
                weight_decay=args.weight_decay,
                epochs=args.epochs,
                batch_size=args.batch_size,
                seed=args.seed,
                val_split=args.val_split,
                log_every=max(1, args.epochs // 10),
                head_name_prefix="",
                cosine_decay=args.cosine_decay,
                eta_min=args.eta_min,
                split=None,
                encoder=encoder,
                encoder_lr=encoder_lr,
            )

            if encoder is not None:
                emb_path = _save_encoder_embeddings(
                    encoder=encoder,
                    inputs=inputs,
                    device=device,
                    batch_size=args.batch_size,
                    out_prefix=out_prefix,
                    meta=meta,
                    emb_source=emb_source,
                    encoder_lr=encoder_lr,
                    args=args,
                    random_init=random_init,
                    random_seed=random_seed,
                    random_std=random_std,
                    head_to_y=head_to_y,
                    head_to_values=head_to_values,
                )

                results["emb_path"] = emb_path

                if encoder_lr is not None:
                    checkpoint_path = (
                        f"{out_prefix}_encoder.pt"
                    )

                    torch.save(
                        encoder.state_dict(),
                        checkpoint_path,
                    )

                    results["encoder_checkpoint"] = (
                        checkpoint_path
                    )

            weights_paths = _save_probe_weights(
                joint_out,
                heads,
                head_to_values,
                out_prefix,
            )

            for head in heads:
                if head not in joint_out:
                    continue

                probe = joint_out[head]

                results["probes"][head].update({
                    "train_top1": float(
                        probe["train_acc"]
                    ),
                    "val_top1": (
                        float(probe["val_acc"])
                        if probe["val_acc"] is not None
                        else None
                    ),
                    "weights_path": weights_paths.get(head),
                    "epochs": args.epochs,
                    "best_epoch": probe.get("best_epoch"),
                })

                if wb is not None:
                    wandb.log({
                        f"{head}/probe_top1": probe["train_acc"],
                        f"{head}/val_top1": probe["val_acc"],
                    })

        # ----------------------------------------------------
        # Save results JSON
        # ----------------------------------------------------

        os.makedirs(
            os.path.dirname(out_json) or ".",
            exist_ok=True,
        )

        with open(out_json, "w") as f:
            json.dump(
                json_safe(results),
                f,
                indent=2,
                default=str,
            )

        print(f"\n[saved] {out_json}")

        # ----------------------------------------------------
        # Save sampling CSV
        # ----------------------------------------------------

        if sampling is not None and args.results_csv:
            log_sampling_results_csv(
                csv_path=args.results_csv,
                results=results,
                meta=meta,
                args=args,
            )

            print(
                f"[saved] sampling results CSV: "
                f"{args.results_csv}"
            )

        # ----------------------------------------------------
        # W&B summary
        # ----------------------------------------------------

        if wb is not None:
            wandb.config.update(
                {"probes_json": out_json},
                allow_val_change=True,
            )

            wandb.summary["probes_json"] = out_json
            wandb.summary["emb_path"] = args.emb_path

            if sampling is not None:
                for strategy, score in (
                    results["mean_test_top1_by_strategy"].items()
                ):
                    wandb.summary[
                        f"{strategy}/mean_test_top1"
                    ] = score

    finally:
        if wb is not None:
            wandb.finish()


if __name__ == "__main__":
    main()