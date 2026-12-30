
import argparse
from functools import partial
import json
import os
import pickle

import numpy as np
import torch
import torch.utils.data as data

from complinearity import _config
from complinearity.embedding_utils import (
    build_output_path,
    load_backend,
    model_signature,
    normalize_pretrained_input,
    prepare_image,
    sibling_with_ext,
)

from tqdm.auto import tqdm

from complinearity.datasets.mpi3d_dataset import MPI3DDataset
from complinearity.datasets.pug_dataset import RestrictedPUGDataset
from complinearity.datasets.clean_dsprites_dataset import CleanDSpritesDataset

try:
    from complinearity.datasets.dsprites_dataset import DSpritesDataset
except ModuleNotFoundError as exc:
    if exc.name != "complinearity.datasets.dsprites_dataset":
        raise
    DSpritesDataset = None


DSPRITES_NPZ_PATH = _config.npz_path_dsprites
DSPRITES_CLEAN_NPZ_PATH = _config.npz_path_dsprites_clean
MPI3D_NPZ_PATH = _config.npz_path_mpi3d
PUG_CSV_PATH = _config.pug_csv_path
PUG_IMAGES_FOLDER = _config.pug_images_folder

DSPRITES_NUM_COLORS = 10
DSPRITES_ORIENTATION_KEEP_DEG = (0.0, 90.0)
DEFAULT_POS_KEEP_BINS = 10

PUG_FILTER_CONDITIONS = {"camera-yaw": 0}
PUG_EXCLUDE_CONDITIONS = {"character-texture": "Default"}

PUG_ATTR_COLUMNS = [
    "world-name",
    "character-name",
    "character-scale",
    "character-texture",
    "camera-yaw",
]

PUG_PROBE_HEADS = [
    "world-name",
    "character-name",
    "character-scale",
    "character-texture",
]


def _dataset_metadata(
    dataset_label,
    dataset,
    caption_types,
):
    """Describe how to reconstruct the exact image-row ordering."""

    config = {
        "dataset": dataset_label,
        "num_samples": int(len(dataset)),
        "caption_types": list(caption_types),
    }

    if dataset_label == "dsprites":
        config.update({
            "npz_path": os.fspath(DSPRITES_NPZ_PATH),
            "use_colors": True,
            "num_colors": DSPRITES_NUM_COLORS,
            "orientation_keep_deg": list(
                DSPRITES_ORIENTATION_KEEP_DEG
            ),
            "pos_keep_bins": DEFAULT_POS_KEEP_BINS,
        })

    elif dataset_label == "clean_dsprites":
        config.update({
            "npz_path": os.fspath(DSPRITES_CLEAN_NPZ_PATH),
        })

    elif dataset_label == "mpi3d":
        config.update({
            "data_path": os.fspath(MPI3D_NPZ_PATH),
            "pos_keep_bins": DEFAULT_POS_KEEP_BINS,
        })

    elif dataset_label == "pug":
        config.update({
            "csv_path": os.fspath(PUG_CSV_PATH),
            "images_folder": os.fspath(PUG_IMAGES_FOLDER),
            "filter_conditions": dict(PUG_FILTER_CONDITIONS),
            "exclude_conditions": dict(PUG_EXCLUDE_CONDITIONS),
            "attribute_columns": list(PUG_ATTR_COLUMNS),
            "probe_heads": list(PUG_PROBE_HEADS),
        })

    return config


def run_embeddings(
    dataset,
    output_path,
    backend="none",
    model_name="ViT-B/32",
    pretrained=None,
    device_str="cuda",
    batch_size=64,
    num_workers=8,
    caption_types=None,
    save_pkl=True,
    pkl_output_path=None,
    resume=True,
    random_init=False,
    random_seed=None,
    random_std=0.02,
):
    device = torch.device(
        device_str if torch.cuda.is_available() else "cpu"
    )

    backend = str(backend).strip().lower()

    if random_init and random_seed is None:
        raise ValueError(
            "Random initialisation requires an explicit random_seed "
            "for reproducibility."
        )

    is_dsprites = (
        DSpritesDataset is not None
        and isinstance(dataset, DSpritesDataset)
    )
    is_mpi3d = isinstance(dataset, MPI3DDataset)
    is_clean_dsprites = isinstance(dataset, CleanDSpritesDataset)
    is_pug = isinstance(dataset, RestrictedPUGDataset)

    if not any([
        is_dsprites,
        is_mpi3d,
        is_clean_dsprites,
        is_pug,
    ]):
        raise ValueError(
            f"Unsupported dataset type: {type(dataset).__name__}"
        )

    model, preprocess, used_pretrained_tag = load_backend(
        backend=backend,
        model_name=model_name,
        pretrained=pretrained,
        device=device,
        random_init=random_init,
        random_seed=random_seed,
        random_std=random_std,
    )

    if preprocess is None:
        dataset.transform = None
    elif is_dsprites or is_mpi3d or is_clean_dsprites:
        dataset.transform = partial(
            prepare_image,
            preprocess=preprocess,
        )
    else:
        dataset.transform = preprocess

    if is_dsprites:
        dataset_label = "dsprites"
    elif is_clean_dsprites:
        dataset_label = "clean_dsprites"
    elif is_mpi3d:
        dataset_label = "mpi3d"
    else:
        dataset_label = "pug"

    use_model = model is not None
    use_cat_pixels = backend == "cat"

    if use_cat_pixels and not (
        is_dsprites or is_clean_dsprites
    ):
        raise ValueError(
            "backend='cat' is currently supported only for "
            "dsprites and clean_dsprites"
        )

    if use_model:
        model.eval()

    model_sig = (
        model_signature(
            backend,
            model_name,
            used_pretrained_tag,
        )
        if (use_model or use_cat_pixels)
        else "none"
    )

    path_pretrained_tag = used_pretrained_tag

    output_file = build_output_path(
        output_path,
        backend,
        model_name,
        path_pretrained_tag,
        dataset_label,
    )

    default_pkl_file = sibling_with_ext(output_file, ".pkl")
    pkl_path = pkl_output_path or default_pkl_file

    loader = data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=True if num_workers > 0 else False,
    )

    if caption_types is None:
        if is_dsprites:
            caption_types = [
                "shape",
                "size",
                "orientation",
                "posx",
                "posy",
                "color",
            ]
        elif is_clean_dsprites:
            caption_types = [
                "color",
                "shape",
                "size",
                "orientation",
                "posx",
                "posy",
            ]
        elif is_mpi3d:
            caption_types = [
                "object-color",
                "object-shape",
                "object-size",
                "camera-height",
                "background-color",
                "horizontal-axis",
                "vertical-axis",
            ]
        else:
            caption_types = list(PUG_PROBE_HEADS)

    filenames = []
    values_bank = {}
    captions_bank = {}
    y_indices = {}
    pug_attrs_batches = []

    if is_dsprites or is_mpi3d or is_clean_dsprites:
        banks = dataset.captions_bank_and_values(
            heads=caption_types
        )
        values_bank = banks["values"]
        captions_bank = banks["captions"]

        y_indices = dataset.labels_y_for_heads(
            heads=caption_types,
            expand_colors=True,
        )

    elif is_pug:
        df = dataset.df

        for head in PUG_PROBE_HEADS:
            if head not in caption_types:
                continue

            if head not in df.columns:
                raise ValueError(
                    f"Missing PUG dataframe column {head!r}."
                )

            mapping = getattr(
                dataset,
                "col_idx_to_name_val",
                {},
            ).get(head)

            if not isinstance(mapping, dict) or not mapping:
                raise ValueError(
                    f"Missing class-ID mapping for PUG factor {head!r}."
                )

            max_idx = max(mapping.keys())
            values = [
                mapping[i]
                for i in range(max_idx + 1)
            ]
            values_bank[head] = values

            caps = []

            if head == "world-name":
                for value in values:
                    caps.append(
                        f"A photo in a {str(value).lower()} environment"
                    )
            elif head == "character-name":
                for value in values:
                    caps.append(
                        f"A photo of a {str(value).lower()}"
                    )
            elif head == "character-scale":
                for value in values:
                    caps.append(
                        f"A photo of an object at scale {value}"
                    )
            elif head == "character-texture":
                for value in values:
                    if str(value) == "Default":
                        caps.append("A photo of an object")
                    else:
                        caps.append(
                            "A photo of an object textured with "
                            f"{str(value).lower()}"
                        )

            captions_bank[head] = caps

    all_img_embeds = []
    total_params = None
    printed_model_info = False

    if use_model:
        total_params = int(
            sum(p.numel() for p in model.parameters())
        )

    inference_ctx = (
        torch.inference_mode
        if hasattr(torch, "inference_mode")
        else torch.no_grad
    )

    with inference_ctx():
        for batch in tqdm(
            loader,
            total=len(loader),
            desc="Embedding",
            dynamic_ncols=True,
        ):
            if use_model:
                images = batch["image"].to(
                    device,
                    non_blocking=True,
                )

                img_feats = model.encode_image(images).float()

                if not printed_model_info:
                    emb_dim = (
                        int(img_feats.shape[-1])
                        if img_feats.ndim >= 2
                        else int(img_feats.numel())
                    )

                    msg = (
                        f"[model] backend={backend} "
                        f"name={model_name} "
                        f"emb_dim={emb_dim}"
                    )

                    if total_params is not None:
                        msg += f" params={total_params}"

                    print(msg)
                    printed_model_info = True

                all_img_embeds.append(
                    img_feats.detach().cpu().numpy()
                )

            elif use_cat_pixels:
                images = batch["image"]

                if isinstance(images, np.ndarray):
                    images_t = torch.from_numpy(images)
                else:
                    images_t = images

                if not isinstance(images_t, torch.Tensor):
                    raise RuntimeError(
                        "Unexpected image batch type for cat backend: "
                        f"{type(images)}"
                    )

                images_t = images_t.float().max(
                    dim=3,
                    keepdim=True,
                ).values

                flat = images_t.reshape(
                    images_t.shape[0],
                    -1,
                )

                if not printed_model_info:
                    emb_dim = int(flat.shape[-1])
                    print(
                        f"[model] backend={backend} "
                        f"name={model_name} emb_dim={emb_dim}"
                    )
                    printed_model_info = True

                all_img_embeds.append(flat.cpu().numpy())

            if is_pug:
                if "attrs" not in batch:
                    raise ValueError(
                        "PUG batches must contain an 'attrs' field."
                    )

                attrs = batch["attrs"]

                if isinstance(attrs, torch.Tensor):
                    attrs = attrs.detach().cpu().numpy()
                else:
                    attrs = np.asarray(attrs)

                if attrs.ndim != 2 or attrs.shape[1] != 5:
                    raise ValueError(
                        "Expected PUG batch attrs with shape (B, 5), "
                        f"got {attrs.shape}."
                    )

                if not np.issubdtype(attrs.dtype, np.integer):
                    raise ValueError(
                        "PUG attrs must contain integer class IDs."
                    )

                if np.any(attrs < 0):
                    raise ValueError(
                        "PUG attrs must contain nonnegative class IDs."
                    )

                pug_attrs_batches.append(
                    attrs.astype(np.int64, copy=False)
                )

            if "filename" in batch:
                filenames.extend(list(batch["filename"]))
            elif "index" in batch:
                idxs = (
                    batch["index"].cpu().numpy().tolist()
                    if hasattr(batch["index"], "cpu")
                    else list(batch["index"])
                )
                filenames.extend([
                    f"idx_{int(i)}"
                    for i in idxs
                ])

    pug_attrs = None

    if is_pug:
        if not pug_attrs_batches:
            raise ValueError(
                "No PUG attributes were collected from the DataLoader."
            )

        pug_attrs = np.concatenate(
            pug_attrs_batches,
            axis=0,
        )

        if len(pug_attrs) != len(dataset):
            raise ValueError(
                f"Collected {len(pug_attrs)} PUG attribute rows, "
                f"but dataset contains {len(dataset)} examples."
            )

        y_indices = {
            head: pug_attrs[:, i].astype(np.int64)
            for i, head in enumerate(PUG_PROBE_HEADS)
        }

        camera_yaw_values = np.unique(pug_attrs[:, 4])

        if len(camera_yaw_values) != 1:
            raise ValueError(
                "Expected camera-yaw to be constant after PUG "
                "filtering, but found class IDs "
                f"{camera_yaw_values.tolist()}."
            )

    if filenames and len(filenames) != len(dataset):
        raise ValueError(
            f"Collected {len(filenames)} filenames, "
            f"but dataset contains {len(dataset)} examples."
        )

    if all_img_embeds:
        embeddings = np.concatenate(all_img_embeds, axis=0)

        if len(embeddings) != len(dataset):
            raise ValueError(
                f"Generated {len(embeddings)} embeddings, "
                f"but dataset contains {len(dataset)} examples."
            )
    else:
        embeddings = None

    for head, labels in y_indices.items():
        if len(labels) != len(dataset):
            raise ValueError(
                f"Label array for {head!r} contains "
                f"{len(labels)} rows, expected {len(dataset)}."
            )

    # Dataset rows correspond exactly to DataLoader order because
    # shuffle=False. These indices are used to reconstruct raw images
    # during encoder fine-tuning.
    dataset_rows = np.arange(
        len(dataset),
        dtype=np.int64,
    )

    npz_kwargs = {
        "filenames": np.array(filenames, dtype=object),
        "dataset_rows": dataset_rows,
    }

    if embeddings is not None:
        npz_kwargs["image_embeds"] = embeddings

    for head in caption_types:
        if head in values_bank:
            npz_kwargs[f"values_{head}"] = np.array(
                values_bank[head],
                dtype=object,
            )

        if head in y_indices:
            npz_kwargs[f"y_{head}"] = y_indices[head]

    if pug_attrs is not None:
        npz_kwargs["attrs"] = pug_attrs

    if random_init:
        initialization_method = (
            "timm_native_random"
            if backend in {"dino", "timm"}
            else "custom_random"
        )
    elif str(used_pretrained_tag).startswith("timm_random"):
        initialization_method = "timm_native_random"
    elif use_model:
        initialization_method = "pretrained"
    else:
        initialization_method = "none"

    dataset_config = _dataset_metadata(
        dataset_label,
        dataset,
        caption_types,
    )

    meta = {
        "backend": backend,
        "model_name": model_name,
        "initialization": initialization_method,
        "random_init": bool(random_init),
        "random_seed": random_seed,
        "random_std": float(random_std),
        "random_std_applied": (
            bool(random_init)
            and backend in {"clip", "openclip"}
        ),
        "used_pretrained_tag": used_pretrained_tag,
        "model_signature": model_sig,
        "pretrained_requested": pretrained,
        "pretrained_used": (
            None if initialization_method in {
                "custom_random",
                "timm_native_random",
            }
            else pretrained
        ),
        "caption_types": caption_types,
        "num_samples": len(dataset),
        "image_embeds_normalized": False,
        "dataset": dataset_label,
        "dataset_config": dataset_config,
        "dataset_rows_saved": True,
        "path_pretrained_tag": path_pretrained_tag,
    }

    if is_pug:
        meta["pug_attribute_columns"] = PUG_ATTR_COLUMNS
        meta["pug_probe_heads"] = PUG_PROBE_HEADS
        meta["pug_camera_yaw_class_ids"] = (
            np.unique(pug_attrs[:, 4]).tolist()
        )

    npz_kwargs["meta_json"] = np.array(
        [json.dumps(meta)],
        dtype=object,
    )

    os.makedirs(
        os.path.dirname(output_file) or ".",
        exist_ok=True,
    )

    np.savez_compressed(output_file, **npz_kwargs)

    if save_pkl:
        pkl_path = (
            pkl_output_path
            or sibling_with_ext(output_file, ".pkl")
        )

        pkl_data = {
            "filenames": filenames,
            "dataset_rows": dataset_rows,
            "dataset_config": dataset_config,
            "meta": meta,
            "values": values_bank,
            "captions_bank": captions_bank,
            "y": y_indices,
        }

        if embeddings is not None:
            pkl_data["image_embeds"] = embeddings

        if pug_attrs is not None:
            pkl_data["attrs"] = pug_attrs

        os.makedirs(
            os.path.dirname(pkl_path) or ".",
            exist_ok=True,
        )

        with open(pkl_path, "wb") as f:
            pickle.dump(
                pkl_data,
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

    print(f"[saved] npz={output_file}")

    if save_pkl:
        print(f"[saved] pkl={pkl_path}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=str,
        choices=[
            "pug",
            "dsprites",
            "mpi3d",
            "clean_dsprites",
        ],
        default="clean_dsprites",
    )

    parser.add_argument(
        "--output-path",
        type=str,
        default="outputs/clip_models_laion",
    )

    parser.add_argument(
        "--backend",
        type=str,
        default="cat",
        choices=[
            "none",
            "clip",
            "openclip",
            "dino",
            "timm",
            "cat",
        ],
    )

    parser.add_argument(
        "--model-name",
        type=str,
        default="cat",
    )

    parser.add_argument(
        "--pretrained",
        type=str,
        default="laion400m_e32",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--random-init",
        action="store_true",
    )

    parser.add_argument(
        "--random-seed",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--random-std",
        type=float,
        default=0.02,
    )

    args = parser.parse_args()

    if str(args.backend).strip().lower() == "cat":
        if (
            not args.model_name
            or str(args.model_name).strip()
            in {"ViT-B-32", "ViT-B/32"}
        ):
            args.model_name = "cat"

    filter_conditions = dict(PUG_FILTER_CONDITIONS)
    exclude_conditions = dict(PUG_EXCLUDE_CONDITIONS)

    if args.dataset == "dsprites":
        if DSpritesDataset is None:
            raise ValueError(
                "Dataset 'dsprites' is unavailable because "
                "complinearity.datasets.dsprites_dataset is missing."
            )

        dataset = DSpritesDataset(
            npz_path=DSPRITES_NPZ_PATH,
            use_colors=True,
            num_colors=DSPRITES_NUM_COLORS,
            orientation_keep_deg=DSPRITES_ORIENTATION_KEEP_DEG,
            pos_keep_bins=DEFAULT_POS_KEEP_BINS,
            transform=None,
        )

    elif args.dataset == "clean_dsprites":
        dataset = CleanDSpritesDataset(
            npz_path=DSPRITES_CLEAN_NPZ_PATH,
            transform=None,
        )

    elif args.dataset == "mpi3d":
        dataset = MPI3DDataset(
            data_path=MPI3D_NPZ_PATH,
            transform=None,
            pos_keep_bins=DEFAULT_POS_KEEP_BINS,
        )

    else:
        dataset = RestrictedPUGDataset(
            csv_path=PUG_CSV_PATH,
            images_folder=PUG_IMAGES_FOLDER,
            filter_conditions=(
                filter_conditions if filter_conditions else None
            ),
            exclude_conditions=(
                exclude_conditions if exclude_conditions else None
            ),
            transform=None,
        )

    run_embeddings(
        dataset=dataset,
        output_path=args.output_path,
        backend=args.backend,
        model_name=args.model_name,
        pretrained=normalize_pretrained_input(
            args.pretrained,
            args.backend,
        ),
        device_str=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        random_init=bool(args.random_init),
        random_seed=args.random_seed,
        random_std=float(args.random_std),
    )


if __name__ == "__main__":
    main()
