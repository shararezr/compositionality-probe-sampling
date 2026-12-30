import os
from contextlib import nullcontext

import numpy as np
from PIL import Image
import torch

import torchvision.transforms as T


def prepare_image(image, preprocess):
    """Convert an image to RGB and apply the backend preprocessing."""

    if isinstance(image, np.ndarray):
        image = np.asarray(image)

        if image.size == 0:
            raise ValueError("Cannot preprocess an empty image array.")

        if image.ndim == 3 and image.shape[-1] == 1:
            image = image[..., 0]

        if image.ndim not in (2, 3):
            raise ValueError(
                "Image arrays must have shape (H, W), (H, W, 1), "
                "(H, W, 3), or (H, W, 4). "
                f"Received shape {image.shape}."
            )

        if image.ndim == 3 and image.shape[-1] not in (3, 4):
            raise ValueError(
                "Three-dimensional image arrays must have 3 or 4 "
                f"channels. Received shape {image.shape}."
            )

        image = image.astype(np.float32, copy=False)

        if not np.all(np.isfinite(image)):
            raise ValueError("Image arrays must contain only finite values.")

        if image.max() > 1.0:
            image = image / 255.0

        image = Image.fromarray(
            (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
        )

    elif not isinstance(image, Image.Image):
        raise TypeError(
            "image must be a NumPy array or a PIL Image. "
            f"Received {type(image).__name__}."
        )

    if not callable(preprocess):
        raise TypeError("preprocess must be callable.")

    return preprocess(image.convert("RGB"))


def randomly_reinitialize_clip_model(model, std=0.02, seed=None):
    """
    Reinitialize a CLIP-style model using a normal distribution.

    Matrix-valued parameters are sampled from N(0, std).
    Biases are zeroed, and LayerNorm affine parameters are reset
    to their conventional identity initialisation. Other one-dimensional
    parameters are left at their model-construction defaults, matching the
    paper's CLIP-style initialisation convention.

    If seed is supplied, the reinitialisation is reproducible and
    the caller's random-number state is restored afterwards.
    """

    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a torch.nn.Module.")

    if isinstance(std, bool) or not np.isscalar(std):
        raise ValueError("std must be a positive finite number.")

    std = float(std)

    if not np.isfinite(std) or std <= 0:
        raise ValueError("std must be a positive finite number.")

    if seed is not None:
        if isinstance(seed, bool) or not isinstance(
            seed, (int, np.integer)
        ):
            raise ValueError("seed must be an integer or None.")

        seed = int(seed)

    # Include CUDA devices holding model parameters so their RNG
    # states are also restored when a seed is supplied.
    cuda_devices = sorted({
        parameter.device.index
        if parameter.device.index is not None
        else torch.cuda.current_device()
        for parameter in model.parameters()
        if parameter.device.type == "cuda"
    })

    rng_context = (
        torch.random.fork_rng(devices=cuda_devices)
        if seed is not None
        else nullcontext()
    )

    with rng_context:
        if seed is not None:
            torch.manual_seed(seed)

        def reset_module(module):
            if isinstance(
                module,
                (torch.nn.Linear, torch.nn.Conv2d)
            ):
                module.reset_parameters()

                if getattr(module, "bias", None) is not None:
                    torch.nn.init.zeros_(module.bias)

            elif isinstance(module, torch.nn.Embedding):
                if getattr(module, "weight", None) is not None:
                    torch.nn.init.normal_(
                        module.weight,
                        mean=0.0,
                        std=std,
                    )

            elif isinstance(module, torch.nn.LayerNorm):
                if getattr(module, "elementwise_affine", False):
                    if getattr(module, "weight", None) is not None:
                        torch.nn.init.ones_(module.weight)

                    if getattr(module, "bias", None) is not None:
                        torch.nn.init.zeros_(module.bias)

        model.apply(reset_module)

        # Apply the project-wide matrix initialisation convention.
        # This also covers parameters not owned by Linear/Conv modules.
        for name, parameter in model.named_parameters(recurse=True):
            if name.endswith("bias"):
                torch.nn.init.zeros_(parameter)

            elif (
                "ln" in name.lower()
                and name.endswith("weight")
                and parameter.ndim == 1
            ):
                torch.nn.init.ones_(parameter)

            elif parameter.ndim >= 2:
                torch.nn.init.normal_(
                    parameter,
                    mean=0.0,
                    std=std,
                )


def _create_openclip_model(
    open_clip,
    model_name,
    pretrained,
    device,
    random_init,
    random_seed,
):
    """Create an OpenCLIP model, optionally seeding model construction."""

    def create():
        model, _, preprocess = (
            open_clip.create_model_and_transforms(
                model_name,
                pretrained=pretrained,
                device=device,
            )
        )
        return model, preprocess

    if random_init and random_seed is not None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(random_seed))
            return create()

    return create()


def _extract_checkpoint_state_dict(checkpoint):
    """Extract a state dictionary from common checkpoint formats."""

    if not isinstance(checkpoint, dict):
        raise ValueError(
            "The checkpoint must contain a state-dictionary mapping."
        )

    for key in ("state_dict", "model_state_dict", "model"):
        candidate = checkpoint.get(key)

        if isinstance(candidate, dict):
            checkpoint = candidate
            break

    if not checkpoint:
        raise ValueError("The checkpoint state dictionary is empty.")

    # Remove the common DataParallel prefix where present.
    cleaned = {}

    for key, value in checkpoint.items():
        if not isinstance(key, str):
            continue

        if key.startswith("module."):
            key = key[len("module."):]

        cleaned[key] = value

    if not cleaned:
        raise ValueError("No parameter entries were found in the checkpoint.")

    return cleaned


def _fallback_dino_pool(features):
    """Convert common timm feature outputs to one vector per image."""

    if isinstance(features, dict):
        tensor_values = [
            value for value in features.values()
            if isinstance(value, torch.Tensor)
        ]

        if not tensor_values:
            raise RuntimeError(
                "DINO forward_features returned a dictionary "
                "without tensor values."
            )

        features = tensor_values[0]

    if not isinstance(features, torch.Tensor):
        raise RuntimeError(
            "Unexpected DINO forward_features output type: "
            f"{type(features).__name__}."
        )

    if features.ndim == 2:
        # Already (batch, embedding_dim).
        return features

    if features.ndim == 3:
        # Token sequence: use the first token as the global token.
        return features[:, 0, :]

    if features.ndim == 4:
        # Feature map: spatially average the feature dimensions.
        return features.mean(dim=(-2, -1))

    raise RuntimeError(
        "Cannot convert DINO features to image embeddings. "
        f"Expected 2D, 3D, or 4D features; got shape {tuple(features.shape)}."
    )


def load_backend(
    backend,
    model_name,
    pretrained,
    device,
    random_init=False,
    random_seed=None,
    random_std=0.02,
):
    """
    Load a CLIP, OpenCLIP, DINO/timm, or pixel-input backend.

    Returns
    -------
    model, preprocess, used_pretrained_tag
    """

    backend = str(backend).strip().lower()

    if not isinstance(random_init, (bool, np.bool_)):
        raise ValueError("random_init must be a boolean.")

    random_init = bool(random_init)

    if isinstance(random_std, bool) or not np.isscalar(random_std):
        raise ValueError("random_std must be a positive finite number.")

    random_std = float(random_std)

    if not np.isfinite(random_std) or random_std <= 0:
        raise ValueError("random_std must be a positive finite number.")

    if random_seed is not None:
        if isinstance(random_seed, bool) or not isinstance(
            random_seed, (int, np.integer)
        ):
            raise ValueError("random_seed must be an integer or None.")

        random_seed = int(random_seed)

    if backend == "cat":
        return None, None, "pixels"

    if not model_name:
        raise ValueError(
            f"model_name must be supplied for backend '{backend}'."
        )

    # ---------------------------------------------------------
    # OpenAI CLIP
    # ---------------------------------------------------------

    if backend == "clip":
        import clip

        model, preprocess = clip.load(
            model_name,
            device=device,
            jit=False,
        )

        if random_init:
            randomly_reinitialize_clip_model(
                model,
                std=random_std,
                seed=random_seed,
            )

            used_tag = "openai_rand"

            if random_seed is not None:
                used_tag = f"openai_rand_s{random_seed}"

        else:
            used_tag = "openai"

        return model, preprocess, used_tag

    # ---------------------------------------------------------
    # OpenCLIP
    # ---------------------------------------------------------

    if backend == "openclip":
        import open_clip

        name_lc = str(model_name).lower()

        siglip_map = {
            "hf-hub:google/siglip-base-patch16-224":
                ("ViT-B-16-SigLIP", "webli"),

            "hf-hub:google/siglip-base-patch16-256":
                ("ViT-B-16-SigLIP-256", "webli"),

            "hf-hub:google/siglip-large-patch16-256":
                ("ViT-L-16-SigLIP-256", "webli"),

            "hf-hub:google/siglip2-base-patch16-224":
                ("ViT-B-16-SigLIP2", "webli"),

            "hf-hub:google/siglip2-base-patch16-256":
                ("ViT-B-16-SigLIP2-256", "webli"),

            "hf-hub:google/siglip2-large-patch16-256":
                ("ViT-L-16-SigLIP2-256", "webli"),

            "hf-hub:google/siglip2-large-patch16-384":
                ("ViT-L-16-SigLIP2-384", "webli"),

            "hf-hub:google/siglip2-so400m-patch16-256":
                ("ViT-SO400M-16-SigLIP2-256", "webli"),
        }

        resolved_model = None
        resolved_pretrained = None

        for key, (model_id, pretrained_id) in siglip_map.items():
            if name_lc.startswith(key):
                resolved_model = model_id
                resolved_pretrained = pretrained_id
                break

        if resolved_model is None:
            # Standard OpenCLIP model.
            pretrained_tag = pretrained or "laion2b_s32b_b79k"

            oc_pretrained = None if random_init else pretrained_tag

            model, preprocess = _create_openclip_model(
                open_clip=open_clip,
                model_name=model_name,
                pretrained=oc_pretrained,
                device=device,
                random_init=random_init,
                random_seed=random_seed,
            )

            if random_init:
                randomly_reinitialize_clip_model(
                    model,
                    std=random_std,
                    seed=random_seed,
                )

                used_tag = f"{pretrained_tag}_rand"

                if random_seed is not None:
                    used_tag = f"{pretrained_tag}_rand_s{random_seed}"

            else:
                used_tag = pretrained_tag

        else:
            # SigLIP / SigLIP2 model.
            oc_pretrained = (
                None if random_init else resolved_pretrained
            )

            model, preprocess = _create_openclip_model(
                open_clip=open_clip,
                model_name=resolved_model,
                pretrained=oc_pretrained,
                device=device,
                random_init=random_init,
                random_seed=random_seed,
            )

            if random_init:
                randomly_reinitialize_clip_model(
                    model,
                    std=random_std,
                    seed=random_seed,
                )

                used_tag = f"{resolved_pretrained}_rand"

                if random_seed is not None:
                    used_tag = (
                        f"{resolved_pretrained}_rand_s{random_seed}"
                    )

            else:
                used_tag = resolved_pretrained

        return model, preprocess, used_tag

    # ---------------------------------------------------------
    # DINO / timm
    # ---------------------------------------------------------

    if backend in {"dino", "timm"}:
        import timm
        from timm.data import (
            create_transform,
            resolve_model_data_config,
        )

        class DINOVisualWrapper(torch.nn.Module):

            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def encode_image(self, x):
                features = self.inner.forward_features(x)

                head = getattr(self.inner, "forward_head", None)

                if callable(head):
                    try:
                        embedding = head(
                            features,
                            pre_logits=True,
                        )
                    except (TypeError, NotImplementedError):
                        embedding = _fallback_dino_pool(features)
                else:
                    embedding = _fallback_dino_pool(features)

                if isinstance(embedding, (tuple, list)):
                    if not embedding:
                        raise RuntimeError(
                            "DINO forward_head returned an empty sequence."
                        )
                    embedding = embedding[0]

                if not isinstance(embedding, torch.Tensor):
                    raise RuntimeError(
                        "DINO image encoder did not return a tensor."
                    )

                if embedding.ndim == 1:
                    embedding = embedding.unsqueeze(0)

                if embedding.ndim != 2:
                    raise RuntimeError(
                        "DINO image embeddings must have shape "
                        "(batch, embedding_dim). "
                        f"Received {tuple(embedding.shape)}."
                    )

                return embedding

            def forward(self, x):
                return self.encode_image(x)

        # Random initialisation takes precedence over pretrained settings.
        if random_init:
            if random_seed is not None:
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(random_seed)

                    model = timm.create_model(
                        model_name,
                        pretrained=False,
                    )
            else:
                model = timm.create_model(
                    model_name,
                    pretrained=False,
                )

            used_tag = "timm_native_random"

            if random_seed is not None:
                used_tag = f"timm_native_random_s{random_seed}"

        else:
            used_tag = "timm_default"
            load_pretrained = True
            pretrained_cfg = None
            state_dict_path = None

            if pretrained is not None:
                lowered = str(pretrained).strip().lower()

                if os.path.isfile(str(pretrained)):
                    state_dict_path = str(pretrained)
                    load_pretrained = False
                    used_tag = (
                        f"state_dict:{os.path.basename(state_dict_path)}"
                    )

                elif lowered in {
                    "false", "0", "no", "off", "none", "random"
                }:
                    load_pretrained = False
                    used_tag = "timm_native_init"

                elif lowered in {
                    "default", "true", "timm", "laion400m_e32"
                }:
                    pass

                else:
                    pretrained_cfg = pretrained
                    used_tag = str(pretrained)

            model = timm.create_model(
                model_name,
                pretrained=load_pretrained,
                pretrained_cfg=pretrained_cfg,
            )

            if state_dict_path is not None:
                checkpoint = torch.load(
                    state_dict_path,
                    map_location="cpu",
                )

                state_dict = _extract_checkpoint_state_dict(checkpoint)

                incompatible = model.load_state_dict(
                    state_dict,
                    strict=False,
                )

                if len(state_dict) == len(incompatible.unexpected_keys):
                    raise RuntimeError(
                        "None of the checkpoint parameters matched "
                        f"the model '{model_name}'."
                    )

                used_tag += "+loaded"

        model.to(device)
        model.eval()

        preprocess_cfg = resolve_model_data_config(model)
        preprocess = create_transform(**preprocess_cfg)

        wrapped = DINOVisualWrapper(model).to(device)
        wrapped.eval()

        return wrapped, preprocess, used_tag

    raise ValueError(
        f"Unknown backend '{backend}'. "
        "Expected one of: 'cat', 'clip', 'openclip', 'dino', or 'timm'."
    )


def model_signature(backend, model_name, pretrained_tag):
    """Build a stable signature describing a model configuration."""

    pt = pretrained_tag or "openai"
    return f"{backend}:{model_name}:{pt}"


def sanitize_filename_component(value):
    """Convert a value to a filesystem-friendly filename component."""

    value = str(value)

    value = value.replace("/", "-").replace("\\", "-")
    value = value.replace(os.sep, "-")

    if os.altsep:
        value = value.replace(os.altsep, "-")

    value = value.replace(" ", "_")

    return value


def build_output_path(
    output_path,
    backend,
    model_name,
    pretrained_tag=None,
    dataset_label="pug",
):
    """Build an embedding output path."""

    output_path = str(output_path or "")

    if output_path.lower().endswith(".npz"):
        out_dir = os.path.dirname(output_path)

        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        return output_path

    base_dir_root = output_path if output_path else "."
    base_dir = os.path.join(base_dir_root, str(dataset_label))

    os.makedirs(base_dir, exist_ok=True)

    pt = pretrained_tag or "openai"

    filename = (
        f"{sanitize_filename_component(dataset_label)}_embeddings_"
        f"{sanitize_filename_component(backend)}_"
        f"{sanitize_filename_component(model_name)}_"
        f"{sanitize_filename_component(pt)}.npz"
    )

    return os.path.join(base_dir, filename)


def sibling_with_ext(path_like, new_ext):
    """Return a sibling path with a different extension."""

    base, _ = os.path.splitext(path_like)
    return base + new_ext


def normalize_pretrained_input(pretrained, backend):
    """
    Normalize CLI/config pretrained values for the selected backend.

    For timm/DINO, an explicit false-like value is retained as 'false'
    so load_backend can request native model initialisation.

    For CLIP/OpenCLIP, their model-loading APIs use None for their
    default pretrained configuration.
    """

    backend = str(backend).strip().lower()

    if backend == "cat":
        return None

    if pretrained is None:
        return None

    lowered = str(pretrained).strip().lower()

    if lowered in {"true", "1", "yes", "on"}:
        return None

    if lowered in {"false", "0", "no", "off"}:
        if backend in {"dino", "timm"}:
            return "false"

        return None

    return pretrained