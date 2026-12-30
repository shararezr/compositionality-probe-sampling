
import numpy as np


# ============================================================
# Label validation and unique combinations  Best one
# ============================================================



def _validate_labels(head_to_y):
    """Validate labels and return factor names and a 2D label matrix."""
    if not isinstance(head_to_y, dict) or not head_to_y:
        raise ValueError("head_to_y must be a nonempty dictionary.")

    heads = list(head_to_y.keys())
    arrays = []
    expected_length = None

    for head in heads:
        values = np.asarray(head_to_y[head])

        if values.ndim != 1:
            raise ValueError(
                f"Labels for factor '{head}' must be one-dimensional."
            )

        if not np.issubdtype(values.dtype, np.integer):
            raise ValueError(
                f"Labels for factor '{head}' must contain integer class IDs."
            )

        if values.size == 0:
            raise ValueError(
                f"Labels for factor '{head}' cannot be empty."
            )

        if expected_length is None:
            expected_length = len(values)
        elif len(values) != expected_length:
            raise ValueError(
                "All factors must have the same number of labels."
            )

        arrays.append(values.astype(np.int64, copy=False))

    return heads, np.column_stack(arrays)


def _validate_fraction(value, name):
    """Validate a split fraction in the range [0, 1]."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a number.")

    value = float(value)

    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in the range [0, 1].")

    return value


def _validate_class_id(class_id, available_classes, factor):
    """Validate a class ID against the observed classes of a factor."""
    if isinstance(class_id, (bool, np.bool_)) or not isinstance(
        class_id, (int, np.integer)
    ):
        raise ValueError(
            f"Class ID for factor '{factor}' must be an integer."
        )

    class_id = int(class_id)

    if class_id not in available_classes:
        raise ValueError(
            f"Class ID {class_id} does not occur in factor '{factor}'. "
            f"Available classes: {sorted(available_classes)}"
        )

    return class_id


def get_combinations(head_to_y):
    """Return unique factor combinations, inverse indices and factor names."""
    heads, labels = _validate_labels(head_to_y)

    combos, inverse = np.unique(
        labels,
        axis=0,
        return_inverse=True,
    )

    return combos, inverse, heads


# ============================================================
# General input validation
# ============================================================

def _validate_combination_ids(
    ids,
    n_combinations,
    name,
    allow_empty=False,
):
    """Validate a one-dimensional array of global combination IDs."""
    raw_ids = np.asarray(ids)

    if raw_ids.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")

    if not np.issubdtype(raw_ids.dtype, np.integer):
        raise ValueError(f"{name} must contain integer IDs.")

    ids = raw_ids.astype(int, copy=False)

    if not allow_empty and ids.size == 0:
        raise ValueError(f"{name} cannot be empty.")

    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"{name} must contain unique IDs.")

    if np.any(ids < 0) or np.any(ids >= n_combinations):
        raise ValueError(
            f"{name} contains invalid combination indices."
        )

    return ids


def _validate_n_train(n_train, candidate_count):
    """Validate the requested number of training combinations."""
    if isinstance(n_train, (bool, np.bool_)) or not isinstance(
        n_train, (int, np.integer)
    ):
        raise ValueError("n_train must be a positive integer.")

    n_train = int(n_train)

    if n_train < 1 or n_train > candidate_count:
        raise ValueError(
            f"n_train must be between 1 and {candidate_count}."
        )

    return n_train


# ============================================================
# Factor-value coverage
# ============================================================

def _required_factor_values(combos, target_ids):
    """Return factor values that a structured training set must cover."""
    return {
        (dim, int(value))
        for dim in range(combos.shape[1])
        for value in np.unique(combos[target_ids, dim])
    }


def _coverage_report_for_ids(
    combos,
    selected_ids,
    target_ids,
    heads,
):
    """Report coverage of factor values present in the target combinations."""
    report = {}

    for dim, head in enumerate(heads):
        required = sorted(
            map(int, np.unique(combos[target_ids, dim]))
        )

        covered = sorted(
            map(int, np.unique(combos[selected_ids, dim]))
        )

        report[head] = {
            "required_by_full_dataset": required,
            "covered_by_training": covered,
            "complete": set(required).issubset(covered),
        }

    return report


# ============================================================
# Uniform random selection
# ============================================================

def _select_random_exact_size(candidate_ids, n_train, rng):
    """Uniformly sample unique candidates without replacement."""
    candidate_ids = np.asarray(candidate_ids)

    if candidate_ids.ndim != 1 or candidate_ids.size == 0:
        raise ValueError("The eligible candidate pool is empty.")

    if not np.issubdtype(candidate_ids.dtype, np.integer):
        raise ValueError("Candidate IDs must be integers.")

    candidate_ids = candidate_ids.astype(int, copy=False)

    if len(np.unique(candidate_ids)) != len(candidate_ids):
        raise ValueError("Candidate IDs must be unique.")

    n_train = _validate_n_train(
        n_train,
        len(candidate_ids),
    )

    return rng.choice(
        candidate_ids,
        size=n_train,
        replace=False,
    )


# ============================================================
# Orthogonal eligibility: one-factor-at-a-time, multiple references
# ============================================================

def _resolve_orthogonal_reference(reference_config, combos, heads):
    """Resolve and validate one reference dictionary or vector."""
    if isinstance(reference_config, dict):
        unknown = set(reference_config) - set(heads)

        if unknown:
            raise ValueError(
                "Unknown factors in orthogonal reference: "
                f"{sorted(unknown)}"
            )

        # Unspecified factors inherit their values from combos[0].
        reference = combos[0].copy()

        for dim, head in enumerate(heads):
            if head in reference_config:
                available = set(
                    map(int, np.unique(combos[:, dim]))
                )

                reference[dim] = _validate_class_id(
                    reference_config[head],
                    available,
                    head,
                )

    else:
        reference_array = np.asarray(reference_config)

        if reference_array.shape != (len(heads),):
            raise ValueError(
                "Each orthogonal reference vector must contain "
                "one class ID per factor."
            )

        reference = np.asarray([
            _validate_class_id(
                value,
                set(map(int, np.unique(combos[:, dim]))),
                heads[dim],
            )
            for dim, value in enumerate(reference_array)
        ], dtype=np.int64)

    if not np.any(np.all(combos == reference, axis=1)):
        reference_by_factor = {
            head: int(value)
            for head, value in zip(heads, reference)
        }

        raise ValueError(
            "An orthogonal reference combination does not exist "
            f"in the dataset: {reference_by_factor}"
        )

    return reference


def _orthogonal_eligible(combos, heads, config):
    """Construct the union of OFAT eligible pools around reference points."""
    has_single = "reference" in config
    has_multiple = "references" in config

    if has_single and has_multiple:
        raise ValueError(
            "Specify either 'reference' or 'references', not both."
        )

    if has_multiple:
        references_config = config["references"]

        if not isinstance(
            references_config,
            (list, tuple, np.ndarray),
        ):
            raise ValueError(
                "'references' must be a nonempty list of references."
            )

        if len(references_config) == 0:
            raise ValueError(
                "'references' must contain at least one reference."
            )

        if isinstance(references_config, np.ndarray):
            if references_config.ndim == 1:
                reference_specs = [references_config]
            elif references_config.ndim == 2:
                reference_specs = list(references_config)
            else:
                raise ValueError(
                    "'references' NumPy array must be one- or "
                    "two-dimensional."
                )
        else:
            reference_specs = list(references_config)

    elif has_single:
        reference_specs = [config["reference"]]

    else:
        reference_specs = [None]

    references = []

    for reference_config in reference_specs:
        if reference_config is None:
            # Default reference is the lexicographically first
            # observed combination returned by np.unique.
            reference = combos[0].copy()
        else:
            reference = _resolve_orthogonal_reference(
                reference_config,
                combos,
                heads,
            )

        if not np.any(np.all(combos == reference, axis=1)):
            raise ValueError(
                "The orthogonal reference combination does not exist."
            )

        references.append(reference)

    reference_tuples = [
        tuple(map(int, ref))
        for ref in references
    ]

    if len(set(reference_tuples)) != len(reference_tuples):
        raise ValueError(
            "The orthogonal references contain duplicate combinations."
        )

    eligible_ids = set()

    for reference in references:
        for varying_dim in range(len(heads)):
            mask = np.ones(len(combos), dtype=bool)

            for fixed_dim in range(len(heads)):
                if fixed_dim == varying_dim:
                    continue

                mask &= (
                    combos[:, fixed_dim] == reference[fixed_dim]
                )

            eligible_ids.update(
                np.flatnonzero(mask).tolist()
            )

    eligible = np.asarray(
        sorted(eligible_ids),
        dtype=int,
    )

    references_by_factor = [
        {
            head: int(value)
            for head, value in zip(heads, reference)
        }
        for reference in references
    ]

    details = {
        "reference": references[0].copy(),
        "reference_by_factor": references_by_factor[0].copy(),
        "references": [
            reference.copy()
            for reference in references
        ],
        "references_by_factor": references_by_factor,
        "n_references": len(references),
        "eligible_combinations": eligible.copy(),
        "n_eligible": len(eligible),
        "policy": "one_factor_at_a_time",
        "default_reference_policy": (
            "lexicographically_first_observed_combination"
        ),
    }

    return eligible, details


# ============================================================
# Find one covering subset for a structured candidate pool
# ============================================================

def _find_factor_value_cover(
    combos,
    candidate_ids,
    rng,
    target_ids,
    heads,
    n_attempts=1024,
):
    """Find one valid factor-value-covering subset.

    Returns global combination IDs. This exact subset is reused later
    when selecting the training set, avoiding independent greedy searches.

    The randomized greedy procedure finds a valid cover, but does not
    guarantee that the cover is mathematically minimal.
    """
    candidate_ids = _validate_combination_ids(
        candidate_ids,
        len(combos),
        "candidate_ids",
    )

    target_ids = _validate_combination_ids(
        target_ids,
        len(combos),
        "target_ids",
    )

    if isinstance(n_attempts, (bool, np.bool_)) or not isinstance(
        n_attempts, (int, np.integer)
    ):
        raise ValueError("n_attempts must be a positive integer.")

    n_attempts = int(n_attempts)

    if n_attempts < 1:
        raise ValueError("n_attempts must be a positive integer.")

    targets = sorted(
        _required_factor_values(combos, target_ids)
    )

    target_index = {
        target: i
        for i, target in enumerate(targets)
    }

    row_targets = [
        {
            target_index[(dim, int(value))]
            for dim, value in enumerate(combos[cid])
            if (dim, int(value)) in target_index
        }
        for cid in candidate_ids
    ]

    possible = set().union(*row_targets) if row_targets else set()
    missing = set(range(len(targets))) - possible

    if missing:
        missing_by_factor = {}

        for idx in missing:
            dim, value = targets[idx]
            missing_by_factor.setdefault(
                heads[dim], []
            ).append(value)

        raise ValueError(
            "Structured candidate pool cannot cover all full-dataset "
            f"factor values: {missing_by_factor}"
        )

    best = None

    for _ in range(n_attempts):
        uncovered = set(range(len(targets)))
        remaining = set(range(len(candidate_ids)))
        chosen = []

        while uncovered:
            gains = {
                i: len(uncovered.intersection(row_targets[i]))
                for i in remaining
            }

            max_gain = max(gains.values(), default=0)

            if max_gain == 0:
                break

            tied = [
                i for i, gain in gains.items()
                if gain == max_gain
            ]

            pick = int(rng.choice(tied))
            chosen.append(pick)
            remaining.remove(pick)
            uncovered.difference_update(row_targets[pick])

        if not uncovered and (
            best is None or len(chosen) < len(best)
        ):
            best = chosen

    if best is None:
        raise ValueError(
            "Could not construct a complete factor-value cover "
            "from the structured candidate pool."
        )

    return candidate_ids[np.asarray(best, dtype=int)]


# ============================================================
# Select an exact-size structured training set using a found cover
# ============================================================

def _select_exact_size_covering_targets(
    combos,
    candidate_ids,
    n_train,
    rng,
    target_ids,
    heads,
    n_attempts=256,
    required_cover_ids=None,
):
    """Select exactly n_train candidates covering all required factor values.

    If required_cover_ids is provided, that previously found covering
    subset is reused instead of running another randomized greedy search.
    """
    candidate_ids = _validate_combination_ids(
        candidate_ids,
        len(combos),
        "candidate_ids",
    )

    target_ids = _validate_combination_ids(
        target_ids,
        len(combos),
        "target_ids",
    )

    n_train = _validate_n_train(
        n_train,
        len(candidate_ids),
    )

    targets = _required_factor_values(combos, target_ids)
    target_list = sorted(targets)

    target_index = {
        target: i
        for i, target in enumerate(target_list)
    }

    row_targets = []

    for cid in candidate_ids:
        row_targets.append([
            target_index[(dim, int(value))]
            for dim, value in enumerate(combos[cid])
            if (dim, int(value)) in target_index
        ])

    possible = set()

    for row in row_targets:
        possible.update(row)

    missing_indices = set(range(len(target_list))) - possible

    if missing_indices:
        missing = {}

        for idx in missing_indices:
            dim, value = target_list[idx]
            missing.setdefault(heads[dim], []).append(value)

        raise ValueError(
            "This structured candidate pool cannot cover all factor "
            f"values observed in the full dataset. Missing values: {missing}"
        )

    candidate_lookup = {
        int(cid): local_id
        for local_id, cid in enumerate(candidate_ids)
    }

    # --------------------------------------------------------
    # Reuse an already discovered covering subset.
    # --------------------------------------------------------

    if required_cover_ids is not None:
        required_cover_ids = _validate_combination_ids(
            required_cover_ids,
            len(combos),
            "required_cover_ids",
        )

        if not all(
            int(cid) in candidate_lookup
            for cid in required_cover_ids
        ):
            raise ValueError(
                "The supplied covering subset contains IDs outside "
                "the eligible candidate pool."
            )

        best = [
            candidate_lookup[int(cid)]
            for cid in required_cover_ids
        ]

        covered = set()

        for local_id in best:
            covered.update(row_targets[local_id])

        if covered != set(range(len(target_list))):
            raise ValueError(
                "The supplied covering subset does not cover all "
                "required factor values observed in the full dataset."
            )

    # --------------------------------------------------------
    # Otherwise, find a cover using randomized greedy search.
    # This branch is retained for standalone use of this helper.
    # --------------------------------------------------------

    else:
        if isinstance(n_attempts, (bool, np.bool_)) or not isinstance(
            n_attempts, (int, np.integer)
        ):
            raise ValueError("n_attempts must be a positive integer.")

        n_attempts = int(n_attempts)

        if n_attempts < 1:
            raise ValueError("n_attempts must be a positive integer.")

        best = None

        for _ in range(n_attempts):
            uncovered = set(range(len(target_list)))
            remaining = set(range(len(candidate_ids)))
            chosen = []

            while uncovered:
                gains = {
                    i: len(uncovered.intersection(row_targets[i]))
                    for i in remaining
                }

                max_gain = max(gains.values(), default=0)

                if max_gain == 0:
                    break

                tied = [
                    i for i, gain in gains.items()
                    if gain == max_gain
                ]

                pick = int(rng.choice(tied))
                chosen.append(pick)
                remaining.remove(pick)
                uncovered.difference_update(row_targets[pick])

            if not uncovered and (
                best is None or len(chosen) < len(best)
            ):
                best = chosen

                if len(best) <= n_train:
                    break

        if best is None:
            raise ValueError(
                "Could not find a complete factor-value cover."
            )

    if len(best) > n_train:
        raise ValueError(
            f"Could not cover all full-dataset factor values with "
            f"n_train={n_train}; the supplied or discovered cover "
            f"uses {len(best)} combinations."
        )

    # --------------------------------------------------------
    # Fill the remaining training slots without replacement.
    # --------------------------------------------------------

    chosen_set = set(best)

    extras = np.asarray(
        [
            i for i in range(len(candidate_ids))
            if i not in chosen_set
        ],
        dtype=int,
    )

    n_extra = n_train - len(best)

    if n_extra:
        extra_ids = rng.choice(
            extras,
            size=n_extra,
            replace=False,
        )

        best.extend(extra_ids.tolist())

    selected = rng.permutation(
        candidate_ids[np.asarray(best, dtype=int)]
    )

    coverage = _coverage_report_for_ids(
        combos,
        selected,
        target_ids,
        heads,
    )

    return selected.astype(int), coverage


# ============================================================
# Multiple-reference diagonal eligibility
# ============================================================

def _diagonal_eligible_multiple_references(
    combos,
    heads,
    config,
    rng,
):
    """Generate progressive diagonal trajectories from observed references.

    Each factor progresses through its sorted observed levels from its
    reference value. Once a factor has exhausted its levels, its value is
    randomly sampled from all observed levels for that factor while the
    other factors continue progressing.

    Consequently, trajectories are progressive in rank, but are not
    necessarily monotonic in every factor after that factor is exhausted.
    """
    n_trajectories = config.get("n_trajectories", 2000)

    if (
        isinstance(n_trajectories, (bool, np.bool_))
        or not isinstance(n_trajectories, (int, np.integer))
        or int(n_trajectories) < 1
    ):
        raise ValueError(
            "diagonal.n_trajectories must be a positive integer."
        )

    n_trajectories = int(n_trajectories)

    levels = [
        np.unique(combos[:, dim])
        for dim in range(combos.shape[1])
    ]

    if "reference" in config and "references" in config:
        raise ValueError(
            "Specify either diagonal 'reference' or 'references', not both."
        )

    if "references" in config:
        refs_config = config["references"]

        if (
            not isinstance(refs_config, (list, tuple, np.ndarray))
            or len(refs_config) == 0
        ):
            raise ValueError(
                "diagonal.references must be a nonempty list of references."
            )

        if isinstance(refs_config, np.ndarray):
            if refs_config.ndim == 2:
                refs_config = list(refs_config)
            elif refs_config.ndim == 1:
                refs_config = [refs_config]
            else:
                raise ValueError(
                    "diagonal.references NumPy array must be "
                    "one- or two-dimensional."
                )
        else:
            refs_config = list(refs_config)

    else:
        refs_config = [config.get("reference", None)]

    references = []

    for spec in refs_config:
        if spec is None:
            ref = np.asarray(
                [v[0] for v in levels],
                dtype=np.int64,
            )

            if not np.any(np.all(combos == ref, axis=1)):
                raise ValueError(
                    "Default all-minimum diagonal reference is not observed; "
                    "provide diagonal.reference or diagonal.references."
                )

        else:
            ref = _resolve_orthogonal_reference(
                spec,
                combos,
                heads,
            )

        references.append(ref)

    ref_tuples = [
        tuple(map(int, r))
        for r in references
    ]

    if len(set(ref_tuples)) != len(ref_tuples):
        raise ValueError(
            "diagonal.references contains duplicate combinations."
        )

    lookup = {
        tuple(map(int, row)): i
        for i, row in enumerate(combos)
    }

    eligible = set()

    for ref in references:
        start_indices = [
            int(np.searchsorted(levels[d], ref[d]))
            for d in range(len(heads))
        ]

        n_steps = max(
            len(levels[d]) - start_indices[d]
            for d in range(len(heads))
        )

        for _ in range(n_trajectories):
            for step in range(n_steps):
                row = []

                for dim, factor_levels in enumerate(levels):
                    position = start_indices[dim] + step

                    if position < len(factor_levels):
                        value = factor_levels[position]
                    else:
                        value = rng.choice(factor_levels)

                    row.append(int(value))

                cid = lookup.get(tuple(row))

                if cid is not None:
                    eligible.add(cid)

    eligible_ids = np.asarray(
        sorted(eligible),
        dtype=int,
    )

    if eligible_ids.size == 0:
        raise ValueError(
            "Diagonal trajectories generated no observed combinations."
        )

    normalized = np.zeros(
        combos.shape,
        dtype=float,
    )

    for dim, factor_levels in enumerate(levels):
        if len(factor_levels) > 1:
            normalized[:, dim] = (
                np.searchsorted(factor_levels, combos[:, dim])
                / (len(factor_levels) - 1)
            )

    diagonal_position = normalized.mean(axis=1)

    distances = np.linalg.norm(
        normalized - diagonal_position[:, None],
        axis=1,
    )

    refs_by_factor = [
        dict(zip(heads, map(int, ref)))
        for ref in references
    ]

    details = {
        "reference": references[0].copy(),
        "reference_by_factor": refs_by_factor[0],
        "references": [
            r.copy()
            for r in references
        ],
        "references_by_factor": refs_by_factor,
        "n_references": len(references),
        "n_trajectories_per_reference": n_trajectories,
        "eligible_combinations": eligible_ids.copy(),
        "n_eligible": len(eligible_ids),
        "normalized_combinations": normalized,
        "diagonal_position": diagonal_position,
        "distances": distances,
        "progression": "sorted_observed_levels_from_each_reference",
        "post_exhaustion_policy": (
            "random_choice_from_all_observed_levels_for_exhausted_factors"
        ),
        "post_exhaustion_can_move_backward": True,
    }

    return eligible_ids, details


# ============================================================
# Main split-generation function
# ============================================================

def make_sampling_splits(
    head_to_y,
    configs,
    seed,
    validation_fraction=0.1,
    test_fraction=0.2,
    return_details=False,
):
    """Create shared, pre-reserved validation/test splits and three train sets.

    Validation and test combinations are sampled first from all observed
    unique combinations. They are then frozen before any training set is
    selected.

    Orthogonal and diagonal training must cover every factor value observed
    in the full dataset. Random training is sampled uniformly from all
    remaining observed combinations and has no forced coverage requirement.

    Orthogonal and diagonal candidate pools are their respective structured
    designs intersected with the remaining (non-evaluation) combinations.
    Random candidates are all remaining observed combinations.

    All strategies receive the same number of unique training combinations.
    Because individual combinations can contain different numbers of
    examples, this does not necessarily produce equal numbers of examples
    in the three training splits.
    """
    required = {"orthogonal", "diagonal", "random"}

    if not isinstance(configs, dict) or set(configs) != required:
        raise ValueError(
            f"configs must contain exactly {sorted(required)}."
        )

    for name, cfg in configs.items():
        if not isinstance(cfg, dict):
            raise ValueError(
                f"The '{name}' configuration must be a dictionary."
            )

    allowed = {
        "orthogonal": {"reference", "references"},
        "diagonal": {"reference", "references", "n_trajectories"},
        "random": set(),
    }

    for name, cfg in configs.items():
        unknown = set(cfg) - allowed[name]

        if unknown:
            raise ValueError(
                f"Unknown {name} configuration keys: {sorted(unknown)}"
            )

    if (
        "reference" in configs["orthogonal"]
        and "references" in configs["orthogonal"]
    ):
        raise ValueError(
            "Specify either orthogonal.reference or "
            "orthogonal.references, not both."
        )

    if (
        "reference" in configs["diagonal"]
        and "references" in configs["diagonal"]
    ):
        raise ValueError(
            "Specify either diagonal.reference or "
            "diagonal.references, not both."
        )

    if not isinstance(return_details, (bool, np.bool_)):
        raise ValueError("return_details must be a boolean.")

    validation_fraction = _validate_fraction(
        validation_fraction,
        "validation_fraction",
    )

    test_fraction = _validate_fraction(
        test_fraction,
        "test_fraction",
    )

    if validation_fraction + test_fraction > 1.0 + 1e-12:
        raise ValueError(
            "validation_fraction + test_fraction cannot exceed 1."
        )

    rng = np.random.default_rng(seed)

    combos, inverse, heads = get_combinations(head_to_y)
    n_combinations = len(combos)

    # --------------------------------------------------------
    # 1. Reserve validation and test from all combinations.
    #
    # Evaluation is performed at the unique-combination level,
    # not by independently sampling original examples.
    # --------------------------------------------------------

    shuffled = rng.permutation(n_combinations)

    n_validation = int(
        round(n_combinations * validation_fraction)
    )

    n_test = int(
        round(n_combinations * test_fraction)
    )

    if validation_fraction > 0:
        n_validation = max(1, n_validation)

    if test_fraction > 0:
        n_test = max(1, n_test)

    if n_validation + n_test >= n_combinations:
        raise ValueError(
            "Validation/test fractions leave no combinations for training. "
            f"Got {n_validation} validation + {n_test} test "
            f"from {n_combinations}."
        )

    validation_ids = shuffled[:n_validation]

    test_ids = shuffled[
        n_validation:n_validation + n_test
    ]

    evaluation_ids = np.concatenate([
        validation_ids,
        test_ids,
    ])

    remaining_ids = np.setdiff1d(
        np.arange(n_combinations),
        evaluation_ids,
        assume_unique=False,
    )

    # --------------------------------------------------------
    # 2. Construct structured candidate pools.
    # --------------------------------------------------------

    orth_all, orth_details = _orthogonal_eligible(
        combos,
        heads,
        configs["orthogonal"],
    )

    diag_all, diag_details = _diagonal_eligible_multiple_references(
        combos,
        heads,
        configs["diagonal"],
        rng,
    )

    orth_eligible = np.intersect1d(
        orth_all,
        remaining_ids,
        assume_unique=True,
    )

    diag_eligible = np.intersect1d(
        diag_all,
        remaining_ids,
        assume_unique=True,
    )

    random_eligible = remaining_ids.copy()

    pools = {
        "orthogonal": orth_eligible,
        "diagonal": diag_eligible,
        "random": random_eligible,
    }

    pool_sizes = {
        name: len(ids)
        for name, ids in pools.items()
    }

    if any(size == 0 for size in pool_sizes.values()):
        raise ValueError(
            f"At least one training candidate pool is empty: {pool_sizes}"
        )

    # --------------------------------------------------------
    # 3. Find one valid covering subset per structured strategy.
    #
    # Coverage targets are all factor values observed in the
    # full dataset, including values in validation and test.
    #
    # The exact subsets found here are reused during final
    # training selection.
    # --------------------------------------------------------

    coverage_target_ids = np.arange(
        n_combinations,
        dtype=int,
    )

    coverage_seed_values = rng.integers(
        0,
        np.iinfo(np.int64).max,
        size=2,
        dtype=np.int64,
    )

    covering_subsets = {
        name: _find_factor_value_cover(
            combos,
            pools[name],
            np.random.default_rng(int(coverage_seed)),
            coverage_target_ids,
            heads,
        )
        for name, coverage_seed in zip(
            ("orthogonal", "diagonal"),
            coverage_seed_values,
        )
    }

    # These are the sizes of the covers found by the randomized
    # greedy search. They are not guaranteed mathematical minima.
    found_cover_sizes = {
        name: len(ids)
        for name, ids in covering_subsets.items()
    }

    common_n_train = max(
        found_cover_sizes.values()
    )

    if common_n_train > min(pool_sizes.values()):
        raise ValueError(
            "The reserved validation/test split requires more training "
            "combinations for structured factor coverage than the smallest "
            "candidate pool can provide. "
            f"Required size: {common_n_train}; "
            f"candidate pool sizes: {pool_sizes}; "
            f"found cover sizes: {found_cover_sizes}. "
            "Try more reference points, a smaller validation/test fraction, "
            "or a different seed."
        )

    # --------------------------------------------------------
    # 4. Select training sets.
    #
    # Orthogonal and diagonal reuse their previously found covers.
    # Random samples uniformly without replacement at the same size.
    # --------------------------------------------------------

    seed_values = rng.integers(
        0,
        np.iinfo(np.int64).max,
        size=3,
        dtype=np.int64,
    )

    train_sets = {}
    coverage_reports = {}

    for name, strategy_seed in zip(
        ("orthogonal", "diagonal", "random"),
        seed_values,
    ):
        srng = np.random.default_rng(int(strategy_seed))

        if name in ("orthogonal", "diagonal"):
            selected, coverage = _select_exact_size_covering_targets(
                combos,
                pools[name],
                common_n_train,
                srng,
                coverage_target_ids,
                heads,
                required_cover_ids=covering_subsets[name],
            )

        else:
            selected = _select_random_exact_size(
                pools[name],
                common_n_train,
                srng,
            )

            coverage = _coverage_report_for_ids(
                combos,
                selected,
                coverage_target_ids,
                heads,
            )

        train_sets[name] = selected
        coverage_reports[name] = coverage

    # --------------------------------------------------------
    # 5. Verify disjointness and structured coverage.
    # --------------------------------------------------------

    for name, selected in train_sets.items():

        if (
            len(selected) != common_n_train
            or len(np.unique(selected)) != len(selected)
        ):
            raise RuntimeError(
                f"Invalid training selection for {name}."
            )

        if np.intersect1d(
            selected,
            evaluation_ids,
        ).size:
            raise RuntimeError(
                f"{name} training overlaps reserved validation/test."
            )

        if name in ("orthogonal", "diagonal") and not all(
            item["complete"]
            for item in coverage_reports[name].values()
        ):
            raise RuntimeError(
                f"{name} training does not cover all factor values "
                "observed in the full dataset."
            )

    # --------------------------------------------------------
    # 6. Map combination IDs back to original example indices.
    #
    # All examples belonging to a combination are assigned to
    # the same split, preventing combination-level leakage.
    # --------------------------------------------------------

    splits = {}

    for name, train_ids in train_sets.items():
        splits[name] = {
            "train": np.flatnonzero(
                np.isin(inverse, train_ids)
            ),
            "validation": np.flatnonzero(
                np.isin(inverse, validation_ids)
            ),
            "test": np.flatnonzero(
                np.isin(inverse, test_ids)
            ),
        }

    if not return_details:
        return splits

    # --------------------------------------------------------
    # 7. Return diagnostics.
    # --------------------------------------------------------

    details = {
        "heads": heads,
        "combos": combos,
        "inverse": inverse,
        "n_examples": len(inverse),
        "n_unique_combinations": n_combinations,
        "split_order": (
            "validation_and_test_reserved_before_training_selection"
        ),
        "evaluation_sampling_unit": "unique_factor_combinations",
        "eligible_combinations": {
            name: ids.copy()
            for name, ids in pools.items()
        },
        "eligible_pool_sizes": pool_sizes,
        "common_n_train": common_n_train,
        "found_structured_cover_sizes": found_cover_sizes,
        "covering_subsets": {
            name: ids.copy()
            for name, ids in covering_subsets.items()
        },
        "training_combinations": {
            name: ids.copy()
            for name, ids in train_sets.items()
        },
        "validation_combinations": validation_ids.copy(),
        "test_combinations": test_ids.copy(),
        "evaluation_combinations": evaluation_ids.copy(),
        "n_validation_combinations": len(validation_ids),
        "n_test_combinations": len(test_ids),
        "n_training_remaining_combinations": len(remaining_ids),
        "coverage": coverage_reports,
        "required_training_factor_values": {
            head: sorted(
                map(int, np.unique(combos[:, dim]))
            )
            for dim, head in enumerate(heads)
        },
        "orthogonal": orth_details,
        "diagonal": diag_details,
        "random": {
            "method": "uniform_sampling_without_replacement",
            "candidate_space": "all_remaining_observed_combinations",
            "eligible_combinations": random_eligible.copy(),
            "selected_combinations": train_sets["random"].copy(),
            "n_eligible": len(random_eligible),
            "n_selected": len(train_sets["random"]),
            "factor_value_coverage": coverage_reports["random"],
            "complete_factor_value_coverage_required": False,
        },
    }

    return splits, details


