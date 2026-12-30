
import numpy as np


# ============================================================
# Label validation and unique combinations   First Version
# ============================================================
'''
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
# Factor-value coverage
# ============================================================

def _factor_value_universe(combos):
    """Return all observed (factor index, factor value) targets."""
    return {
        (dim, int(value))
        for dim in range(combos.shape[1])
        for value in np.unique(combos[:, dim])
    }


def _coverage_report(combos, selected_ids, heads):
    """Report whether selected combinations cover every observed value."""
    report = {}

    for dim, head in enumerate(heads):
        available = sorted(
            map(int, np.unique(combos[:, dim]))
        )

        covered = sorted(
            map(int, np.unique(combos[selected_ids, dim]))
        )

        report[head] = {
            "available": available,
            "covered": covered,
            "complete": available == covered,
        }

    return report


# ============================================================
# Generic exact-size selection with complete marginal coverage
# ============================================================

def _select_exact_size(
    combos,
    candidate_ids,
    n_train,
    rng,
    heads,
    n_attempts=128,
):
    """Select exactly n_train candidates while covering every factor value.

    A randomized greedy set-cover stage finds a covering subset.
    Remaining positions are filled randomly from eligible candidates.

    This is an approximate greedy algorithm, not an exact set-cover solver.
    """
    candidate_ids = np.asarray(candidate_ids, dtype=int)

    if candidate_ids.ndim != 1 or candidate_ids.size == 0:
        raise ValueError("The eligible candidate pool is empty.")

    if len(np.unique(candidate_ids)) != len(candidate_ids):
        raise ValueError("Candidate IDs must be unique.")

    if np.any(candidate_ids < 0) or np.any(candidate_ids >= len(combos)):
        raise ValueError("Candidate IDs contain invalid combination indices.")

    if isinstance(n_train, (bool, np.bool_)) or not isinstance(
        n_train, (int, np.integer)
    ):
        raise ValueError("n_train must be a positive integer.")

    n_train = int(n_train)

    if n_train < 1:
        raise ValueError("n_train must be a positive integer.")

    if n_train > len(candidate_ids):
        raise ValueError(
            f"Requested {n_train} training combinations, but only "
            f"{len(candidate_ids)} are eligible."
        )

    targets = _factor_value_universe(combos)

    available = set()

    for cid in candidate_ids:
        available.update(
            (dim, int(value))
            for dim, value in enumerate(combos[cid])
        )

    missing = targets - available

    if missing:
        missing_by_factor = {
            heads[dim]: sorted(
                value for d, value in missing if d == dim
            )
            for dim in range(len(heads))
            if any(d == dim for d, _ in missing)
        }

        raise ValueError(
            "Complete factor-value coverage is impossible within this "
            f"eligible pool. Missing values: {missing_by_factor}"
        )

    max_levels = max(
        len(np.unique(combos[:, dim]))
        for dim in range(combos.shape[1])
    )

    if n_train < max_levels:
        raise ValueError(
            f"n_train={n_train} cannot cover all factor values. "
            f"At least {max_levels} combinations are necessary."
        )

    target_maps = []
    offset = 0

    for dim in range(combos.shape[1]):
        values = np.unique(combos[:, dim])

        target_maps.append({
            int(value): offset + index
            for index, value in enumerate(values)
        })

        offset += len(values)

    n_targets = offset

    row_targets = np.empty(
        (len(candidate_ids), combos.shape[1]),
        dtype=int,
    )

    for local_id, cid in enumerate(candidate_ids):
        for dim in range(combos.shape[1]):
            value = int(combos[cid, dim])
            row_targets[local_id, dim] = target_maps[dim][value]

    best_cover = None

    for _ in range(max(1, int(n_attempts))):
        uncovered = np.ones(n_targets, dtype=bool)
        remaining = np.ones(len(candidate_ids), dtype=bool)
        selected_local = []

        while np.any(uncovered):
            gains = np.count_nonzero(
                uncovered[row_targets],
                axis=1,
            )

            gains[~remaining] = 0
            max_gain = int(gains.max())

            if max_gain == 0:
                break

            tied = np.flatnonzero(
                remaining & (gains == max_gain)
            )

            chosen_local = int(rng.choice(tied))
            selected_local.append(chosen_local)
            remaining[chosen_local] = False
            uncovered[row_targets[chosen_local]] = False

        if not np.any(uncovered):
            cover = np.asarray(selected_local, dtype=int)

            if best_cover is None or len(cover) < len(best_cover):
                best_cover = cover

            if len(best_cover) <= n_train:
                break

    if best_cover is None or len(best_cover) > n_train:
        achieved = (
            "no complete cover"
            if best_cover is None
            else f"the smallest cover found used {len(best_cover)}"
        )

        raise ValueError(
            f"Could not find a factor-value-covering selection of "
            f"{n_train} combinations from this eligible pool; {achieved}. "
            "The randomized greedy search cannot prove mathematical "
            "infeasibility."
        )

    selected_mask = np.zeros(len(candidate_ids), dtype=bool)
    selected_mask[best_cover] = True

    remaining_local = np.flatnonzero(~selected_mask)
    n_extra = n_train - len(best_cover)

    if n_extra:
        extras = rng.choice(
            remaining_local,
            size=n_extra,
            replace=False,
        )

        selected_local = np.concatenate([best_cover, extras])
    else:
        selected_local = best_cover.copy()

    selected_ids = candidate_ids[selected_local]
    selected_ids = rng.permutation(selected_ids)

    coverage = _coverage_report(combos, selected_ids, heads)

    return selected_ids.astype(int), coverage


# ============================================================
# Independent random sampling restricted to observed combinations
# ============================================================

def _select_independent_observed(
    combos,
    candidate_ids,
    n_train,
    rng,
    heads,
):
    """Sample observed combinations using independent factor marginals.

    Each combination receives a weight equal to the product of the
    empirical marginal probabilities of its factor values.

    Sampling is weighted and without replacement. Only observed
    combinations can be selected.

    Marginal probabilities are estimated over unique combinations,
    rather than individual images, so duplicated images do not change
    the distribution over the combination space.
    """
    candidate_ids = np.asarray(candidate_ids, dtype=int)

    if candidate_ids.ndim != 1 or candidate_ids.size == 0:
        raise ValueError("The eligible candidate pool is empty.")

    if len(np.unique(candidate_ids)) != len(candidate_ids):
        raise ValueError("Candidate IDs must be unique.")

    if np.any(candidate_ids < 0) or np.any(candidate_ids >= len(combos)):
        raise ValueError("Candidate IDs contain invalid combination indices.")

    if isinstance(n_train, (bool, np.bool_)) or not isinstance(
        n_train, (int, np.integer)
    ):
        raise ValueError("n_train must be a positive integer.")

    n_train = int(n_train)

    if n_train < 1 or n_train > len(candidate_ids):
        raise ValueError(
            f"n_train must be between 1 and {len(candidate_ids)}."
        )

    log_weights = np.zeros(len(candidate_ids), dtype=float)

    # Product of the empirical marginal probabilities.
    for dim in range(combos.shape[1]):
        values, counts = np.unique(
            combos[:, dim],
            return_counts=True,
        )

        probabilities = counts / counts.sum()

        probability_lookup = {
            int(value): float(probability)
            for value, probability in zip(values, probabilities)
        }

        log_weights += np.array([
            np.log(probability_lookup[int(value)])
            for value in combos[candidate_ids, dim]
        ])

    # Weighted sampling without replacement.
    selected = []
    remaining = np.arange(len(candidate_ids))

    for _ in range(n_train):
        remaining_log_weights = log_weights[remaining]

        weights = np.exp(
            remaining_log_weights - remaining_log_weights.max()
        )

        probabilities = weights / weights.sum()

        chosen_position = int(
            rng.choice(
                len(remaining),
                p=probabilities,
            )
        )

        chosen_local_id = remaining[chosen_position]

        selected.append(candidate_ids[chosen_local_id])

        remaining = np.delete(remaining, chosen_position)

    selected_ids = np.asarray(selected, dtype=int)

    coverage = _coverage_report(
        combos,
        selected_ids,
        heads,
    )

    return selected_ids, coverage


def _select_random_exact_size(candidate_ids, n_train, rng):
    """Uniformly sample unique candidates without replacement."""
    candidate_ids = np.asarray(candidate_ids, dtype=int)

    if candidate_ids.ndim != 1 or candidate_ids.size == 0:
        raise ValueError("The eligible candidate pool is empty.")

    if isinstance(n_train, (bool, np.bool_)) or not isinstance(
        n_train, (int, np.integer)
    ):
        raise ValueError("n_train must be a positive integer.")

    if n_train < 1 or n_train > len(candidate_ids):
        raise ValueError(
            f"n_train must be between 1 and {len(candidate_ids)}."
        )

    selected = candidate_ids.copy()
    rng.shuffle(selected)

    return selected[:n_train]


# ============================================================
# Orthogonal eligibility: one-factor-at-a-time, multiple references
# ============================================================

def _resolve_orthogonal_reference(reference_config, combos, heads):
    """Resolve and validate one reference dictionary or vector.

    Partial dictionaries retain the default values from combos[0].
    Every resolved reference must be an observed combination.
    """
    if isinstance(reference_config, dict):
        unknown = set(reference_config) - set(heads)

        if unknown:
            raise ValueError(
                "Unknown factors in orthogonal reference: "
                f"{sorted(unknown)}"
            )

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
    """Construct the union of OFAT eligible pools around reference points.

    Supports:

        {"reference": one_reference}

    or:

        {"references": [reference_1, reference_2, ...]}

    Each reference can be a dictionary or vector.

    For each reference, all combinations that differ in at most one
    factor are eligible. Duplicates are removed.
    """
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
    }

    return eligible, details


# ============================================================
# OFAT selection: preserve reference and distribute across axes
# ============================================================

def _select_ofat_exact_size(
    combos,
    candidate_ids,
    n_train,
    rng,
    references,
    heads,
):
    """Select an exact-size OFAT subset without global coverage constraints.

    Reference combinations are prioritized. Remaining positions are
    distributed round-robin across factor axes and reference points.

    Each non-reference OFAT combination is assigned to the reference
    and factor on which it differs.
    """
    candidate_ids = np.asarray(candidate_ids, dtype=int)

    if n_train < 1 or n_train > len(candidate_ids):
        raise ValueError(
            f"n_train must be between 1 and {len(candidate_ids)}."
        )

    selected = []
    selected_set = set()

    # Prioritize reference combinations.
    candidate_set = set(candidate_ids.tolist())

    for reference in references:
        matches = np.flatnonzero(
            np.all(combos == reference, axis=1)
        )

        if len(matches):
            cid = int(matches[0])

            if cid in candidate_set and cid not in selected_set:
                selected.append(cid)
                selected_set.add(cid)

    if len(selected) > n_train:
        selected = selected[:n_train]
        selected_set = set(selected)

    # Assign each eligible candidate to an OFAT axis.
    axis_groups = {}

    for reference_index, reference in enumerate(references):
        for dim, head in enumerate(heads):
            group_key = (reference_index, dim)

            axis_groups[group_key] = []

            for cid in candidate_ids:
                cid = int(cid)

                if cid in selected_set:
                    continue

                difference = np.flatnonzero(
                    combos[cid] != reference
                )

                if (
                    len(difference) == 1
                    and int(difference[0]) == dim
                ):
                    axis_groups[group_key].append(cid)

    # Randomize within each axis.
    for key in axis_groups:
        values = axis_groups[key]

        if values:
            axis_groups[key] = list(
                rng.permutation(values)
            )

    # Round-robin selection across reference/axis groups.
    group_keys = list(axis_groups.keys())
    group_keys = list(
        rng.permutation(len(group_keys))
    )
    group_keys = [
        list(axis_groups.keys())[index]
        for index in group_keys
    ]

    while len(selected) < n_train:
        added = False

        for key in group_keys:
            values = axis_groups[key]

            while values and int(values[0]) in selected_set:
                values.pop(0)

            if values:
                cid = int(values.pop(0))

                selected.append(cid)
                selected_set.add(cid)
                added = True

                if len(selected) == n_train:
                    break

        if not added:
            break

    # Defensive fill in case any candidate was not assigned to an axis.
    if len(selected) < n_train:
        remaining = np.asarray([
            int(cid)
            for cid in candidate_ids
            if int(cid) not in selected_set
        ], dtype=int)

        n_extra = n_train - len(selected)

        if n_extra > len(remaining):
            raise RuntimeError(
                "Could not fill the requested OFAT training size."
            )

        if n_extra:
            extras = rng.choice(
                remaining,
                size=n_extra,
                replace=False,
            )

            selected.extend(map(int, extras))

    selected_ids = rng.permutation(
        np.asarray(selected, dtype=int)
    )

    coverage = _coverage_report(
        combos,
        selected_ids,
        heads,
    )

    return selected_ids, coverage


# ============================================================
# Diagonal eligibility: progressive trajectories from one reference
# ============================================================

def _diagonal_eligible(combos, heads, config, rng):
    """Generate diagonal candidates from one all-minimum reference.

    Every factor advances through its observed levels in sorted order.
    Once a factor reaches its maximum, it is randomized at subsequent
    steps while factors with more levels continue progressing. The
    trajectory stops at the step when the factors with the most levels
    reach their maximum; there is no extra final randomization step.

    Only combinations observed in the dataset are retained.
    """
    n_trajectories = config.get("n_trajectories", 2000)

    if isinstance(n_trajectories, (bool, np.bool_)) or not isinstance(
        n_trajectories, (int, np.integer)
    ):
        raise ValueError("n_trajectories must be a positive integer.")

    n_trajectories = int(n_trajectories)

    if n_trajectories < 1:
        raise ValueError("n_trajectories must be a positive integer.")

    levels = [
        np.unique(combos[:, dim])
        for dim in range(combos.shape[1])
    ]

    reference = np.asarray(
        [factor_levels[0] for factor_levels in levels],
        dtype=np.int64,
    )

    observed_lookup = {
        tuple(map(int, row)): idx
        for idx, row in enumerate(combos)
    }

    reference_tuple = tuple(map(int, reference))

    if reference_tuple not in observed_lookup:
        raise ValueError(
            "The all-minimum diagonal reference is not an observed "
            f"combination: {dict(zip(heads, reference_tuple))}"
        )

    n_steps = max(
        len(factor_levels)
        for factor_levels in levels
    )

    eligible_ids = set()

    for _ in range(n_trajectories):
        for step in range(n_steps):
            row = []

            for factor_levels in levels:
                if step < len(factor_levels):
                    value = factor_levels[step]
                else:
                    value = rng.choice(factor_levels)

                row.append(int(value))

            candidate_id = observed_lookup.get(tuple(row))

            if candidate_id is not None:
                eligible_ids.add(candidate_id)

    eligible = np.asarray(
        sorted(eligible_ids),
        dtype=int,
    )

    if eligible.size == 0:
        raise ValueError(
            "The diagonal trajectories did not generate any observed "
            "combinations."
        )

    # --------------------------------------------------------
    # Compatibility diagnostics for train_probes.py
    # --------------------------------------------------------

    normalized_combinations = np.zeros(
        combos.shape,
        dtype=float,
    )

    for dim, factor_levels in enumerate(levels):
        if len(factor_levels) > 1:
            ranks = np.searchsorted(
                factor_levels,
                combos[:, dim],
            )

            normalized_combinations[:, dim] = (
                ranks / (len(factor_levels) - 1)
            )

    diagonal_position = normalized_combinations.mean(axis=1)

    distances = np.linalg.norm(
        normalized_combinations
        - diagonal_position[:, None],
        axis=1,
    )

    details = {
        "reference": reference.copy(),
        "normalized_combinations": normalized_combinations,
        "diagonal_position": diagonal_position,
        "distances": distances,
        "reference_by_factor": {
            head: int(value)
            for head, value in zip(heads, reference)
        },
        "n_references": 1,
        "n_trajectories": n_trajectories,
        "n_steps_per_trajectory": n_steps,
        "eligible_combinations": eligible.copy(),
        "n_eligible": len(eligible),
        "progression": "sorted_observed_levels",
        "post_maximum_policy": (
            "randomize_until_all_factors_reach_maximum"
        ),
        "extra_final_randomization": False,
        "factor_value_coverage": _coverage_report(
            combos,
            eligible,
            heads,
        ),
    }

    return eligible, details


# ============================================================
# Configuration validation
# ============================================================

def _validate_configs(configs):
    """Validate the three strategy configuration dictionaries."""
    required = {"orthogonal", "diagonal", "random"}

    if not isinstance(configs, dict):
        raise ValueError("configs must be a dictionary.")

    if set(configs) != required:
        raise ValueError(
            "configs must contain exactly these strategies: "
            f"{sorted(required)}"
        )

    for strategy, config in configs.items():
        if not isinstance(config, dict):
            raise ValueError(
                f"The '{strategy}' configuration must be a dictionary."
            )

    unknown_orthogonal = (
        set(configs["orthogonal"]) - {"reference", "references"}
    )

    unknown_diagonal = (
        set(configs["diagonal"]) - {"n_trajectories"}
    )

    unknown_random = set(configs["random"])

    if unknown_orthogonal:
        raise ValueError(
            "Unknown orthogonal configuration keys: "
            f"{sorted(unknown_orthogonal)}"
        )

    if (
        "reference" in configs["orthogonal"]
        and "references" in configs["orthogonal"]
    ):
        raise ValueError(
            "Specify either 'reference' or 'references', not both."
        )

    if (
        "references" in configs["orthogonal"]
        and not isinstance(
            configs["orthogonal"]["references"],
            (list, tuple, np.ndarray),
        )
    ):
        raise ValueError(
            "'references' must be a list, tuple or NumPy array."
        )

    if unknown_diagonal:
        raise ValueError(
            "Unknown diagonal configuration keys: "
            f"{sorted(unknown_diagonal)}"
        )

    n_trajectories = configs["diagonal"].get(
        "n_trajectories",
        2000,
    )

    if (
        isinstance(n_trajectories, (bool, np.bool_))
        or not isinstance(n_trajectories, (int, np.integer))
        or int(n_trajectories) < 1
    ):
        raise ValueError(
            "diagonal.n_trajectories must be a positive integer."
        )

    if unknown_random:
        raise ValueError(
            "The random configuration does not need parameters. "
            f"Unknown keys: {sorted(unknown_random)}"
        )




# ============================================================
# Revised split strategy: reserve evaluation before training
# ============================================================

def _required_factor_values(combos, target_ids):
    """Return factor values that a structured training set must cover."""
    return {
        (dim, int(value))
        for dim in range(combos.shape[1])
        for value in np.unique(combos[target_ids, dim])
    }


def _coverage_report_for_ids(combos, selected_ids, target_ids, heads):
    """Report coverage of factor values present in the supplied target IDs."""
    report = {}
    for dim, head in enumerate(heads):
        required = sorted(map(int, np.unique(combos[target_ids, dim])))
        covered = sorted(map(int, np.unique(combos[selected_ids, dim])))
        report[head] = {
            "required_by_full_dataset": required,
            "covered_by_training": covered,
            "complete": set(required).issubset(covered),
        }
    return report


def _minimum_cover_size(combos, candidate_ids, rng, target_ids, heads, n_attempts=256):
    """Estimate the smallest training size needed to cover val/test factor values."""
    candidate_ids = np.asarray(candidate_ids, dtype=int)
    targets = sorted(_required_factor_values(combos, target_ids))
    target_index = {target: i for i, target in enumerate(targets)}
    row_targets = [
        {target_index[(dim, int(value))]
         for dim, value in enumerate(combos[cid])
         if (dim, int(value)) in target_index}
        for cid in candidate_ids
    ]
    possible = set().union(*row_targets) if row_targets else set()
    missing = set(range(len(targets))) - possible
    if missing:
        missing_by_factor = {}
        for idx in missing:
            dim, value = targets[idx]
            missing_by_factor.setdefault(heads[dim], []).append(value)
        raise ValueError(
            "Structured candidate pool cannot cover all full-dataset factor "
            f"values: {missing_by_factor}"
        )
    best_size = len(candidate_ids) + 1
    for _ in range(max(1, int(n_attempts))):
        uncovered = set(range(len(targets)))
        remaining = set(range(len(candidate_ids)))
        chosen = 0
        while uncovered:
            gains = {i: len(uncovered.intersection(row_targets[i])) for i in remaining}
            max_gain = max(gains.values(), default=0)
            if max_gain == 0:
                break
            tied = [i for i, gain in gains.items() if gain == max_gain]
            pick = int(rng.choice(tied))
            chosen += 1
            remaining.remove(pick)
            uncovered.difference_update(row_targets[pick])
        if not uncovered:
            best_size = min(best_size, chosen)
            if best_size == len(targets):
                break
    if best_size > len(candidate_ids):
        raise ValueError("Could not construct a complete validation/test factor-value cover.")
    return best_size


def _select_exact_size_covering_targets(
    combos, candidate_ids, n_train, rng, target_ids, heads, n_attempts=256
):
    """Select exactly n_train candidates covering val/test factor values."""
    candidate_ids = np.asarray(candidate_ids, dtype=int)
    if candidate_ids.ndim != 1 or candidate_ids.size == 0:
        raise ValueError("The eligible candidate pool is empty.")
    if len(np.unique(candidate_ids)) != len(candidate_ids):
        raise ValueError("Candidate IDs must be unique.")
    if n_train < 1 or n_train > len(candidate_ids):
        raise ValueError(
            f"n_train must be between 1 and {len(candidate_ids)}."
        )

    targets = _required_factor_values(combos, target_ids)
    target_list = sorted(targets)
    target_index = {target: i for i, target in enumerate(target_list)}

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
            "This structured candidate pool cannot cover all factor values "
            f"present in validation/test. Missing values: {missing}"
        )

    best = None
    for _ in range(max(1, int(n_attempts))):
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
            tied = [i for i, gain in gains.items() if gain == max_gain]
            pick = int(rng.choice(tied))
            chosen.append(pick)
            remaining.remove(pick)
            uncovered.difference_update(row_targets[pick])
        if not uncovered and (best is None or len(chosen) < len(best)):
            best = chosen
            if len(best) <= n_train:
                break

    if best is None or len(best) > n_train:
        found = "no complete cover" if best is None else f"the smallest cover found used {len(best)}"
        raise ValueError(
            f"Could not cover all full-dataset factor values with "
            f"n_train={n_train}; {found}."
        )

    chosen_set = set(best)
    extras = np.asarray([i for i in range(len(candidate_ids)) if i not in chosen_set], dtype=int)
    n_extra = n_train - len(best)
    if n_extra:
        best.extend(rng.choice(extras, size=n_extra, replace=False).tolist())
    selected = rng.permutation(candidate_ids[np.asarray(best, dtype=int)])
    coverage = _coverage_report_for_ids(combos, selected, target_ids, heads)
    return selected.astype(int), coverage


def _diagonal_eligible_multiple_references(combos, heads, config, rng):
    """Generate progressive diagonal trajectories from one or more observed references.

    Each factor advances through its sorted observed levels, starting at
    the reference value. Once it reaches its maximum, it is randomized
    while the other factors continue advancing. Only observed combinations
    are retained.
    """
    n_trajectories = config.get("n_trajectories", 2000)
    if isinstance(n_trajectories, (bool, np.bool_)) or not isinstance(n_trajectories, (int, np.integer)) or int(n_trajectories) < 1:
        raise ValueError("diagonal.n_trajectories must be a positive integer.")
    n_trajectories = int(n_trajectories)

    levels = [np.unique(combos[:, dim]) for dim in range(combos.shape[1])]
    if "reference" in config and "references" in config:
        raise ValueError("Specify either diagonal 'reference' or 'references', not both.")
    if "references" in config:
        refs_config = config["references"]
        if not isinstance(refs_config, (list, tuple, np.ndarray)) or len(refs_config) == 0:
            raise ValueError("diagonal.references must be a nonempty list of references.")
        if isinstance(refs_config, np.ndarray) and refs_config.ndim == 2:
            refs_config = list(refs_config)
        elif isinstance(refs_config, np.ndarray) and refs_config.ndim == 1:
            refs_config = [refs_config]
        else:
            refs_config = list(refs_config)
    else:
        refs_config = [config.get("reference", None)]

    references = []
    for spec in refs_config:
        if spec is None:
            ref = np.asarray([v[0] for v in levels], dtype=np.int64)
            if not np.any(np.all(combos == ref, axis=1)):
                raise ValueError(
                    "Default all-minimum diagonal reference is not observed; "
                    "provide diagonal.reference or diagonal.references."
                )
        else:
            ref = _resolve_orthogonal_reference(spec, combos, heads)
        references.append(ref)

    ref_tuples = [tuple(map(int, r)) for r in references]
    if len(set(ref_tuples)) != len(ref_tuples):
        raise ValueError("diagonal.references contains duplicate combinations.")

    lookup = {tuple(map(int, row)): i for i, row in enumerate(combos)}
    eligible = set()
    for ref in references:
        start_indices = [int(np.searchsorted(levels[d], ref[d])) for d in range(len(heads))]
        n_steps = max(len(levels[d]) - start_indices[d] for d in range(len(heads)))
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

    eligible_ids = np.asarray(sorted(eligible), dtype=int)
    if eligible_ids.size == 0:
        raise ValueError("Diagonal trajectories generated no observed combinations.")

    normalized = np.zeros(combos.shape, dtype=float)
    for dim, factor_levels in enumerate(levels):
        if len(factor_levels) > 1:
            normalized[:, dim] = np.searchsorted(factor_levels, combos[:, dim]) / (len(factor_levels) - 1)
    diagonal_position = normalized.mean(axis=1)
    distances = np.linalg.norm(normalized - diagonal_position[:, None], axis=1)
    refs_by_factor = [dict(zip(heads, map(int, ref))) for ref in references]
    details = {
        "reference": references[0].copy(),
        "reference_by_factor": refs_by_factor[0],
        "references": [r.copy() for r in references],
        "references_by_factor": refs_by_factor,
        "n_references": len(references),
        "n_trajectories_per_reference": n_trajectories,
        "eligible_combinations": eligible_ids.copy(),
        "n_eligible": len(eligible_ids),
        "normalized_combinations": normalized,
        "diagonal_position": diagonal_position,
        "distances": distances,
        "progression": "sorted_observed_levels_from_each_reference",
    }
    return eligible_ids, details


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
    selected. Orthogonal and diagonal training must cover every factor value
    observed in the full dataset, including values absent from validation/test. Random training is
    sampled uniformly from all remaining observed combinations and has no
    forced factor-value coverage requirement.

    Orthogonal and diagonal candidate pools are their respective structured
    designs intersected with the remaining (non-evaluation) combinations.
    Random candidates are all remaining observed combinations.
    """
    required = {"orthogonal", "diagonal", "random"}
    if not isinstance(configs, dict) or set(configs) != required:
        raise ValueError(f"configs must contain exactly {sorted(required)}.")
    for name, cfg in configs.items():
        if not isinstance(cfg, dict):
            raise ValueError(f"The '{name}' configuration must be a dictionary.")
    allowed = {
        "orthogonal": {"reference", "references"},
        "diagonal": {"reference", "references", "n_trajectories"},
        "random": set(),
    }
    for name, cfg in configs.items():
        unknown = set(cfg) - allowed[name]
        if unknown:
            raise ValueError(f"Unknown {name} configuration keys: {sorted(unknown)}")
    if "reference" in configs["orthogonal"] and "references" in configs["orthogonal"]:
        raise ValueError("Specify either orthogonal.reference or orthogonal.references, not both.")
    if "reference" in configs["diagonal"] and "references" in configs["diagonal"]:
        raise ValueError("Specify either diagonal.reference or diagonal.references, not both.")
    if not isinstance(return_details, (bool, np.bool_)):
        raise ValueError("return_details must be a boolean.")

    validation_fraction = _validate_fraction(validation_fraction, "validation_fraction")
    test_fraction = _validate_fraction(test_fraction, "test_fraction")
    if validation_fraction + test_fraction > 1.0 + 1e-12:
        raise ValueError("validation_fraction + test_fraction cannot exceed 1.")
    rng = np.random.default_rng(seed)
    combos, inverse, heads = get_combinations(head_to_y)
    n_combinations = len(combos)
    if n_combinations < 3 and validation_fraction + test_fraction > 0:
        raise ValueError("At least three unique combinations are needed for nonempty validation, test and training splits.")

    # 1. Reserve validation and test from the complete observed combination set.
    shuffled = rng.permutation(n_combinations)
    n_validation = int(round(n_combinations * validation_fraction))
    n_test = int(round(n_combinations * test_fraction))
    if validation_fraction > 0:
        n_validation = max(1, n_validation)
    if test_fraction > 0:
        n_test = max(1, n_test)
    if n_validation + n_test >= n_combinations:
        raise ValueError(
            "Validation/test fractions leave no combinations for training. "
            f"Got {n_validation} validation + {n_test} test from {n_combinations}."
        )
    validation_ids = shuffled[:n_validation]
    test_ids = shuffled[n_validation:n_validation + n_test]
    evaluation_ids = np.concatenate([validation_ids, test_ids])
    remaining_ids = np.setdiff1d(np.arange(n_combinations), evaluation_ids, assume_unique=False)

    # 2. Construct structured candidate pools only after evaluation is frozen.
    orth_all, orth_details = _orthogonal_eligible(combos, heads, configs["orthogonal"])
    diag_all, diag_details = _diagonal_eligible_multiple_references(
        combos, heads, configs["diagonal"], rng
    )
    orth_eligible = np.intersect1d(orth_all, remaining_ids, assume_unique=True)
    diag_eligible = np.intersect1d(diag_all, remaining_ids, assume_unique=True)
    random_eligible = remaining_ids.copy()  # all remaining observed combinations
    pools = {
        "orthogonal": orth_eligible,
        "diagonal": diag_eligible,
        "random": random_eligible,
    }
    pool_sizes = {name: len(ids) for name, ids in pools.items()}
    if any(size == 0 for size in pool_sizes.values()):
        raise ValueError(f"At least one training candidate pool is empty: {pool_sizes}")
    # Training size must be large enough for both structured strategies to
    # cover every factor value observed anywhere in the full dataset.
    coverage_target_ids = np.arange(n_combinations, dtype=int)
    coverage_seed_values = rng.integers(0, np.iinfo(np.int64).max, size=2, dtype=np.int64)
    minimum_cover_sizes = {
        name: _minimum_cover_size(
            combos, pools[name], np.random.default_rng(int(coverage_seed)),
            coverage_target_ids, heads
        )
        for name, coverage_seed in zip(("orthogonal", "diagonal"), coverage_seed_values)
    }
    common_n_train = max(minimum_cover_sizes.values())
    if common_n_train > min(pool_sizes.values()):
        raise ValueError(
            "The reserved validation/test split requires more training "
            "combinations for structured factor coverage than the smallest "
            f"candidate pool can provide. Required size: {common_n_train}; "
            f"candidate pool sizes: {pool_sizes}; minimum covers: {minimum_cover_sizes}. "
            "Try more reference points, a smaller validation/test fraction, "
            "or a different seed."
        )

    # 3. Select training sets. Structured strategies cover all full-dataset
    # factor values; random sampling remains unconstrained.
    seed_values = rng.integers(0, np.iinfo(np.int64).max, size=3, dtype=np.int64)
    train_sets = {}
    coverage_reports = {}
    for name, strategy_seed in zip(("orthogonal", "diagonal", "random"), seed_values):
        srng = np.random.default_rng(int(strategy_seed))
        if name in ("orthogonal", "diagonal"):
            selected, coverage = _select_exact_size_covering_targets(
                combos, pools[name], common_n_train, srng, coverage_target_ids, heads
            )
        else:
            selected = _select_random_exact_size(pools[name], common_n_train, srng)
            coverage = _coverage_report_for_ids(combos, selected, coverage_target_ids, heads)
        train_sets[name] = selected
        coverage_reports[name] = coverage

    # 4. Verify disjointness and structured coverage.
    for name, selected in train_sets.items():
        if len(selected) != common_n_train or len(np.unique(selected)) != len(selected):
            raise RuntimeError(f"Invalid training selection for {name}.")
        if np.intersect1d(selected, evaluation_ids).size:
            raise RuntimeError(f"{name} training overlaps reserved validation/test.")
        if name in ("orthogonal", "diagonal") and not all(
            item["complete"] for item in coverage_reports[name].values()
        ):
            raise RuntimeError(f"{name} training does not cover all factor values observed in the full dataset.")

    # 5. Map combination IDs back to original example indices.
    splits = {}
    for name, train_ids in train_sets.items():
        splits[name] = {
            "train": np.flatnonzero(np.isin(inverse, train_ids)),
            "validation": np.flatnonzero(np.isin(inverse, validation_ids)),
            "test": np.flatnonzero(np.isin(inverse, test_ids)),
        }
    if not return_details:
        return splits

    details = {
        "heads": heads,
        "combos": combos,
        "inverse": inverse,
        "n_examples": len(inverse),
        "n_unique_combinations": n_combinations,
        "split_order": "validation_and_test_reserved_before_training_selection",
        "eligible_combinations": {name: ids.copy() for name, ids in pools.items()},
        "eligible_pool_sizes": pool_sizes,
        "common_n_train": common_n_train,
        "minimum_structured_cover_sizes": minimum_cover_sizes,
        "training_combinations": {name: ids.copy() for name, ids in train_sets.items()},
        "validation_combinations": validation_ids.copy(),
        "test_combinations": test_ids.copy(),
        "evaluation_combinations": evaluation_ids.copy(),
        "n_validation_combinations": len(validation_ids),
        "n_test_combinations": len(test_ids),
        "n_training_remaining_combinations": len(remaining_ids),
        "coverage": coverage_reports,
        "required_training_factor_values": {
            head: sorted(map(int, np.unique(combos[:, dim])))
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
'''



import numpy as np


# ============================================================
# Label validation and unique combinations   Current
# ============================================================

'''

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
# Factor-value coverage
# ============================================================

def _factor_value_universe(combos):
    """Return all observed (factor index, factor value) targets."""
    return {
        (dim, int(value))
        for dim in range(combos.shape[1])
        for value in np.unique(combos[:, dim])
    }


def _coverage_report(combos, selected_ids, heads):
    """Report whether selected combinations cover every observed value."""
    report = {}

    for dim, head in enumerate(heads):
        available = sorted(
            map(int, np.unique(combos[:, dim]))
        )

        covered = sorted(
            map(int, np.unique(combos[selected_ids, dim]))
        )

        report[head] = {
            "available": available,
            "covered": covered,
            "complete": available == covered,
        }

    return report


# ============================================================
# Generic exact-size selection with complete marginal coverage
# ============================================================

def _select_exact_size(
    combos,
    candidate_ids,
    n_train,
    rng,
    heads,
    n_attempts=128,
):
    """Select exactly n_train candidates while covering every factor value."""
    candidate_ids = np.asarray(candidate_ids, dtype=int)

    if candidate_ids.ndim != 1 or candidate_ids.size == 0:
        raise ValueError("The eligible candidate pool is empty.")

    if len(np.unique(candidate_ids)) != len(candidate_ids):
        raise ValueError("Candidate IDs must be unique.")

    if np.any(candidate_ids < 0) or np.any(candidate_ids >= len(combos)):
        raise ValueError("Candidate IDs contain invalid combination indices.")

    if isinstance(n_train, (bool, np.bool_)) or not isinstance(
        n_train, (int, np.integer)
    ):
        raise ValueError("n_train must be a positive integer.")

    n_train = int(n_train)

    if n_train < 1:
        raise ValueError("n_train must be a positive integer.")

    if n_train > len(candidate_ids):
        raise ValueError(
            f"Requested {n_train} training combinations, but only "
            f"{len(candidate_ids)} are eligible."
        )

    targets = _factor_value_universe(combos)

    available = set()

    for cid in candidate_ids:
        available.update(
            (dim, int(value))
            for dim, value in enumerate(combos[cid])
        )

    missing = targets - available

    if missing:
        missing_by_factor = {
            heads[dim]: sorted(
                value for d, value in missing if d == dim
            )
            for dim in range(len(heads))
            if any(d == dim for d, _ in missing)
        }

        raise ValueError(
            "Complete factor-value coverage is impossible within this "
            f"eligible pool. Missing values: {missing_by_factor}"
        )

    max_levels = max(
        len(np.unique(combos[:, dim]))
        for dim in range(combos.shape[1])
    )

    if n_train < max_levels:
        raise ValueError(
            f"n_train={n_train} cannot cover all factor values. "
            f"At least {max_levels} combinations are necessary."
        )

    target_maps = []
    offset = 0

    for dim in range(combos.shape[1]):
        values = np.unique(combos[:, dim])

        target_maps.append({
            int(value): offset + index
            for index, value in enumerate(values)
        })

        offset += len(values)

    n_targets = offset

    row_targets = np.empty(
        (len(candidate_ids), combos.shape[1]),
        dtype=int,
    )

    for local_id, cid in enumerate(candidate_ids):
        for dim in range(combos.shape[1]):
            value = int(combos[cid, dim])
            row_targets[local_id, dim] = target_maps[dim][value]

    best_cover = None

    for _ in range(max(1, int(n_attempts))):
        uncovered = np.ones(n_targets, dtype=bool)
        remaining = np.ones(len(candidate_ids), dtype=bool)
        selected_local = []

        while np.any(uncovered):
            gains = np.count_nonzero(
                uncovered[row_targets],
                axis=1,
            )

            gains[~remaining] = 0
            max_gain = int(gains.max())

            if max_gain == 0:
                break

            tied = np.flatnonzero(
                remaining & (gains == max_gain)
            )

            chosen_local = int(rng.choice(tied))
            selected_local.append(chosen_local)
            remaining[chosen_local] = False
            uncovered[row_targets[chosen_local]] = False

        if not np.any(uncovered):
            cover = np.asarray(selected_local, dtype=int)

            if best_cover is None or len(cover) < len(best_cover):
                best_cover = cover

            if len(best_cover) <= n_train:
                break

    if best_cover is None or len(best_cover) > n_train:
        achieved = (
            "no complete cover"
            if best_cover is None
            else f"the smallest cover found used {len(best_cover)}"
        )

        raise ValueError(
            f"Could not find a factor-value-covering selection of "
            f"{n_train} combinations from this eligible pool; {achieved}. "
            "The randomized greedy search cannot prove mathematical "
            "infeasibility."
        )

    selected_mask = np.zeros(len(candidate_ids), dtype=bool)
    selected_mask[best_cover] = True

    remaining_local = np.flatnonzero(~selected_mask)
    n_extra = n_train - len(best_cover)

    if n_extra:
        extras = rng.choice(
            remaining_local,
            size=n_extra,
            replace=False,
        )

        selected_local = np.concatenate([best_cover, extras])
    else:
        selected_local = best_cover.copy()

    selected_ids = candidate_ids[selected_local]
    selected_ids = rng.permutation(selected_ids)

    coverage = _coverage_report(combos, selected_ids, heads)

    return selected_ids.astype(int), coverage


# ============================================================
# Independent random sampling restricted to observed combinations
# ============================================================

def _select_independent_observed(
    combos,
    candidate_ids,
    n_train,
    rng,
    heads,
):
    """Sample observed combinations using independent factor marginals."""
    candidate_ids = np.asarray(candidate_ids, dtype=int)

    if candidate_ids.ndim != 1 or candidate_ids.size == 0:
        raise ValueError("The eligible candidate pool is empty.")

    if len(np.unique(candidate_ids)) != len(candidate_ids):
        raise ValueError("Candidate IDs must be unique.")

    if np.any(candidate_ids < 0) or np.any(candidate_ids >= len(combos)):
        raise ValueError("Candidate IDs contain invalid combination indices.")

    if isinstance(n_train, (bool, np.bool_)) or not isinstance(
        n_train, (int, np.integer)
    ):
        raise ValueError("n_train must be a positive integer.")

    n_train = int(n_train)

    if n_train < 1 or n_train > len(candidate_ids):
        raise ValueError(
            f"n_train must be between 1 and {len(candidate_ids)}."
        )

    log_weights = np.zeros(len(candidate_ids), dtype=float)

    for dim in range(combos.shape[1]):
        values, counts = np.unique(
            combos[:, dim],
            return_counts=True,
        )

        probabilities = counts / counts.sum()

        probability_lookup = {
            int(value): float(probability)
            for value, probability in zip(values, probabilities)
        }

        log_weights += np.array([
            np.log(probability_lookup[int(value)])
            for value in combos[candidate_ids, dim]
        ])

    selected = []
    remaining = np.arange(len(candidate_ids))

    for _ in range(n_train):
        remaining_log_weights = log_weights[remaining]

        weights = np.exp(
            remaining_log_weights - remaining_log_weights.max()
        )

        probabilities = weights / weights.sum()

        chosen_position = int(
            rng.choice(
                len(remaining),
                p=probabilities,
            )
        )

        chosen_local_id = remaining[chosen_position]

        selected.append(candidate_ids[chosen_local_id])

        remaining = np.delete(remaining, chosen_position)

    selected_ids = np.asarray(selected, dtype=int)

    coverage = _coverage_report(
        combos,
        selected_ids,
        heads,
    )

    return selected_ids, coverage


def _select_random_exact_size(candidate_ids, n_train, rng):
    """Uniformly sample unique candidates without replacement."""
    candidate_ids = np.asarray(candidate_ids, dtype=int)

    if candidate_ids.ndim != 1 or candidate_ids.size == 0:
        raise ValueError("The eligible candidate pool is empty.")

    if isinstance(n_train, (bool, np.bool_)) or not isinstance(
        n_train, (int, np.integer)
    ):
        raise ValueError("n_train must be a positive integer.")

    if n_train < 1 or n_train > len(candidate_ids):
        raise ValueError(
            f"n_train must be between 1 and {len(candidate_ids)}."
        )

    selected = candidate_ids.copy()
    rng.shuffle(selected)

    return selected[:n_train]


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
    }

    return eligible, details


# ============================================================
# OFAT selection: preserve reference and distribute across axes
# ============================================================

def _select_ofat_exact_size(
    combos,
    candidate_ids,
    n_train,
    rng,
    references,
    heads,
):
    """Select an exact-size OFAT subset without global coverage constraints."""
    candidate_ids = np.asarray(candidate_ids, dtype=int)

    if n_train < 1 or n_train > len(candidate_ids):
        raise ValueError(
            f"n_train must be between 1 and {len(candidate_ids)}."
        )

    selected = []
    selected_set = set()

    candidate_set = set(candidate_ids.tolist())

    for reference in references:
        matches = np.flatnonzero(
            np.all(combos == reference, axis=1)
        )

        if len(matches):
            cid = int(matches[0])

            if cid in candidate_set and cid not in selected_set:
                selected.append(cid)
                selected_set.add(cid)

    if len(selected) > n_train:
        selected = selected[:n_train]
        selected_set = set(selected)

    axis_groups = {}

    for reference_index, reference in enumerate(references):
        for dim, head in enumerate(heads):
            group_key = (reference_index, dim)

            axis_groups[group_key] = []

            for cid in candidate_ids:
                cid = int(cid)

                if cid in selected_set:
                    continue

                difference = np.flatnonzero(
                    combos[cid] != reference
                )

                if (
                    len(difference) == 1
                    and int(difference[0]) == dim
                ):
                    axis_groups[group_key].append(cid)

    for key in axis_groups:
        values = axis_groups[key]

        if values:
            axis_groups[key] = list(
                rng.permutation(values)
            )

    group_keys = list(axis_groups.keys())
    group_keys = list(
        rng.permutation(len(group_keys))
    )
    group_keys = [
        list(axis_groups.keys())[index]
        for index in group_keys
    ]

    while len(selected) < n_train:
        added = False

        for key in group_keys:
            values = axis_groups[key]

            while values and int(values[0]) in selected_set:
                values.pop(0)

            if values:
                cid = int(values.pop(0))

                selected.append(cid)
                selected_set.add(cid)
                added = True

                if len(selected) == n_train:
                    break

        if not added:
            break

    if len(selected) < n_train:
        remaining = np.asarray([
            int(cid)
            for cid in candidate_ids
            if int(cid) not in selected_set
        ], dtype=int)

        n_extra = n_train - len(selected)

        if n_extra > len(remaining):
            raise RuntimeError(
                "Could not fill the requested OFAT training size."
            )

        if n_extra:
            extras = rng.choice(
                remaining,
                size=n_extra,
                replace=False,
            )

            selected.extend(map(int, extras))

    selected_ids = rng.permutation(
        np.asarray(selected, dtype=int)
    )

    coverage = _coverage_report(
        combos,
        selected_ids,
        heads,
    )

    return selected_ids, coverage


# ============================================================
# Diagonal eligibility: progressive trajectories from one reference
# ============================================================

def _diagonal_eligible(combos, heads, config, rng):
    """Generate diagonal candidates from one all-minimum reference."""
    n_trajectories = config.get("n_trajectories", 2000)

    if isinstance(n_trajectories, (bool, np.bool_)) or not isinstance(
        n_trajectories, (int, np.integer)
    ):
        raise ValueError("n_trajectories must be a positive integer.")

    n_trajectories = int(n_trajectories)

    if n_trajectories < 1:
        raise ValueError("n_trajectories must be a positive integer.")

    levels = [
        np.unique(combos[:, dim])
        for dim in range(combos.shape[1])
    ]

    reference = np.asarray(
        [factor_levels[0] for factor_levels in levels],
        dtype=np.int64,
    )

    observed_lookup = {
        tuple(map(int, row)): idx
        for idx, row in enumerate(combos)
    }

    reference_tuple = tuple(map(int, reference))

    if reference_tuple not in observed_lookup:
        raise ValueError(
            "The all-minimum diagonal reference is not an observed "
            f"combination: {dict(zip(heads, reference_tuple))}"
        )

    n_steps = max(
        len(factor_levels)
        for factor_levels in levels
    )

    eligible_ids = set()

    for _ in range(n_trajectories):
        for step in range(n_steps):
            row = []

            for factor_levels in levels:
                if step < len(factor_levels):
                    value = factor_levels[step]
                else:
                    value = rng.choice(factor_levels)

                row.append(int(value))

            candidate_id = observed_lookup.get(tuple(row))

            if candidate_id is not None:
                eligible_ids.add(candidate_id)

    eligible = np.asarray(
        sorted(eligible_ids),
        dtype=int,
    )

    if eligible.size == 0:
        raise ValueError(
            "The diagonal trajectories did not generate any observed "
            "combinations."
        )

    normalized_combinations = np.zeros(
        combos.shape,
        dtype=float,
    )

    for dim, factor_levels in enumerate(levels):
        if len(factor_levels) > 1:
            ranks = np.searchsorted(
                factor_levels,
                combos[:, dim],
            )

            normalized_combinations[:, dim] = (
                ranks / (len(factor_levels) - 1)
            )

    diagonal_position = normalized_combinations.mean(axis=1)

    distances = np.linalg.norm(
        normalized_combinations
        - diagonal_position[:, None],
        axis=1,
    )

    details = {
        "reference": reference.copy(),
        "normalized_combinations": normalized_combinations,
        "diagonal_position": diagonal_position,
        "distances": distances,
        "reference_by_factor": {
            head: int(value)
            for head, value in zip(heads, reference)
        },
        "n_references": 1,
        "n_trajectories": n_trajectories,
        "n_steps_per_trajectory": n_steps,
        "eligible_combinations": eligible.copy(),
        "n_eligible": len(eligible),
        "progression": "sorted_observed_levels",
        "post_maximum_policy": (
            "randomize_until_all_factors_reach_maximum"
        ),
        "extra_final_randomization": False,
        "factor_value_coverage": _coverage_report(
            combos,
            eligible,
            heads,
        ),
    }

    return eligible, details


# ============================================================
# Configuration validation
# ============================================================

def _validate_configs(configs):
    """Validate the three strategy configuration dictionaries."""
    required = {"orthogonal", "diagonal", "random"}

    if not isinstance(configs, dict):
        raise ValueError("configs must be a dictionary.")

    if set(configs) != required:
        raise ValueError(
            "configs must contain exactly these strategies: "
            f"{sorted(required)}"
        )

    for strategy, config in configs.items():
        if not isinstance(config, dict):
            raise ValueError(
                f"The '{strategy}' configuration must be a dictionary."
            )

    unknown_orthogonal = (
        set(configs["orthogonal"]) - {"reference", "references"}
    )

    unknown_diagonal = (
        set(configs["diagonal"]) - {"n_trajectories"}
    )

    unknown_random = set(configs["random"])

    if unknown_orthogonal:
        raise ValueError(
            "Unknown orthogonal configuration keys: "
            f"{sorted(unknown_orthogonal)}"
        )

    if (
        "reference" in configs["orthogonal"]
        and "references" in configs["orthogonal"]
    ):
        raise ValueError(
            "Specify either 'reference' or 'references', not both."
        )

    if (
        "references" in configs["orthogonal"]
        and not isinstance(
            configs["orthogonal"]["references"],
            (list, tuple, np.ndarray),
        )
    ):
        raise ValueError(
            "'references' must be a list, tuple or NumPy array."
        )

    if unknown_diagonal:
        raise ValueError(
            "Unknown diagonal configuration keys: "
            f"{sorted(unknown_diagonal)}"
        )

    n_trajectories = configs["diagonal"].get(
        "n_trajectories",
        2000,
    )

    if (
        isinstance(n_trajectories, (bool, np.bool_))
        or not isinstance(n_trajectories, (int, np.integer))
        or int(n_trajectories) < 1
    ):
        raise ValueError(
            "diagonal.n_trajectories must be a positive integer."
        )

    if unknown_random:
        raise ValueError(
            "The random configuration does not need parameters. "
            f"Unknown keys: {sorted(unknown_random)}"
        )


# ============================================================
# Revised split strategy: reserve evaluation before training
# ============================================================

def _required_factor_values(combos, target_ids):
    """Return factor values that a structured training set must cover."""
    return {
        (dim, int(value))
        for dim in range(combos.shape[1])
        for value in np.unique(combos[target_ids, dim])
    }


def _coverage_report_for_ids(combos, selected_ids, target_ids, heads):
    """Report coverage of factor values present in the supplied target IDs."""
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
# Find and reuse one covering subset
# ============================================================

def _find_factor_value_cover(
    combos,
    candidate_ids,
    rng,
    target_ids,
    heads,
    n_attempts=1024,
):
    """Find and return one valid factor-value-covering subset.

    Returns global combination IDs. This exact subset is reused later
    when selecting the training set, avoiding independent greedy searches.
    """
    candidate_ids = np.asarray(candidate_ids, dtype=int)

    if candidate_ids.ndim != 1 or candidate_ids.size == 0:
        raise ValueError("The eligible candidate pool is empty.")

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

    for _ in range(max(1, int(n_attempts))):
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
    candidate_ids = np.asarray(candidate_ids, dtype=int)

    if candidate_ids.ndim != 1 or candidate_ids.size == 0:
        raise ValueError("The eligible candidate pool is empty.")

    if len(np.unique(candidate_ids)) != len(candidate_ids):
        raise ValueError("Candidate IDs must be unique.")

    if n_train < 1 or n_train > len(candidate_ids):
        raise ValueError(
            f"n_train must be between 1 and {len(candidate_ids)}."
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
            f"values present in validation/test. Missing values: {missing}"
        )

    candidate_lookup = {
        int(cid): local_id
        for local_id, cid in enumerate(candidate_ids)
    }

    if required_cover_ids is not None:
        required_cover_ids = np.asarray(
            required_cover_ids,
            dtype=int,
        )

        if len(np.unique(required_cover_ids)) != len(required_cover_ids):
            raise ValueError(
                "Required covering IDs must be unique."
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
                "required factor values."
            )

    else:
        best = None

        for _ in range(max(1, int(n_attempts))):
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
        best.extend(
            rng.choice(
                extras,
                size=n_extra,
                replace=False,
            ).tolist()
        )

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

def _diagonal_eligible_multiple_references(combos, heads, config, rng):
    """Generate progressive diagonal trajectories from one or more observed references."""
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

        if isinstance(refs_config, np.ndarray) and refs_config.ndim == 2:
            refs_config = list(refs_config)

        elif isinstance(refs_config, np.ndarray) and refs_config.ndim == 1:
            refs_config = [refs_config]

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
            "Specify either orthogonal.reference or orthogonal.references, not both."
        )

    if (
        "reference" in configs["diagonal"]
        and "references" in configs["diagonal"]
    ):
        raise ValueError(
            "Specify either diagonal.reference or diagonal.references, not both."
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

    if n_combinations < 3 and validation_fraction + test_fraction > 0:
        raise ValueError(
            "At least three unique combinations are needed for nonempty "
            "validation, test and training splits."
        )

    # --------------------------------------------------------
    # 1. Reserve validation and test from all combinations.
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
    # These exact subsets are reused during training selection.
    # This prevents separate randomized greedy searches from
    # estimating different cover sizes.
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

    minimum_cover_sizes = {
        name: len(ids)
        for name, ids in covering_subsets.items()
    }

    common_n_train = max(
        minimum_cover_sizes.values()
    )

    if common_n_train > min(pool_sizes.values()):
        raise ValueError(
            "The reserved validation/test split requires more training "
            "combinations for structured factor coverage than the smallest "
            f"candidate pool can provide. Required size: {common_n_train}; "
            f"candidate pool sizes: {pool_sizes}; "
            f"cover sizes: {minimum_cover_sizes}. "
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
        srng = np.random.default_rng(
            int(strategy_seed)
        )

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
        "eligible_combinations": {
            name: ids.copy()
            for name, ids in pools.items()
        },
        "eligible_pool_sizes": pool_sizes,
        "common_n_train": common_n_train,
        "minimum_structured_cover_sizes": minimum_cover_sizes,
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



'''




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


