from collections import Counter, defaultdict

DEFAULT_REQUIRED_PROBES = (
    "omni_text",
    "omni_vision",
    "omni_audio",
    "omni_av",
)


def validate_probe_coverage(
    items,
    results,
    required_probes=DEFAULT_REQUIRED_PROBES,
):
    """
    Validate probe coverage for each dataset item.

    A missing probe must never be treated as
    an incorrect model prediction.
    """

    if (
        not required_probes
        or len(set(required_probes)) != len(required_probes)
    ):
        raise ValueError(
            "required_probes must be nonempty and unique"
        )

    item_ids = [item["item_id"] for item in items]

    if len(item_ids) != len(set(item_ids)):
        raise ValueError("Duplicate dataset item IDs")

    known_ids = set(item_ids)
    required = set(required_probes)

    observed = defaultdict(set)
    seen = set()

    for result in results:
        item_id = result["item_id"]
        probe = result["probe"]
        key = (item_id, probe)

        if item_id not in known_ids:
            raise ValueError(
                f"Unknown item_id: {item_id}"
            )

        if key in seen:
            raise ValueError(
                f"Duplicate probe result: {key}"
            )

        seen.add(key)

        if (
            probe in required
            and isinstance(result.get("solved"), bool)
        ):
            observed[item_id].add(probe)

    details = []

    for item_id in item_ids:
        missing = sorted(required - observed[item_id])

        details.append({
            "item_id": item_id,
            "probe_coverage_complete": len(missing) == 0,
            "missing_probes": missing,
            "eligible_for_shortcut_classification": (
                len(missing) == 0
            ),
        })

    counts = Counter(
        "complete"
        if detail["probe_coverage_complete"]
        else "incomplete"
        for detail in details
    )

    return {
        "total_items": len(item_ids),
        "complete_items": counts["complete"],
        "incomplete_items": counts["incomplete"],
        "required_probes": list(required_probes),
        "items": details,
    }
