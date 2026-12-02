"""One record's label and held-out flag (WP22 decisions 4, 7a, 7b).

    ungrouped   no group: in no partition
    heldout     a held-out-genus record in a training group: never trained on
    train, validation, test   otherwise, its group's partition

heldout_genus = 1 for every record whose lineage genus is held out, in every
partition (background records have no genus, so never).
"""
from __future__ import annotations

LABELS = ["train", "validation", "test", "heldout", "ungrouped"]


def label_record(source, group, genus, partition_of, heldout):
    """partition_of: {(source, group): partition}. -> (label, heldout_genus)."""
    flag = 1 if genus and genus in heldout else 0
    if not group:
        return "ungrouped", flag
    try:
        p = partition_of[(source, group)]
    except KeyError:
        raise KeyError(f"{source} group {group!r} has no partition") from None
    if p == "train" and flag:
        return "heldout", flag
    return p, flag
