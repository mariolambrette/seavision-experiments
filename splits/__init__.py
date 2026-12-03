"""The v3 split (schedule WP22): config-driven, shared by the trial run and the
real draw. Decisions: project doc "WP22 config decisions"; the config:
experiments/v3_split/spec.yaml.

    spec.py       load the spec (duplicate keys refused); fingerprint `rules`
    allocate.py   hash order; largest-remainder counts; groups to partitions;
                  eligible and held-out genera
    standards.py  what a draw holds (the four standards and what is reported)
                  and which standards it misses
    label.py      one record's label and held-out flag
    draw.py       one draw; the real draw's attempts; the trial run
    records.py    the record list (from the shards and the collation), and
                  the DrawInput built from it
    trialsum.py   what the trial run writes, and the limits it proposes
    cut.py        the real draw, the working split files, checks 1-12
    publish.py    the split per public unit, and check 13

Only records.py, cut.py and publish.py read or write data files; the rest
works on a DrawInput.
"""
