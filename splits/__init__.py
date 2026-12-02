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

Nothing here reads files other than the spec: the record loader (part 2c)
builds a DrawInput and everything downstream works on that.
"""
