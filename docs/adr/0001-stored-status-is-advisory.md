# The `status` stored in `accuracy.csv` is advisory; the verdict is recomputed

`fill_one` writes a `PASS` / `PARTIAL` / `MISS` status into `accuracy.csv` using the `accuracy_min_pct` of the run that produced it, but `report` and `swap` never trust that column: `acc_verdict` re-derives pass/fail from the stored `score` against the **current** profile. We keep both on purpose so that `report --profile long` can re-judge old results under new rules without a new sweep — which means a row stored as `MISS` can legitimately show as a pass in a report.

## Consequences

- A mismatch between the `status` column of `accuracy.csv` and the verdict in the report is expected, not a bug. Do not "fix" it by re-writing historical rows or by reading the verdict from the CSV.
- The durable value of a row is the `score` (`hits/needles`), not the `status`. Any new rule must be expressible as a function of `score`.
- `acc_verdict` returns `None` for a request error or unparseable score, distinct from `"fail"`: a transport failure is never a model verdict. Keep that distinction when adding statuses.