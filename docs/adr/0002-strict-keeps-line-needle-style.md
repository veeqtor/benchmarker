# Profile `strict` keeps the incomparable `line` needle style

Profile `strict` reproduces the decision rules of version 2.2, which hid values by line number ("Line 123: the value is 8451") rather than by the `keyed` style that later profiles use ("Project kelmora: access code 41872"). We kept `line` even though its recall results are knowingly not comparable with `keyed`, because dropping it would make 2.2 results and 2.3 results impossible to reconcile — the whole point of the profile.

## Consequences

- Never compare recall scores across the two styles. The README says so explicitly, and a report mixing them would be misleading.
- `strict` is a compatibility artifact, not a quality tier. Do not "improve" it by switching its `needle_style` — that would silently turn it into a fourth rule set.
- Adding a profile means choosing a style consciously; a profile that changes `needle_style` cannot be compared against one that does not.