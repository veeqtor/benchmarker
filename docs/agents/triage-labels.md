# Triage Labels

The skills speak in terms of five canonical triage roles. This file maps those roles to the actual label strings used in this repo's issue tracker.

| Canonical role    | Label in our tracker    | Meaning                                  |
| ----------------- | ----------------------- | ---------------------------------------- |
| `needs-triage`    | `needs-triage`          | Maintainer needs to evaluate this issue  |
| `needs-info`      | `needs-info`            | Waiting on reporter for more information |
| `ready-for-agent` | `ready-for-development` | Fully specified, ready for an AFK agent  |
| `ready-for-human` | `ready-for-development` | Requires human implementation            |
| `wontfix`         | `wontfix`               | Will not be actioned                     |

When a skill mentions a role (e.g. "apply the AFK-ready triage label"), use the corresponding label string from this table.

## Both "ready" roles share one label

`ready-for-agent` and `ready-for-human` both map to `ready-for-development`. This is deliberate: this repo does not distinguish work an agent may pick up from work a human must implement. Consequences for skills:

- Never expect to tell the two roles apart from labels alone. Read the issue body.
- Applying a label twice is idempotent here — it collapses, not duplicates.
- If a skill needs the distinction (e.g. to size the AFK queue), surface that it cannot be answered by labels rather than inventing a split.

## Creating these labels

`gh label create <label>` is the intended route, but the `gh` CLI is not installed on current dev machines and the GitHub MCP server has no label-creation tool. Pending, in this order, before first use:

1. `needs-triage`
2. `needs-info`
3. `ready-for-development`
4. `wontfix`

Until then, note the intended label in the issue body instead of silently skipping it.

Edit the "Label in our tracker" column to match whatever vocabulary you actually use.