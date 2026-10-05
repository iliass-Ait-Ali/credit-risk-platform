# Legacy V0 archive

V0 is preserved as read-only historical evidence under `legacy_v0/`. It is not
installed, linted, typed, tested, packaged, or supported by the quickstart.

| Archived material | Location |
| --- | --- |
| Original notebooks | `legacy_v0/notebooks/` |
| Original Python modules and examples | `legacy_v0/src/` |
| Conflicting requirements and installers | `legacy_v0/installers/` |
| Superseded guides and project prompts | `legacy_v0/docs/` |
| Verified baseline evidence | `reports/baseline/` |
| Original fitted models (local only) | `models/` |
| Original processed data (local only) | `data/processed/` |

The archive is the “before” case: its reported metrics are reproducible, but its
inference path is incomplete, it does not use relational tables in the fitted
model, and it lacks the operational governance provided by V2. The only allowed
V2 access to V0 assets is the documented read-only baseline reader.

V0 binaries and multi-gigabyte data remain intentionally excluded from Git.
Reference hashes are recorded in `reports/baseline/` and
`reports/audit/pre_remediation.json`.
