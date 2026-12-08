# Experiment input readiness and lifecycle integration

`ml.alphazero_lite.experiment_readiness.check_readiness` provides repeatable,
non-scientific readiness checks. A caller supplies the same production
authenticator/consumer used by its frozen command. Each invocation gets a new
scratch path and a create-only JSON report path:

```python
report = check_readiness(
    repository_root,
    scratch_root,
    report_path,
    lambda scratch: authenticate_production_inputs(scratch),
)
```

The scratch directory is removed after the check. The report binds source
commit/tree, records before-and-after clean/dirty status, and confirms that
immutable lifecycle attempt records were unchanged after scratch cleanup and
report publication. Dirty checkouts are labeled `development-readiness`; only a
clean checkout with unchanged source identity is labeled `clean-source-readiness`.
Readiness does not call
`freeze_attempt` or `execute_attempt`; use new scratch and report paths when
repeating it.

Use `experiment_lifecycle.copy_registered_inputs` when a verifier must test
physical copies. It rejects missing, symlinked, special, or hash-mismatched
inputs. Use `registered_input_path` to resolve a registered path in physical-copy
mode; absent mappings and missing copy targets fail closed.

The reference synthetic integration is
`ExperimentLifecycleTests.test_success_archive_publication_and_safe_cleanup`.
Readiness and the actual frozen child call the same authenticator in
`experiment_readiness_reference.py`; the test verifies the copied authenticator
and lifecycle source are byte-identical to the test process versions. The
authenticator copies, physically resolves, and parses the registered manifest
and transitive JSONL dependency. It then freezes the exact argv/configuration,
executes through `execute_attempt`, verifies receipts and declared outputs,
archives and checks archive integrity, and prepares publication. Companion
tests cover malformed authenticated JSON, missing/unmapped transitive inputs,
path aliases, protected/report destinations, and attempt preservation. These
are implementation regressions only; they do not authorize a research workload.
