# RustPainter

## Git conventions

* Never add `Co-Authored-By` or other AI/assistant attribution trailers to commits.
* Preserve the repository's existing Git author configuration. Do not modify `user.name`, `user.email`, signing configuration, or other Git identity settings.

## Test workflow

* The user owns test execution. Agents must not run tests, simulations, benchmarks,
  timing probes, live-paint tools, or the application unless the user explicitly asks
  for a specific command to be run.
* Do not treat implementation requests, bug fixes, cleanup work, or requests to
  "verify" a change as permission to run tests. Review changes statically and report
  what the user should run when useful.
* If the user explicitly asks for a test run, run only the requested scope. Never
  expand it to the full suite without separate permission.
* GUI tests must mock every modal dialog they can open. An unexpected modal must
  fail immediately instead of waiting for interactive input.
