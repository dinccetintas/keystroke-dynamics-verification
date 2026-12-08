# 004 — What unlocks the evaluation subjects

- **Date:** 2026-12-03
- **Status:** accepted (2026-12-03); tightens the lockbox of decision 001
- **Phase:** protocol

## Question

Decision 001 and the project rules say no number is produced for evaluation subjects until a freeze
record is committed and tagged `pre-eval-freeze`. The Day 1 independent audit found that the loader
enforced less: it unlocked evaluation subjects as soon as `configs/eval_freeze.yaml` existed. An
uncommitted record, or a record written and later edited, would have opened the lockbox before the
freeze was in git, and nothing would have shown it. How strict should the lock be?

## Hypothesis and prediction (written before the experiment)

Not an empirical question; no experiment. The constraint that shapes the answer: the submission is
a zip built with `git archive`, which carries no `.git` directory and no tags. A lock that always
requires the tag would make the evaluation step impossible to run from the submission.

## Options considered

| Option | For | Against |
| --- | --- | --- |
| **A. Require git when git is there** | Inside the working repository the lock enforces the full rule; the submission archive still runs | Outside git, presence of the file is trusted |
| B. Always require the tag | Strictest | The assessors cannot run the evaluation from the zip |
| C. Keep the file-existence check | Simplest | The rule is protected only by discipline; the audit's scenario stays open |

## Experiment

None. The behaviour is pinned by tests on throw-away git repositories (`tests/test_cmu_loader.py`):
missing, untracked, committed without tag, tag placed before the record existed, and record edited
after the tag all stay locked; committed and tagged unlocks; outside git, the record alone unlocks.

## Evidence

Audit of 2026-12-03 (independent sub-agent that saw the code, the brief and the rules but not our
results). It found no path producing evaluation numbers, and this gap between the rule and the lock.

## Contribution

Not applicable.

## Decision

Option A. `freeze_is_committed(record, repo_root)` unlocks evaluation subjects when:

- inside a git checkout: the tag `pre-eval-freeze` exists, the record exists in the tagged commit,
  and the working copy of the record is unchanged since that tag;
- outside git (the submission archive, which is itself built from the frozen commit): the record
  exists.

Data, configuration and freeze paths are anchored to the repository root, so the lock does not
depend on the directory the code is run from.

What we give up: outside git the lock trusts the archive. That is the assessors' copy, made from the
frozen commit, so there is nothing to protect against there.

## Risks and follow-ups

- `load_cmu` keeps the `freeze_record` and `repo_root` parameters because the tests need them. A
  caller could point them at another file to get around the lock. Rule: scripts never pass these
  parameters; the Day-gate audit checks this with a search.
- A future evaluation script must call the loader, not read the CSV itself; the same audit checks
  that no other code reads the data file directly.

## Sources

- Decision 001, section 1 ("Lockbox"); project rules (evaluation lock).
- Day 1 audit report (2026-12-03).
