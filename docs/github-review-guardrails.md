# Code Owners And Reviews

Who has to approve a pull request in this repo, and how to own an eval.
The rules live in [`.github/CODEOWNERS`](../.github/CODEOWNERS).

## Who Approves What

- **Shared code** is owned by the maintainers team,
  `@danish-foundation-models/dfm-evals-maintainers`. That covers the CLI,
  registry (`_exports.py`), suites (`eval-sets.yaml`), scorers, tournament,
  sandboxes, configs, packaging, `docs/`, `lumi/` and `.github/`. A pull
  request that touches any of it needs a maintainer's approval.
- **Evals have no owner by default.** A pull request that only touches
  unowned evals, their tests or the README needs one approval from anyone with
  write access other than its author. GitHub does not request a reviewer for
  unowned files, so ask someone yourself.
- **An eval can have an owner.** The owner is asked to review every pull
  request that touches the eval, and it needs their approval or a
  maintainer's.

A new task does not need an entry in `dfm_evals/_exports.py`: tasks under
`dfm_evals/tasks/` are discovered automatically (see Task Layout below). So
adding an eval usually needs no maintainer, unless it also adds dependencies
or changes a suite.

## Owning An Eval

Owning an eval makes sense when it feeds reported results, or when you
maintain its dataset. To own one, add its paths to the "Evals with an owner"
section of `.github/CODEOWNERS`, with yourself and the maintainers team:

```text
/dfm_evals/tasks/my_task/    @you @danish-foundation-models/dfm-evals-maintainers
/tests/test_my_task.py       @you @danish-foundation-models/dfm-evals-maintainers
```

The team is on the line because GitHub does not count a pull request author's
own approval. If you were the only owner, nobody could approve your own changes
to your eval. With the team there:

- your own pull requests need one maintainer's approval;
- other people's pull requests need your approval or a maintainer's, and you
  are always asked.

Changes to `.github/CODEOWNERS` need a maintainer, so they review ownership
changes. A folder per eval keeps it to one line.

## Repository Settings

The ruleset on `main` should have:

1. Require a pull request before merging.
2. Require review from Code Owners.
3. Required approvals: `1`. Without it, a pull request that only touches
   unowned files can be merged by its author with no review at all.
4. No bypass list, so admins follow the same rules.

The maintainers team must be visible and have write access to the repo, and
so must every person named in `CODEOWNERS`. GitHub ignores an owner that
lacks it.

## Task Layout

New task entry points can use any of these layouts:

- `dfm_evals/tasks/my_task.py`
- `dfm_evals/tasks/my_task/task.py`
- `dfm_evals/tasks/my_task/my_task.py`

That is enough for the task to show up through the registry.
