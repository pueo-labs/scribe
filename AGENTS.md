# Repository instructions

## Working on Scribe

Start with [CONTRIBUTING.md](CONTRIBUTING.md). For recording, providers,
diagnostics or storage, read [SECURITY.md](SECURITY.md) and
[Responsible Use](docs/RESPONSIBLE_USE.md). Commit only synthetic media and
transcripts. A coding task does not authorize device access, live recording,
provider transmission or spending. Branch and release housekeeping stays
within the authorization for the task.

Use the [test guide](tests/README.md) for focused checks and the
[contributor checks](CONTRIBUTING.md#required-checks) for the full gate,
including strict typing and 81% combined statement-and-branch coverage.
Exercise a changed conversion flow end to end with synthetic media and inspect
the exit status and output. Consider property or differential checks when
they can independently verify parser or state behavior. Review the change
and its failure paths yourself. Record the candidate SHA, environment,
outcomes and skipped checks. Device and provider claims require separately
authorized live evidence.

## Start tidy, stop tidy

Work in this repository may come from several agent tools, and sessions can end
partway through a task.

- **Check first.** Before starting new work, run `git fetch --prune` and check
  `git worktree list`, local and remote branches, and open pull requests.
  Finish, merge, or park leftover work instead of starting a parallel attempt.
  Squash merges hide merged work from ancestry, so check pull request state,
  not only `git branch --merged`.
- **Checkpoint and hand off.** Commit and push at meaningful checkpoints.
  Before stopping, leave a short handoff note (in the pull request or commit
  message) saying what is done and what is next.
- **Keep the tree clean.** Test fixtures, scratch scripts, logs, and generated
  output go only in the designated test or temp locations or the gitignored
  `.agent/` directory. Never leave throwaway test files elsewhere in the tree,
  and remove scratch artifacts before finishing.
- **Keep branches short-lived.** Merge promptly and delete branches after
  merge. Keep GitHub current: push finished work, update or close pull
  requests, and close finished issues.
- **Goal state.** One `main` with CI passing. Never leave `main` red or work
  stranded on side branches.
- **Remove only with evidence.** Remove a worktree or branch only once its
  work is merged, contained in `main`, or pushed to the remote. Never use
  `--force` to remove one. Report anything uncertain instead of deleting it.
  Run `git worktree prune` for entries whose directories are gone.
- **Ask when unclear.** If it is unclear whether leftover work should be
  finished, kept, or removed, or what the intended state is, stop and ask
  instead of guessing.

## References

- Stale worktrees left across sessions, including worktrees left by a different
  agent tool on the same repository:
  <https://github.com/anthropics/claude-code/issues/26725>
- A cleanup loop using `git worktree remove --force` deleted worktrees and
  their uncommitted changes:
  <https://mergify.com/blog/the-day-my-ai-agent-deleted-29-git-worktrees>
- Leaving a clean state at the end of each session:
  <https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents>
