# Repository housekeeping applied to this branch

- Added .gitignore to prevent future commits of models, logs, DBs, and common temp files.
- Replaced large binary artifacts at the tip of the branch with placeholders and added DELETION_NOTES.md describing how to fully purge them from history.

What I DID NOT do in this commit:
- I did NOT rewrite repository history (git filter-repo/BFG) because that operation requires a force-push and coordination with repository owners; I provided instructions in DELETION_NOTES.md and can prepare a script for you to run locally.

Next actions I recommend (I can continue if you confirm):
1. Run CI on the updated PR (GitHub Actions will trigger automatically for the PR). Review failures and I'll fix the code/tests as needed.
2. If you want the binaries fully removed from history, run the git filter-repo commands (instructions included) or tell me to prepare a script.

