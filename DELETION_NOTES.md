DELETION NOTES

Files replaced in branch "análise-completa-7a313-cleanup" tip:
- checkpoints_test/best_model.pt
- logs_test/tensorboard/events.out.tfevents.1781876766.codespaces-b98028.30799.0
- logs_test/tensorboard/events.out.tfevents.1781876810.codespaces-b98028.31189.0
- logs_test/tensorboard/events.out.tfevents.1781876851.codespaces-b98028.31587.0
- memory.db

Why replaced: these files are binary artifacts (model checkpoints, TensorBoard event logs, and a local DB) that significantly increase repository size and are considered non-source artifacts. They should be stored in external object storage (Google Drive, S3, GCS) or in release assets if needed.

Next steps (recommended):
1) Verify that these files are not required for reproducibility in the repo. If they are required, move them to external storage and add a small downloader script or instructions in TRAINING.md.

2) Permanently remove them from the repository history (optional, destructive):
   - Using BFG (simpler):
     a) git clone --mirror git@github.com:malttoem/alsrjepa.git
     b) java -jar bfg.jar --delete-files '*.pt' --delete-files 'events.out.tfevents.*' --delete-files 'memory.db' alsrjepa.git
     c) cd alsrjepa.git
     d) git reflog expire --expire=now --all && git gc --prune=now --aggressive
     e) git push --force

   - Using git filter-repo (recommended):
     a) git clone --mirror git@github.com:malttoem/alsrjepa.git
     b) git filter-repo --invert-paths --paths checkpoints_test/best_model.pt --paths logs_test/tensorboard/events.out.tfevents.1781876766.codespaces-b98028.30799.0 --paths logs_test/tensorboard/events.out.tfevents.1781876810.codespaces-b98028.31189.0 --paths logs_test/tensorboard/events.out.tfevents.1781876851.codespaces-b98028.31587.0 --paths memory.db
     c) git reflog expire --expire=now --all && git gc --prune=now --aggressive
     d) git push --force

3) After history rewrite, inform all collaborators to reclone or run appropriate commands to realign their local clones.

If you want, I can prepare the exact command lines and a script to run locally to perform the history rewrite (I cannot perform the rewrite and force-push from here).
