# DELETION_NOTES

The cleanup branch replaced several large binary artifacts at the branch tip with placeholders to avoid storing checkpoints and logs in the repository. The files replaced were:

- checkpoints_test/best_model.pt
- logs_test/tensorboard/events.out.tfevents.*
- memory.db

If you need these files permanently removed from the repository history, use tools such as BFG or git-filter-repo and follow the steps described in the original deletion notes. Rewriting history is destructive and requires coordination with all collaborators.
