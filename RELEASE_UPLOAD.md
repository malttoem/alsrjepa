# Release upload instructions for large artifacts (checkpoints)

You asked to "manter-release" for the checkpoint artifact. The repository should NOT contain the binary checkpoint directly. Instead, upload it as a GitHub Release asset or to external storage (S3/GCS/Drive) and link to it from the repo.

Option A — Upload to a GitHub Release (manual)
1. In the repository, go to "Releases" → "Draft a new release".
2. Set tag (e.g., v0.2-checkpoint) and title (e.g., "Checkpoint - best_model.pt").
3. Drag and drop the file `best_model.pt` into the "Attach binaries by dropping them here" area.
4. Publish the release.

Option B — Upload to S3 and add a small downloader script (recommended for automation)
1. Upload the file to an S3 bucket (private or public) e.g. `s3://my-bucket/alsrjepa/checkpoints/best_model.pt`.
2. Add a small downloader script to repo (scripts/download_checkpoint.sh):

```bash
#!/bin/bash
# Usage: ./scripts/download_checkpoint.sh s3://bucket/path/to/best_model.pt ./checkpoints/best_model.pt
SRC_URL=${1}
DEST=${2:-./checkpoints}
mkdir -p $(dirname "${DEST}")
aws s3 cp "${SRC_URL}" "${DEST}"
```

3. Add instructions to TRAINING.md describing how to download the checkpoint before training/evaluation.

Option C — Google Drive (manual)
1. Upload `best_model.pt` to Google Drive.
2. Create a shared link and add instructions in TRAINING.md explaining how to download with `gdown` or via web.

What I have done in this branch
- Replaced the checkpoint file in the branch tip with a placeholder (so the repo no longer holds the binary). If you want it preserved in a release, upload the binary via the GitHub Releases UI and I'll update README/TRAINING.md with the link.

If you want, I can:
- Create a draft release for you (I cannot upload the binary from here, but I can prepare the release notes and the release draft metadata file), or
- Add a scripts/upload_checkpoint_to_release.sh helper that uses GitHub CLI to upload a file you specify.
