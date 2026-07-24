# RELEASE_UPLOAD

Guidance for publishing large artifacts (checkpoints)

Option A — Upload to a GitHub Release (manual)
1. In the repository, go to "Releases" → "Draft a new release".
2. Set tag (for example `v0.2.0-rc1`) and title (for example "Checkpoint - best_model.pt").
3. Drag and drop the file `best_model.pt` into the "Attach binaries" area and publish the release.

Option B — Upload to S3 and add a downloader script (recommended for automation)
1. Upload the file to an S3 bucket (private or public) e.g. `s3://my-bucket/alsrjepa/checkpoints/best_model.pt`.
2. Add a small downloader script to repo (scripts/download_checkpoint.sh) and document usage in TRAINING.md.

Option C — Google Drive (manual)
1. Upload `best_model.pt` to Google Drive.
2. Provide a shared link and document download instructions using `gdown` or the web.

The repository contains helper scripts in `scripts/` to create a draft Release and upload assets using the GitHub CLI.
