# CI workflow (pending install)

`github-actions-ci.yml` is the GitHub Actions workflow for this repo. It lives
here because the automation that maintains this repository (a GitHub App) does
not have the `workflows` permission, and GitHub refuses pushes from such Apps
that touch `.github/workflows/`.

To enable CI, a maintainer can either:

- grant the GitHub App the **Workflows: Read and write** permission, or
- copy the file manually:

```bash
mkdir -p .github/workflows
cp ci/github-actions-ci.yml .github/workflows/ci.yml
git add .github/workflows/ci.yml && git commit -m "Enable CI" && git push
```
