#!/usr/bin/env bash
set -euo pipefail

# Keep the original hashed bundles from the two most recent successful Pages
# builds, so tabs opened before a deployment can still start lazy workers.
runs=$(gh run list --repo "$GITHUB_REPOSITORY" --workflow pages.yml --branch main \
  --status success --limit 10 --json databaseId,event \
  --jq '[.[] | select(.event == "push" or .event == "workflow_dispatch")][:2] | .[].databaseId')

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
for run in $runs; do
  previous="$work/$run"
  mkdir -p "$previous/assets"
  artifacts=$(gh api "repos/$GITHUB_REPOSITORY/actions/runs/$run/artifacts" \
    --jq '.artifacts[] | select(.expired == false) | .name')
  if grep -Fxq 'vocalis-app-assets' <<<"$artifacts"; then
    gh run download "$run" --repo "$GITHUB_REPOSITORY" --name vocalis-app-assets --dir "$previous/assets"
  elif grep -Fxq 'github-pages' <<<"$artifacts"; then
    # Releases published before the dedicated assets artifact was added.
    gh run download "$run" --repo "$GITHUB_REPOSITORY" --name github-pages --dir "$previous"
    tar -xf "$previous/artifact.tar" -C "$previous" ./assets
  else
    echo "No retained assets available from run $run"
    continue
  fi
  # Content-hashed files are immutable. Always prefer the new build if a name
  # exists in both. Do not copy the old HTML, models or other unversioned files.
  cp -an "$previous/assets/." dist/assets/
done
