#!/usr/bin/env bash
# --- cuDNN fix (Hoffman2-specific) ---
CUDNN_PATH=$(find ~/.conda/envs/hedging \
    -name "libcudnn*.so*" -exec dirname {} \; 2>/dev/null | head -1)
export LD_LIBRARY_PATH="${CUDNN_PATH}:${LD_LIBRARY_PATH:-}"
unset LC_ALL
export LANG=C
# --- end cuDNN fix ---

set -euo pipefail

repo_root="$(git rev-parse --show-toplevel)"
remote="${1:-overleaf}"
branch="${2:-master}"
tmp_dir="$(mktemp -d)"
worktree="$tmp_dir/overleaf"

cleanup() {
  git -C "$repo_root" worktree remove --force "$worktree" >/dev/null 2>&1 || true
  rm -rf "$tmp_dir"
}
trap cleanup EXIT

git -C "$repo_root" fetch "$remote" "$branch"
git -C "$repo_root" worktree add --detach "$worktree" "FETCH_HEAD"

rsync -a --delete \
  --exclude='.git' \
  "$repo_root/paper/" \
  "$worktree/"

git -C "$worktree" add -A
if git -C "$worktree" diff --cached --quiet; then
  echo "Overleaf is already up to date."
  exit 0
fi

git -C "$worktree" commit -m "Sync paper from project repo"
git -C "$worktree" push "$remote" "HEAD:$branch"
