#!/bin/bash
# Safe git init for Kirana (GitHub only). Run from repo root; does not push.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

GITHUB_REMOTE="${GITHUB_REMOTE:-https://github.com/USER/kirana.git}"
GIT_USER_NAME="${GIT_USER_NAME:-Daniil Sereda}"
# Global git uses dsereda@ptsecurity.com — set personal email for public GitHub:
GIT_USER_EMAIL="${GIT_USER_EMAIL:-marvolo04@mail.ru}"

if [[ "$GITHUB_REMOTE" == *YOUR_USER* ]] || [[ "$GITHUB_REMOTE" == *github.com/USER/* ]]; then
  echo "WARNING: GITHUB_REMOTE looks like a placeholder: $GITHUB_REMOTE"
  echo "         Set your real GitHub URL before git push (see README «Публикация в GitHub»)."
fi

if [ -d .git ]; then
  echo "Already a git repo: $ROOT/.git"
else
  git config --local init.defaultBranch main 2>/dev/null || true
  if git init -b main >/dev/null 2>&1; then
    echo "Initialized empty git repo in $ROOT (branch main)"
  else
    git init
    git branch -m main
    echo "Initialized empty git repo in $ROOT (branch renamed to main)"
  fi
fi

# Legacy repos: first branch was master
if git symbolic-ref -q HEAD >/dev/null 2>&1; then
  current_branch="$(git symbolic-ref --short HEAD)"
  if [ "$current_branch" = "master" ]; then
    git branch -m main
    echo "Renamed branch master → main"
  fi
fi

git config --local user.name "$GIT_USER_NAME"
git config --local user.email "$GIT_USER_EMAIL"
git config --local core.hooksPath .githooks

if git remote get-url origin >/dev/null 2>&1; then
  echo "remote origin already set: $(git remote get-url origin)"
else
  git remote add origin "$GITHUB_REMOTE"
fi

git config --local remote.origin.pushurl "$GITHUB_REMOTE"

chmod +x .githooks/pre-push 2>/dev/null || true

echo ""
echo "Local git configured:"
echo "  branch     = $(git symbolic-ref --short HEAD 2>/dev/null || echo '(no commits yet)')"
echo "  user.name  = $(git config --local user.name)"
echo "  user.email = $(git config --local user.email)"
echo "  hooksPath  = $(git config --local core.hooksPath)"
echo "  origin     = $(git remote get-url origin)"
echo "  pushurl    = $(git config --local remote.origin.pushurl)"
echo ""
echo "Edit GITHUB_REMOTE / GIT_USER_EMAIL and re-run if needed."
echo "Then: git add … && git commit … && git push -u origin main   (when ready)"
