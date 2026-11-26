#!/bin/bash
# Usage: reformat-pr.sh <old-branch> [new-branch] [remote]
#   remote = the git remote that points to ParaS-Ecosystem/CLAP-Library (default: upstream, then origin)
# Replays each commit of <old-branch> (based on pre-format main da7c3f7, PR #35)
# onto <remote>/main, clang-formatting every commit with the repo's .clang-format.
set -euo pipefail
OLD=$1; NEW=${2:-$1-formatted}
REMOTE=${3:-$(git remote | grep -qx upstream && echo upstream || echo origin)}
PREFMT=da7c3f7c51286adae3fdae77bb54dd06e44a95a2   # last pre-format main commit (#35)

CFV=$(clang-format --version)
[[ $CFV == *"21.1.8"* ]] || { echo "need clang-format 21.1.8, got: $CFV"; exit 1; }
[[ -z $(git status --porcelain --untracked-files=no) ]] || { echo "working tree has uncommitted changes; commit or stash first"; exit 1; }

echo "using remote '$REMOTE' -> $(git remote get-url "$REMOTE")"
git fetch -q "$REMOTE" main
BASE="$REMOTE/main"
for f in .clang-format .git-blame-ignore-revs; do
  git cat-file -e "$BASE:$f" 2>/dev/null || {
    echo "ERROR: $BASE has no $f, so it is not the reformatted ParaS-Ecosystem main."
    echo "Add the real repo:  git remote add upstream https://github.com/ParaS-Ecosystem/CLAP-Library.git"
    echo "then rerun:         $0 $OLD $NEW upstream"
    exit 1; }
done
git merge-base --is-ancestor $PREFMT "$OLD" || { echo "$OLD is not based on #35 ($PREFMT); rebase it onto $PREFMT first"; exit 1; }
git rev-parse -q --verify "refs/heads/$NEW" >/dev/null && { echo "branch $NEW already exists; delete it or pick another name"; exit 1; }

git switch -q -c "$NEW" "$BASE"
for c in $(git rev-list --reverse "$PREFMT..$OLD"); do
  git read-tree -u --reset "$c"                                        # exact tree of the PR commit
  git checkout "$BASE" -- .clang-format .github .git-blame-ignore-revs # keep main's format/CI files
  git ls-files -z -- '*.c' '*.cc' '*.cpp' '*.cxx' '*.h' '*.hh' '*.hpp' '*.hxx' \
    | xargs -0 -r clang-format --style=file -i
  git add -A
  git commit -q -C "$c"                                                # keep original message/author
  echo "replayed: $(git log -1 --format='%h %s')"
done
git diff --stat "$BASE" | tail -1
