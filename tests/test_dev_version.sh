#!/bin/bash
# test_dev_version.sh — a build that cuts no release (FAST_DEV, ad-hoc) reports the newest -ultra release tag
# behind HEAD, ignoring inherited upstream plain vYY.M.N tags and pre-releases, or falls back to the plist.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
plist="$tmp/Info.plist"
/usr/libexec/PlistBuddy -c "Add :CFBundleShortVersionString string 26.10.3-ultra.1" "$plist" >/dev/null
fail=0
check() { if [ "$2" = "$3" ]; then :; else echo "FAIL $1: got '$2', want '$3'"; fail=1; fi; }
repo="$tmp/repo"; git init -q "$repo"
c() { git -C "$repo" -c user.name=t -c user.email=t@t commit -q --allow-empty -m "$1"; }
c one
check "no tag" "$(bash "$ROOT/scripts/dev-version.sh" "$repo" "$plist")" "26.10.3-ultra.1"
git -C "$repo" tag v26.11.0; c upstream
check "upstream plain tag is ignored" "$(bash "$ROOT/scripts/dev-version.sh" "$repo" "$plist")" "26.10.3-ultra.1"
git -C "$repo" tag v26.11.1-ultra; c two; git -C "$repo" tag v26.11.2-ultra; c three
check "newest ultra release tag behind HEAD" "$(bash "$ROOT/scripts/dev-version.sh" "$repo" "$plist")" "26.11.2-ultra"
git -C "$repo" tag v26.11.2-ultra.1; c four
check "numbered ultra revision tag behind HEAD" "$(bash "$ROOT/scripts/dev-version.sh" "$repo" "$plist")" "26.11.2-ultra.1"
git -C "$repo" tag v26.11.3-ultra-pre-release.1
check "a pre-release tag is not a release" "$(bash "$ROOT/scripts/dev-version.sh" "$repo" "$plist")" "26.11.2-ultra.1"
git -C "$repo" tag not-a-version
check "other tags are ignored" "$(bash "$ROOT/scripts/dev-version.sh" "$repo" "$plist")" "26.11.2-ultra.1"
exit $fail
