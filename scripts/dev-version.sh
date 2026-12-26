#!/bin/bash
# The version a build that cuts no release stamps: the newest -ultra release tag
# (vYY.M.N-ultra or vYY.M.N-ultra.U) behind HEAD, ignoring inherited upstream
# plain vYY.M.N tags and pre-releases; the plist's version when no ultra tag exists.
# Usage: dev-version.sh <repo> <Info.plist>
set -euo pipefail
tag="$(git -C "$1" describe --tags --abbrev=0 --match 'v[0-9]*.[0-9]*.[0-9]*-ultra*' --exclude '*-pre-release*' 2>/dev/null || true)"
if [[ "$tag" =~ ^v([0-9]+\.[0-9]+\.[0-9]+-ultra(\.[0-9]+)?)$ ]]; then
    echo "${BASH_REMATCH[1]}"
else
    /usr/libexec/PlistBuddy -c "Print :CFBundleShortVersionString" "$2"
fi
