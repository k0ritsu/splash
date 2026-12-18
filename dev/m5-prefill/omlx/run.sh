#!/bin/sh
set -eu
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
base=/Applications/oMLX.app/Contents/Resources/Python
export PYTHONPATH="$base/..:$base/framework-mlx-base/lib/python3.11/site-packages"
export PYTHONDONTWRITEBYTECODE=1
rev=e8041afff60db499897d6da6e7f5ee1e45b78afe
repo=onthehub97
manifest=sources.sha256
if [ "${M5_NEWER:-0}" = 1 ]; then
  repo=jundot
  rev=03e754ba65a499ff12a074584a6e619d9dbabbc2
  manifest=newer.sha256
fi
mkdir "$work/ml5"
while read -r hash file; do
  curl -fsSL --retry 3 "https://raw.githubusercontent.com/$repo/omlx/$rev/omlx/patches/mistral_large5/$file" -o "$work/ml5/$file"
done < "$manifest"
(cd "$work/ml5" && shasum -a 256 -c -) < "$manifest" >&2
"$base/cpython-3.11/bin/python3" -u prefill.py "$work" "$@"
