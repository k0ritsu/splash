#!/bin/sh
# Real checkpoint regression. Run from the repository root after make.
set -eu
model=${1:?pass the NemoChonk Nano model directory}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
unset SPLASH_NANO_PROFILE

run() {
  printf '%s\n' "$prompt" | SPLASH_NANO_RESIDENT="$1" build/splash generate-native "$model" "$2" 2 "$3"
}

check_trace() {
  prompt=$1
  run 0 1 --trace > "$tmp/stream"
  run 1 1 --trace > "$tmp/resident"
  # 72 residuals of three streams, the normalized row and the vocabulary.
  set -- $prompt
  test "$(wc -c < "$tmp/stream")" -eq "$(( $# * (72 * 3 * 3072 + 3072 + 262144) * 4 ))"
  cmp "$tmp/stream" "$tmp/resident"
}

prompt='1 2599 9056 1398 10188 1460'
printf '%s\n' "$prompt" | SPLASH_NANO_RESIDENT=0 build/splash generate-native "$model" 33 2 > "$tmp/ids"
printf '%s\n' "$prompt" | SPLASH_NANO_PROFILE=1 SPLASH_NANO_RESIDENT=1 \
  build/splash generate-native "$model" 33 2 > "$tmp/gpu-ids" 2> "$tmp/profile"
cmp "$tmp/ids" "$tmp/gpu-ids"
test "$(wc -l < "$tmp/ids")" -eq 33
awk '/^nano / {
  ++steps
  if (steps == 1 ? $0 !~ / rows=6$/ : $0 !~ / rows=1$/) exit 1
  if ($0 !~ / commands=1 /) exit 1
  if (steps > 1 && $0 !~ / load=0.000 MiB=0.00 /) exit 1
} END { if (steps != 33) exit 1 }' "$tmp/profile"
tail -1 "$tmp/profile"

check_trace "$prompt $(head -18 "$tmp/ids" | tr '\n' ' ')"
check_trace '1 1000 1234'
check_trace '1 36 3745 69242 1322 7435 1719 1449 1557 1418 2358 23665 37 3 140401 30991 41578 122601 184434 84833 24373 2099 1046 4'
