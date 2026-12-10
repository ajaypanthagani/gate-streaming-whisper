#!/bin/sh
# Download AMI test-set Mix-Headset audio (official Edinburgh mirror), resumable, size-checked.
cd "$(dirname "$0")"
for m in $(awk '{print $1}' test_meetings.txt); do
  out="audio/$m.Mix-Headset.wav"; url="https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/$m/audio/$m.Mix-Headset.wav"
  for try in 1 2 3 4 5 6 7 8; do
    want=$(curl -sIL --max-time 60 "$url" | grep -i content-length | tail -1 | tr -dc 0-9)
    have=$(stat -c %s "$out" 2>/dev/null || echo 0)
    if [ -n "$want" ] && [ "$have" = "$want" ]; then echo "ok $out $have"; break; fi
    curl -sfL -C - --retry 10 --retry-all-errors --retry-delay 5 --max-time 1800 -o "$out" "$url"
  done
done
echo all-done
