#!/bin/sh
# Download AMI test-set headset and Array1-01 audio (official Edinburgh mirror), resumable.
cd "$(dirname "$0")"
while read m chs; do
  for f in $(echo $chs | awk '{for(i=1;i<NF;i++) print "Headset-"$i}') Array1-01; do
    out="audio/$m.$f.wav"; url="https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/$m/audio/$m.$f.wav"
    for try in 1 2 3 4 5 6 7 8; do
      want=$(curl -sIL --max-time 60 "$url" | grep -i content-length | tail -1 | tr -dc 0-9)
      have=$(stat -c %s "$out" 2>/dev/null || echo 0)
      if [ -n "$want" ] && [ "$have" = "$want" ]; then echo "ok $out $have"; break; fi
      curl -sfL -C - --retry 10 --retry-all-errors --retry-delay 5 --max-time 1800 -o "$out" "$url"
    done
  done
done < test_meetings.txt
echo all-done
