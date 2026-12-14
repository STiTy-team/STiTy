#!/usr/bin/env bash
# Download DS-01 videos (audio + human ko/en subtitles), recording each source first.
cd /home/hyoungjoojin/Desktop/skkai/STiTy
export STITY_DATA_ROOT=$HOME/Desktop/skkai/datasets
while read -r vid langs tags; do
  [[ -z $vid || $vid == \#* ]] && continue
  if ls "$STITY_DATA_ROOT/northstar-v3/raw/$vid.wav" >/dev/null 2>&1; then continue; fi
  bash agent/yt_fetch.sh get northstar-v3 "$vid" "$langs" auto "$tags" || echo "FAILED $vid"
done < agent/ds01/videos.txt
touch agent/ds01/get.done
