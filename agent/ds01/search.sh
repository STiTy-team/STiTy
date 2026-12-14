#!/usr/bin/env bash
# Search YouTube for DS-01 candidates; one TSV line per video, only metadata.
cd /home/hyoungjoojin/Desktop/skkai/STiTy
out=agent/ds01/candidates.tsv
while IFS= read -r q; do
  [[ -z $q ]] && continue
  echo "# $q" >> agent/ds01/search.log
  bash agent/yt_fetch.sh search "$q" ${N:-15} | sed "s|^|$q\t|" >> $out
done < agent/ds01/queries.txt
touch agent/ds01/search.done
