#!/usr/bin/env bash
# Look up and download YouTube recordings for a dataset, recording source and licence first.
# usage:
#   agent/yt_fetch.sh search "<query>" [n]          # candidates: id, title, length, licence, human subtitles
#   agent/yt_fetch.sh get <dataset-name> <video-id> <spoken langs: ko,en> <transcript track: ko> <behaviour tags: overlap,cafe-noise>
# Never pass --cookies or --cookies-from-browser, never sign in, skip age-restricted or members-only videos.
set -euo pipefail
cmd=${1:?search|get}; shift
case "$cmd" in
search)
  q=${1:?query}; n=${2:-20}
  yt-dlp "ytsearch${n}:${q}" --skip-download --no-warnings \
    --print '%(id)s	%(duration_string)s	%(license|unknown)s	%(subtitles.keys()|none)s	%(title)s'
  ;;
get)
  name=${1:?dataset}; vid=${2:?video id}; langs=${3:?ko,en}; track=${4:?transcript track}; tags=${5:-}
  dir="${STITY_DATA_ROOT:?}/$name"; mkdir -p "$dir/raw"
  url="https://www.youtube.com/watch?v=$vid"
  meta=$(yt-dlp -J --skip-download --no-warnings "$url")
  human=$(jq -r '(.subtitles // {}) | keys | map(select(test("^(ko|en)(-|$)"))) | join(",")' <<<"$meta")
  [[ -n $human ]] || { echo "$vid has no human-made ko/en subtitles; automatic captions are not references" >&2; exit 3; }
  jq -e '.age_limit // 0 | . == 0' <<<"$meta" >/dev/null || { echo "$vid is age-restricted: skip" >&2; exit 3; }
  licence=$(jq -r '.license // "standard YouTube licence"' <<<"$meta")
  yt-dlp -q --no-warnings -f bestaudio -x --audio-format wav -o "$dir/raw/%(id)s.%(ext)s" "$url"
  yt-dlp -q --no-warnings --skip-download --write-subs --sub-langs "${human}" --sub-format vtt \
    -o "$dir/raw/%(id)s.%(ext)s" "$url"
  for f in "$dir/raw/$vid".*.vtt; do              # ko-KR.vtt -> ko.vtt
    l=$(basename "$f" .vtt); l=${l#"$vid".}; [[ $l == "${l%%-*}" ]] || mv "$f" "$dir/raw/$vid.${l%%-*}.vtt"
  done
  jq -c --arg langs "$langs" --arg track "$track" --arg tags "$tags" --arg lic "$licence" \
        --arg human "$human" --arg now "$(date -Is)" '{
      id, url: .webpage_url, title, uploader, channel_url, upload_date, duration,
      license: $lic,
      terms_note: (if ($lic | test("Creative Commons"; "i")) then "Creative Commons licence on the video page; internal research use, attribution kept here, audio not redistributed"
                   else "STANDARD YOUTUBE LICENCE: team approval needed before use; internal research only, not redistributed" end),
      retrieved_at: $now, langs: ($langs | split(",")), transcript_sub: $track,
      human_subs: ($human | split(",") | map(split("-")[0])), behaviours: ($tags | split(",") | map(select(. != "")))
    }' <<<"$meta" >> "$dir/sources.jsonl"
  tail -n 1 "$dir/sources.jsonl"
  ;;
esac
