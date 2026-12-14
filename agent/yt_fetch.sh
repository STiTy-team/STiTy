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
  yt-dlp "ytsearch${n}:${q}" --skip-download --no-warnings --ignore-errors -j 2>/dev/null |
    jq -r '[.id, .duration_string, (.license // "standard"), (.age_limit // 0 | tostring),
            ((.subtitles // {}) | keys | map(select(test("^(ko|en)(-|$)"))) | join(",") | if . == "" then "-" else . end),
            .channel, .title] | @tsv'
  ;;
get)
  name=${1:?dataset}; vid=${2:?video id}; langs=${3:?ko,en}; track=${4:?transcript track}; tags=${5:-}
  dir="${STITY_DATA_ROOT:?}/$name"; mkdir -p "$dir/raw"
  url="https://www.youtube.com/watch?v=$vid"
  meta=$(yt-dlp -J --skip-download --no-warnings "$url")
  human=$(jq -r '(.subtitles // {}) | keys | map(select(test("^(ko|en)(-|$)")))
                 | group_by(split("-")[0]) | map(sort_by(length) | first) | join(",")' <<<"$meta")
  [[ -n $human ]] || { echo "$vid has no human-made ko/en subtitles; automatic captions are not references" >&2; exit 3; }
  jq -e '.age_limit // 0 | . == 0' <<<"$meta" >/dev/null || { echo "$vid is age-restricted: skip" >&2; exit 3; }
  jq -e '(.availability // "public") == "public"' <<<"$meta" >/dev/null || { echo "$vid is not public: skip" >&2; exit 3; }
  licence=$(jq -r '.license // "standard YouTube licence"' <<<"$meta")
  # YouTube adds machine-dubbed audio tracks; bestaudio can pick one of them, so take the original track.
  fmt=$(jq -r '[.formats[] | select(.vcodec == "none" and .acodec != "none" and .protocol == "https")] as $a
               | ([$a[] | select((.format_note // "") | test("original"; "i"))] | if length > 0 then . else $a end)
               | sort_by(.abr // 0) | last | .format_id // empty' <<<"$meta")
  [[ -n $fmt ]] || { echo "$vid: no original audio-only format" >&2; exit 3; }
  grep -q "\"id\":\"$vid\"" "$dir/sources.jsonl" 2>/dev/null ||
  jq -c --arg langs "$langs" --arg track "$track" --arg tags "$tags" --arg lic "$licence" \
        --arg human "$human" --arg now "$(date -Is)" '{
      id, url: .webpage_url, title, uploader, channel_url, upload_date, duration,
      license: $lic,
      terms_note: (if ($lic | test("Creative Commons"; "i")) then "Creative Commons licence on the video page; internal research use, attribution kept here, audio not redistributed"
                   else "standard YouTube licence: the team allowed it for internal research (agent/SETTINGS.md); audio kept local, not redistributed, no voice clips in reports" end),
      retrieved_at: $now, langs: ($langs | split(",")), transcript_sub: $track,
      human_subs: ($human | split(",") | map(split("-")[0])), behaviours: ($tags | split(",") | map(select(. != "")))
    }' <<<"$meta" >> "$dir/sources.jsonl"
  yt-dlp -q --no-warnings -f "$fmt" -x --audio-format wav -o "$dir/raw/%(id)s.%(ext)s" "$url"
  yt-dlp -q --no-warnings --skip-download --write-subs --sub-langs "${human}" --sub-format vtt \
    -o "$dir/raw/%(id)s.%(ext)s" "$url"
  for f in "$dir/raw/$vid".*.vtt; do              # ko-KR.vtt -> ko.vtt
    l=$(basename "$f" .vtt); l=${l#"$vid".}; [[ $l == "${l%%-*}" ]] || mv "$f" "$dir/raw/$vid.${l%%-*}.vtt"
  done
  tail -n 1 "$dir/sources.jsonl"
  ;;
esac
