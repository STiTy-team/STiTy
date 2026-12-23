#!/usr/bin/env bash
# Creative Commons street recordings without a sign-in: licence checked per video, first N seconds of audio, captions as a second opinion.
# usage: agent/yt_wild.sh DATASET SECONDS "ID:langs:tags" [...]
set -uo pipefail
dir="${STITY_DATA_ROOT:?}/$1"; seconds=$2; shift 2; mkdir -p "$dir/raw" "$dir/audio" "$dir/meta"
one() {
  IFS=: read -r vid langs tags <<< "$1"; url="https://www.youtube.com/watch?v=$vid"
  yt-dlp -J --skip-download --no-warnings -- "$url" > "$dir/meta/$vid.json" 2> "$dir/meta/$vid.err" || { echo "$vid no metadata"; return; }
  jq -e '(.license // "") | test("Creative Commons")' "$dir/meta/$vid.json" > /dev/null || { echo "$vid is not Creative Commons: skipped"; return; }
  jq -e '((.age_limit // 0) == 0) and ((.availability // "public") == "public")' "$dir/meta/$vid.json" > /dev/null || { echo "$vid restricted: skipped"; return; }
  fmt=$(jq -r '[.formats[] | select(.vcodec == "none" and .acodec != "none" and .protocol == "https")] as $a
    | ([$a[] | select((.format_note // "") | test("original"; "i"))] | if length > 0 then . else $a end) | sort_by(.abr // 0) | last | .format_id // empty' "$dir/meta/$vid.json")
  human=$(jq -r '(.subtitles // {}) | keys | map(select(. != "live_chat")) | join(",")' "$dir/meta/$vid.json")
  auto=$(jq -r '(.automatic_captions // {}) | keys | map(select(endswith("-orig"))) | first // empty' "$dir/meta/$vid.json")
  yt-dlp -q --no-warnings -f "${fmt:-bestaudio}" -o "$dir/raw/$vid.%(ext)s" -- "$url" || { echo "$vid audio failed"; return; }
  ffmpeg -v error -y -t "$seconds" -i "$(ls "$dir/raw/$vid".* | grep -v vtt | head -1)" -ac 1 -ar 16000 "$dir/audio/$vid.wav" || return
  [[ -n $human ]] && yt-dlp -q --no-warnings --skip-download --write-subs --sub-langs "$human" --sub-format vtt -o "$dir/raw/$vid.human.%(ext)s" -- "$url"
  [[ -n $auto ]] && yt-dlp -q --no-warnings --skip-download --write-auto-subs --sub-langs "$auto" --sub-format vtt -o "$dir/raw/$vid.auto.%(ext)s" -- "$url"
  jq -c --arg langs "$langs" --arg tags "$tags" --arg human "$human" --arg auto "$auto" --arg now "$(date -Is)" --argjson s "$seconds" '{id, url: .webpage_url, title, uploader,
    channel_url, upload_date, duration, license, terms_note: "Creative Commons licence on the video page; internal research use, attribution kept here, audio not redistributed",
    retrieved_at: $now, langs: ($langs | split(",")), human_subs: $human, auto_caption: $auto, behaviours: ($tags | split(",")), clip: [0, $s], split: "dev"}' "$dir/meta/$vid.json" > "$dir/meta/$vid.source.json"
  echo "$vid ok human=[$human] auto=[$auto]"
}
export -f one; export dir seconds
printf '%s\n' "$@" | xargs -P 4 -I{} bash -c 'one "$1"' _ {}
cat "$dir"/meta/*.source.json > "$dir/sources.jsonl"
