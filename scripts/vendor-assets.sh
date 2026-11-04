#!/usr/bin/env bash
# Self-hosted website assets: fetches the pinned files below into html/vendor/ and html/fonts/
# and checks them against their sha256. The site loads nothing from third-party hosts.
#
#   scripts/vendor-assets.sh            download all files, verify, then replace the local copies
#   scripts/vendor-assets.sh --check    only verify the local copies
#   scripts/vendor-assets.sh --print    download and print the current checksums (after a version bump)
#
# To update a library: change its version below, run with --print, paste the new checksums,
# run without arguments, then review `git -C html diff --stat` and the local render.
set -euo pipefail

JSDELIVR=https://cdn.jsdelivr.net/npm
BOOTSTRAP=bootstrap@4.6.2
JQUERY=jquery@3.5.1
TABLESORTER=tablesorter@2.32.0
FONT=@fontsource/source-sans-3@5.0.12

# destination (relative to html/)  source URL  sha256
MANIFEST="
vendor/bootstrap.min.css $JSDELIVR/$BOOTSTRAP/dist/css/bootstrap.min.css f886516f3d41e9e7bd994c7f7a39a89cafae9483f90396cb0ddeafe8d1ea5e72
vendor/bootstrap.bundle.min.js $JSDELIVR/$BOOTSTRAP/dist/js/bootstrap.bundle.min.js 19126b874a32753d42c12dfa6c17892bfd93820a5a5100ba1b34da4d07599b49
vendor/jquery.slim.min.js $JSDELIVR/$JQUERY/dist/jquery.slim.min.js e3e5f35d586c0e6a9a9d7187687be087580c40a5f8d0e52f0c4053bbc25c98db
vendor/jquery.tablesorter.min.js $JSDELIVR/$TABLESORTER/dist/js/jquery.tablesorter.min.js 29cf3b72cb635ab78b92e508e8c4e4da41ac8168ef9dee97c6432b83c923296c
vendor/jquery.tablesorter.widgets.min.js $JSDELIVR/$TABLESORTER/dist/js/jquery.tablesorter.widgets.min.js 70d2977b66eb05143146c3cec186a1bda60221321b907f9ee00c87e489f550a0
fonts/OFL.txt $JSDELIVR/$FONT/LICENSE 51f23575ae62000ff427c22fe76f0b38e68a64b0c6ff280132e16ac3df4f5c92
fonts/source-sans-3-latin-400-normal.woff2 $JSDELIVR/$FONT/files/source-sans-3-latin-400-normal.woff2 78e2217793fe46bec6cf1bcabab165033fd94be1935ad1eda2a31ad845073bd6
fonts/source-sans-3-latin-400-italic.woff2 $JSDELIVR/$FONT/files/source-sans-3-latin-400-italic.woff2 da3862332f0fa0e8a348f54121ac533de00af1ca3db348ada59050f6fd1d260a
fonts/source-sans-3-latin-600-normal.woff2 $JSDELIVR/$FONT/files/source-sans-3-latin-600-normal.woff2 ebc046fe352b5aa08bb5a47e3d0299318fb3a57ca3a0a13ca3e0103259d90e93
fonts/source-sans-3-latin-700-normal.woff2 $JSDELIVR/$FONT/files/source-sans-3-latin-700-normal.woff2 37ea272797acc7acda078cd429fe493599f3db0534e2077df5aec0e3c4a23c13
fonts/source-sans-3-latin-ext-400-normal.woff2 $JSDELIVR/$FONT/files/source-sans-3-latin-ext-400-normal.woff2 82013c35429302165443d5eec679232282c89563e3b2f92192b1adf229fc4fc2
fonts/source-sans-3-latin-ext-400-italic.woff2 $JSDELIVR/$FONT/files/source-sans-3-latin-ext-400-italic.woff2 5814037daa3e1f03c2c558c41ac29bd3536ae3f54a48984db8d26aa0ef334b38
fonts/source-sans-3-latin-ext-600-normal.woff2 $JSDELIVR/$FONT/files/source-sans-3-latin-ext-600-normal.woff2 1139ec5722d1186926f72515305db5ff2344790e6c54702102cc36e35cbe69f2
fonts/source-sans-3-latin-ext-700-normal.woff2 $JSDELIVR/$FONT/files/source-sans-3-latin-ext-700-normal.woff2 262d8c590f4bc96e94692792972358c49900c933bf5e4349fad4acb5887be43d
"

HTML="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/html"
MODE="${1:-fetch}"

case "$MODE" in
  --check)
    status=0
    while read -r dest url sha; do
      [ -z "$dest" ] && continue
      if [ ! -f "$HTML/$dest" ]; then echo "missing  $dest"; status=1
      elif [ "$(sha256sum "$HTML/$dest" | cut -d' ' -f1)" != "$sha" ]; then echo "changed  $dest"; status=1
      fi
    done <<< "$MANIFEST"
    [ $status -eq 0 ] && echo "all $(grep -c . <<< "$MANIFEST") files match"
    exit $status
    ;;
  --print|fetch)
    tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
    status=0
    while read -r dest url sha; do
      [ -z "$dest" ] && continue
      mkdir -p "$tmp/$(dirname "$dest")"
      curl -sfL -o "$tmp/$dest" "$url" || { echo "download failed  $url" >&2; status=1; continue; }
      got="$(sha256sum "$tmp/$dest" | cut -d' ' -f1)"
      if [ "$MODE" = --print ]; then echo "$dest $got"
      elif [ "$got" != "$sha" ]; then echo "checksum mismatch  $dest ($url)" >&2; status=1
      fi
    done <<< "$MANIFEST"
    [ "$MODE" = --print ] && exit $status
    [ $status -ne 0 ] && { echo "nothing replaced" >&2; exit 1; }
    cp -r "$tmp/vendor" "$tmp/fonts" "$HTML/"
    echo "replaced $(grep -c . <<< "$MANIFEST") files in $HTML/{vendor,fonts}"
    ;;
  *)
    echo "usage: $0 [--check|--print]" >&2; exit 2
    ;;
esac
