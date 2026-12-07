#!/usr/bin/env bash
# Fetch the pretrained SyncNet weights (Chung & Zisserman, 2016; github.com/joonson/syncnet_python).
# Official source: VGG Oxford. Fallback: an unchanged Hugging Face copy with the same SHA-256.
# The file is checked against its published SHA-256 either way, and kept out of our git history.
set -euo pipefail
DEST="${1:-third_party/syncnet}"
FILE="$DEST/syncnet_v2.model"
SHA="961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442"
ok() { [ -f "$FILE" ] && echo "$SHA  $FILE" | sha256sum -c --status; }
mkdir -p "$DEST"
if ok; then echo "SyncNet weights already present in $DEST"; exit 0; fi
for URL in \
  "https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model" \
  "https://huggingface.co/lithiumice/syncnet/resolve/main/syncnet_v2.model"; do
  echo "Downloading $URL"
  if wget -q -O "$FILE" "$URL" && ok; then echo "SyncNet ready in $DEST"; exit 0; fi
  echo "  failed or checksum mismatch, trying the next source"
done
rm -f "$FILE"
echo "Could not download syncnet_v2.model" >&2
exit 1
