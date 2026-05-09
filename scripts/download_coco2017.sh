#!/usr/bin/env bash
set -euo pipefail

SAVE_DIR="${COCO_SAVE_DIR:-./data/coco2017}"
mkdir -p "$SAVE_DIR"

echo "== COCO 2017 download (via ModelScope China CDN) =="
echo "SAVE_DIR=$SAVE_DIR"
echo "Source: PAI/COCO2017 on ModelScope"
echo

python - "$SAVE_DIR" <<'PY'
import sys, os

save_dir = sys.argv[1]
os.makedirs(save_dir, exist_ok=True)

from modelscope.hub.snapshot_download import snapshot_download

print("== Downloading PAI/COCO2017 from ModelScope ==")
print(f"Target: {save_dir}\n")

try:
    local_dir = snapshot_download(
        model_id="PAI/COCO2017",
        repo_type="dataset",
        cache_dir=save_dir,
        revision="master",
    )
    print(f"\n[ OK ] Download complete -> {local_dir}")
except Exception as e:
    print(f"\n[FAIL] snapshot_download error: {e}")
    print("\nFallback: trying file-by-file download...")

    from modelscope.hub.file_download import model_file_download
    files = ["annotations_trainval2017.zip", "val2017.zip", "train2017.zip"]
    for fname in files:
        dest = os.path.join(save_dir, fname)
        if os.path.exists(dest):
            print(f"[SKIP] {fname}")
            continue
        print(f"[START] {fname} ...")
        try:
            path = model_file_download(
                model_id="PAI/COCO2017",
                file_path=fname,
                cache_dir=save_dir,
            )
            print(f"[ OK ] {fname} -> {path}")
        except Exception as e2:
            print(f"[FAIL] {fname}: {e2}")
            sys.exit(1)

    local_dir = save_dir
    print(f"\n[ OK ] All files downloaded to {local_dir}")
PY

echo
echo "== Locating zip files =="

ZIP_DIR="$SAVE_DIR"
# snapshot_download may nest files under model_id path
for candidate in "$SAVE_DIR/PAI/COCO2017" "$SAVE_DIR/PAI___COCO2017" "$SAVE_DIR"; do
    if [[ -f "$candidate/train2017.zip" ]]; then
        ZIP_DIR="$candidate"
        break
    fi
done

echo "ZIP_DIR=$ZIP_DIR"

echo
echo "== Unzipping =="

for zip_file in "$ZIP_DIR"/*.zip; do
    [[ -f "$zip_file" ]] || continue
    fname=$(basename "$zip_file")
    folder="${fname%.zip}"
    [[ "$folder" == "annotations_trainval2017" ]] && folder="annotations"

    if [[ -d "$SAVE_DIR/$folder" ]]; then
        echo "[SKIP] $folder/ already extracted"
        continue
    fi

    echo "[START] Unzipping $fname ..."
    unzip -q -o "$zip_file" -d "$SAVE_DIR"
    echo "[ OK ] $fname -> $SAVE_DIR/$folder/"
done

echo
echo "== Done =="
ls -lh "$SAVE_DIR"
echo
echo "Dataset ready at: $SAVE_DIR"
