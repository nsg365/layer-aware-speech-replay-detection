#!/usr/bin/env bash
# ==============================================================================
# Download ASVspoof 2021 PA Eval (audio from Zenodo record 4834716, 7 parts, 45.4 GB) and its keys
# and metadata (asvspoof.org), check every MD5, and extract. Licence: Open Data Commons Attribution 1.0.
#
# Each part is extracted right after its checksum passes and then deleted (KEEP_TAR=1 keeps it), so
# the disk peak is about the extracted size plus one 7 GB part. Rerunning resumes: finished parts
# are skipped and partial downloads continue (wget -c).
#
# Usage, inside tmux/screen on the lab server (it takes hours):
#   DEST=/path/with/space ./scripts/download_asvspoof2021_pa.sh 2>&1 | tee download_2021pa.log
#   PARALLEL=7 DEST=... ./scripts/download_asvspoof2021_pa.sh ...   (all parts at once; needs ~95 GB free)
# DEST defaults to ./ASVspoof2021_PA. Result:
#   DEST/ASVspoof2021_PA_eval/flac/*.flac   audio
#   DEST/keys/PA/...                        keys and metadata (CM/trial_metadata.txt)
# ==============================================================================
set -euo pipefail

DEST="${DEST:-$(pwd)/ASVspoof2021_PA}"
NEED_GB=60
[ "${PARALLEL:-1}" -gt 1 ] && NEED_GB=95   # all archives on disk at once
mkdir -p "${DEST}"
cd "${DEST}"

FREE_GB=$(df -Pk . | awk 'NR==2 {print int($4 / 1024 / 1024)}')
echo "Destination: ${DEST} | free: ${FREE_GB} GB"
if [ "${FREE_GB}" -lt "${NEED_GB}" ] && [ ! -f .parts_done_06 ]; then
    echo "ERROR: need about ${NEED_GB} GB free here. Set DEST elsewhere."
    exit 1
fi

check_md5() {  # file expected
    local got
    got=$(md5sum "$1" | awk '{print $1}')
    [ "${got}" = "$2" ] || { echo "MD5 MISMATCH for $1: got ${got}, expected $2"; return 1; }
}

# Keys and metadata (small)
KEYS=PA-keys-full.tar.gz
if [ ! -f .keys_done ]; then
    wget -c -O "${KEYS}" "https://www.asvspoof.org/asvspoof2021/${KEYS}"
    check_md5 "${KEYS}" a639ea472cf4fb564a62fbc7383c24cf
    tar -xzf "${KEYS}"
    touch .keys_done
    echo "keys extracted"
fi

# Audio parts: name md5
PARTS=(
    "00 78bd4f9178b7508f2f5b78ecc5567335"
    "01 8b6e8c68cfea31cbb4bc86c943b9ac68"
    "02 d146e462b932905d13c9b3d5c82d960d"
    "03 d9602472355b62fb2841a571c789d0e2"
    "04 194b5a903edca4eb1696d476644b4410"
    "05 01b1a1986bd0a33cb9e659c44c1afeef"
    "06 59c33780f525e3b324cd0f8a4ecf08cb"
)
fetch() {  # part number; resumes a partial file
    local f="ASVspoof2021_PA_eval_part$1.tar.gz"
    wget -c --progress=dot:giga --tries=20 --retry-connrefused --waitretry=30 -O "${f}" \
        "https://zenodo.org/records/4834716/files/${f}?download=1"
}

# PARALLEL=N downloads up to N missing parts at once first (Zenodo limits the speed per connection).
# All archives are then on disk together (about 45 GB more at the peak, 90 GB in total).
if [ "${PARALLEL:-1}" -gt 1 ]; then
    todo=()
    for p in "${PARTS[@]}"; do
        read -r n _ <<< "${p}"
        [ -f ".parts_done_${n}" ] || todo+=("${n}")
    done
    echo "=== downloading parts ${todo[*]:-none}, ${PARALLEL} at a time"
    export -f fetch
    printf '%s\n' "${todo[@]}" | xargs -P "${PARALLEL}" -I{} bash -c 'fetch {} && echo "part {}: downloaded"'
fi

for p in "${PARTS[@]}"; do
    read -r n md5 <<< "${p}"
    f="ASVspoof2021_PA_eval_part${n}.tar.gz"
    if [ -f ".parts_done_${n}" ]; then echo "part ${n}: done, skipping"; continue; fi
    echo "=== part ${n}"
    fetch "${n}"
    check_md5 "${f}" "${md5}"
    tar -xzf "${f}"
    touch ".parts_done_${n}"
    if [ "${KEEP_TAR:-0}" != "1" ]; then rm -f "${f}"; fi
done

echo "Done."
echo "flac files: $(find . -name '*.flac' | wc -l)"
du -sh .
find keys -maxdepth 3 | head -20
