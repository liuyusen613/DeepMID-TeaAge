#!/bin/bash
# White tea NMR data reorganization script
# Target: flat directories data_processed/DMSO_FLAT/ and data_processed/D2O_FLAT/
# Naming: {Variety}_{Origin}_{Year}_{Province}_{Solvent}_{Seq}_rep{Repeat}

SRC="d:/DeepMID-main/白茶FID-大创"
DST="d:/DeepMID-main/data_processed"
DMSO="$DST/DMSO_FLAT"
D2O="$DST/D2O_FLAT"

mkdir -p "$DMSO" "$D2O"

# Abbreviation mapping (embedded as sed substitutions)
# Variety:  银针->YZ, 牡丹->MD, 寿眉->SM
# Origin:   天湖->TH, 广福->GF, 大延->DY
# Province: 福州->FZ, 福鼎->FD
# Solvent:  dmso->DMSO, 重水->D2O, D2O->D2O

process_named_sample() {
    local src_path="$1"
    local name
    name=$(basename "$src_path")

    # Parse with awk using ' - ' as delimiter
    local exp_num seq voy prov sol_raw rep
    exp_num=$(echo "$name" | awk -F' - ' '{print $1}')
    seq=$(echo "$name" | awk -F' - ' '{print $2}')
    voy=$(echo "$name" | awk -F' - ' '{print $3}')
    prov=$(echo "$name" | awk -F' - ' '{print $4}')
    sol_raw=$(echo "$name" | awk -F' - ' '{print $5}')
    rep=$(echo "$name" | awk -F' - ' '{print $6}')
    [ -z "$rep" ] && rep="1"

    # Map variety
    local variety
    case "$voy" in
        *银针*) variety="YZ" ;;
        *牡丹*) variety="MD" ;;
        *寿眉*) variety="SM" ;;
        *) return 1 ;;
    esac

    # Map origin
    local origin
    case "$voy" in
        *天湖*) origin="TH" ;;
        *广福*) origin="GF" ;;
        *大延*) origin="DY" ;;
        *) return 1 ;;
    esac

    # Map year
    local year
    year=$(echo "$voy" | grep -oE '[0-9]+' | head -1)
    [ -z "$year" ] && return 1
    year="${year}Y"

    # Map province
    local province
    case "$prov" in
        *福州*) province="FZ" ;;
        *福鼎*) province="FD" ;;
        *) return 1 ;;
    esac

    # Map solvent
    local solvent
    case "$(echo "$sol_raw" | tr '[:upper:]' '[:lower:]')" in
        *dmso*) solvent="DMSO" ;;
        *d2o*|*重水*) solvent="D2O" ;;
        *)
            # Implicit: noesygppr1d without DMSO -> D2O
            case "$seq" in
                *noesygppr1d*) solvent="D2O" ;;
                *) return 1 ;;
            esac
            ;;
    esac

    local target_name="${variety}_${origin}_${year}_${province}_${solvent}_${seq}_rep${rep}"
    echo "$target_name"
}

# Excel mapping for numbered samples from 20220701 (Batch 1, 序号1-36)
# Format: "序号:品种_产地_年份_省份"
declare -A EXCEL_B1
EXCEL_B1=(
    [1]="YZ_DY_1Y_FD"   [2]="YZ_DY_3Y_FD"   [3]="YZ_DY_7Y_FD"
    [4]="MD_DY_1Y_FD"   [5]="MD_DY_3Y_FD"   [6]="MD_DY_7Y_FD"
    [7]="SM_DY_1Y_FD"   [8]="SM_DY_3Y_FD"   [9]="SM_DY_7Y_FD"
    [10]="YZ_DY_1Y_FZ"  [11]="YZ_DY_3Y_FZ"  [12]="YZ_DY_7Y_FZ"
    [13]="MD_DY_1Y_FZ"  [14]="MD_DY_3Y_FZ"  [15]="MD_DY_7Y_FZ"
    [16]="SM_DY_1Y_FZ"  [17]="SM_DY_3Y_FZ"  [18]="SM_DY_7Y_FZ"
    [19]="YZ_TH_1Y_FD"  [20]="YZ_TH_3Y_FD"  [21]="YZ_TH_7Y_FD"
    [22]="MD_TH_1Y_FD"  [23]="MD_TH_3Y_FD"  [24]="MD_TH_7Y_FD"
    [25]="SM_TH_1Y_FD"  [26]="SM_TH_3Y_FD"  [27]="SM_TH_7Y_FD"
    [28]="YZ_TH_1Y_FZ"  [29]="YZ_TH_3Y_FZ"  [30]="YZ_TH_7Y_FZ"
    [31]="MD_TH_1Y_FZ"  [32]="MD_TH_3Y_FZ"  [33]="MD_TH_7Y_FZ"
    [34]="SM_TH_1Y_FZ"  [35]="SM_TH_3Y_FZ"  [36]="SM_TH_7Y_FZ"
)

# Excel mapping for numbered samples from 20220708 (Batch 2, 序号1-18)
declare -A EXCEL_B2
EXCEL_B2=(
    [1]="YZ_GF_1Y_FD"   [2]="YZ_GF_3Y_FD"   [3]="YZ_GF_7Y_FD"
    [4]="MD_GF_1Y_FD"   [5]="MD_GF_3Y_FD"   [6]="MD_GF_7Y_FD"
    [7]="SM_GF_1Y_FD"   [8]="SM_GF_3Y_FD"   [9]="SM_GF_7Y_FD"
    [10]="YZ_GF_1Y_FZ"  [11]="YZ_GF_3Y_FZ"  [12]="YZ_GF_7Y_FZ"
    [13]="MD_GF_1Y_FZ"  [14]="MD_GF_3Y_FZ"  [15]="MD_GF_7Y_FZ"
    [16]="SM_GF_1Y_FZ"  [17]="SM_GF_3Y_FZ"  [18]="SM_GF_7Y_FZ"
)

get_acqus_seq() {
    local acqus_file="$1/acqus"
    if [ -f "$acqus_file" ]; then
        grep 'PULPROG' "$acqus_file" | head -1 | sed 's/.*<\(.*\)>.*/\1/'
    fi
}

get_acqus_solvent() {
    local acqus_file="$1/acqus"
    if [ -f "$acqus_file" ]; then
        local sol
        sol=$(grep 'SOLVENT' "$acqus_file" | head -1 | sed 's/.*<\(.*\)>.*/\1/')
        case "$sol" in
            *DMSO*|*dmso*) echo "DMSO" ;;
            *D2O*|*d2o*) echo "D2O" ;;
            *) echo "Unknown" ;;
        esac
    fi
}

# Process all samples
process_all() {
    local DRY_RUN="$1"  # "echo" or ""
    local count=0
    local copied=0
    local skipped=0

    local TMPFILE
    TMPFILE=$(mktemp)
    find "$SRC" -mindepth 3 -maxdepth 3 -type d -name "pdata" 2>/dev/null | sed 's|/pdata$||' > "$TMPFILE"

    while IFS= read -r src_path; do
        [ ! -d "$src_path" ] && continue
        local name parent_dir
        name=$(basename "$src_path")
        parent_dir=$(basename "$(dirname "$src_path")")

        local target_name solvent

        # Try parsing as named sample first
        target_name=$(process_named_sample "$src_path" 2>/dev/null)

        if [ -n "$target_name" ]; then
            # Extract solvent from target name (5th underscore field)
            solvent=$(echo "$target_name" | cut -d'_' -f5)
        else
            # Numbered sample - try Excel mapping + acqus
            local exp_num="${name%% *}"
            # Strip leading zeros? No, keep as-is for matching
            local seq sol mapped_info
            seq=$(get_acqus_seq "$src_path")
            sol=$(get_acqus_solvent "$src_path")

            # Try Excel mapping
            if [ "$parent_dir" = "20220701" ] && [ -n "${EXCEL_B1[$exp_num]}" ]; then
                mapped_info="${EXCEL_B1[$exp_num]}"
            elif [[ "$parent_dir" == 20220708* ]] && [ -n "${EXCEL_B2[$exp_num]}" ]; then
                mapped_info="${EXCEL_B2[$exp_num]}"
            fi

            if [ -n "$mapped_info" ]; then
                target_name="${mapped_info}_${sol}_${seq}_rep1"
                solvent="$sol"
            else
                # Unmapped: use generic name
                target_name="XX_XX_XY_XX_${sol}_${seq}_rep1"
                solvent="$sol"
            fi
        fi

        # Determine target directory
        if [ "$solvent" = "DMSO" ]; then
            target_dir="$DMSO"
        elif [ "$solvent" = "D2O" ]; then
            target_dir="$D2O"
        else
            echo "WARNING: Unknown solvent for $src_path, skipping"
            skipped=$((skipped + 1))
            continue
        fi

        # Check for name collision: append _alt if needed
        local final_name="$target_name"
        if [ -d "$target_dir/$final_name" ]; then
            final_name="${target_name}_alt"
        fi

        count=$((count + 1))

        if [ "$DRY_RUN" = "echo" ]; then
            if [ $count -le 5 ]; then
                echo "[PREVIEW] cp -a \"$src_path\" \"$target_dir/$final_name/\""
            fi
        else
            if cp -a "$src_path" "$target_dir/$final_name" 2>/dev/null; then
                copied=$((copied + 1))
                if [ $((copied % 50)) -eq 0 ]; then
                    echo "  Progress: $copied samples copied..."
                fi
            else
                echo "ERROR: Failed to copy $src_path"
            fi
        fi

    done < "$TMPFILE"

    if [ "$DRY_RUN" = "echo" ]; then
        echo ""
        echo "Total samples to process: $count (showing first 5 previews)"
    else
        echo ""
        echo "Done: $copied copied, $skipped skipped"
    fi
    rm -f "$TMPFILE"
}

# Main
echo "============================================"
echo "White Tea NMR Data Reorganization"
echo "============================================"
echo ""
echo "Step 1: Preview mode (first 5 cp commands)"
echo "============================================"
process_all "echo"
echo ""
echo "============================================"
echo "Review the preview commands above."
echo "If correct, run: bash $0 --execute"
echo "============================================"

if [ "${1:-}" = "--execute" ]; then
    echo ""
    echo "Step 2: Executing copy..."
    echo "============================================"
    process_all "exec"
    echo ""
    echo "Step 3: Verifying..."
    echo "DMSO_FLAT: $(ls -1 "$DMSO" 2>/dev/null | wc -l) samples"
    echo "D2O_FLAT:  $(ls -1 "$D2O" 2>/dev/null | wc -l) samples"
    echo "Total:     $(( $(ls -1 "$DMSO" 2>/dev/null | wc -l) + $(ls -1 "$D2O" 2>/dev/null | wc -l) )) samples"
fi
