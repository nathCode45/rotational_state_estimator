#!/usr/bin/env bash
# Builds the two sensor variants of the firmware, each in its own build directory:
#
#   ir-gpio2       IR photoresistor on ADC1 CH2 / GPIO2 (the default)
#   general-gpio5  General photoresistor on ADC1 CH5 / GPIO5
#
# Each variant starts from a copy of the project's sdkconfig (Wi-Fi settings, ring size, ...),
# with only the ADC_RING_INPUT choice changed. Output, per variant:
#
#   build/<variant>/                         normal idf.py build directory
#   build/<variant>/rse-<variant>-merged.bin single image, flash at offset 0x0
#
# Usage:  tools/build_variants.sh [variant ...]     (no arguments builds both)
# Flash:  idf.py -B build/<variant> -p <port> flash
#    or:  esptool.py --chip esp32c6 -p <port> write_flash 0x0 build/<variant>/rse-<variant>-merged.bin
set -euo pipefail

cd "$(dirname "$0")/.."

if ! command -v idf.py >/dev/null; then
    . "${IDF_PATH:-$HOME/esp/esp-idf}/export.sh" >/dev/null
fi

[ -f sdkconfig ] || { echo "sdkconfig not found: run idf.py menuconfig once first" >&2; exit 1; }

variants=("$@")
[ ${#variants[@]} -gt 0 ] || variants=(ir-gpio2 general-gpio5)

for v in "${variants[@]}"; do
    case "$v" in
        ir-gpio2)      on=ADC_RING_INPUT_IR;      off=ADC_RING_INPUT_GENERAL ;;
        general-gpio5) on=ADC_RING_INPUT_GENERAL; off=ADC_RING_INPUT_IR ;;
        *) echo "unknown variant: $v (expected ir-gpio2 or general-gpio5)" >&2; exit 1 ;;
    esac

    dir="build/$v"
    cfg="$dir/sdkconfig"
    mkdir -p "$dir"
    grep -v -e "CONFIG_ADC_RING_INPUT_" -e "^CONFIG_ADC_RING_CHANNEL=" sdkconfig > "$cfg"
    printf 'CONFIG_%s=y\n# CONFIG_%s is not set\n' "$on" "$off" >> "$cfg"

    echo "=== building $v ==="
    idf.py -B "$dir" -D SDKCONFIG="$cfg" build
    idf.py -B "$dir" -D SDKCONFIG="$cfg" merge-bin -o "rse-$v-merged.bin"

    ch=$(sed -n 's/^CONFIG_ADC_RING_CHANNEL=//p' "$cfg")
    echo "=== $v: ADC1 CH$ch (GPIO$ch) -> $dir/rse-$v-merged.bin ==="
done
