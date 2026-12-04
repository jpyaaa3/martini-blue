#!/bin/sh
# Run inside the WSL-side project lock. Yield our own job when other WSL users
# consume the headroom; neither their jobs nor their memory limits are modified.
set -u
available_kib() { awk '/^MemAvailable:/ {print $2}' /proc/meminfo; }
child=
stop_child() {
    if [ -n "$child" ]; then kill "$child" 2>/dev/null || true; wait "$child" 2>/dev/null || true; fi
}
trap 'stop_child; exit 143' TERM INT HUP
for attempt in 1 2 3 4 5; do
    while [ "$(available_kib)" -lt 3670016 ]; do sleep 5; done
    (echo 500 > /proc/self/oom_score_adj; exec "$@") &
    child=$!
    yielded=0
    while kill -0 "$child" 2>/dev/null; do
        sleep 0.5
        if [ "$(available_kib)" -lt 1048576 ] && kill -0 "$child" 2>/dev/null; then
            kill "$child" 2>/dev/null || true
            yielded=1
            break
        fi
    done
    wait "$child"; status=$?
    child=
    if [ "$yielded" -eq 0 ] && [ "$status" -ne 137 ]; then exit "$status"; fi
    echo "SPS yielded after memory pressure; attempt $attempt" >&2
    sleep 10
done
exit 75
