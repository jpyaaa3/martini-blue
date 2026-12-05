#!/bin/sh
# Run inside the WSL-side project lock. Yield our own job when other WSL users
# consume the headroom; neither their jobs nor their memory limits are modified.
set -u
available_kib() { awk '/^MemAvailable:/ {print $2}' /proc/meminfo; }
child=
stop_child() {
    if [ -n "$child" ]; then
        kill "$child" 2>/dev/null || true
        kill -CONT "$child" 2>/dev/null || true
        wait "$child" 2>/dev/null || true
    fi
}
trap 'stop_child; exit 143' TERM INT HUP
for attempt in 1 2 3 4 5; do
    while [ "$(available_kib)" -lt 3670016 ]; do sleep 5; done
    (
        echo 500 > /proc/self/oom_score_adj
        if [ "${MARTINI_SPS_GENTLE:-0}" = 1 ]; then
            core=$(awk '/^Cpus_allowed_list:/ {s=$2; sub(/^.*[-,]/,"",s); print s}' /proc/self/status)
            exec nice -n 19 taskset -c "$core" "$@"
        fi
        exec "$@"
    ) &
    child=$!
    yielded=0
    while kill -0 "$child" 2>/dev/null; do
        if [ "${MARTINI_SPS_GENTLE:-0}" = 1 ]; then
            # Only this guard's own SPS process is paced, including its native threads.
            sleep 0.20
            if kill -STOP "$child" 2>/dev/null; then
                sleep 0.60
                kill -CONT "$child" 2>/dev/null || true
            fi
        else
            sleep 0.5
        fi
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
