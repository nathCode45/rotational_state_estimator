"""Check that the ESP32-C6 is reachable and recording before a spin.

    python tools/rse_check.py
    python tools/rse_check.py --host 192.168.137.42

Only sends STATUS, so it never freezes or clears the buffer. Exits 0 if ready, 1 if not.
"""
import argparse
import socket
import sys
import time

from rse_dump import discover

POLL_GAP_S = 1.0


def read_status(reader, sock):
    sock.sendall(b"STATUS\n")
    line = reader.readline()
    if not line:
        raise ConnectionError("connection closed before a status reply")
    # Values are ints, except "count/capacity" pairs like results=1616/1616, which become
    # results and results_capacity.
    out = {}
    for k, v in (f.split("=", 1) for f in line.split()):
        if "/" in v:
            n, cap = v.split("/", 1)
            out[k], out[k + "_capacity"] = int(n), int(cap)
        else:
            out[k] = int(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", help="device IP (skips UDP discovery)")
    ap.add_argument("--tcp-port", type=int, default=5006)
    ap.add_argument("--udp-port", type=int, default=5005)
    args = ap.parse_args()

    if args.host:
        host, tcp_port = args.host, args.tcp_port
    else:
        print("Looking for the device...")
        host, tcp_port = discover(args.udp_port, 5.0)
    print(f"Device at {host}:{tcp_port}")

    # Two polls, because the sample and overflow counters only mean something as a change.
    try:
        with socket.create_connection((host, tcp_port), timeout=5) as sock, sock.makefile() as reader:
            before = read_status(reader, sock)
            time.sleep(POLL_GAP_S)
            after = read_status(reader, sock)
    except OSError as e:
        sys.exit(f"NOT READY: no usable reply from {host}:{tcp_port} ({e}). The device serves one "
                 "client at a time, so also check that no other script is connected.")
    except ValueError as e:
        sys.exit(f"NOT READY: the device replied, but the STATUS line didn't parse ({e}). "
                 "The firmware's status format may have changed.")

    capacity, rate_hz = after["capacity"], after["rate_hz"]
    print(f"{rate_hz} Hz, ring {after['samples']}/{capacity} samples (holds the last "
          f"{capacity / rate_hz:.1f} s), overflows {after['overflows']}, invalid {after['invalid']}")
    if "results" in after:
        print(f"estimator results {after['results']}/{after['results_capacity']}, "
              f"fft_drops {after.get('fft_drops', '?')}")

    problems = []
    if after["frozen"]:
        problems.append("recording is frozen by an unfinished dump (it resumes within 60 s)")
    if after["overflows"] > before["overflows"]:
        problems.append(f"overflows are climbing, +{after['overflows'] - before['overflows']} in {POLL_GAP_S:g} s")
    if not after["frozen"] and after["samples"] < capacity and after["samples"] <= before["samples"]:
        problems.append(f"sample count is not growing ({before['samples']} -> {after['samples']})")

    if problems:
        print("NOT READY: " + "; ".join(problems))
        sys.exit(1)
    if after["samples"] == capacity:
        print("Note: the ring is full, so the sample count can't confirm recording is still running.")
    print("READY")


if __name__ == "__main__":
    main()
