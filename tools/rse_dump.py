"""Download the ESP32-C6 ADC ring buffer over Wi-Fi (TCP) and save it as CSV.

    python tools/rse_dump.py                 # find the device, dump, save to data/
    python tools/rse_dump.py --status        # just print the device status
    python tools/rse_dump.py --host 192.168.137.42
    python tools/rse_dump.py --square        # also check a test square wave for gaps

The device freezes recording when asked for a dump and only clears its buffer after this
script verifies the CRC and replies ACK. If anything fails, just re-run: you get the
same snapshot again (for up to 60 s).
"""
import argparse
import csv
import datetime
import pathlib
import socket
import struct
import sys
import time
import zlib

HEADER = struct.Struct("<4sHHIIIIIIIqI")
BLOCK = struct.Struct("<Iq")
CAL_ENTRIES = 4096
REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def discover(udp_port, timeout):
    """Wait for the device's UDP 'hello' broadcast and return (ip, tcp_port)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("0.0.0.0", udp_port))
    sock.settimeout(timeout)
    try:
        while True:
            data, addr = sock.recvfrom(256)
            fields = dict(f.split("=", 1) for f in data.decode(errors="replace").split()[2:] if "=" in f)
            if data.startswith(b"hello rse"):
                return addr[0], int(fields.get("tcp", 5006))
    except socket.timeout:
        sys.exit(f"No device heard on UDP {udp_port} within {timeout:g} s. Check that the ESP is "
                 "on the hotspot and Python is allowed through Windows Firewall, or pass --host.")
    finally:
        sock.close()


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(65536, n - len(buf)))
        if not chunk:
            raise ConnectionError(f"connection closed after {len(buf)} of {n} bytes")
        buf += chunk
    return bytes(buf)


def fit_time(blocks, first_sample, nominal_hz):
    """Least-squares t_us = a + b*idx over the per-frame timestamps."""
    if len(blocks) < 2:
        return 0.0, 1e6 / nominal_hz, 0.0
    xs = [end - first_sample for end, _ in blocks]
    ys = [t for _, t in blocks]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    a = my - b * mx
    worst = max(abs(y - (a + b * x)) for x, y in zip(xs, ys))
    return a, b, worst


def check_square(raw):
    """Report half-period lengths of a square wave; a dropped sample shows up as an outlier."""
    valid = [r for r in raw if r != 0xFFFF]
    thresh = (min(valid) + max(valid)) / 2
    edges = [i for i in range(1, len(raw)) if (raw[i] > thresh) != (raw[i - 1] > thresh)]
    halves = [b - a for a, b in zip(edges, edges[1:])]
    if not halves:
        print("square check: no edges found (is the test pin jumpered to GPIO2?)")
        return
    print(f"square check: {len(halves)} half-periods, samples per half min {min(halves)} "
          f"max {max(halves)} (expect a spread of at most ~1-2)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", help="device IP (skips UDP discovery)")
    ap.add_argument("--tcp-port", type=int, default=5006)
    ap.add_argument("--udp-port", type=int, default=5005)
    ap.add_argument("--status", action="store_true", help="print device status and exit")
    ap.add_argument("--square", action="store_true", help="analyse a test square wave")
    ap.add_argument("--out", default=str(REPO_ROOT / "data"))
    args = ap.parse_args()

    if args.host:
        host, tcp_port = args.host, args.tcp_port
    else:
        print("Looking for the device...")
        host, tcp_port = discover(args.udp_port, 5.0)
    print(f"Device at {host}:{tcp_port}")

    with socket.create_connection((host, tcp_port), timeout=10) as sock:
        if args.status:
            sock.sendall(b"STATUS\n")
            print(sock.recv(256).decode().strip())
            return

        t0 = time.perf_counter()
        sock.sendall(b"DUMP\n")
        header = recv_exact(sock, HEADER.size)
        (magic, version, header_bytes, sample_hz, first_sample, n_samples, n_blocks,
         overflows, invalid, flags, t_us_request, payload_bytes) = HEADER.unpack(header)
        if magic != b"RSE1" or version != 1 or header_bytes != HEADER.size:
            sys.exit(f"Unexpected header (magic={magic!r}, version={version}); firmware/script mismatch?")
        expected = n_blocks * BLOCK.size + 2 * n_samples + 2 * CAL_ENTRIES
        if payload_bytes != expected:
            sys.exit(f"Header says {payload_bytes} payload bytes but fields imply {expected}")

        payload = recv_exact(sock, payload_bytes)
        (crc_rx,) = struct.unpack("<I", recv_exact(sock, 4))
        elapsed = time.perf_counter() - t0
        crc = zlib.crc32(payload, zlib.crc32(header))
        if crc != crc_rx:
            sys.exit(f"CRC mismatch (got {crc_rx:08x}, computed {crc:08x}). Not ACKing; "
                     "re-run to fetch the same snapshot again.")
        sock.sendall(b"ACK\n")

    blk_end = n_blocks * BLOCK.size
    blocks = list(BLOCK.iter_unpack(payload[:blk_end]))
    raw = struct.unpack(f"<{n_samples}H", payload[blk_end:blk_end + 2 * n_samples])
    cal = struct.unpack(f"<{CAL_ENTRIES}H", payload[blk_end + 2 * n_samples:])
    cal_valid = bool(flags & 1)

    a, b, worst_us = fit_time(blocks, first_sample, sample_hz)
    fitted_hz = 1e6 / b

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    (out / f"dump_{stamp}.bin").write_bytes(header + payload)
    csv_path = out / f"dump_{stamp}.csv"
    # Written under a temporary name and then renamed, so the notebook's "Follow new dumps"
    # watcher can never pick up a half-written file.
    tmp_path = csv_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "raw", "mv"])
        for i, r in enumerate(raw):
            t_s = (a + b * i) / 1e6
            mv = cal[r] if cal_valid and r != 0xFFFF else ""
            w.writerow([f"{t_s:.6f}", r, mv])
    tmp_path.replace(csv_path)

    total = HEADER.size + payload_bytes + 4
    print(f"CRC OK, {total / 1024:.0f} KB in {elapsed:.2f} s ({total / 1024 / elapsed:.0f} KB/s)")
    print(f"samples {n_samples} ({n_samples / sample_hz:.2f} s), configured {sample_hz} Hz, "
          f"fitted {fitted_hz:.2f} Hz, timestamp jitter max {worst_us / 1000:.2f} ms")
    print(f"overflows {overflows}, invalid {invalid}" + ("   <-- DATA WAS LOST" if overflows else ""))
    if n_samples and cal_valid:
        mvs = [cal[r] for r in raw if r != 0xFFFF]
        print(f"mV min {min(mvs)}  max {max(mvs)}")
    if args.square and n_samples:
        check_square(raw)
    print(f"saved {csv_path}")


if __name__ == "__main__":
    main()
