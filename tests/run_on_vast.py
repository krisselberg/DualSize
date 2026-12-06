#!/usr/bin/env python3
"""Ephemeral 1x Vast.ai RTX 4090 Runner with Mandatory Auto-Destroy Trap.

Provisions 1x RTX 4090 running `udxs/ispd26:v4`, uploads `src/`, `cache/`, and the target
worker script, executes on GPU + official OpenROAD, retrieves the output JSON, and
ALWAYS destroys the Vast.ai instance on exit/interrupt/exception.
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
import vastai_sdk

LOCAL_ROOT = Path(__file__).resolve().parent.parent
SSH_KEY = Path(os.environ.get("VAST_SSH_KEY", str(Path.home() / ".ssh" / "id_ed25519")))


def _ssh_base_args(host: str, port: int) -> list[str]:
    return [
        "ssh",
        "-i", str(SSH_KEY),
        "-o", "IdentitiesOnly=yes",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "LogLevel=ERROR",
        "-o", "ConnectTimeout=10",
        "-p", str(port),
        f"root@{host}",
    ]


def _pick_offer(v: vastai_sdk.VastAI, max_dph: float = 0.48, offer_id: int | None = None, exclude_ids: set[int] | None = None, min_ram_gb: int = 0):
    exclude_ids = exclude_ids or set()
    if offer_id is not None:
        exact = v.search_offers(query=f"id={offer_id}", limit=1)
        if exact:
            return exact[0]
    ram_q = f"cpu_ram>={min_ram_gb}" if min_ram_gb > 0 else ""
    # Prefer fast CPU (>= 4.4 GHz) + >= 1.5 Gbps download + high reliability RTX 4090
    for q_extra in ["cpu_ghz>=4.4 inet_down>=1500", "cpu_ghz>=3.8 inet_down>=1000", "inet_down>=500", ""]:
        query = (
            f"gpu_name=RTX_4090 num_gpus=1 rentable=true verified=true "
            f"reliability>=0.98 disk_space>=30 cuda_vers>=12.0 dph<={max_dph} {ram_q} {q_extra}"
        ).strip()
        offers = [o for o in v.search_offers(query=query, order="dph+", limit=15) if int(o["id"]) not in exclude_ids]
        if offers:
            offers.sort(
                key=lambda o: (
                    round(float(o.get("dph_total", 99.0)), 2),
                    -(float(o.get("cpu_ghz", 0.0))),
                    -(float(o.get("inet_down", 0.0))),
                )
            )
            return offers[0]
    raise RuntimeError("No matching RTX 4090 Vast.ai offer found under spend cap.")


def _get_ssh_targets(info: dict) -> list[tuple[str, int]]:
    targets = []
    pub_ip = info.get("public_ipaddr")
    ports = info.get("ports") or {}
    tcp22 = ports.get("22/tcp") or []
    if pub_ip and tcp22:
        try:
            dp = int(tcp22[0]["HostPort"])
            targets.append((str(pub_ip), dp))
        except Exception:
            pass
    if info.get("ssh_host") and info.get("ssh_port"):
        targets.append((str(info["ssh_host"]), int(info["ssh_port"])))
    return targets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", required=True, help="Local Python script under tests/ to run remotely")
    parser.add_argument("--remote-out", required=True, help="Remote JSON output path to download")
    parser.add_argument("--local-out", required=True, help="Local JSON output path to write")
    parser.add_argument("--image", default="udxs/ispd26:v4")
    parser.add_argument("--max-dph", type=float, default=0.48)
    parser.add_argument("--offer-id", type=int, default=None)
    parser.add_argument("--exclude-offers", default="")
    parser.add_argument("--min-ram", type=int, default=0, help="Minimum host RAM in GB")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--extra-args", default="", help="Extra CLI args forwarded to remote worker")
    args = parser.parse_args()

    worker_path = Path(args.worker)
    if not worker_path.is_absolute():
        worker_path = LOCAL_ROOT / worker_path
    if not worker_path.exists():
        raise FileNotFoundError(worker_path)

    v = vastai_sdk.VastAI()
    excl = {int(x) for x in args.exclude_offers.split(",") if x.strip()}
    offer = _pick_offer(v, max_dph=args.max_dph, offer_id=args.offer_id, exclude_ids=excl, min_ram_gb=args.min_ram)
    print(
        f"[Vast] Selected RTX 4090 offer id={offer['id']} dph=${offer['dph_total']:.3f}/hr "
        f"cpu={offer.get('cpu_cores_effective',0):.0f}x{offer.get('cpu_ghz',0):.1f}GHz "
        f"ram={offer.get('cpu_ram',0)/1024:.0f}GB down={offer.get('inet_down',0):.0f}Mbps loc={offer.get('geolocation','')}",
        flush=True,
    )

    iid = None
    destroyed = False

    def _destroy_trap(*_args):
        nonlocal iid, destroyed
        if iid is not None and not destroyed:
            destroyed = True
            try:
                print(f"[Vast] Auto-destroy trap destroying instance {iid}...", flush=True)
                v.destroy_instance(id=iid)
            except Exception as e:
                print(f"[Vast] WARNING destroy_instance({iid}) error: {e}", file=sys.stderr, flush=True)

    atexit.register(_destroy_trap)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda s, f: (_destroy_trap(), sys.exit(128 + s)))

    t_start = time.time()
    try:
        resp = v.create_instance(
            id=int(offer["id"]),
            image=args.image,
            disk=35.0,
            ssh=True,
            direct=True,
            label="dualsize-gpu-rtx4090",
        )
        iid = int(resp["new_contract"])
        print(f"[Vast] Created instance id={iid}. Waiting for running + SSH...", flush=True)

        # Poll for SSH connectivity
        ssh_cmd = None
        last_status = ""
        deadline = time.time() + 600
        while time.time() < deadline:
            info = v.show_instance(id=iid)
            st = str(info.get("actual_status") or "")
            msg = str(info.get("status_msg") or "")
            cur_s = f"{st} | {msg}"
            if cur_s != last_status:
                print(f"[Vast] +{int(time.time()-t_start)}s status: {cur_s}", flush=True)
                last_status = cur_s
            # Fail fast if entrypoint loop or container crash occurs (ignore benign apt-get GPG warnings during image build)
            if "exited" in st.lower() or ("error" in msg.lower() and "gpg error" not in msg.lower() and "an error occurred during the signature" not in msg.lower()):
                if time.time() - t_start > 45 and "pull" not in msg.lower():
                    raise RuntimeError(f"Container failed early: {cur_s}")
            if st == "running":
                for host, port in _get_ssh_targets(info):
                    test_cmd = _ssh_base_args(host, port) + ["echo SSH_READY"]
                    p = subprocess.run(test_cmd, capture_output=True, text=True, timeout=15)
                    if p.returncode == 0 and "SSH_READY" in p.stdout:
                        ssh_cmd = _ssh_base_args(host, port)
                        print(f"[Vast] SSH connected via {host}:{port} in {int(time.time()-t_start)}s!", flush=True)
                        break
                if ssh_cmd is not None:
                    break
            time.sleep(5)

        if ssh_cmd is None:
            raise TimeoutError(f"Timed out waiting for SSH on Vast instance {iid} (last status: {last_status})")

        # Upload src, cache, and worker cleanly via tar over SSH
        print("[Vast] Uploading /opt/dualsize/{src,cache} and worker...", flush=True)
        subprocess.run(ssh_cmd + ["mkdir -p /opt/dualsize/tests"], check=True, timeout=30)
        tar_proc = subprocess.Popen(
            ["tar", "-C", str(LOCAL_ROOT), "-cf", "-", "src", "cache", f"tests/{worker_path.name}"],
            stdout=subprocess.PIPE,
        )
        unpack = subprocess.run(
            ssh_cmd + ["tar -C /opt/dualsize -xf -"],
            stdin=tar_proc.stdout,
            capture_output=True,
            text=True,
            timeout=120,
        )
        tar_proc.wait()
        if unpack.returncode != 0:
            raise RuntimeError(f"Upload failed: {unpack.stderr}")

        # Install torch/numpy/scipy if not already installed & run worker with hard timeout
        setup_and_run = (
            f"set -e; "
            f"python3 -c 'import torch; assert torch.cuda.is_available()' 2>/dev/null || "
            f"(pip install -q --break-system-packages torch numpy scipy || "
            f"python3 -m pip install -q --break-system-packages torch numpy scipy); "
            f"timeout {args.timeout} python3 -u /opt/dualsize/tests/{worker_path.name} {args.extra_args}"
        )
        print(f"[Vast] Running remote worker ({worker_path.name})...", flush=True)
        run_p = subprocess.run(ssh_cmd + [setup_and_run], timeout=args.timeout + 120)
        if run_p.returncode != 0:
            raise RuntimeError(f"Remote worker failed with exit code {run_p.returncode}")

        # Download remote JSON artifact
        print(f"[Vast] Fetching {args.remote_out} -> {args.local_out}...", flush=True)
        dl_p = subprocess.run(ssh_cmd + [f"cat {args.remote_out}"], capture_output=True, text=True, check=True, timeout=60)
        out_path = Path(args.local_out)
        if not out_path.is_absolute():
            out_path = LOCAL_ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Validate JSON cleanly before writing
        parsed = json.loads(dl_p.stdout)
        out_path.write_text(json.dumps(parsed, indent=2))
        elapsed = time.time() - t_start
        est_cost = (elapsed / 3600.0) * float(offer["dph_total"])
        print(f"[Vast] Success! Total wall={elapsed:.1f}s, est_cost=${est_cost:.4f}", flush=True)
    finally:
        _destroy_trap()
        # Verify zero residual running instances from this script
        if iid is not None:
            try:
                cur_ids = {int(x["id"]): x.get("actual_status") for x in v.show_instances()}
                print(f"[Vast] Post-destroy check: instance {iid} present={iid in cur_ids}", flush=True)
            except Exception:
                pass


if __name__ == "__main__":
    main()
