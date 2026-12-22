"""Publish Paper #7 PDF + LaTeX source bundle to Zenodo via official REST API.

Reads the Zenodo Personal Access Token (scopes: `deposit:write`, `deposit:actions`) from:
  1. `ZENODO_TOKEN` environment variable, or
  2. `C:\\Users\\chris\\Desktop\\Archives\\axyndra-qgenesis\\.research-state\\.zenodo_token`

NEVER prints token contents.

Usage:
  python release/publish_paper7_zenodo.py --dry-run
  python release/publish_paper7_zenodo.py --publish
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QGENESIS_TOKEN_PATH = Path(r"C:\Users\chris\Desktop\Archives\axyndra-qgenesis\.research-state\.zenodo_token")
QGENESIS_PUBS_PATH = Path(r"C:\Users\chris\Desktop\Archives\axyndra-qgenesis\.research-state\zenodo_publications.json")
API_BASE = "https://zenodo.org/api"

PDF_NAME = "Axyndra_Paper7_PathA_Consumer_Frontier_Reliability.pdf"
TAR_NAME = "paper7-arxiv-submission.tar.gz"


def load_token() -> str:
    tok = os.environ.get("ZENODO_TOKEN", "").strip()
    if tok:
        return tok
    if QGENESIS_TOKEN_PATH.exists():
        tok = QGENESIS_TOKEN_PATH.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    raise RuntimeError(
        "No Zenodo token found. Set ZENODO_TOKEN or configure .research-state/.zenodo_token."
    )


def api_json(method: str, url: str, token: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Authorization": f"Bearer {token}"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Zenodo API {method} {url} -> HTTP {exc.code}: {body}") from exc


def upload_file_bucket(bucket_url: str, local_path: Path, remote_name: str, token: str) -> dict:
    url = f"{bucket_url}/{remote_name}"
    data = local_path.read_bytes()
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/octet-stream",
        },
        method="PUT",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Zenodo upload {remote_name} -> HTTP {exc.code}: {body}") from exc


METADATA = {
    "title": (
        "Consumer-Hardware Frontier Reliability via Anchor-Regularized RLVR "
        "and Composable Verification Runtimes"
    ),
    "upload_type": "publication",
    "publication_type": "preprint",
    "description": (
        "Axyndra Path A introduces a two-tier architecture for frontier-grade reliability on consumer hardware "
        "(24 GiB discrete GPUs and 128 GiB unified memory) with zero decode-speed penalty and zero cloud spend ($0.00): "
        "(1) Tier A merges and unwraps Anchor Top-64 KL-regularized GRPO/RLVR LoRA adapters directly into bare linear "
        "layers (1.0182x base decode speed, 217.42 tok/s aggregate at batch 8 on RTX 4090); "
        "(2) Tier B (axyndra-infer / axyndra-serve) composes deterministic 16-register transactional state memory "
        "(0/1,888 false positives), axyndra-opt v0.4.0 anisotropy-debiased QKP RAG packing (<9 ms/query), bounded "
        "visible-test code repair, and isolated python -I math escalation. Under a sealed one-shot blind confirmation "
        "protocol (manifest_sha256: fce9d0c7e2e6...; 2,272 unseen items total), all three backbones gain significantly: "
        "Qwen3-4B (GSM8K 86.68%->90.46%, MBPP 67.73%->74.09%, MATH-500 31.33%->50.00%, OW 75%->100%), "
        "Qwen3-14B NF4 (6/6 suites improved; GSM8K 91.41%->93.93%, MATH-500 33.33%->40.67%, OW 91.67%->100%), and "
        "Qwen4-35B-A3B-FP8 (256 new wins vs 2 regressions; GSM8K 79.35%->95.11%, MBPP 81.36%->85.00%, "
        "MATH-500 33.33%->42.67%, OW 61.90%->100%). Anchor Top-64 KL (beta=0.5) reverses small-N dev rankings blind, "
        "beating unanchored control (beta=0.0) on GSM8K (+9), MATH-500 (+4), and HumanEval (+3) while nearly halving "
        "regressions. Scaling entropy-normalized Anchor KL RLVR on a decontaminated 9,146-task pool yields zero dev "
        "regressions on both 4B (400 upd, WT2 PPL 25.57->25.39) and 14B (200 upd, GSM8K 88%->92%, MATH 36.7%->40.0%). "
        "Held-out multi-hop RAG packing raises all-gold-hops hit rate from 20.0%->72.0% on HotpotQA and 32.0%->50.7% "
        "on 2WikiMultihopQA (+12.7 pp vs exact linear MILP, p=0.00132). Honest negative results (35B FP8 RLVR KL-gate "
        "failure, ARC-AGI-1 synthesis boundary, BF16 merge rounding) are reported in full."
    ),
    "creators": [
        {
            "name": "Aleman, Christopher",
            "affiliation": "Axyndra Research",
        }
    ],
    "access_right": "open",
    "license": "cc-by-4.0",
    "keywords": [
        "large language models",
        "RLVR",
        "GRPO",
        "KL regularization",
        "consumer hardware",
        "RAG",
        "quadratic knapsack",
        "transactional memory",
        "local inference",
    ],
    "related_identifiers": [
        {
            "identifier": "10.5281/zenodo.25499050",
            "relation": "references",
            "scheme": "doi",
        },
        {
            "identifier": "10.5281/zenodo.25502870",
            "relation": "references",
            "scheme": "doi",
        },
        {
            "identifier": "https://github.com/Axyndra-Research/axyndra-path-a",
            "relation": "isSupplementedBy",
            "scheme": "url",
        },
        {
            "identifier": "https://github.com/Axyndra-Research/axyndra-papers",
            "relation": "isDerivedFrom",
            "scheme": "url",
        },
    ],
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--publish", action="store_true", help="Publish permanently to mint Zenodo DOI")
    ap.add_argument("--dry-run", action="store_true", help="Verify local files & token only")
    args = ap.parse_args()

    files = [
        (ROOT / "paper7" / "main.pdf", PDF_NAME),
        (ROOT / "paper7" / "arxiv-submission.tar.gz", TAR_NAME),
    ]
    for lp, rn in files:
        if not lp.exists():
            raise FileNotFoundError(f"Missing file: {lp}")
        print(f"[FILE OK] paper7: {lp} ({lp.stat().st_size:,} bytes) -> {rn}")

    token = load_token()
    existing = api_json("GET", f"{API_BASE}/deposit/depositions?size=5", token)
    print(f"[AUTH OK] Zenodo REST API connected ({len(existing)} recent depositions visible).")
    if args.dry_run:
        return 0

    dep = api_json("POST", f"{API_BASE}/deposit/depositions", token, payload={})
    dep_id = dep["id"]
    bucket = dep["links"]["bucket"]
    print(f"[CREATED DRAFT] paper7: deposition_id={dep_id}")

    for lp, rn in files:
        up = upload_file_bucket(bucket, lp, rn, token)
        print(f"  [UPLOADED] {rn} ({up.get('size')} bytes)")

    api_json(
        "PUT",
        f"{API_BASE}/deposit/depositions/{dep_id}",
        token,
        payload={"metadata": METADATA},
    )
    print("  [METADATA OK] paper7")

    if args.publish:
        pub = api_json("POST", f"{API_BASE}/deposit/depositions/{dep_id}/actions/publish", token)
        doi = pub.get("doi") or pub.get("metadata", {}).get("prereserve_doi", {}).get("doi")
        rec_url = pub.get("links", {}).get("record_html") or f"https://zenodo.org/records/{dep_id}"
        print(f"  [PUBLISHED!] paper7: DOI={doi} | URL={rec_url}")
        result = {"id": dep_id, "doi": doi, "url": rec_url, "published": True}
    else:
        prereserved = dep.get("metadata", {}).get("prereserve_doi", {}).get("doi")
        print(f"  [DRAFT SAVED] paper7: prereserved_doi={prereserved} (re-run with --publish to mint)")
        result = {"id": dep_id, "prereserved_doi": prereserved, "published": False}

    out_path = ROOT / "results" / "paper7_zenodo.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_path}")

    if args.publish and QGENESIS_PUBS_PATH.exists():
        pubs = json.loads(QGENESIS_PUBS_PATH.read_text(encoding="utf-8"))
        pubs["paper7"] = result
        QGENESIS_PUBS_PATH.write_text(json.dumps(pubs, indent=2), encoding="utf-8")
        print(f"[UPDATED] {QGENESIS_PUBS_PATH}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
