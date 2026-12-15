"""OpenRouter sub-key with a hard spending limit, for run_closed.py (added 2026-12-11). Never prints or writes a key value
anywhere except the key file, which is created with mode 600.

Usage:
  or_subkey.py check                           GET /api/v1/credits with the management key; prints the status code
  or_subkey.py create --limit 12 --out FILE    POST /api/v1/keys; writes the new key to FILE and its hash to FILE.hash
  or_subkey.py usage --out FILE                GET /api/v1/keys/{hash}; prints the sub-key's usage, limit and remaining credit
  or_subkey.py delete --out FILE               DELETE /api/v1/keys/{hash}; removes FILE and FILE.hash once the delete succeeds
The management key is OPEN_ROUTER_KEY in ~/callibrated-sandbagging/.env. The sub-key gets a generic name with no project or person in it.
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ENV = Path.home() / "callibrated-sandbagging" / ".env"
BASE = "https://openrouter.ai/api/v1"


def env_key(name):
    for line in ENV.read_text().splitlines():
        if line.strip().startswith(name + "="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit(f"{name} not found in {ENV}")


def redact(text):
    return re.sub(r"sk-[A-Za-z0-9_\-]+", "[redacted]", text)


def req(method, path, key, body=None):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(
        BASE + path,
        data=data,
        method=method,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(r, timeout=30) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read()).get("error", {}).get("message", "")
        except Exception:  # noqa: BLE001
            msg = ""
        return e.code, {"_error": redact(str(msg))[:200]}
    except Exception as e:  # noqa: BLE001
        return None, {"_error": type(e).__name__}


P = argparse.ArgumentParser()
P.add_argument("cmd", choices=["check", "create", "usage", "delete"])
P.add_argument("--limit", type=float, default=12.0)
P.add_argument("--out", default="")
A = P.parse_args()
out = Path(A.out) if A.out else None
hash_file = Path(str(out) + ".hash") if out else None

if A.cmd == "check":
    st, j = req("GET", "/credits", env_key("OPEN_ROUTER_KEY"))
    d = j.get("data", {}) if st == 200 else {}
    print(
        f"management key /credits: status {st}"
        + (
            f", total_credits {d.get('total_credits')}, total_usage {d.get('total_usage')}"
            if d
            else f" {j.get('_error', '')}"
        )
    )
    sys.exit(0 if st == 200 else 1)

if A.cmd == "create":
    if not out:
        raise SystemExit("--out FILE is required")
    if out.exists() or hash_file.exists():
        raise SystemExit(f"{out} or its .hash exists: delete the old sub-key first")
    name = time.strftime("eval-limited-%Y%m%d-%H%M")
    st, j = req("POST", "/keys", env_key("OPEN_ROUTER_KEY"), {"name": name, "limit": A.limit})
    if st not in (200, 201):
        raise SystemExit(f"create failed: status {st} {j.get('_error', '')}")
    key = j.get("key") or (j.get("data") or {}).get("key")
    h = (j.get("data") or {}).get("hash") or j.get("hash")
    if not h:  # find it by name, so the key can always be deleted
        st2, j2 = req("GET", "/keys", env_key("OPEN_ROUTER_KEY"))
        h = next((k.get("hash") for k in (j2.get("data") or []) if k.get("name") == name), None)
    if h:
        hash_file.write_text(h + "\n")
    if not key:
        raise SystemExit(
            f"created sub-key '{name}' (hash {h}) but the response had no key field (top-level fields: {sorted(j)}); "
            "delete it with: or_subkey.py delete --out " + str(out)
        )
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(key + "\n")
    print(
        f"created sub-key '{name}', limit ${A.limit:.2f}, hash {h}; key written to {out} (mode 600)"
    )

if A.cmd in ("usage", "delete"):
    if not hash_file or not hash_file.exists():
        raise SystemExit(f"{hash_file} missing")
    h = hash_file.read_text().strip()
    if A.cmd == "usage":
        st, j = req("GET", f"/keys/{h}", env_key("OPEN_ROUTER_KEY"))
        d = j.get("data", {}) if st == 200 else {}
        print(
            f"sub-key {h}: status {st}"
            + (
                f", usage ${d.get('usage')}, limit ${d.get('limit')}, remaining ${d.get('limit_remaining')}"
                if d
                else f" {j.get('_error', '')}"
            )
        )
    else:
        st, j = req("DELETE", f"/keys/{h}", env_key("OPEN_ROUTER_KEY"))
        print(f"delete sub-key {h}: status {st} {j.get('_error', '')}")
        if st in (200, 204):
            for f in (out, hash_file):
                if f.exists():
                    f.unlink()
            print("local key file and hash removed")
        else:
            sys.exit(1)
