"""Probe candidate replacement addresses through Smarty the same way
validate_address would. Reports DPV, footnotes, canonical delivery line,
and whether our Layer 3 comparison (house/zip/state) would accept."""

import os
import re
import httpx
from dotenv import load_dotenv

load_dotenv()
KEY = os.environ["SMARTY_EMBEDDED_KEY"]
URL = "https://us-street.api.smarty.com/street-address"

_HOUSE_RE = re.compile(r"^\s*(\d+)\b")
_ZIP_RE = re.compile(r"\b(\d{5})\b")
_STATE_RE = re.compile(r"\b([A-Za-z]{2})\b(?=[,\s.]+\d{5}\b)")

CANDIDATES = [
    ("MD slot (user-provided)", "2600 Tower Oaks Blvd, Rockville, MD 20852"),
    ("TX slot (my pick #1: Dallas landmark)", "1401 Elm St, Dallas TX 75202"),
    ("TX slot (my pick #2: Dallas office tower)", "1201 Elm St, Dallas TX 75270"),
    ("TX slot (my pick #3: San Antonio downtown)", "300 Alamo Plaza, San Antonio TX 78205"),
]


def probe(label: str, address: str) -> None:
    print(f"\n[{label}]")
    print(f"  input: {address}")
    h = _HOUSE_RE.search(address)
    z = _ZIP_RE.findall(address)
    st = _STATE_RE.findall(address)
    if not h or not z or not st:
        print("  [BAD] Layer 1 pre-flight fail (missing house/zip/state)")
        return
    user_house, user_zip, user_state = h.group(1), z[-1], st[-1]

    r = httpx.get(
        URL,
        params={"key": KEY, "street": address, "candidates": 1, "match": "strict"},
        headers={"Referer": "http://localhost"},
        timeout=10.0,
    )
    r.raise_for_status()
    hits = r.json()
    if not hits:
        print("  [BAD] Smarty returned [] (would surface as no_match)")
        return
    hit = hits[0]
    c = hit.get("components", {}) or {}
    an = hit.get("analysis", {}) or {}
    meta = hit.get("metadata", {}) or {}
    sh, sz, sst = c.get("primary_number"), c.get("zipcode"), (c.get("state_abbreviation") or "").upper()
    mism = []
    if sh != user_house:
        mism.append(f"house {user_house}->{sh}")
    if sz != user_zip:
        mism.append(f"zip {user_zip}->{sz}")
    if sst != user_state.upper():
        mism.append(f"state {user_state}->{sst}")

    tag = "[OK ]" if not mism else "[BAD]"
    print(f"  {tag}")
    print(f"  delivery: {hit.get('delivery_line_1')}, {hit.get('last_line')}")
    print(f"  dpv={an.get('dpv_match_code')} footnotes={an.get('footnotes')!r}")
    print(f"  rdi={meta.get('rdi')} record_type={meta.get('record_type')}")
    if mism:
        print(f"  layer3 MISMATCH: {', '.join(mism)}")


def main():
    for label, addr in CANDIDATES:
        probe(label, addr)


if __name__ == "__main__":
    main()
