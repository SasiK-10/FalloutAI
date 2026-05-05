"""Probe each SQE mock key against Smarty and report USPS-deliverability.

For each address key in sqe_mock.json we call the Smarty us-street API and
report: did Smarty return a candidate? DPV code? Any footnotes? And the
canonical delivery line. Addresses where Smarty returns [] or DPV != Y
will never validate through Layer 2 in tools.py, so users can never reach
their SQE entry.
"""

import json
import os
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()

SMARTY_URL = "https://us-street.api.smarty.com/street-address"
KEY = os.environ["SMARTY_EMBEDDED_KEY"]
ROOT = Path(__file__).parent


def probe(address: str, user_house: str, user_zip: str, user_state: str) -> dict:
    """Mirror validate_address: Smarty-returns-any-candidate AND Layer 3 match."""
    r = httpx.get(
        SMARTY_URL,
        params={"key": KEY, "street": address, "candidates": 1, "match": "strict"},
        headers={"Referer": "http://localhost"},
        timeout=10.0,
    )
    r.raise_for_status()
    hits = r.json()
    if not hits:
        return {"reachable": False, "reason": "smarty returned [] (no_match)"}
    h = hits[0]
    comp = h.get("components", {}) or {}
    an = h.get("analysis", {}) or {}
    smarty_house = comp.get("primary_number")
    smarty_zip = comp.get("zipcode")
    smarty_state = (comp.get("state_abbreviation") or "").upper()
    mismatches = []
    if smarty_house != user_house:
        mismatches.append(f"house ({user_house}->{smarty_house})")
    if smarty_zip != user_zip:
        mismatches.append(f"zip ({user_zip}->{smarty_zip})")
    if smarty_state != user_state.upper():
        mismatches.append(f"state ({user_state}->{smarty_state})")
    reachable = not mismatches
    return {
        "reachable": reachable,
        "reason": "layer3 mismatch: " + ", ".join(mismatches) if mismatches else "ok",
        "dpv": an.get("dpv_match_code"),
        "footnotes": an.get("footnotes") or "",
        "delivery": f"{h.get('delivery_line_1','')}, {h.get('last_line','')}",
    }


import re

_ZIP4_RE = re.compile(r"(\b\d{5})-\d{4}\b")
_HOUSE_RE = re.compile(r"^\s*(\d+)\b")
_ZIP_RE = re.compile(r"\b(\d{5})\b")
_STATE_RE = re.compile(r"\b([A-Za-z]{2})\b(?=[,\s.]+\d{5}\b)")


def user_form(key: str) -> str:
    return _ZIP4_RE.sub(r"\1", key)


def parts(s: str) -> tuple[str, str, str]:
    h = _HOUSE_RE.search(s)
    z = _ZIP_RE.findall(s)
    st = _STATE_RE.findall(s)
    return h.group(1), z[-1], st[-1]


def main():
    sqe = json.loads((ROOT / "sqe_mock.json").read_text())
    print(f"Probing {len(sqe)} SQE keys in user-typed form (5-digit ZIP)...\n")
    all_reachable = True
    for key in sqe.keys():
        typed = user_form(key)
        user_house, user_zip, user_state = parts(typed)
        res = probe(typed, user_house, user_zip, user_state)
        status = "OK " if res.get("reachable") else "BAD"
        print(f"[{status}] key: {key}")
        print(f"        probed as: {typed}")
        for k, v in res.items():
            print(f"        {k}: {v}")
        print()
        if not res.get("reachable"):
            all_reachable = False
    print("=" * 60)
    print("ALL REACHABLE" if all_reachable else "SOME UNREACHABLE")


if __name__ == "__main__":
    main()
