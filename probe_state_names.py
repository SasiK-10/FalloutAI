"""Exercise full-state-name inputs through both sides:
  - validate_address + check_service_availability (tools.py)
  - mask_text (pii_vault.py)

Each case shows the cleaned form, validation outcome, SQE products,
and what the masker replaces in the raw user string.
"""
import json
import sys
import types

if "fastmcp" not in sys.modules:
    stub = types.ModuleType("fastmcp")
    class _FakeMCP:
        def __init__(self, *a, **kw): pass
        def tool(self, fn): return fn
    stub.FastMCP = _FakeMCP
    sys.modules["fastmcp"] = stub

from dotenv import load_dotenv
load_dotenv()

from tools import validate_address, check_service_availability, _clean_address
from schemas import AddressInput, ServiceInput
from pii_vault import mask_pii

CASES = [
    # Full state name, lowercase
    "1401 Elm St, Dallas texas 75202",
    # Full state name, Title-case
    "105 Decker Ct, Irving Texas 75062",
    # Full state name, ALL CAPS
    "2600 Tower Oaks Blvd, Rockville MARYLAND 20852",
    # Multi-word full state name
    "123 Main St, Albany new york 12207",
    # Control — 2-letter state (should behave unchanged)
    "7421 Frankford Rd, Dallas TX 75252",
    # Edge — bare "georgia" in casual text (no ZIP after) — should NOT be rewritten
    "I live in georgia and work in Dallas TX 75202",
]

for raw in CASES:
    print("=" * 70)
    print(f"INPUT : {raw}")
    cleaned = _clean_address(raw)
    print(f"CLEAN : {cleaned}")

    # Validator
    vr = json.loads(validate_address(AddressInput(address=raw)))
    print(f"VALID : ok={vr['ok']} err={vr.get('error_code')}")
    if vr["ok"]:
        print(f"        validated={vr['validated_address']!r}")
        sr = json.loads(check_service_availability(ServiceInput(validated_address=vr["validated_address"])))
        print(f"SQE   : ok={sr['ok']} products={sr.get('products')}")
    else:
        print(f"        msg={vr['message']}")

    # Masker
    masked = mask_pii("probe-thread", raw)
    print(f"MASK  : {masked}")
    print()
