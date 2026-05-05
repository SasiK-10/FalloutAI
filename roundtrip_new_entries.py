"""Programmatic round-trip for the two newly-swapped SQE entries.

Calls validate_address and check_service_availability directly (no LLM)
to prove: user input -> validated canonical form -> SQE match -> products.
"""
import json
import sys
import types

# Stub fastmcp BEFORE importing tools to sidestep the known fastmcp/mcp
# version skew when importing tools as a plain module.
if "fastmcp" not in sys.modules:
    stub = types.ModuleType("fastmcp")
    class _FakeMCP:
        def __init__(self, *a, **kw): pass
        def tool(self, fn): return fn
    stub.FastMCP = _FakeMCP
    sys.modules["fastmcp"] = stub

from dotenv import load_dotenv
load_dotenv()

from tools import validate_address, check_service_availability, SQE_INDEX
from schemas import AddressInput, ServiceInput

CASES = [
    "2600 Tower Oaks Blvd, Rockville MD 20852",
    "1401 Elm St, Dallas TX 75202",
]

print("SQE_INDEX keys:", list(SQE_INDEX.keys()))
print()

for raw in CASES:
    print(f"--- input: {raw}")
    vr = json.loads(validate_address(AddressInput(address=raw)))
    print(f"  validate_address: ok={vr['ok']} validated={vr.get('validated_address')!r} err={vr.get('error_code')}")
    if not vr["ok"]:
        print("  -> stop (validation failed)")
        print()
        continue
    sr = json.loads(check_service_availability(ServiceInput(validated_address=vr["validated_address"])))
    print(f"  sqe: ok={sr['ok']} products={sr.get('products')} err={sr.get('error_code')}")
    print(f"  message: {sr['message']}")
    print()
