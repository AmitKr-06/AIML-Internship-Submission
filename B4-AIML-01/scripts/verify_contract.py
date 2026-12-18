"""Fails (exit 1) if any frozen weight file is missing or its SHA-256 differs from the contract."""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1])) 
from src.config import get_config

try:
    cfg = get_config()                       # loads the contract and verifies every hash
    ok, msg = True, "contract OK"
except Exception as e:
    ok, msg = False, f"{type(e).__name__}: {e}"

json.dump({"contract_ok": ok, "message": msg}, open("reports/metrics/contract_check.json", "w"), indent=2)
print(msg)
sys.exit(0 if ok else 1)