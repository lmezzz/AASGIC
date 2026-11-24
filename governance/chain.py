"""
Shared helpers for talking to the AASGICGovernance contract (web3.py).

Local development uses a Hardhat node (`npx hardhat node`), whose first accounts are unlocked:
  account 0 = Ayaan, 1 = Amna, 2 = Sabih  (governance members)
  account 3 = API operator               (allowed to log predictions once approved)
"""
import hashlib
import json
import os
from pathlib import Path

from web3 import Web3

ROOT = Path(__file__).resolve().parent.parent
ARTIFACT = ROOT / "blockchain" / "artifacts" / "contracts" / "AASGICGovernance.sol" / "AASGICGovernance.json"
DEPLOYMENT = Path(__file__).resolve().parent / "deployment.json"
RPC_URL = os.environ.get("AASGIC_RPC_URL", "http://127.0.0.1:8545")

MEMBER_NAMES = ["Ayaan", "Amna", "Sabih"]
OPERATOR_INDEX = 3
KIND = ["MODEL", "OPERATOR"]
STATUS = ["PENDING", "APPROVED", "REJECTED"]


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return "0x" + h.hexdigest()


def sha256_text(text: str) -> str:
    return "0x" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def model_hash(model_dir: Path) -> str:
    """Hash of the model weights + config + label mapping, so any change gives a new version."""
    h = hashlib.sha256()
    for name in ["model.safetensors", "config.json", "category_names.json"]:
        p = Path(model_dir) / name
        if p.exists():
            h.update(name.encode())
            h.update(bytes.fromhex(sha256_file(p)[2:]))
    return "0x" + h.hexdigest()


def connect() -> Web3:
    w3 = Web3(Web3.HTTPProvider(RPC_URL))
    if not w3.is_connected():
        raise SystemExit(f"Cannot reach blockchain node at {RPC_URL}. Start it with: "
                         f"cd blockchain && npx hardhat node")
    return w3


def load_artifact() -> dict:
    if not ARTIFACT.exists():
        raise SystemExit("Contract not compiled. Run: cd blockchain && npx hardhat compile")
    return json.loads(ARTIFACT.read_text())


def contract(w3: Web3):
    if not DEPLOYMENT.exists():
        raise SystemExit("Contract not deployed. Run: .venv/bin/python governance/cli.py deploy")
    dep = json.loads(DEPLOYMENT.read_text())
    if not w3.eth.get_code(dep["address"]):
        raise SystemExit(f"No contract at {dep['address']} (node restarted?). Re-run deploy.")
    return w3.eth.contract(address=dep["address"], abi=load_artifact()["abi"])


def member_account(w3: Web3, name: str) -> str:
    try:
        return w3.eth.accounts[[n.lower() for n in MEMBER_NAMES].index(name.lower())]
    except ValueError:
        raise SystemExit(f"Unknown member '{name}'. Members: {', '.join(MEMBER_NAMES)}")


def operator_account(w3: Web3) -> str:
    return w3.eth.accounts[OPERATOR_INDEX]


def send(w3: Web3, fn, sender: str):
    """Send a transaction and wait for it; returns the receipt."""
    tx = fn.transact({"from": sender})
    receipt = w3.eth.wait_for_transaction_receipt(tx)
    if receipt.status != 1:
        raise RuntimeError(f"Transaction {tx.hex()} failed")
    return receipt
