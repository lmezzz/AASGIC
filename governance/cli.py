"""
AASGIC governance command-line tool.

Examples (with `cd blockchain && npx hardhat node` running in another terminal):
  .venv/bin/python governance/cli.py deploy
  .venv/bin/python governance/cli.py propose-operator --by Sabih
  .venv/bin/python governance/cli.py propose-model --by Ayaan --model models/bert-icd10-216
  .venv/bin/python governance/cli.py vote 0 --by Amna --approve
  .venv/bin/python governance/cli.py status
  .venv/bin/python governance/cli.py audit
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chain  # noqa: E402
from web3.exceptions import ContractLogicError  # noqa: E402
from web3.logs import DISCARD  # noqa: E402

ROOT = chain.ROOT


def cmd_deploy(args):
    w3 = chain.connect()
    art = chain.load_artifact()
    members = [w3.eth.accounts[i] for i in range(len(chain.MEMBER_NAMES))]
    factory = w3.eth.contract(abi=art["abi"], bytecode=art["bytecode"])
    tx = factory.constructor(members, chain.MEMBER_NAMES, args.quorum).transact({"from": members[0]})
    rcpt = w3.eth.wait_for_transaction_receipt(tx)
    dep = {"address": rcpt.contractAddress, "chain_id": w3.eth.chain_id, "block": rcpt.blockNumber,
           "members": dict(zip(chain.MEMBER_NAMES, members)), "quorum": args.quorum,
           "operator": chain.operator_account(w3)}
    chain.DEPLOYMENT.write_text(json.dumps(dep, indent=2))
    print(f"Deployed AASGICGovernance at {rcpt.contractAddress} (block {rcpt.blockNumber})")
    for n, a in dep["members"].items():
        print(f"  member {n:<6} {a}")
    print(f"  quorum {args.quorum}-of-{len(members)}")


def _created_id(gov, rcpt):
    return gov.events.ProposalCreated().process_receipt(rcpt, errors=DISCARD)[0]["args"]["id"]


def cmd_propose_model(args):
    w3 = chain.connect()
    gov = chain.contract(w3)
    model_dir = (ROOT / args.model).resolve()
    mhash = chain.model_hash(model_dir)
    dhash = chain.sha256_file(ROOT / args.data)
    acc = args.accuracy
    if acc is None:
        # metrics saved next to the model (03_finetune_bert.py --out), else the pipeline default
        mfile = next((f for f in [model_dir / "finetune_metrics.json",
                                  ROOT / "data/processed/finetune_metrics.json"] if f.exists()), None)
        if mfile is None:
            raise SystemExit("No finetune_metrics.json found; pass --accuracy explicitly")
        acc = json.loads(mfile.read_text())[-1]["accuracy"]
    bps = round(acc * 10000)
    rcpt = chain.send(w3, gov.functions.proposeModel(mhash, dhash, bps, args.uri),
                      chain.member_account(w3, args.by))
    pid = _created_id(gov, rcpt)
    print(f"Proposal #{pid} (MODEL) by {args.by}")
    print(f"  model hash : {mhash}\n  data hash  : {dhash}\n  accuracy   : {bps / 100:.2f}%\n  uri        : {args.uri}")
    if args.self_vote:
        chain.send(w3, gov.functions.vote(pid, True), chain.member_account(w3, args.by))
        print(f"  {args.by} voted APPROVE")


def cmd_propose_operator(args):
    w3 = chain.connect()
    gov = chain.contract(w3)
    op = args.address or chain.operator_account(w3)
    rcpt = chain.send(w3, gov.functions.proposeOperator(op, not args.revoke), chain.member_account(w3, args.by))
    pid = _created_id(gov, rcpt)
    print(f"Proposal #{pid} (OPERATOR {'revoke' if args.revoke else 'authorise'} {op}) by {args.by}")
    if args.self_vote:
        chain.send(w3, gov.functions.vote(pid, True), chain.member_account(w3, args.by))
        print(f"  {args.by} voted APPROVE")


def cmd_vote(args):
    w3 = chain.connect()
    gov = chain.contract(w3)
    rcpt = chain.send(w3, gov.functions.vote(args.id, args.approve), chain.member_account(w3, args.by))
    print(f"{args.by} voted {'APPROVE' if args.approve else 'REJECT'} on proposal #{args.id}")
    for ev in gov.events.ModelActivated().process_receipt(rcpt, errors=DISCARD):
        print(f"  -> quorum reached: model 0x{ev['args']['modelHash'].hex()} is now ACTIVE")
    for ev in gov.events.OperatorUpdated().process_receipt(rcpt, errors=DISCARD):
        print(f"  -> quorum reached: operator {ev['args']['operator']} enabled={ev['args']['enabled']}")
    for _ in gov.events.ProposalRejected().process_receipt(rcpt, errors=DISCARD):
        print("  -> proposal REJECTED (quorum no longer reachable)")


def cmd_status(args):
    w3 = chain.connect()
    gov = chain.contract(w3)
    names = {a: gov.functions.memberName(a).call() for a in gov.functions.getMembers().call()}
    print(f"Contract  : {gov.address}  (chain id {w3.eth.chain_id})")
    print(f"Members   : {', '.join(names.values())}   quorum {gov.functions.quorum().call()}-of-{len(names)}")
    op = chain.operator_account(w3)
    print(f"Operator  : {op}  authorised={gov.functions.isOperator(op).call()}")
    if gov.functions.hasActiveModel().call():
        m = gov.functions.activeModel().call()
        print(f"Active    : model 0x{m[0].hex()}  accuracy {m[2] / 100:.2f}%  uri {m[3]}")
    else:
        print("Active    : (no approved model yet)")
    print(f"Predictions logged: {gov.functions.predictionCount().call()}")
    print("\nProposals:")
    for i in range(gov.functions.proposalCount().call()):
        p = gov.functions.getProposal(i).call()
        kind, status, proposer, _, yes, no, model, operator, enabled = p
        what = (f"model 0x{model[0].hex()[:16]}... acc {model[2] / 100:.2f}%" if kind == 0
                else f"{'authorise' if enabled else 'revoke'} operator {operator}")
        voters = [names[a] for a in names if gov.functions.hasVoted(i, a).call()]
        print(f"  #{i} {chain.KIND[kind]:<8} {chain.STATUS[status]:<8} by {names[proposer]:<6} "
              f"yes={yes} no={no} voted={voters}  {what}")


def cmd_audit(args):
    w3 = chain.connect()
    gov = chain.contract(w3)
    dep = json.loads(chain.DEPLOYMENT.read_text())
    logs = gov.events.PredictionLogged().get_logs(from_block=dep["block"])
    print(f"{len(logs)} prediction(s) on-chain:")
    for ev in logs[-args.last:]:
        a = ev["args"]
        print(f"  #{a['predictionId']}  ICD {a['icdCode']:<4} conf {a['confidenceBps'] / 100:5.1f}%  "
              f"input 0x{a['inputHash'].hex()[:16]}...  model 0x{a['modelHash'].hex()[:12]}...  "
              f"block {ev['blockNumber']}  tx 0x{ev['transactionHash'].hex().removeprefix('0x')[:16]}...")


def main():
    ap = argparse.ArgumentParser(description="AASGIC blockchain governance")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("deploy", help="deploy the governance contract")
    p.add_argument("--quorum", type=int, default=2)
    p.set_defaults(fn=cmd_deploy)

    p = sub.add_parser("propose-model", help="propose activating a model version")
    p.add_argument("--by", required=True, help="member name (Ayaan/Amna/Sabih)")
    p.add_argument("--model", default="models/bert-icd10-216")
    p.add_argument("--data", default="data/processed/icd10_216_text.csv")
    p.add_argument("--accuracy", type=float, help="test accuracy 0-1 (default: from finetune_metrics.json)")
    p.add_argument("--uri", default="github.com/lmezzz/AASGIC")
    p.add_argument("--self-vote", action="store_true", help="proposer also votes approve")
    p.set_defaults(fn=cmd_propose_model)

    p = sub.add_parser("propose-operator", help="propose authorising (or revoking) the API operator")
    p.add_argument("--by", required=True)
    p.add_argument("--address", help="operator address (default: Hardhat account 3)")
    p.add_argument("--revoke", action="store_true")
    p.add_argument("--self-vote", action="store_true")
    p.set_defaults(fn=cmd_propose_operator)

    p = sub.add_parser("vote", help="vote on a proposal")
    p.add_argument("id", type=int)
    p.add_argument("--by", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--approve", action="store_true")
    g.add_argument("--reject", dest="approve", action="store_false")
    p.set_defaults(fn=cmd_vote)

    sub.add_parser("status", help="show members, active model and proposals").set_defaults(fn=cmd_status)

    p = sub.add_parser("audit", help="show prediction audit log")
    p.add_argument("--last", type=int, default=20)
    p.set_defaults(fn=cmd_audit)

    args = ap.parse_args()
    try:
        args.fn(args)
    except ContractLogicError as e:
        msg = str(e.args[0]) if e.args else str(e)
        reason = msg.split("custom error")[-1].strip(" '()") if "custom error" in msg else msg
        raise SystemExit(f"Transaction rejected by contract: {reason}")


if __name__ == "__main__":
    main()
