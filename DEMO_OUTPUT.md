# AASGIC: Governed demo output

Output of `scripts/run_demo.sh` with the fine-tuned model (local Hardhat chain, 2026-12-04).

Steps: deploy contract → API refuses unapproved model → members authorise operator and approve model (2-of-3) → predictions served and logged on-chain → tampered model refused.

```text
== 1. Start local blockchain (Hardhat) and compile contract
chain running at http://127.0.0.1:8545
== 2. Deploy governance contract (members: Ayaan, Amna, Sabih; quorum 2-of-3)
Deployed AASGICGovernance at 0x5FbDB2315678afecb367f032d93F642f64180aa3 (block 1)
  member Ayaan  0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266
  member Amna   0x70997970C51812dc3A010C7d01b50e0d17dc79C8
  member Sabih  0x3C44CdDdB6a900fa2b585dd299e03d12FA4293BC
  quorum 2-of-3
== 3. Start the API (model NOT approved yet)
{"local_model_hash":"0xdd8447fe536203474d8226ee31cfa90c1e677d414346aa86b575f47ed2907f72",
   "onchain_active_hash":"0x0000000000000000000000000000000000000000000000000000000000000000",
   "model_approved":false,"operator_authorised":false,"serving":false}
-> /predict before approval:
{"detail":{"error":"Model version is not approved on-chain","local_model_hash":"0xdd8447fe536203474d8226ee31cfa90c1e677d414346aa86b575f47ed2907f72",
   "onchain_active_hash":"0x0000000000000000000000000000000000000000000000000000000000000000",
   "model_approved":false,"operator_authorised":false,"serving":false}}
== 4. Governance: authorise API operator (Sabih proposes, Amna approves)
Proposal #0 (OPERATOR authorise 0x90F79bf6EB2c4f870365E785982E1f101E93b906) by Sabih
  Sabih voted APPROVE
Amna voted APPROVE on proposal #0
  -> quorum reached: operator 0x90F79bf6EB2c4f870365E785982E1f101E93b906 enabled=True
== 5. Governance: activate fine-tuned model (Ayaan proposes, Amna rejects, Sabih approves)
Proposal #1 (MODEL) by Ayaan
  model hash : 0xdd8447fe536203474d8226ee31cfa90c1e677d414346aa86b575f47ed2907f72
  data hash  : 0x65287bee89ccaf9575a263999d267640dd86ed56c627451d3e8cd397de70eda4
  accuracy   : 93.49%
  uri        : github.com/lmezzz/AASGIC@a7adf42
  Ayaan voted APPROVE
Amna voted REJECT on proposal #1
Sabih voted APPROVE on proposal #1
  -> quorum reached: model 0xdd8447fe536203474d8226ee31cfa90c1e677d414346aa86b575f47ed2907f72 is now ACTIVE
{"local_model_hash":"0xdd8447fe536203474d8226ee31cfa90c1e677d414346aa86b575f47ed2907f72",
   "onchain_active_hash":"0xdd8447fe536203474d8226ee31cfa90c1e677d414346aa86b575f47ed2907f72",
   "model_approved":true,"operator_authorised":true,"serving":true}
== 6. Predictions through the governed API
INPUT: Type 2 diabetes mellitus with diabetic chronic kidney disease
  -> E11  Type 2 diabetes mellitus  (81.2%)
     on-chain audit #0  block 9  tx 0x57322f057cf0343080...
INPUT: malignant neoplasm of upper-outer quadrant of left female breast
  -> C50  Malignant neoplasm of site of right female breast  (99.6%)
     on-chain audit #1  block 10  tx 0x00ead6560d7110d5c6...
INPUT: Crohn's disease of small intestine with rectal bleeding
  -> K50  Crohn's disease  (99.2%)
     on-chain audit #2  block 11  tx 0x7f29fef4d6d60fcc82...
INPUT: high blood sugar, frequent urination, always thirsty
  -> M1A  Chronic gout, without tophus (tophi)  (16.0%)
     on-chain audit #3  block 12  tx 0x4a9f5fadd09a410bf7...
== 7. On-chain state and audit log
Contract  : 0x5FbDB2315678afecb367f032d93F642f64180aa3  (chain id 31337)
Members   : Ayaan, Amna, Sabih   quorum 2-of-3
Operator  : 0x90F79bf6EB2c4f870365E785982E1f101E93b906  authorised=True
Active    : model 0xdd8447fe536203474d8226ee31cfa90c1e677d414346aa86b575f47ed2907f72  accuracy 93.49%  uri github.com/lmezzz/AASGIC@a7adf42
Predictions logged: 4
Proposals:
  #0 OPERATOR APPROVED by Sabih  yes=2 no=0 voted=['Amna', 'Sabih']  authorise operator 0x90F79bf6EB2c4f870365E785982E1f101E93b906
  #1 MODEL    APPROVED by Ayaan  yes=2 no=1 voted=['Ayaan', 'Amna', 'Sabih']  model 0xdd8447fe53620347... acc 93.49%
4 prediction(s) on-chain:
  #0  ICD E11  conf  81.2%  input 0x221ff5d52add99e5...  model 0xdd8447fe5362...  block 9  tx 0x57322f057cf03430...
  #1  ICD C50  conf  99.6%  input 0x7813197eebec4dba...  model 0xdd8447fe5362...  block 10  tx 0x00ead6560d7110d5...
  #2  ICD K50  conf  99.2%  input 0xa5554b1233fc3fab...  model 0xdd8447fe5362...  block 11  tx 0x7f29fef4d6d60fcc...
  #3  ICD M1A  conf  16.0%  input 0x3511f97f1dab1d72...  model 0xdd8447fe5362...  block 12  tx 0x4a9f5fadd09a410b...
== 8. Tamper test: change the model files after approval -> API must refuse
-> /predict with tampered model:
  refused: Model version is not approved on-chain
  local hash   : 0x29c4318fe8c9c559f2df06d4cd61e2f025302b6b532cb532d57ffc3960979fa5
  on-chain hash: 0xdd8447fe536203474d8226ee31cfa90c1e677d414346aa86b575f47ed2907f72
```
