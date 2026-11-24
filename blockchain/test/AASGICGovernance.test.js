const { expect } = require("chai");
const { ethers } = require("hardhat");

const h = (s) => ethers.sha256(ethers.toUtf8Bytes(s));
const MODEL_A = h("model-a");
const MODEL_B = h("model-b");
const DATA = h("dataset");
const KIND = { MODEL: 0n, OPERATOR: 1n };
const STATUS = { PENDING: 0n, APPROVED: 1n, REJECTED: 2n };

describe("AASGICGovernance", function () {
  let gov, ayaan, amna, sabih, api, outsider;

  beforeEach(async function () {
    [ayaan, amna, sabih, api, outsider] = await ethers.getSigners();
    const F = await ethers.getContractFactory("AASGICGovernance");
    gov = await F.deploy([ayaan.address, amna.address, sabih.address], ["Ayaan", "Amna", "Sabih"], 2);
  });

  async function approveModel(hash = MODEL_A, acc = 9590) {
    const id = await gov.proposalCount();
    await gov.connect(ayaan).proposeModel(hash, DATA, acc, "git:abc123");
    await gov.connect(ayaan).vote(id, true);
    await gov.connect(amna).vote(id, true);
    return id;
  }

  async function authoriseOperator(addr) {
    const id = await gov.proposalCount();
    await gov.connect(sabih).proposeOperator(addr, true);
    await gov.connect(sabih).vote(id, true);
    await gov.connect(amna).vote(id, true);
    return id;
  }

  describe("setup", function () {
    it("registers the three members with names and a 2-of-3 quorum", async function () {
      expect(await gov.getMembers()).to.deep.equal([ayaan.address, amna.address, sabih.address]);
      expect(await gov.memberName(amna.address)).to.equal("Amna");
      expect(await gov.quorum()).to.equal(2);
      expect(await gov.activeModelHash()).to.equal(ethers.ZeroHash);
    });

    it("rejects invalid constructor arguments", async function () {
      const F = await ethers.getContractFactory("AASGICGovernance");
      await expect(F.deploy([ayaan.address], ["Ayaan"], 2)).to.be.revertedWithCustomError(F, "BadSetup");
      await expect(F.deploy([ayaan.address, ayaan.address], ["A", "B"], 1)).to.be.revertedWithCustomError(F, "BadSetup");
      await expect(F.deploy([ayaan.address], ["A", "B"], 1)).to.be.revertedWithCustomError(F, "BadSetup");
    });
  });

  describe("model proposals", function () {
    it("only members can propose and vote", async function () {
      await expect(gov.connect(outsider).proposeModel(MODEL_A, DATA, 9590, "x"))
        .to.be.revertedWithCustomError(gov, "NotMember");
      await gov.connect(ayaan).proposeModel(MODEL_A, DATA, 9590, "x");
      await expect(gov.connect(outsider).vote(0, true)).to.be.revertedWithCustomError(gov, "NotMember");
    });

    it("stays pending with one vote and activates at quorum", async function () {
      await expect(gov.connect(ayaan).proposeModel(MODEL_A, DATA, 9590, "git:abc123"))
        .to.emit(gov, "ProposalCreated").withArgs(0, KIND.MODEL, ayaan.address);
      await gov.connect(ayaan).vote(0, true);
      expect((await gov.getProposal(0)).status).to.equal(STATUS.PENDING);
      expect(await gov.hasActiveModel()).to.equal(false);

      await expect(gov.connect(amna).vote(0, true))
        .to.emit(gov, "ModelActivated").withArgs(0, MODEL_A, 9590);
      expect((await gov.getProposal(0)).status).to.equal(STATUS.APPROVED);
      expect(await gov.activeModelHash()).to.equal(MODEL_A);
      const m = await gov.activeModel();
      expect(m.dataHash).to.equal(DATA);
      expect(m.uri).to.equal("git:abc123");
      expect(await gov.everApproved(MODEL_A)).to.equal(true);
    });

    it("prevents double voting and voting on closed proposals", async function () {
      await gov.connect(ayaan).proposeModel(MODEL_A, DATA, 9590, "x");
      await gov.connect(ayaan).vote(0, true);
      await expect(gov.connect(ayaan).vote(0, true)).to.be.revertedWithCustomError(gov, "AlreadyVoted");
      await gov.connect(amna).vote(0, true);
      await expect(gov.connect(sabih).vote(0, true)).to.be.revertedWithCustomError(gov, "NotPending");
    });

    it("is rejected once quorum becomes impossible", async function () {
      await gov.connect(ayaan).proposeModel(MODEL_A, DATA, 9590, "x");
      await gov.connect(ayaan).vote(0, false);
      expect((await gov.getProposal(0)).status).to.equal(STATUS.PENDING);
      await expect(gov.connect(amna).vote(0, false)).to.emit(gov, "ProposalRejected").withArgs(0);
      expect((await gov.getProposal(0)).status).to.equal(STATUS.REJECTED);
      expect(await gov.hasActiveModel()).to.equal(false);
    });

    it("a newer approved model replaces the active one", async function () {
      await approveModel(MODEL_A, 9590);
      await approveModel(MODEL_B, 9710);
      expect(await gov.activeModelHash()).to.equal(MODEL_B);
      expect(await gov.everApproved(MODEL_A)).to.equal(true);
    });

    it("validates proposal fields and ids", async function () {
      await expect(gov.connect(ayaan).proposeModel(ethers.ZeroHash, DATA, 9590, "x"))
        .to.be.revertedWithCustomError(gov, "BadProposal");
      await expect(gov.connect(ayaan).proposeModel(MODEL_A, DATA, 10001, "x"))
        .to.be.revertedWithCustomError(gov, "BadProposal");
      await expect(gov.connect(ayaan).vote(99, true)).to.be.revertedWithCustomError(gov, "BadProposal");
    });
  });

  describe("operators and prediction audit log", function () {
    it("requires an approved operator and an active model", async function () {
      await expect(gov.connect(api).logPrediction(h("text"), "E11", 9000))
        .to.be.revertedWithCustomError(gov, "NotOperator");
      await authoriseOperator(api.address);
      expect(await gov.isOperator(api.address)).to.equal(true);
      await expect(gov.connect(api).logPrediction(h("text"), "E11", 9000))
        .to.be.revertedWithCustomError(gov, "NoActiveModel");
    });

    it("logs predictions tagged with the active model hash", async function () {
      await authoriseOperator(api.address);
      await approveModel(MODEL_A);
      await expect(gov.connect(api).logPrediction(h("diabetes text"), "E11", 9123))
        .to.emit(gov, "PredictionLogged")
        .withArgs(0, h("diabetes text"), MODEL_A, "E11", 9123, api.address, (t) => t > 0n);
      await gov.connect(api).logPrediction(h("other"), "C50", 8000);
      expect(await gov.predictionCount()).to.equal(2);
    });

    it("a revoked operator can no longer log", async function () {
      await authoriseOperator(api.address);
      await approveModel(MODEL_A);
      await gov.connect(ayaan).proposeOperator(api.address, false);
      const id = (await gov.proposalCount()) - 1n;
      await gov.connect(ayaan).vote(id, true);
      await expect(gov.connect(sabih).vote(id, true)).to.emit(gov, "OperatorUpdated").withArgs(api.address, false);
      await expect(gov.connect(api).logPrediction(h("t"), "E11", 1))
        .to.be.revertedWithCustomError(gov, "NotOperator");
    });

    it("members are not operators by default", async function () {
      await approveModel(MODEL_A);
      await expect(gov.connect(ayaan).logPrediction(h("t"), "E11", 1))
        .to.be.revertedWithCustomError(gov, "NotOperator");
    });
  });
});
