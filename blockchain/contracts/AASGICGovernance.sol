// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/// @title AASGIC Governance
/// @notice Governance layer for the AASGIC ICD-10 classifier.
///  - A fixed set of members (Ayaan, Amna, Sabih) vote on proposals.
///  - A MODEL proposal activates a model version (identified by the SHA-256 of its weights).
///  - An OPERATOR proposal authorises or revokes an API service allowed to log predictions.
///  - Every prediction served by an operator is recorded as an audit event. Only hashes go
///    on-chain, never raw patient text.
contract AASGICGovernance {
    enum Kind { MODEL, OPERATOR }
    enum Status { PENDING, APPROVED, REJECTED }

    struct ModelVersion {
        bytes32 modelHash;     // SHA-256 of model weights
        bytes32 dataHash;      // SHA-256 of the training dataset
        uint16 accuracyBps;    // test accuracy in basis points (9590 = 95.90%)
        string uri;            // where to find the model / report (e.g. git commit, IPFS)
    }

    struct Proposal {
        Kind kind;
        Status status;
        address proposer;
        uint64 createdAt;
        uint8 approvals;
        uint8 rejections;
        ModelVersion model;    // used when kind == MODEL
        address operator;      // used when kind == OPERATOR
        bool operatorEnabled;  // used when kind == OPERATOR (true = authorise, false = revoke)
    }

    address[] public members;
    mapping(address => string) public memberName;
    mapping(address => bool) public isMember;
    uint8 public immutable quorum;

    Proposal[] private _proposals;
    mapping(uint256 => mapping(address => bool)) public hasVoted;

    mapping(address => bool) public isOperator;
    mapping(bytes32 => bool) public everApproved;   // model hashes that were approved at some point
    uint256 public activeProposalId;                // id of the proposal of the active model
    bool public hasActiveModel;
    uint256 public predictionCount;

    event ProposalCreated(uint256 indexed id, Kind kind, address indexed proposer);
    event Voted(uint256 indexed id, address indexed member, bool approve);
    event ProposalApproved(uint256 indexed id);
    event ProposalRejected(uint256 indexed id);
    event ModelActivated(uint256 indexed id, bytes32 indexed modelHash, uint16 accuracyBps);
    event OperatorUpdated(address indexed operator, bool enabled);
    event PredictionLogged(
        uint256 indexed predictionId,
        bytes32 indexed inputHash,
        bytes32 indexed modelHash,
        string icdCode,
        uint16 confidenceBps,
        address operator,
        uint64 timestamp
    );

    error NotMember();
    error NotOperator();
    error AlreadyVoted();
    error NotPending();
    error NoActiveModel();
    error BadProposal();
    error BadSetup();

    modifier onlyMember() {
        if (!isMember[msg.sender]) revert NotMember();
        _;
    }

    constructor(address[] memory memberAddrs, string[] memory names, uint8 quorum_) {
        if (memberAddrs.length == 0 || memberAddrs.length != names.length) revert BadSetup();
        if (quorum_ == 0 || quorum_ > memberAddrs.length) revert BadSetup();
        for (uint256 i = 0; i < memberAddrs.length; i++) {
            address m = memberAddrs[i];
            if (m == address(0) || isMember[m]) revert BadSetup();
            isMember[m] = true;
            memberName[m] = names[i];
            members.push(m);
        }
        quorum = quorum_;
    }

    // ------------------------------------------------------------------ proposals

    function proposeModel(bytes32 modelHash, bytes32 dataHash, uint16 accuracyBps, string calldata uri)
        external onlyMember returns (uint256 id)
    {
        if (modelHash == bytes32(0) || accuracyBps > 10000) revert BadProposal();
        Proposal storage p = _newProposal(Kind.MODEL);
        p.model = ModelVersion(modelHash, dataHash, accuracyBps, uri);
        return _proposals.length - 1;
    }

    function proposeOperator(address operator, bool enabled) external onlyMember returns (uint256 id) {
        if (operator == address(0)) revert BadProposal();
        Proposal storage p = _newProposal(Kind.OPERATOR);
        p.operator = operator;
        p.operatorEnabled = enabled;
        return _proposals.length - 1;
    }

    function vote(uint256 id, bool approve) external onlyMember {
        Proposal storage p = _get(id);
        if (p.status != Status.PENDING) revert NotPending();
        if (hasVoted[id][msg.sender]) revert AlreadyVoted();
        hasVoted[id][msg.sender] = true;

        if (approve) p.approvals++;
        else p.rejections++;
        emit Voted(id, msg.sender, approve);

        if (p.approvals >= quorum) {
            p.status = Status.APPROVED;
            emit ProposalApproved(id);
            _execute(id, p);
        } else if (p.rejections > members.length - quorum) {
            // quorum can no longer be reached
            p.status = Status.REJECTED;
            emit ProposalRejected(id);
        }
    }

    // ------------------------------------------------------------------ audit log

    function logPrediction(bytes32 inputHash, string calldata icdCode, uint16 confidenceBps)
        external returns (uint256 predictionId)
    {
        if (!isOperator[msg.sender]) revert NotOperator();
        if (!hasActiveModel) revert NoActiveModel();
        predictionId = predictionCount++;
        emit PredictionLogged(
            predictionId, inputHash, _proposals[activeProposalId].model.modelHash,
            icdCode, confidenceBps, msg.sender, uint64(block.timestamp)
        );
    }

    // ------------------------------------------------------------------ views

    function activeModel() external view returns (ModelVersion memory) {
        if (!hasActiveModel) revert NoActiveModel();
        return _proposals[activeProposalId].model;
    }

    function activeModelHash() external view returns (bytes32) {
        return hasActiveModel ? _proposals[activeProposalId].model.modelHash : bytes32(0);
    }

    function getProposal(uint256 id) external view returns (Proposal memory) {
        return _get(id);
    }

    function proposalCount() external view returns (uint256) {
        return _proposals.length;
    }

    function getMembers() external view returns (address[] memory) {
        return members;
    }

    // ------------------------------------------------------------------ internal

    function _newProposal(Kind kind) private returns (Proposal storage p) {
        p = _proposals.push();
        p.kind = kind;
        p.status = Status.PENDING;
        p.proposer = msg.sender;
        p.createdAt = uint64(block.timestamp);
        emit ProposalCreated(_proposals.length - 1, kind, msg.sender);
    }

    function _execute(uint256 id, Proposal storage p) private {
        if (p.kind == Kind.MODEL) {
            activeProposalId = id;
            hasActiveModel = true;
            everApproved[p.model.modelHash] = true;
            emit ModelActivated(id, p.model.modelHash, p.model.accuracyBps);
        } else {
            isOperator[p.operator] = p.operatorEnabled;
            emit OperatorUpdated(p.operator, p.operatorEnabled);
        }
    }

    function _get(uint256 id) private view returns (Proposal storage) {
        if (id >= _proposals.length) revert BadProposal();
        return _proposals[id];
    }
}
