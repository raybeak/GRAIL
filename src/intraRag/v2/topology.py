"""Deterministic strict binary tournament topology manifests."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any


SCHEMA_VERSION = "v2.0"


@dataclass(frozen=True)
class StrictBtNode:
    """A leaf or binary internal node in a strict tournament tree."""

    nodeId: str
    parentId: str | None
    children: tuple[str, ...]
    leafIds: tuple[str, ...]
    bye: bool
    pairKey: str | None


@dataclass(frozen=True)
class StrictBtManifest:
    """Content-addressed strict tournament topology."""

    schemaVersion: str
    rootId: str
    nodes: dict[str, StrictBtNode]
    leafOrder: tuple[str, ...]
    contentSha256: str


def _sha256Hex(payload: str) -> str:
    """Return the lowercase SHA-256 digest of a UTF-8 string."""

    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _canonicalPayload(
    schemaVersion: str,
    rootId: str,
    nodes: Mapping[str, StrictBtNode],
    leafOrder: Sequence[str],
) -> str:
    """Serialize every manifest field except contentSha256 canonically."""

    payload = {
        "schemaVersion": schemaVersion,
        "rootId": rootId,
        "nodes": {nodeId: asdict(node) for nodeId, node in nodes.items()},
        "leafOrder": list(leafOrder),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _isCanonicalId(value: object) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip()


def _internalNodeId(pairKey: str) -> str:
    return f"M_{_sha256Hex(pairKey)[:8]}"


def buildStrict2BodyBt(leafIds: Sequence[str]) -> StrictBtManifest:
    """Build and validate a deterministic strict tree for 2 to 8 leaves."""

    if isinstance(leafIds, (str, bytes)):
        raise ValueError("leafIds must be a sequence of leaf IDs")
    try:
        leaves = list(leafIds)
    except TypeError as exc:
        raise ValueError("leafIds must be a sequence of strings") from exc

    if not 2 <= len(leaves) <= 8:
        raise ValueError("leafIds must contain between 2 and 8 leaves")
    if any(not _isCanonicalId(leafId) for leafId in leaves):
        raise ValueError("leaf IDs must be non-empty stripped strings")
    if len(set(leaves)) != len(leaves):
        raise ValueError("leaf IDs must be unique")

    leafOrder = tuple(sorted(leaves))
    nodes: dict[str, StrictBtNode] = {
        leafId: StrictBtNode(
            nodeId=leafId,
            parentId=None,
            children=(),
            leafIds=(leafId,),
            bye=False,
            pairKey=None,
        )
        for leafId in leafOrder
    }

    level = list(leafOrder)
    pairKeys: set[str] = set()

    while len(level) > 1:
        nextLevel: list[str] = []
        pairIndex = 0

        while pairIndex < len(level) - 1:
            leftId, rightId = sorted((level[pairIndex], level[pairIndex + 1]))
            leftNode = nodes[leftId]
            rightNode = nodes[rightId]
            pairKey = f"{leftId}|{rightId}"

            if pairKey in pairKeys:
                raise ValueError(f"duplicate pairKey: {pairKey}")
            nodeId = _internalNodeId(pairKey)
            if nodeId in nodes:
                raise ValueError(f"node ID collision: {nodeId}")

            nodes[nodeId] = StrictBtNode(
                nodeId=nodeId,
                parentId=None,
                children=(leftId, rightId),
                leafIds=tuple(sorted(leftNode.leafIds + rightNode.leafIds)),
                bye=False,
                pairKey=pairKey,
            )
            nodes[leftId] = replace(leftNode, parentId=nodeId)
            nodes[rightId] = replace(rightNode, parentId=nodeId)
            pairKeys.add(pairKey)
            nextLevel.append(nodeId)
            pairIndex += 2

        if pairIndex < len(level):
            oddId = level[-1]
            nodes[oddId] = replace(nodes[oddId], bye=True)
            nextLevel.append(oddId)

        level = nextLevel

    rootId = level[0]
    contentSha256 = _sha256Hex(
        _canonicalPayload(SCHEMA_VERSION, rootId, nodes, leafOrder)
    )
    manifest = StrictBtManifest(
        schemaVersion=SCHEMA_VERSION,
        rootId=rootId,
        nodes=nodes,
        leafOrder=leafOrder,
        contentSha256=contentSha256,
    )
    validateStrictBtManifest(manifest)
    return manifest


def validateStrictBtManifest(manifest: StrictBtManifest) -> None:
    """Raise ValueError unless manifest is a valid strict v2.0 tree."""

    if not isinstance(manifest, StrictBtManifest):
        raise ValueError("manifest must be a StrictBtManifest")
    if manifest.schemaVersion != SCHEMA_VERSION:
        raise ValueError("unsupported schemaVersion")

    nodes = manifest.nodes
    if not isinstance(nodes, dict) or not nodes:
        raise ValueError("nodes must be a non-empty dictionary")
    if not isinstance(manifest.rootId, str) or manifest.rootId not in nodes:
        raise ValueError("rootId must identify a node")

    leafOrder = manifest.leafOrder
    if not isinstance(leafOrder, tuple) or not 2 <= len(leafOrder) <= 8:
        raise ValueError("leafOrder must contain between 2 and 8 leaves")
    if any(not _isCanonicalId(leafId) for leafId in leafOrder):
        raise ValueError("leafOrder entries must be non-empty stripped strings")
    if len(set(leafOrder)) != len(leafOrder):
        raise ValueError("leafOrder entries must be unique")
    if leafOrder != tuple(sorted(leafOrder)):
        raise ValueError("leafOrder must be sorted")
    if not isinstance(manifest.contentSha256, str):
        raise ValueError("contentSha256 must be a string")

    for nodeId, node in nodes.items():
        if not _isCanonicalId(nodeId) or not isinstance(node, StrictBtNode):
            raise ValueError("invalid node entry")
        if node.nodeId != nodeId:
            raise ValueError("node key and nodeId differ")
        if node.parentId is not None and not _isCanonicalId(node.parentId):
            raise ValueError(f"invalid parentId on node {nodeId}")
        if not isinstance(node.children, tuple) or any(
            not _isCanonicalId(childId) for childId in node.children
        ):
            raise ValueError(f"invalid children on node {nodeId}")
        if not isinstance(node.leafIds, tuple) or any(
            not _isCanonicalId(leafId) for leafId in node.leafIds
        ):
            raise ValueError(f"invalid leafIds on node {nodeId}")
        if not isinstance(node.bye, bool):
            raise ValueError(f"invalid bye flag on node {nodeId}")
        if node.pairKey is not None and not isinstance(node.pairKey, str):
            raise ValueError(f"invalid pairKey on node {nodeId}")

    pairKeys: set[str] = set()
    leafNodeIds: list[str] = []

    for nodeId, node in nodes.items():
        if not node.children:
            if node.pairKey is not None or node.leafIds != (nodeId,):
                raise ValueError(f"invalid leaf node {nodeId}")
            leafNodeIds.append(nodeId)
            continue

        if len(node.children) != 2:
            raise ValueError(f"internal node {nodeId} must have two children")
        if node.children[0] == node.children[1]:
            raise ValueError(f"internal node {nodeId} has duplicate children")
        if node.children != tuple(sorted(node.children)):
            raise ValueError(f"children of node {nodeId} are not canonical")
        if any(childId not in nodes for childId in node.children):
            raise ValueError(f"node {nodeId} references a missing child")

        expectedPairKey = f"{node.children[0]}|{node.children[1]}"
        if node.pairKey != expectedPairKey:
            raise ValueError(f"invalid pairKey on node {nodeId}")
        if node.pairKey in pairKeys:
            raise ValueError(f"duplicate pairKey: {node.pairKey}")
        pairKeys.add(node.pairKey)

        leftLeaves = nodes[node.children[0]].leafIds
        rightLeaves = nodes[node.children[1]].leafIds
        if node.leafIds != tuple(sorted(leftLeaves + rightLeaves)):
            raise ValueError(f"invalid leafIds on node {nodeId}")

    if tuple(sorted(leafNodeIds)) != leafOrder:
        raise ValueError("leaf nodes do not match leafOrder")
    if nodes[manifest.rootId].parentId is not None:
        raise ValueError("rootId must have no parent")

    visited: set[str] = set()
    active: set[str] = set()
    stack: list[tuple[str, bool]] = [(manifest.rootId, False)]

    while stack:
        nodeId, leaving = stack.pop()
        if leaving:
            active.remove(nodeId)
            visited.add(nodeId)
            continue
        if nodeId in active:
            raise ValueError("cycle detected")
        if nodeId in visited:
            raise ValueError("node has multiple parents")

        active.add(nodeId)
        stack.append((nodeId, True))
        for childId in reversed(nodes[nodeId].children):
            if nodes[childId].parentId != nodeId:
                raise ValueError(f"invalid parentId on node {childId}")
            if childId in active:
                raise ValueError("cycle detected")
            if childId in visited:
                raise ValueError("node has multiple parents")
            stack.append((childId, False))

    if visited != set(nodes):
        raise ValueError("not every node is reachable from rootId")

    expectedSha256 = _sha256Hex(
        _canonicalPayload(
            manifest.schemaVersion,
            manifest.rootId,
            nodes,
            leafOrder,
        )
    )
    if manifest.contentSha256 != expectedSha256:
        raise ValueError("contentSha256 does not match manifest contents")


def serializeBtManifest(manifest: StrictBtManifest) -> str:
    """Serialize a manifest as canonical sorted JSON."""

    payload = {
        "schemaVersion": manifest.schemaVersion,
        "rootId": manifest.rootId,
        "nodes": {
            nodeId: asdict(node) for nodeId, node in manifest.nodes.items()
        },
        "leafOrder": list(manifest.leafOrder),
        "contentSha256": manifest.contentSha256,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def deserializeBtManifest(raw: str) -> StrictBtManifest:
    """Deserialize JSON and validate the resulting manifest."""

    if not isinstance(raw, str):
        raise ValueError("raw manifest must be a JSON string")
    try:
        data: Any = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("raw manifest is not valid JSON") from exc

    manifestFields = {
        "schemaVersion",
        "rootId",
        "nodes",
        "leafOrder",
        "contentSha256",
    }
    if not isinstance(data, dict) or set(data) != manifestFields:
        raise ValueError("invalid manifest fields")

    rawNodes = data["nodes"]
    rawLeafOrder = data["leafOrder"]
    if not isinstance(rawNodes, dict) or not isinstance(rawLeafOrder, list):
        raise ValueError("invalid nodes or leafOrder")

    nodeFields = {
        "nodeId",
        "parentId",
        "children",
        "leafIds",
        "bye",
        "pairKey",
    }
    nodes: dict[str, StrictBtNode] = {}

    for nodeId, rawNode in rawNodes.items():
        if not isinstance(nodeId, str) or not isinstance(rawNode, dict):
            raise ValueError("invalid node entry")
        if set(rawNode) != nodeFields:
            raise ValueError("invalid node fields")
        if not isinstance(rawNode["children"], list) or not isinstance(
            rawNode["leafIds"], list
        ):
            raise ValueError("node children and leafIds must be arrays")

        nodes[nodeId] = StrictBtNode(
            nodeId=rawNode["nodeId"],
            parentId=rawNode["parentId"],
            children=tuple(rawNode["children"]),
            leafIds=tuple(rawNode["leafIds"]),
            bye=rawNode["bye"],
            pairKey=rawNode["pairKey"],
        )

    manifest = StrictBtManifest(
        schemaVersion=data["schemaVersion"],
        rootId=data["rootId"],
        nodes=nodes,
        leafOrder=tuple(rawLeafOrder),
        contentSha256=data["contentSha256"],
    )
    validateStrictBtManifest(manifest)
    return manifest