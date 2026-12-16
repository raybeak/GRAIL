import importlib
import inspect
import pkgutil
import resource
import tracemalloc
import unittest
from unittest import mock

import numpy as np

import intraRag.v2 as _v2
from intraRag.v2.gravityAstar import (
    AstarSearchResult,
    AstarTraceStep,
    BranchGeometry,
    GravityAstarConfig,
    buildBranchGeometries,
    runGravityAstarSearch,
    scoreBranchGravity,
)


def _export(name):
    if hasattr(_v2, name):
        return getattr(_v2, name)
    for info in pkgutil.walk_packages(_v2.__path__, _v2.__name__ + "."):
        try:
            module = importlib.import_module(info.name)
        except Exception:
            continue
        if hasattr(module, name):
            return getattr(module, name)
    raise ImportError(name)


LeafVectorRecord = _export("LeafVectorRecord")
buildStrict2BodyBt = _export("buildStrict2BodyBt")
buildMidLandDotIndex = _export("buildMidLandDotIndex")
BranchSnapshotRef = _export("BranchSnapshotRef")
buildReadOnlyBridgeIndex = _export("buildReadOnlyBridgeIndex")


def _key(name):
    return name.replace("_", "").lower()


def _invoke(fn, values, variants=()):
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        signature = None
    if signature is not None:
        args, kwargs, possible = [], {}, True
        for param in signature.parameters.values():
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                continue
            key = _key(param.name)
            if key in values:
                value = values[key]
            elif param.default is not inspect.Parameter.empty:
                continue
            else:
                possible = False
                break
            if param.kind is param.POSITIONAL_ONLY:
                args.append(value)
            else:
                kwargs[param.name] = value
        if possible:
            return fn(*args, **kwargs)
    errors = []
    for args, kwargs in variants:
        try:
            return fn(*args, **kwargs)
        except (TypeError, ValueError, KeyError) as exc:
            errors.append(exc)
    raise TypeError(f"cannot call {fn}: {errors}")


def _field(obj, *names, default=None):
    for name in names:
        if isinstance(obj, dict) and name in obj:
            return obj[name]
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


def _make_record(leaf_id, vector, dim):
    del dim
    return LeafVectorRecord(
        leafId=leaf_id,
        sourceId=leaf_id,
        sourceSha256="0" * 64,
        vector=vector,
    )


def _node_ids(tree, index):
    found = []
    for source in (index, tree):
        nodes = _field(source, "nodes", "branchNodes", "branches")
        if isinstance(nodes, dict):
            found.extend(nodes.keys())
        elif isinstance(nodes, (list, tuple)):
            found.extend(_field(n, "nodeId", "branchId", "id") for n in nodes)
    for source in (tree, _field(tree, "root"),
                   _field(index, "root"), _field(index, "tree")):
        if source is None:
            continue
        stack = [source]
        while stack:
            node = stack.pop()
            node_id = _field(node, "nodeId", "branchId", "id")
            if node_id is not None:
                found.append(node_id)
            children = _field(node, "children", "childNodes", default=())
            if isinstance(children, dict):
                children = list(children.values())
            if isinstance(children, (list, tuple)):
                stack.extend(children)
    return list(dict.fromkeys(x for x in found if x is not None))


def _make_ref(node_id, leaf_ids, vector, tree, index, dim, snapshot_id):
    values = {
        "nodeid": node_id, "branchid": node_id, "id": node_id,
        "rootid": node_id, "snapshotid": snapshot_id,
        "leafids": tuple(leaf_ids), "memberleafids": tuple(leaf_ids),
        "docids": tuple(leaf_ids), "doccountn": len(leaf_ids),
        "doccount": len(leaf_ids), "count": len(leaf_ids),
        "vector": vector, "centroid": vector, "muc": vector,
        "mean": vector, "diagsigma": np.ones(dim, np.float32),
        "digest": "0" * 64, "sha256": "0" * 64,
        "checksum": "0" * 64, "uri": f"memory://{node_id}",
        "path": f"memory://{node_id}", "generation": 0,
        "version": 0, "dim": dim, "tree": tree, "index": index,
        "readonly": True,
    }
    variants = [((node_id, tuple(leaf_ids)), {}),
                ((node_id, snapshot_id, tuple(leaf_ids)), {}),
                ((node_id,), {})]
    return _invoke(BranchSnapshotRef, values, variants)


def _fixture(dim):
    rng = np.random.default_rng(20261123 + dim)
    raw = rng.normal(size=(4, dim)).astype(np.float32)
    raw[0] += np.float32(3.0)
    vectors = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    vectors = vectors.astype(np.float32)
    ids = [f"leaf{i}" for i in range(4)]
    records = [_make_record(i, vectors[n], dim) for n, i in enumerate(ids)]
    tree = buildStrict2BodyBt(ids)
    index = buildMidLandDotIndex(tree, records, expectedDim=dim)
    targetVecs = vectors[0:2].copy()
    targetVecs.flags.writeable = False
    targetRef = BranchSnapshotRef(
        branchId="target-base",
        snapshotSha256="1" * 64,
        itemIds=("dst0", "dst1"),
        vectors=targetVecs,
        buildCount=0,
    )
    bridge = buildReadOnlyBridgeIndex(index, targetRef, topK=1)
    geometries = buildBranchGeometries(index, bridge=bridge, minSigma=1e-2)
    return vectors, ids, records, tree, index, bridge, geometries


def _cosine_order(vectors, query):
    return np.argsort(-(vectors @ query), kind="stable")


class GravityAstarGateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.small = _fixture(16)
        cls.large = _fixture(4096)

    def _search(self, fixture, query, **cfg_kwargs):
        _, _, _, _, index, bridge, geometries = fixture
        return runGravityAstarSearch(
            query, index, geometries, bridge=bridge,
            cfg=GravityAstarConfig(**cfg_kwargs))

    def test_01_bounds_and_validation(self):
        fixture = self.small
        index = fixture[4]
        invalid_configs = [
            {"maxHops": 0}, {"maxHops": 4}, {"p": 0.0}, {"p": -1.0},
            {"eps": 0.0}, {"eps": -0.1}, {"cosThreshold": 1.5},
            {"coneRadius": 0.0}, {"coneRadius": -1.0},
        ]
        for kwargs in invalid_configs:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self._search(fixture, fixture[0][0], **kwargs)
        dim = fixture[0].shape[1]
        queries = [
            np.full(dim, 2.0, np.float32),
            np.ones(dim, np.float64) / np.sqrt(dim),
            np.full(dim, np.nan, np.float32),
        ]
        for query in queries:
            with self.subTest(dtype=query.dtype), self.assertRaises(ValueError):
                self._search(fixture, query)
        bad_sigmas = [np.zeros(dim, np.float32),
                      np.ones((dim, 1), np.float32)]
        bad_sigmas[0][1:] = 1.0
        for sigma in bad_sigmas:
            with self.subTest(shape=sigma.shape), self.assertRaises(ValueError):
                geometries = dict(fixture[6])
                node_id = next(iter(geometries))
                geometries[node_id] = BranchGeometry(
                    node_id, sigma, 2.0, 0.0)
                runGravityAstarSearch(fixture[0][0], index, geometries,
                                      bridge=fixture[5],
                                      cfg=GravityAstarConfig())

    def test_02_geometry_layout_and_no_covariance(self):
        vectors, _, _, _, index, bridge, _ = self.large
        with mock.patch("numpy.cov", side_effect=AssertionError("covariance used")), \
             mock.patch("numpy.corrcoef", side_effect=AssertionError("covariance used")):
            tracemalloc.start()
            before = tracemalloc.get_traced_memory()[0]
            geometries = buildBranchGeometries(
                index, bridge=bridge, minSigma=1e-2)
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        self.assertLess(current - before, 50_000_000)
        self.assertLess(peak - before, 50_000_000)
        self.assertTrue(geometries)
        for geometry in geometries.values():
            sigma = geometry.diagSigma
            self.assertEqual(sigma.dtype, np.float32)
            self.assertEqual(sigma.ndim, 1)
            self.assertEqual(sigma.shape, (4096,))
            self.assertFalse(sigma.flags.writeable)
            self.assertGreaterEqual(float(sigma.min()), float(np.float32(1e-2)))
            self.assertGreaterEqual(geometry.staticHubness, 0.0)
        self.assertEqual(
            scoreBranchGravity(vectors[0], vectors[0], len(vectors), 2.0, 0.05),
            scoreBranchGravity(vectors[0], vectors[0], len(vectors), 2.0, 0.05))
        for p, eps in ((0.0, 0.05), (-1.0, 0.05), (2.0, 0.0)):
            with self.assertRaises(ValueError):
                scoreBranchGravity(vectors[0], vectors[0], len(vectors), p, eps)

    def test_03_oracle_parity_and_determinism(self):
        for dim, fixture in ((16, self.small), (4096, self.large)):
            vectors, ids = fixture[0], fixture[1]
            query = vectors[0] * 0.75 + vectors[1] * 0.25
            query = (query / np.linalg.norm(query)).astype(np.float32)
            order = _cosine_order(vectors, query)
            for top_k in (1, 3):
                with self.subTest(dim=dim, topK=top_k):
                    first = self._search(fixture, query, topK=top_k)
                    second = self._search(fixture, query, topK=top_k)
                    self.assertIsInstance(first, AstarSearchResult)
                    self.assertEqual(first.selectedLeafIds,
                                     tuple(ids[i] for i in order[:top_k]))
                    self.assertEqual(first.selectedLeafIds,
                                     second.selectedLeafIds)
                    self.assertEqual(first.trace, second.trace)
                    for step in first.trace:
                        self.assertIsInstance(step, AstarTraceStep)
                        self.assertLessEqual(step.hop, 3)

    def test_04_pruning_memory_and_rss(self):
        fixture = self.large
        vectors, ids = fixture[0], fixture[1]
        query = vectors[0]
        tracemalloc.start()
        before = tracemalloc.get_traced_memory()[0]
        cone = self._search(fixture, query, cosThreshold=0.999, topK=4)
        ball = self._search(fixture, query, coneRadius=0.01, topK=4)
        target = ids[-1]

        def prune_target(node):
            node_id = node if isinstance(node, str) else _field(
                node, "nodeId", "branchId", "id")
            return node_id == target

        baseline = self._search(fixture, query, topK=4)
        pruned = runGravityAstarSearch(
            query, fixture[4], fixture[6], bridge=fixture[5],
            cfg=GravityAstarConfig(topK=4), nodePruneFn=prune_target)
        current, _ = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.assertGreater(cone.prunedCount, 0)
        self.assertGreater(ball.prunedCount, 0)
        self.assertIn(target, baseline.selectedLeafIds)
        self.assertNotIn(target, pruned.selectedLeafIds)
        self.assertGreater(pruned.prunedCount, 0)
        for result in (cone, ball, pruned):
            self.assertLessEqual(
                max((s.hop for s in result.trace), default=0), 3)
        self.assertLess(current - before, 50_000_000)
        rss = _peak_rss_bytes()
        self.assertGreater(rss, 0)
        self.assertLess(rss, 250_000_000)


def _peak_rss_bytes():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


if __name__ == "__main__":
    unittest.main()
