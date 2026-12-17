import tempfile
import unittest
from pathlib import Path

import numpy as np

from compact_quantize import _pack, quantize

try:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
except ImportError:
    onnx = None
try:
    import onnxruntime as ort
except ImportError:
    ort = None


class TestCompactQuantize(unittest.TestCase):
    def test_affine_per_channel(self):
        w = np.array([[0, 0, 0], [-1, 0, 0.5], [23, 16, 40], [-0.06, -0.1, 0]], np.float32)
        q, scale, zero = _pack(w, 0)
        self.assertEqual(q.dtype, np.int8)
        self.assertTrue((scale > 0).all())
        restored = (q.astype(np.float32) - zero[:, None]) * scale[:, None]
        self.assertTrue(np.all(np.abs(restored - w) <= scale[:, None] * 0.501))
        np.testing.assert_array_equal(restored[w == 0], 0)
        with self.assertRaises(ValueError):
            _pack(np.array([[np.nan]], np.float32), 0)

    @unittest.skipIf(onnx is None, "ONNX unavailable")
    def test_weight_axes_and_signature(self):
        rand = np.random.default_rng(12)
        x = rand.normal(size=(1, 16)).astype(np.float32)
        w = rand.normal(size=(16, 12)).astype(np.float32)
        emb = rand.normal(size=(1, 3, 12)).astype(np.float32)
        nodes = [
            helper.make_node("Gemm", ["x", "gt"], ["a"], transB=1),
            helper.make_node("Gemm", ["x", "g"], ["b"]),
            helper.make_node("MatMul", ["x", "m"], ["c"]),
            helper.make_node("Transpose", ["mt"], ["tmp"], perm=[1, 0]),
            helper.make_node("MatMul", ["x", "tmp"], ["d"]),
            helper.make_node("Sum", ["a", "b", "c", "d"], ["sum"]),
            helper.make_node("Add", ["sum", "emb"], ["y"]),
        ]
        tensors = {"gt": w.T, "g": w, "m": w, "mt": w.T, "emb": emb}
        graph = helper.make_graph(
            nodes, "v8_test",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 16])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 12])],
            [numpy_helper.from_array(v, k) for k, v in tensors.items()],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "source.onnx", Path(tmp) / "dest.onnx"
            onnx.save(model, src)
            with self.assertRaises(ValueError):
                quantize(src, src)
            self.assertEqual(quantize(src, dst), dst)
            out = onnx.load(dst)
            axes = {n.output[0]: n.attribute[0].i for n in out.graph.node if n.op_type == "DequantizeLinear"}
            self.assertEqual(axes, {"gt": 0, "g": 1, "m": 1, "mt": 0, "emb": 1})
            self.assertEqual(out.graph.input, graph.input)
            self.assertEqual(out.graph.output, graph.output)
            if ort is not None:
                session = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
                actual = session.run(["y"], {"x": x})[0]
                np.testing.assert_allclose(actual, 4 * (x @ w) + emb, atol=0.2)


if __name__ == "__main__":
    unittest.main()
