import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

np.random.seed(42)

# 4 inputs: time_to_breach_hours, exposed_households, critical_facilities, confidence
# Less time and more exposure means a higher risk score.
W = np.array([[-0.03], [0.0008], [0.15], [0.5]], dtype=np.float32)
B = np.array([1.0], dtype=np.float32)

X = helper.make_tensor_value_info("features", TensorProto.FLOAT, [None, 4])
Y = helper.make_tensor_value_info("risk_score", TensorProto.FLOAT, [None, 1])

nodes = [
    helper.make_node("MatMul", ["features", "W"], ["z"]),
    helper.make_node("Add", ["z", "B"], ["z2"]),
    helper.make_node("Sigmoid", ["z2"], ["risk_score"]),
]
graph = helper.make_graph(
    nodes,
    "apollo_dummy_risk",
    [X],
    [Y],
    initializer=[numpy_helper.from_array(W, "W"), numpy_helper.from_array(B, "B")],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = 8
onnx.checker.check_model(model)
onnx.save(model, "models/apollo_risk.onnx")
print("Saved models/apollo_risk.onnx")