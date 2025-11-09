from tensor import Tensor
from typing import List, Dict, Any


class Operation:
    """
    Base class for all operations in MiniVINO.

    In real OpenVINO:
    - Operations are called "Ops" and inherit from ov::Op
    - Each op has type_info, attributes, and validation logic
    - Ops support shape inference, type propagation, and serialization

    We'll implement the core concepts.

    """

    def __init__(self, op_type: str, name: str = ""):

        self.op_type = op_type
        self.name = name if name else f"{op_type}_{id(self)}"

        self.inputs: List[Tensor] = []
        self.outputs: List[Tensor] = []

        self.attributes: Dict[str, Any] = {}

    def add_input(self, tensor: Tensor):
        self.inputs.append(tensor)

    def add_output(self, tensor: Tensor):
        self.outputs.append(tensor)

    def set_attribute(self, key: str, value: Any):
        self.attributes[key] = value

    def get_attribute(self, key: str, default: Any = None) -> Any:
        return self.attributes.get(key, default)

    def infer_output_shape(self):
        raise NotImplementedError(
            f"Output shape inference not implemented for {self.op_type}"
        )

    def validate(self):
        raise NotImplementedError(f"Validation not implemented for {self.op_type}")

    def execute(self) -> List[Tensor]:
        raise NotImplementedError(f"Execution not implemented for {self.op_type}")

    def __repr__(self) -> str:
        input_shapes = [t.shape for t in self.inputs]
        output_shapes = [t.shape for t in self.outputs]
        return (
            f"{self.op_type}(name='{self.name}', "
            f"inputs={input_shapes}, outputs={output_shapes})"
        )

class Conv2D(Operation):
    """
    2D Convolution operation.
    """
    def __init__(
        self,
        kernel_size: Tuple[int, int],
        stride: Tuple[int, int],
        padding: Tuple[int, int],
        dilation: Tuple[int, int],
        groups: int,
        name: str = "",
    ):
        super().__init__(name)
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

    def infer_output_shape(self):
        input_shape = self.inputs[0].shape
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        dilation = self.dilation
        groups = self.groups
