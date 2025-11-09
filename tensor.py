import numpy as np
from typing import Tuple, Optional
class Tensor:
    def __init__(self, 
            shape:Tuple[int, ...],
            dtype:np.dtype=np.float32,
            name:str="",
            data:Optional[np.ndarray]=None):
        """
        Args:
        shape: Tensor dimensions (e.g., (1, 3, 224, 224) for images)
        dtype: Data type (e.g., np.float32, np.int32)
        name: human-readable identifier for debugging
        data: Actual numpy array (None for intermediate tensors)

        """

        self.shape = shape
        self.dtype = dtype
        self.name = name
        self._data = data

    @property
    def data(self) -> Optional[np.ndarray]:
        return self._data

    @data.setter
    def data(self,value:np.ndarray) -> None:
        """
         Set the data of the tensor with shape validation.
        """
        if value.shape != self.shape:
            raise ValueError(f"Shape mismatch: expected {self.shape}, got {value.shape}")
        self._data = value

    def __repr__(self) -> str:
        data_status = "with data" if self._data is not None else "without data"
        return f"Tensor(name='{self.name}', shape={self.shape}, dtype={self.dtype}, {data_status}"

    @property
    def ndim(self) -> int:
        """ Number of dimensions (rank) of the tensor. """
        return len(self.shape)

    @property
    def size(self) -> int:
        """ Total number of elements in the tensor. """
        return np.prod(self.shape)

if __name__ == "__main__":
    input_tensor = Tensor(shape=(1, 3, 224, 224), dtype=np.float32, name="image")
    print(f"\n1. Input tensor:\n   {input_tensor}")

    weight_data = np.random.randn(64, 3, 3, 3).astype(np.float32)  # 64 filters, 3x3 kernel
    weight_tensor = Tensor(
        shape=(64, 3, 3, 3),
        dtype=np.float32,
        name="conv1_weights",
        data=weight_data
    )
    print(f"\n2. Weight tensor:\n   {weight_tensor}")
    print(f"   Weight tensor size: {weight_tensor.size} elements")


    