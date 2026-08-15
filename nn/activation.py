import numpy as np


class ReLU:
    """Rectified Linear Unit activation.

    ReLU keeps positive values and maps negative values to zero.  The mask
    created during ``forward`` is reused by ``backward`` so gradients follow
    the exact same route as the forward pass.
    """

    def __init__(self):
        self.mask = None

    def forward(
        self,
        x
    ):

        self.mask = x > 0
        return np.maximum(0, x)


    def backward(
        self,
        grad_output
    ):

        if self.mask is None:
            raise RuntimeError("ReLU.backward() called before forward()")

        # The derivative is 1 where the input was positive, otherwise 0.
        return grad_output * self.mask
