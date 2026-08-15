import numpy as np


class Dense:

    def __init__(
        self,
        input_size,
        output_size,
        seed=42
    ):

        rng = np.random.default_rng(seed)

        self.weights = (
            rng.standard_normal(
                (
                    input_size,
                    output_size
                )
            ).astype(np.float32)
            * 0.02
        )

        self.bias = np.zeros(
            output_size,
            dtype=np.float32
        )

        self.input = None

        self.grad_weights = None
        self.grad_bias = None


    def forward(
        self,
        x
    ):

        self.input = x

        return (
            x @ self.weights
            + self.bias
        )


    def backward(
        self,
        grad_output
    ):

        self.grad_weights = (
            self.input.T
            @ grad_output
        )

        self.grad_bias = np.sum(
            grad_output,
            axis=0
        )

        self.grad_weights = np.clip(
            self.grad_weights,
            -1.0,
            1.0
        )

        self.grad_bias = np.clip(
            self.grad_bias,
            -1.0,
            1.0
        )

        grad_input = (
            grad_output
            @ self.weights.T
        )

        return grad_input


    def save(
        self,
        checkpoint,
        name
    ):

        checkpoint.save(
            f"{name}_weights",
            self.weights
        )

        checkpoint.save(
            f"{name}_bias",
            self.bias
        )


    def load(
        self,
        checkpoint,
        name
    ):

        weights = checkpoint.load(
            f"{name}_weights"
        )

        bias = checkpoint.load(
            f"{name}_bias"
        )

        if weights is not None:
            self.weights = weights

        if bias is not None:
            self.bias = bias

    def resize_output(
        self,
        new_output_size
    ):

        old_output = self.weights.shape[1]

        if new_output_size <= old_output:
            return

        rng = np.random.default_rng()

        new_weights = (
            rng.standard_normal(
                (
                    self.weights.shape[0],
                    new_output_size - old_output
                )
            ).astype(np.float32)
            * 0.02
        )

        self.weights = np.hstack(
            [
                self.weights,
                new_weights
            ]
        )

        new_bias = np.zeros(
            new_output_size - old_output,
            dtype=np.float32
        )

        self.bias = np.concatenate(
            [
                self.bias,
                new_bias
            ]
        )