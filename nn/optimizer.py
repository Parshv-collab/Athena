import numpy as np

class SGD:

    def __init__(
        self,
        learning_rate=0.01
    ):

        self.learning_rate = learning_rate


    def step(
        self,
        model
    ):

        # Dense 1
        model.dense1.weights -= (
            self.learning_rate
            * model.dense1.grad_weights
        )

        model.dense1.bias -= (
            self.learning_rate
            * model.dense1.grad_bias
        )

        # Dense 2
        model.dense2.weights -= (
            self.learning_rate
            * model.dense2.grad_weights
        )

        model.dense2.bias -= (
            self.learning_rate
            * model.dense2.grad_bias
        )