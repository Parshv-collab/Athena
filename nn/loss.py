import numpy as np


class CrossEntropyLoss:

    def forward(
        self,
        predictions,
        target
    ):

        self.predictions = predictions
        self.target = target

        eps = 1e-12

        p = np.clip(
            predictions,
            eps,
            1.0
        )

        # last token prediction
        self.last_prediction = p[-1]

        loss = -np.log(
            self.last_prediction[target]
        )

        return loss


    def backward(self):

        grad = np.zeros_like(
            self.predictions
        )

        grad[-1] = self.last_prediction.copy()

        grad[-1][self.target] -= 1

        return grad