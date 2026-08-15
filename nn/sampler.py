import numpy as np


class Sampler:

    def sample(
        self,
        probabilities
    ):

        probabilities = (
            probabilities /
            np.sum(probabilities)
        )

        prediction = np.random.choice(
            len(probabilities),
            p=probabilities
        )

        return int(prediction)