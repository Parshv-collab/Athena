import os
import numpy as np


class Checkpoint:

    def __init__(
        self,
        folder="weights"
    ):

        self.folder = folder
        os.makedirs(folder, exist_ok=True)


    def save(
        self,
        name,
        weights
    ):

        path = os.path.join(
            self.folder,
            f"{name}.npy"
        )

        np.save(path, weights)


    def load(
        self,
        name
    ):

        path = os.path.join(
            self.folder,
            f"{name}.npy"
        )

        if not os.path.exists(path):
            return None

        return np.load(path)