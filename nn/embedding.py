import numpy as np

from nn.checkpoint import Checkpoint


class Embedding:

    def __init__(
        self,
        vocab_size,
        embedding_size=128,
        seed=42
    ):

        self.embedding_size = embedding_size

        rng = np.random.default_rng(seed)

        self.checkpoint = Checkpoint()

        saved = self.checkpoint.load("embedding")

        if saved is not None:

            self.weights = saved.astype(np.float32)

            self.resize(vocab_size)

        else:

            self.weights = (
                rng.standard_normal(
                    (
                        vocab_size,
                        embedding_size
                    )
                ).astype(np.float32)
                * 0.02
            )

        # PAD token always stays zero
        self.weights[0] = 0.0

    def forward(
        self,
        token_ids
    ):

        token_ids = np.asarray(
            token_ids,
            dtype=np.int32
        )

        return self.weights[token_ids]

    def resize(
        self,
        new_vocab_size
    ):

        old_vocab_size = self.weights.shape[0]

        if new_vocab_size <= old_vocab_size:
            return

        rng = np.random.default_rng()

        new_vectors = (
            rng.standard_normal(
                (
                    new_vocab_size - old_vocab_size,
                    self.embedding_size
                )
            ).astype(np.float32)
            * 0.02
        )

        self.weights = np.vstack(
            (
                self.weights,
                new_vectors
            )
        )

        self.weights[0] = 0.0

    def backward(
        self,
        token_ids,
        grad_output,
        learning_rate
    ):

        for index, token_id in enumerate(token_ids):

            if token_id == 0:
                continue

            self.weights[token_id] -= (
                learning_rate
                * grad_output[index]
            )

        return None

    def get_vector(
        self,
        token_id
    ):

        return self.weights[token_id]

    def vocabulary_size(self):

        return self.weights.shape[0]

    def save(self):

        self.checkpoint.save(
            "embedding",
            self.weights
        )

    def load(self):

        saved = self.checkpoint.load(
            "embedding"
        )

        if saved is not None:

            self.weights = saved.astype(
                np.float32
            )

            self.weights[0] = 0.0

    def __len__(self):

        return self.weights.shape[0]