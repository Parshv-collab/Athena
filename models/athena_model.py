from nn.embedding import Embedding
from nn.dense import Dense
from nn.activation import ReLU
from nn.softmax import Softmax
from nn.checkpoint import Checkpoint
from nn.sampler import Sampler


class AthenaModel:

    def __init__(
        self,
        vocab_size,
        optimizer,
        embedding_size=128,
        hidden_size=64
    ):

        self.optimizer = optimizer

        self.checkpoint = Checkpoint()

        self.embedding = Embedding(
            vocab_size=vocab_size,
            embedding_size=embedding_size
        )

        self.dense1 = Dense(
            embedding_size,
            hidden_size
        )

        self.relu = ReLU()

        self.dense2 = Dense(
            hidden_size,
            vocab_size
        )

        self.softmax = Softmax()

        self.token_ids = None

        self.sampler = Sampler()


    def forward(
        self,
        token_ids
    ):

        self.token_ids = token_ids

        x = self.embedding.forward(
            token_ids
        )

        x = self.dense1.forward(
            x
        )

        x = self.relu.forward(
            x
        )

        logits = self.dense2.forward(
            x
        )

        probabilities = self.softmax.forward(
            logits
        )

        return probabilities


    def backward(
        self,
        gradient
    ):

        gradient = self.dense2.backward(
            gradient
        )

        gradient = self.relu.backward(
            gradient
        )

        gradient = self.dense1.backward(
            gradient
        )

        self.embedding.backward(
            self.token_ids,
            gradient,
            self.optimizer.learning_rate
        )

        self.optimizer.step(
            self
        )


    def save(self):

        self.checkpoint.save(
            "embedding",
            self.embedding.weights
        )

        self.dense1.save(
            self.checkpoint,
            "dense1"
        )

        self.dense2.save(
            self.checkpoint,
            "dense2"
        )


    def load(self):

        embedding = self.checkpoint.load(
            "embedding"
        )

        if embedding is not None:
            self.embedding.weights = embedding

        self.dense1.load(
            self.checkpoint,
            "dense1"
        )

        self.dense2.load(
            self.checkpoint,
            "dense2"
        )

        self.resize(
           self.embedding.vocabulary_size()
        )

    def predict_next(
        self,
        token_ids
    ):

        probabilities = self.forward(
            token_ids
        )

        last = probabilities[-1]

        predicted_id = self.sampler.sample(
            last
        )

        return predicted_id

    def generate(
        self,
        lexicon,
        tokenizer,
        sentence,
        max_tokens=20
    ):

        words = tokenizer.tokenize(
            sentence
        )

        for _ in range(max_tokens):

            ids = lexicon.encode(
                words
            )

            predicted = self.predict_next(
                ids
            )
    
            token = lexicon.get_token(
                predicted
            )

            # Stop if EOS
            if token == "<eos>":
                break

            words.append(
                token
            )

        return " ".join(words)

    def resize(
        self,
        vocab_size
    ):

        self.embedding.resize(
            vocab_size
        )

        self.dense2.resize_output(
            vocab_size
        )