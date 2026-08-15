class Trainer:

    def __init__(
        self,
        model,
        loss,
        learning_rate=0.01
    ):

        self.model = model

        self.loss = loss

        self.learning_rate = learning_rate


    def train_step(
        self,
        input_ids,
        target_id
    ):

        probabilities = self.model.forward(
            input_ids
        )
        loss = self.loss.forward(
            probabilities,
            target_id
        )

        gradient = self.loss.backward()

        self.model.backward(
            gradient
        )

        return loss


    def train_sentence(
        self,
        dataset,
        sentence
    ):

        pairs = dataset.sentence_to_pairs(
            sentence
        )

        if len(pairs) == 0:
            return 0.0

        total_loss = 0.0

        for input_ids, target_id in pairs:

            total_loss += self.train_step(
                input_ids,
                target_id
            )

        return total_loss / len(pairs)

    def train_pairs(
        self,
        pairs
    ):

        if len(pairs) == 0:
            return 0.0

        total_loss = 0.0

        for input_ids, target_id in pairs:

            total_loss += self.train_step(
                input_ids,
                target_id
            )

        return total_loss / len(pairs)