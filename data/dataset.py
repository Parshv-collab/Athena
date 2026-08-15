from core.tokenizer import Tokenizer


class Dataset:

    def __init__(
        self,
        lexicon
    ):

        self.lexicon = lexicon
        self.tokenizer = Tokenizer()


    def sentence_to_pairs(
        self,
        sentence
    ):

        tokens = self.tokenizer.tokenize(
            sentence
        )

        tokens.append(
            "<EOS>"
        )

        ids = self.lexicon.encode(
            tokens
        )

        pairs = []

        for i in range(
            1,
            len(ids)
        ):

            input_ids = ids[:i]

            target_id = ids[i]

            pairs.append(
                (
                    input_ids,
                    target_id
                )
            )

        return pairs


    def conversation_to_pairs(
        self,
        user_text,
        assistant_text
    ):

        user_tokens = self.tokenizer.tokenize(
            user_text
        )

        assistant_tokens = self.tokenizer.tokenize(
            assistant_text
        )

        tokens = (
            ["<USER>"]
            + user_tokens
            + ["<ASSISTANT>"]
            + assistant_tokens
            + ["<EOS>"]
        )

        ids = self.lexicon.encode(
            tokens
        )

        pairs = []

        for i in range(
            1,
            len(ids)
        ):

            input_ids = ids[:i]

            target_id = ids[i]

            pairs.append(
                (
                    input_ids,
                    target_id
                )
            )

        return pairs