import re


class Tokenizer:

    def __init__(self):
        pass

    def tokenize(self, text: str) -> list[str]:
        """
        Converts text into clean tokens.
        """

        # lowercase
        text = text.lower()

        # keep only letters, numbers and spaces
        text = re.sub(r"[^a-z0-9 ]", " ", text)

        # split into words
        tokens = text.split()

        return tokens