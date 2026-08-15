from pymongo.collection import Collection


class Lexicon:

    RESERVED_TOKENS = [
        "<PAD>",
        "<UNK>",
        "<SOS>",
        "<EOS>",
        "<USER>",
        "<ASSISTANT>"
    ]

    def __init__(self, database):

        self.database = database

        self.collection: Collection = self.database.db["lexicon"]

        self.token_to_id = {}
        self.id_to_token = {}

        self.load()

    def load(self):

        self.token_to_id.clear()
        self.id_to_token.clear()

        for document in self.collection.find():

            token = document["token"]
            token_id = document["_id"]

            self.token_to_id[token] = token_id
            self.id_to_token[token_id] = token

        # First run
        if len(self.token_to_id) == 0:

            for idx, token in enumerate(self.RESERVED_TOKENS):

                self.collection.insert_one({

                    "_id": idx,
                    "token": token

                })

                self.token_to_id[token] = idx
                self.id_to_token[idx] = token

    def add_token(self, token):

        token = token.lower().strip()

        if token in self.token_to_id:
            return self.token_to_id[token]

        token_id = max(self.id_to_token.keys()) + 1

        self.collection.insert_one({

            "_id": token_id,
            "token": token

        })

        self.token_to_id[token] = token_id
        self.id_to_token[token_id] = token

        return token_id

    def encode(self, tokens):

        ids = []

        for token in tokens:
            ids.append(self.add_token(token))

        return ids

    def decode(self, ids):

        tokens = []

        for idx in ids:

            token = self.id_to_token.get(idx, "<UNK>")
            tokens.append(token)

        return tokens

    def get_id(self, token):

        return self.token_to_id.get(
            token.lower().strip(),
            self.token_to_id["<UNK>"]
        )

    def get_token(self, idx):

        return self.id_to_token.get(idx, "<UNK>")

    def size(self):

        return len(self.token_to_id)

    def clear(self):

        self.collection.delete_many({})

        self.token_to_id.clear()
        self.id_to_token.clear()

        for idx, token in enumerate(self.RESERVED_TOKENS):

            self.collection.insert_one({

                "_id": idx,
                "token": token

            })

            self.token_to_id[token] = idx
            self.id_to_token[idx] = token

    def reload(self):

        self.load()

    def vocab_size(self):

        if len(self.id_to_token) == 0:
            return 0

        return max(self.id_to_token.keys()) + 1