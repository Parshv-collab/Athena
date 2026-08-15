from config.config import (
    MONGODB_URI,
    DATABASE_NAME
)

from pymongo import MongoClient


class Database:

    def __init__(self):

        self.uri = MONGODB_URI
        self.db_name = DATABASE_NAME

    def connect(self):
        from pymongo.server_api import ServerApi

        self.client = MongoClient(
            self.uri,
            server_api=ServerApi("1")
        )

        self.client.admin.command("ping")
        self.db = self.client[self.db_name]

        print("Connected to MongoDB")
        return self
        