from storage.database import Database

from core.lexicon import Lexicon
from data.dataset import Dataset

from models.athena_model import AthenaModel

from nn.loss import CrossEntropyLoss
from nn.trainer import Trainer
from nn.optimizer import SGD


database = Database().connect()

lexicon = Lexicon(database)

dataset = Dataset(lexicon)

optimizer = SGD(
    learning_rate=0.01
)

model = AthenaModel(
    vocab_size=lexicon.size(),
    optimizer=optimizer
)

model.embedding.resize(
    lexicon.size()
)

model.load()

loss = CrossEntropyLoss()

trainer = Trainer(
    model=model,
    loss=loss
)

epochs = 20

print()
print("=" * 60)
print("Athena Conversation Trainer")
print("Type exit anytime")
print("=" * 60)
print()

while True:

    
    user_text = input(
        "User      : "
    ).strip()

    if user_text.lower() == "exit":
        break

    assistant_text = input(
        "Assistant : "
    ).strip()

    if assistant_text.lower() == "exit":
        break

    pairs = dataset.conversation_to_pairs(
        user_text,
        assistant_text
    )
    lexicon.reload()

    model.resize(
        lexicon.vocab_size()
    )

    print()

    print("Conversation Pairs")

    for input_ids, target_id in pairs:

        print(
            input_ids,
            "->",
            target_id,
            lexicon.get_token(target_id)
        )

    print()

    history = []

    for epoch in range(epochs):

        average_loss = trainer.train_pairs(
            pairs
        )

        history.append(
            average_loss
        )

        print(
            f"Epoch {epoch+1:02d}/{epochs}"
            f" | Loss : {average_loss:.6f}"
        )

    model.save()

    print()

    print("Loss History")

    print(history)

    print()

    print("Brain Saved")

    print("=" * 60)

model.save()

print()

print("Athena Shutdown")