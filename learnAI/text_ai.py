import torch
import torch.nn as nn
import torch.optim as optim

# 1. OUR TINY VOCABULARY
# We assign each word a unique number
vocab = {"good": 0, "great": 1, "awesome": 2, "bad": 3, "terrible": 4, "awful": 5}

def vectorize(sentence):
    # Create a list of zeros the size of our vocab
    vector = [0.0] * len(vocab)
    for word in sentence.split():
        if word in vocab:
            vector[vocab[word]] = 1.0 # Mark that this word exists in the sentence
    return torch.tensor([vector], dtype=torch.float32)

# 2. TRAINING DATA
# Sentences and their "labels" (1 = Happy, 0 = Sad)
data = [
    ("good great awesome", 1.0),
    ("bad terrible awful", 0.0),
    ("good awesome", 1.0),
    ("bad awful", 0.0)
]

# 3. THE MODEL (The "Brain")
# It takes 6 inputs (our vocab size) and gives 1 output (the sentiment)
model = nn.Sequential(
    nn.Linear(6, 4), # Hidden Layer
    nn.ReLU(),       # Activation function (helps learn complex patterns)
    nn.Linear(4,1),  # Output layer
    nn.Sigmoid()     # Squishes the result between 0 and 1
)

# 4. TRAINING
optimizer = optim.Adam(model.parameters(), lr=0.1)
criterion = nn.BCELoss() # "Binary Cross Entropy" - best for 0 or 1 choices

print("Training text AI...")
for epoch in range(100):
    for sentence, label in data:
        input_vector = vectorize(sentence)
        target = torch.tensor([[label]], dtype=torch.float32)

        output = model(input_vector)
        loss = criterion(output, target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

# 5. TEST IT    
test_sentence = "bad great"
with torch.no_grad():
    prediction = model(vectorize(test_sentence))
    sentiment = "Happy" if prediction.item() > 0.5 else "Sad"
    print(f"--- RESULT ---")
    print(f"Text: '{test_sentence}'")
    print(f"AI Score: {prediction.item():.4f} ({sentiment})")