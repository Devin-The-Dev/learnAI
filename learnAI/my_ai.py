import torch
import torch.nn as nn
import torch.optim as optim

# 1. THE DATA: Teaching the AI that Y is always 2 times X
# [Input, Output]
X = torch.tensor([[1.0], [2.0], [3.0], [4.0]], dtype=torch.float32)
Y = torch.tensor([[2.0], [4.0], [6.0], [8.0]], dtype=torch.float32)

# 2. THE NEARON: A simple linear layer
model = nn.Linear(1,1)

# 3. How it learns
loss_function = nn.MSELoss() #Measures how far off the guess was
#optimizer = optim.SGD(model.parameters(), lr=0.01)
optimizer = optim.Adam(model.parameters(), lr=0.1) # The "teacher" that adjusts the math

# 4. THE TRAINING: Loop 500 times to "study" the pattern
print("AI is learning the pattern...")
for epoch in range(500):
    prediction = model(X)
    loss = loss_function(prediction, Y)

    optimizer.zero_grad()
    loss.backward() # Backpropagation: finding the error
    optimizer.step()# Updating the weights

# 5. THE TEST: Ask it a question it hasn't seen
test_input = torch.tensor([[10.0]])
result = model(test_input)

print(f"--- RESULT ---")
print(f"Input: 10")
print(f"AI Prediction: {result.item():.2f}") # Should be very close to 20.00