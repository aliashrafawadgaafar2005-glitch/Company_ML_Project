import numpy as np
from sklearn.linear_model import LogisticRegression

# Training data
X = np.array([
    [25, 200],
    [30, 300],
    [45, 800],
    [50, 900],
    [23, 150],
    [40, 700]
])

# 0 = Customer stays
# 1 = Customer leaves
y = np.array([0, 0, 1, 1, 0, 1])

# Create model
model = LogisticRegression()

# Train model
model.fit(X, y)

print("Model trained successfully!")

print("Model accuracy:", model.score(X, y))
print("Model training version 2")