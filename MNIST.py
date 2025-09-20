# =========================
# Handwritten Digit Recognition (Digits Dataset)
# =========================
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# -------------------------
# 1) Load dataset
# -------------------------
digits = datasets.load_digits()

X = digits.images.reshape(len(digits.images), -1)  # flatten images (8x8 -> 64 features)
y = digits.target

# -------------------------
# 2) Train-test split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------
# 3) Models
# -------------------------
models = {
    "KNN": KNeighborsClassifier(n_neighbors=3),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

# -------------------------
# 4) Train & Evaluate
# -------------------------
print("\n=== Model Accuracies ===")
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"{name:15s} -> Accuracy: {acc:.4f}")


# -------------------------
# 5) Visualization of predictions (random samples with true labels)
# -------------------------
import numpy as np

fig, axes = plt.subplots(1, 6, figsize=(12, 4))

# pick 6 random indices
random_indices = np.random.choice(len(X_test), size=6, replace=False)

for ax, idx in zip(axes, random_indices):
    ax.imshow(X_test[idx].reshape(8, 8), cmap="gray")
    pred = models["Random Forest"].predict([X_test[idx]])[0]
    true = y_test[idx]
    ax.set_title(f"T:{true}, P:{pred}")  # T = True, P = Predicted
    ax.axis("off")

plt.show()
