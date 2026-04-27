import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

# step 1: Dataset
# Load the dataset

data = {
     "study_hours": [1,2,3,4,5,6,7,8,9,10,
                    2,3,4,5,6,7,8,9,1,10],

    "attendance": [2,3,4,5,5,6,7,8,9,10,
                   3,4,5,6,7,8,9,10,1,9],

    "result": [
        0,0,0,0,1,1,1,1,1,1,
        0,0,0,1,1,1,1,1,0,1
    ]
}

df = pd.DataFrame(data)

# step 2: Data Preprocessing
# Separate features and target variable

X = df[["study_hours", "attendance"]]
y = df["result"]

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# step 3: Model Building
# Create an instance of the MLPClassifier
model = MLPClassifier(hidden_layer_sizes=(5,), max_iter=1000, random_state=42)
# Train the model
model.fit(X_train, y_train)
# step 4: Model Evaluation
# Make predictions on the test set
y_pred = model.predict(X_test)
# Evaluate the model
print("Classification Report:")
print(classification_report(y_test, y_pred))
print("Accuracy Score:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
# -----------------------------------
# Step 6: Predict New Student
# -----------------------------------

new_student = [[8, 8]]

prediction = model.predict(new_student)

print("Prediction:", "Pass" if prediction[0] == 1 else "Fail")

# -----------------------------------
# Step 7: Scatter Chart
# -----------------------------------

pass_data = df[df["result"] == 1]
fail_data = df[df["result"] == 0]

plt.scatter(
    pass_data["study_hours"],
    pass_data["attendance"],
    label="Pass"
)

plt.scatter(
    fail_data["study_hours"],
    fail_data["attendance"],
    label="Fail"
)

plt.xlabel("Study Hours")
plt.ylabel("Attendance")
plt.title("Student Result Prediction")
plt.legend()
plt.show()

# -----------------------------------
# Step 8: Confusion Matrix Heatmap
# -----------------------------------

cm = confusion_matrix(y_test, y_pred)

plt.imshow(cm)
plt.title("Confusion Matrix")
plt.colorbar()

plt.xticks([0,1], ["Fail","Pass"])
plt.yticks([0,1], ["Fail","Pass"])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i,j], ha="center", va="center")

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()
