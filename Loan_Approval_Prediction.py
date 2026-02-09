
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input


data = {
    'Age': [25, 35, 45, 23, 52, 40, 28, 50, 30, 42],
    'Income': [30000, 60000, 80000, 25000, 90000, 70000, 40000, 85000, 50000, 75000],
    'Credit_Score': [650, 700, 720, 600, 750, 710, 680, 740, 690, 730],
    'Employment': [1, 1, 1, 0, 1, 1, 1, 1, 1, 1],
    'Loan_Status': [0, 1, 1, 0, 1, 1, 0, 1, 1, 1]
}

df = pd.DataFrame(data)
print("\nDataset:\n", df)


X = df.drop('Loan_Status', axis=1)
y = df['Loan_Status']


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=1
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


model = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(8, activation='relu'),
    Dense(4, activation='relu'),
    Dense(1, activation='sigmoid')
])


model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)


model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=2,
    verbose=1
)


loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print("\nModel Accuracy:", accuracy)


new_person = pd.DataFrame(
    [[30, 50000, 690, 1]],
    columns=X.columns
)

new_person_scaled = scaler.transform(new_person)

prediction = model.predict(new_person_scaled)

print("\nPrediction Probability:", prediction[0][0])


if prediction[0][0] > 0.5:
    print("Loan Approved ✅")
else:
    print("Loan Rejected ❌")
