import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix 
from sklearn.preprocessing import StandardScaler

# Load dataset
data = pd.read_excel(r"C:\Users\ryell\OneDrive\Desktop\Customer_Churn_Project\WA_Fn-UseC_-Telco-Customer-Churn.xlsx")

# Drop unnecessary column
data = data.drop("customerID", axis=1)

# Convert TotalCharges to numeric
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

# Fill missing values
data["TotalCharges"].fillna(data["TotalCharges"].mean(), inplace=True)

# Convert categorical to numeric
data = pd.get_dummies(data, drop_first=True)
print("\nChurn Distribution:")
print(data["Churn_Yes"].value_counts())

# Split data
X = data.drop("Churn_Yes", axis=1)
y = data["Churn_Yes"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# Build model
model = LogisticRegression(max_iter=2000, class_weight='balanced')

model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Results
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

print("\nProject Completed Successfully ✅")
