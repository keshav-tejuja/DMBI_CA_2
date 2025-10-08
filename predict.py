import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.cluster import KMeans
import os

# --- Load dataset ---
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# --- Data cleaning ---
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'].fillna(df['TotalCharges'].mean(), inplace=True)

# Drop customerID (not useful for prediction)
df.drop('customerID', axis=1, inplace=True)

# --- Encode categorical variables ---
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = LabelEncoder().fit_transform(df[col])

# --- Split data ---
X = df.drop('Churn', axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Feature scaling ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- Decision Tree Classifier ---
model = DecisionTreeClassifier(criterion='entropy', random_state=42, max_depth=5)
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)

# --- Evaluation ---
accuracy = accuracy_score(y_test, y_pred)
print(f"✅ Model Accuracy: {accuracy:.2f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# --- Confusion Matrix ---
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')

os.makedirs("images", exist_ok=True)
plt.savefig("images/confusion_matrix.png")
plt.close()

# --- Visualize Decision Tree ---
plt.figure(figsize=(15,8))
plot_tree(model, filled=True, feature_names=X.columns, class_names=['No Churn', 'Churn'])
plt.title("Decision Tree Visualization")
plt.savefig("images/decision_tree.png")
plt.close()

# --- K-Means Clustering ---
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X)

df['Cluster'] = clusters

plt.figure(figsize=(7,5))
sns.scatterplot(x=df['tenure'], y=df['MonthlyCharges'], hue=df['Cluster'], palette='Set2')
plt.title('Customer Clusters (Based on Tenure & Monthly Charges)')
plt.savefig("images/customer_clusters.png")
plt.close()

print("\n✅ Confusion Matrix, Decision Tree, and Cluster Plot saved in 'images' folder successfully!")
