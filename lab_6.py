# -------------------------------
# Weight-Height Analysis Project
# -------------------------------

# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from docx import Document

# -------------------------------
# 1. Load and Inspect Data
# -------------------------------
df = pd.read_csv("weight-height.csv")
print("First 5 rows:\n", df.head())
print("\nDataset Info:")
print(df.info())
print("\nSummary Statistics:\n", df.describe())

# -------------------------------
# 2. Data Cleaning
# -------------------------------
# Check for missing values
print("\nMissing Values:\n", df.isnull().sum())

# Drop duplicates (if any)
df = df.drop_duplicates()

# Convert column names to standard format (if needed)
df.columns = [col.strip().capitalize() for col in df.columns]

# -------------------------------
# 3. Exploratory Data Analysis
# -------------------------------

# Basic statistics
mean_height = df['Height'].mean()
mean_weight = df['Weight'].mean()
corr = df['Height'].corr(df['Weight'])

print(f"\nMean Height: {mean_height:.2f}")
print(f"Mean Weight: {mean_weight:.2f}")
print(f"Correlation (Height vs Weight): {corr:.2f}")

# Histogram of Height and Weight
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.histplot(df['Height'], kde=True, color='skyblue')
plt.title("Height Distribution")

plt.subplot(1, 2, 2)
sns.histplot(df['Weight'], kde=True, color='orange')
plt.title("Weight Distribution")

plt.tight_layout()
plt.savefig("height_weight_histograms.png")
plt.show()

# Scatter Plot with Regression Line
plt.figure(figsize=(7, 5))
sns.regplot(x='Height', y='Weight', data=df, scatter_kws={
            'alpha': 0.5}, line_kws={'color': 'red'})
plt.title("Height vs Weight with Regression Line")
plt.savefig("height_weight_regression.png")
plt.show()

# -------------------------------
# 4. Machine Learning Model
# -------------------------------

X = df[['Height']]
y = df['Weight']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Build Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Model Evaluation
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\nModel Performance:")
print(f"R² Score: {r2:.3f}")
print(f"RMSE: {rmse:.3f}")

# -------------------------------
# 5. Generate Report (.docx)
# -------------------------------
doc = Document()
doc.add_heading("Weight-Height Data Analysis Report", 0)

doc.add_heading("1. Dataset Overview", level=1)
doc.add_paragraph(f"Total Records: {len(df)}")
doc.add_paragraph(f"Columns: {', '.join(df.columns)}")

doc.add_heading("2. Statistical Summary", level=1)
doc.add_paragraph(f"Mean Height: {mean_height:.2f}")
doc.add_paragraph(f"Mean Weight: {mean_weight:.2f}")
doc.add_paragraph(f"Correlation (Height vs Weight): {corr:.2f}")

doc.add_heading("3. Model Performance", level=1)
doc.add_paragraph(f"R² Score: {r2:.3f}")
doc.add_paragraph(f"Root Mean Squared Error: {rmse:.3f}")

doc.add_heading("4. Visualizations", level=1)
doc.add_paragraph(
    "The following plots show the distribution of Height and Weight, and their relationship:")
doc.add_picture("height_weight_histograms.png", width=None)
doc.add_picture("height_weight_regression.png", width=None)

doc.add_heading("5. Conclusion", level=1)
doc.add_paragraph(
    "This analysis shows a strong positive correlation between Height and Weight. "
    "The linear regression model effectively predicts Weight from Height with good accuracy."
)

doc.save("Weight_Height_Report.docx")
print("\n✅ Report generated successfully: 'Weight_Height_Report.docx'")
