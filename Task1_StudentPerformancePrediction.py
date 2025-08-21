import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import Pipeline

df = pd.read_csv("StudentPerformanceFactors.csv")

categorical_columns_with_missing = ['Parental_Education_Level', 'Distance_from_Home', 'Teacher_Quality']
for column in categorical_columns_with_missing:
    mode_value = df[column].mode()[0]
    df[column] = df[column].fillna(mode_value)

mapping = {
    'Low': 0, 'Medium': 1, 'High': 2,
    'No': 0, 'Yes': 1,
    'Public': 0, 'Private': 1,
    'Negative': -1, 'Neutral': 0, 'Positive': 1,
    'High School': 0, 'College': 1, 'Postgraduate': 2,
    'Male': 1, 'Female': 0,
    'Near': 0, 'Moderate': 1, 'Far': 2
}

columns_to_map = [
    'Parental_Involvement', 'Learning_Disabilities', 'Access_to_Resources',
    'Extracurricular_Activities', 'Motivation_Level', 'Internet_Access',
    'Family_Income', 'Teacher_Quality', 'School_Type', 'Peer_Influence',
    'Parental_Education_Level', 'Distance_from_Home', 'Gender'
]

for col in columns_to_map:
    mode_val = mapping[df[col].mode()[0]]
    df[col] = df[col].map(mapping).fillna(mode_val).astype('int')


z = np.abs((df - df.mean()) / df.std())
threshold = 3
df = df[(z < threshold).all(axis=1)]

# Split data
x = df.drop(columns=["Exam_Score"])
y = df["Exam_Score"]
y_binned = pd.cut(y, bins=5, labels=False)
splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

for train_index, test_index in splitter.split(x, y_binned):
    x_train, x_test = x.iloc[train_index], x.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]

model_pipeline = Pipeline([
    ('scaler', MinMaxScaler()),
    ('reg', LinearRegression())
])

model_pipeline.fit(x_train,y_train)
y_pred = model_pipeline.predict(x_test)
test_score = r2_score(y_test,y_pred)
print(f"Test R²: {test_score}")