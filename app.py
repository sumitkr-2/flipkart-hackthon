import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from catboost import CatBoostRegressor

# =========================
# LOAD DATA
# =========================

train = pd.read_csv('dataset/train.csv')
test = pd.read_csv('dataset/test.csv')
sample = pd.read_csv('dataset/sample_submission.csv')

print("Train Shape :", train.shape)
print("Test Shape :", test.shape)

# =========================
# FEATURE ENGINEERING
# =========================

def process_features(df):

    # Convert timestamp to string
    df['timestamp'] = df['timestamp'].astype(str)

    # Extract hour and minute
    df['hour'] = df['timestamp'].apply(lambda x: int(x.split(':')[0]))
    df['minute'] = df['timestamp'].apply(lambda x: int(x.split(':')[1]))

    # Weekend feature
    df['is_weekend'] = df['day'].isin(
        ['Saturday', 'Sunday']
    ).astype(int)

    # Temperature interaction
    df['temp_hour_interaction'] = (
        df['Temperature'] * df['hour']
    )

    return df

train = process_features(train)
test = process_features(test)

# =========================
# HANDLE MISSING VALUES
# =========================

categorical_cols = [
    'RoadType',
    'LargeVehicles',
    'Landmarks',
    'Weather',
    'day'
]

numerical_cols = [
    'Temperature',
    'temp_hour_interaction'
]

# Fill categorical missing values
for col in categorical_cols:

    train[col] = train[col].fillna(
        train[col].mode()[0]
    )

    test[col] = test[col].fillna(
        train[col].mode()[0]
    )

# Fill numerical missing values
for col in numerical_cols:

    train[col] = train[col].fillna(
        train[col].median()
    )

    test[col] = test[col].fillna(
        train[col].median()
    )

# =========================
# DROP UNNECESSARY COLUMNS
# =========================

# Optional:
# Keeping timestamp may hurt performance
train.drop('timestamp', axis=1, inplace=True)
test.drop('timestamp', axis=1, inplace=True)

# =========================
# SPLIT FEATURES & TARGET
# =========================

X = train.drop(['demand'], axis=1)
y = train['demand']

# =========================
# CATEGORICAL FEATURES
# =========================

cat_features = [
    'geohash',
    'day',
    'RoadType',
    'LargeVehicles',
    'Landmarks',
    'Weather'
]

# =========================
# TRAIN VALIDATION SPLIT
# =========================

X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# CATBOOST MODEL
# =========================

model = CatBoostRegressor(
    iterations=4000,
    learning_rate=0.03,
    depth=10,
    loss_function='RMSE',
    eval_metric='R2',
    random_seed=42,
    verbose=200
)

# =========================
# TRAIN MODEL
# =========================

model.fit(
    X_train,
    y_train,
    cat_features=cat_features,
    eval_set=(X_valid, y_valid),
    use_best_model=True
)

# =========================
# VALIDATION SCORE
# =========================

pred_valid = model.predict(X_valid)

score = r2_score(y_valid, pred_valid)

print("\n=========================")
print("R2 Score :", score)
print("Competition Score :", max(0, 100 * score))
print("=========================\n")

# =========================
# TRAIN ON FULL DATA
# =========================

model.fit(
    X,
    y,
    cat_features=cat_features,
    verbose=200
)

# =========================
# TEST PREDICTION
# =========================

pred_test = model.predict(test)

# =========================
# CREATE SUBMISSION
# =========================

submission = pd.DataFrame({
    'Index': test['Index'],
    'demand': pred_test
})

submission.to_csv(
    'submission.csv',
    index=False
)

print("submission.csv created successfully!\n")

print(submission.head())