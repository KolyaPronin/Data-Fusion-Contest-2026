
import pandas as pd
import numpy as np
from catboost import CatBoostClassifier

folder = "/home/kolya/Загрузки/"

cols_train = ['event_id','customer_id','event_dttm','operaton_amt',
              'event_type_nm','channel_indicator_type','mcc_code',
              'device_system_version','compromised']

train_files = ["train_part_1.parquet", "train_part_2.parquet", "train_part_3.parquet"]

train_list = []
for f in train_files:
    print(f"Loading {f} ...")
    df = pd.read_parquet(folder + f, columns=cols_train)
    train_list.append(df)
train = pd.concat(train_list, ignore_index=True)
del train_list

labels = pd.read_parquet(folder + "train_labels.parquet")
train = train.merge(labels, on="event_id", how="left")

train['event_dttm'] = pd.to_datetime(train['event_dttm'])
train['hour'] = train['event_dttm'].dt.hour
train['dayofweek'] = train['event_dttm'].dt.dayofweek
train['log_amount'] = np.log1p(train['operaton_amt'])

cat_features = ['event_type_nm','channel_indicator_type','mcc_code','device_system_version','compromised']
numeric_features = ['hour','dayofweek','log_amount']
features = numeric_features + cat_features

for col in cat_features:
    train[col] = train[col].astype(str).fillna("missing")
for col in numeric_features:
    train[col] = train[col].fillna(0)

train = train.dropna(subset=['target'])

X = train[features]
y = train['target']

print(f"Train shape: {X.shape}")

model = CatBoostClassifier(
    iterations=200,
    depth=6,
    learning_rate=0.1,
    loss_function='Logloss',
    task_type='GPU',
    devices='0',
    verbose=100,
    class_weights=[1,10]
)

print("=== Training on GPU ===")
model.fit(X, y, cat_features=cat_features)
print("✅ Training finished")

del train, X, y


test_cols = ['event_id','customer_id','event_dttm','operaton_amt',
             'event_type_nm','channel_indicator_type','mcc_code',
             'device_system_version','compromised']

test = pd.read_parquet(folder + "test.parquet", columns=test_cols)

test['event_dttm'] = pd.to_datetime(test['event_dttm'])
test['hour'] = test['event_dttm'].dt.hour
test['dayofweek'] = test['event_dttm'].dt.dayofweek
test['log_amount'] = np.log1p(test['operaton_amt'])

for col in cat_features:
    test[col] = test[col].astype(str).fillna("missing")
for col in numeric_features:
    test[col] = test[col].fillna(0)


test_pred = model.predict_proba(test[features])[:,1]

submission = pd.DataFrame({
    "event_id": test["event_id"],
    "predict": test_pred
})

submission.to_csv(folder + "submit.csv", index=False)
print("✅ submit.csv готов в папке Загрузки")
