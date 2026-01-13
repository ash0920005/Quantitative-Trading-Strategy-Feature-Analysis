import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LassoCV, RidgeCV, LogisticRegression
from sklearn.metrics import r2_score
from scipy.stats import pearsonr

data = pd.read_csv('trainset.csv')
x_raw = data.iloc[:, 2:16]
y = data.iloc[:, 16:18]

x_sma = x_raw.rolling(window=5).mean()
x_lag = x_raw.shift(1)
x_trend = pd.DataFrame({'time trend': np.arange(len(data))}, index=data.index)
x_final = pd.concat([x_raw, x_sma, x_lag, x_trend], axis=1).bfill().ffill()

x_train, x_val, y_train, y_val = train_test_split(x_final, y, test_size=0.3, random_state=100)

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_val_scaled = scaler.transform(x_val)

poly = PolynomialFeatures(degree=2, include_bias=False)
x_train_poly = poly.fit_transform(x_train_scaled)
x_val_poly = poly.transform(x_val_scaled)
best_models = {}


print("Y1: processing...")
l1 = LassoCV(cv=5, max_iter=10000).fit(x_train_poly, y_train['Y1'])
r1 = RidgeCV(cv=5).fit(x_train_poly, y_train['Y1'])

l1_val_pred = l1.predict(x_val_poly)
r1_val_pred = r1.predict(x_val_poly)
if r2_score(y_val['Y1'], l1_val_pred) > r2_score(y_val['Y1'], r1_val_pred):
    best_models['Y1'] = l1
    y1_train_pred = l1.predict(x_train_poly)
    y1_val_pred = l1_val_pred
    print("Y1 selected: Lasso")
else:
    best_models['Y1'] = r1
    y1_train_pred = r1.predict(x_train_poly)
    y1_val_pred = r1_val_pred
    print("Y1 selected: Ridge")

print("Y2: processing (using Y1 correlation)...")

x_train_poly_chained = np.column_stack((x_train_poly, y1_train_pred))
x_val_poly_chained = np.column_stack((x_val_poly, y1_val_pred))

l2 = LassoCV(cv=5, max_iter=10000).fit(x_train_poly_chained, y_train['Y2'])
r2 = RidgeCV(cv=5).fit(x_train_poly_chained, y_train['Y2'])

l2_val_pred = l2.predict(x_val_poly_chained)
r2_val_pred = r2.predict(x_val_poly_chained)

if r2_score(y_val['Y2'], l2_val_pred) > r2_score(y_val['Y2'], r2_val_pred):
    best_models['Y2'] = l2
    final_y2_pred = l2_val_pred
    print("Y2 selected: Lasso")
else:
    best_models['Y2'] = r2
    final_y2_pred = r2_val_pred
    print("Y2 selected: Ridge")

corr_y2, _ = pearsonr(y_val['Y2'], final_y2_pred)
print(f"Final Y2 R2: {r2_score(y_val['Y2'], final_y2_pred):.4f}")
print(f"Final Y2 Correlation: {corr_y2:.4f}")

for target in ['Y1', 'Y2']:
    median = y_train[target].median()
    y_train_class = (y_train[target] > median).astype(int)
    y_val_class = (y_val[target] > median).astype(int)
    log_reg = LogisticRegression(max_iter=10000).fit(x_train_scaled, y_train_class)
    print(f"Logistic Trend Accuracy for {target}: {log_reg.score(x_val_scaled, y_val_class):.4f}")

test = pd.read_csv('test.csv')
t_raw = test.iloc[:, 2:16]
t_sma = t_raw.rolling(window=5).mean()
t_lag = t_raw.shift(1)
t_trend = pd.DataFrame({'time trend': np.arange(len(test))}, index=test.index)
t_final = pd.concat([t_raw, t_sma, t_lag, t_trend], axis=1).bfill().ffill()

t_scaled = scaler.transform(t_final)
t_poly = poly.transform(t_scaled)

y1_test_pred = best_models['Y1'].predict(t_poly)

t_poly_chained = np.column_stack((t_poly, y1_test_pred))
y2_test_pred = best_models['Y2'].predict(t_poly_chained)

submission = pd.DataFrame({'Y1': y1_test_pred, 'Y2': y2_test_pred})
submission.to_csv('submissionchained.csv', index=False)
print("Submission saved as 'submission_chained.csv'")