import pandas as pd 
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LassoCV, RidgeCV, LogisticRegression
from sklearn.metrics import r2_score
from scipy.stats import pearsonr

# 1. LOAD DATA  
data = pd.read_csv('trainset.csv')


x = data.iloc[:, 2:16] 
y = data.iloc[:, 16:18] # Selecting Y1 and Y2 by index

print(f"Training on features: {list(x.columns)}")

# SPLIT AND SCALE
# Using a fixed random_state for reproducibility
x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.3, random_state=0)

scalar = StandardScaler()
x_train_scaled = scalar.fit_transform(x_train)
x_val_scaled = scalar.transform(x_val)

#Polynomial Regression
# Using degree 2 to capture trends without extreme overfitting
poly = PolynomialFeatures(degree=2, include_bias=False)
x_train_poly = poly.fit_transform(x_train_scaled)
x_val_poly = poly.transform(x_val_scaled)

result_models = {}

#REGRESSION (Ridge and Lasso)
for target in ['Y1', 'Y2']:
    print(f"\n--- Processing {target} ---")
    y_t = y_train[target]
    y_v = y_val[target]

    # Ridge with Cross-Validation
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 10), cv=5)
    ridge.fit(x_train_poly, y_t)
    y_pred_r = ridge.predict(x_val_poly)

    # Lasso with Cross-Validation
    lasso = LassoCV(cv=5, random_state=100, max_iter=10000)
    lasso.fit(x_train_poly, y_t)
    y_pred_l = lasso.predict(x_val_poly)

    # Evaluate
    r2_r = r2_score(y_v, y_pred_r)
    r2_l = r2_score(y_v, y_pred_l)
    
    # Select the best performing model for this specific target
    if r2_r > r2_l:
        best_model = ridge
        final_r2 = r2_r
        final_pred = y_pred_r
        print(f"scaled Ridge for {target}")
    else:
        best_model = lasso
        final_r2 = r2_l
        final_pred = y_pred_l
        print(f"scaled Lasso for {target}")

    corr, _ = pearsonr(y_v, final_pred)
    print(f"Best Test R2: {final_r2:.4f} | Correlation: {corr:.4f}")
    result_models[target] = best_model

#LOGISTIC REGRESSION (Trend Prediction)
for target in ['Y1', 'Y2']:
    median = y_train[target].median()
    y_train_class = (y_train[target] > median).astype(int)
    y_val_class = (y_val[target] > median).astype(int)

    log_reg = LogisticRegression(max_iter=1000)
    log_reg.fit(x_train_scaled, y_train_class)
    acc = log_reg.score(x_val_scaled, y_val_class)
    print(f"Logistic Regression Trend Accuracy for {target}: {acc:.4f}")

#TEST SET PREDICTION
test = pd.read_csv('test.csv')

# CRITICAL FIX: Slice the test set exactly like the training set
# Drop Col 0 (Sr No) and Col 1 (Time), take the next 14 columns
test_features = test.iloc[:, 2:16] 

# Ensure column names match to satisfy the scaler
test_features.columns = x.columns 

# Apply transformations
test_scaled = scalar.transform(test_features)
test_poly = poly.transform(test_scaled)

# Predict using the best models saved in result_models
y1_final_pred = result_models['Y1'].predict(test_poly)
y2_final_pred = result_models['Y2'].predict(test_poly)

# 7. SUBMISSION
submission = pd.DataFrame({'Y1': y1_final_pred, 'Y2': y2_final_pred})
submission.to_csv('submission.csv', index=False)
print("\nPredictions successfully saved to submission.csv")