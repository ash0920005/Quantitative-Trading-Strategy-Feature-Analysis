import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LassoCV, RidgeCV, LogisticRegression
from sklearn.metrics import r2_score
from scipy.stats import pearsonr

data = pd.read_csv('trainset.csv')

time = data.iloc[:,1]
x_raw = data.iloc[:, 2:16]
y = data.iloc[:, 16:18]

x_sma = x_raw.rolling(window=5).mean()

x_lag = x_raw.shift(1)

x_trend = pd.DataFrame({'time trend':np.arange(len(data))},index = data.index)

x_final = pd.concat([x_raw,x_sma,x_lag,x_trend],axis=1).bfill().ffill()

x_train,x_val,y_train,y_val = train_test_split(x_final,y,test_size=0.3,random_state=100)

scaler = StandardScaler()

x_train_scaled = scaler.fit_transform(x_train)
x_val_scaled = scaler.transform(x_val)

poly = PolynomialFeatures(degree=2,include_bias=False)

x_train_poly = poly.fit_transform(x_train_scaled)
x_val_poly = poly.transform(x_val_scaled)   

best_models = {}

for target in ['Y1','Y2']:
    print(f"{target}:processing")

    lasso = LassoCV(cv =5, max_iter = 10000).fit(x_train_poly, y_train[target])
    ridge = RidgeCV(cv = 5).fit(x_train_poly,y_train[target])

    l_pred = lasso.predict(x_val_poly)
    r_pred = ridge.predict(x_val_poly)

    l2,r2 = r2_score(y_val[target],l_pred), r2_score(y_val[target],r_pred)
    final_r2 = 0
    if l2>r2:
        best_models[target] = lasso
        print(f"selected lasso")
        final_r2 = l2
        final_pred =l_pred

    else:
        best_models[target] = ridge
        print("Selected ridge")
        final_r2 = r2
        final_pred = r_pred
    corr, _ = pearsonr(y_val[target],final_pred)

    print(f"Final R2 value:{final_r2}")
    print(f"Final correlation value:{corr}")

for target in ['Y1','Y2']:
    median = y_train[target].median()
    
    y_train_class = (y_train[target] > median).astype(int)
    y_val_class = (y_val[target] > median).astype(int)
    
    log_reg = LogisticRegression(max_iter = 10000)
    log_reg.fit(x_train_scaled,y_train_class)
    
    print(f"Logistic Trend Accuracy for {target}:{log_reg.score(x_val_scaled, y_val_class):.4f}")

test = pd.read_csv('test.csv')

t_raw = test.iloc[:,2:16]

t_sma =t_raw.rolling(window = 5).mean()

t_lag = t_raw.shift(1)

t_trend = pd.DataFrame({'time trend':np.arange(len(test))},index=test.index)

t_final = pd.concat([t_raw,t_sma,t_lag,t_trend],axis =1)

t_final = t_final.bfill().ffill()

t_scaled = scaler.transform(t_final)

t_poly = poly.transform(t_scaled)

submission = pd.DataFrame({
    'Y1': best_models['Y1'].predict(t_poly),
    'Y2': best_models['Y2'].predict(t_poly)
})
submission.to_csv('submission_sma.csv', index=False)