import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Lasso, LogisticRegression
from .research_spec_models import RegressionModel, ClassificationModel, PredictiveModellingModel
from sklearn.metrics import root_mean_squared_error, accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from scipy.stats import spearmanr



'''
-SHAP IS PENDING
-SPEARMEN COEFFICIENT FOR REGRESSION MODELS

-np.corrcoef(pred, y_test)[0,1] is okay, but you should also consider Spearman

-Linear Regression output:

1) RMSE
2) co-efficients of different features
3) Information Coefficient - measures strength of the linear relationship between actual output and predictions

-Lasso Regression output:

1) RMSE
2) co-efficients of different features
3) non-zero co-efficients : co-efficients of features that the model actually used (features that actually matter)
4) Information Coefficient - measures strength of the linear relationship between actual output and predictions

-Logistic Regression Output:

1)accuracy : Fraction of total predictions that the model got correct.
2)precision : Among all predicted positives, the proportion that were actually positive.
3)recall : Among all actual positives, the proportion that the model correctly identified.
4)proba : Model’s estimated probability that each observation belongs to the positive class.
5)roc-auc : Measures how well the model ranks positives above negatives across all classification thresholds.
6)positive scores : Fraction of observations in the test set where the actual outcome is positive (baseline rate).

-Random Forest Output:

1)accuracy : Fraction of total predictions that the model got correct.
2)precision : Among all predicted positives, the proportion that were actually positive.
3)recall : Among all actual positives, the proportion that the model correctly identified.
4)proba : Model’s estimated probability that each observation belongs to the positive class.
5)roc-auc : Measures how well the model ranks positives above negatives across all classification thresholds.
6)positive scores : Fraction of observations in the test set where the actual outcome is positive (baseline rate).
7)importance_dict : It is a mapping of each feature to how important it was in making predictions in the Random Forest model.
'''

class PredictiveModelling:

    def __init__(self, df):
        self.original = df

    #preparing df to work as input datt
        
        
    def prepare_data(self):
        df = self.original.copy()
        df = df.sort_values("timestamp")

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        imputer = SimpleImputer(strategy="median")
        df[numeric_cols] = imputer.fit_transform(df[numeric_cols])

        df["future_returns_1"] = df["returns"].shift(-1)
        df["direction_1"] = (df["returns"].shift(-1) > 0).astype(int)
        df = df.dropna()

        return df

    
    #Creating a helper function to scale the training data
    def scale_train_test(self, x_train, x_test):
        scaler = StandardScaler()

        x_train_scaled = pd.DataFrame(
            scaler.fit_transform(x_train),
            columns=x_train.columns,
            index=x_train.index
        )

        x_test_scaled = pd.DataFrame(
            scaler.transform(x_test),
            columns=x_test.columns,
            index=x_test.index
        )

        return x_train_scaled, x_test_scaled
    
    #Function to perform linear regression
    def perform_linear_regression(self):

        #preparing the data
        df = self.prepare_data()

        #dividing the dataset
        proportion = 0.6 #this is arbitrary - no mathematical logic
        split_idx = int(proportion * len(df))
        df_train = df.iloc[0:split_idx]
        df_test = df.iloc[split_idx : len(df)]
        x_train = df_train[[i for i in list(df_train.columns) if i not in ["future_returns_1", "direction_1", "timestamp"]]]
        x_test = df_test[[i for i in list(df_test.columns) if i not in ["future_returns_1", "direction_1", "timestamp"]]]
        x_train, x_test = self.scale_train_test(x_train, x_test)
        y_train = df_train["future_returns_1"]
        y_test = df_test["future_returns_1"]

        #Training the model
        model = LinearRegression()
        model.fit(x_train, y_train)
        pred = model.predict(x_test)

        #Testing and output
        rmse = root_mean_squared_error(y_test, pred)
        d = {}
        d['rmse'] = rmse
        d['coefficients'] = dict(zip(x_train.columns, model.coef_))
        #How well predictions aligns with actual output
        d['pearson_ic'] = np.corrcoef(pred, y_test)[0,1]
        d['spearman_ic'] = spearmanr(pred, y_test).correlation

        return d

    #Function to perform Lasso Regression
    def perform_lasso_regression(self):

        #preparing the data
        df = self.prepare_data()
        

        #dividing the dataset
        proportion = 0.6 #this is arbitrary - no mathematical logic
        split_idx = int(proportion * len(df))
        df_train = df.iloc[0:split_idx]
        df_test = df.iloc[split_idx : len(df)]
        x_train = df_train[[i for i in list(df_train.columns) if i not in ["future_returns_1", "direction_1", "timestamp"]]]
        x_test = df_test[[i for i in list(df_test.columns) if i not in ["future_returns_1", "direction_1", "timestamp"]]]
        x_train, x_test = self.scale_train_test(x_train, x_test)
        y_train = df_train["future_returns_1"]
        y_test = df_test["future_returns_1"]

        #Creating and testing the model
        model = Lasso()
        model.fit(x_train, y_train)
        pred = model.predict(x_test)

        #testing and output
        rmse = root_mean_squared_error(y_test, pred)
        d = {}
        d['rmse'] = rmse
        d['coefficients'] = dict(zip(x_train.columns, model.coef_))
        d["nonzero_coefficients"] = {k: v for k, v in d["coefficients"].items() if v != 0}
        #How well predictions aligns with actual output
        d['pearson_ic'] = np.corrcoef(pred, y_test)[0,1]
        d['spearman_ic'] = spearmanr(pred, y_test).correlation
        return d
    

    #Function to perform Logistic Regression
    def perform_logistic_regression(self):

        #preparing the data
        df = self.prepare_data()
        

        #dividing the dataset
        proportion = 0.6 #this is arbitrary - no mathematical logic
        split_idx = int(proportion * len(df))
        df_train = df.iloc[0:split_idx]
        df_test = df.iloc[split_idx : len(df)]
        x_train = df_train[[i for i in list(df_train.columns) if i not in ["future_returns_1", "direction_1", "timestamp"]]]
        x_test = df_test[[i for i in list(df_test.columns) if i not in ["future_returns_1", "direction_1", "timestamp"]]]
        x_train, x_test = self.scale_train_test(x_train, x_test)
        y_train = df_train["direction_1"]
        y_test = df_test["direction_1"]

        #model creation
        model = LogisticRegression()
        model.fit(x_train, y_train)
        pred = model.predict(x_test)

        #testing and output
        acc = accuracy_score(y_test, pred)
        prec = precision_score(y_test, pred, zero_division=0)
        rec = recall_score(y_test, pred, zero_division=0)
        proba = model.predict_proba(x_test)[:, 1]
        roc_auc = roc_auc_score(y_test, proba)
        positive_cases = y_test.mean()
        d = {"coefficients": dict(zip(x_train.columns, model.coef_[0])), "accuracy" : acc, "precision" : prec, "recall" : rec, "roc_auc" : roc_auc, "next_return_pos" : proba, "positive_cases" : positive_cases}
        return d
    
    #Function to use Random Forest Classifier
    def perform_random_forest(self):
        #preparing the data
        df = self.prepare_data()
    

        #dividing the dataset
        proportion = 0.6 #this is arbitrary - no mathematical logic
        split_idx = int(proportion * len(df))
        df_train = df.iloc[0:split_idx]
        df_test = df.iloc[split_idx : len(df)]
        x_train = df_train[[i for i in list(df_train.columns) if i not in ["future_returns_1", "direction_1", "timestamp"]]]
        x_test = df_test[[i for i in list(df_test.columns) if i not in ["future_returns_1", "direction_1", "timestamp"]]]
        y_train = df_train["direction_1"]
        y_test = df_test["direction_1"]

        #Creating the model
        model = RandomForestClassifier(n_estimators = 50) #50 is arbitrary - no mathematical logic
        model.fit(x_train, y_train)
        pred = model.predict(x_test)

        #Testing and output
        acc = accuracy_score(y_test, pred)
        prec = precision_score(y_test, pred, zero_division=0)
        rec = recall_score(y_test, pred, zero_division=0)
        proba = model.predict_proba(x_test)[:, 1]
        roc_auc = roc_auc_score(y_test, proba)
        positive_cases = y_test.mean()
        d = {"accuracy" : acc, "precision" : prec, "recall" : rec, "roc_auc" : roc_auc, "next_return_pos" : proba, "positive_cases" : positive_cases, "importance_dict" : dict(zip(x_train.columns, model.feature_importances_))}
        return d
    
    def run(self) -> PredictiveModellingModel:
        linear = self.perform_linear_regression()
        lasso = self.perform_lasso_regression()
        logistic = self.perform_logistic_regression()
        rf = self.perform_random_forest()

        return PredictiveModellingModel(
            linreg=RegressionModel(
                rmse=linear["rmse"],
                coefficients=linear["coefficients"],
                non_zero_coefficients=None,
                pearson_ic=linear["pearson_ic"],
                spearman_ic=linear["spearman_ic"],
            ),
            lassoreg=RegressionModel(
                rmse=lasso["rmse"],
                coefficients=lasso["coefficients"],
                non_zero_coefficients=lasso["nonzero_coefficients"],
                pearson_ic=lasso["pearson_ic"],
                spearman_ic=lasso["spearman_ic"],
            ),
            logreg=ClassificationModel(
                accuracy=logistic["accuracy"],
                precision=logistic["precision"],
                recall=logistic["recall"],
                proba=float(logistic["next_return_pos"].mean()),
                roc_auc=logistic["roc_auc"],
                positive_scores=float(logistic["positive_cases"]),
                importance_dict=None,
            ),
            randforest=ClassificationModel(
                accuracy=rf["accuracy"],
                precision=rf["precision"],
                recall=rf["recall"],
                proba=float(rf["next_return_pos"].mean()),
                roc_auc=rf["roc_auc"],
                positive_scores=float(rf["positive_cases"]),
                importance_dict=rf["importance_dict"],
            ),
        )



