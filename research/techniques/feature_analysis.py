
import pandas as pd
import numpy as np


'''
self.ps_coef - contains the pearson-spearman co-efficient for each column along with the future returns
It is a dictionary with the column name as key and the value is a dictionary with first key as pearson co-efficient and second key as spearman co-efficient

self.quantile_analysis_data - contains data related to quantile analysis. It is a dictionarty with first key as spread, the second key is a dictionary which contains the 
mean future returns of each bucket, and the last key is also a dictionary that contains the count of values in each bucket.

self.cross_cor_data - contains data related to cross correlation. Multiple lags for future returns are taken - the correlation between each of the columns and the particular future lag is calculated and stored. Keys are the different input columns. The values are dictionaries having key as the return lag and value as the
corresponding correlation coefficient.
'''


class FeatureAnalysis:
    def __init__(self, url : str):
        self.df = pd.read_csv(url)
        self.df['target_returns'] = self.df['returns'].shift(-1)
        self.ps_coef = {} #key = column name, value = dictionary with pearson and spearman as keys
        self.quantile_analysis_data = {}
        self.cross_corr_data = {}

    def find_pearson_spearman_coefficient(self):
        cols = list(self.df.columns)
        cols.remove("target_returns")
        for i in cols:
            p_coef = df[i].corr(df['target_returns'], method = "pearson")
            s_coef = df[i].corr(df['target_returns'], method = "spearman")
            self.ps_coef[i] = {"pearson" : p_coef, "spearman" : s_coef}
    
    def perform_quantile_analysis(self):
        cols = list(self.df.columns)
        cols.remove("target_returns")
        for i in cols:
            temp_df = df[[i, "target_returns"]]
            temp_df = temp_df.dropna()
            #number of buckets taken for analysis = 5
            labels = ['Q1', 'Q2', 'Q3', 'Q4', 'Q5']
            temp_df['quartile'] = pd.qcut(df[i], q=5, labels=labels)
            quantile_data = {}
            for i in labels:
                mean_fut_ret = temp_df[temp_df['quartile'] == i].mean()
                median_ret = temp_df[temp_df['quartile'] == i].median()
                count = temp_df[temp_df['quartile'] == i].count()
                self.quantile_analysis['mean_future_return'][i] = mean_fut_ret
                self.quantile_analysis['count'][i] = count
            self.quantile_analysis['spread'] = self.quantile_analysis['mean_future_return']['Q5'] - self.quantile_analysis['mean_future_return']['Q1']

    def calculate_cross_correlation(self):
        lags = [i for i in range(1, 6)]
        cols = [i for i in list(temp_df.columns) if i != "returns" and i != "target_returns"]
        for lag in lags:
            col_name = "future_return_lag_" + str(lag)
            temp_df = self.df
            temp_df[col_name] = temp_df['target_returns'].shift(lag)
            temp_df = temp_df.dropna()
            for i in cols:
                corr = temp_df[i].corr(temp_df[col_name])
                self.cross_corr_data[i][col_name] = corr
    
