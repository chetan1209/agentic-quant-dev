from pydantic import BaseModel
from typing import Annotated, Literal, Optional
import pandas as pd

#Structured output for Feature Analysis research

class FeatureAnalysisModel(BaseModel):
    '''
    1. ps_coef_data:
        -key = column name
        -value = a dictionary that contains pearson spearman coefficient with returns column
    
    2. quantile_analysis_data:
        -key = column name
        -value = a dictionary that contains the following:
            1. mean future return - mean return of that column for all quantiles
            2. median future return = median future return of that column for all quantiles
            3. count = no. of elements of each label in that column
            4. spread = difference between Q1 and Q5
    
    3. cross_corr_data:
        -key = column name
        -value = a dictionary with key = other column name, value = corresponding co-efficient value
    '''
    ps_coef_data : dict
    quantile_analysis_data : dict
    cross_corr_data : dict


#Structured output for Regression

class RegressionModel(BaseModel):
    '''
    1. rmse - root mean squared error of the model
    2. coefficients - a dictionary with key as feature name and value as its coefficient in the model
    3. non_zero_coefficients - a dictionary with key as feature name and value as its coefficient in the model 
    only for features where coefficient value is non-zero.
    4. pearson_ic : pearson coefficient between predictions and actual outputs
    5. spearman_ic : spearman coefficient between predictions and actul outputs
    '''
    rmse : float
    coefficients : dict 
    non_zero_coefficients : Optional[dict]
    pearson_ic : float
    spearman_ic : float


#Structured output for classification model

class ClassificationModel(BaseModel):
    '''
    1. accuracy - accuracy score
    2. precision - precision score
    3. recall - recall score
    4. proba - Model’s estimated probability that each observation belongs to the positive class.
    5)roc_auc : Measures how well the model ranks positives above negatives across all classification thresholds.
    6)positive_scores : Fraction of observations in the test set where the actual outcome is positive (baseline rate).
    7)importance_dict : It is a mapping of each feature to how important it was in making predictions in the Random Forest model.
    '''
    accuracy : float
    precision : float
    recall : float
    proba : float
    roc_auc : float
    positive_scores : float
    importance_dict : Optional[dict]


#Structured output for Predictive Modelling

class PredictiveModellingModel(BaseModel):
    linreg : RegressionModel
    lassoreg : RegressionModel
    logreg : ClassificationModel
    randforest : ClassificationModel


#Structured output for microstructure analysis

class MicrostructureAnalysisModel(BaseModel):
    '''
    1. kyles_lambda : value of kyle's lambda
    2. intercept : y-intercept of regression model
    3. r_squared : score of regression model used to calculate kyle's lambda (useful to see how accurate the value is)
    4. n_obs : length of the final dataframe used to create the regression model
    '''
    kyles_lambda : float
    intercept : float
    score : float
    n_obs : int


#Structured output for Regime Analysis research

class RegimeAnalysisModel(BaseModel):
    '''
    1. realized_volatility:
        - realized_volatility_series : rolling realized volatility for each timestep
        - summary : dict containing mean, median, std, and selected quantiles (q10, q25, q75, q90)
        - regime_thresholds : dict with low_vol_upper and high_vol_lower thresholds for bucketing

    2. kmeans_result:
        - cluster_labels : integer cluster assignment for each observation
        - cluster_centroids : dict with key = cluster name, value = dict of feature means at centroid (original scale)
        - cluster_summary : dict with key = cluster name, value = dict of mean feature values and observation count
        - inertia : sum of squared distances to nearest centroid (fit quality statistic)
        - n_clusters : number of clusters used

    3. gmm_result:
        - component_labels : hard component assignment for each observation
        - component_probabilities : soft posterior probability of each observation belonging to each component
        - component_means : dict with key = component name, value = dict of feature means (original scale)
        - component_covariances : list of covariance matrices, one per component
        - component_summary : dict with key = component name, value = dict of mean feature values, count, and mixture weight
        - n_components : number of mixture components used
        - bic : Bayesian Information Criterion for model selection
        - aic : Akaike Information Criterion for model selection

    4. change_point_result:
        - signal_used : name of the column used as the change point signal
        - change_points : list of indices where structural breaks were detected
        - segment_labels : integer segment assignment for each observation
        - segment_summary : dict with key = segment name, value = dict of mean feature values and observation count
        - n_breakpoints : total number of structural breaks detected

    5. hmm_result:
        - state_sequence : Viterbi-decoded latent state for each observation
        - state_probabilities : posterior probability of each observation belonging to each state
        - transition_matrix : K x K matrix of state-to-state transition probabilities
        - state_summary : dict with key = state name, value = dict of mean feature values and observation count
        - n_states : number of hidden states used
    '''
    realized_volatility : dict
    kmeans_result : dict
    gmm_result : dict
    change_point_result : dict
    hmm_result : dict


#Structured output for Sentiment Analysis research

class SentimentAnalysisModel(BaseModel):
    '''
    1. article_level_sentiment:
        - list of dicts, one per article, each containing:
            - source : name of the data provider (e.g. finnhub)
            - publisher : publication name
            - symbol : target ticker
            - published_at : article timestamp as string
            - headline : article headline
            - summary : article summary/description
            - url : canonical article URL
            - relevance_score : rule-based score in [0, 1] indicating how directly the article relates to the target security
            - sentiment_score : VADER compound score in [-1, 1]; negative = bearish, positive = bullish
            - sentiment_label : bearish / neutral / bullish
            - event_weight : composite weight = source_weight * relevance_score * freshness_weight

    2. time_bucket_sentiment:
        - dict keyed by bucket timestamp string, each value is a dict containing:
            - bucket_timestamp : start of the time bucket
            - article_count : number of articles in this bucket
            - bullish_count : number of bullish articles
            - bearish_count : number of bearish articles
            - neutral_count : number of neutral articles
            - mean_sentiment : unweighted mean of sentiment scores in the bucket
            - weighted_sentiment : event-weight-weighted mean sentiment in the bucket
            - sentiment_momentum : change in weighted_sentiment vs the previous bucket
            - mean_relevance : mean relevance score of articles in the bucket
            - mean_confidence : mean VADER confidence score of articles in the bucket

    3. summary_metrics:
        - total_articles_fetched : number of raw articles returned by the API
        - total_articles_after_filtering : number of articles remaining after deduplication and cleaning
        - number_of_buckets_with_news : number of time buckets that contain at least one article
        - average_sentiment : mean article-level sentiment score across all articles
        - average_weighted_sentiment : mean weighted_sentiment across buckets that had news
        - average_articles_per_bucket : mean article count per bucket that had news
        - most_active_publishers : list of up to 5 publishers with the highest article counts
        - article_count_by_publisher : dict mapping publisher name to article count
    '''
    article_level_sentiment : list
    time_bucket_sentiment : dict
    summary_metrics : dict


