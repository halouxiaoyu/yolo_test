import numpy as np
from scipy import stats

def compute_confidence_interval(data, confidence=0.95):
    a = np.array(data)
    n = len(a)
    mean = np.mean(a)
    sem = stats.sem(a)
    h = sem * stats.t.ppf((1+confidence)/2., n-1)
    return mean, mean-h, mean+h

def compare_groups(data_dict):
    groups = list(data_dict.values())
    f_stat, p_val = stats.f_oneway(*groups)
    return f_stat, p_val

def summarize_metrics(df):
    summary = {}
    for col in ['precision','recall']:
        mean, lower, upper = compute_confidence_interval(df[col])
        summary[col] = {'mean':mean,'95%_CI':(lower,upper)}
    return summary