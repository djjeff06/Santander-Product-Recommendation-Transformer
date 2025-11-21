import numpy as np

def apk(actual, predicted, k=7):
    """Compute Average Precision at K"""
    if len(predicted) > k:
        predicted = predicted[:k]

    score = 0.0
    num_hits = 0.0

    for i, p in enumerate(predicted):
        if p in actual and p not in predicted[:i]:
            num_hits += 1.0
            score += num_hits / (i + 1.0)
    
    return score / min(len(actual), k) if len(actual) > 0 else 0.0

def mapk(actual_list, predicted_list, k=7):
    return np.mean([apk(a, p, k) for a, p in zip(actual_list, predicted_list)])

def hrk(actual_list, predicted_list, k=7):
    """Hit Rate at K"""
    hits = 0
    for actual, predicted in zip(actual_list, predicted_list):
        if any(p in actual for p in predicted[:k]):
            hits += 1
    return hits / len(actual_list)