import numpy as np
from evaluation.metrics import compute_eer

def evaluate_eer(scores: list, labels: list) -> tuple:
    """
    Computes the Equal Error Rate (EER) given a list of scores and ground truth labels.
    Scores should be higher for bonafide (label 1) and lower for spoof (label 0).
    
    Returns:
        eer: float between 0.0 and 1.0 (NOT percentage)
        threshold: float
    """
    scores = np.array(scores)
    labels = np.array(labels)
    
    bonafide_scores = scores[labels == 1]
    spoof_scores = scores[labels == 0]
    
    # compute_eer returns EER as percentage (e.g. 11.77)
    eer_pct, threshold = compute_eer(bonafide_scores, spoof_scores)
    
    # Convert to fraction so callers can do eer*100 consistently
    return eer_pct / 100.0, threshold

if __name__ == "__main__":
    # Dummy test
    dummy_scores = [0.9, 0.8, 0.1, 0.2]
    dummy_labels = [1, 1, 0, 0]
    eer, th = evaluate_eer(dummy_scores, dummy_labels)
    print(f"Dummy EER: {eer*100:.2f}%, Threshold: {th:.4f}")
