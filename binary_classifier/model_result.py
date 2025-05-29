from dataclasses import dataclass
from typing import Dict, Any

import numpy as np


# Import various classification algorithms
# Core scikit-learn imports for model selection and evaluation


@dataclass
class ModelResult:
    """
    Data class to encapsulate comprehensive model evaluation results.

    This class stores all relevant metrics and information from model
    evaluation including performance metrics, timing information, and
    model-specific details. It serves as a standardized container for
    comparison across different models.

    Attributes:
        name (str): Human-readable name of the model algorithm
        model (Any): Trained scikit-learn model instance with best parameters
        best_params (Dict): Dictionary of best hyperparameters found via grid search
        cv_scores (np.ndarray): Array of cross-validation accuracy scores
        test_accuracy (float): Accuracy score on held-out test set
        test_precision (float): Precision score on test set (binary classification)
        test_recall (float): Recall score on test set (binary classification)
        test_f1 (float): F1-score on test set (harmonic mean of precision/recall)
        test_roc_auc (float): Area under ROC curve on test set
        confusion_matrix (np.ndarray): 2x2 confusion matrix for test predictions
        training_time (float): Time in seconds required for model training
        prediction_time (float): Time in seconds required for test set prediction

    Notes:
        - All performance metrics are calculated on the test set to provide
          unbiased evaluation of model generalization capability
        - Cross-validation scores provide insight into model stability
        - Timing metrics help assess computational efficiency trade-offs
    """
    name: str
    model: Any
    best_params: Dict
    cv_scores: np.ndarray
    test_accuracy: float
    test_precision: float
    test_recall: float
    test_f1: float
    test_roc_auc: float
    confusion_matrix: np.ndarray
    training_time: float
    prediction_time: float
