from datetime import datetime
from typing import Dict, List, Tuple, Any

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    AdaBoostClassifier, ExtraTreesClassifier
)
# Import various classification algorithms
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)
# Core scikit-learn imports for model selection and evaluation
from sklearn.model_selection import (
    train_test_split, cross_val_score, GridSearchCV,
    StratifiedKFold
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from binary_classifier.model_result import ModelResult


class ModelEvaluator:
    """
    Comprehensive model evaluation framework with advanced hyperparameter optimization.

    This class manages the evaluation of multiple machine learning models using
    sophisticated techniques including grid search for hyperparameter optimization,
    stratified cross-validation for robust performance estimation, and comprehensive
    metric calculation for thorough model comparison.

    The evaluation process follows these steps:
    1. Define comprehensive hyperparameter grids for each model
    2. Apply stratified train-test split to maintain class distribution
    3. Perform grid search with cross-validation for each model
    4. Calculate comprehensive performance metrics on test set
    5. Measure training and prediction times for efficiency analysis
    6. Rank models by performance for easy comparison

    Attributes:
        cv_folds (int): Number of cross-validation folds for model evaluation
        random_state (int): Random seed for reproducible results
        cv_strategy (StratifiedKFold): Cross-validation strategy maintaining class distribution
        results (List[ModelResult]): List of evaluation results for all models

    Example:
        evaluator = ModelEvaluator(cv_folds=5, random_state=42)
        results = evaluator.evaluate_all_models(X, y, test_size=0.2)
    """

    def __init__(self, cv_folds: int = 5, random_state: int = 42, optimization_metric: str = 'precision'):
        """
        Initialize the model evaluator with cross-validation and reproducibility settings.

        Args:
            cv_folds (int, optional): Number of cross-validation folds.
                Defaults to 5. Must be between 2 and 10 for meaningful results.
                Higher values provide more robust estimates but increase computation time.
            random_state (int, optional): Random seed for reproducible results.
                Defaults to 42. Ensures consistent results across runs for
                train-test splits and model initialization.
            optimization_metric (str): Primary metric for ranking models ('accuracy', 'f1', 'precision', 'recall', 'roc_auc')



        Raises:
            ValueError: If cv_folds is less than 2 or greater than 10
        """
        if cv_folds < 2 or cv_folds > 10:
            raise ValueError("cv_folds must be between 2 and 10")

        self.cv_folds = cv_folds
        self.random_state = random_state
        self.optimization_metric = optimization_metric.lower()
        self.cv_strategy = StratifiedKFold(
            n_splits=cv_folds,
            shuffle=True,
            random_state=random_state
        )
        self.results = []

        # Validate optimization metric
        valid_metrics = ['accuracy', 'f1', 'precision', 'recall', 'roc_auc']
        if self.optimization_metric not in valid_metrics:
            raise ValueError(f"optimization_metric must be one of {valid_metrics}")

    def get_models_and_params(self) -> Dict[str, Tuple[Any, Dict]]:
        """
        Define comprehensive set of models with extensive hyperparameter grids.

        This method configures a diverse collection of machine learning algorithms
        with carefully tuned hyperparameter search spaces. Each model includes
        parameters that significantly impact performance, balanced between
        computational efficiency and thorough exploration.

        The hyperparameter grids are designed based on:
        - Common best practices from machine learning literature
        - Computational feasibility for typical datasets
        - Coverage of key parameter ranges that affect model behavior
        - Balanced exploration vs exploitation trade-offs

        Returns:
            Dict[str, Tuple[Any, Dict]]: Dictionary mapping model names to tuples
                containing (model_instance, parameter_grid). Each model instance
                is initialized with appropriate default settings and random state
                for reproducibility.

        Models included:
            - Logistic Regression: Linear model with L1/L2 regularization options
            - Random Forest: Ensemble method with tree-based voting
            - Gradient Boosting: Sequential ensemble with adaptive learning
            - Support Vector Machine: Kernel-based classification with multiple kernels
            - K-Nearest Neighbors: Instance-based learning with distance metrics
            - Decision Tree: Single tree with various splitting criteria
            - AdaBoost: Adaptive boosting ensemble method
            - Extra Trees: Extremely randomized trees ensemble
            - Naive Bayes: Probabilistic classifier with Gaussian assumption
            - Linear Discriminant Analysis: Dimensionality reduction classifier

        Notes:
            - Parameter grids balance thoroughness with computational efficiency
            - All models use consistent random_state for reproducibility
            - Grid sizes are optimized for reasonable computation time
        """
        models_params = {
            'Logistic Regression': (
                LogisticRegression(random_state=self.random_state, max_iter=1000),
                {
                    'C': [0.01, 0.1, 1, 10, 100],  # Regularization strength
                    'penalty': ['l1', 'l2'],  # Regularization type
                    'solver': ['liblinear']  # Compatible with both penalties
                }
            ),
            'Random Forest': (
                RandomForestClassifier(random_state=self.random_state),
                {
                    'n_estimators': [50, 100, 200],  # Number of trees
                    'max_depth': [3, 5, 10, None],  # Tree depth control
                    'min_samples_split': [2, 5, 10],  # Split threshold
                    'min_samples_leaf': [1, 2, 4]  # Leaf size threshold
                }
            ),
            'Gradient Boosting': (
                GradientBoostingClassifier(random_state=self.random_state),
                {
                    'n_estimators': [50, 100, 200],  # Number of boosting stages
                    'learning_rate': [0.01, 0.1, 0.2],  # Step size shrinkage
                    'max_depth': [3, 5, 7],  # Individual tree depth
                    'subsample': [0.8, 0.9, 1.0]  # Fraction of samples per tree
                }
            ),
            'Support Vector Machine': (
                SVC(random_state=self.random_state, probability=True),
                {
                    'C': [0.1, 1, 10, 100],  # Regularization parameter
                    'kernel': ['linear', 'rbf', 'poly'],  # Kernel type
                    'gamma': ['scale', 'auto']  # Kernel coefficient
                }
            ),
            'K-Nearest Neighbors': (
                KNeighborsClassifier(),
                {
                    'n_neighbors': [3, 5, 7, 9, 11],  # Number of neighbors
                    'weights': ['uniform', 'distance'],  # Weight function
                    'metric': ['euclidean', 'manhattan', 'minkowski']  # Distance metrics
                }
            ),
            'Decision Tree': (
                DecisionTreeClassifier(random_state=self.random_state),
                {
                    'max_depth': [3, 5, 10, 15, None],  # Maximum tree depth
                    'min_samples_split': [2, 5, 10],  # Minimum samples to split
                    'min_samples_leaf': [1, 2, 4],  # Minimum samples in leaf
                    'criterion': ['gini', 'entropy']  # Split quality measure
                }
            ),
            'AdaBoost': (
                AdaBoostClassifier(random_state=self.random_state),
                {
                    'n_estimators': [50, 100, 200],  # Number of weak learners
                    'learning_rate': [0.01, 0.1, 1.0],  # Weight applied to each classifier
                    'algorithm': ['SAMME', 'SAMME.R']  # Boosting algorithm
                }
            ),
            'Extra Trees': (
                ExtraTreesClassifier(random_state=self.random_state),
                {
                    'n_estimators': [50, 100, 200],  # Number of trees
                    'max_depth': [3, 5, 10, None],  # Maximum tree depth
                    'min_samples_split': [2, 5, 10],  # Minimum samples to split
                    'min_samples_leaf': [1, 2, 4]  # Minimum samples in leaf
                }
            ),
            'Naive Bayes': (
                GaussianNB(),
                {
                    'var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6, 1e-5]  # Smoothing parameter
                }
            ),
            'Linear Discriminant Analysis': (
                LinearDiscriminantAnalysis(),
                {
                    'solver': ['svd', 'lsqr', 'eigen'],  # Algorithm for eigenvalue decomposition
                    'shrinkage': [None, 'auto', 0.1, 0.5, 0.9]  # Shrinkage parameter
                }
            )
        }

        return models_params

    def evaluate_model(self, name: str, model: Any, param_grid: Dict,
                       X_train: np.ndarray, X_test: np.ndarray,
                       y_train: np.ndarray, y_test: np.ndarray) -> ModelResult:
        """
        Perform comprehensive evaluation of a single model with hyperparameter optimization.

        This method conducts thorough evaluation of a machine learning model through:
        1. Grid search with cross-validation for optimal hyperparameters
        2. Model training with best parameters on full training set
        3. Comprehensive metric calculation on independent test set
        4. Performance timing for efficiency assessment
        5. Cross-validation score analysis for stability evaluation

        Args:
            name (str): Human-readable name for the model algorithm
            model (Any): Scikit-learn model instance to evaluate
            param_grid (Dict): Dictionary of hyperparameters and their search ranges
            X_train (np.ndarray): Training feature matrix with shape (n_train, n_features)
            X_test (np.ndarray): Test feature matrix with shape (n_test, n_features)
            y_train (np.ndarray): Training target vector with shape (n_train,)
            y_test (np.ndarray): Test target vector with shape (n_test,)

        Returns:
            ModelResult: Comprehensive evaluation results including:
                - Best hyperparameters from grid search
                - Cross-validation scores and statistics
                - Test set performance metrics (accuracy, precision, recall, F1, ROC-AUC)
                - Confusion matrix for detailed error analysis
                - Training and prediction timing information
                - Trained model instance for future predictions

        Raises:
            ValueError: If input arrays have incompatible shapes
            RuntimeError: If model training fails due to data issues

        Notes:
            - Grid search uses stratified cross-validation to maintain class distribution
            - All metrics are calculated on the held-out test set for unbiased evaluation
            - ROC-AUC calculation requires probability predictions (handled gracefully)
            - Timing measurements include both training and prediction phases
        """
        print(f"\nEvaluating {name}...")

        # Validate input shapes
        if X_train.shape[1] != X_test.shape[1]:
            raise ValueError("Training and test sets must have same number of features")
        if len(X_train) != len(y_train):
            raise ValueError("Training features and targets must have same length")
        if len(X_test) != len(y_test):
            raise ValueError("Test features and targets must have same length")

        # Start comprehensive timing measurement
        start_time = datetime.now()

        try:
            # Configure and execute grid search with cross-validation
            grid_search = GridSearchCV(
                estimator=model,
                param_grid=param_grid,
                cv=self.cv_strategy,
                scoring=self.optimization_metric,  # Primary optimization metric
                n_jobs=-1,  # Use all available CPU cores
                verbose=0,  # Suppress detailed output
                error_score='raise'  # Raise exceptions for debugging
            )

            # Fit grid search to find optimal hyperparameters
            grid_search.fit(X_train, y_train)
            training_time = (datetime.now() - start_time).total_seconds()

            # Extract best model and parameters
            best_model = grid_search.best_estimator_
            best_params = grid_search.best_params_
            best_cv_score = grid_search.best_score_

            print(f"   Best parameters found: {best_params}")
            print(f"   Best CV {self.optimization_metric} score: {best_cv_score:.4f}")

        except Exception as e:
            raise RuntimeError(f"Error during grid search for {name}: {str(e)}")

        # Perform cross-validation on best model for stability analysis
        try:
            cv_scores = cross_val_score(
                best_model, X_train, y_train,
                cv=self.cv_strategy,
                scoring='accuracy'
            )
            cv_mean = cv_scores.mean()
            cv_std = cv_scores.std()

            print(f"   Cross-validation: {cv_mean:.4f} (±{cv_std * 2:.4f})")

        except Exception as e:
            print(f"   Warning: Cross-validation failed for {name}: {str(e)}")
            cv_scores = np.array([best_cv_score])  # Fallback to grid search score

        # Make predictions on test set with timing
        pred_start = datetime.now()
        try:
            y_pred = best_model.predict(X_test)

            # Get prediction probabilities if available (for ROC-AUC)
            if hasattr(best_model, 'predict_proba'):
                y_pred_proba = best_model.predict_proba(X_test)[:, 1]
            elif hasattr(best_model, 'decision_function'):
                # For SVM and similar models
                decision_scores = best_model.decision_function(X_test)
                # Convert to probabilities using sigmoid function
                y_pred_proba = 1 / (1 + np.exp(-decision_scores))
            else:
                y_pred_proba = None

            prediction_time = (datetime.now() - pred_start).total_seconds()

        except Exception as e:
            raise RuntimeError(f"Error during prediction for {name}: {str(e)}")

        # Calculate comprehensive performance metrics
        try:
            test_accuracy = accuracy_score(y_test, y_pred)
            test_precision = precision_score(y_test, y_pred, average='binary', zero_division=0)
            test_recall = recall_score(y_test, y_pred, average='binary', zero_division=0)
            test_f1 = f1_score(y_test, y_pred, average='binary', zero_division=0)

            # Calculate ROC-AUC if probabilities are available
            if y_pred_proba is not None:
                test_roc_auc = roc_auc_score(y_test, y_pred_proba)
            else:
                test_roc_auc = 0.0
                print(f"   Warning: ROC-AUC not available for {name} (no probability predictions)")

            # Generate confusion matrix
            conf_matrix = confusion_matrix(y_test, y_pred)

        except Exception as e:
            raise RuntimeError(f"Error calculating metrics for {name}: {str(e)}")

        # Display comprehensive results
        print(f"   Test Accuracy: {test_accuracy:.4f}")
        print(f"   Test Precision: {test_precision:.4f}")
        print(f"   Test Recall: {test_recall:.4f}")
        print(f"   Test F1-Score: {test_f1:.4f}")
        if test_roc_auc > 0:
            print(f"   Test ROC-AUC: {test_roc_auc:.4f}")
        print(f"   Training Time: {training_time:.2f}s")
        print(f"   Prediction Time: {prediction_time:.4f}s")

        # Return comprehensive results
        return ModelResult(
            name=name,
            model=best_model,
            best_params=best_params,
            cv_scores=cv_scores,
            test_accuracy=test_accuracy,
            test_precision=test_precision,
            test_recall=test_recall,
            test_f1=test_f1,
            test_roc_auc=test_roc_auc,
            confusion_matrix=conf_matrix,
            training_time=training_time,
            prediction_time=prediction_time
        )

    def evaluate_all_models(self, X: np.ndarray, y: np.ndarray, test_size: float = 0.2) -> List[ModelResult]:
        """
        Evaluate all configured models and return comprehensive comparison results.

        This method orchestrates the complete model evaluation pipeline:
        1. Performs stratified train-test split to maintain class distribution
        2. Evaluates each model with comprehensive hyperparameter optimization
        3. Handles individual model failures gracefully without stopping evaluation
        4. Ranks all successful models by test accuracy for easy comparison
        5. Provides detailed progress reporting throughout the process

        Args:
            X (np.ndarray): Complete feature matrix with shape (n_samples, n_features)
            y (np.ndarray): Complete target vector with shape (n_samples,)
            test_size (float, optional): Fraction of data reserved for testing.
                Defaults to 0.2 (20% test, 80% train). Must be between 0.1 and 0.5
                for meaningful evaluation.

        Returns:
            List[ModelResult]: List of evaluation results sorted by test accuracy
                in descending order. Each result contains comprehensive metrics
                and the trained model instance for the best hyperparameters.

        Raises:
            ValueError: If test_size is not between 0.1 and 0.5
            ValueError: If input arrays have incompatible shapes or insufficient samples

        Notes:
            - Uses stratified sampling to maintain class distribution in splits
            - Individual model failures are logged but don't stop the evaluation
            - Results are automatically sorted by test accuracy for easy comparison
            - All models use the same train-test split for fair comparison
        """
        if not (0.1 <= test_size <= 0.5):
            raise ValueError("test_size must be between 0.1 and 0.5")

        if len(X) != len(y):
            raise ValueError("Feature matrix and target vector must have same length")

        if len(X) < 20:
            raise ValueError("Dataset too small for reliable evaluation (minimum 20 samples)")

        print("Starting comprehensive model evaluation...")
        print(f"Dataset size: {len(X)} samples, {X.shape[1]} features")
        print(f"Optimization metric: {self.optimization_metric}")

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state,
            stratify=y
        )

        print(f"Data split: {len(X_train)} training, {len(X_test)} test samples")

        # Get models and parameters
        models_params = self.get_models_and_params()

        # Evaluate each model
        results = []
        for name, (model, param_grid) in models_params.items():
            try:
                result = self.evaluate_model(
                    name, model, param_grid, X_train, X_test, y_train, y_test
                )
                results.append(result)
            except Exception as e:
                print(f"Error evaluating {name}: {str(e)}")
                continue

        # Sort by the specified optimization metric
        metric_mapping = {
            'accuracy': lambda x: x.test_accuracy,
            'precision': lambda x: x.test_precision,
            'recall': lambda x: x.test_recall,
            'f1': lambda x: x.test_f1,
            'roc_auc': lambda x: x.test_roc_auc
        }

        results.sort(key=metric_mapping[self.optimization_metric], reverse=True)

        print(f"\nEvaluation complete! {len(results)} models evaluated successfully.")
        print(f"Models ranked by {self.optimization_metric}")

        self.results = results
        return results
