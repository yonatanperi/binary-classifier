#!/usr/bin/env python3
"""
Binary Classification Model Analyzer

A comprehensive toolkit for evaluating multiple machine learning models
on binary classification tasks using scikit-learn. This module provides
an end-to-end solution for data preprocessing, model evaluation, hyperparameter
optimization, cross-validation, and result analysis.

The system evaluates multiple classification algorithms using grid search
for hyperparameter optimization and provides comprehensive performance
analysis through numerical reports and visualizations.

Dependencies:
    - pandas: Data manipulation and analysis
    - numpy: Numerical computing
    - matplotlib: Plotting and visualization
    - seaborn: Statistical data visualization
    - scikit-learn: Machine learning algorithms and tools

Usage:
    from binary_classifier import BinaryClassificationPipeline

    pipeline = BinaryClassificationPipeline('data.csv', 'target_column')
    results = pipeline.run_complete_analysis()
    best_model = pipeline.get_best_model()
"""
import pickle
import warnings
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Tuple, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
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
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Configure environment for better output and visualization
warnings.filterwarnings('ignore')  # Suppress sklearn warnings for cleaner output
plt.style.use('seaborn-v0_8')  # Set consistent plotting style
sns.set_palette("husl")  # Use attractive color palette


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


class DataPreprocessor:
    """
    Comprehensive data preprocessing pipeline for binary classification tasks.

    This class handles all aspects of data preparation including loading CSV files,
    handling missing values, encoding categorical variables, feature scaling, and
    target variable processing. It maintains preprocessing state to ensure
    consistent transformations on new data.

    The preprocessing pipeline follows these steps:
    1. Load data from CSV file with error handling
    2. Separate features from target variable
    3. Handle missing values using median imputation
    4. Encode categorical features using label encoding
    5. Scale numerical features using StandardScaler
    6. Encode target variable if necessary

    Attributes:
        target_column (str): Name of the target column in the dataset
        scaler (StandardScaler): Fitted scaler for feature normalization
        label_encoder (LabelEncoder): Encoder for target variable if categorical
        feature_names (List[str]): List of feature column names after preprocessing

    Example:
        preprocessor = DataPreprocessor('target_col')
        X, y = preprocessor.load_and_preprocess('data.csv')
    """

    def __init__(self, target_column: str = 'label'):
        """
        Initialize the data preprocessor with target column specification.

        Args:
            target_column (str, optional): Name of the target column.
                Defaults to 'label'. This column will be separated from
                features and used as the prediction target.

        Raises:
            ValueError: If target_column is empty or None
        """
        if not target_column:
            raise ValueError("Target column name cannot be empty")

        self.target_column = target_column
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = None

    def load_and_preprocess(self, file_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load CSV file and apply comprehensive preprocessing pipeline.

        This method orchestrates the complete data preprocessing workflow:
        - Loads data from CSV with comprehensive error handling
        - Validates data structure and target column presence
        - Handles missing values through median imputation
        - Encodes categorical variables using label encoding
        - Applies feature scaling for numerical stability
        - Processes target variable encoding if necessary
        - Provides detailed logging of each preprocessing step

        Args:
            file_path (str): Path to the CSV file containing the dataset.
                File must be readable and contain the specified target column.

        Returns:
            Tuple[np.ndarray, np.ndarray]: A tuple containing:
                - X (np.ndarray): Preprocessed feature matrix with shape (n_samples, n_features)
                - y (np.ndarray): Processed target vector with shape (n_samples,)

        Raises:
            FileNotFoundError: If the specified CSV file cannot be found or read
            ValueError: If target column is missing from the dataset
            pandas.errors.EmptyDataError: If the CSV file is empty
            pandas.errors.ParserError: If the CSV file is malformed

        Notes:
            - Missing values in features are imputed with column medians
            - Categorical features are automatically detected and label-encoded
            - Feature scaling uses StandardScaler (zero mean, unit variance)
            - The method maintains state for consistent preprocessing of new data
        """
        print("Loading and preprocessing data...")

        # Load data with comprehensive error handling
        try:
            df = pd.read_csv(file_path)
            print(f"Data loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
        except FileNotFoundError:
            raise FileNotFoundError(f"Error: Could not find file at {file_path}")
        except pd.errors.EmptyDataError:
            raise ValueError("Error: The CSV file is empty")
        except pd.errors.ParserError as e:
            raise ValueError(f"Error parsing CSV file: {e}")
        except Exception as e:
            raise Exception(f"Unexpected error loading file: {e}")

        # Validate minimum data requirements
        if df.shape[0] < 10:
            raise ValueError("Error: Dataset too small (minimum 10 rows required)")

        # Display comprehensive dataset overview
        print(f"\nDataset Overview:")
        print(f"   Shape: {df.shape}")
        print(f"   Memory usage: {df.memory_usage(deep=True).sum() / 1024 ** 2:.2f} MB")
        print(f"   Missing values: {df.isnull().sum().sum()}")
        print(f"   Data types: {df.dtypes.value_counts().to_dict()}")

        # Validate target column presence
        if self.target_column not in df.columns:
            available_columns = ", ".join(df.columns.tolist())
            raise ValueError(
                f"Target column '{self.target_column}' not found in dataset. "
                f"Available columns: {available_columns}"
            )

        # Separate features and target with validation
        X = df.drop(columns=[self.target_column])
        y = df[self.target_column]

        # Store feature names for later reference
        self.feature_names = X.columns.tolist()
        print(f"   Features identified: {len(self.feature_names)}")

        # Handle categorical features with automatic detection and encoding
        categorical_features = []
        for col in X.columns:
            if X[col].dtype == 'object':
                categorical_features.append(col)
                print(f"   Encoding categorical feature: {col} ({X[col].nunique()} unique values)")
                # Use label encoding for categorical features
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))

        print(f"   Categorical features processed: {len(categorical_features)}")

        # Handle missing values with comprehensive strategy
        missing_counts = X.isnull().sum()
        features_with_missing = missing_counts[missing_counts > 0]

        if len(features_with_missing) > 0:
            print(f"   Features with missing values: {len(features_with_missing)}")
            for feature, count in features_with_missing.items():
                print(f"     {feature}: {count} missing ({count / len(X) * 100:.1f}%)")

            print("   Filling missing values with median...")
            X = X.fillna(X.median())

            # Verify no missing values remain
            remaining_missing = X.isnull().sum().sum()
            if remaining_missing > 0:
                print(f"   Warning: {remaining_missing} missing values remain after imputation")

        # Process target variable with validation
        print(f"\nTarget Variable Analysis:")
        if y.dtype == 'object':
            print("   Encoding categorical target variable...")
            y = self.label_encoder.fit_transform(y)
            print(f"   Target classes: {list(self.label_encoder.classes_)}")

        # Validate binary classification requirement
        unique_targets = np.unique(y)
        if len(unique_targets) != 2:
            raise ValueError(
                f"Error: Target must be binary (2 classes), found {len(unique_targets)} classes: {unique_targets}"
            )

        # Display class distribution with detailed statistics
        unique, counts = np.unique(y, return_counts=True)
        total_samples = len(y)
        print(f"   Class Distribution:")
        for cls, count in zip(unique, counts):
            percentage = count / total_samples * 100
            print(f"     Class {cls}: {count} samples ({percentage:.1f}%)")

        # Check for class imbalance
        min_class_ratio = min(counts) / max(counts)
        if min_class_ratio < 0.1:
            print(f"   Warning: Significant class imbalance detected (ratio: {min_class_ratio:.3f})")

        # Apply feature scaling with validation
        print("   Scaling features using StandardScaler...")
        try:
            X_scaled = self.scaler.fit_transform(X)
            print(f"   Feature scaling completed: mean ≈ 0, std ≈ 1")
        except Exception as e:
            raise ValueError(f"Error during feature scaling: {e}")

        # Final validation of processed data
        if np.isnan(X_scaled).any():
            raise ValueError("Error: NaN values detected after preprocessing")
        if np.isinf(X_scaled).any():
            raise ValueError("Error: Infinite values detected after preprocessing")

        print(f"   Final dataset shape: {X_scaled.shape}")
        print("Data preprocessing completed successfully")

        return X_scaled, y.values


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

    def __init__(self, cv_folds: int = 5, random_state: int = 42):
        """
        Initialize the model evaluator with cross-validation and reproducibility settings.

        Args:
            cv_folds (int, optional): Number of cross-validation folds.
                Defaults to 5. Must be between 2 and 10 for meaningful results.
                Higher values provide more robust estimates but increase computation time.
            random_state (int, optional): Random seed for reproducible results.
                Defaults to 42. Ensures consistent results across runs for
                train-test splits and model initialization.

        Raises:
            ValueError: If cv_folds is less than 2 or greater than 10
        """
        if cv_folds < 2 or cv_folds > 10:
            raise ValueError("cv_folds must be between 2 and 10")

        self.cv_folds = cv_folds
        self.random_state = random_state
        self.cv_strategy = StratifiedKFold(
            n_splits=cv_folds,
            shuffle=True,
            random_state=random_state
        )
        self.results = []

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
                scoring='accuracy',  # Primary optimization metric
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
            print(f"   Best CV score: {best_cv_score:.4f}")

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

        # Sort by test accuracy
        results.sort(key=lambda x: x.test_accuracy, reverse=True)

        print(f"\nEvaluation complete! {len(results)} models evaluated successfully.")

        self.results = results
        return results


class ResultAnalyzer:
    """
    Comprehensive analysis and visualization of model results.
    """

    def __init__(self, results: List[ModelResult]):
        """
        Initialize the result analyzer.

        Args:
            results (List[ModelResult]): List of model evaluation results
        """
        self.results = results

    def print_summary_report(self):
        """Print a comprehensive summary report of all models."""
        print("\n" + "=" * 80)
        print("COMPREHENSIVE MODEL EVALUATION REPORT")
        print("=" * 80)

        print(f"\nPERFORMANCE RANKING (by Test Accuracy):")
        print("-" * 60)

        for i, result in enumerate(self.results, 1):
            print(f"{i:2d}. {result.name:<25} | Accuracy: {result.test_accuracy:.4f} | "
                  f"F1: {result.test_f1:.4f} | AUC: {result.test_roc_auc:.4f}")

        print(f"\nDETAILED METRICS:")
        print("-" * 100)
        print(f"{'Model':<25} {'Accuracy':<10} {'Precision':<12} {'Recall':<10} "
              f"{'F1-Score':<10} {'ROC-AUC':<10} {'CV-Mean':<10}")
        print("-" * 100)

        for result in self.results:
            print(f"{result.name:<25} {result.test_accuracy:<10.4f} "
                  f"{result.test_precision:<12.4f} {result.test_recall:<10.4f} "
                  f"{result.test_f1:<10.4f} {result.test_roc_auc:<10.4f} "
                  f"{result.cv_scores.mean():<10.4f}")

        # Best model analysis
        best_model = self.results[0]
        print(f"\nBEST MODEL: {best_model.name}")
        print("-" * 40)
        print(f"Test Accuracy: {best_model.test_accuracy:.4f}")
        print(f"Cross-validation: {best_model.cv_scores.mean():.4f} (±{best_model.cv_scores.std() * 2:.4f})")
        print(f"Best Parameters: {best_model.best_params}")
        print(f"Training Time: {best_model.training_time:.2f} seconds")
        print(f"Prediction Time: {best_model.prediction_time:.4f} seconds")

        print(f"\nClassification Report for Best Model:")
        print("-" * 50)
        # Note: This would need actual predictions to generate the full report
        print(f"Precision: {best_model.test_precision:.4f}")
        print(f"Recall: {best_model.test_recall:.4f}")
        print(f"F1-Score: {best_model.test_f1:.4f}")

    def create_visualizations(self):
        """Create comprehensive visualizations of the results."""
        print("\nCreating comprehensive visualizations...")

        # Set up the plotting environment
        plt.rcParams['figure.figsize'] = (15, 12)
        fig = plt.figure(figsize=(20, 16))

        # 1. Performance Comparison Bar Plot
        ax1 = plt.subplot(2, 3, 1)
        names = [r.name for r in self.results]
        accuracies = [r.test_accuracy for r in self.results]

        bars = ax1.bar(range(len(names)), accuracies, color=sns.color_palette("husl", len(names)))
        ax1.set_xlabel('Models')
        ax1.set_ylabel('Test Accuracy')
        ax1.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        ax1.set_xticks(range(len(names)))
        ax1.set_xticklabels(names, rotation=45, ha='right')

        # Add value labels on bars
        for bar, acc in zip(bars, accuracies):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                     f'{acc:.3f}', ha='center', va='bottom', fontsize=8)

        ax1.grid(True, alpha=0.3)

        # 2. Multiple Metrics Comparison
        ax2 = plt.subplot(2, 3, 2)
        metrics_df = pd.DataFrame({
            'Model': names,
            'Accuracy': accuracies,
            'Precision': [r.test_precision for r in self.results],
            'Recall': [r.test_recall for r in self.results],
            'F1-Score': [r.test_f1 for r in self.results]
        })

        metrics_df_melted = metrics_df.melt(id_vars=['Model'], var_name='Metric', value_name='Score')
        sns.boxplot(data=metrics_df_melted, x='Metric', y='Score', ax=ax2)
        ax2.set_title('Distribution of Performance Metrics', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Score')

        # 3. Cross-Validation Scores Distribution
        ax3 = plt.subplot(2, 3, 3)
        cv_data = []
        for result in self.results:
            for score in result.cv_scores:
                cv_data.append({'Model': result.name, 'CV_Score': score})

        cv_df = pd.DataFrame(cv_data)
        sns.boxplot(data=cv_df, x='Model', y='CV_Score', ax=ax3)
        ax3.set_xticklabels(ax3.get_xticklabels(), rotation=45, ha='right')
        ax3.set_title('Cross-Validation Score Distribution', fontsize=14, fontweight='bold')
        ax3.set_ylabel('CV Accuracy')

        # 4. Training Time vs Accuracy
        ax4 = plt.subplot(2, 3, 4)
        training_times = [r.training_time for r in self.results]
        scatter = ax4.scatter(training_times, accuracies,
                              c=range(len(names)), cmap='viridis', s=100, alpha=0.7)

        for i, name in enumerate(names):
            ax4.annotate(name, (training_times[i], accuracies[i]),
                         xytext=(5, 5), textcoords='offset points', fontsize=8)

        ax4.set_xlabel('Training Time (seconds)')
        ax4.set_ylabel('Test Accuracy')
        ax4.set_title('Training Time vs Accuracy Trade-off', fontsize=14, fontweight='bold')
        ax4.grid(True, alpha=0.3)

        # 5. ROC AUC Comparison
        ax5 = plt.subplot(2, 3, 5)
        roc_aucs = [r.test_roc_auc for r in self.results]
        bars = ax5.barh(range(len(names)), roc_aucs, color=sns.color_palette("viridis", len(names)))
        ax5.set_yticks(range(len(names)))
        ax5.set_yticklabels(names)
        ax5.set_xlabel('ROC AUC Score')
        ax5.set_title('ROC AUC Comparison', fontsize=14, fontweight='bold')

        # Add value labels
        for i, (bar, auc) in enumerate(zip(bars, roc_aucs)):
            ax5.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                     f'{auc:.3f}', ha='left', va='center', fontsize=8)

        # 6. Confusion Matrix for Best Model
        ax6 = plt.subplot(2, 3, 6)
        best_model = self.results[0]
        sns.heatmap(best_model.confusion_matrix, annot=True, fmt='d',
                    cmap='Blues', ax=ax6, cbar_kws={'label': 'Count'})
        ax6.set_xlabel('Predicted Label')
        ax6.set_ylabel('True Label')
        ax6.set_title(f'Confusion Matrix - {best_model.name}', fontsize=14, fontweight='bold')

        plt.tight_layout()
        plt.savefig('model_evaluation_results.png', dpi=300, bbox_inches='tight')
        plt.show()

        # Additional detailed analysis plot
        self._create_detailed_analysis_plot()

    def _create_detailed_analysis_plot(self):
        """Create additional detailed analysis plots."""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # Performance heatmap
        ax1 = axes[0, 0]
        metrics_matrix = np.array([
            [r.test_accuracy for r in self.results],
            [r.test_precision for r in self.results],
            [r.test_recall for r in self.results],
            [r.test_f1 for r in self.results],
            [r.test_roc_auc for r in self.results]
        ])

        im = ax1.imshow(metrics_matrix, cmap='RdYlGn', aspect='auto')
        ax1.set_xticks(range(len(self.results)))
        ax1.set_xticklabels([r.name for r in self.results], rotation=45, ha='right')
        ax1.set_yticks(range(5))
        ax1.set_yticklabels(['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC'])
        ax1.set_title('Performance Metrics Heatmap', fontweight='bold')

        # Add colorbar
        plt.colorbar(im, ax=ax1, label='Score')

        # Model complexity vs performance
        ax2 = axes[0, 1]
        # Approximate complexity (training time as proxy)
        complexities = [r.training_time for r in self.results]
        performances = [r.test_accuracy for r in self.results]

        ax2.scatter(complexities, performances, s=100, alpha=0.7, c='skyblue', edgecolors='navy')
        for i, result in enumerate(self.results):
            ax2.annotate(result.name, (complexities[i], performances[i]),
                         xytext=(5, 5), textcoords='offset points', fontsize=8)

        ax2.set_xlabel('Model Complexity (Training Time)')
        ax2.set_ylabel('Test Accuracy')
        ax2.set_title('Complexity vs Performance', fontweight='bold')
        ax2.grid(True, alpha=0.3)

        # Cross-validation stability
        ax3 = axes[1, 0]
        cv_means = [r.cv_scores.mean() for r in self.results]
        cv_stds = [r.cv_scores.std() for r in self.results]

        ax3.errorbar(range(len(self.results)), cv_means, yerr=cv_stds,
                     fmt='o', capsize=5, capthick=2, elinewidth=2, markersize=8)
        ax3.set_xticks(range(len(self.results)))
        ax3.set_xticklabels([r.name for r in self.results], rotation=45, ha='right')
        ax3.set_ylabel('Cross-Validation Accuracy')
        ax3.set_title('Model Stability (CV Mean ± Std)', fontweight='bold')
        ax3.grid(True, alpha=0.3)

        # Precision-Recall scatter
        ax4 = axes[1, 1]
        precisions = [r.test_precision for r in self.results]
        recalls = [r.test_recall for r in self.results]

        scatter = ax4.scatter(recalls, precisions, s=100, alpha=0.7,
                              c=[r.test_f1 for r in self.results], cmap='viridis')

        for i, result in enumerate(self.results):
            ax4.annotate(result.name, (recalls[i], precisions[i]),
                         xytext=(5, 5), textcoords='offset points', fontsize=8)

        ax4.set_xlabel('Recall')
        ax4.set_ylabel('Precision')
        ax4.set_title('Precision vs Recall (colored by F1)', fontweight='bold')
        plt.colorbar(scatter, ax=ax4, label='F1 Score')
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('detailed_model_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()


class BinaryClassificationPipeline:
    """
    Main pipeline class that orchestrates the entire process.
    """

    def __init__(self, csv_file_path: str, target_column: str = 'label'):
        """
        Initialize the binary classification pipeline.

        Args:
            csv_file_path (str): Path to the CSV file
            target_column (str): Name of the target column
        """
        self.csv_file_path = csv_file_path
        self.target_column = target_column
        self.preprocessor = DataPreprocessor(target_column)
        self.evaluator = ModelEvaluator()
        self.analyzer = None
        self.results = None

    def run_complete_analysis(self) -> List[ModelResult]:
        """
        Run the complete machine learning pipeline.

        Returns:
            List[ModelResult]: Comprehensive evaluation results
        """
        print("Starting Binary Classification Analysis Pipeline")
        print("=" * 60)

        # Step 1: Load and preprocess data
        X, y = self.preprocessor.load_and_preprocess(self.csv_file_path)

        # Step 2: Evaluate all models
        results = self.evaluator.evaluate_all_models(X, y)

        # Step 3: Analyze and visualize results
        self.analyzer = ResultAnalyzer(results)
        self.analyzer.print_summary_report()
        self.analyzer.create_visualizations()

        # Step 4: Save results
        self._save_results_to_file(results)

        self.results = results
        return results

    def _save_results_to_file(self, results: List[ModelResult]):
        """Save results to a text file for later reference."""
        # Save model to file using pickle
        with open('best_model.pkl', 'wb') as f:
            pickle.dump(results[0].model, f)

        with open('model_evaluation_report.txt', 'w') as f:
            f.write("BINARY CLASSIFICATION MODEL EVALUATION REPORT\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Dataset: {self.csv_file_path}\n")
            f.write(f"Target Column: {self.target_column}\n")
            f.write(f"Evaluation Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            f.write("PERFORMANCE RANKING:\n")
            f.write("-" * 40 + "\n")
            for i, result in enumerate(results, 1):
                f.write(f"{i:2d}. {result.name:<25} | Accuracy: {result.test_accuracy:.4f}\n")

            f.write(f"\nBEST MODEL: {results[0].name}\n")
            f.write(f"Best Parameters: {results[0].best_params}\n")
            f.write(f"Test Accuracy: {results[0].test_accuracy:.4f}\n")
            f.write(f"Cross-validation: {results[0].cv_scores.mean():.4f} (±{results[0].cv_scores.std() * 2:.4f})\n")

        print(f"\nResults saved to 'model_evaluation_report.txt'")

    def get_best_model(self) -> ModelResult:
        """
        Get the best performing model.

        Returns:
            ModelResult: Best model result
        """
        if not self.results:
            raise ValueError("No results available. Run analysis first.")
        return self.results[0]

    def predict_new_data(self, new_data: np.ndarray) -> np.ndarray:
        """
        Make predictions on new data using the best model.

        Args:
            new_data (np.ndarray): New data to predict

        Returns:
            np.ndarray: Predictions
        """
        if not self.results:
            raise ValueError("No trained models available. Run analysis first.")

        best_model = self.get_best_model().model

        # Preprocess new data (scale it)
        new_data_scaled = self.preprocessor.scaler.transform(new_data)

        # Make predictions
        predictions = best_model.predict(new_data_scaled)
        probabilities = best_model.predict_proba(new_data_scaled)

        return predictions, probabilities


def main():
    """
    Main function to demonstrate usage of the binary classification pipeline.
    """
    print("Binary Classification Model Analyzer")
    print("=" * 50)

    # Example usage - replace with your actual CSV file path
    csv_file_path = "data.csv"  # Replace with your actual file path
    target_column = "label"  # Replace with your actual target column name

    try:
        # Initialize and run the pipeline
        pipeline = BinaryClassificationPipeline(csv_file_path, target_column)
        results = pipeline.run_complete_analysis()

        # Get the best model
        best_model_result = pipeline.get_best_model()
        print(f"\nBest Model: {best_model_result.name}")
        print(f"Best Accuracy: {best_model_result.test_accuracy:.4f}")

        # Example of making predictions on new data
        # new_data = np.array([[...]])  # Your new data points
        # predictions, probabilities = pipeline.predict_new_data(new_data)
        # print(f"Predictions: {predictions}")
        # print(f"Probabilities: {probabilities}")

        return pipeline

    except FileNotFoundError:
        print("CSV file not found. Please check the file path.")
        print("To use this script:")
        print("   1. Place your CSV file in the same directory")
        print("   2. Update the 'csv_file_path' variable with your file name")
        print("   3. Update the 'target_column' variable with your target column name")
        print("   4. Run the script again")

    except Exception as e:
        print(f"An error occurred: {str(e)}")
        print("Please check your data format and try again.")


if __name__ == "__main__":
    # Set up matplotlib backend for better compatibility
    import matplotlib

    matplotlib.use('Agg')  # Use non-interactive backend if needed

    # Run the main function
    pipeline = main()

    print("\n" + "=" * 60)
    print("Analysis Complete!")
    print("Check the generated plots: 'model_evaluation_results.png' and 'detailed_model_analysis.png'")
    print("Check the text report: 'model_evaluation_report.txt'")
    print("=" * 60)
