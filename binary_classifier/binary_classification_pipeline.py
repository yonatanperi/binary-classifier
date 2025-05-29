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

import os.path
import pickle
import warnings
from typing import List

import numpy as np

from .data_preprocessor import DataPreprocessor
from .model_evaluator import ModelEvaluator
from .model_result import ModelResult
from .result_analyzer import ResultAnalyzer

# Import various classification algorithms
# Core scikit-learn imports for model selection and evaluation

warnings.filterwarnings('ignore')  # Suppress sklearn warnings for cleaner output


class BinaryClassificationPipeline:
    """
    Main pipeline class that orchestrates the entire process.
    """

    def __init__(
            self,
            csv_file_path: str,
            target_column: str = 'label',
            output_dir: str = "./output",
            optimization_metric: str = "precision"
    ):
        """
        Initialize the binary classification pipeline.

        Args:
            csv_file_path (str): Path to the CSV file
            target_column (str): Name of the target column
            output_dir (str): Path to save all outputs
            optimization_metric (str): Primary metric for ranking models ('accuracy', 'f1', 'precision', 'recall', 'roc_auc')
        """

        # Validate optimization metric
        valid_metrics = ['accuracy', 'f1', 'precision', 'recall', 'roc_auc']
        if optimization_metric not in valid_metrics:
            raise ValueError(f"optimization_metric must be one of {valid_metrics}")

        os.makedirs(output_dir, exist_ok=True)
        self.csv_file_path = csv_file_path
        self.output_dir = output_dir
        self.target_column = target_column
        self.optimization_metric = optimization_metric.lower()
        self.preprocessor = DataPreprocessor(target_column)
        self.evaluator = ModelEvaluator(optimization_metric=self.optimization_metric)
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
        self.analyzer = ResultAnalyzer(results, self.output_dir, self.optimization_metric)
        self.analyzer.generate_all_reports()
        self.analyzer.create_visualizations()

        # Step 4: Save results
        self._save_results_to_file(results)

        self.results = results
        return results

    def _save_results_to_file(self, results: List[ModelResult]):
        """Save results to a text file for later reference."""
        # Save model to file using pickle
        with open(
                os.path.join(
                    self.output_dir,
                    f'best_model_{results[0].name.lower().replace(" ", "_")}.pkl'
                ),
                'wb'
        ) as f:
            pickle.dump(results[0].model, f)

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
