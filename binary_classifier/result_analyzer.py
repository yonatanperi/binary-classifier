import os
import os.path
import sys
from io import StringIO
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .model_result import ModelResult

# Import various classification algorithms
# Core scikit-learn imports for model selection and evaluation

plt.style.use('seaborn-v0_8')  # Set consistent plotting style
sns.set_palette("husl")  # Use attractive color palette


class ResultAnalyzer:
    """
    Comprehensive analysis and visualization of model results.
    """

    def __init__(
            self,
            results: List[ModelResult],
            output_dir: str = "./output",
            optimization_metric: str = "precision"
    ):
        """
        Initialize the result analyzer.

        Args:
            results (List[ModelResult]): List of model evaluation results
            output_dir (str): Path to save all outputs
            optimization_metric (str): Primary metric for ranking models ('accuracy', 'f1', 'precision', 'recall', 'roc_auc')
        """
        self.results = results
        self.output_dir = output_dir
        self.optimization_metric = optimization_metric.lower()

        # Create output directory if it doesn't exist
        os.makedirs(self.output_dir, exist_ok=True)

        # Validate optimization metric
        valid_metrics = ['accuracy', 'f1', 'precision', 'recall', 'roc_auc']
        if self.optimization_metric not in valid_metrics:
            raise ValueError(f"optimization_metric must be one of {valid_metrics}")

        # Sort results based on optimization metric (descending order)
        self._sort_results_by_metric()

    def _sort_results_by_metric(self):
        """Sort results based on the optimization metric."""
        metric_mapping = {
            'accuracy': 'test_accuracy',
            'f1': 'test_f1',
            'precision': 'test_precision',
            'recall': 'test_recall',
            'roc_auc': 'test_roc_auc'
        }

        metric_attr = metric_mapping[self.optimization_metric]
        self.results.sort(key=lambda x: getattr(x, metric_attr), reverse=True)

    @staticmethod
    def _get_metric_value(result: ModelResult, metric: str) -> float:
        """Get metric value from ModelResult object."""
        metric_mapping = {
            'accuracy': result.test_accuracy,
            'f1': result.test_f1,
            'precision': result.test_precision,
            'recall': result.test_recall,
            'roc_auc': result.test_roc_auc
        }
        return metric_mapping[metric]

    def _capture_prints_to_file(self, filename, func):
        """
        Capture all prints inside a function and save them to the given filename.

        :param filename: The name of the file to write the captured prints to.
        """

        # Save the original stdout
        original_stdout = sys.stdout
        buffer = StringIO()
        sys.stdout = buffer  # Redirect stdout to buffer

        try:
            result = func()
        finally:
            sys.stdout = original_stdout  # Restore original stdout
            file_path = os.path.join(self.output_dir, filename)
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(buffer.getvalue())
            buffer.close()

        return result

    def _print_summary_report(self):
        """Print a comprehensive summary report of all models."""
        print("\n" + "=" * 80)
        print("COMPREHENSIVE MODEL EVALUATION REPORT")
        print("=" * 80)
        print(f"Primary Optimization Metric: {self.optimization_metric.upper()}")

        print(f"\nPERFORMANCE RANKING (by {self.optimization_metric.upper()}):")
        print("-" * 60)

        for i, result in enumerate(self.results, 1):
            primary_metric_value = self._get_metric_value(result, self.optimization_metric)
            print(f"{i:2d}. {result.name:<25} | {self.optimization_metric.upper()}: {primary_metric_value:.4f} | "
                  f"Accuracy: {result.test_accuracy:.4f} | F1: {result.test_f1:.4f} | AUC: {result.test_roc_auc:.4f}")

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

    def _print_best_model_analysis(self):
        """Print comprehensive analysis of the best performing model."""
        best_model = self.results[0]
        primary_metric_value = self._get_metric_value(best_model, self.optimization_metric)

        print(f"\n" + "=" * 60)
        print(f"BEST MODEL ANALYSIS: {best_model.name}")
        print("=" * 60)

        # Primary performance metrics
        print(f"\nPRIMARY PERFORMANCE METRICS:")
        print("-" * 40)
        print(f"Optimization Metric ({self.optimization_metric.upper()}): {primary_metric_value:.4f}")
        print(f"Test Accuracy: {best_model.test_accuracy:.4f}")
        print(f"Test Precision: {best_model.test_precision:.4f}")
        print(f"Test Recall: {best_model.test_recall:.4f}")
        print(f"Test F1-Score: {best_model.test_f1:.4f}")
        print(f"Test ROC-AUC: {best_model.test_roc_auc:.4f}")

        # Cross-validation analysis
        print(f"\nCROSS-VALIDATION ANALYSIS:")
        print("-" * 40)
        cv_mean = best_model.cv_scores.mean()
        cv_std = best_model.cv_scores.std()
        cv_95_ci = 1.96 * cv_std  # 95% confidence interval
        print(f"CV Mean Score: {cv_mean:.4f}")
        print(f"CV Standard Deviation: {cv_std:.4f}")
        print(f"CV 95% Confidence Interval: [{cv_mean - cv_95_ci:.4f}, {cv_mean + cv_95_ci:.4f}]")
        print(f"CV Score Range: [{best_model.cv_scores.min():.4f}, {best_model.cv_scores.max():.4f}]")
        print(f"CV Coefficient of Variation: {(cv_std / cv_mean) * 100:.2f}%")

        # Model stability assessment
        stability_score = 1 - (cv_std / cv_mean)  # Higher is more stable
        stability_rating = "Excellent" if stability_score > 0.95 else \
            "Good" if stability_score > 0.90 else \
                "Fair" if stability_score > 0.85 else "Poor"
        print(f"Model Stability Score: {stability_score:.4f} ({stability_rating})")

        # Hyperparameter information
        print(f"\nHYPERPARAMETER OPTIMIZATION:")
        print("-" * 40)
        print(f"Best Parameters: {best_model.best_params}")
        if hasattr(best_model, 'param_search_results') and best_model.param_search_results:
            print(f"Parameter Search Results Available: Yes")
            print(f"Total Parameter Combinations Tested: {len(best_model.param_search_results)}")

        # Performance timing
        print(f"\nPERFORMANCE TIMING:")
        print("-" * 40)
        print(f"Training Time: {best_model.training_time:.4f} seconds")
        print(f"Prediction Time: {best_model.prediction_time:.6f} seconds")
        if hasattr(best_model, 'training_samples') and best_model.training_samples:
            print(f"Training Speed: {best_model.training_samples / best_model.training_time:.0f} samples/second")

        # Confusion matrix analysis
        print(f"\nCONFUSION MATRIX ANALYSIS:")
        print("-" * 40)
        cm = best_model.confusion_matrix

        # Calculate per-class metrics from confusion matrix
        if cm.shape[0] == 2:  # Binary classification
            tn, fp, fn, tp = cm.ravel()
            print(f"True Negatives: {tn}")
            print(f"False Positives: {fp}")
            print(f"False Negatives: {fn}")
            print(f"True Positives: {tp}")

            # Additional derived metrics
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0  # Same as recall
            npv = tn / (tn + fn) if (tn + fn) > 0 else 0  # Negative Predictive Value
            ppv = tp / (tp + fp) if (tp + fp) > 0 else 0  # Positive Predictive Value (same as precision)

            print(f"Specificity (True Negative Rate): {specificity:.4f}")
            print(f"Sensitivity (True Positive Rate): {sensitivity:.4f}")
            print(f"Negative Predictive Value: {npv:.4f}")
            print(f"Positive Predictive Value: {ppv:.4f}")

            # Balanced accuracy
            balanced_acc = (sensitivity + specificity) / 2
            print(f"Balanced Accuracy: {balanced_acc:.4f}")

        else:  # Multi-class classification
            print(f"Confusion Matrix Shape: {cm.shape[0]} classes")
            print(f"Total Predictions: {cm.sum()}")
            print(f"Correct Predictions: {np.trace(cm)}")

            # Per-class accuracy
            class_accuracies = np.diag(cm) / cm.sum(axis=1)
            print(f"Per-class Accuracies: {class_accuracies}")
            print(f"Mean Per-class Accuracy: {class_accuracies.mean():.4f}")

        # Model comparison context
        print(f"\nCOMPARATIVE PERFORMANCE:")
        print("-" * 40)
        if len(self.results) > 1:
            second_best = self.results[1]
            second_best_metric = self._get_metric_value(second_best, self.optimization_metric)
            improvement = ((primary_metric_value - second_best_metric) / second_best_metric) * 100
            print(f"Performance vs 2nd Best ({second_best.name}):")
            print(f"  Improvement: {improvement:.2f}% in {self.optimization_metric}")
            print(f"  Absolute Difference: {primary_metric_value - second_best_metric:.4f}")

            # Statistical significance (rough estimate)
            if improvement > 5:
                significance = "Substantial"
            elif improvement > 2:
                significance = "Moderate"
            elif improvement > 0.5:
                significance = "Minor"
            else:
                significance = "Marginal"
            print(f"  Improvement Significance: {significance}")

        # Recommendations
        print(f"\nMODEL RECOMMENDATIONS:")
        print("-" * 40)

        recommendations = []
        if cv_std / cv_mean > 0.1:  # High variance
            recommendations.append("Consider ensemble methods to reduce variance")
        if best_model.training_time > 60:  # Slow training
            recommendations.append("Training time is high - consider model complexity reduction")
        if primary_metric_value < 0.8:  # Low performance
            recommendations.append("Consider feature engineering or data preprocessing improvements")
        if len(self.results) > 1:
            improvement_margin = primary_metric_value - self._get_metric_value(self.results[1],
                                                                               self.optimization_metric)
            if improvement_margin < 0.01:  # Very close performance
                recommendations.append("Performance is very close to alternatives - consider simpler models")

        if not recommendations:
            recommendations.append("Model shows strong performance across all metrics")

        for i, rec in enumerate(recommendations, 1):
            print(f"{i}. {rec}")

    def _generate_csv_report(self):
        """Generate and save a CSV report with all model metrics."""
        data = []
        for result in self.results:
            data.append({
                'Model': result.name,
                'Test_Accuracy': result.test_accuracy,
                'Test_Precision': result.test_precision,
                'Test_Recall': result.test_recall,
                'Test_F1': result.test_f1,
                'Test_ROC_AUC': result.test_roc_auc,
                'CV_Mean': result.cv_scores.mean(),
                'CV_Std': result.cv_scores.std(),
                'CV_Min': result.cv_scores.min(),
                'CV_Max': result.cv_scores.max(),
                'Training_Time': result.training_time,
                'Prediction_Time': result.prediction_time,
                'Best_Params': str(result.best_params),
                'Optimization_Metric_Value': self._get_metric_value(result, self.optimization_metric)
            })

        df = pd.DataFrame(data)
        csv_filename = f"model_evaluation_results_{self.optimization_metric}.csv"
        csv_filepath = os.path.join(self.output_dir, csv_filename)
        df.to_csv(csv_filepath, index=False)
        print(f"CSV report saved to: {csv_filepath}")

        return df

    def _print_model_comparison_report(self):
        """Generate a detailed model comparison report."""
        print("=" * 80)
        print("DETAILED MODEL COMPARISON REPORT")
        print("=" * 80)
        print(f"Optimization Metric: {self.optimization_metric.upper()}")
        print(f"Total Models Evaluated: {len(self.results)}")
        print(f"Report Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("")

        # Overall statistics
        print("OVERALL PERFORMANCE STATISTICS:")
        print("-" * 50)

        all_accuracies = [r.test_accuracy for r in self.results]
        all_f1_scores = [r.test_f1 for r in self.results]
        all_primary_metrics = [self._get_metric_value(r, self.optimization_metric) for r in self.results]

        print(f"Accuracy - Mean: {np.mean(all_accuracies):.4f}, Std: {np.std(all_accuracies):.4f}")
        print(f"F1 Score - Mean: {np.mean(all_f1_scores):.4f}, Std: {np.std(all_f1_scores):.4f}")
        print(
            f"{self.optimization_metric.upper()} - Mean: {np.mean(all_primary_metrics):.4f}, Std: {np.std(all_primary_metrics):.4f}")
        print("")

        # Top performers
        print("TOP 3 PERFORMERS:")
        print("-" * 50)
        top_models = self.results[:min(3, len(self.results))]
        for i, model in enumerate(top_models, 1):
            primary_value = self._get_metric_value(model, self.optimization_metric)
            print(f"{i}. {model.name}")
            print(f"   {self.optimization_metric.upper()}: {primary_value:.4f}")
            print(f"   Accuracy: {model.test_accuracy:.4f}")
            print(f"   Training Time: {model.training_time:.2f}s")
            print(f"   CV Stability: {1 - (model.cv_scores.std() / model.cv_scores.mean()):.4f}")
            print("")

        # Model categories analysis
        print("MODEL PERFORMANCE CATEGORIES:")
        print("-" * 50)

        primary_values = [self._get_metric_value(r, self.optimization_metric) for r in self.results]
        q75, q25 = np.percentile(primary_values, [75, 25])

        high_performers = [r for r in self.results if self._get_metric_value(r, self.optimization_metric) >= q75]
        low_performers = [r for r in self.results if self._get_metric_value(r, self.optimization_metric) <= q25]

        print(f"High Performers (>= 75th percentile, {self.optimization_metric} >= {q75:.4f}):")
        for model in high_performers:
            print(f"  - {model.name}: {self._get_metric_value(model, self.optimization_metric):.4f}")

        print(f"\nLow Performers (<= 25th percentile, {self.optimization_metric} <= {q25:.4f}):")
        for model in low_performers:
            print(f"  - {model.name}: {self._get_metric_value(model, self.optimization_metric):.4f}")

        print("")

        # Training efficiency analysis
        print("TRAINING EFFICIENCY ANALYSIS:")
        print("-" * 50)

        training_times = [r.training_time for r in self.results]
        fastest_model = min(self.results, key=lambda x: x.training_time)
        slowest_model = max(self.results, key=lambda x: x.training_time)

        print(f"Fastest Training: {fastest_model.name} ({fastest_model.training_time:.2f}s)")
        print(f"Slowest Training: {slowest_model.name} ({slowest_model.training_time:.2f}s)")
        print(f"Average Training Time: {np.mean(training_times):.2f}s")

        # Efficiency score (performance/time ratio)
        efficiency_scores = []
        for r in self.results:
            efficiency = self._get_metric_value(r, self.optimization_metric) / max(r.training_time, 0.001)
            efficiency_scores.append((r.name, efficiency))

        efficiency_scores.sort(key=lambda x: x[1], reverse=True)
        print(f"\nMost Efficient Models (Performance/Training Time):")
        for i, (name, score) in enumerate(efficiency_scores[:3], 1):
            print(f"  {i}. {name}: {score:.4f}")

    def generate_all_reports(self):
        """Generate all reports: summary, detailed, and CSV."""
        print("Generating comprehensive reports...")

        # Generate CSV report
        self._generate_csv_report()

        # Generate summary report
        self._capture_prints_to_file("summary_report", self._print_summary_report)

        # Generate detailed best model report
        self._capture_prints_to_file("best_model_analysis", self._print_best_model_analysis)

        # Generate model comparison report
        self._capture_prints_to_file("model_comparison_report", self._print_model_comparison_report)

        print(f"\nAll reports saved to directory: {self.output_dir}")

    def create_visualizations(self):
        """Create comprehensive visualizations of the results."""
        print("\nCreating comprehensive visualizations...")

        # Set up the plotting environment
        plt.rcParams['figure.figsize'] = (15, 12)
        fig = plt.figure(figsize=(20, 16))

        # 1. Performance Comparison Bar Plot (using optimization metric)
        ax1 = plt.subplot(2, 3, 1)
        names = [r.name for r in self.results]
        primary_metric_values = [self._get_metric_value(r, self.optimization_metric) for r in self.results]

        bars = ax1.bar(range(len(names)), primary_metric_values, color=sns.color_palette("husl", len(names)))
        ax1.set_xlabel('Models')
        ax1.set_ylabel(f'{self.optimization_metric.upper()}')
        ax1.set_title(f'Model Performance Comparison ({self.optimization_metric.upper()})', fontsize=14,
                      fontweight='bold')
        ax1.set_xticks(range(len(names)))
        ax1.set_xticklabels(names, rotation=45, ha='right')

        # Add value labels on bars
        for bar, val in zip(bars, primary_metric_values):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                     f'{val:.3f}', ha='center', va='bottom', fontsize=8)

        ax1.grid(True, alpha=0.3)

        # 2. Multiple Metrics Comparison
        ax2 = plt.subplot(2, 3, 2)
        metrics_df = pd.DataFrame({
            'Model': names,
            'Accuracy': [r.test_accuracy for r in self.results],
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

        # 4. Training Time vs Primary Metric
        ax4 = plt.subplot(2, 3, 4)
        training_times = [r.training_time for r in self.results]
        scatter = ax4.scatter(training_times, primary_metric_values,
                              c=range(len(names)), cmap='viridis', s=100, alpha=0.7)

        for i, name in enumerate(names):
            ax4.annotate(name, (training_times[i], primary_metric_values[i]),
                         xytext=(5, 5), textcoords='offset points', fontsize=8)

        ax4.set_xlabel('Training Time (seconds)')
        ax4.set_ylabel(f'{self.optimization_metric.upper()}')
        ax4.set_title(f'Training Time vs {self.optimization_metric.upper()} Trade-off', fontsize=14, fontweight='bold')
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
        plt.savefig(os.path.join(self.output_dir, 'model_evaluation_results.png'), dpi=300, bbox_inches='tight')
        plt.show()

        # Additional detailed analysis plot
        self._create_detailed_analysis_plot()

        # Create best model specific visualizations
        self._create_best_model_visualizations()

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
        performances = [self._get_metric_value(r, self.optimization_metric) for r in self.results]

        ax2.scatter(complexities, performances, s=100, alpha=0.7, c='skyblue', edgecolors='navy')
        for i, result in enumerate(self.results):
            ax2.annotate(result.name, (complexities[i], performances[i]),
                         xytext=(5, 5), textcoords='offset points', fontsize=8)

        ax2.set_xlabel('Model Complexity (Training Time)')
        ax2.set_ylabel(f'{self.optimization_metric.upper()}')
        ax2.set_title(f'Complexity vs {self.optimization_metric.upper()}', fontweight='bold')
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
        plt.savefig(os.path.join(self.output_dir, 'detailed_model_analysis.png'), dpi=300, bbox_inches='tight')
        plt.show()

    def _create_best_model_visualizations(self):
        """Create specific visualizations for the best performing model."""
        best_model = self.results[0]

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f'Best Model Analysis: {best_model.name}', fontsize=16, fontweight='bold')

        # 1. Cross-validation score distribution
        ax1 = axes[0, 0]
        ax1.hist(best_model.cv_scores, bins=min(10, len(best_model.cv_scores)),
                 alpha=0.7, color='skyblue', edgecolor='navy')
        ax1.axvline(best_model.cv_scores.mean(), color='red', linestyle='--',
                    label=f'Mean: {best_model.cv_scores.mean():.4f}')
        ax1.axvline(best_model.test_accuracy, color='green', linestyle='--',
                    label=f'Test Score: {best_model.test_accuracy:.4f}')
        ax1.set_xlabel('CV Scores')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Cross-Validation Score Distribution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. Confusion Matrix (normalized)
        ax2 = axes[0, 1]
        cm_normalized = best_model.confusion_matrix.astype('float') / best_model.confusion_matrix.sum(axis=1)[:,
                                                                      np.newaxis]
        sns.heatmap(cm_normalized, annot=True, fmt='.3f', cmap='Blues', ax=ax2)
        ax2.set_xlabel('Predicted Label')
        ax2.set_ylabel('True Label')
        ax2.set_title('Normalized Confusion Matrix')

        # 3. Performance metrics comparison with other models
        ax3 = axes[1, 0]
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']
        best_values = [best_model.test_accuracy, best_model.test_precision,
                       best_model.test_recall, best_model.test_f1, best_model.test_roc_auc]

        if len(self.results) > 1:
            avg_values = [
                np.mean([r.test_accuracy for r in self.results[1:]]),
                np.mean([r.test_precision for r in self.results[1:]]),
                np.mean([r.test_recall for r in self.results[1:]]),
                np.mean([r.test_f1 for r in self.results[1:]]),
                np.mean([r.test_roc_auc for r in self.results[1:]])
            ]

            x = np.arange(len(metrics))
            width = 0.35

            ax3.bar(x - width / 2, best_values, width, label='Best Model', alpha=0.8)
            ax3.bar(x + width / 2, avg_values, width, label='Other Models (Avg)', alpha=0.8)

            ax3.set_xlabel('Metrics')
            ax3.set_ylabel('Score')
            ax3.set_title('Best Model vs Others')
            ax3.set_xticks(x)
            ax3.set_xticklabels(metrics, rotation=45, ha='right')
            ax3.legend()
        else:
            ax3.bar(metrics, best_values, alpha=0.8)
            ax3.set_xlabel('Metrics')
            ax3.set_ylabel('Score')
            ax3.set_title('Best Model Performance')
            plt.setp(ax3.get_xticklabels(), rotation=45, ha='right')

        ax3.grid(True, alpha=0.3)

        # 4. CV scores vs iteration
        ax4 = axes[1, 1]
        ax4.plot(range(1, len(best_model.cv_scores) + 1), best_model.cv_scores,
                 'o-', linewidth=2, markersize=6)
        ax4.axhline(best_model.cv_scores.mean(), color='red', linestyle='--', alpha=0.7,
                    label=f'Mean: {best_model.cv_scores.mean():.4f}')
        ax4.fill_between(range(1, len(best_model.cv_scores) + 1),
                         best_model.cv_scores.mean() - best_model.cv_scores.std(),
                         best_model.cv_scores.mean() + best_model.cv_scores.std(),
                         alpha=0.2, color='red', label='±1 Std Dev')
        ax4.set_xlabel('CV Fold')
        ax4.set_ylabel('CV Score')
        ax4.set_title('Cross-Validation Scores by Fold')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(
            os.path.join(
                self.output_dir,
                f'best_model_analysis_{best_model.name.lower().replace(" ", "_")}.png'
            ),
            dpi=300,
            bbox_inches='tight'
        )
        plt.show()
