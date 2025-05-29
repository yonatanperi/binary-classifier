from typing import List, Tuple

import numpy as np
import pandas as pd
# Import various classification algorithms
# Core scikit-learn imports for model selection and evaluation
from sklearn.preprocessing import StandardScaler, LabelEncoder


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
