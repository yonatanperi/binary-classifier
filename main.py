from binary_classifier import BinaryClassificationPipeline


def main():
    """
    Main function to demonstrate usage of the binary classification pipeline.
    """
    print("Binary Classification Model Analyzer")
    print("=" * 50)

    # Example usage
    csv_file_path = "data.csv"
    target_column = "label"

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
    print("Check the generated plots and text reports")
    print("=" * 60)
