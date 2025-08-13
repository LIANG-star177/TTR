import json
import os
from topk_eva import pred_law_metric
from tqdm import tqdm

def load_results(file_path):
    """Load results from a JSON file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def prepare_evaluation_data(results):
    """Prepare predictions and labels for evaluation."""
    # Initialize lists for each k value
    preds_k1 = []
    preds_k5 = []
    preds_k10 = []
    labels = []
    
    for result in tqdm(results, desc="Preparing evaluation data"):
        try:
            # Get predictions for different k values
            pred_1 = result["predictions"]["1"]
            pred_5 = result["predictions"]["5"]
            pred_10 = result["predictions"]["10"]
            ground_truth = result["ground_truth"]
            
            # Add to respective lists
            preds_k1.append(pred_1)
            preds_k5.append(pred_5)
            preds_k10.append(pred_10)
            labels.append(ground_truth)
            
        except Exception as e:
            print(f"Error processing result: {e}")
            print(f"Problematic result: {result}")
            continue
    
    # Combine predictions for all k values
    predictions = [preds_k1, preds_k5, preds_k10]
    
    return predictions, labels

def evaluate_results(results_file, output_file=None):
    """Evaluate results using pred_law_metric."""
    try:
        # Load results
        print(f"Loading results from {results_file}...")
        results = load_results(results_file)
        
        # Prepare data for evaluation
        print("Preparing evaluation data...")
        predictions, labels = prepare_evaluation_data(results)
        
        if not predictions or not labels:
            print("No valid data to evaluate!")
            return
        
        print(f"Number of samples: {len(labels)}")
        
        # Evaluate using pred_law_metric
        print("Running evaluation...")
        metrics, correct_indices = pred_law_metric(predictions, labels, top_k=[1, 5, 10])
        
        # Print results with full precision
        print("\nEvaluation Results:")
        print("-" * 50)
        for metric, value in metrics.items():
            print(f"{metric}: {value}")  # Remove format specifier to show full precision
        
        # Save results if output file is specified
        if output_file:
            print(f"\nSaving results to {output_file}...")
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            with open(output_file, 'w', encoding='utf-8') as f:
                # Save with full precision
                json.dump({
                    "metrics": metrics,  # Save original values without formatting
                    "correct_indices": correct_indices
                }, f, ensure_ascii=False, indent=2)
            print("Results saved successfully!")
            
    except Exception as e:
        print(f"Error during evaluation: {e}")
        raise

if __name__ == "__main__":
    # Example usage
    results_file = "qwen_turbo_art_diff_results.json"
    output_file = "qwen_turbo_art_diff_metrics.txt"
    
    evaluate_results(results_file, output_file)