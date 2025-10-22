"""
ECG Prediction Script
Separate prediction script for making predictions on new ECG data
"""

import torch
import numpy as np
import pandas as pd
import os
import sys
import json
from datetime import datetime

# Add parent directory to path for imports
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)
sys.path.insert(0, os.path.join(parent_dir, 'src'))

from src.models.ecg_cnn import ECGCNN, ECGLSTM
from src.utils.model_utils import ModelSaver

class ECGPredictor:
    """ECG Prediction Class"""
    
    def __init__(self, model_path=None, device=None):
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'mps')
        self.model = None
        self.class_names = None
        self.model_type = None
        self.model_saver = ModelSaver()
        
        if model_path:
            self.load_model(model_path)
    
    def load_model(self, model_path):
        """Load a trained model"""
        print(f"Loading model from: {model_path}")
        
        try:
            # Load model data
            model_data = torch.load(model_path, map_location=self.device)
            
            # Extract model information
            self.class_names = model_data.get('class_names', [])
            self.model_type = model_data.get('model_type', 'cnn')
            model_state = model_data.get('model_state_dict')
            
            if model_state is None:
                raise ValueError("Model state dict not found in saved file")
            
            # Initialize model
            num_classes = len(self.class_names)
            if self.model_type.lower() == 'cnn':
                self.model = ECGCNN(input_length=1000, num_classes=num_classes)
            elif self.model_type.lower() == 'lstm':
                self.model = ECGLSTM(input_size=12, num_classes=num_classes)
            else:
                raise ValueError(f"Unknown model type: {self.model_type}")
            
            # Load state dict
            self.model.load_state_dict(model_state)
            self.model = self.model.to(self.device)
            self.model.eval()
            
            print(f"✅ Model loaded successfully!")
            print(f"   Model type: {self.model_type.upper()}")
            print(f"   Classes: {len(self.class_names)}")
            print(f"   Device: {self.device}")
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise
    
    def predict_single(self, ecg_signal, threshold=0.5):
        """Make prediction on a single ECG signal"""
        if self.model is None:
            raise ValueError("Model not loaded. Please load a model first.")
        
        # Preprocess input to expected (batch, channels=12, length)
        # Accept shapes: (length,), (12, length), (length, 12)
        if not isinstance(ecg_signal, np.ndarray):
            ecg_signal = np.array(ecg_signal)

        if ecg_signal.ndim == 1:
            # Single lead provided; replicate to 12 leads
            ecg_signal = np.tile(ecg_signal[None, :], (12, 1))
        elif ecg_signal.ndim == 2:
            # If shape is (length, 12), transpose to (12, length)
            if ecg_signal.shape[1] == 12 and ecg_signal.shape[0] != 12:
                ecg_signal = ecg_signal.T
            # If shape is (12, length), keep as is
        else:
            raise ValueError("Unsupported ECG signal shape. Expected 1D or 2D array.")

        # Add batch dimension -> (1, 12, length)
        ecg_signal = ecg_signal[None, :, :]
        
        # Convert to tensor
        ecg_tensor = torch.as_tensor(ecg_signal, dtype=torch.float32, device=self.device)
        
        # Make prediction
        with torch.no_grad():
            probabilities = self.model(ecg_tensor)
            predictions = (probabilities > threshold).float()
        
        # Convert to class names
        prob_array = probabilities.cpu().numpy()[0]
        pred_array = predictions.cpu().numpy()[0]
        
        predicted_classes = []
        confidence_scores = []
        
        for i, (pred, prob) in enumerate(zip(pred_array, prob_array)):
            if pred > 0.5:
                predicted_classes.append(self.class_names[i])
                confidence_scores.append(float(prob))
        
        return {
            'predicted_classes': predicted_classes,
            'confidence_scores': confidence_scores,
            'all_probabilities': prob_array.tolist(),
            'class_names': self.class_names
        }
    
    def predict_batch(self, ecg_signals, threshold=0.5):
        """Make predictions on multiple ECG signals"""
        if self.model is None:
            raise ValueError("Model not loaded. Please load a model first.")
        
        results = []
        
        for i, signal in enumerate(ecg_signals):
            result = self.predict_single(signal, threshold)
            result['sample_index'] = i
            results.append(result)
        
        return results
    
    def predict_from_file(self, file_path, threshold=0.5):
        """Make predictions from a file containing ECG data"""
        print(f"Loading ECG data from: {file_path}")
        
        # Load data based on file extension
        if file_path.endswith('.csv'):
            data = pd.read_csv(file_path)
            # Assume first column is ECG data or all columns are ECG leads
            ecg_data = data.values
        elif file_path.endswith('.npy'):
            ecg_data = np.load(file_path)
        else:
            raise ValueError("Unsupported file format. Use .csv or .npy files.")
        
        print(f"Loaded {ecg_data.shape[0]} ECG samples")
        
        # Make predictions
        results = self.predict_batch(ecg_data, threshold)
        
        return results
    
    def save_predictions(self, predictions, output_path):
        """Save predictions to a file"""
        # Convert predictions to a more readable format
        output_data = []
        
        for pred in predictions:
            output_data.append({
                'sample_index': pred.get('sample_index', 0),
                'predicted_classes': pred['predicted_classes'],
                'confidence_scores': pred['confidence_scores'],
                'top_class': pred['predicted_classes'][0] if pred['predicted_classes'] else 'None',
                'top_confidence': pred['confidence_scores'][0] if pred['confidence_scores'] else 0.0
            })
        
        # Save as JSON
        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        print(f"Predictions saved to: {output_path}")

def interactive_prediction():
    """Interactive prediction interface"""
    print("🔮 ECG Prediction Interface")
    print("=" * 40)
    
    # Find available models
    model_dir = './saved_models/'
    available_models = []
    
    if os.path.exists(model_dir):
        for file in os.listdir(model_dir):
            if file.endswith('.pth'):
                available_models.append(os.path.join(model_dir, file))
    
    if not available_models:
        print("❌ No trained models found!")
        print("Please train a model first using: python training/train_ecg_model.py")
        return
    
    # Select model
    print("Available models:")
    for i, model_path in enumerate(available_models, 1):
        print(f"  {i}. {os.path.basename(model_path)}")
    
    try:
        choice = int(input(f"\nSelect model (1-{len(available_models)}): ")) - 1
        selected_model = available_models[choice]
    except (ValueError, IndexError):
        print("Invalid selection. Using first model.")
        selected_model = available_models[0]
    
    # Load predictor
    predictor = ECGPredictor(selected_model)
    
    while True:
        print("\nOptions:")
        print("1. Predict from file")
        print("2. Predict random samples")
        print("3. Show model info")
        print("4. Exit")
        
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == '1':
            file_path = input("Enter file path (.csv or .npy): ").strip()
            if os.path.exists(file_path):
                try:
                    results = predictor.predict_from_file(file_path)
                    print(f"\nPredictions for {len(results)} samples:")
                    for i, result in enumerate(results[:5]):  # Show first 5
                        print(f"  Sample {i+1}: {result['predicted_classes']} "
                              f"(confidence: {[f'{c:.3f}' for c in result['confidence_scores']]})")
                    
                    # Save predictions
                    save_choice = input("Save predictions? (y/n): ").strip().lower()
                    if save_choice == 'y':
                        output_path = f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                        predictor.save_predictions(results, output_path)
                except Exception as e:
                    print(f"Error: {e}")
            else:
                print("File not found!")
                
        elif choice == '2':
            try:
                num_samples = int(input("Number of random samples (default 5): ") or "5")
                
                # Load some sample data
                Y = pd.read_csv('./DATA/ptbxl_database.csv', index_col='ecg_id')
                sample_indices = np.random.choice(len(Y), min(num_samples, len(Y)), replace=False)
                
                # Load ECG data
                from src.data.ecg_dataset import ECGDataLoader
                data_loader = ECGDataLoader('./DATA/', 100)
                sample_data = data_loader.load_raw_data(Y.iloc[sample_indices], 100, './DATA/')
                
                results = predictor.predict_batch(sample_data)
                
                print(f"\nPredictions for {len(results)} random samples:")
                for i, result in enumerate(results):
                    print(f"  Sample {i+1}: {result['predicted_classes']} "
                          f"(confidence: {[f'{c:.3f}' for c in result['confidence_scores']]})")
                    
            except Exception as e:
                print(f"Error: {e}")
                
        elif choice == '3':
            print(f"\nModel Information:")
            print(f"  Type: {predictor.model_type.upper()}")
            print(f"  Classes: {len(predictor.class_names)}")
            print(f"  Device: {predictor.device}")
            print(f"  Available classes: {predictor.class_names}")
            
        elif choice == '4':
            print("👋 Goodbye!")
            break
            
        else:
            print("Invalid choice. Please try again.")

def main():
    """Main prediction function"""
    print("🏥 ECG AI Prediction System")
    print("=" * 50)
    
    # Check if models exist
    model_dir = './saved_models/'
    if not os.path.exists(model_dir) or not os.listdir(model_dir):
        print("❌ No trained models found!")
        print("Please train a model first:")
        print("  python training/train_ecg_model.py")
        return
    
    # Run interactive prediction
    interactive_prediction()

if __name__ == "__main__":
    main()
