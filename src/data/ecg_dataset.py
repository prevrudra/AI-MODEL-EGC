"""
ECG Dataset and Data Loading Utilities
"""

import pandas as pd
import numpy as np
import wfdb
import ast
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MultiLabelBinarizer
import torch

class ECGDataset(Dataset):
    """PyTorch Dataset for ECG data"""
    
    def __init__(self, signals, labels, transform=None):
        self.signals = signals
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.signals)
    
    def __getitem__(self, idx):
        signal = torch.FloatTensor(self.signals[idx])
        label = torch.FloatTensor(self.labels[idx])
        
        if self.transform:
            signal = self.transform(signal)
        
        return signal, label

class ECGDataLoader:
    """Data loader for ECG dataset"""
    
    def __init__(self, data_path='./DATA/', sampling_rate=100):
        self.data_path = data_path
        self.sampling_rate = sampling_rate
        self.label_encoder = None
        self.class_names = None
        
    def load_raw_data(self, df, sampling_rate, path):
        """Load raw ECG data from files"""
        print("Loading ECG data...")
        if sampling_rate == 100:
            data = [wfdb.rdsamp(path+f) for f in df.filename_lr]
        else:
            data = [wfdb.rdsamp(path+f) for f in df.filename_hr]
        data = np.array([signal for signal, meta in data])
        return data
    
    def preprocess_data(self):
        """Load and preprocess the ECG dataset"""
        print("Preprocessing data...")
        
        # Load annotation data
        Y = pd.read_csv(self.data_path + 'ptbxl_database.csv', index_col='ecg_id')
        Y.scp_codes = Y.scp_codes.apply(lambda x: ast.literal_eval(x))
        
        # Load raw signal data
        X = self.load_raw_data(Y, self.sampling_rate, self.data_path)
        
        # Load diagnostic statements
        agg_df = pd.read_csv(self.data_path + 'scp_statements.csv', index_col=0)
        agg_df = agg_df[agg_df.diagnostic == 1]
        
        def aggregate_diagnostic(y_dic):
            tmp = []
            for key in y_dic.keys():
                if key in agg_df.index:
                    tmp.append(agg_df.loc[key].diagnostic_class)
            return list(set(tmp))
        
        # Apply diagnostic superclass
        Y['diagnostic_superclass'] = Y.scp_codes.apply(aggregate_diagnostic)
        
        # Filter out empty diagnostic classes
        Y_filtered = Y[Y.diagnostic_superclass.apply(lambda x: len(x) > 0)]
        
        # Get corresponding X data - FIX THE INDEXING ISSUE
        # Create a mapping from original indices to array positions
        index_to_position = {idx: pos for pos, idx in enumerate(Y.index)}
        valid_positions = [index_to_position[idx] for idx in Y_filtered.index if idx in index_to_position]
        X_filtered = X[valid_positions]
        
        # Get unique classes
        all_classes = []
        for classes in Y_filtered.diagnostic_superclass:
            all_classes.extend(classes)
        self.class_names = list(set(all_classes))
        
        # Encode labels
        self.label_encoder = MultiLabelBinarizer()
        y_encoded = self.label_encoder.fit_transform(Y_filtered.diagnostic_superclass)
        
        return X_filtered, y_encoded, Y_filtered
    
    def create_data_loaders(self, X, y, Y, test_fold=10, batch_size=32, train_ratio=0.8):
        """Create train and test data loaders"""
        print("Creating data loaders...")
        
        # Use the filtered Y dataframe that was passed in
        # Split data using the fold information from the filtered data
        train_mask = []
        test_mask = []
        
        for i, (idx, row) in enumerate(Y.iterrows()):
            if row['strat_fold'] != test_fold:
                train_mask.append(i)
            else:
                test_mask.append(i)
        
        train_mask = np.array(train_mask)
        test_mask = np.array(test_mask)
        
        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]
        
        # Further split training data into train/validation
        n_train = int(len(X_train) * train_ratio)
        indices = np.random.permutation(len(X_train))
        
        X_train_split = X_train[indices[:n_train]]
        X_val_split = X_train[indices[n_train:]]
        y_train_split = y_train[indices[:n_train]]
        y_val_split = y_train[indices[n_train:]]
        
        # Create datasets
        train_dataset = ECGDataset(X_train_split, y_train_split)
        val_dataset = ECGDataset(X_val_split, y_val_split)
        test_dataset = ECGDataset(X_test, y_test)
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        return train_loader, val_loader, test_loader
    
    def get_class_names(self):
        """Get the class names"""
        return self.class_names
    
    def get_label_encoder(self):
        """Get the label encoder"""
        return self.label_encoder
