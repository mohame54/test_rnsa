import torch
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score,
    roc_auc_score, 
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import pickle
from dataclasses import dataclass, asdict
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')


@dataclass
class MetricResults:
    """Container for metric results"""
    accuracy: float
    precision: float
    recall: float
    f1: float
    auc_roc: float
    auc_pr: float
    loss: float
    
    def to_dict(self) -> Dict[str, float]:
        return asdict(self)
    
    def __str__(self) -> str:
        return (f"Accuracy: {self.accuracy:.4f}, Precision: {self.precision:.4f}, "
                f"Recall: {self.recall:.4f}, F1: {self.f1:.4f}, "
                f"AUC-ROC: {self.auc_roc:.4f}, AUC-PR: {self.auc_pr:.4f}, "
                f"Loss: {self.loss:.4f}")


class MetricsTracker:
    """Comprehensive metrics tracking for binary, multiclass, and multilabel classification"""
    
    def __init__(
        self,
        num_classes: int = 2,
        average: str = 'macro',
        task_type: str = 'multilabel',  # 'binary', 'multiclass', or 'multilabel'
        threshold: float = 0.5,  # Threshold for multilabel predictions
        save_predictions: bool = True,
        save_plots: bool = True
    ):
        self.num_classes = num_classes
        self.average = average if task_type != 'binary' else 'binary'
        self.task_type = task_type
        self.threshold = threshold
        self.save_predictions = save_predictions
        self.save_plots = save_plots
        
        # Storage for predictions and targets
        self.reset()
        
        # History for tracking over epochs
        self.train_history = defaultdict(list)
        self.val_history = defaultdict(list)
        self.test_history = defaultdict(list)
    
    def reset(self):
        """Reset accumulated predictions and targets"""
        self.predictions = []
        self.probabilities = []
        self.targets = []
        self.losses = []
    
    def update(
        self, 
        logits: torch.Tensor, 
        targets: torch.Tensor, 
        loss: Optional[torch.Tensor] = None
    ):
        """Update with batch predictions and targets"""
        # Convert to numpy
        if isinstance(logits, torch.Tensor):
            logits = logits.detach().cpu()
        if isinstance(targets, torch.Tensor):
            targets = targets.detach().cpu()
        if loss is not None and isinstance(loss, torch.Tensor):
            loss = loss.detach().cpu()
        
        # Get probabilities and predictions based on task type
        if self.task_type == 'multilabel':
            # Multilabel classification
            probs = torch.sigmoid(logits).numpy()  # Shape: [batch_size, num_classes]
            preds = (probs >= self.threshold).astype(int)
            
            # Store as lists for each sample
            self.predictions.extend(preds.tolist())
            self.probabilities.extend(probs.tolist())
            self.targets.extend(targets.numpy().tolist())
            
        elif self.task_type == 'binary':
            if logits.shape[-1] == 1:
                # Single output for binary classification
                probs = torch.sigmoid(logits).squeeze(-1).numpy()
                preds = (probs >= 0.5).astype(int)
            else:
                # Two outputs for binary classification
                probs = torch.softmax(logits, dim=-1)[:, 1].numpy()  # Positive class probability
                preds = torch.argmax(logits, dim=-1).numpy()
            
            self.predictions.extend(preds)
            self.probabilities.extend(probs)
            self.targets.extend(targets.numpy())
            
        else:
            # Multiclass
            probs = torch.softmax(logits, dim=-1).numpy()
            preds = torch.argmax(logits, dim=-1).numpy()
            
            self.predictions.extend(preds)
            self.probabilities.extend(probs)
            self.targets.extend(targets.numpy())
        
        if loss is not None:
            self.losses.extend([loss.item()] * len(targets))
    
    def compute_metrics(self) -> MetricResults:
        """Compute all metrics from accumulated predictions"""
        if len(self.predictions) == 0:
            raise ValueError("No predictions to compute metrics from")
        
        predictions = np.array(self.predictions)
        targets = np.array(self.targets)
        
        if self.task_type == 'multilabel':
            # Multilabel classification metrics
            # Subset accuracy (exact match)
            accuracy = accuracy_score(targets, predictions)
            
            # Micro/macro averaged metrics
            precision = precision_score(targets, predictions, average=self.average, zero_division=0)
            recall = recall_score(targets, predictions, average=self.average, zero_division=0)
            f1 = f1_score(targets, predictions, average=self.average, zero_division=0)
            
            # AUC metrics for multilabel
            probabilities = np.array(self.probabilities)
            try:
                # Check if we have valid probabilities for AUC calculation
                if targets.sum() > 0 and targets.sum() < targets.size:  # Not all zeros or all ones
                    auc_roc = roc_auc_score(targets, probabilities, average=self.average)
                else:
                    auc_roc = 0.0
                
                # Average precision (area under PR curve) for multilabel
                from sklearn.metrics import average_precision_score
                auc_pr = average_precision_score(targets, probabilities, average=self.average)
            except (ValueError, Exception):
                auc_roc = 0.0
                auc_pr = 0.0
                
        elif self.task_type == 'binary':
            accuracy = accuracy_score(targets, predictions)
            precision = precision_score(targets, predictions, average='binary', zero_division=0)
            recall = recall_score(targets, predictions, average='binary', zero_division=0)
            f1 = f1_score(targets, predictions, average='binary', zero_division=0)
            
            # AUC metrics
            probabilities = np.array(self.probabilities)
            if len(np.unique(targets)) > 1:  # Ensure both classes are present
                auc_roc = roc_auc_score(targets, probabilities)
                precision_curve, recall_curve, _ = precision_recall_curve(targets, probabilities)
                auc_pr = np.trapz(precision_curve, recall_curve)
            else:
                auc_roc = 0.0
                auc_pr = 0.0
                
        else:
            # Multiclass
            accuracy = accuracy_score(targets, predictions)
            precision = precision_score(targets, predictions, average=self.average, zero_division=0)
            recall = recall_score(targets, predictions, average=self.average, zero_division=0)
            f1 = f1_score(targets, predictions, average=self.average, zero_division=0)
            
            # Multiclass AUC
            if len(np.unique(targets)) > 1:
                probabilities = np.array(self.probabilities)
                if probabilities.ndim == 1:
                    # If only positive class probabilities stored, can't compute multiclass AUC
                    auc_roc = 0.0
                else:
                    auc_roc = roc_auc_score(targets, probabilities, multi_class='ovr', average=self.average)
                auc_pr = 0.0  # PR AUC not typically used for multiclass
            else:
                auc_roc = 0.0
                auc_pr = 0.0
        
        # Average loss
        loss = np.mean(self.losses) if self.losses else 0.0
        
        return MetricResults(
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1=f1,
            auc_roc=auc_roc,
            auc_pr=auc_pr,
            loss=loss
        )
    
    def save_epoch_metrics(self, metrics: MetricResults, phase: str = 'train'):
        """Save metrics for an epoch"""
        history = getattr(self, f"{phase}_history")
        for key, value in metrics.to_dict().items():
            history[key].append(value)
    
    def get_best_metrics(self, phase: str = 'val', metric: str = 'auc_roc') -> Tuple[MetricResults, int]:
        """Get best metrics and epoch for a given phase and metric"""
        history = getattr(self, f"{phase}_history")
        if metric not in history or len(history[metric]) == 0:
            raise ValueError(f"No {metric} history found for {phase}")
        
        if metric in ['loss']:
            # Lower is better
            best_idx = np.argmin(history[metric])
        else:
            # Higher is better
            best_idx = np.argmax(history[metric])
        
        best_metrics = MetricResults(
            accuracy=history['accuracy'][best_idx],
            precision=history['precision'][best_idx],
            recall=history['recall'][best_idx],
            f1=history['f1'][best_idx],
            auc_roc=history['auc_roc'][best_idx],
            auc_pr=history['auc_pr'][best_idx],
            loss=history['loss'][best_idx]
        )
        
        return best_metrics, best_idx
    
    def plot_training_curves(self, save_path: Optional[str] = None, show: bool = True):
        """Plot training and validation curves"""
        metrics_to_plot = ['loss', 'accuracy', 'auc_roc', 'f1']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, metric in enumerate(metrics_to_plot):
            ax = axes[i]
            
            if metric in self.train_history and len(self.train_history[metric]) > 0:
                epochs = range(1, len(self.train_history[metric]) + 1)
                ax.plot(epochs, self.train_history[metric], 'b-', label=f'Train {metric}', linewidth=2)
            
            if metric in self.val_history and len(self.val_history[metric]) > 0:
                epochs = range(1, len(self.val_history[metric]) + 1)
                ax.plot(epochs, self.val_history[metric], 'r-', label=f'Val {metric}', linewidth=2)
            
            ax.set_title(f'{metric.replace("_", " ").title()} Over Epochs')
            ax.set_xlabel('Epoch')
            ax.set_ylabel(metric.replace("_", " ").title())
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training curves saved to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_confusion_matrix(self, save_path: Optional[str] = None, show: bool = True):
        """Plot confusion matrix"""
        if len(self.predictions) == 0:
            print("No predictions available for confusion matrix")
            return
        
        predictions = np.array(self.predictions)
        targets = np.array(self.targets)
        
        cm = confusion_matrix(targets, predictions)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=range(self.num_classes),
                    yticklabels=range(self.num_classes))
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_roc_curve(self, save_path: Optional[str] = None, show: bool = True):
        """Plot ROC curve for binary classification"""
        if self.task_type != 'binary' or len(self.predictions) == 0:
            print("ROC curve only available for binary classification with predictions")
            return
        
        targets = np.array(self.targets)
        probabilities = np.array(self.probabilities)
        
        if len(np.unique(targets)) < 2:
            print("ROC curve requires both classes to be present")
            return
        
        fpr, tpr, _ = roc_curve(targets, probabilities)
        auc = roc_auc_score(targets, probabilities)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC Curve (AUC = {auc:.3f})')
        plt.plot([0, 1], [0, 1], 'r--', linewidth=1, label='Random Classifier')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC curve saved to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_precision_recall_curve(self, save_path: Optional[str] = None, show: bool = True):
        """Plot precision-recall curve for binary classification"""
        if self.task_type != 'binary' or len(self.predictions) == 0:
            print("PR curve only available for binary classification with predictions")
            return
        
        targets = np.array(self.targets)
        probabilities = np.array(self.probabilities)
        
        if len(np.unique(targets)) < 2:
            print("PR curve requires both classes to be present")
            return
        
        precision, recall, _ = precision_recall_curve(targets, probabilities)
        auc_pr = np.trapz(precision, recall)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, 'b-', linewidth=2, label=f'PR Curve (AUC = {auc_pr:.3f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"PR curve saved to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def save_predictions(self, save_path: str):
        """Save predictions and targets"""
        data = {
            'predictions': self.predictions,
            'probabilities': self.probabilities,
            'targets': self.targets,
            'losses': self.losses
        }
        
        with open(save_path, 'wb') as f:
            pickle.dump(data, f)
        print(f"Predictions saved to {save_path}")
    
    def load_predictions(self, load_path: str):
        """Load predictions and targets"""
        with open(load_path, 'rb') as f:
            data = pickle.load(f)
        
        self.predictions = data['predictions']
        self.probabilities = data['probabilities']
        self.targets = data['targets']
        self.losses = data.get('losses', [])
        print(f"Predictions loaded from {load_path}")
    
    def save_history(self, save_path: str):
        """Save training history"""
        history = {
            'train': dict(self.train_history),
            'val': dict(self.val_history),
            'test': dict(self.test_history)
        }
        
        with open(save_path, 'w') as f:
            json.dump(history, f, indent=2)
        print(f"Training history saved to {save_path}")
    
    def load_history(self, load_path: str):
        """Load training history"""
        with open(load_path, 'r') as f:
            history = json.load(f)
        
        self.train_history = defaultdict(list, history['train'])
        self.val_history = defaultdict(list, history['val'])
        self.test_history = defaultdict(list, history.get('test', {}))
        print(f"Training history loaded from {load_path}")
    
    def generate_report(self, save_path: Optional[str] = None) -> str:
        """Generate a comprehensive classification report"""
        if len(self.predictions) == 0:
            return "No predictions available for report generation"
        
        predictions = np.array(self.predictions)
        targets = np.array(self.targets)
        
        # Get current metrics
        metrics = self.compute_metrics()
        
        # Generate classification report
        class_report = classification_report(targets, predictions, zero_division=0)
        
        # Create comprehensive report
        report = f"""
=== CLASSIFICATION REPORT ===

Overall Metrics:
{metrics}

Detailed Classification Report:
{class_report}

Confusion Matrix:
{confusion_matrix(targets, predictions)}
"""
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report)
            print(f"Report saved to {save_path}")
        
        return report
    
    def create_summary_plots(self, output_dir: str):
        """Create all summary plots and save them"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Training curves
        if len(self.train_history['loss']) > 0 or len(self.val_history['loss']) > 0:
            self.plot_training_curves(
                save_path=output_dir / 'training_curves.png',
                show=False
            )
        
        # Confusion matrix
        if len(self.predictions) > 0:
            self.plot_confusion_matrix(
                save_path=output_dir / 'confusion_matrix.png',
                show=False
            )
        
        # ROC curve
        if self.task_type == 'binary' and len(self.predictions) > 0:
            self.plot_roc_curve(
                save_path=output_dir / 'roc_curve.png',
                show=False
            )
            
            self.plot_precision_recall_curve(
                save_path=output_dir / 'pr_curve.png',
                show=False
            )
        
        print(f"All plots saved to {output_dir}")


class EarlyStopping:
    """Early stopping utility class"""
    
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 1e-4,
        metric: str = 'auc_roc',
        mode: str = 'max',
        restore_best_weights: bool = True
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.metric = metric
        self.mode = mode
        self.restore_best_weights = restore_best_weights
        
        self.best_score = None
        self.best_epoch = 0
        self.wait = 0
        self.stopped_epoch = 0
        self.best_weights = None
        
        if mode == 'max':
            self.monitor_op = np.greater
            self.min_delta *= 1
        else:
            self.monitor_op = np.less
            self.min_delta *= -1
    
    def __call__(self, current_score: float, model_state_dict: dict = None, epoch: int = 0) -> bool:
        """
        Check if training should be stopped
        
        Returns:
            True if training should be stopped, False otherwise
        """
        if self.best_score is None:
            self.best_score = current_score
            self.best_epoch = epoch
            if model_state_dict is not None:
                self.best_weights = model_state_dict.copy()
            return False
        
        if self.monitor_op(current_score - self.min_delta, self.best_score):
            self.best_score = current_score
            self.best_epoch = epoch
            self.wait = 0
            if model_state_dict is not None:
                self.best_weights = model_state_dict.copy()
        else:
            self.wait += 1
            
        if self.wait >= self.patience:
            self.stopped_epoch = epoch
            return True
        
        return False
    
    def get_best_weights(self):
        """Get the best model weights"""
        return self.best_weights

