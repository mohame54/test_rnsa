#!/usr/bin/env python3
"""
Comprehensive training script with Hugging Face Accelerate support
Supports DDP, single GPU, mixed precision, and gradient normalization
"""

import os
import sys
import argparse
import logging
import warnings
from pathlib import Path
from typing import Dict, Optional, Tuple, Any
import json
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
from tqdm.auto import tqdm

# Hugging Face Accelerate
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.logging import get_logger
from accelerate.utils import set_seed, ProjectConfiguration

# Transformers for optimizers and schedulers
from transformers import (
    get_linear_schedule_with_warmup,
    get_cosine_schedule_with_warmup,
    get_polynomial_decay_schedule_with_warmup,
    get_constant_schedule_with_warmup
)

# Weights & Biases
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("Warning: wandb not available. Install with: pip install wandb")

# Local imports
from config import Config, load_config_with_overrides
from dataset import create_data_splits, create_dataloaders, create_cross_validation_splits
from models import MainModel, MainConfig, UNetConfig
from metrics import MetricsTracker, EarlyStopping, compute_class_weights

# Suppress warnings
warnings.filterwarnings('ignore')
logging.getLogger("transformers").setLevel(logging.ERROR)

# Setup logger
logger = get_logger(__name__)


class FocalLoss(nn.Module):
    """Focal Loss for addressing class imbalance"""
    
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class LabelSmoothingCrossEntropy(nn.Module):
    """Cross entropy with label smoothing"""
    
    def __init__(self, smoothing: float = 0.1):
        super().__init__()
        self.smoothing = smoothing
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        confidence = 1. - self.smoothing
        log_probs = F.log_softmax(inputs, dim=-1)
        nll_loss = -log_probs.gather(dim=-1, index=targets.unsqueeze(1))
        nll_loss = nll_loss.squeeze(1)
        smooth_loss = -log_probs.mean(dim=-1)
        loss = confidence * nll_loss + self.smoothing * smooth_loss
        return loss.mean()


class MultilabelFocalLoss(nn.Module):
    """Focal Loss for multilabel classification"""
    
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Apply sigmoid to get probabilities
        probs = torch.sigmoid(inputs)
        
        # Compute binary cross entropy
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        
        # Compute focal weight
        pt = torch.where(targets == 1, probs, 1 - probs)
        focal_weight = self.alpha * (1 - pt) ** self.gamma
        
        # Apply focal weight
        focal_loss = focal_weight * bce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class AsymmetricLoss(nn.Module):
    """Asymmetric Loss for multilabel classification with class imbalance"""
    
    def __init__(self, gamma_neg: float = 4, gamma_pos: float = 1, clip: float = 0.05, eps: float = 1e-8):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Sigmoid and clipping
        probs = torch.sigmoid(inputs)
        probs = torch.clamp(probs, self.eps, 1 - self.eps)
        
        # Asymmetric focusing
        pt_pos = probs
        pt_neg = 1 - probs
        
        # Asymmetric clipping
        if self.clip is not None and self.clip > 0:
            pt_neg = (pt_neg + self.clip).clamp(max=1)
        
        # Asymmetric focusing weights
        weight_pos = (1 - pt_pos) ** self.gamma_pos
        weight_neg = pt_neg ** self.gamma_neg
        
        # Compute loss
        loss_pos = -targets * weight_pos * torch.log(pt_pos)
        loss_neg = -(1 - targets) * weight_neg * torch.log(pt_neg)
        
        return (loss_pos + loss_neg).mean()


def get_loss_function(config: Config, task_type: str = 'multilabel') -> nn.Module:
    """Get loss function based on config and task type"""
    if task_type == 'multilabel':
        # Multilabel classification losses
        if config.training.loss_function == 'bce':
            if config.training.class_weights is not None:
                weights = torch.tensor(config.training.class_weights, dtype=torch.float32)
                return nn.BCEWithLogitsLoss(pos_weight=weights)
            else:
                return nn.BCEWithLogitsLoss()
        elif config.training.loss_function == 'focal':
            return MultilabelFocalLoss(
                alpha=config.training.focal_alpha,
                gamma=config.training.focal_gamma
            )
        elif config.training.loss_function == 'asymmetric':
            return AsymmetricLoss()
        else:
            # Default to BCE for multilabel
            return nn.BCEWithLogitsLoss()
    else:
        # Single-label classification losses
        if config.training.loss_function == 'cross_entropy':
            if config.training.class_weights is not None:
                weights = torch.tensor(config.training.class_weights, dtype=torch.float32)
                return nn.CrossEntropyLoss(weight=weights)
            else:
                return nn.CrossEntropyLoss()
        elif config.training.loss_function == 'focal':
            return FocalLoss(
                alpha=config.training.focal_alpha,
                gamma=config.training.focal_gamma
            )
        elif config.training.loss_function == 'label_smoothing':
            return LabelSmoothingCrossEntropy(smoothing=config.training.label_smoothing)
        else:
            raise ValueError(f"Unknown loss function: {config.training.loss_function}")


def get_optimizer(model: nn.Module, config: Config) -> torch.optim.Optimizer:
    """Get optimizer based on config"""
    if config.training.optimizer.lower() == 'adamw':
        return torch.optim.AdamW(
            model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
            betas=(config.training.adam_beta1, config.training.adam_beta2),
            eps=config.training.adam_epsilon
        )
    elif config.training.optimizer.lower() == 'adam':
        return torch.optim.Adam(
            model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
            betas=(config.training.adam_beta1, config.training.adam_beta2),
            eps=config.training.adam_epsilon
        )
    elif config.training.optimizer.lower() == 'sgd':
        return torch.optim.SGD(
            model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
            momentum=0.9
        )
    else:
        raise ValueError(f"Unknown optimizer: {config.training.optimizer}")


def get_scheduler(optimizer: torch.optim.Optimizer, config: Config, num_training_steps: int):
    """Get learning rate scheduler based on config"""
    if config.training.scheduler_type == 'linear':
        return get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=config.training.warmup_steps,
            num_training_steps=num_training_steps
        )
    elif config.training.scheduler_type == 'cosine':
        return get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=config.training.warmup_steps,
            num_training_steps=num_training_steps
        )
    elif config.training.scheduler_type == 'polynomial':
        return get_polynomial_decay_schedule_with_warmup(
            optimizer,
            num_warmup_steps=config.training.warmup_steps,
            num_training_steps=num_training_steps,
            power=2.0
        )
    elif config.training.scheduler_type == 'constant':
        return get_constant_schedule_with_warmup(
            optimizer,
            num_warmup_steps=config.training.warmup_steps
        )
    else:
        raise ValueError(f"Unknown scheduler type: {config.training.scheduler_type}")


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    criterion: nn.Module,
    metrics_tracker: MetricsTracker,
    accelerator: Accelerator,
    config: Config,
    epoch: int
) -> Dict[str, float]:
    """Train for one epoch"""
    model.train()
    metrics_tracker.reset()
    
    total_loss = 0.0
    num_batches = len(dataloader)
    
    progress_bar = tqdm(
        dataloader, 
        desc=f"Training Epoch {epoch+1}",
        disable=not accelerator.is_local_main_process
    )
    
    for step, batch in enumerate(progress_bar):
        # Forward pass
        outputs = model(
            pixel_values=batch['pixel_values'],
            conditional=batch.get('conditional')
        )
        
        # Compute loss
        loss = criterion(outputs, batch['labels'])
        
        # Gradient accumulation
        loss = loss / config.training.gradient_accumulation_steps
        
        # Backward pass
        accelerator.backward(loss)
        
        # Update metrics
        metrics_tracker.update(outputs, batch['labels'], loss * config.training.gradient_accumulation_steps)
        
        # Gradient clipping and optimizer step
        if (step + 1) % config.training.gradient_accumulation_steps == 0:
            if config.training.max_grad_norm > 0:
                accelerator.clip_grad_norm_(model.parameters(), config.training.max_grad_norm)
            
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            optimizer.zero_grad()
        
        total_loss += loss.item()
        
        # Update progress bar
        if accelerator.is_local_main_process:
            current_lr = optimizer.param_groups[0]['lr']
            progress_bar.set_postfix({
                'loss': f"{total_loss / (step + 1):.4f}",
                'lr': f"{current_lr:.2e}"
            })
        
        # Log to wandb
        if (step + 1) % config.training.logging_steps == 0 and accelerator.is_local_main_process:
            step_metrics = {
                'train/step_loss': loss.item() * config.training.gradient_accumulation_steps,
                'train/learning_rate': optimizer.param_groups[0]['lr'],
                'train/epoch': epoch,
                'train/step': step
            }
            
            if WANDB_AVAILABLE and wandb.run is not None:
                wandb.log(step_metrics)
    
    # Compute epoch metrics
    epoch_metrics = metrics_tracker.compute_metrics()
    
    return {
        'loss': total_loss / num_batches * config.training.gradient_accumulation_steps,
        **epoch_metrics.to_dict()
    }


def evaluate_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    metrics_tracker: MetricsTracker,
    accelerator: Accelerator,
    phase: str = 'val'
) -> Dict[str, float]:
    """Evaluate for one epoch"""
    model.eval()
    metrics_tracker.reset()
    
    total_loss = 0.0
    num_batches = len(dataloader)
    
    progress_bar = tqdm(
        dataloader, 
        desc=f"Evaluating {phase}",
        disable=not accelerator.is_local_main_process
    )
    
    with torch.no_grad():
        for batch in progress_bar:
            # Forward pass
            outputs = model(
                pixel_values=batch['pixel_values'],
                conditional=batch.get('conditional')
            )
            
            # Compute loss
            loss = criterion(outputs, batch['labels'])
            
            # Update metrics
            metrics_tracker.update(outputs, batch['labels'], loss)
            total_loss += loss.item()
            
            # Update progress bar
            if accelerator.is_local_main_process:
                progress_bar.set_postfix({
                    'loss': f"{total_loss / (len(progress_bar.iterable) if hasattr(progress_bar, 'iterable') else 1):.4f}"
                })
    
    # Compute epoch metrics
    epoch_metrics = metrics_tracker.compute_metrics()
    
    return {
        'loss': total_loss / num_batches,
        **epoch_metrics.to_dict()
    }


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    epoch: int,
    metrics: Dict[str, float],
    config: Config,
    accelerator: Accelerator,
    checkpoint_dir: Path,
    is_best: bool = False
):
    """Save model checkpoint"""
    if not accelerator.is_local_main_process:
        return
    
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Prepare checkpoint data
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': accelerator.get_state_dict(model),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
        'config': config.to_dict()
    }
    
    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
    
    # Save regular checkpoint
    checkpoint_path = checkpoint_dir / f'checkpoint_epoch_{epoch+1}.pt'
    torch.save(checkpoint, checkpoint_path)
    
    # Save best checkpoint
    if is_best:
        best_path = checkpoint_dir / 'best_model.pt'
        torch.save(checkpoint, best_path)
        logger.info(f"Best model saved to {best_path}")
    
    # Clean up old checkpoints if save_total_limit is set
    if config.training.save_total_limit > 0:
        checkpoints = list(checkpoint_dir.glob('checkpoint_epoch_*.pt'))
        if len(checkpoints) > config.training.save_total_limit:
            checkpoints.sort(key=lambda x: x.stat().st_mtime)
            for old_checkpoint in checkpoints[:-config.training.save_total_limit]:
                old_checkpoint.unlink()


def setup_logging_and_wandb(config: Config, accelerator: Accelerator):
    """Setup logging and wandb"""
    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    
    # Setup wandb
    if accelerator.is_local_main_process and WANDB_AVAILABLE and "wandb" in config.training.report_to:
        wandb_config = {
            'project': config.experiment.wandb_project,
            'entity': config.experiment.wandb_entity,
            'name': config.experiment.run_name or config.experiment.experiment_name,
            'tags': config.experiment.tags,
            'notes': config.experiment.notes,
            'config': config.to_dict()
        }
        
        if config.experiment.wandb_api_key:
            os.environ['WANDB_API_KEY'] = config.experiment.wandb_api_key
        
        wandb.init(**wandb_config)


def train_model(config: Config, accelerator: Accelerator) -> Dict[str, Any]:
    """Main training function"""
    
    # Setup logging and wandb
    setup_logging_and_wandb(config, accelerator)
    
    # Set random seeds
    set_seed(config.training.seed)
    
    # Load data
    logger.info("Loading data...")
    df = pd.read_csv(config.data.csv_file)
    
    if config.data.use_cross_validation:
        # Cross-validation training
        cv_splits = create_cross_validation_splits(
            df,
            label_col=config.data.label_col,
            n_splits=config.data.cv_folds,
            random_state=config.data.random_state
        )
        
        cv_results = []
        for fold, (train_df, val_df) in enumerate(cv_splits):
            logger.info(f"\n=== Cross-Validation Fold {fold+1}/{config.data.cv_folds} ===")
            fold_config = config
            fold_config.experiment.run_name = f"{config.experiment.experiment_name}_fold_{fold+1}"
            
            fold_result = train_single_fold(fold_config, accelerator, train_df, val_df, None, fold)
            cv_results.append(fold_result)
        
        return {'cv_results': cv_results}
    
    else:
        # Single training run
        train_df, val_df, test_df = create_data_splits(
            df,
            label_col=config.data.label_col,
            test_size=config.data.test_size,
            val_size=config.data.val_size,
            random_state=config.data.random_state,
            stratify=config.data.stratify
        )
        
        return train_single_fold(config, accelerator, train_df, val_df, test_df)


def train_single_fold(
    config: Config,
    accelerator: Accelerator,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame] = None,
    fold: Optional[int] = None
) -> Dict[str, Any]:
    """Train a single fold or full model"""
    
    # Create dataloaders
    logger.info("Creating dataloaders...")
    dataloaders = create_dataloaders(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        root_dir=config.data.root_dir,
        batch_size=config.data.batch_size,
        num_workers=config.data.num_workers,
        num_slices=config.data.num_slices,
        image_size=config.data.image_size,
        use_windowing=config.data.use_windowing,
        enhance_images=config.data.enhance_images,
        cache_processed=config.data.cache_processed,
        label_col=config.data.label_col,
        series_col=config.data.series_col
    )
    
    # Determine task type from dataset
    sample_dataset = create_dataloaders(
        train_df=train_df[:1],  # Just one sample to check
        val_df=val_df[:1],
        test_df=None,
        root_dir=config.data.root_dir,
        batch_size=1,
        num_workers=0,
        num_slices=config.data.num_slices,
        image_size=config.data.image_size,
        use_windowing=config.data.use_windowing,
        enhance_images=False,
        cache_processed=False,
        label_col=config.data.label_col,
        series_col=config.data.series_col
    )
    
    sample_batch = next(iter(sample_dataset['train']))
    sample_labels = sample_batch['labels']
    
    # Determine if multilabel based on label shape and values
    if len(sample_labels.shape) > 1 and sample_labels.shape[1] > 1:
        task_type = 'multilabel'
        num_classes = sample_labels.shape[1]
    elif sample_labels.dtype == torch.float32:
        task_type = 'multilabel'
        num_classes = sample_labels.shape[1] if len(sample_labels.shape) > 1 else 1
    else:
        # Single label task
        unique_labels = train_df[config.data.label_col].nunique()
        if unique_labels == 2:
            task_type = 'binary'
        else:
            task_type = 'multiclass'
        num_classes = unique_labels
    
    logger.info(f"Detected task type: {task_type} with {num_classes} classes")
    
    # Compute class weights if needed
    if config.training.class_weights is None and task_type != 'multilabel':
        targets = train_df[config.data.label_col].values
        if isinstance(targets[0], str):
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            targets = le.fit_transform(targets)
        
        class_weights = compute_class_weights(targets, method='balanced')
        config.training.class_weights = class_weights.tolist()
        logger.info(f"Computed class weights: {config.training.class_weights}")
    elif task_type == 'multilabel':
        # For multilabel, compute positive class weights
        sample_full_dataset = create_dataloaders(
            train_df=train_df,
            val_df=val_df[:1],
            test_df=None,
            root_dir=config.data.root_dir,
            batch_size=32,
            num_workers=0,
            num_slices=config.data.num_slices,
            image_size=config.data.image_size,
            use_windowing=config.data.use_windowing,
            enhance_images=False,
            cache_processed=False,
            label_col=config.data.label_col,
            series_col=config.data.series_col
        )
        
        # Calculate positive class frequencies
        total_positives = torch.zeros(num_classes)
        total_samples = 0
        
        for batch in sample_full_dataset['train']:
            labels = batch['labels']
            total_positives += labels.sum(dim=0)
            total_samples += labels.shape[0]
        
        # Compute positive weights (inverse frequency)
        pos_frequencies = total_positives / total_samples
        pos_weights = (1 - pos_frequencies) / (pos_frequencies + 1e-8)
        config.training.class_weights = pos_weights.tolist()
        logger.info(f"Computed positive class weights: {config.training.class_weights}")
    
    # Create model
    logger.info("Creating model...")
    
    # Get number of classes from data
    num_classes = len(train_df[config.data.label_col].unique())
    
    # Create model configs
    main_config = MainConfig(
        base_model_id=config.model.base_model_id,
        trust_remote_code=config.model.trust_remote_code,
        num_labels=num_classes,
        head_type=config.model.head_type,
        head_hidden_sizes=config.model.head_hidden_sizes,
        head_activation=config.model.head_activation,
        head_dropout=config.model.head_dropout,
        pooling=config.model.pooling,
        freeze_base=config.model.freeze_base,
        feature_dim=config.model.feature_dim,
        use_unet_features=config.model.use_unet_features,
        unet_feature_weight=config.model.unet_feature_weight,
        combine_method=config.model.combine_method
    )
    
    unet_config = UNetConfig(
        in_channels=config.unet.in_channels,
        out_channels=config.unet.out_channels,
        base_channels=config.unet.base_channels,
        channel_multipliers=config.unet.channel_multipliers,
        attention_resolutions=config.unet.attention_resolutions,
        block_depth=config.unet.block_depth,
        activation=config.unet.activation,
        use_attention=config.unet.use_attention,
        use_conv_in_downsample=config.unet.use_conv_in_downsample,
        use_conv_in_upsample=config.unet.use_conv_in_upsample,
        dropout=config.unet.dropout,
        input_resolution=config.unet.input_resolution,
        cond_input_dim=config.unet.cond_input_dim,
        cond_embd_dim=config.unet.cond_embd_dim
    )
    
    model = MainModel(main_config, unet_config)
    
    # Create optimizer, scheduler, and loss function
    optimizer = get_optimizer(model, config)
    criterion = get_loss_function(config, task_type)
    
    # Calculate total training steps
    num_training_steps = len(dataloaders['train']) * config.training.num_epochs // config.training.gradient_accumulation_steps
    scheduler = get_scheduler(optimizer, config, num_training_steps)
    
    # Prepare everything with accelerator
    model, optimizer, scheduler, train_dataloader, val_dataloader = accelerator.prepare(
        model, optimizer, scheduler, dataloaders['train'], dataloaders['val']
    )
    
    if test_df is not None:
        test_dataloader = accelerator.prepare(dataloaders['test'])
    else:
        test_dataloader = None
    
    # Initialize metrics tracking
    train_tracker = MetricsTracker(num_classes=num_classes, task_type=task_type)
    val_tracker = MetricsTracker(num_classes=num_classes, task_type=task_type)
    test_tracker = MetricsTracker(num_classes=num_classes, task_type=task_type) if test_dataloader else None
    
    # Initialize early stopping
    early_stopping = None
    if config.training.early_stopping:
        early_stopping = EarlyStopping(
            patience=config.training.patience,
            min_delta=config.training.min_delta,
            metric=config.training.metric_for_best_model,
            mode='max' if config.training.greater_is_better else 'min',
            restore_best_weights=config.training.load_best_model_at_end
        )
    
    # Setup output directories
    output_dir = Path(config.experiment.output_dir)
    if fold is not None:
        output_dir = output_dir / f"fold_{fold+1}"
    
    checkpoint_dir = output_dir / "checkpoints"
    metrics_dir = output_dir / "metrics"
    
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    
    # Save config
    if accelerator.is_local_main_process:
        config.save(output_dir / "config.yaml")
    
    # Training loop
    logger.info(f"Starting training for {config.training.num_epochs} epochs...")
    
    best_metric = -float('inf') if config.training.greater_is_better else float('inf')
    best_epoch = 0
    
    for epoch in range(config.training.num_epochs):
        logger.info(f"\nEpoch {epoch+1}/{config.training.num_epochs}")
        
        # Training
        train_metrics = train_epoch(
            model, train_dataloader, optimizer, scheduler, criterion,
            train_tracker, accelerator, config, epoch
        )
        
        # Validation
        val_metrics = evaluate_epoch(
            model, val_dataloader, criterion, val_tracker, accelerator, 'val'
        )
        
        # Save metrics to trackers
        if accelerator.is_local_main_process:
            train_tracker.save_epoch_metrics(
                train_tracker.compute_metrics(), 'train'
            )
            val_tracker.save_epoch_metrics(
                val_tracker.compute_metrics(), 'val'
            )
        
        # Log metrics
        if accelerator.is_local_main_process:
            logger.info(f"Train metrics: {train_metrics}")
            logger.info(f"Val metrics: {val_metrics}")
            
            # Log to wandb
            if WANDB_AVAILABLE and wandb.run is not None:
                log_dict = {}
                for key, value in train_metrics.items():
                    log_dict[f'train/{key}'] = value
                for key, value in val_metrics.items():
                    log_dict[f'val/{key}'] = value
                log_dict['epoch'] = epoch
                wandb.log(log_dict)
        
        # Check if this is the best model
        current_metric = val_metrics[config.training.metric_for_best_model]
        is_best = False
        
        if config.training.greater_is_better:
            if current_metric > best_metric:
                best_metric = current_metric
                best_epoch = epoch
                is_best = True
        else:
            if current_metric < best_metric:
                best_metric = current_metric
                best_epoch = epoch
                is_best = True
        
        # Save checkpoint
        if accelerator.is_local_main_process and config.training.save_strategy == 'epoch':
            save_checkpoint(
                model, optimizer, scheduler, epoch, val_metrics,
                config, accelerator, checkpoint_dir, is_best
            )
        
        # Early stopping check
        if early_stopping is not None:
            should_stop = early_stopping(
                current_metric,
                accelerator.get_state_dict(model),
                epoch
            )
            
            if should_stop:
                logger.info(f"Early stopping triggered at epoch {epoch+1}")
                logger.info(f"Best metric {config.training.metric_for_best_model}: {best_metric:.4f} at epoch {best_epoch+1}")
                break
    
    # Final evaluation
    logger.info("\nTraining completed. Running final evaluation...")
    
    # Load best model if early stopping was used
    if early_stopping is not None and early_stopping.best_weights is not None:
        model.load_state_dict(early_stopping.best_weights)
        logger.info("Loaded best model weights for final evaluation")
    
    # Final validation evaluation
    final_val_metrics = evaluate_epoch(
        model, val_dataloader, criterion, val_tracker, accelerator, 'val'
    )
    
    results = {
        'best_epoch': best_epoch,
        'best_metric': best_metric,
        'final_val_metrics': final_val_metrics,
        'train_history': dict(train_tracker.train_history),
        'val_history': dict(val_tracker.val_history)
    }
    
    # Test evaluation if available
    if test_dataloader is not None:
        test_metrics = evaluate_epoch(
            model, test_dataloader, criterion, test_tracker, accelerator, 'test'
        )
        results['test_metrics'] = test_metrics
        results['test_history'] = dict(test_tracker.test_history)
        
        if accelerator.is_local_main_process:
            logger.info(f"Test metrics: {test_metrics}")
    
    # Save final results and plots
    if accelerator.is_local_main_process:
        # Save metrics history
        train_tracker.save_history(metrics_dir / "train_history.json")
        val_tracker.save_history(metrics_dir / "val_history.json")
        if test_tracker is not None:
            test_tracker.save_history(metrics_dir / "test_history.json")
        
        # Create plots
        train_tracker.create_summary_plots(metrics_dir / "train")
        val_tracker.create_summary_plots(metrics_dir / "val")
        if test_tracker is not None:
            test_tracker.create_summary_plots(metrics_dir / "test")
        
        # Save final results
        with open(output_dir / "results.json", 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Results saved to {output_dir}")
    
    return results


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Train RNSA Classification Model")
    
    # Config and data arguments
    parser.add_argument("--config", type=str, help="Path to config file")
    parser.add_argument("--data_dir", type=str, help="Path to data directory")
    parser.add_argument("--csv_file", type=str, help="Path to CSV file with labels")
    parser.add_argument("--output_dir", type=str, help="Output directory")
    
    # Training arguments
    parser.add_argument("--num_epochs", type=int, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, help="Batch size")
    parser.add_argument("--learning_rate", type=float, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, help="Weight decay")
    parser.add_argument("--mixed_precision", type=str, choices=['no', 'fp16', 'bf16'], help="Mixed precision")
    parser.add_argument("--gradient_accumulation_steps", type=int, help="Gradient accumulation steps")
    
    # Experiment arguments
    parser.add_argument("--project_name", type=str, help="Project name")
    parser.add_argument("--run_name", type=str, help="Run name")
    parser.add_argument("--debug", action="store_true", help="Debug mode")
    
    args = parser.parse_args()
    
    # Load config
    config = load_config_with_overrides(
        config_path=args.config,
        args=args
    )
    
    # Use debug config if specified
    if args.debug:
        from config import get_debug_config
        config = get_debug_config()
        config.update_from_args(args)
        logger.info("Using debug configuration")
    
    # Initialize accelerator
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    project_config = ProjectConfiguration(
        project_dir=config.experiment.output_dir,
        logging_dir=config.experiment.logging_dir
    )
    
    accelerator = Accelerator(
        mixed_precision=config.training.mixed_precision,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        log_with=config.training.report_to,
        project_config=project_config,
        kwargs_handlers=[ddp_kwargs]
    )
    
    # Train model
    results = train_model(config, accelerator)
    
    if accelerator.is_local_main_process:
        logger.info("Training completed successfully!")
        if 'cv_results' in results:
            logger.info("Cross-validation results:")
            for i, result in enumerate(results['cv_results']):
                logger.info(f"  Fold {i+1}: {result['final_val_metrics']}")
        else:
            logger.info(f"Final results: {results['final_val_metrics']}")


if __name__ == "__main__":
    main()
