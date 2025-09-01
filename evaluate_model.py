#!/usr/bin/env python3
"""
Model evaluation script for saved checkpoints
"""

import argparse
import logging
from pathlib import Path
import torch
import pandas as pd
import numpy as np
from typing import Dict, Any

from config import Config
from dataset import create_dataloaders, create_data_splits
from models import MainModel, MainConfig, UNetConfig
from metrics import MetricsTracker


def load_model_from_checkpoint(checkpoint_path: str, device: str = 'cuda') -> tuple:
    """Load model from checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Load config
    config_dict = checkpoint['config']
    config = Config.from_dict(config_dict)
    
    # Create model
    main_config = MainConfig(
        base_model_id=config.model.base_model_id,
        trust_remote_code=config.model.trust_remote_code,
        num_labels=config.model.num_labels,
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
    
    # Load state dict
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    return model, config


def evaluate_model(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: str = 'cuda'
) -> Dict[str, Any]:
    """Evaluate model on dataloader"""
    model.eval()
    
    predictions = []
    probabilities = []
    targets = []
    series_ids = []
    
    with torch.no_grad():
        for batch in dataloader:
            # Move batch to device
            pixel_values = batch['pixel_values'].to(device)
            conditional = batch.get('conditional')
            if conditional is not None:
                conditional = conditional.to(device)
            labels = batch['labels'].to(device)
            
            # Forward pass
            outputs = model(pixel_values=pixel_values, conditional=conditional)
            
            # Get predictions and probabilities
            if outputs.shape[-1] == 1:
                # Binary classification with single output
                probs = torch.sigmoid(outputs).squeeze(-1)
                preds = (probs >= 0.5).long()
            else:
                # Multi-class or binary with 2 outputs
                probs = torch.softmax(outputs, dim=-1)
                preds = torch.argmax(outputs, dim=-1)
                if outputs.shape[-1] == 2:
                    probs = probs[:, 1]  # Positive class probability for binary
            
            # Store results
            predictions.extend(preds.cpu().numpy())
            probabilities.extend(probs.cpu().numpy())
            targets.extend(labels.cpu().numpy())
            series_ids.extend(batch['series_id'])
    
    # Create results dataframe
    results_df = pd.DataFrame({
        'series_id': series_ids,
        'target': targets,
        'prediction': predictions,
        'probability': probabilities
    })
    
    # Calculate metrics
    num_classes = len(np.unique(targets))
    task_type = 'binary' if num_classes == 2 else 'multiclass'
    
    metrics_tracker = MetricsTracker(num_classes=num_classes, task_type=task_type)
    
    # Convert to tensors for metrics tracker
    pred_tensor = torch.tensor(predictions)
    if task_type == 'binary' and len(pred_tensor.shape) == 1:
        # Convert to logits for binary case
        prob_tensor = torch.tensor(probabilities)
        logits = torch.stack([1 - prob_tensor, prob_tensor], dim=1)
    else:
        logits = torch.tensor(probabilities)
    
    target_tensor = torch.tensor(targets)
    
    metrics_tracker.update(logits, target_tensor)
    metrics = metrics_tracker.compute_metrics()
    
    return {
        'metrics': metrics,
        'predictions_df': results_df,
        'metrics_tracker': metrics_tracker
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate RNSA model")
    parser.add_argument("--checkpoint", type=str, required=True,
                       help="Path to model checkpoint")
    parser.add_argument("--data_dir", type=str, required=True,
                       help="Path to data directory")
    parser.add_argument("--csv_file", type=str, required=True,
                       help="Path to CSV file with labels")
    parser.add_argument("--output_dir", type=str, required=True,
                       help="Output directory for results")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test",
                       help="Which split to evaluate")
    parser.add_argument("--batch_size", type=int, default=8,
                       help="Batch size for evaluation")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device to use for evaluation")
    
    args = parser.parse_args()
    
    # Setup output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(output_dir / 'evaluation.log'),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)
    
    logger.info(f"Loading model from {args.checkpoint}")
    
    # Load model
    model, config = load_model_from_checkpoint(args.checkpoint, args.device)
    logger.info("Model loaded successfully")
    
    # Load data
    logger.info("Loading data...")
    df = pd.read_csv(args.csv_file)
    
    # Create data splits
    train_df, val_df, test_df = create_data_splits(
        df,
        label_col=config.data.label_col,
        test_size=config.data.test_size,
        val_size=config.data.val_size,
        random_state=config.data.random_state,
        stratify=config.data.stratify
    )
    
    # Select split
    if args.split == "train":
        eval_df = train_df
    elif args.split == "val":
        eval_df = val_df
    elif args.split == "test":
        eval_df = test_df
    else:
        raise ValueError(f"Unknown split: {args.split}")
    
    logger.info(f"Evaluating on {args.split} split with {len(eval_df)} samples")
    
    # Create dataloader
    dataloaders = create_dataloaders(
        train_df=eval_df,  # Use eval_df as train to get the right dataloader
        val_df=eval_df[:1],  # Dummy val_df
        test_df=None,
        root_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=4,
        num_slices=config.data.num_slices,
        image_size=config.data.image_size,
        use_windowing=config.data.use_windowing,
        enhance_images=config.data.enhance_images,
        cache_processed=False,  # Don't cache during evaluation
        label_col=config.data.label_col,
        series_col=config.data.series_col
    )
    
    eval_dataloader = dataloaders['train']  # We put eval_df in train position
    
    # Evaluate model
    logger.info("Starting evaluation...")
    results = evaluate_model(model, eval_dataloader, args.device)
    
    # Save results
    logger.info("Saving results...")
    
    # Save metrics
    metrics = results['metrics']
    logger.info(f"Evaluation metrics: {metrics}")
    
    with open(output_dir / 'metrics.txt', 'w') as f:
        f.write(str(metrics))
    
    # Save predictions
    predictions_df = results['predictions_df']
    predictions_df.to_csv(output_dir / 'predictions.csv', index=False)
    logger.info(f"Saved predictions to {output_dir / 'predictions.csv'}")
    
    # Generate and save plots
    metrics_tracker = results['metrics_tracker']
    metrics_tracker.create_summary_plots(output_dir)
    
    # Generate report
    report = metrics_tracker.generate_report(output_dir / 'evaluation_report.txt')
    logger.info("Evaluation report:")
    logger.info(report)
    
    logger.info(f"Evaluation completed. Results saved to {output_dir}")


if __name__ == "__main__":
    main()
