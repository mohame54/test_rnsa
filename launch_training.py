#!/usr/bin/env python3
"""
Convenience script to launch training with different configurations
"""

import os
import argparse
import subprocess
import sys
from pathlib import Path
from config import get_debug_config, get_production_config, get_cross_validation_config

def launch_single_gpu(config_path: str, **kwargs):
    """Launch training on single GPU"""
    cmd = [
        sys.executable, "train_accelerate.py",
        "--config", config_path
    ]
    
    for key, value in kwargs.items():
        if value is not None:
            cmd.extend([f"--{key}", str(value)])
    
    print(f"Launching single GPU training: {' '.join(cmd)}")
    subprocess.run(cmd)

def launch_ddp(config_path: str, num_processes: int = 2, **kwargs):
    """Launch distributed training with accelerate"""
    cmd = [
        "accelerate", "launch",
        "--num_processes", str(num_processes),
        "--mixed_precision", "fp16",
        "train_accelerate.py",
        "--config", config_path
    ]
    
    for key, value in kwargs.items():
        if value is not None:
            cmd.extend([f"--{key}", str(value)])
    
    print(f"Launching DDP training: {' '.join(cmd)}")
    subprocess.run(cmd)

def launch_debug():
    """Launch debug training"""
    config = get_debug_config()
    config.save("debug_config.yaml")
    
    cmd = [
        sys.executable, "train_accelerate.py",
        "--config", "debug_config.yaml",
        "--debug"
    ]
    
    print(f"Launching debug training: {' '.join(cmd)}")
    subprocess.run(cmd)

def main():
    parser = argparse.ArgumentParser(description="Launch RNSA training")
    parser.add_argument("--mode", choices=["single", "ddp", "debug"], default="single",
                       help="Training mode")
    parser.add_argument("--config", type=str, help="Config file path")
    parser.add_argument("--preset", choices=["debug", "production", "cv"], 
                       help="Use preset configuration")
    parser.add_argument("--num_processes", type=int, default=2,
                       help="Number of processes for DDP")
    
    # Pass through arguments
    parser.add_argument("--data_dir", type=str, help="Data directory")
    parser.add_argument("--csv_file", type=str, help="CSV file path")
    parser.add_argument("--output_dir", type=str, help="Output directory")
    parser.add_argument("--num_epochs", type=int, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, help="Batch size")
    parser.add_argument("--learning_rate", type=float, help="Learning rate")
    
    args = parser.parse_args()
    
    # Create config if preset is specified
    config_path = args.config
    if args.preset:
        if args.preset == "debug":
            config = get_debug_config()
            config_path = "debug_config.yaml"
        elif args.preset == "production":
            config = get_production_config()
            config_path = "production_config.yaml"
        elif args.preset == "cv":
            config = get_cross_validation_config()
            config_path = "cv_config.yaml"
        
        config.save(config_path)
        print(f"Created {args.preset} config at {config_path}")
    
    if not config_path:
        raise ValueError("Must specify --config or --preset")
    
    # Prepare kwargs
    kwargs = {}
    for key in ["data_dir", "csv_file", "output_dir", "num_epochs", "batch_size", "learning_rate"]:
        value = getattr(args, key)
        if value is not None:
            kwargs[key] = value
    
    # Launch training
    if args.mode == "debug":
        launch_debug()
    elif args.mode == "single":
        launch_single_gpu(config_path, **kwargs)
    elif args.mode == "ddp":
        launch_ddp(config_path, args.num_processes, **kwargs)

if __name__ == "__main__":
    main()

