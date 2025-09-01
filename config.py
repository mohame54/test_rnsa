import os
import json
import yaml
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional, Union, Any
from pathlib import Path


@dataclass
class DataConfig:
    """Configuration for data handling"""
    root_dir: str = "/path/to/dicom/data"
    csv_file: str = "/path/to/labels.csv"
    series_col: str = "SeriesInstanceUID"
    label_col: str = "label"
    
    # Data processing
    num_slices: int = 64
    image_size: int = 224
    use_windowing: bool = True
    enhance_images: bool = False
    denoise_method: str = "nlm"  # 'nlm', 'bilateral', 'median', 'adaptive_median'
    apply_sharpening: bool = True
    enhance_contrast: bool = True
    cache_processed: bool = False
    max_cache_size: int = 1000
    
    # Data splitting
    test_size: float = 0.2
    val_size: float = 0.1
    random_state: int = 42
    stratify: bool = True
    use_cross_validation: bool = False
    cv_folds: int = 5
    
    # DataLoader settings
    batch_size: int = 8
    num_workers: int = 4
    pin_memory: bool = True


@dataclass
class UNetConfig:
    """Configuration for UNet feature extractor"""
    in_channels: int = 1  # Grayscale input
    out_channels: int = 512  # Feature dimension output
    base_channels: int = 32
    channel_multipliers: List[int] = field(default_factory=lambda: [2, 2, 4, 4, 8])
    attention_resolutions: List[int] = field(default_factory=lambda: [28, 14, 7])
    block_depth: int = 2
    activation: str = 'SiLU'
    use_attention: bool = True
    use_conv_in_downsample: bool = True
    use_conv_in_upsample: bool = True
    dropout: float = 0.3
    input_resolution: int = 224
    cond_input_dim: Optional[int] = 3  # modality, sex, age
    cond_embd_dim: Optional[int] = 128


@dataclass
class ModelConfig:
    """Configuration for the main model"""
    # Base model (from HuggingFace)
    base_model_id: str = "facebook/convnextv2-base-22k-224"
    trust_remote_code: bool = True
    freeze_base: bool = True
    feature_dim: Optional[int] = None  # Will be inferred
    
    # Classification head
    num_labels: int = 2
    head_type: str = "mlp"  # 'linear', 'mlp', 'custom'
    head_hidden_sizes: List[int] = field(default_factory=lambda: [512, 256])
    head_activation: str = "gelu"
    head_dropout: float = 0.2
    pooling: str = "cls"  # 'cls', 'mean'
    
    # UNet feature extractor
    use_unet_features: bool = True
    unet_feature_weight: float = 0.5  # Weight for combining UNet and base model features
    combine_method: str = "concat"  # 'concat', 'add', 'multiply', 'attention'


@dataclass
class TrainingConfig:
    """Configuration for training"""
    # Basic training settings
    num_epochs: int = 100
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    warmup_steps: int = 500
    scheduler_type: str = "cosine"  # 'linear', 'cosine', 'polynomial', 'constant'
    
    # Optimization
    optimizer: str = "adamw"  # 'adam', 'adamw', 'sgd'
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0
    
    # Mixed precision and acceleration
    mixed_precision: str = "fp16"  # 'no', 'fp16', 'bf16'
    gradient_accumulation_steps: int = 1
    dataloader_drop_last: bool = True
    
    # Loss function
    loss_function: str = "bce"  # 'bce', 'focal', 'asymmetric' for multilabel; 'cross_entropy', 'focal', 'label_smoothing' for single-label
    label_smoothing: float = 0.1
    focal_alpha: float = 1.0
    focal_gamma: float = 2.0
    class_weights: Optional[List[float]] = None
    
    # Task type (auto-detected if not specified)
    task_type: Optional[str] = None  # 'binary', 'multiclass', 'multilabel'
    
    # Regularization
    dropout_rate: float = 0.2
    drop_path_rate: float = 0.1
    
    # Early stopping
    early_stopping: bool = True
    patience: int = 10
    min_delta: float = 1e-4
    
    # Checkpointing
    save_strategy: str = "epoch"  # 'steps', 'epoch', 'no'
    save_steps: int = 500
    save_total_limit: int = 3
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_auc"
    greater_is_better: bool = True
    
    # Evaluation
    eval_strategy: str = "epoch"  # 'steps', 'epoch', 'no'
    eval_steps: int = 500
    eval_accumulation_steps: Optional[int] = None
    
    # Logging
    logging_steps: int = 100
    log_level: str = "info"
    report_to: List[str] = field(default_factory=lambda: ["tensorboard", "wandb"])
    
    # Reproducibility
    seed: int = 42
    data_seed: Optional[int] = None


@dataclass
class ExperimentConfig:
    """Configuration for experiment tracking"""
    project_name: str = "rnsa-classification"
    experiment_name: str = "unet_convnext_baseline"
    run_name: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    notes: str = ""
    
    # Weights & Biases
    wandb_project: str = "rnsa-classification"
    wandb_entity: Optional[str] = None
    wandb_api_key: Optional[str] = None
    
    # Output directories
    output_dir: str = "./outputs"
    logging_dir: str = "./logs"
    cache_dir: str = "./cache"
    
    # Distributed training
    local_rank: int = -1
    world_size: int = 1
    distributed_backend: str = "nccl"


@dataclass
class Config:
    """Main configuration class combining all sub-configs"""
    data: DataConfig = field(default_factory=DataConfig)
    unet: UNetConfig = field(default_factory=UNetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    
    def save(self, path: Union[str, Path]) -> None:
        """Save configuration to file"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        config_dict = asdict(self)
        
        if path.suffix.lower() == '.yaml' or path.suffix.lower() == '.yml':
            with open(path, 'w') as f:
                yaml.dump(config_dict, f, default_flow_style=False, indent=2)
        elif path.suffix.lower() == '.json':
            with open(path, 'w') as f:
                json.dump(config_dict, f, indent=2)
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}")
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> 'Config':
        """Load configuration from file"""
        path = Path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        
        if path.suffix.lower() in ['.yaml', '.yml']:
            with open(path, 'r') as f:
                config_dict = yaml.safe_load(f)
        elif path.suffix.lower() == '.json':
            with open(path, 'r') as f:
                config_dict = json.load(f)
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}")
        
        return cls.from_dict(config_dict)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'Config':
        """Create config from dictionary"""
        return cls(
            data=DataConfig(**config_dict.get('data', {})),
            unet=UNetConfig(**config_dict.get('unet', {})),
            model=ModelConfig(**config_dict.get('model', {})),
            training=TrainingConfig(**config_dict.get('training', {})),
            experiment=ExperimentConfig(**config_dict.get('experiment', {}))
        )
    
    def update_from_dict(self, config_dict: Dict[str, Any]) -> None:
        """Update configuration from dictionary"""
        for key, value in config_dict.items():
            if hasattr(self, key) and isinstance(value, dict):
                current_config = getattr(self, key)
                for sub_key, sub_value in value.items():
                    if hasattr(current_config, sub_key):
                        setattr(current_config, sub_key, sub_value)
    
    def update_from_args(self, args) -> None:
        """Update configuration from command line arguments"""
        # Update data config
        if hasattr(args, 'data_dir') and args.data_dir:
            self.data.root_dir = args.data_dir
        if hasattr(args, 'csv_file') and args.csv_file:
            self.data.csv_file = args.csv_file
        if hasattr(args, 'batch_size') and args.batch_size:
            self.data.batch_size = args.batch_size
        if hasattr(args, 'num_workers') and args.num_workers:
            self.data.num_workers = args.num_workers
        
        # Update training config
        if hasattr(args, 'learning_rate') and args.learning_rate:
            self.training.learning_rate = args.learning_rate
        if hasattr(args, 'num_epochs') and args.num_epochs:
            self.training.num_epochs = args.num_epochs
        if hasattr(args, 'weight_decay') and args.weight_decay:
            self.training.weight_decay = args.weight_decay
        if hasattr(args, 'mixed_precision') and args.mixed_precision:
            self.training.mixed_precision = args.mixed_precision
        if hasattr(args, 'gradient_accumulation_steps') and args.gradient_accumulation_steps:
            self.training.gradient_accumulation_steps = args.gradient_accumulation_steps
        
        # Update experiment config
        if hasattr(args, 'output_dir') and args.output_dir:
            self.experiment.output_dir = args.output_dir
        if hasattr(args, 'run_name') and args.run_name:
            self.experiment.run_name = args.run_name
        if hasattr(args, 'project_name') and args.project_name:
            self.experiment.project_name = args.project_name
    
    def validate(self) -> List[str]:
        """Validate configuration and return list of errors"""
        errors = []
        
        # Validate data config
        if not Path(self.data.root_dir).exists():
            errors.append(f"Data root directory does not exist: {self.data.root_dir}")
        
        if self.data.csv_file and not Path(self.data.csv_file).exists():
            errors.append(f"CSV file does not exist: {self.data.csv_file}")
        
        if self.data.batch_size <= 0:
            errors.append("Batch size must be positive")
        
        if self.data.num_slices <= 0:
            errors.append("Number of slices must be positive")
        
        if self.data.image_size <= 0:
            errors.append("Image size must be positive")
        
        # Validate training config
        if self.training.learning_rate <= 0:
            errors.append("Learning rate must be positive")
        
        if self.training.num_epochs <= 0:
            errors.append("Number of epochs must be positive")
        
        if self.training.mixed_precision not in ['no', 'fp16', 'bf16']:
            errors.append("Mixed precision must be 'no', 'fp16', or 'bf16'")
        
        if self.training.gradient_accumulation_steps <= 0:
            errors.append("Gradient accumulation steps must be positive")
        
        # Validate model config
        if self.model.num_labels <= 0:
            errors.append("Number of labels must be positive")
        
        if self.model.head_type not in ['linear', 'mlp', 'custom']:
            errors.append("Head type must be 'linear', 'mlp', or 'custom'")
        
        return errors
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary"""
        return asdict(self)
    
    def __str__(self) -> str:
        """String representation of configuration"""
        return yaml.dump(self.to_dict(), default_flow_style=False, indent=2)


def get_default_config() -> Config:
    """Get default configuration"""
    return Config()


def create_config_from_args(args) -> Config:
    """Create configuration from command line arguments"""
    config = get_default_config()
    config.update_from_args(args)
    return config


def load_config_with_overrides(
    config_path: Optional[Union[str, Path]] = None,
    overrides: Optional[Dict[str, Any]] = None,
    args=None
) -> Config:
    """Load configuration with optional overrides"""
    
    if config_path and Path(config_path).exists():
        config = Config.load(config_path)
        print(f"Loaded configuration from: {config_path}")
    else:
        config = get_default_config()
        print("Using default configuration")
    
    # Apply dictionary overrides
    if overrides:
        config.update_from_dict(overrides)
        print("Applied configuration overrides")
    
    # Apply command line arguments
    if args:
        config.update_from_args(args)
        print("Applied command line arguments")
    
    # Validate configuration
    errors = config.validate()
    if errors:
        print("Configuration validation errors:")
        for error in errors:
            print(f"  - {error}")
        raise ValueError("Configuration validation failed")
    
    return config


# Example configurations for different scenarios
def get_debug_config() -> Config:
    """Get configuration for debugging with small dataset"""
    config = get_default_config()
    
    # Small data settings for quick testing
    config.data.batch_size = 2
    config.data.num_slices = 8
    config.data.image_size = 128
    config.data.num_workers = 0
    config.data.cache_processed = True
    config.data.max_cache_size = 10
    
    # Quick training settings
    config.training.num_epochs = 3
    config.training.logging_steps = 1
    config.training.eval_steps = 1
    config.training.save_steps = 1
    config.training.warmup_steps = 2
    
    # Debug experiment settings
    config.experiment.experiment_name = "debug_run"
    config.experiment.report_to = ["tensorboard"]
    
    return config


def get_production_config() -> Config:
    """Get configuration for production training"""
    config = get_default_config()
    
    # Production data settings
    config.data.batch_size = 16
    config.data.num_slices = 64
    config.data.image_size = 224
    config.data.num_workers = 8
    config.data.enhance_images = True
    config.data.cache_processed = True
    config.data.max_cache_size = 5000
    
    # Production training settings
    config.training.num_epochs = 200
    config.training.learning_rate = 5e-5
    config.training.mixed_precision = "fp16"
    config.training.gradient_accumulation_steps = 2
    config.training.early_stopping = True
    config.training.patience = 15
    
    # Production experiment settings
    config.experiment.experiment_name = "production_unet_convnext"
    config.experiment.report_to = ["tensorboard", "wandb"]
    
    return config


def get_cross_validation_config() -> Config:
    """Get configuration for cross-validation training"""
    config = get_production_config()
    
    # Cross-validation specific settings
    config.data.use_cross_validation = True
    config.data.cv_folds = 5
    config.data.test_size = 0.0  # No separate test set in CV
    
    config.experiment.experiment_name = "cv_unet_convnext"
    
    return config


if __name__ == "__main__":
    # Example usage
    config = get_default_config()
    print("Default configuration:")
    print(config)
    
    # Save and load example
    config.save("example_config.yaml")
    loaded_config = Config.load("example_config.yaml")
    print("\nLoaded configuration matches:", config.to_dict() == loaded_config.to_dict())
    
    # Clean up
    os.remove("example_config.yaml")
    
    print("\nConfiguration module loaded successfully!")
