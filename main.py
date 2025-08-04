#!/usr/bin/env python3
"""
Main entry point for the AI-Enhanced Groundwater Management Platform.
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.training.trainer import ConcentrationTrainer
from src.utils.helpers import validate_installation, setup_data_files, test_full_pipeline


def main():
    """Main function with command line interface."""
    parser = argparse.ArgumentParser(
        description="AI-Enhanced Groundwater Management Platform"
    )
    
    parser.add_argument(
        'command',
        choices=['train', 'validate', 'test', 'setup'],
        help='Command to execute'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        choices=['cpu', 'cuda', 'auto'],
        default='auto',
        help='Device to use for training'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='best_concentration_model.pt',
        help='Output path for trained model'
    )
    
    args = parser.parse_args()
    
    if args.command == 'setup':
        print("Setting up AI-Enhanced Groundwater Management Platform...")
        
        # Validate installation
        if not validate_installation():
            sys.exit(1)
            
        # Setup data files
        base_dir = str(Path(__file__).parent)
        setup_data_files(base_dir)
        
        print("Setup completed successfully!")
        print("You can now run training with: python main.py train")
        
    elif args.command == 'validate':
        print("Validating installation...")
        if validate_installation():
            print("All dependencies are properly installed!")
        else:
            print("Some dependencies are missing. Please run 'pip install -r requirements.txt'")
            sys.exit(1)
            
    elif args.command == 'test':
        print("Running full pipeline test...")
        test_full_pipeline()
        
    elif args.command == 'train':
        print("Starting concentration prediction training...")
        
        # Validate setup first
        if not validate_installation():
            print("Please run 'python main.py setup' first")
            sys.exit(1)
            
        # Initialize trainer
        device = None if args.device == 'auto' else args.device
        trainer = ConcentrationTrainer(args.config, device=device)
        
        # Start training
        try:
            summary = trainer.train(save_path=args.output)
            
            print("\n" + "="*50)
            print("TRAINING COMPLETED")
            print("="*50)
            
            print(f"Best Overall R2: {summary['best_overall_r2']:.4f}")
            print(f"Best High Concentration R2: {summary['best_high_r2']:.4f}")
            print(f"Target R2 (0.7) Achieved: {summary['target_achieved']}")
            
            if summary['target_achieved']:
                print("🎉 Successfully improved concentration prediction to target R2!")
            else:
                improvement_needed = summary['improvement_needed']
                print(f"📈 Improvement needed: {improvement_needed:.4f} to reach target R2")
                
            print(f"Best model saved to: {args.output}")
            
        except Exception as e:
            print(f"Training failed with error: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)


if __name__ == "__main__":
    main()