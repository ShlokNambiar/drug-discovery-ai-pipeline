"""
Training utilities for drug discovery models.
"""

import os
import torch
import torch.nn as nn
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
from typing import Dict, Optional, Tuple
import numpy as np

from .metrics import compute_binding_affinity_metrics, compute_admet_metrics
from ..models.admet_model import ADMETLoss


class BindingAffinityTrainer:
    """
    Trainer for binding affinity prediction model.
    """

    def __init__(self,
                 model: nn.Module,
                 train_loader,
                 val_loader,
                 test_loader,
                 device: str = 'cuda',
                 learning_rate: float = 0.0001,
                 weight_decay: float = 0.00001,
                 checkpoint_dir: str = './checkpoints/binding_affinity',
                 use_wandb: bool = True,
                 project_name: str = 'drug-discovery-binding'):
        """
        Args:
            model: Binding affinity model
            train_loader: Training data loader
            val_loader: Validation data loader
            test_loader: Test data loader
            device: Device to use
            learning_rate: Learning rate
            weight_decay: Weight decay
            checkpoint_dir: Directory to save checkpoints
            use_wandb: Whether to use Weights & Biases logging
            project_name: W&B project name
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.use_wandb = use_wandb

        os.makedirs(checkpoint_dir, exist_ok=True)

        # Optimizer and scheduler
        self.optimizer = AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=10,
            min_lr=1e-6
        )

        # Loss function
        self.criterion = nn.MSELoss()

        # Best validation loss
        self.best_val_loss = float('inf')

        # Initialize W&B
        if use_wandb:
            wandb.init(project=project_name, config={
                'learning_rate': learning_rate,
                'weight_decay': weight_decay,
                'model': model.__class__.__name__
            })

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        all_preds = []
        all_targets = []

        pbar = tqdm(self.train_loader, desc='Training')
        for batch in pbar:
            # Move to device
            mol_graph = batch['mol_graph'].to(self.device)
            protein_seq = batch['protein_seq']
            affinity = batch['affinity'].to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            pred_affinity = self.model(mol_graph, protein_seq)

            # Compute loss
            loss = self.criterion(pred_affinity, affinity)

            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            # Track metrics
            total_loss += loss.item()
            all_preds.append(pred_affinity.detach())
            all_targets.append(affinity.detach())

            pbar.set_postfix({'loss': loss.item()})

        # Compute epoch metrics
        avg_loss = total_loss / len(self.train_loader)
        all_preds = torch.cat(all_preds)
        all_targets = torch.cat(all_targets)
        metrics = compute_binding_affinity_metrics(all_targets, all_preds)
        metrics['loss'] = avg_loss

        return metrics

    def validate(self) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Validation'):
                mol_graph = batch['mol_graph'].to(self.device)
                protein_seq = batch['protein_seq']
                affinity = batch['affinity'].to(self.device)

                pred_affinity = self.model(mol_graph, protein_seq)
                loss = self.criterion(pred_affinity, affinity)

                total_loss += loss.item()
                all_preds.append(pred_affinity)
                all_targets.append(affinity)

        avg_loss = total_loss / len(self.val_loader)
        all_preds = torch.cat(all_preds)
        all_targets = torch.cat(all_targets)
        metrics = compute_binding_affinity_metrics(all_targets, all_preds)
        metrics['loss'] = avg_loss

        return metrics

    def test(self) -> Dict[str, float]:
        """Test the model."""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_targets = []
        all_smiles = []

        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc='Testing'):
                mol_graph = batch['mol_graph'].to(self.device)
                protein_seq = batch['protein_seq']
                affinity = batch['affinity'].to(self.device)

                pred_affinity = self.model(mol_graph, protein_seq)
                loss = self.criterion(pred_affinity, affinity)

                total_loss += loss.item()
                all_preds.append(pred_affinity)
                all_targets.append(affinity)
                all_smiles.extend(batch['smiles'])

        avg_loss = total_loss / len(self.test_loader)
        all_preds = torch.cat(all_preds)
        all_targets = torch.cat(all_targets)
        metrics = compute_binding_affinity_metrics(all_targets, all_preds)
        metrics['loss'] = avg_loss

        return metrics, all_preds, all_targets, all_smiles

    def save_checkpoint(self, epoch: int, metrics: Dict[str, float], is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'best_val_loss': self.best_val_loss
        }

        # Save latest checkpoint
        path = os.path.join(self.checkpoint_dir, 'latest.pt')
        torch.save(checkpoint, path)

        # Save best checkpoint
        if is_best:
            path = os.path.join(self.checkpoint_dir, 'best.pt')
            torch.save(checkpoint, path)
            print(f"Saved best model with val_loss: {metrics['loss']:.4f}")

    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_val_loss = checkpoint['best_val_loss']
        return checkpoint['epoch']

    def train(self, num_epochs: int, log_interval: int = 10):
        """
        Train the model.

        Args:
            num_epochs: Number of epochs to train
            log_interval: Logging interval
        """
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")

            # Train
            train_metrics = self.train_epoch()
            print(f"Train - Loss: {train_metrics['loss']:.4f}, "
                  f"RMSE: {train_metrics['rmse']:.4f}, "
                  f"Pearson: {train_metrics.get('pearson', 0):.4f}")

            # Validate
            val_metrics = self.validate()
            print(f"Val - Loss: {val_metrics['loss']:.4f}, "
                  f"RMSE: {val_metrics['rmse']:.4f}, "
                  f"Pearson: {val_metrics.get('pearson', 0):.4f}")

            # Learning rate scheduling
            self.scheduler.step(val_metrics['loss'])

            # Save checkpoint
            is_best = val_metrics['loss'] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_metrics['loss']

            self.save_checkpoint(epoch, val_metrics, is_best)

            # Log to W&B
            if self.use_wandb:
                wandb.log({
                    'epoch': epoch,
                    'train_loss': train_metrics['loss'],
                    'train_rmse': train_metrics['rmse'],
                    'val_loss': val_metrics['loss'],
                    'val_rmse': val_metrics['rmse'],
                    'learning_rate': self.optimizer.param_groups[0]['lr']
                })

        print("\nTraining completed!")


class ADMETTrainer:
    """
    Trainer for ADMET prediction model.
    """

    def __init__(self,
                 model: nn.Module,
                 train_loader,
                 val_loader,
                 test_loader,
                 device: str = 'cuda',
                 learning_rate: float = 0.0005,
                 weight_decay: float = 0.00001,
                 toxicity_weight: float = 1.0,
                 solubility_weight: float = 0.5,
                 permeability_weight: float = 0.5,
                 checkpoint_dir: str = './checkpoints/admet',
                 use_wandb: bool = True,
                 project_name: str = 'drug-discovery-admet'):
        """
        Args:
            model: ADMET model
            train_loader: Training data loader
            val_loader: Validation data loader
            test_loader: Test data loader
            device: Device to use
            learning_rate: Learning rate
            weight_decay: Weight decay
            toxicity_weight: Weight for toxicity loss
            solubility_weight: Weight for solubility loss
            permeability_weight: Weight for permeability loss
            checkpoint_dir: Directory to save checkpoints
            use_wandb: Whether to use W&B
            project_name: W&B project name
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.use_wandb = use_wandb

        os.makedirs(checkpoint_dir, exist_ok=True)

        # Optimizer and scheduler
        self.optimizer = AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=8,
            min_lr=1e-6
        )

        # Loss function
        self.criterion = ADMETLoss(
            toxicity_weight=toxicity_weight,
            solubility_weight=solubility_weight,
            permeability_weight=permeability_weight
        )

        self.best_val_loss = float('inf')

        if use_wandb:
            wandb.init(project=project_name, config={
                'learning_rate': learning_rate,
                'weight_decay': weight_decay,
                'toxicity_weight': toxicity_weight,
                'solubility_weight': solubility_weight,
                'permeability_weight': permeability_weight
            })

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_losses = {'total': 0, 'toxicity': 0, 'solubility': 0, 'permeability': 0}

        pbar = tqdm(self.train_loader, desc='Training')
        for i, batch in enumerate(pbar):
            if i % 100 == 0:
                print(f"\nProcessing batch {i}/{len(self.train_loader)}", flush=True)

            mol_graph = batch['mol_graph'].to(self.device)
            toxicity = batch['toxicity'].to(self.device)
            solubility = batch['solubility'].to(self.device)
            permeability = batch['permeability'].to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            predictions = self.model(mol_graph)

            # Compute loss
            targets = {
                'toxicity': toxicity,
                'solubility': solubility,
                'permeability': permeability
            }
            losses = self.criterion(predictions, targets)

            # Backward pass
            losses['total'].backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            # Track losses
            for key in total_losses:
                total_losses[key] += losses[key].item()

            pbar.set_postfix({'loss': losses['total'].item()})

            # Clean up to prevent memory leaks
            del mol_graph, toxicity, solubility, permeability, predictions, targets, losses
            if i % 50 == 0:
                import gc
                gc.collect()

        # Average losses
        avg_losses = {k: v / len(self.train_loader) for k, v in total_losses.items()}
        return avg_losses

    def validate(self) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Validate the model."""
        self.model.eval()
        total_losses = {'total': 0, 'toxicity': 0, 'solubility': 0, 'permeability': 0}

        all_toxicity_true = []
        all_toxicity_prob = []
        all_solubility_true = []
        all_solubility_pred = []
        all_permeability_true = []
        all_permeability_pred = []

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Validation'):
                mol_graph = batch['mol_graph'].to(self.device)
                toxicity = batch['toxicity'].to(self.device)
                solubility = batch['solubility'].to(self.device)
                permeability = batch['permeability'].to(self.device)

                predictions = self.model(mol_graph)

                targets = {
                    'toxicity': toxicity,
                    'solubility': solubility,
                    'permeability': permeability
                }
                losses = self.criterion(predictions, targets)

                for key in total_losses:
                    total_losses[key] += losses[key].item()

                # Collect predictions
                all_toxicity_true.append(toxicity)
                all_toxicity_prob.append(torch.sigmoid(predictions['toxicity']))
                all_solubility_true.append(solubility)
                all_solubility_pred.append(predictions['solubility'])
                all_permeability_true.append(permeability)
                all_permeability_pred.append(predictions['permeability'])

        # Compute metrics
        avg_losses = {k: v / len(self.val_loader) for k, v in total_losses.items()}

        metrics = compute_admet_metrics(
            torch.cat(all_toxicity_true),
            torch.cat(all_toxicity_prob),
            torch.cat(all_toxicity_prob),
            torch.cat(all_solubility_true),
            torch.cat(all_solubility_pred),
            torch.cat(all_permeability_true),
            torch.cat(all_permeability_pred)
        )

        return avg_losses, metrics

    def save_checkpoint(self, epoch: int, losses: Dict[str, float], is_best: bool = False):
        """Save checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'losses': losses,
            'best_val_loss': self.best_val_loss
        }

        path = os.path.join(self.checkpoint_dir, 'latest.pt')
        torch.save(checkpoint, path)

        if is_best:
            path = os.path.join(self.checkpoint_dir, 'best.pt')
            torch.save(checkpoint, path)
            print(f"Saved best model with val_loss: {losses['total']:.4f}")

    def train(self, num_epochs: int):
        """Train the model."""
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")

            # Train
            train_losses = self.train_epoch()
            print(f"Train - Total: {train_losses['total']:.4f}, "
                  f"Tox: {train_losses['toxicity']:.4f}, "
                  f"Sol: {train_losses['solubility']:.4f}, "
                  f"Perm: {train_losses['permeability']:.4f}")

            # Validate
            val_losses, val_metrics = self.validate()
            print(f"Val - Total: {val_losses['total']:.4f}, "
                  f"AUROC: {val_metrics.get('toxicity_auroc', 0):.4f}")

            # Scheduler
            self.scheduler.step(val_losses['total'])

            # Save checkpoint
            is_best = val_losses['total'] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_losses['total']

            self.save_checkpoint(epoch, val_losses, is_best)

            # Log to W&B
            if self.use_wandb:
                log_dict = {
                    'epoch': epoch,
                    'learning_rate': self.optimizer.param_groups[0]['lr']
                }
                log_dict.update({f'train_{k}': v for k, v in train_losses.items()})
                log_dict.update({f'val_{k}': v for k, v in val_losses.items()})
                log_dict.update({f'val_{k}': v for k, v in val_metrics.items()})
                wandb.log(log_dict)

        print("\nTraining completed!")
