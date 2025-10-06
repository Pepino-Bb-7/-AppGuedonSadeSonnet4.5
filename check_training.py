#!/usr/bin/env python3
"""Script pour vérifier l'état de l'entraînement."""
import re
from pathlib import Path

def parse_training_log():
    """Parse le fichier training.log pour extraire les métriques."""
    log_file = Path('training.log')
    
    if not log_file.exists():
        print("❌ Fichier training.log introuvable")
        return
    
    with open(log_file, 'r') as f:
        content = f.read()
    
    # Extraire les epochs
    train_losses = re.findall(r'Epoch (\d+) - Train Loss: ([\d.]+)', content)
    val_losses = re.findall(r'Epoch (\d+) - Val Loss: ([\d.]+)', content)
    
    if not train_losses:
        print("⏳ Entraînement en cours... Aucune epoch complétée encore")
        return
    
    print("=" * 60)
    print("📊 RÉSULTATS D'ENTRAÎNEMENT")
    print("=" * 60)
    print()
    
    print(f"✅ Epochs complétées : {len(train_losses)}")
    print()
    
    print("Epoch | Train Loss | Val Loss   | Amélioration")
    print("-" * 55)
    
    prev_val = None
    for i, ((epoch_t, train_loss), (epoch_v, val_loss)) in enumerate(zip(train_losses, val_losses)):
        improvement = ""
        if prev_val:
            diff = float(prev_val) - float(val_loss)
            if diff > 0:
                improvement = f"↓ {diff:.4f}"
            else:
                improvement = f"↑ {abs(diff):.4f}"
        
        print(f"{epoch_t:5s} | {train_loss:10s} | {val_loss:10s} | {improvement}")
        prev_val = val_loss
    
    print()
    
    # Meilleur modèle
    best_matches = re.findall(r'Saved best model with val loss: ([\d.]+)', content)
    if best_matches:
        print(f"🏆 Meilleur modèle : Val Loss = {best_matches[-1]}")
    
    # Checkpoints
    checkpoint_dir = Path('checkpoints')
    if checkpoint_dir.exists():
        checkpoints = list(checkpoint_dir.glob('*.pt'))
        print(f"💾 Checkpoints sauvegardés : {len(checkpoints)}")
        for ckpt in checkpoints:
            size_mb = ckpt.stat().st_size / (1024 * 1024)
            print(f"   - {ckpt.name} ({size_mb:.1f} MB)")
    
    print()
    print("=" * 60)


if __name__ == '__main__':
    parse_training_log()
