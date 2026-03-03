
import os
import glob
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

# Importations DINO et Dataset
import dino.vision_transformer as vits
from dino.vision_transformer import DINOHead
from data.DeforestationDataset import SSL_Dataset

# ==========================================
# CONFIGURATION
# ==========================================
# Chemin vers le dossier parent qui contient "AMAZON"
DATA_PATH = "./data/" 

# Paramètres d'entraînement
BATCH_SIZE = 16       # Réduisez à 8 si vous manquez de mémoire GPU
EPOCHS = 10           # Nombre d'époques (tours complets)
LR = 0.0005           # Learning Rate
WEIGHT_DECAY = 0.04
CHECKPOINT_DIR = "./checkpoints"

# Création du dossier de sauvegarde
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ==========================================
# FONCTION DE PERTE DINO (Loss)
# ==========================================
class DINOLoss(nn.Module):
    def __init__(self, out_dim, teacher_temp=0.04, student_temp=0.1):
        super().__init__()
        self.student_temp = student_temp
        self.teacher_temp = teacher_temp

    def forward(self, student_output, teacher_output):
        # Étudiant : Température + Softmax
        student_out = student_output / self.student_temp
        student_out = student_out.chunk(2)

        # Enseignant : Centrage + Température + Softmax
        teacher_out = torch.softmax(teacher_output / self.teacher_temp, dim=-1)
        teacher_out = teacher_out.detach().chunk(2)

        total_loss = 0
        n_loss_terms = 0
        for iq, q in enumerate(teacher_out):
            for v in range(len(student_out)):
                if v == iq: continue
                # Cross-Entropy Loss entre la vue de l'étudiant et celle du prof
                loss = torch.sum(-q * torch.nn.functional.log_softmax(student_out[v], dim=-1), dim=-1)
                total_loss += loss.mean()
                n_loss_terms += 1
        return total_loss / n_loss_terms

# ==========================================
# BOUCLE PRINCIPALE
# ==========================================
def main():
    # 1. Configuration Hardware
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"🚀 Démarrage de l'entraînement SSL sur : {device}")

    # 2. Chargement des données
    print(f"📂 Recherche des données dans : {DATA_PATH}")
    dataset = SSL_Dataset(data_path=DATA_PATH, crop_size=224)
    
    if len(dataset.files) == 0:
        print("❌ ARRÊT : Aucune donnée trouvée. Vérifiez vos dossiers.")
        return

    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)

    # 3. Initialisation des Modèles (Student & Teacher)
    # IMPORTANT : in_chans=7 pour les images satellites
    print("🧠 Construction des modèles ViT-Small (7 canaux)...")
    student = vits.vit_small(patch_size=16, in_chans=7)
    teacher = vits.vit_small(patch_size=16, in_chans=7)
    
    embed_dim = student.embed_dim

    # Têtes de projection DINO
    student_head = DINOHead(embed_dim, 65536, False)
    teacher_head = DINOHead(embed_dim, 65536, False)

    student = nn.Sequential(student, student_head).to(device)
    teacher = nn.Sequential(teacher, teacher_head).to(device)

    # Synchronisation initiale Teacher = Student
    teacher.load_state_dict(student.state_dict())
    # Le teacher ne s'entraîne pas par gradient (il est mis à jour par moyenne mobile)
    for p in teacher.parameters():
        p.requires_grad = False

    # Optimiseur
    optimizer = torch.optim.AdamW(student.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    dino_loss = DINOLoss(65536).to(device)

    # 4. Entraînement
    print("🔥 Début de l'entraînement...")
    
    loss_history = []
    for epoch in range(EPOCHS):
        total_loss = 0
        student.train()
        
        for i, batch_crops in enumerate(dataloader):
            # batch_crops est une liste de 2 Tenseurs [Vue1, Vue2]
            crops = [c.to(device, non_blocking=True) for c in batch_crops]
            
            optimizer.zero_grad()
            
            # Passage avant (Forward)
            student_output = [student(c) for c in crops]
            teacher_output = [teacher(c) for c in crops]
            
            # Calcul de la perte
            loss = dino_loss(torch.cat(student_output), torch.cat(teacher_output))
            
            # Rétropropagation (Backward)
            loss.backward()
            optimizer.step()
            
            # Mise à jour du Teacher (EMA - Exponential Moving Average)
            with torch.no_grad():
                m = 0.996 # Momentum
                for param_q, param_k in zip(student.parameters(), teacher.parameters()):
                    param_k.data.mul_(m).add_((1 - m) * param_q.detach().data)

            total_loss += loss.item()
            
            if i % 10 == 0:
                print(f"   [Epoch {epoch+1}/{EPOCHS}] Iter {i}/{len(dataloader)} - Loss: {loss.item():.4f}")

        avg_loss = total_loss / len(dataloader)
        loss_history.append(avg_loss)
        print(f"✅ FIN Epoch {epoch+1} - Moyenne Loss: {avg_loss:.4f}")
        
        # Sauvegarde du modèle (Uniquement le backbone du Teacher, sans la tête)
        # C'est ce fichier qu'on utilisera en Phase 2
        save_path = os.path.join(CHECKPOINT_DIR, "ssl_encoder.pth")
        torch.save(teacher[0].state_dict(), save_path)
        print(f"💾 Modèle sauvegardé : {save_path}")

    plt.figure(figsize=(10, 6))
    plt.plot(range(1, EPOCHS+1), loss_history, marker = 'o', label = 'SSL Training Loss')
    plt.xlabel("Epoques")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.legend()
    plt.savefig("courbe.png")
    print("\n🎉 Entraînement SSL terminé avec succès !")
    print(f"Le fichier de poids est prêt pour la Phase 2 : {os.path.abspath(save_path)}")

if __name__ == '__main__':
    main()
