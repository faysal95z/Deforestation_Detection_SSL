import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import dino.vision_transformer as vits
from collections import OrderedDict
from utils import *
from deeplab.deeplab import DeepLab
from vnet.vnet import VNet

import torch
import torch.nn as nn
import dino.vision_transformer as vits
from collections import OrderedDict

import torch
import torch.nn as nn
import dino.vision_transformer as vits
from collections import OrderedDict

class DinoFeaturizer(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.patch_size = self.args.dino_patch_size
        arch = self.args.dino_arch

        # 1. Initialisation (Force 14 canaux)
        self.model = vits.__dict__[arch](
            patch_size=self.patch_size,
            in_chans=14, 
            num_classes=0
        )
        
        # 2. Chargement des poids
        if args.fe_pretrained_weights != "None":
            print(f"Chargement poids: {self.args.fe_pretrained_weights}")
            if torch.cuda.is_available():
                state_dict = torch.load(self.args.fe_pretrained_weights)
            else:
                state_dict = torch.load(self.args.fe_pretrained_weights, map_location="cpu")

            if "teacher" in state_dict: state_dict = state_dict["teacher"]
            
            state_dict = {k.replace("module.", "").replace("backbone.", "").replace("model.", ""): v for k, v in state_dict.items()}
            
            # Filtre Head
            new_state_dict = OrderedDict()
            for k,v in state_dict.items():
                if 'head.' not in k: new_state_dict[k] = v
            
            # Correctif 7 -> 14 Canaux
            key_patch = "patch_embed.proj.weight"
            if key_patch in new_state_dict:
                w = new_state_dict[key_patch]
                if w.shape[1] == 7 and self.model.patch_embed.proj.weight.shape[1] == 14:
                    print("🛠️  CORRECTIF : Duplication des poids 7->14 canaux")
                    new_w = torch.cat([w, w], dim=1)
                    new_state_dict[key_patch] = new_w

            msg = self.model.load_state_dict(new_state_dict, strict=False)
        
        # Attribut nécessaire pour UNETR
        self.n_feats = 384 if arch == "vit_small" else 768

    def forward(self, img, n=1):
        # Initialisation de la liste des features
        image_feat = []
        
        # --- CORRECTIF CRUCIAL POUR UNETR ---
        # UNETR a besoin de l'image brute en premier élément de la liste
        # pour faire fonctionner ses skip connections (x[-5]).
        if hasattr(self.args, 'segmentationhead_arch') and self.args.segmentationhead_arch == 'unetr':
            image_feat.append(img)
        # ------------------------------------

        # Gestion de la liste des couches [2, 5, 8, 11]
        if isinstance(n, list):
            # On récupère toutes les couches disponibles (ex: 12 pour ViT-Small)
            nb_blocks = len(self.model.blocks)
            # DINO renvoie un tuple (features, attn, qkv) ou juste features selon version
            # Ici on utilise get_intermediate_feat avec n=int pour tout récupérer
            out = self.model.get_intermediate_feat(img, n=nb_blocks)
            
            # Gestion des formats de retour variables de DINO
            if isinstance(out, tuple): 
                feat_all = out[0] # (feat, attn, qkv)
            else: 
                feat_all = out    # Juste feat
            
            for idx in n:
                # Sécurité : on ne prend que si l'index existe
                if idx < len(feat_all):
                    feat = feat_all[idx]
                    
                    # Reshape (Batch, Canaux, H, W)
                    h, w = img.shape[2] // self.patch_size, img.shape[3] // self.patch_size
                    f = feat[:, 1:, :].reshape(feat.shape[0], h, w, -1).permute(0, 3, 1, 2)
                    
                    image_feat.append(f)
            
            return image_feat
            
        else:
            # Cas simple (n=1)
            out = self.model.get_intermediate_feat(img, n=1)
            if isinstance(out, tuple): feat = out[0][0]
            else: feat = out[0]
                
            h, w = img.shape[2] // self.patch_size, img.shape[3] // self.patch_size
            f = feat[:, 1:, :].reshape(feat.shape[0], h, w, -1).permute(0, 3, 1, 2)
            
            # Pour le cas simple, on renvoie souvent le tenseur direct, 
            # mais si c'est UNETR, il attendra peut-être une liste. 
            # Vu votre config, vous passerez dans le if précédent.
            return f

class DeepLabFeaturizer(nn.Module):
    def __init__(self, args):
        super(DeepLabFeaturizer, self).__init__()
        self.args = args
        self.output_stride = self.args.deeplaboutput_stride
        self.backbone = self.args.deeplabbackbone
        self.imagenet_pretrain = self.args.deeplab_imagenet_pretrain
        self.model = DeepLab(backbone=self.backbone, output_stride=self.output_stride, input_channles = self.args.input_nc, pretrained = self.imagenet_pretrain)
        if args.fe_pretrained_weights != "None":
            state_dict = torch.load(self.args.fe_pretrained_weights, map_location="cpu")

            # remove `module.` prefix
            state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

            # remove `model.` prefix
            state_dict = {k.replace("model.", ""): v for k, v in state_dict.items()}

            msg = self.model.load_state_dict(state_dict, strict=True)
            print('Pretrained weights found at {} and loaded with msg: {}'.format(self.args.fe_pretrained_weights, msg))
    
    def forward(self, img):
        features = []
        image_feat, low_level_features = self.model(img)
        features.append(low_level_features)
        features.append(image_feat)
        return features
    
class VnetFeaturizer(nn.Module):
    def __init__(self, args):
        super(VnetFeaturizer, self).__init__()
        self.args = args
        self.model = VNet(self.args)

        if args.fe_pretrained_weights != "None":
            state_dict = torch.load(self.args.fe_pretrained_weights, map_location="cpu")

            # remove `module.` prefix
            state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

            # remove `model.` prefix
            state_dict = {k.replace("model.", ""): v for k, v in state_dict.items()}

            msg = self.model.load_state_dict(state_dict, strict=True)
            print('Pretrained weights found at {} and loaded with msg: {}'.format(self.args.fe_pretrained_weights, msg))
    
    def forward(self, img):
        features = []
        x_last, x0, x1, x2 = self.model(img)
        features.append(x0) 
        features.append(x1)
        features.append(x2)
        features.append(x_last)
        return features

