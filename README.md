# Self-Supervised Learning for Deforestation Detection

**Advanced Deep Learning Project** **Authors:** Faysal EL-AZIZ, Mathéo VIDAL, Mathilde ZURITA
**Date:** February 25, 2026

---

## 1. Project Overview

### General Overview

This research and development project focuses on the automatic and accurate detection of deforestation in critical regions of Brazil: the Brazilian Legal Amazon and the Cerrado. Utilizing advanced Computer Vision and Deep Learning techniques, specifically with the PyTorch framework, we developed semantic segmentation models capable of identifying deforested areas from multispectral satellite images.

The growing impact of deforestation on biodiversity and the global climate demands efficient monitoring solutions. Our goal is to provide a modular and robust tool that assists researchers, environmental agencies, and policymakers in the rapid identification of deforestation events, contributing to the conservation of these vital biomes.
The current project contains the scripts to perform a change detection classification for remote sensing data, specifically for deforestation detection in two Brazilian biomes, the Amazon rainforest(Brazilian Legal Amazon) and Brazilian savannah (Cerrado). Several Neural Networks architectures have been included for use.

### Highlights and Key Features

Semantic Segmentation Models: Implementation and experimentation with state-of-the-art architectures (e.g., U-Net, DeepLabV3+, Transformer-based) optimized for deforestation detection and diferent backbones.
Multi-Biome Data: Use of a comprehensive dataset containing satellite imagery (Landsat) and deforestation annotations from three distinct regions of the Brazilian Legal Amazon and representative areas of the Cerrado.
PyTorch Framework: Full development of the training and inference pipeline in PyTorch, ensuring flexibility, performance, and ease of experimentation.
Modular and Replicable Code: Organized code structure that facilitates understanding, modification, and extension of the project to new regions, models, or data types.
Performance Metrics: Rigorous evaluation of models using segmentation metrics (IoU, F1-score, Precision, Recall) to ensure the robustness and reliability of detections.
Results Visualization: Generation of deforestation maps and confidence visualizations to facilitate the interpretation of model results.

## 2. Methodology
We propose a pipeline combining **Self-Supervised Learning (SSL)** and **Transfer Learning**.

### Project Structure

The following folder organization is designed to promote modularity, scalability, and clarity, essential characteristics in Computer Vision and Deep Learning projects.

```bash
.
├── data                                                        # Contains custom PyTorch Dataset definitions and related utilities
│   └── DeforestationDataset.py                                 # Custom PyTorch Dataset for loading deforestation imagery and masks
├── for_evaluation                                              # Documents asked by teachers
│   ├── VIDAL_ZURITA_EL-AZIZ_20_07_2017_image_R225_62_PA.npy    # Inference results
│   └── VIDAL_ZURITA_EL-AZIZ_Presentation.pdf                   # Oral support for project defense
├── deeplab                                                     # Implementation of DeepLabV3+ semantic segmentation model
│   ├── aspp.py                                                 # Atrous Spatial Pyramid Pooling (ASPP) module
│   ├── backbones                                               # Various backbone networks for DeepLab (e.g., encoders)
│   │   ├── drn.py                                              # Dilated Residual Network (DRN) backbone
│   │   ├── __init__.py                                         # Python package initialization
│   │   ├── mobilenet.py                                        # MobileNet backbone
│   │   ├── resnet.py                                           # ResNet backbone
│   │   └── xception.py                                         # Xception backbone
│   ├── decoder.py                                              # DeepLab's decoder module
│   ├── deeplab.py                                              # Main DeepLabV3+ model definition
│   └── sync_batchnorm                                          # Synchronized Batch Normalization implementation
│       ├── batchnorm.py                                        # Synchronized Batch Normalization layer
│       ├── comm.py                                             # Communication utilities for distributed sync_bn
│       ├── __init__.py                                         # Python package initialization
│       ├── replicate.py                                        # Module for replicating models across GPUs with sync_bn
│       └── unittest.py                                         # Unit tests for sync_batchnorm (can be ignored during normal use)
├── dino                                                        # DINO (self-supervised Vision Transformer) related implementations
│   ├── utils.py                                                # Utility functions for DINO (e.g., data augmentation, logging)
│   └── vision_transformer.py                                   # Vision Transformer (ViT) model implementation used in DINO
├── get_metrics.py                                              # Script to calculate and report various evaluation metrics
├── get_visuals.py                                              # Script to generate visual outputs (e.g., predicted masks, comparisons)
├── models                                                      # Generic model components or wrappers
│   ├── Decoder.py                                              # A generic decoder component (potentially shared or for other models)
│   ├── FeatureExtractor.py                                     # A generic feature extractor component (encoder-like)
│   └── models.py                                               # Main entry point or wrapper for different model configurations
├── options                                                     # Centralized configuration management using argparse
│   ├── baseoptions.py                                          # Base class for common command-line arguments
│   ├── deeplaboptions.py                                       # Specific options for DeepLab models
│   ├── deforestationoptions.py                                 # General options related to the deforestation dataset/task
│   ├── dinooptions.py                                          # Specific options for DINO-related configurations
│   ├── testoptions.py                                          # Options for the testing script
│   ├── trainoptions.py                                         # Options for the training script
│   └── visualoptions.py                                        # Options for visualization scripts
├── Prove.py                                                    # Script for demonstration, proof-of-concept, or specific testing (purpose to be clarified)
├── README.md                                                   # This project description file
├── test.py                                                     # Main script for model inference and testing
├── train.py                                                    # Main script for model training
├── utils                                                       # Collection of utility functions
│   ├── CustomLosses.py                                         # Implementations of custom loss functions for segmentation
│   └── tools.py                                                # General utility functions and helpers
└── vnet                                                        # Implementation of V-Net semantic segmentation model
    ├── decoder.py                                              # V-Net's decoder module
    └── vnet.py                                                 # Main V-Net model definition
```

### SSL Pre-training (DINO)
* **Architecture:** We utilize the DINO framework with a **Vision Transformer (ViT)** backbone.
* **Mechanism:** A student network learns to match the output of a teacher network.
* **Benefit:** This allows the model to learn useful features without requiring any labels.



### Data Augmentation Strategy
To force the network to learn invariant representations, we generate multiple views from the same image using :
* Random crops 
* Rotations 
* Blur 
* Scaling 

### Downstream Segmentation
* **Encoder:** We transfer the pre-trained ViT weights.
* **Decoder:** A segmentation head is added for pixel-wise classification.
* **Classes:** The model identifies **Forest**, **Deforested**, and **Background**.

## 3. Datasets
We utilize two distinct datasets :

| Dataset | Purpose | Characteristics | Link |
| :--- | :--- | :--- | :--- |
| **Amazon Dataset** | SSL Pre-training | Unlabeled multispectral images (.npy) used to learn representations. | [Amazon Biome](https://drive.google.com/drive/folders/1V4UdYors3m3eXaAHXgzPc99esjQOc3mq?usp=sharing) |
| **Cerrado Dataset** | Downstream Task | Includes segmentation masks; used for fine-tuning and evaluation. | [Cerrado](https://drive.google.com/drive/folders/14Jsw0LRcwifwBSPgFm1bZeDBQvewI8NC?usp=sharing) |

[Cerrado references](https://drive.google.com/drive/folders/1n9QZA_0V0Xh8SrW2rsFMvpjonLNQPJ96?usp=sharing)

* **Input Data:** Multispectral satellite images with 7 spectral bands.

## 4. Installation
```bash
pip install -r requirements.txt
```

## 5. Usage
### SSL Pretraining
```bash
python3 train_ssl.py {OPTIONS}
```
To train a segmentation model for the Legal Amazon and/or Cerrado, use the execute.py script wehre you can configure training parameters, model architecture, and data paths. Then, training, testing and metrics computation scripts will be executed sequentially.

```bash
python3 execute.py {OPTIONS}
```

## 6. Training Strategy
* **Initialization:** Fine-tuning starts with SSL-initialized weights, leading to faster convergence and better performance with less labeled data.
* **Loss Function:** `CrossEntropyLoss`.

## 7. Results
The model reached high accuracy quickly, confirming the effectiveness of the learned features.

### Validation Results Summary
The best overall performance was achieved at **Epoch 2**.

| Epoch | F1 Score | Precision | IoU |
| :--- | :--- | :--- | :--- |
| 0 | 91.98 | 95.11 | 85.59 |
| 1 | 95.66 | 95.51 | 91.81 |
| 2 | **96.60** | 95.11 | **93.51** |
| 3 | 95.38 | 93.77 | 91.30 |
| 4 | 91.02 | 87.90 | 83.92 |



### Performance Evolution
* **Loss:** Rapid decrease with stable convergence
* **F1 Score:** Quick improvement peaking at.
* **Overfitting:** Slight performance decline observed after Epoch 2

## 8. Conclusion
Our pipeline demonstrates that **Self-Supervised Learning** enables high deforestation detection performance even with limited labeled data.
1. SSL pre-training on the Amazon dataset
2. Transfer of learned representations
3. Fine-tuning on the Cerrado dataset
4. High-performance segmentation results