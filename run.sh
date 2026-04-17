#!/bin/bash
# Training script for Nepali single-speaker TTS (FastPitch + HiFi-GAN)
# Dataset: ~93 hours of female speech, 47,923 samples

# Activate virtual environment
source venv/bin/activate

# Set CUDA device (change if needed)
export CUDA_VISIBLE_DEVICES=0

echo "========================================="
echo "Training Nepali FastPitch TTS Model"
echo "========================================="
echo "Language: Nepali (ne)"
echo "Speaker: female"
echo "Dataset: /home/harry/Documents/Indic-TTS/dataset/ne"
echo "Samples: 47,443 train / 480 test"
echo "========================================="

sh configs/train_fastpitch.sh

