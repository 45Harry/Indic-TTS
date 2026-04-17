# AI4Bharat Indic-TTS - Nepali Single-Speaker Setup

## Towards Building Text-To-Speech Systems for the Next Billion Users

> 🎉 Accepted at ICASSP 2023

Deep learning based text-to-speech (TTS) systems have been evolving rapidly with advances in model architectures, training methodologies, and generalization across speakers and languages. However, these advances have not been thoroughly investigated for Indian language speech synthesis. Such investigation is computationally expensive given the number and diversity of Indian languages, relatively lower resource availability, and the diverse set of advances in neural TTS that remain untested.  In this paper, we evaluate the choice of acoustic models, vocoders, supplementary loss functions, training schedules, and speaker and language diversity for Dravidian and Indo-Aryan languages. Based on this, we identify monolingual models with FastPitch and HiFi-GAN V1, trained jointly on male and female speakers to perform the best. With this setup, we train and evaluate TTS models for 13 languages and find our models to significantly improve upon existing models in all languages as measured by mean opinion scores. We open-source all models on the [Bhashini platform](https://bhashini.gov.in/ulca/model/explore-models).

**TL;DR:** We open-source SOTA Text-To-Speech models for 13 Indian languages: *Assamese, Bengali, Bodo, Gujarati, Hindi, Kannada, Malayalam, Manipuri, Marathi, Odia, Rajasthani, Tamil and Telugu*.

**Authors:** Gokul Karthik Kumar*, Praveen S V*, Pratyush Kumar, Mitesh M. Khapra, Karthik Nandakumar

**[[ArXiv Preprint](https://arxiv.org/abs/2211.09536)] [[Audio Samples](https://models.ai4bharat.org/#/tts/samples)] [[Try It Live](https://models.ai4bharat.org/#/tts)] [[Video](https://youtu.be/I3eo8IUAP7s)]**

## Unified architecture of our TTS system
<img src='images/architecture.png' width=1024>

## Results
<img src='images/evaluation.png' width=1024>

---

## Quick Start - Nepali Single-Speaker TTS

This repository has been configured for training a Nepali single-speaker TTS model with ~93 hours of female speech data.

### Current Dataset
| Metric | Value |
|--------|-------|
| **Language** | Nepali (ne) |
| **Speaker** | Female |
| **Total samples** | 47,923 |
| **Training samples** | 47,443 |
| **Test samples** | 480 |
| **Duration** | ~93 hours |
| **Sample rate** | 22,050 Hz |

### 1. Environment Setup

```bash
# Ensure you have Python 3.10 (required for TTS compatibility)
python3.10 --version

# Create virtual environment (already created)
cd /home/harry/Documents/Indic-TTS
source venv/bin/activate

# Verify installation
python -c "import torch; from TTS.tts.configs.fast_pitch_config import FastPitchConfig; print('All imports OK')"
```

### 2. Dataset Structure

The dataset is located at `dataset/ne/` with the following structure:

```
dataset/ne/
├── metadata.csv              # All 47,923 samples
├── metadata_train.csv        # Training set (47,443 samples)
├── metadata_test.csv         # Test set (480 samples)
├── metadata_train_female.csv # Training set (single speaker)
├── metadata_test_female.csv  # Test set (single speaker)
├── wavs/                     # Original audio (16kHz)
└── wavs-22k/                 # Resampled audio (22,050Hz)
```

### 3. Training

#### FastPitch Acoustic Model

```bash
cd /home/harry/Documents/Indic-TTS
sh run.sh
```

This will:
- Activate the virtual environment
- Start FastPitch training with the configured parameters
- Save checkpoints to `output/ne/fastpitch/`

**Training Configuration:**
- Model: FastPitch
- Hidden channels: 512
- Batch size: 32
- Learning rate: 0.0001 (NoamLR scheduler)
- Epochs: 2,500
- Mixed precision: Enabled

#### HiFi-GAN Vocoder (Optional)

```bash
cd /home/harry/Documents/Indic-TTS
source venv/bin/activate
sh configs/train_hifigan.sh
```

### 4. Inference

After training completes:

```bash
cd /home/harry/Documents/Indic-TTS
source venv/bin/activate

# Generate speech from text
python3 -m TTS.bin.synthesize \
    --text "नेपाली भाषामा टेक्स्ट टु स्पीच मोडल तालिम सफलतापूर्वक सकियो।" \
    --model_path output/store/ne/fastpitch/best_model.pth \
    --config_path output/store/ne/fastpitch/config.json \
    --vocoder_path output_vocoder/store/ne/hifigan/best_model.pth \
    --vocoder_config_path output_vocoder/store/ne/hifigan/config.json \
    --out_path output_wavs/samples_ne
```

---

## Original Setup Instructions

### Environment Setup (Original)

```bash
# 1. Create environment
sudo apt-get install libsndfile1-dev ffmpeg enchant
conda create -n tts-env python=3.10
conda activate tts-env

# 2. Setup PyTorch
pip3 install -U torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu113

# 3. Setup Trainer
git clone https://github.com/gokulkarthik/Trainer
cd Trainer
pip3 install -e .[all]
cd ..

# 4. Setup TTS
git clone https://github.com/gokulkarthik/TTS
cd TTS
pip3 install -e .[all]
cd ..

# 5. Install other requirements
pip3 install -r requirements.txt
```

### Data Setup (Original IndicTTS)

1. Format IndicTTS dataset in LJSpeech format using [preprocessing/FormatDatasets.ipynb](./preprocessing/FormatDatasets.ipynb)
2. Analyze IndicTTS dataset to check TTS suitability using [preprocessing/AnalyzeDataset.ipynb](./preprocessing/AnalyzeDataset.ipynb)

### Training Steps (Original)

1. Set the configuration with [main.py](./main.py), [vocoder.py](./vocoder.py), [configs](./configs) and [run.sh](./run.sh). Make sure to update the CUDA_VISIBLE_DEVICES in all these files.
2. Train and test by executing `sh run.sh`

### Inference (Original)

Trained model weight and config files can be downloaded at [this link.](https://github.com/AI4Bharat/Indic-TTS/releases/tag/v1-checkpoints-release)

```bash
python3 -m TTS.bin.synthesize --text <TEXT> \
    --model_path <LANG>/fastpitch/best_model.pth \
    --config_path <LANG>/config.json \
    --vocoder_path <LANG>/hifigan/best_model.pth \
    --vocoder_config_path <LANG>/hifigan/config.json \
    --out_path <OUT_PATH>
```

---

## File Structure

```
Indic-TTS/
├── main.py                           # Main training script (modified for custom dataset paths)
├── vocoder.py                        # HiFi-GAN vocoder training (fixed import error)
├── utils.py                          # Utility functions
├── run.sh                            # Training launcher (updated for Nepali)
├── requirements.txt                  # Python dependencies
├── venv/                             # Python 3.10 virtual environment
│
├── dataset/
│   └── ne/                           # Nepali dataset
│       ├── metadata*.csv
│       ├── wavs/                     # Original 16kHz audio
│       └── wavs-22k/                 # Resampled 22.05kHz audio
│
├── configs/
│   ├── train_fastpitch.sh            # FastPitch training config (updated)
│   ├── train_hifigan.sh              # HiFi-GAN training config (updated)
│   ├── test_fastpitch.sh             # Inference config (updated)
│   └── finetune_processed_audio_fastpitch.sh
│
├── preprocessing/
│   ├── prepare_single_speaker_dataset.py  # Dataset preparation script
│   ├── AnalyzeDataset-IndicTTS.ipynb
│   └── FormatDataset-IndicTTS.ipynb
│
├── output/                           # Training outputs
│   └── ne/                           # Nepali model checkpoints
│
├── Trainer/                          # Trainer package (local clone)
└── TTS/                              # TTS package (local clone)
```

## Modifications Made

1. **`main.py`**: Updated `normalize_dataset_path()` to handle absolute paths
2. **`vocoder.py`**: Fixed import error (`ossaudiodev` → removed), added `ne` to language choices
3. **`run.sh`**: Added venv activation, CUDA setup, and info printing
4. **`configs/train_fastpitch.sh`**: Updated for Nepali female speaker
5. **`configs/train_hifigan.sh`**: Updated for Nepali female speaker
6. **`configs/test_fastpitch.sh`**: Updated paths and sample text

## Troubleshooting

### CUDA out of memory
Reduce `--batch_size` in `configs/train_fastpitch.sh` (try 16 or 8)

### Slow training
Increase `--num_workers` (currently 4, try 8 if you have enough CPU cores)

### Import errors
Make sure you activated the virtual environment:
```bash
source venv/bin/activate
```

---

Code Reference: [https://github.com/coqui-ai/TTS](https://github.com/coqui-ai/TTS)



tts --text "नमस्ते, नेपाली भाषामा स्वागत छ। यो एउटा टेक्स्ट टु स्पीच प्रणाली हो जुन हामीले तयार पारेका हौं।" \
    --model_path /home/harry/Documents/Indic-TTS/output/ne_processed_audio_fastpitch/ne_fastpitch_processed_audio_all_None-April-09-2026_03+38PM-ad2461c/checkpoint_248000.pth \
    --config_path /home/harry/Documents/Indic-TTS/output/ne_processed_audio_fastpitch/ne_fastpitch_processed_audio_all_None-April-09-2026_03+38PM-ad2461c/config.json \
    --speakers_file /home/harry/Documents/Indic-TTS/output/ne_processed_audio_fastpitch/ne_fastpitch_processed_audio_all_None-April-09-2026_03+38PM-ad2461c/speakers.pth \
    --speaker_idx "processed_audio" \
    --out_path test_synthesis.wav
