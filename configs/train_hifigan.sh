python3 vocoder.py --dataset_name indictts \
    --language ne \
    --speaker female \
    --dataset_path /home/harry/Documents/Indic-TTS/dataset/ne \
    --batch_size 32 \
    --batch_size_eval 32 \
    --epochs 5000 \
    --port 10004 \
    --mixed_precision t \
    --output_path output_vocoder/ne 