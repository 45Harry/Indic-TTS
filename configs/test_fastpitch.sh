python3 -m TTS.bin.synthesize --text "नेपाली भाषामा टेक्स्ट टु स्पीच मोडल तालिम सफलतापूर्वक सकियो।" \
    --model_path output/store/ne/fastpitch/best_model.pth \
    --config_path output/store/ne/fastpitch/config.json \
    --vocoder_path output_vocoder/store/ne/hifigan/best_model.pth \
    --vocoder_config_path output_vocoder/store/ne/hifigan/config.json \
    --out_path output_wavs/samples_ne

python3 scripts/evaluate_mcd.py \
    output_wavs/samples_ne/ \
    /home/harry/Documents/Indic-TTS/dataset/ne/wavs-22k

python3 scripts/evaluate_f0.py \
    output_wavs/samples_ne/ \
    /home/harry/Documents/Indic-TTS/dataset/ne/wavs-22k
