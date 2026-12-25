#  Copyright 2023 The HuggingFace Team. All rights reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
import base64
import importlib.util
import json
import os
import shutil
import tempfile
import time
import unittest
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import openvino as ov
import torch
from huggingface_hub import constants, scan_cache_dir

import optimum.exporters.openvino  # noqa: F401 (registers OpenVINO export configs in TasksManager)
from optimum.exporters.tasks import TasksManager
from optimum.intel.utils.import_utils import _transformers_version, is_transformers_version


SEED = 42

F32_CONFIG = {"INFERENCE_PRECISION_HINT": "f32"}

TENSOR_ALIAS_TO_TYPE = {"pt": torch.Tensor, "np": np.ndarray}

OPENVINO_DEVICE = os.getenv("OPENVINO_TEST_DEVICE", "CPU")

HUB_MODEL_NAMES = {
    "afmoe": "optimum-intel-internal-testing/tiny-random-trinity",
    "albert": "optimum-intel-internal-testing/tiny-random-albert",
    "aquila": "optimum-intel-internal-testing/tiny-random-aquilachat",
    "aquila2": "optimum-intel-internal-testing/tiny-random-aquila2",
    "arcee": "optimum-intel-internal-testing/tiny-random-ArceeForCausalLM",
    "arctic": "optimum-intel-internal-testing/tiny-random-snowflake",
    "audio-spectrogram-transformer": "optimum-intel-internal-testing/tiny-random-ast",
    "bge": "optimum-intel-internal-testing/bge-small-en-v1.5",
    "beit": "optimum-intel-internal-testing/tiny-random-BeitForImageClassification",
    "bert": "optimum-intel-internal-testing/tiny-random-bert",
    "bart": "hf-internal-testing/tiny-random-BartModel",
    "baichuan2": "optimum-intel-internal-testing/tiny-random-baichuan2",
    "baichuan2-13b": "optimum-intel-internal-testing/tiny-random-baichuan2-13b",
    "bigbird_pegasus": "optimum-intel-internal-testing/tiny-random-bigbird_pegasus",
    "biogpt": "optimum-intel-internal-testing/tiny-random-BioGptForCausalLM",
    "bitnet": "optimum-intel-internal-testing/tiny-random-bitnet",
    "blenderbot-small": "optimum-intel-internal-testing/tiny-random-BlenderbotModel",
    "blenderbot": "optimum-intel-internal-testing/tiny-random-BlenderbotModel",
    "bloom": "optimum-intel-internal-testing/tiny-random-BloomModel",
    "camembert": "optimum-intel-internal-testing/tiny-random-camembert",
    "clip": "optimum-intel-internal-testing/tiny-random-CLIPModel",
    "convbert": "optimum-intel-internal-testing/tiny-random-ConvBertForSequenceClassification",
    "cohere": "optimum-intel-internal-testing/tiny-random-CohereForCausalLM",
    "cohere2": "optimum-intel-internal-testing/tiny-random-aya-base",
    "chatglm": "optimum-intel-internal-testing/tiny-random-chatglm",
    "chatglm4": "optimum-intel-internal-testing/tiny-random-chatglm4",
    "codegen": "optimum-intel-internal-testing/tiny-random-CodeGenForCausalLM",
    "codegen2": "optimum-intel-internal-testing/tiny-random-codegen2",
    "data2vec-text": "optimum-intel-internal-testing/tiny-random-Data2VecTextModel",
    "data2vec-vision": "optimum-intel-internal-testing/tiny-random-Data2VecVisionModel",
    "data2vec-audio": "optimum-intel-internal-testing/tiny-random-Data2VecAudioModel",
    "dbrx": "optimum-intel-internal-testing/tiny-random-dbrx",
    "deberta": "optimum-intel-internal-testing/tiny-random-deberta",
    "deberta-v2": "optimum-intel-internal-testing/tiny-random-DebertaV2Model",
    "decilm": "optimum-intel-internal-testing/tiny-random-decilm",
    "deepseek": "optimum-intel-internal-testing/tiny-random-deepseek-v3",
    "deepseek_ocr2": "optimum-intel-internal-testing/tiny-random-deepseek-ocr-2",
    "deit": "optimum-intel-internal-testing/tiny-random-DeiTModel",
    "convnext": "optimum-intel-internal-testing/tiny-random-convnext",
    "convnextv2": "optimum-intel-internal-testing/tiny-random-ConvNextV2Model",
    "distilbert": "optimum-intel-internal-testing/tiny-random-distilbert",
    "distilbert-ov": "optimum-intel-internal-testing/ov-tiny-random-distilbert",
    "donut": "optimum-internal-testing/tiny-random-VisionEncoderDecoderModel-donut",
    "donut-swin": "optimum-intel-internal-testing/tiny-random-DonutSwinModel",
    "detr": "optimum-intel-internal-testing/tiny-random-DetrModel",
    "electra": "optimum-intel-internal-testing/tiny-random-electra",
    "esm": "optimum-intel-internal-testing/tiny-random-EsmModel",
    "eurobert": "optimum-intel-internal-testing/tiny-random-EuroBertModel",
    "exaone": "optimum-intel-internal-testing/tiny-random-exaone",
    "exaone4": "optimum-intel-internal-testing/tiny-random-exaone4",
    "gemma": "optimum-intel-internal-testing/tiny-random-GemmaForCausalLM",
    "gemma2": "optimum-intel-internal-testing/tiny-random-gemma2",
    "got_ocr2": "optimum-intel-internal-testing/tiny-random-got-ocr2-hf",
    "gemma3_text": "optimum-intel-internal-testing/tiny-random-gemma3-text",
    "gemma3": "optimum-intel-internal-testing/tiny-random-gemma3",
    "gemma3n": "optimum-intel-internal-testing/tiny-random-gemma3n",
    "gemma3n_text": "optimum-intel-internal-testing/tiny-random-gemma3n-text",
    "gemma4": "optimum-intel-internal-testing/tiny-random-gemma4",
    "gemma4_assistant": "optimum-intel-internal-testing/tiny-random-gemma4-assistant",
    "gemma4_dflash": "optimum-intel-internal-testing/tiny-random-gemma4-dflash",
    "gemma4_moe": "optimum-intel-internal-testing/tiny-random-gemma4-moe",
    "gemma4_unified": "optimum-intel-internal-testing/tiny-random-gemma4-unified",
    "gemma4_unified-it": "optimum-intel-internal-testing/tiny-random-gemma4-unified-it",
    "falcon": "optimum-intel-internal-testing/really-tiny-falcon-testing",
    "falcon-40b": "optimum-intel-internal-testing/tiny-random-falcon-40b",
    "falcon_mamba": "optimum-intel-internal-testing/tiny-falcon-mamba",
    "flaubert": "optimum-intel-internal-testing/tiny-random-flaubert",
    "flux": "optimum-intel-internal-testing/tiny-random-flux",
    "flux-fill": "optimum-intel-internal-testing/tiny-random-flux-fill",
    "gpt_bigcode": "optimum-intel-internal-testing/tiny-random-GPTBigCodeModel",
    "gpt2": "optimum-intel-internal-testing/tiny-random-gpt2",
    "gpt2-with-cache-ov": "optimum-intel-internal-testing/ov-tiny-random-gpt2-with-cache",
    "gpt2-without-cache-ov": "optimum-intel-internal-testing/ov-tiny-random-gpt2-without-cache",
    "gpt_neo": "optimum-intel-internal-testing/tiny-random-GPTNeoModel",
    "gpt_neox": "optimum-intel-internal-testing/tiny-random-GPTNeoXForCausalLM",
    "gpt_neox_japanese": "optimum-intel-internal-testing/tiny-random-GPTNeoXJapaneseForCausalLM",
    "gpt_oss": "optimum-intel-internal-testing/tiny-GptOssForCausalLM",
    "gpt_oss_mxfp4": "optimum-intel-internal-testing/tiny-random-gpt-oss-mxfp4",
    "gptj": "optimum-intel-internal-testing/tiny-random-GPTJModel",
    "granite": "optimum-intel-internal-testing/tiny-random-granite",
    "granitemoe": "optimum-intel-internal-testing/tiny-random-granite-moe",
    "granitemoehybrid": "optimum-intel-internal-testing/tiny-random-granitemoehybrid",
    "hubert": "optimum-intel-internal-testing/tiny-random-HubertModel",
    "hunyuan_v1_dense": "optimum-intel-internal-testing/tiny-random-hunyuan-v1-dense",
    "ibert": "optimum-intel-internal-testing/tiny-random-ibert",
    "idefics3": "optimum-intel-internal-testing/tiny-random-Idefics3ForConditionalGeneration",
    "internlm": "optimum-intel-internal-testing/tiny-random-internlm",
    "internlm2": "optimum-intel-internal-testing/tiny-random-internlm2",
    "internvl_chat": "optimum-intel-internal-testing/tiny-random-internvl2",
    "jais": "optimum-intel-internal-testing/tiny-random-jais",
    "kokoro": "optimum-intel-internal-testing/tiny-random-kokoro",
    "levit": "optimum-intel-internal-testing/tiny-random-LevitModel",
    "lfm2": "optimum-intel-internal-testing/tiny-random-lfm2",
    "lfm2_moe": "optimum-intel-internal-testing/tiny-random-lfm2-moe",
    "lfm3": "optimum-intel-internal-testing/tiny-random-lfm3",
    "lfm3_vl": "optimum-intel-internal-testing/tiny-random-lfm3-vl",
    "lfm3_omni": "optimum-intel-internal-testing/tiny-random-lfm3-omni",
    "longt5": "optimum-intel-internal-testing/tiny-random-longt5",
    "llama": "optimum-intel-internal-testing/tiny-random-LlamaForCausalLM",
    "llama_awq": "optimum-intel-internal-testing/tiny-random-LlamaForCausalLM",
    "llama_compressed_tensors": "optimum-intel-internal-testing/tiny-random-llama-compressed-tensors",
    "llama4": "optimum-intel-internal-testing/tiny-random-llama4",
    "llava": "optimum-intel-internal-testing/tiny-random-llava",
    "llava_next": "optimum-intel-internal-testing/tiny-random-llava-next",
    "llava_next_mistral": "optimum-intel-internal-testing/tiny-random-llava-next-mistral",
    "llava_next_video": "optimum-intel-internal-testing/tiny-random-llava-next-video",
    "m2m_100": "optimum-intel-internal-testing/tiny-random-m2m_100",
    "olmo2": "optimum-intel-internal-testing/tiny-random-olmo2",
    "opt": "optimum-intel-internal-testing/tiny-random-OPTModel",
    "opt125m": "optimum-intel-internal-testing/opt-125m",
    "opt_gptq": "optimum-intel-internal-testing/opt-125m-gptq-4bit",
    "maira2": "optimum-intel-internal-testing/tiny-random-maira2",
    "mamba": "optimum-intel-internal-testing/tiny-mamba",
    "marian": "optimum-intel-internal-testing/tiny-marian-en-de",
    "mbart": "optimum-intel-internal-testing/tiny-random-mbart",
    "minicpm": "optimum-intel-internal-testing/tiny-random-minicpm",
    "minicpm3": "optimum-intel-internal-testing/tiny-random-minicpm3",
    "minicpm5_moe": "optimum-intel-internal-testing/tiny-random-minicpm5-moe",
    "minicpmv": "optimum-intel-internal-testing/tiny-random-minicpmv-2_6",
    "minicpmv4_6": "optimum-intel-internal-testing/tiny-random-minicpm-v-4_6",
    "minicpmv4_7": "optimum-intel-internal-testing/tiny-random-minicpmv47",
    "minicpmv4_7_dspark": "optimum-intel-internal-testing/tiny-random-minicpmv47-dspark",
    "minicpm_ocr": "optimum-intel-internal-testing/tiny-random-minicpm-ocr",
    "minicpmo": "optimum-intel-internal-testing/tiny-random-MiniCPM-o-2_6",
    "minicpm_v4_5": "optimum-intel-internal-testing/tiny-random-minicpm-v-4_5",
    "mistral": "optimum-intel-internal-testing/tiny-random-mistral",
    "mistral-nemo": "optimum-intel-internal-testing/tiny-random-mistral-nemo",
    "mistral3": "optimum-intel-internal-testing/tiny-random-mistral3",
    "ministral3": "optimum-intel-internal-testing/tiny-random-ministral3",
    "mixtral": "optimum-intel-internal-testing/tiny-mixtral",
    "mixtral_awq": "optimum-intel-internal-testing/tiny-mixtral-AWQ-4bit",
    "mobilebert": "optimum-intel-internal-testing/tiny-random-MobileBertModel",
    "mobilenet_v1": "optimum-intel-internal-testing/mobilenet_v1_0.75_192",
    "mobilenet_v2": "optimum-intel-internal-testing/tiny-random-MobileNetV2Model",
    "mobilevit": "optimum-intel-internal-testing/tiny-random-mobilevit",
    "mpt": "optimum-intel-internal-testing/tiny-random-MptForCausalLM",
    "mpnet": "optimum-intel-internal-testing/tiny-random-MPNetModel",
    "muse_glimmer": "optimum-intel-internal-testing/tiny-random-muse-glimmer",
    "muse_glimmer_assistant": "optimum-intel-internal-testing/tiny-random-muse-glimmer-assistant",
    "mt5": "optimum-intel-internal-testing/mt5-tiny-random",
    "llava-qwen2": "optimum-intel-internal-testing/tiny-random-nanollava",
    "nanollava_vision_tower": "optimum-intel-internal-testing/tiny-random-siglip",
    "nemotron_h": "optimum-intel-internal-testing/tiny-random-nemotron-h",
    "nystromformer": "optimum-intel-internal-testing/tiny-random-NystromformerModel",
    "olmo": "optimum-intel-internal-testing/tiny-random-olmo-hf",
    "orion": "optimum-intel-internal-testing/tiny-random-orion",
    "ouro": "optimum-intel-internal-testing/tiny-random-ouro",
    "pegasus": "optimum-intel-internal-testing/tiny-random-pegasus",
    "perceiver_text": "optimum-intel-internal-testing/tiny-random-language_perceiver",
    "perceiver_vision": "optimum-intel-internal-testing/tiny-random-vision_perceiver_conv",
    "persimmon": "optimum-intel-internal-testing/tiny-random-PersimmonForCausalLM",
    "pix2struct": "optimum-intel-internal-testing/pix2struct-tiny-random",
    "phi": "optimum-intel-internal-testing/tiny-random-PhiForCausalLM",
    "phi3": "optimum-intel-internal-testing/tiny-random-Phi3ForCausalLM",
    "phi3-longrope": "optimum-intel-internal-testing/tiny-random-phi3-longrope",
    "phimoe": "optimum-intel-internal-testing/phi-3.5-moe-tiny-random",
    "phi3_v": "optimum-intel-internal-testing/tiny-random-phi3-vision",
    "phi4mm": "optimum-intel-internal-testing/tiny-random-phi-4-multimodal",
    "phi4mm_lora": "optimum-intel-internal-testing/tiny-random-phi-4-multimodal-lora",
    "poolformer": "optimum-intel-internal-testing/tiny-random-PoolFormerModel",
    "qwen": "optimum-intel-internal-testing/tiny-random-qwen",
    "qwen2": "optimum-intel-internal-testing/tiny-dummy-qwen2",
    "qwen2_moe": "optimum-intel-internal-testing/tiny-random-qwen1.5-moe",
    "qwen2_vl": "optimum-intel-internal-testing/tiny-random-qwen2vl",
    "qwen2_5_vl": "optimum-intel-internal-testing/tiny-random-qwen2.5-vl",
    "qwen3": "optimum-intel-internal-testing/tiny-random-qwen3",
    "qwen3_moe": "optimum-intel-internal-testing/tiny-random-qwen3moe",
    "qwen3_vl": "optimum-intel-internal-testing/tiny-random-qwen3-vl",
    "qwen3_vl_embedding": "optimum-intel-internal-testing/tiny-random-qwen3-vl-embedding",
    "qwen3_omni_moe": "optimum-intel-internal-testing/tiny-random-qwen3-omni",
    "qwen3_tts": "optimum-intel-internal-testing/tiny-random-qwen3-tts",
    "qwen3_next": "optimum-intel-internal-testing/tiny-random-qwen3-next",
    "qwen3_5": "optimum-intel-internal-testing/tiny-random-qwen3.5",
    "qwen3_5_compressed_tensors": "optimum-intel-internal-testing/tiny-random-qwen3.5-compressed-tensors",
    "qwen3_5_mtp": "optimum-intel-internal-testing/tiny-random-qwen3.5-mtp",
    "qwen3_5_seq_cls": "optimum-intel-internal-testing/tiny-random-qwen3.5-seq-cls",
    "qwen3_5_dflash": "optimum-intel-internal-testing/tiny-random-qwen3.5-dflash",
    "qwen3_5_moe": "optimum-intel-internal-testing/tiny-random-qwen3.5-moe",
    "qwen3_5_moe_mtp": "optimum-intel-internal-testing/tiny-random-qwen3.5-moe-mtp",
    "qwen4_exp": "optimum-intel-internal-testing/tiny-random-qwen38-flash-next",
    "qwen4": "optimum-intel-internal-testing/tiny-random-qwen4",
    "qwen4_moe": "optimum-intel-internal-testing/tiny-random-qwen4-moe",
    "qwen3_5_moe_mtp_legacy_weights": "optimum-intel-internal-testing/tiny-random-qwen3.5-moe-mtp-legacy",
    "qwen3_5_moe_dflash": "optimum-intel-internal-testing/tiny-random-qwen3.5-moe-dflash",
    "qwen3_asr": "optimum-intel-internal-testing/tiny-random-qwen3-asr",
    "qwen3_dflash": "optimum-intel-internal-testing/tiny-random-qwen3-dflash",
    "qwen3_deepspec_dflash": "optimum-intel-internal-testing/tiny-random-qwen3-deepspec-dflash",
    "qwen3_dflash2": "optimum-intel-internal-testing/tiny-random-qwen3-dflash2",
    "qwen4_dflash2": "optimum-intel-internal-testing/tiny-random-qwen4-dflash2",
    "fun_asr": "optimum-intel-internal-testing/tiny-random-fun-asr",
    "sense_voice": "optimum-intel-internal-testing/tiny-random-sense-voice-small",
    "rembert": "optimum-intel-internal-testing/tiny-random-rembert",
    "resnet": "optimum-intel-internal-testing/tiny-random-resnet",
    "roberta": "optimum-intel-internal-testing/tiny-random-roberta",
    "roformer": "optimum-intel-internal-testing/tiny-random-roformer",
    "segformer": "optimum-intel-internal-testing/tiny-random-SegformerModel",
    "sentence-transformers-bert": "optimum-intel-internal-testing/stsb-bert-tiny-safetensors",
    "sam": "optimum-intel-internal-testing/sam-vit-tiny-random",
    "smollm3": "optimum-intel-internal-testing/tiny-random-smollm3",
    "smolvlm": "optimum-intel-internal-testing/tiny-random-smolvlm2",
    "speecht5": "optimum-intel-internal-testing/tiny-random-SpeechT5ForTextToSpeech",
    "speech_to_text": "optimum-intel-internal-testing/tiny-random-Speech2TextModel",
    "squeezebert": "optimum-intel-internal-testing/tiny-random-squeezebert",
    "stable-diffusion": "optimum-intel-internal-testing/tiny-stable-diffusion-torch",
    "stable-diffusion-with-safety-checker": "optimum-intel-internal-testing/tiny-random-stable-diffusion-with-safety-checker",
    "stable-diffusion-with-custom-variant": "optimum-intel-internal-testing/tiny-stable-diffusion-torch-custom-variant",
    "stable-diffusion-with-textual-inversion": "optimum-intel-internal-testing/tiny-stable-diffusion-with-textual-inversion",
    "stable-diffusion-openvino": "optimum-intel-internal-testing/tiny-stable-diffusion-openvino",
    "stable-diffusion-xl": "optimum-intel-internal-testing/tiny-random-stable-diffusion-xl",
    "stable-diffusion-xl-refiner": "optimum-intel-internal-testing/tiny-random-stable-diffusion-xl-refiner",
    "stable-diffusion-3": "optimum-intel-internal-testing/stable-diffusion-3-tiny-random",
    "stablelm": "optimum-intel-internal-testing/tiny-random-StableLmForCausalLM",
    "starcoder2": "optimum-intel-internal-testing/tiny-random-Starcoder2ForCausalLM",
    "siglip": "optimum-intel-internal-testing/tiny-random-SiglipModel",
    "latent-consistency": "optimum-intel-internal-testing/tiny-random-latent-consistency",
    "sew": "optimum-intel-internal-testing/tiny-random-SEWModel",
    "sew-d": "optimum-intel-internal-testing/sew-d-tiny-100k-ft-ls100h",
    "swin": "optimum-intel-internal-testing/tiny-random-SwinModel",
    "swin-window": "optimum-intel-internal-testing/tiny-random-swin-patch4-window7-224",
    "t5": "optimum-intel-internal-testing/tiny-random-t5",
    "trocr": "optimum-intel-internal-testing/trocr-small-handwritten",
    "unispeech": "optimum-intel-internal-testing/tiny-random-unispeech",
    "unispeech-sat": "optimum-intel-internal-testing/tiny-random-UnispeechSatModel",
    "vit": "optimum-intel-internal-testing/tiny-random-vit",
    "vit-with-attentions": "optimum-intel-internal-testing/vit-with-attentions",
    "vit-with-hidden-states": "optimum-intel-internal-testing/vit-with-hidden_states",
    "vision-encoder-decoder": "optimum-intel-internal-testing/tiny-random-VisionEncoderDecoderModel-vit-gpt2",
    "wavlm": "optimum-intel-internal-testing/tiny-random-WavlmModel",
    "wav2vec2": "optimum-intel-internal-testing/wav2vec2-random-tiny-classifier",
    "wav2vec2-hf": "optimum-intel-internal-testing/tiny-random-Wav2Vec2Model",
    "wav2vec2-conformer": "optimum-intel-internal-testing/tiny-random-wav2vec2-conformer",
    "whisper": "optimum-intel-internal-testing/tiny-random-whisper",
    "xlm": "optimum-intel-internal-testing/tiny-random-xlm",
    "xlm-roberta": "optimum-intel-internal-testing/tiny-random-xlm-roberta",
    "xglm": "optimum-intel-internal-testing/tiny-random-XGLMForCausalLM",
    "xverse": "optimum-intel-internal-testing/tiny-random-xverse",
    "glm4": "optimum-intel-internal-testing/tiny-random-glm4",
    "glm": "optimum-intel-internal-testing/tiny-random-glm-edge",
    "open-clip": "optimum-intel-internal-testing/tiny-open-clip-model",
    "open-clip-ov": "optimum-intel-internal-testing/tiny-open-clip-model",
    "st-bert": "optimum-intel-internal-testing/all-MiniLM-L6-v2",
    "st-mpnet": "optimum-intel-internal-testing/all-mpnet-base-v2",
    "sana": "optimum-intel-internal-testing/tiny-random-sana",
    "sana-sprint": "optimum-intel-internal-testing/tiny-random-sana-sprint",
    "ltx-video": "optimum-intel-internal-testing/tiny-random-ltx-video",
    "ltx-video-0.9.5": "optimum-intel-internal-testing/tiny-random-ltx-video-0.9.5",
    "qwenimage": "optimum-intel-internal-testing/tiny-random-qwen-image",
    "qwenimage21": "optimum-intel-internal-testing/tiny-random-qwen-image-2.1",
    "ltx2": "optimum-intel-internal-testing/tiny-random-ltx2",
    "ltx2.3": "optimum-intel-internal-testing/tiny-random-ltx2.3",
    "ltx2.5": "optimum-intel-internal-testing/tiny-random-ltx2.5",
    "zamba2": "optimum-intel-internal-testing/tiny-random-zamba2",
    "qwen3_eagle3": "optimum-intel-internal-testing/qwen3-eagle3",
    "qwen3_eagle3_target": "Qwen/Qwen3-1.7B",
    "flux.2-klein": "optimum-intel-internal-testing/tiny-random-flux.2-klein",
    "z-image": "optimum-intel-internal-testing/tiny-random-z-image",
    "qwen3_vl_eagle3": "optimum-intel-internal-testing/tiny-random-qwen3-vl-eagle3",
    "qwen3_vl_eagle3_target": "optimum-intel-internal-testing/tiny-random-qwen3-vl-layer10",
    "videochat_flash_qwen": "optimum-intel-internal-testing/tiny-videochat-flash-qwen",
}


def _resolve_cached_model_paths(model_names: dict) -> dict:
    try:
        if not os.path.exists(constants.HF_HUB_CACHE):
            return model_names

        repo_id_to_local_paths = {}
        for repo in scan_cache_dir().repos:
            if not repo.revisions:
                continue
            best = None
            for rev in sorted(repo.revisions, key=lambda r: r.last_modified, reverse=True):
                file_names = {f.file_name for f in rev.files}
                if "config.json" not in file_names:
                    continue
                # Skip repos with custom Python code — their Hub repos can add new .py
                # files that a stale local snapshot won't have, causing FileNotFoundError
                if any(f.endswith(".py") for f in file_names):
                    break
                if all(os.path.exists(f.file_path) for f in rev.files):
                    best = rev
                    break
            if best is not None:
                repo_id_to_local_paths[repo.repo_id] = str(best.snapshot_path)
        return {k: repo_id_to_local_paths.get(v, v) for k, v in model_names.items()}
    except Exception:
        return model_names


# Changes to the construction below need a new version, so that the cached model is rebuilt.
_TINY_MISTRAL5_NEMOCHONK_VERSION = "1"


def _write_tiny_tekken_tokenizer(path: Path):
    """A byte-level `tekken.json` with the special tokens and the image settings of Mistral 5 Nano."""
    special_tokens = {
        0: "<unk>",
        1: "<s>",
        2: "</s>",
        3: "[INST]",
        4: "[/INST]",
        5: "[AVAILABLE_TOOLS]",
        6: "[/AVAILABLE_TOOLS]",
        7: "[TOOL_RESULTS]",
        8: "[/TOOL_RESULTS]",
        9: "[TOOL_CALLS]",
        10: "[IMG]",
        11: "<pad>",
        12: "[IMG_BREAK]",
        13: "[IMG_END]",
        14: "[PREFIX]",
        15: "[MIDDLE]",
        16: "[SUFFIX]",
        17: "[SYSTEM_PROMPT]",
        18: "[/SYSTEM_PROMPT]",
        19: "[TOOL_CONTENT]",
        32: "[ARGS]",
        33: "[CALL_ID]",
        34: "[THINK]",
        35: "[/THINK]",
        36: "[MODEL_SETTINGS]",
        37: "[/MODEL_SETTINGS]",
    }
    num_special_tokens = 40
    tokenizer = {
        "config": {
            "pattern": r"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s+",
            "num_vocab_tokens": 256,
            "default_vocab_size": 256 + num_special_tokens,
            "default_num_special_tokens": num_special_tokens,
            "version": "v15",
        },
        "vocab": [
            {"rank": i, "token_bytes": base64.b64encode(bytes([i])).decode(), "token_str": None} for i in range(256)
        ],
        "special_tokens": [
            {
                "rank": i,
                "token_str": special_tokens.get(i, f"<SPECIAL_{i}>"),
                "is_control": special_tokens.get(i) not in ("[THINK]", "[/THINK]"),
            }
            for i in range(num_special_tokens)
        ],
        "image": {"image_patch_size": 14, "max_image_size": 1540, "spatial_merge_size": 2},
        "model_settings_builder": {
            "reasoning_effort": {
                "type": "enum",
                "accepts_none": True,
                "default": "high",
                "values": ["low", "high", "max"],
            },
        },
    }
    path.write_text(json.dumps(tokenizer), encoding="utf-8")
    return tokenizer["config"]["default_vocab_size"]


def _create_tiny_mistral5_nemochonk_model() -> str:
    """
    Random Mistral 5 Nano (`mistral5_nemochonk`) with every kind of layer of the original model, cached on disk.

    The initialization of transformers scales the output of each layer by 0.01 and keeps the residual streams equal,
    which hides errors, so the weights are drawn here. The first index head gives positive scores, so that they differ
    between tokens: ReLU makes the negative ones equal to zero, and the selection among equal scores is unspecified. The
    second index head also gives negative scores.
    """
    from transformers import Mistral5NemochonkConfig, Mistral5NemochonkForConditionalGeneration

    # one directory per user: the temporary directory can be shared
    user_id = os.getuid() if hasattr(os, "getuid") else "user"
    cache_dir = Path(tempfile.gettempdir()) / f"optimum-intel-tiny-models-{user_id}"
    model_dir = cache_dir / f"mistral5_nemochonk-v{_TINY_MISTRAL5_NEMOCHONK_VERSION}-{_transformers_version}"
    if all((model_dir / name).is_file() for name in ("config.json", "model.safetensors", "tekken.json")):
        return str(model_dir)

    # files can be missing after a cleanup of the temporary directory
    shutil.rmtree(model_dir, ignore_errors=True)
    cache_dir.mkdir(exist_ok=True)
    build_dir = Path(tempfile.mkdtemp(dir=cache_dir))
    vocab_size = _write_tiny_tekken_tokenizer(build_dir / "tekken.json")

    config = Mistral5NemochonkConfig(
        text_config={
            "model_type": "mistral5_nemochonk_text",
            "vocab_size": vocab_size,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 6,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "layer_types": ["linear_attention"] * 3 + ["indexed_attention", "linear_attention", "indexed_attention"],
            "mlp_layer_types": ["dense", "sparse", "none", "sparse", "none", "dense"],
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 16,
            "index_n_heads": 2,
            "index_head_dim": 32,
            "index_topk": 8,
            "n_routed_experts": 8,
            "num_experts_per_tok": 3,
            "moe_intermediate_size": 64,
            "moe_latent_size": 32,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 11,
        },
        vision_config={
            "model_type": "pixtral",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "image_size": 1540,
            "patch_size": 14,
            "hidden_act": "gelu",
        },
        image_token_index=10,
        spatial_merge_size=2,
        vision_feature_layer=-1,
        architectures=["Mistral5NemochonkForConditionalGeneration"],
    )
    model = Mistral5NemochonkForConditionalGeneration(config).float().eval()

    generator = torch.Generator().manual_seed(SEED)
    with torch.no_grad():
        for name, tensor in [*model.named_parameters(), *model.named_buffers()]:
            normal = torch.randn(tensor.shape, generator=generator)
            uniform = torch.rand(tensor.shape, generator=generator)
            if name.endswith(("hc_pre", "hc_post")):
                values = 0.3 + 0.5 * uniform
            elif name.endswith("hc_res"):
                values = 0.6 + 0.4 * uniform
            elif name.endswith("A_log"):
                values = (0.05 + uniform).log()
            elif name.endswith("dt_bias"):
                values = normal
            elif name.endswith("e_score_correction_bias"):
                values = 0.2 * normal
            elif name.endswith(("indexer.q_norm.bias", "indexer.k_norm.bias")):
                values = 3 + 0.5 * normal
            elif name.endswith(("indexer.wq_b.weight", "indexer.selector.weights_proj.weight")):
                values = 0.1 * uniform
                if name.endswith("wq_b.weight"):
                    values[tensor.shape[0] // 2 :] = 0.15 * normal[tensor.shape[0] // 2 :]
            elif name.endswith(("up_proj", "up_proj.weight")):
                # some of the activations reach the soft cap
                values = 0.7 * normal
            elif "norm" in name and name.endswith("weight"):
                values = 0.8 + 0.4 * uniform
            elif tensor.dim() > 1:
                values = 0.15 * normal
            else:
                continue
            tensor.copy_(values)
    model.generation_config.bos_token_id = 1
    model.generation_config.eos_token_id = 2
    model.generation_config.pad_token_id = 11
    model.save_pretrained(build_dir)
    # the rename is atomic: other test processes see a complete model or none
    try:
        build_dir.rename(model_dir)
    except OSError:
        # created by another process in the meantime
        shutil.rmtree(build_dir)
    return str(model_dir)


MODEL_NAMES = _resolve_cached_model_paths(HUB_MODEL_NAMES)

_HAS_MISTRAL5_NEMOCHONK = importlib.util.find_spec("transformers.models.mistral5_nemochonk") is not None
if _HAS_MISTRAL5_NEMOCHONK:
    try:
        MODEL_NAMES["mistral5_nemochonk"] = _create_tiny_mistral5_nemochonk_model()
    except Exception as error:
        # only the tests of this model fail, not the import of this module
        warnings.warn(f"The tiny mistral5_nemochonk model cannot be built: {error!r}")
        # the name appears in the error of the tests that load the model
        MODEL_NAMES["mistral5_nemochonk"] = f"tiny mistral5_nemochonk model not built: {error!r}"

EAGLE3_MODELS = {"qwen3_eagle3": ("qwen3_eagle3", "qwen3_eagle3_target")}

DFLASH_MODELS = {
    "qwen3_dflash": ("qwen3_dflash", "qwen3"),
    "qwen3_deepspec_dflash": ("qwen3_deepspec_dflash", "qwen3"),
    "qwen3_dflash2": ("qwen3_dflash2", "qwen3"),
}

DFLASH_VLM_MODELS = {
    "qwen3_5_dflash": ("qwen3_5_dflash", "qwen3_5"),
    "qwen3_5_moe_dflash": ("qwen3_5_moe_dflash", "qwen3_5_moe"),
    "gemma4_dflash": ("gemma4_dflash", "gemma4"),
    "muse_glimmer": ("muse_glimmer_assistant", "muse_glimmer"),
    # GenAI without DSpark support runs this draft as a plain DFlash draft and ignores the Markov head.
    "minicpmv4_7_dspark": ("minicpmv4_7_dspark", "minicpmv4_7"),
    "qwen4_moe_dflash2": ("qwen4_dflash2", "qwen4_moe"),
}

# VLM-based Eagle3 draft models (AngelSlim Eagle3LlamaForCausalLM architecture).
# These use Qwen3-VL MRoPE and target VLM models for speculative decoding.
EAGLE3_VLM_MODELS = {}
# VLM Eagle3 export is only supported up to transformers 4.57.6
if is_transformers_version("<=", "4.57.6"):
    EAGLE3_VLM_MODELS["qwen3_vl_eagle3"] = ("qwen3_vl_eagle3", "qwen3_vl_eagle3_target")

# MTP (Multi-Token Prediction) VLM models: the MTP head is exported inside the model itself
# (openvino_mtp_model.xml), so the draft and target are the same model directory.
MTP_VLM_MODELS = {
    "qwen3_5_mtp": ("qwen3_5_mtp", "qwen3_5_mtp"),
    "qwen3_5_moe_mtp": ("qwen3_5_moe_mtp", "qwen3_5_moe_mtp"),
    "qwen3_5_moe_mtp_legacy_weights": ("qwen3_5_moe_mtp_legacy_weights", "qwen3_5_moe_mtp_legacy_weights"),
    "qwen4_exp": ("qwen4_exp", "qwen4_exp"),
    "qwen4": ("qwen4", "qwen4"),
    "qwen4_moe": ("qwen4_moe", "qwen4_moe"),
}

# Gemma4 MTP: a standalone assistant that drafts from the key/value states of the (gemma4) target.
GEMMA4_MTP_MODELS = {"gemma4_assistant": ("gemma4_assistant", "gemma4")}

_ARCHITECTURES_TO_EXPECTED_INT8 = {
    "afmoe": {"model": 16},
    "bert": {"model": 68 if is_transformers_version("<", "5") or is_transformers_version(">=", "5.5") else 70},
    "roberta": {"model": 68},
    "albert": {"model": 84},
    "vit": {"model": 64},
    "blenderbot": {"model": 70 if is_transformers_version("<", "5") or is_transformers_version(">=", "5.5") else 72},
    "cohere2": {"model": 32},
    "gpt2": {"model": 44},
    "granitemoehybrid": {"model": 70 if is_transformers_version(">=", "5.13") else 118},
    "nemotron_h": {"model": 46},
    "wav2vec2": {"model": 34},
    "distilbert": {"model": 66},
    "t5": {
        "encoder": 64,
        "decoder": 104 if is_transformers_version("<", "5") or is_transformers_version(">=", "5.5") else 106,
        "decoder_with_past": 84 if is_transformers_version("<", "5") or is_transformers_version(">=", "5.5") else 86,
    },
    "stable-diffusion": {
        "unet": 242,
        "vae_decoder": 42,
        "vae_encoder": 34,
        "text_encoder": 64,
    },
    "stable-diffusion-xl": {
        "unet": 366,
        "vae_decoder": 42,
        "vae_encoder": 34,
        "text_encoder": 64,
        "text_encoder_2": 66,
    },
    "stable-diffusion-xl-refiner": {
        "unet": 366,
        "vae_decoder": 42,
        "vae_encoder": 34,
        "text_encoder_2": 66,
    },
    "open-clip": {
        "text_model": 20,
        "visual_model": 28,
    },
    "stable-diffusion-3": {
        "transformer": 66,
        "vae_decoder": 58,
        "vae_encoder": 42,
        "text_encoder": 30,
        "text_encoder_2": 30,
        "text_encoder_3": 32,
    },
    "flux": {
        "transformer": 56,
        "vae_decoder": 28,
        "vae_encoder": 24,
        "text_encoder": 64,
        "text_encoder_2": 64,
    },
    "flux.2-klein": {
        "transformer": 74,
        "vae_decoder": 60,
        "vae_encoder": 44,
        "text_encoder": 394,
    },
    "z-image": {
        "transformer": 116,
        "vae_decoder": 60,
        "vae_encoder": 44,
        "text_encoder": 16,
    },
    "flux-fill": {
        "transformer": 56,
        "vae_decoder": 28,
        "vae_encoder": 24,
        "text_encoder": 64,
        "text_encoder_2": 64,
    },
    "llava": {
        "lm_model": 30,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 9,
    },
    "muse_glimmer": {
        "lm_model": 66,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 30,
    },
    "minicpmv4_7": {
        "lm_model": 110,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 28,
    },
    "minicpm_ocr": {
        "lm_model": 70,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 22,
    },
    "llava_next": {
        "lm_model": 30,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 9,
    },
    "minicpmv": {
        "lm_model": 30,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 26,
        "resampler_model": 6,
    },
    "minicpmv4_6": {
        "lm_model": 36,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 22,
    },
    "llava_next_video": {
        "lm_model": 30,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 7,
        "vision_resampler_model": 0,
        "multi_modal_projector_model": 2,
    },
    "llava-qwen2": {
        "lm_model": 30,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 15,
    },
    "mistral3": {
        "lm_model": 30,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 16,
        "multi_modal_projector_model": 3,
    },
    "mistral5_nemochonk": {
        "lm_model": 140,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 15,
        "multi_modal_projector_model": 3,
    },
    "ministral3": {
        "lm_model": 30,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 16,
        "multi_modal_projector_model": 3,
    },
    "qwen2_vl": {
        "lm_model": 30,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 1,
        "vision_embeddings_merger_model": 10,
    },
    "deepseek_ocr2": {
        "lm_model": 36,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 32,
        "vision_embeddings_tiles_model": 32,
    },
    "qwen3_vl": {
        "lm_model": 30,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 1,
        "vision_embeddings_merger_model": 32,
        "vision_embeddings_pos_model": 1,
    },
    "qwen3_vl_embedding": {
        "lm_model": 28,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 1,
        "vision_embeddings_merger_model": 104,
        "vision_embeddings_pos_model": 1,
    },
    "videochat_flash_qwen": {
        "lm_model": 30,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 5,
        "vision_projection_model": 2,
    },
    "qwen3_5": {
        "lm_model": 70,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 1,
        "vision_embeddings_merger_model": 10,
        "vision_embeddings_pos_model": 1,
    },
    "qwen3_5_mtp": {
        "lm_model": 70,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 1,
        "vision_embeddings_merger_model": 10,
        "vision_embeddings_pos_model": 1,
        "mtp_model": 18,
    },
    "qwen3_5_moe": {
        "lm_model": 110,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 1,
        "vision_embeddings_merger_model": 10,
        "vision_embeddings_pos_model": 1,
    },
    "qwen3_5_moe_mtp": {
        "lm_model": 110,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 1,
        "vision_embeddings_merger_model": 10,
        "vision_embeddings_pos_model": 1,
        "mtp_model": 28,
    },
    "qwen4_exp": {
        "lm_model": 328,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 1,
        "vision_embeddings_merger_model": 10,
        "vision_embeddings_pos_model": 1,
        "ngram_embeddings_model": 1,
        "mtp_model": 46,
    },
    "qwen4": {
        "lm_model": 242,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 1,
        "vision_embeddings_merger_model": 10,
        "vision_embeddings_pos_model": 1,
        "mtp_model": 36,
    },
    "qwen4_moe": {
        "lm_model": 328,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 1,
        "vision_embeddings_merger_model": 10,
        "vision_embeddings_pos_model": 1,
        "ngram_embeddings_model": 1,
        "mtp_model": 46,
    },
    "qwen3_5_moe_mtp_legacy_weights": {
        "lm_model": 110,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 1,
        "vision_embeddings_merger_model": 10,
        "vision_embeddings_pos_model": 1,
        "mtp_model": 28,
    },
    "qwen3_omni_moe": {
        "lm_model": 34,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 13,
        "vision_embeddings_pos_model": 1,
        "audio_encoder_model": 18,
        "talker_model": 26,
        "talker_text_embeddings_model": 1,
        "talker_projections_model": 4,
        "code_predictor_model": 16,
        "code2wav_model": 53,
    },
    "sana": {
        "transformer": 58,
        "vae_decoder": 28,
        "vae_encoder": 28,
        "text_encoder": 16,
    },
    "ltx-video": {
        "transformer": 34,
        "vae_decoder": 28,
        "vae_encoder": 28,
        "text_encoder": 64,
    },
    "ltx-video-0.9.5": {
        "transformer": 34,
        "vae_decoder": 46,
        "vae_encoder": 32,
        "text_encoder": 18,
    },
    "ltx2": {
        "transformer": 108,
        "vae_decoder": 26,
        "vae_encoder": 0,
        "text_encoder": 30,
        "connectors": 26,
        "audio_vae_decoder": 20,
        "vocoder": 74,
    },
    "ltx2.3": {
        "transformer": 124,
        "vae_decoder": 32,
        "vae_encoder": 0,
        "text_encoder": 30,
        "connectors": 32,
        "audio_vae_decoder": 20,
        "vocoder": 440,
    },
    "ltx2.5": {
        "transformer": 192,
        "vae_decoder": 26,
        "vae_encoder": 0,
        "text_encoder": 28,
        "connectors": 32,
        "audio_vae_decoder": 20,
        "vocoder": 440,
        "duration_head": 16,
    },
    "sam": {
        "vision_encoder": 150,
        "prompt_encoder_mask_decoder": 98,
    },
    "speecht5": {
        "encoder": 28,
        "decoder": 52,
        "postnet": 10,
        "vocoder": 80,
    },
    "kokoro": {"model": 352},
    # Weight compression covers the language-model side only; the codec and the speaker encoder
    # are deliberately left in floating point (see _QWEN3_TTS_COMPRESSIBLE_OV_IR_NAMES).
    "qwen3_tts": {
        "talker_model": 30,
        "code_predictor_model": 16,
        "text_embeddings": 2,
        "talker_embeddings": 2,
        "code_predictor_embeddings": 2,
        "speaker_encoder": 0,
        "codec_encoder": 0,
        "codec_decoder": 0,
    },
    "clip": {"model": 130},
    "mamba": {"model": 324 if is_transformers_version("==", "5.0") else 322},
    "falcon_mamba": {"model": 164 if is_transformers_version("==", "5.0") else 162},
    "minicpmo": {
        "lm_model": 16,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 8,
        "resampler_model": 6,
    },
    "zamba2": {"model": 44},
    "exaone4": {"model": 16},
    "lfm2": {"model": 52 if is_transformers_version("<", "5") else 54},
    "lfm2_moe": {"model": 46},
    "minicpm5_moe": {"model": 62},
    "lfm3": {"model": 98},
    "lfm3_vl": {
        "lm_model": 72,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 25,
    },
    "lfm3_omni": {
        "lm_model": 98,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 29,
        "audio_encoder_model": 34,
        "audio_out_embeddings_model": 1,
        "depth_decoder_model": 29,
        "audio_decoder_model": 59,
    },
    "hunyuan_v1_dense": {"model": 32},
    "qwen3_eagle3": {"model": 20},
    "qwen3_dflash": {"model": 30},
    "qwen3_deepspec_dflash": {"model": 30},
    "qwen3_dflash2": {"model": 38},
    "qwen4_dflash2": {"model": 38},
    "minicpmv4_7_dspark": {"model": 30},
    "muse_glimmer_assistant": {"model": 30},
    "gemma4_assistant": {"model": 28},
    "qwen3_vl_eagle3": {"model": 18},
    "qwen3_next": {"model": 100},
    "gemma3n": {
        "lm_model": 72,
        "text_embeddings_model": 3,
        "vision_embeddings_model": 53,
        "text_embeddings_per_layer_model": 1,
    },
    "gemma4": {
        "lm_model": 54,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 10 if is_transformers_version("<", "5.10") else 11,
        "text_embeddings_per_layer_model": 1,
        "audio_embeddings_model": 17,
    },
    "gemma4_moe": {
        "lm_model": 48,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 10 if is_transformers_version("<", "5.10") else 12,
        "text_embeddings_per_layer_model": 0,
    },
    "smollm3": {"model": 30},
    "gemma4_unified": {
        "lm_model": 56,
        "text_embeddings_model": 1,
        "vision_embeddings_model": 3,
    },
    "ouro": {"model": 34},
    "qwen3_asr": {
        "audio_encoder": 36,
        "text_embeddings": 2,
        "language_model": 30,
    },
    "fun_asr": {
        "encoder": 46,
        "decoder": 30,
        "decoder_with_past": 30,
    },
    "sense_voice": {"model": 34},
}

TEST_IMAGE_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"

REMOTE_CODE_MODELS = (
    "chatglm",
    "minicpm",
    "baichuan2",
    "baichuan2-13b",
    "jais",
    "qwen",
    "internlm2",
    "orion",
    "aquila",
    "aquila2",
    "xverse",
    "internlm",
    "codegen2",
    "arctic",
    "chatglm4",
    "exaone",
    "exaone4",
    "decilm",
    "minicpm3",
    "deepseek",
    "qwen3_eagle3",
    "qwen3_vl_eagle3",
    "qwen3_asr",
    "fun_asr",
    "videochat_flash_qwen",
    "internvl_chat",
    "minicpmv",
    "minicpm_v4_5",
    "minicpmo",
    "llava-qwen2",
    "phi3_v",
    "maira2",
    "phi4mm",
    "gemma3n",
    # LFM3 / LFM3-VL / LFM3-Omni are available as remote code only
    "lfm3",
    "lfm3_vl",
    "lfm3_omni",
)

if is_transformers_version("<", "5"):
    REMOTE_CODE_MODELS += ("afmoe", "ouro")


ARCH_TO_MODEL_CLASS = {
    "afmoe": "OVModelForCausalLM",
    "gpt2": "OVModelForCausalLM",
    "llama": "OVModelForCausalLM",
    "mistral": "OVModelForCausalLM",
    "qwen2": "OVModelForCausalLM",
    "qwen3": "OVModelForCausalLM",
    "lfm2": "OVModelForCausalLM",
    "lfm2_moe": "OVModelForCausalLM",
    "lfm3": "OVModelForCausalLM",
    "lfm3_vl": "OVModelForVisualCausalLM",
    "lfm3_omni": "OVModelForVisualCausalLM",
    "minicpm5_moe": "OVModelForCausalLM",
    "qwen3_moe": "OVModelForCausalLM",
    "llama4": "OVModelForCausalLM",
    "llava": "OVModelForVisualCausalLM",
    "qwen3_5_moe": "OVModelForVisualCausalLM",
    "gemma4_moe": "OVModelForVisualCausalLM",
    "gemma4_unified": "OVModelForVisualCausalLM",
    "muse_glimmer": "OVModelForVisualCausalLM",
    "minicpmv4_6": "OVModelForVisualCausalLM",
    "minicpmv4_7": "OVModelForVisualCausalLM",
    "minicpm_ocr": "OVModelForVisualCausalLM",
    "qwen3_omni_moe": "OVModelForMultimodalLM",
    "stable-diffusion": "OVDiffusionPipeline",
    "whisper": "OVModelForSpeechSeq2Seq",
    "bert": "OVModelForFeatureExtraction",
    "electra": "OVModelForFeatureExtraction",
    "clip": "OVModelForZeroShotImageClassification",
    "siglip": "OVModelForZeroShotImageClassification",
    # From test_export.py
    "albert": "OVModelForSequenceClassification",
    "blenderbot": "OVModelForFeatureExtraction",
    "distilbert": "OVModelForQuestionAnswering",
    "hunyuan_v1_dense": "OVModelForCausalLM",
    "roberta": "OVModelForTokenClassification",
    "sam": "OVSamModel",
    "smollm3": "OVModelForCausalLM",
    "speecht5": "OVModelForTextToSpeechSeq2Seq",
    "t5": "OVModelForSeq2SeqLM",
    "vit": "OVModelForImageClassification",
    "wav2vec2": "OVModelForAudioClassification",
    # From test_decoder.py - CausalLM models
    "arcee": "OVModelForCausalLM",
    "biogpt": "OVModelForCausalLM",
    "bloom": "OVModelForCausalLM",
    "codegen": "OVModelForCausalLM",
    "cohere": "OVModelForCausalLM",
    "falcon": "OVModelForCausalLM",
    "falcon-40b": "OVModelForCausalLM",
    "glm4": "OVModelForCausalLM",
    "gpt_bigcode": "OVModelForCausalLM",
    "gpt_neo": "OVModelForCausalLM",
    "gpt_neox": "OVModelForCausalLM",
    "gpt_neox_japanese": "OVModelForCausalLM",
    "gpt_oss": "OVModelForCausalLM",
    "gpt_oss_mxfp4": "OVModelForCausalLM",
    "gptj": "OVModelForCausalLM",
    "granite": "OVModelForCausalLM",
    "granitemoe": "OVModelForCausalLM",
    "granitemoehybrid": "OVModelForCausalLM",
    "mistral-nemo": "OVModelForCausalLM",
    "mixtral": "OVModelForCausalLM",
    "mpt": "OVModelForCausalLM",
    "opt": "OVModelForCausalLM",
    "pegasus": "OVModelForCausalLM",
    "persimmon": "OVModelForCausalLM",
    "phi": "OVModelForCausalLM",
    "phi3": "OVModelForCausalLM",
    "qwen2_moe": "OVModelForCausalLM",
    "stablelm": "OVModelForCausalLM",
    "starcoder2": "OVModelForCausalLM",
    "xglm": "OVModelForCausalLM",
    # From test_seq2seq.py - Seq2SeqLM models
    "bigbird_pegasus": "OVModelForSeq2SeqLM",
    "blenderbot-small": "OVModelForSeq2SeqLM",
    "longt5": "OVModelForSeq2SeqLM",
    "m2m_100": "OVModelForSeq2SeqLM",
    "mbart": "OVModelForSeq2SeqLM",
    # Vision models - ImageClassification
    "audio-spectrogram-transformer": "OVModelForAudioClassification",
    "beit": "OVModelForImageClassification",
    "convnext": "OVModelForImageClassification",
    "data2vec-vision": "OVModelForImageClassification",
    "deit": "OVModelForImageClassification",
    "levit": "OVModelForImageClassification",
    "mobilenet_v1": "OVModelForImageClassification",
    "mobilenet_v2": "OVModelForImageClassification",
    "mobilevit": "OVModelForImageClassification",
    "perceiver_vision": "OVModelForImageClassification",
    "poolformer": "OVModelForImageClassification",
    "resnet": "OVModelForImageClassification",
    "swin": "OVModelForImageClassification",
    "swin-window": "OVModelForImageClassification",
    "vit-with-attentions": "OVModelForImageClassification",
    "vit-with-hidden-states": "OVModelForImageClassification",
    # Vision models - Feature Extraction / Object Detection
    "donut-swin": "OVModelForFeatureExtraction",
    "open-clip": "OVModelOpenCLIPForZeroShotImageClassification",
    "segformer": "OVModelForFeatureExtraction",
    # Text models - Masked LM / Feature Extraction / Embeddings
    "bge": "OVModelForFeatureExtraction",
    "camembert": "OVModelForMaskedLM",
    "convbert": "OVModelForSequenceClassification",
    "deberta": "OVModelForMaskedLM",
    "deberta-v2": "OVModelForMaskedLM",
    "esm": "OVModelForMaskedLM",
    "ibert": "OVModelForMaskedLM",
    "mobilebert": "OVModelForMaskedLM",
    "mpnet": "OVModelForFeatureExtraction",
    "perceiver_text": "OVModelForMaskedLM",
    "rembert": "OVModelForMaskedLM",
    "roformer": "OVModelForMaskedLM",
    "sentence-transformers-bert": "OVModelForFeatureExtraction",
    "squeezebert": "OVModelForMaskedLM",
    "st-bert": "OVModelForFeatureExtraction",
    "st-mpnet": "OVModelForFeatureExtraction",
    "xlm-roberta": "OVModelForMaskedLM",
    # Audio models
    "data2vec-audio": "OVModelForAudioClassification",
    "hubert": "OVModelForAudioClassification",
    "sew": "OVModelForAudioClassification",
    "sew-d": "OVModelForAudioClassification",
    "unispeech": "OVModelForAudioClassification",
    "unispeech-sat": "OVModelForAudioClassification",
    "wav2vec2-conformer": "OVModelForAudioClassification",
    "wav2vec2-hf": "OVModelForAudioClassification",
    "wavlm": "OVModelForAudioClassification",
    # Causal LM - Additional models
    "cohere2": "OVModelForCausalLM",
    "gemma3": "OVModelForVisualCausalLM",
    "olmo": "OVModelForCausalLM",
    "olmo2": "OVModelForCausalLM",
    "opt125m": "OVModelForCausalLM",
    "phimoe": "OVModelForCausalLM",
    # Vision-Language / Multimodal models
    "gemma3n": "OVModelForVisualCausalLM",
    "gemma4": "OVModelForVisualCausalLM",
    "gemma4_assistant": "OVAssistantForCausalLM",
    "llava_next": "OVModelForVisualCausalLM",
    "llava_next_mistral": "OVModelForVisualCausalLM",
    "mistral3": "OVModelForVisualCausalLM",
    "mistral5_nemochonk": "OVModelForVisualCausalLM",
    "pix2struct": "OVModelForPix2Struct",
    "trocr": "OVModelForVision2Seq",
    "vision-encoder-decoder": "OVModelForVision2Seq",
    # Diffusion pipelines
    "flux": "OVFluxPipeline",
    "flux-fill": "OVFluxFillPipeline",
    "flux.2-klein": "OVFlux2KleinPipeline",
    "latent-consistency": "OVLatentConsistencyModelPipeline",
    "ltx-video": "OVLTXPipeline",
    "ltx2": "OVLTX2Pipeline",
    "ltx2.3": "OVLTX2Pipeline",
    "ltx2.5": "OVLTX2Pipeline",
    "qwenimage": "OVQwenImagePipeline",
    "sana": "OVSanaPipeline",
    "sana-sprint": "OVSanaPipeline",
    "stable-diffusion-3": "OVStableDiffusion3Pipeline",
    "stable-diffusion-xl": "OVStableDiffusionXLPipeline",
    "stable-diffusion-xl-refiner": "OVStableDiffusionXLImg2ImgPipeline",
    "stable-diffusion-with-custom-variant": "OVStableDiffusionPipeline",
    "stable-diffusion-with-safety-checker": "OVStableDiffusionPipeline",
    "stable-diffusion-with-textual-inversion": "OVStableDiffusionPipeline",
    "z-image": "OVZImagePipeline",
}


SDPA_ARCHS_ONNX_EXPORT_NOT_SUPPORTED = [
    "bart",
    "musicgen",
    "whisper",
]


def get_num_quantized_nodes(model):
    num_fake_nodes = 0
    types_map = {
        "i8": "int8",
        "u8": "int8",
        "i4": "int4",
        "u4": "int4",
        "f4e2m1": "f4e2m1",
        "f8e8m0": "f8e8m0",
        "nf4": "nf4",
        "f8e4m3": "f8e4m3",
        "f8e5m2": "f8e5m2",
    }
    num_weight_nodes = dict.fromkeys(types_map.values(), 0)
    ov_model = model if isinstance(model, ov.Model) else model.model
    for elem in ov_model.get_ops():
        if "FakeQuantize" in elem.name:
            num_fake_nodes += 1
        if "FakeConvert" in elem.name:
            num_fake_nodes += 1
        for i in range(elem.get_output_size()):
            type_name = elem.get_output_element_type(i).get_type_name()
            if type_name in types_map:
                name = types_map[type_name]
                num_weight_nodes[name] += 1
    return num_fake_nodes, num_weight_nodes


@contextmanager
def mock_torch_cuda_is_available(to_patch):
    original_is_available = torch.cuda.is_available
    if to_patch:
        torch.cuda.is_available = lambda: True
    try:
        yield
    finally:
        if to_patch:
            torch.cuda.is_available = original_is_available


@contextmanager
def patch_awq_for_inference(to_patch):
    orig_gemm_forward = None
    if to_patch:
        # patch GEMM module to allow inference without CUDA GPU
        from awq.modules.linear.gemm import WQLinearMMFunction
        from awq.utils.packing_utils import dequantize_gemm

        def new_forward(
            ctx,
            x,
            qweight,
            qzeros,
            scales,
            w_bit=4,
            group_size=128,
            bias=None,
            out_features=0,
        ):
            ctx.out_features = out_features

            out_shape = x.shape[:-1] + (out_features,)
            x = x.to(torch.float16)
            out = dequantize_gemm(qweight.to(torch.int32), qzeros.to(torch.int32), scales, w_bit, group_size)
            out = torch.matmul(x, out.to(x.dtype))

            out = out + bias if bias is not None else out
            out = out.reshape(out_shape)

            if len(out.shape) == 2:
                out = out.unsqueeze(0)
            return out

        orig_gemm_forward = WQLinearMMFunction.forward
        WQLinearMMFunction.forward = new_forward
    try:
        yield
    finally:
        if orig_gemm_forward is not None:
            WQLinearMMFunction.forward = orig_gemm_forward


def check_compression_state_per_model(
    test_case: unittest.TestCase,
    models: Dict[str, ov.Model],
    expected_num_weight_nodes_per_model: Dict[str, Dict[str, int]],
    expected_num_fake_nodes_per_model: Optional[Dict[str, int]] = None,
    check_kv_cache_precision: bool = True,
):
    test_case.assertEqual(len(models), len(expected_num_weight_nodes_per_model))
    actual_num_weights_per_model = {}
    actual_num_fake_nodes_per_model = {}
    for ov_model_name, ov_model in models.items():
        expected_num_weight_nodes = expected_num_weight_nodes_per_model[ov_model_name]
        num_fake_nodes, num_weight_nodes = get_num_quantized_nodes(ov_model)
        expected_num_weight_nodes.update(dict.fromkeys(set(num_weight_nodes) - set(expected_num_weight_nodes), 0))

        actual_num_weights_per_model[ov_model_name] = num_weight_nodes
        actual_num_fake_nodes_per_model[ov_model_name] = num_fake_nodes

        # Weights compressed by NNCF drop the KV cache precision hint, but models that are
        # already quantized (e.g. compressed-tensors) keep the default f16 KV cache precision.
        if check_kv_cache_precision:
            test_case.assertFalse(ov_model.has_rt_info(["runtime_options", "KV_CACHE_PRECISION"]))

    # Check weight nodes
    test_case.assertEqual(expected_num_weight_nodes_per_model, actual_num_weights_per_model)

    # Check fake nodes
    if expected_num_fake_nodes_per_model is not None:
        test_case.assertEqual(expected_num_fake_nodes_per_model, actual_num_fake_nodes_per_model)


def get_num_sdpa(model):
    ov_model = model if isinstance(model, ov.Model) else model.model
    num_sdpa = 0
    for op in ov_model.get_ops():
        if op.type_info.name == "ScaledDotProductAttention":
            num_sdpa += 1
    return num_sdpa


def random_gemma4_assistant_inputs(config, batch_size, kv_length, query_length=1, seed=SEED):
    """Random inputs of the Gemma4 assistant, shaped like the ones the MTP candidate generator feeds it."""
    generator = torch.Generator().manual_seed(seed)
    text_config = config.get_text_config()
    # the sliding-attention cache of the target holds at most `sliding_window - 1` positions
    sliding_length = min(kv_length, text_config.sliding_window - 1)
    global_head_dim = text_config.global_head_dim
    num_global_kv_heads = text_config.num_global_key_value_heads or text_config.num_key_value_heads

    def rand(*shape):
        return torch.randn(*shape, generator=generator)

    attention_mask = torch.ones(batch_size, kv_length, dtype=torch.long)
    if batch_size > 1:
        # left padding of the first sequence
        attention_mask[0, :2] = 0
    return {
        "inputs_embeds": rand(batch_size, query_length, 2 * config.backbone_hidden_size),
        "position_ids": torch.full((batch_size, query_length), kv_length, dtype=torch.long),
        "attention_mask": attention_mask,
        "shared_kv_states": {
            "full_attention": (
                rand(batch_size, num_global_kv_heads, kv_length, global_head_dim),
                rand(batch_size, num_global_kv_heads, kv_length, global_head_dim),
            ),
            "sliding_attention": (
                rand(batch_size, text_config.num_key_value_heads, sliding_length, text_config.head_dim),
                rand(batch_size, text_config.num_key_value_heads, sliding_length, text_config.head_dim),
            ),
        },
    }


TEST_NAME_TO_MODEL_TYPE = {
    "aquila2": "aquila",
    "baichuan2": "baichuan",
    "baichuan2-13b": "baichuan",
    "chatglm4": "chatglm",
    "codegen2": "codegen",
    "falcon-40b": "falcon",
    "gemma4_dflash": "qwen3",
    "gemma4_moe": "gemma4",
    "gemma4_unified-it": "gemma4_unified",
    "gpt_oss_mxfp4": "gpt_oss",
    "llama_awq": "llama",
    "llama_compressed_tensors": "llama",
    "llava_next_mistral": "llava_next",
    "ltx-video": "ltx-video-transformer",
    "ltx-video-0.9.5": "ltx-video-transformer",
    "ltx2": "ltx2-video-transformer",
    "ltx2.3": "ltx2-video-transformer",
    "ltx2.5": "ltx2-video-transformer",
    "mistral-nemo": "mistral",
    "minicpm_v4_5": "minicpmv",
    "mixtral_awq": "mixtral",
    "nanollava_vision_tower": "siglip",
    "opt125m": "opt",
    "opt_gptq": "opt",
    "perceiver_text": "perceiver",
    "perceiver_vision": "perceiver",
    "qwen3_5_dflash": "qwen3",
    "qwen3_5_moe_dflash": "qwen3",
    "qwen3_5_compressed_tensors": "qwen3_5",
    "qwen3_5_mtp": "qwen3_5",
    "qwen3_5_seq_cls": "qwen3_5",
    "qwen3_5_moe_mtp": "qwen3_5_moe",
    "qwen3_5_moe_mtp_legacy_weights": "qwen3_5_moe",
    "qwen3_dflash": "qwen3",
    "qwen3_deepspec_dflash": "qwen3",
    "qwen3_dflash2": "qwen3",
    "qwen4_dflash2": "qwen3",
    "minicpmv4_7_dspark": "qwen3",
    "qwen3_eagle3": "llama",
    "qwen3_eagle3_target": "qwen3",
    "qwen3_vl_eagle3": "llama",
    "qwen3_vl_eagle3_target": "qwen3_vl",
    "qwen3_vl_embedding": "qwen3_vl",
    "swin-window": "swin",
    "vit-with-attentions": "vit",
    "vit-with-hidden-states": "vit",
    "wav2vec2-hf": "wav2vec2",
    # The architecture lists are filtered against the exporter's registered model types,
    # which for diffusers are components ("z-image-transformer") rather than pipeline names
    # ("z-image"). Map the test name onto its transformer component so the z-image and ltx
    # entries in test_export.py / test_exporters_cli.py are collected instead of silently
    # deselected.
    "z-image": "z-image-transformer",
    "qwenimage21": "qwenimage21-transformer",
}


def get_transformers_versions(model_type, library_name="transformers", task=None):
    # the export config of `task`, or of the first registered task: tasks of one model type can support different versions
    export_configs = TasksManager._LIBRARY_TO_SUPPORTED_MODEL_TYPES[library_name][model_type]["openvino"]
    export_config = export_configs[task] if task is not None else next(iter(export_configs.values()))
    min_transformers = getattr(export_config.func, "MIN_TRANSFORMERS_VERSION", None) or "0"
    max_transformers = getattr(export_config.func, "MAX_TRANSFORMERS_VERSION", None) or "999"
    return str(min_transformers), str(max_transformers)


def is_model_type_transformers_compatible(model_type, library_name="transformers", task=None):
    if model_type.startswith("mistral5_nemochonk") and not _HAS_MISTRAL5_NEMOCHONK:
        # the first release with this model is not known yet
        return False
    min_transformers, max_transformers = get_transformers_versions(model_type, library_name, task)
    return is_transformers_version(">=", min_transformers) and is_transformers_version("<=", max_transformers)


def get_supported_model_for_library(library_name):
    valid_model = set()
    supported_model_type = TasksManager._LIBRARY_TO_SUPPORTED_MODEL_TYPES[library_name]

    for model_type in supported_model_type:
        if supported_model_type[model_type].get("openvino"):
            if is_model_type_transformers_compatible(model_type, library_name):
                valid_model.add(model_type)

    return valid_model


class Timer(object):
    def __enter__(self):
        self.elapsed = time.perf_counter()
        return self

    def __exit__(self, type, value, traceback):
        self.elapsed = (time.perf_counter() - self.elapsed) * 1e3
