#  Copyright 2024 The HuggingFace Team. All rights reserved.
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

import copy
import enum
import functools
import logging
import re
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Union

import torch
from transformers import AutoConfig, PretrainedConfig, PreTrainedModel

from optimum.exporters.openvino.base import (
    ConfigBehavior,
    OpenVINOConfig,
    OpenVINOConfigWithPast,
    OpenVINOSeq2SeqConfigWithPast,
)
from optimum.exporters.openvino.config import (
    AudioOpenVINOConfig,
    AudioToTextOpenVINOConfig,
    EncoderDecoderBaseOpenVINOConfig,
    TextAndVisionOpenVINOConfig,
    TextDecoderOpenVINOConfig,
    TextDecoderWithPositionIdsOpenVINOConfig,
    TextEncoderOpenVINOConfig,
    TextSeq2SeqOpenVINOConfig,
    VisionOpenVINOConfig,
)
from optimum.exporters.openvino.dflash_utils import (
    DFLASH2_MARKOV_HEAD_TYPE,
    DFLASH_ARCHITECTURES,
    MarkovHeadSpec,
    config_architecture,
    dflash_candidate_position_offset,
    markov_head_spec,
    parse_and_validate_dflash_config,
)
from optimum.exporters.openvino.input_generators import (
    AquilaDummyPastKeyValuesGenerator,
    ChatGLM2DummyPastKeyValuesGenerator,
    DeciDummyPastKeyValuesGenerator,
    DummyAudioPhi4MMInputGenerator,
    DummyDeepseekOCR2VisionInputGenerator,
    DummyDeepseekOCR2VisionTilesInputGenerator,
    DummyFluxTextInputGenerator,
    DummyFluxTransformerInputGenerator,
    DummyGemma4AudioInputGenerator,
    DummyGemma4UnifiedAudioInputGenerator,
    DummyGemma4UnifiedVisionInputGenerator,
    DummyGemma4VisionInputGenerator,
    DummyKokoroInputGenerator,
    DummyLfm3AudioInputGenerator,
    DummyLfm3VlInputGenerator,
    DummyLLavaMultiModalProjectorInputGenerator,
    DummyMiniCPMV4_6VisionInputGenerator,
    DummyMiniCPMV4_7LMInputGenerator,
    DummyMiniCPMV4_7VisionInputGenerator,
    DummyMiniCPMVImageInputGenerator,
    DummyMiniCPMVResampleInputGenerator,
    DummyMistral3MultiModalProjectorInputGenerator,
    DummyMuseGlimmerVisionInputGenerator,
    DummyPhi3VisionProjectionInputGenerator,
    DummyQwen2VLLMInputGenerator,
    DummyQwen2VLVisionEmbedInputGenerator,
    DummyQwen3_5LMInputGenerator,
    DummyQwen3_5SequenceClassificationLMInputGenerator,
    DummyQwen3OmniMoeAudioInputGenerator,
    DummyQwen3OmniMoeCode2WavInputGenerator,
    DummyQwen3OmniMoeLMInputGenerator,
    DummyQwen3OmniMoeProjectionInputGenerator,
    DummyQwen3OmniMoeVisionInputGenerator,
    DummyQwen3TTSComponentInputGenerator,
    DummyQwen3TTSDecoderStackInputGenerator,
    DummyQwen3VLLMInputGenerator,
    DummyQwen3VLVisionEmbedInputGenerator,
    DummyQwen4ExpLMInputGenerator,
    DummyQwen4ExpNGramInputGenerator,
    DummyQwenImage21I2ITextInputGenerator,
    DummyQwenImage21TransformerInputGenerator,
    DummyQwenImage21VisionInputGenerator,
    DummyQwenImageResolutionInputGenerator,
    DummyQwenImageTextInputGenerator,
    DummyQwenImageTransformerVisionInputGenerator,
    DummySanaSeq2SeqDecoderTextWithEncMaskInputGenerator,
    DummySanaTimestepInputGenerator,
    DummySanaTransformerVisionInputGenerator,
    DummySpeechT5InputGenerator,
    DummyTransformerTimestpsInputGenerator,
    DummyUnetEncoderInputGenerator,
    DummyUnetTimestepInputGenerator,
    DummyUnetVisionInputGenerator,
    DummyVideoChatFlashQwenInputGenerator,
    DummyVideoChatFlashQwenProjectorInputGenerator,
    DummyVisionPositionIdsInputGenerator,
    DummyVisionPositionIdsPhi4InputGenerator,
    DummyZImageCapFeatInputGenerator,
    DummyZImagePositionIdsInputGenerator,
    DummyZImageTransformerVisionInputGenerator,
    Eagle3DummyGenerator,
    Eagle3VLMDummyGenerator,
    FunASRDummyAudioInputGenerator,
    Gemma4DummyPastKeyValuesGenerator,
    GPTBigCodeDummyPastKeyValuesGenerator,
    Lfm2DummyPastKeyValuesGenerator,
    Lfm3DummyPastKeyValuesGenerator,
    LTX2AudioVaeDecoderDummyInputGenerator,
    LTX2ConnectorsDummyInputGenerator,
    LTX2DurationHeadDummyInputGenerator,
    LTX2TransformerDummyInputGenerator,
    LTX2VaeDummyInputGenerator,
    LTX2VocoderDummyInputGenerator,
    LTXTransformerDummyInputGenerator,
    LTXVaeDecoderDummyInputGenerator,
    LTXVaeDummyInputGenerator,
    LTXVaeEncoderDummyInputGenerator,
    MambaCacheDummyInputGenerator,
    NemotronHDummyPastKeyValuesGenerator,
    OVFalconDummyPastKeyValuesGenerator,
    OVMiniCPM3DummyPastKeyValuesGenerator,
    PooledProjectionsDummyInputGenerator,
    Qwen3_5DummyPastKeyValuesGenerator,
    Qwen3_5MTPDummyInputGenerator,
    Qwen3ASRDummySeq2SeqPastKeyValuesGenerator,
    Qwen3NextDummyPastKeyValuesGenerator,
    Qwen4ExpDummyPastKeyValuesGenerator,
    Qwen4ExpMTPDummyInputGenerator,
    QwenDummyPastKeyValuesGenerator,
    QwenImage21VaeDummyInputGenerator,
    SenseVoiceDummyInputGenerator,
    Zamba2DummyPastKeyValuesGenerator,
    qwen4_exp_ple_layer_ids,
    qwen4_exp_uses_qsa,
)
from optimum.exporters.openvino.model_patcher import (
    AfmoeModelPatcher,
    AquilaModelPatcher,
    ArcticModelPatcher,
    BagelAttentionPatcher,
    BagelLanguageModelForExport,
    BagelLanguageModelPatcher,
    BagelTextEmbeddingsForExport,
    BagelUnderstandingModelForExport,
    BagelVAEDecoderForExport,
    BagelVAEDecoderFramesForExport,
    BagelVAEEncoderForExport,
    BagelVAEEncoderFramesForExport,
    BagelVisionEmbeddingsForExport,
    BagelVisionEmbeddingsFramesForExport,
    BaichuanModelPatcher,
    BigBirdPegasusModelPatcher,
    BloomModelPatcher,
    ChatGLMModelPatcher,
    CodeGenModelPatcher,
    CommonImageEmbeddingsModelPatcher,
    DBRXModelPatcher,
    DeciLMModelPatcher,
    DeepseekOCR2LMPatcher,
    DeepseekOCR2VisionEmbeddingsPatcher,
    DeepseekPatcher,
    FalconModelPatcher,
    FluxTransformerModelPatcher,
    FunASRModelPatcher,
    Gemma2ModelPatcher,
    Gemma3LMModelPatcher,
    Gemma3nImageEmbeddingsModelPatcher,
    Gemma3nLMModelPatcher,
    Gemma4ImageEmbeddingsModelPatcher,
    Gemma4LMModelPatcher,
    Gemma4UnifiedImageEmbeddingsModelPatcher,
    Gemma4UnifiedLMModelPatcher,
    GptJModelPatcher,
    GptNeoModelPatcher,
    GptOssModelPatcher,
    GraniteMoeHybridModelPatcher,
    GraniteMoEModelPatcher,
    IBertModelPatcher,
    Idefics3ImageEmbeddingsModelPatcher,
    InputEmbeddingPatcher,
    InternLM2Patcher,
    InternLMModelPatcher,
    InternVL2ChatLangModelPatcher,
    InternVLChatImageEmbeddingModelPatcher,
    JaisModelPatcher,
    KokoroModelPatcher,
    Lfm2ModelPatcher,
    Lfm2MoeModelPatcher,
    Lfm3ModelPatcher,
    Lfm3OmniAudioDecoderPatcher,
    Lfm3OmniAudioEncoderPatcher,
    Lfm3OmniAudioOutEmbeddingsPatcher,
    Lfm3OmniDepthDecoderPatcher,
    Lfm3OmniLanguageModelPatcher,
    Lfm3OmniVisionEmbeddingsPatcher,
    Lfm3VlLanguageModelPatcher,
    Lfm3VlNestedLanguageModelPatcher,
    Lfm3VlVisionEmbeddingsPatcher,
    Llama4ImageEmbeddingsModelPatcher,
    Llama4TextModelPatcher,
    LlavaImageEmbeddingModelPatcher,
    LlavaNextVideoImageEmbeddingModelPatcher,
    LlavaQwen2ImageEmbeddingsModelPatcher,
    LTX2ConnectorsPatcher,
    LTX2TextEncoderPatcher,
    LTX2TransformerPatcher,
    LTX2VocoderPatcher,
    MairaImageEmbeddingModelPatcher,
    MambaPatcher,
    MiniCPM3Patcher,
    MiniCPM5MoeModelPatcher,
    MiniCPMModelPatcher,
    MiniCPMV4_6VisionEmbeddingsModelPatcher,
    MiniCPMV4_7LanguageModelPatcher,
    MiniCPMV4_7VisionEmbeddingsModule,
    MiniCPMV4_7VisionEmbeddingsPatcher,
    MiniCPMVImageEmbeddingsModelPatcher,
    MiniCPMVResamplerModelPatcher,
    Mistral3ImageEmbeddingModelPatcher,
    Mistral3MultiModalProjectorPatcher,
    MistralModelPatcher,
    MixtralModelPatcher,
    ModelPatcher,
    MPTModelPatcher,
    MuseGlimmerLanguageModelPatcher,
    MuseGlimmerTextEmbeddingsModelPatcher,
    MuseGlimmerVisionEmbeddingsModelPatcher,
    NemotronHModelPatcher,
    OVDecoderModelPatcher,
    OVSeq2SeqModelPatcher,
    Phi3ModelPatcher,
    Phi3VisionImageEmbeddingsPatcher,
    Phi4MMAudioEncoderPatcher,
    Phi4MMAudioForwardEmbeddingsPatcher,
    Phi4MMLanguageModelPatcher,
    Phi4MMVisionEmbeddingsPatcher,
    PhiMoEModelPatcher,
    Qwen2_5_VLVisionEmbMergerPatcher,
    Qwen2MoEPatcher,
    Qwen2VLLanguageModelPatcher,
    Qwen2VLVisionEmbMergerPatcher,
    Qwen3_5ForSequenceClassificationLanguageModelPatcher,
    Qwen3_5ModelPatcher,
    Qwen3_5MoeModelPatcher,
    Qwen3_5MoeMTPModelPatcher,
    Qwen3_5MoeMTPModule,
    Qwen3_5MTPModelPatcher,
    Qwen3_5MTPModule,
    Qwen3_5VisionEmbMergerPatcher,
    Qwen3ASRLanguageModelPatcher,
    Qwen3MoeModelPatcher,
    Qwen3NextModelPatcher,
    Qwen3OmniMoeAudioEncoderPatcher,
    Qwen3OmniMoeCode2WavPatcher,
    Qwen3OmniMoeCodePredictorPatcher,
    Qwen3OmniMoeLanguageModelPatcher,
    Qwen3OmniMoeTalkerLanguageModelPatcher,
    Qwen3OmniMoeVisionMergerPatcher,
    Qwen3TTSCodecPatcher,
    Qwen3TTSDecoderStackPatcher,
    Qwen3TTSEmbeddingPatcher,
    Qwen3TTSSpeakerEncoderPatcher,
    Qwen3VLLanguageModelPatcher,
    Qwen3VLVisionEmbMergerPatcher,
    Qwen4ExpLanguageModelPatcher,
    Qwen4ExpMTPModelPatcher,
    Qwen4ExpMTPModule,
    Qwen4ExpNGramEmbeddings,
    QwenImage21I2ITextEncoderModelPatcher,
    QwenImage21TextEncoderModelPatcher,
    QwenImage21TransformerModelPatcher,
    QwenImage21VaeModelPatcher,
    QwenImage21VisionModelPatcher,
    QwenImageTextEncoderModelPatcher,
    QwenImageTransformerModelPatcher,
    QwenImageVaeModelPatcher,
    QwenModelPatcher,
    SAMModelPatcher,
    SanaTextEncoderModelPatcher,
    SenseVoiceModelPatcher,
    SentenceTransformersTransformerPatcher,
    SpeechT5ModelPatcher,
    VideoChatFlashQwenVisionEmbeddingModelPatcher,
    XverseModelPatcher,
    Zamba2ModelPatcher,
    ZImageTextEncoderModelPatcher,
    ZImageTransformerModelPatcher,
    _get_model_attribute,
    bagel_reference_weights,
)
from optimum.exporters.openvino.utils import (
    GRANITEMOEHYBRID_ATTENTION_LAYER_TYPE,
    GRANITEMOEHYBRID_MAMBA_LAYER_TYPE,
    LTX2_ROPE_INPUTS,
    has_ltx2_extended_guidance_inputs,
)
from optimum.exporters.tasks import TasksManager
from optimum.intel.utils.import_utils import (
    is_diffusers_available,
    is_diffusers_version,
    is_torch_version,
    is_transformers_version,
)
from optimum.utils.input_generators import (
    ASTDummyAudioInputGenerator,
    BartDummyTextInputGenerator,
    BloomDummyPastKeyValuesGenerator,
    DummyDecoderTextInputGenerator,
    DummyInputGenerator,
    DummyPastKeyValuesGenerator,
    DummyPix2StructInputGenerator,
    DummyPointsGenerator,
    DummySeq2SeqDecoderTextInputGenerator,
    DummySeq2SeqPastKeyValuesGenerator,
    DummyTextInputGenerator,
    DummyVisionEmbeddingsGenerator,
    DummyVisionEncoderDecoderPastKeyValuesGenerator,
    DummyVisionInputGenerator,
    GemmaDummyPastKeyValuesGenerator,
    MistralDummyPastKeyValuesGenerator,
    PerceiverDummyInputGenerator,
    T5DummySeq2SeqPastKeyValuesGenerator,
)
from optimum.utils.normalized_config import (
    NormalizedConfig,
    NormalizedConfigManager,
    NormalizedEncoderDecoderConfig,
    NormalizedSeq2SeqConfig,
    NormalizedTextAndVisionConfig,
    NormalizedTextConfig,
    NormalizedVisionConfig,
)


COMMON_TEXT_TASKS = [
    "feature-extraction",
    "fill-mask",
    "multiple-choice",
    "question-answering",
    "text-classification",
    "token-classification",
]


COMMON_TEXT_GENERATION_TASKS = [
    "feature-extraction",
    "feature-extraction-with-past",
    "text-generation",
    "text-generation-with-past",
]

COMMON_TEXT2TEXT_GENERATION_TASKS = [
    *COMMON_TEXT_GENERATION_TASKS,
    "text2text-generation",
    "text2text-generation-with-past",
]


logger = logging.getLogger(__name__)


def init_model_configs():
    if "open_clip" not in TasksManager._LIBRARY_TO_SUPPORTED_MODEL_TYPES:
        TasksManager._LIBRARY_TO_SUPPORTED_MODEL_TYPES["open_clip"] = {}
    if "kokoro" not in TasksManager._LIBRARY_TO_SUPPORTED_MODEL_TYPES:
        TasksManager._LIBRARY_TO_SUPPORTED_MODEL_TYPES["kokoro"] = {}
    if "kokoro" not in TasksManager._LIBRARY_TO_TASKS_TO_MODEL_LOADER_MAP:
        from optimum.intel.utils.modeling_utils import _KokoroForTextToSpeech

        try:
            import kokoro as _kokoro_module

            if not hasattr(_kokoro_module, "_KokoroForTextToSpeech"):
                _kokoro_module._KokoroForTextToSpeech = _KokoroForTextToSpeech
            TasksManager._LIBRARY_TO_TASKS_TO_MODEL_LOADER_MAP["kokoro"] = {
                "text-to-audio": "_KokoroForTextToSpeech",
            }
        except ImportError:
            pass

    if "funasr" not in TasksManager._LIBRARY_TO_SUPPORTED_MODEL_TYPES:
        TasksManager._LIBRARY_TO_SUPPORTED_MODEL_TYPES["funasr"] = {}
    if "funasr" not in TasksManager._LIBRARY_TO_TASKS_TO_MODEL_LOADER_MAP:
        try:
            import importlib

            import funasr as _funasr_module

            if not hasattr(_funasr_module, "_FunASRForSpeechSeq2Seq"):
                _funasr_mod = importlib.import_module("optimum.intel.openvino.modeling_funasr")
                _funasr_module._FunASRForSpeechSeq2Seq = _funasr_mod._FunASRForSpeechSeq2Seq
            TasksManager._LIBRARY_TO_TASKS_TO_MODEL_LOADER_MAP["funasr"] = {
                "automatic-speech-recognition": "_FunASRForSpeechSeq2Seq",
            }
        except ImportError:
            pass

    TasksManager._CUSTOM_CLASSES[("pt", "phi4mm", "image-text-to-text")] = ("transformers", "AutoModelForCausalLM")
    TasksManager._CUSTOM_CLASSES[("pt", "phi4mm", "automatic-speech-recognition")] = (
        "transformers",
        "AutoModelForCausalLM",
    )
    TasksManager._CUSTOM_CLASSES[("pt", "phi4_multimodal", "image-text-to-text")] = (
        "transformers",
        "AutoModelForCausalLM",
    )
    TasksManager._CUSTOM_CLASSES[("pt", "phi4_multimodal", "automatic-speech-recognition")] = (
        "transformers",
        "AutoModelForCausalLM",
    )

    # since transformers v4.52, model can be loaded using default AutoModelForImageTextToText
    # https://github.com/huggingface/transformers/blob/v4.52.0/src/transformers/models/auto/modeling_auto.py#L899
    if is_transformers_version("<", "4.52"):
        TasksManager._CUSTOM_CLASSES[("pt", "llava_next_video", "image-text-to-text")] = (
            "transformers",
            "AutoModelForVision2Seq",
        )

    # Qwen3-ASR is loaded via trust_remote_code; register custom classes for task lookup.
    if is_transformers_version("==", "4.57.6"):
        TasksManager._CUSTOM_CLASSES[("pt", "qwen3_asr", "automatic-speech-recognition")] = (
            "transformers",
            "AutoModel",
        )
        TasksManager._CUSTOM_CLASSES[("pt", "qwen3_asr", "automatic-speech-recognition-with-past")] = (
            "transformers",
            "AutoModel",
        )

    # Qwen3OmniMoe is registered in transformers only under MODEL_FOR_TEXT_TO_WAVEFORM, so ASR and
    # image-text-to-text routings cannot be resolved by the stock AutoModel mappings and need
    # explicit custom classes. Qwen3OmniMoeForConditionalGeneration was added in transformers 5.0.
    if is_transformers_version(">=", "5.0"):
        TasksManager._CUSTOM_CLASSES[("pt", "qwen3_omni_moe", "automatic-speech-recognition")] = (
            "transformers",
            "Qwen3OmniMoeForConditionalGeneration",
        )
        TasksManager._CUSTOM_CLASSES[("pt", "qwen3_omni_moe", "image-text-to-text")] = (
            "transformers",
            "Qwen3OmniMoeForConditionalGeneration",
        )
        TasksManager._CUSTOM_CLASSES[("pt", "qwen3_omni_moe", "text-to-audio")] = (
            "transformers",
            "Qwen3OmniMoeForConditionalGeneration",
        )

    if is_diffusers_available() and "fill" not in TasksManager._DIFFUSERS_TASKS_TO_MODEL_LOADERS:
        TasksManager._DIFFUSERS_TASKS_TO_MODEL_LOADERS["fill"] = "FluxFillPipeline"
        TasksManager._DIFFUSERS_TASKS_TO_MODEL_MAPPINGS["fill"] = {"flux": "FluxFillPipeline"}
        TasksManager._DIFFUSERS_TASKS_TO_MODEL_LOADERS["text-to-image"] = ("AutoPipelineForText2Image", "SanaPipeline")
        if "text-to-image" not in TasksManager._DIFFUSERS_TASKS_TO_MODEL_MAPPINGS:
            TasksManager._DIFFUSERS_TASKS_TO_MODEL_MAPPINGS["text-to-image"] = {}
        TasksManager._DIFFUSERS_TASKS_TO_MODEL_MAPPINGS["text-to-image"]["sana"] = "SanaPipeline"
        TasksManager._DIFFUSERS_TASKS_TO_MODEL_MAPPINGS["text-to-image"]["sana-sprint"] = "SanaSprintPipeline"
        TasksManager._DIFFUSERS_TASKS_TO_MODEL_MAPPINGS["text-to-image"]["z-image"] = "ZImagePipeline"
        TasksManager._DIFFUSERS_TASKS_TO_MODEL_MAPPINGS.setdefault("image-to-image", {})
        TasksManager._DIFFUSERS_TASKS_TO_MODEL_MAPPINGS["image-to-image"]["z-image"] = "ZImageImg2ImgPipeline"
        TasksManager._DIFFUSERS_TASKS_TO_MODEL_MAPPINGS.setdefault("inpainting", {})
        TasksManager._DIFFUSERS_TASKS_TO_MODEL_MAPPINGS["inpainting"]["z-image"] = "ZImageInpaintPipeline"
    if is_diffusers_available():
        TasksManager._DIFFUSERS_TASKS_TO_MODEL_MAPPINGS.setdefault("text-to-video", {})
        TasksManager._DIFFUSERS_TASKS_TO_MODEL_MAPPINGS["text-to-video"]["ltx-video"] = "LTXPipeline"
        TasksManager._DIFFUSERS_TASKS_TO_MODEL_MAPPINGS["text-to-video"]["ltx2"] = "LTX2Pipeline"
        TasksManager._DIFFUSERS_TASKS_TO_MODEL_MAPPINGS.setdefault("image-to-video", {})
        TasksManager._DIFFUSERS_TASKS_TO_MODEL_MAPPINGS["image-to-video"]["ltx-video"] = "LTXImageToVideoPipeline"
        TasksManager._DIFFUSERS_TASKS_TO_MODEL_MAPPINGS["image-to-video"]["ltx2"] = "LTX2ImageToVideoPipeline"
        TasksManager._DIFFUSERS_TASKS_TO_MODEL_MAPPINGS.setdefault("video-to-video", {})
        TasksManager._DIFFUSERS_TASKS_TO_MODEL_MAPPINGS["video-to-video"]["ltx2"] = "LTX2ConditionPipeline"


init_model_configs()


register_in_tasks_manager = TasksManager.create_register("openvino", overwrite_existing=True)


@register_in_tasks_manager("baichuan", *["text-generation", "text-generation-with-past"], library_name="transformers")
class BaichaunOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig.with_args(
        num_layers="num_hidden_layers", num_attention_heads="num_attention_heads", hidden_size="hidden_size"
    )
    _MODEL_PATCHER = BaichuanModelPatcher
    MAX_TRANSFORMERS_VERSION = "4.57.6"


@register_in_tasks_manager(
    "qwen2",
    *[
        "text-generation",
        "text-generation-with-past",
        "feature-extraction",
        "feature-extraction-with-past",
        "text-classification",
        "token-classification",
    ],
    library_name="transformers",
)
class Qwen2OpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, MistralDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = MistralDummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = OVDecoderModelPatcher


@register_in_tasks_manager("qwen2_moe", *["text-generation", "text-generation-with-past"], library_name="transformers")
class Qwen2MoEOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, MistralDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = MistralDummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = Qwen2MoEPatcher


@register_in_tasks_manager(
    "qwen3",
    *[
        "text-generation",
        "text-generation-with-past",
        "feature-extraction",
        "feature-extraction-with-past",
        "text-classification",
    ],
    library_name="transformers",
)
class Qwen3OpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, GemmaDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = GemmaDummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = OVDecoderModelPatcher

    def __init__(
        self,
        config: PretrainedConfig,
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        use_past: bool = False,
        use_past_in_inputs: bool = False,
        preprocessors: list[Any] | None = None,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            use_past=use_past,
            use_past_in_inputs=use_past_in_inputs,
            preprocessors=preprocessors,
        )
        self.dflash = config_architecture(config) in DFLASH_ARCHITECTURES
        self.dflash2 = False
        self.markov_head = None
        if self.dflash:
            self.dflash2 = parse_and_validate_dflash_config(config).version == 2
            self.candidate_position_offset = dflash_candidate_position_offset(config)
            self.markov_head = markov_head_spec(config)
            if self.markov_head is not None:
                # The Markov head is exported as a separate model next to the draft backbone.
                self.SUPPORTED_BEHAVIORS = ["markov_head"]
            # DFlash draft checkpoints still advertise model_type="qwen3"; the
            # architecture and dflash_config fields identify the draft variant.
            self.DUMMY_INPUT_GENERATOR_CLASSES = (
                DummyTextInputGenerator,
                Eagle3VLMDummyGenerator,
                Eagle3DummyGenerator,
                GemmaDummyPastKeyValuesGenerator,
            )

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        if self.dflash:
            common_inputs = super().inputs
            common_inputs.pop("input_ids", None)
            # Every per-token input covers the new rows [context; block]: hidden_states is read in the context
            # rows and inputs_embeds in the block rows, as token_type_ids (0 context, 1 block) tells.
            for name in ("inputs_embeds", "hidden_states", "position_ids", "token_type_ids"):
                common_inputs[name] = {0: "batch_size", 1: "sequence_length"}
            if self.use_past_in_inputs:
                mask_length = "past_sequence_length + sequence_length"
            else:
                mask_length = "sequence_length"
            common_inputs["attention_mask"] = {0: "batch_size", 1: mask_length}
            return common_inputs
        if self.task in ["feature-extraction"]:
            common_inputs = {
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
            }
        else:
            common_inputs = super().inputs
        return common_inputs

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        if self.dflash:
            common_outputs = super().outputs
            common_outputs.pop("logits", None)
            return {
                "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
                **common_outputs,
            }
        return super().outputs

    def with_behavior(self, behavior: str):
        if behavior == "markov_head" and self.markov_head is not None:
            return MarkovHeadOpenVINOConfig(
                self._config,
                self.markov_head,
                task="feature-extraction",
                int_dtype=self.int_dtype,
                float_dtype=self.float_dtype,
                preprocessors=self._preprocessors,
            )
        raise ValueError(f"Unsupported behavior {behavior} for {type(self).__name__}.")

    def get_model_for_behavior(self, model, behavior: str):
        if behavior == "markov_head" and self.markov_head is not None:
            return model.markov_head_for_export(self.markov_head.top_k)
        raise ValueError(f"Unsupported behavior {behavior} for {type(self).__name__}.")


class MarkovHeadOpenVINOConfig(OpenVINOConfig):
    """The Markov-head model of a DFlash draft (a DSpark draft or a DFlash-2 draft), exported next to its backbone.

    The Top-K candidate scorer takes the draft rows of several blocks packed back to back (see
    `MarkovHeadForExport`). edge_scores already include each candidate's unary score, so the runtime must not add
    the draft logit again. A DSpark head also holds the dense Markov step over the same weights; the DFlash-2 head has no dense
    step and gates its transitions by the draft hidden states of the scored rows.
    """

    DUMMY_INPUT_GENERATOR_CLASSES = (Eagle3DummyGenerator,)
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    # Tells `convert.py` to stamp the DFlash RT-info block onto the exported graph,
    # the Markov head block rather than the draft one, and to skip the decoder runtime options.
    dflash = True
    markov_head_model = True

    def __init__(
        self,
        config: PretrainedConfig,
        markov_head: MarkovHeadSpec,
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        preprocessors: list[Any] | None = None,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            preprocessors=preprocessors,
        )
        self.markov_head = markov_head
        self.gated = markov_head.markov_head_type == DFLASH2_MARKOV_HEAD_TYPE

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        inputs = {
            "draft_logits": {0: "num_draft_rows"},  # draft logits of all blocks
            "anchor_token_ids": {0: "num_draft_blocks"},  # token before each block
            # start row of each block, so that blocks of different lengths can be scored in one call
            "subsequence_begins": {0: "num_draft_blocks + 1"},
        }
        if self.gated:
            inputs["draft_hidden_states"] = {0: "num_draft_rows"}  # draft hidden states of all blocks
        else:
            inputs["prev_token_ids"] = {0: "num_prev_tokens"}  # previous tokens
        return inputs

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        outputs = {
            "edge_scores": {0: "num_draft_rows"},  # candidate scores given the previous row's candidates
            "candidate_ids": {0: "num_draft_rows"},  # Top-K candidate tokens of each row
        }
        if not self.gated:
            # logit bias for each previous token
            outputs = {"markov_bias": {0: "num_prev_tokens"}, **outputs}
        return outputs


@register_in_tasks_manager(
    "qwen3_vl_text",
    *[
        "text-generation",
        "text-generation-with-past",
    ],
    library_name="transformers",
)
class Qwen3VLTextOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyQwen3VLLMInputGenerator, GemmaDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = GemmaDummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = OVDecoderModelPatcher

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        common_inputs = super().inputs
        common_inputs["visual_pos_masks"] = {0: "batch_size", 1: "sequence_length"}
        common_inputs["deepstack_visual_embeds"] = {0: "num_layers", 1: "visual_seqlen"}
        return common_inputs


@register_in_tasks_manager(
    "qwen3_omni_moe_text",
    *["text-generation", "text-generation-with-past"],
    library_name="transformers",
)
class Qwen3OmniMoeTextOpenVINOConfig(Qwen3VLTextOpenVINOConfig):
    # Inherits all config from Qwen3VL (identical architecture for text decoder).
    # Qwen3-Omni-MoE support requires Transformers 5.0+ (the fused-experts / router API);
    # override the Qwen3VL parent's 4.57.0 floor so 4.x fails fast with a clear message.
    MIN_TRANSFORMERS_VERSION = "5.0"


@register_in_tasks_manager(
    "qwen3_asr_text",
    *["text-generation", "text-generation-with-past"],
    library_name="transformers",
)
class Qwen3ASRTextOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyQwen2VLLMInputGenerator, Qwen3ASRDummySeq2SeqPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = Qwen3ASRDummySeq2SeqPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    MIN_TRANSFORMERS_VERSION = "4.57.6"
    MAX_TRANSFORMERS_VERSION = "4.57.6"
    _MODEL_PATCHER = OVDecoderModelPatcher


@register_in_tasks_manager(
    "qwen3_omni_moe_talker_text",
    *["text-generation", "text-generation-with-past"],
    library_name="transformers",
)
class Qwen3OmniMoeTalkerTextOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    MIN_TRANSFORMERS_VERSION = "5.0"

    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, GemmaDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = GemmaDummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = Qwen3OmniMoeTalkerLanguageModelPatcher


@register_in_tasks_manager(
    "qwen3_moe",
    *["text-generation", "text-generation-with-past", "feature-extraction", "feature-extraction-with-past"],
    library_name="transformers",
)
class Qwen3MoEOpenVINOConfig(Qwen3OpenVINOConfig):
    _MODEL_PATCHER = Qwen3MoeModelPatcher


@register_in_tasks_manager("minicpm", *["text-generation", "text-generation-with-past"], library_name="transformers")
class MiniCPMOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    MIN_TRANSFORMERS_VERSION = "4.51.0"
    MAX_TRANSFORMERS_VERSION = "4.53.3"
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, MistralDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = MistralDummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = MiniCPMModelPatcher


@register_in_tasks_manager(
    "minicpm5_moe", *["text-generation", "text-generation-with-past"], library_name="transformers"
)
class MiniCPM5MoeOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    MIN_TRANSFORMERS_VERSION = "5.25.0"
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, MistralDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = MistralDummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = MiniCPM5MoeModelPatcher


@register_in_tasks_manager("minicpm3", *["text-generation", "text-generation-with-past"], library_name="transformers")
class MiniCPM3OpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    MIN_TRANSFORMERS_VERSION = "4.51.0"
    MAX_TRANSFORMERS_VERSION = "4.53.3"
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, OVMiniCPM3DummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = OVMiniCPM3DummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = MiniCPM3Patcher


@register_in_tasks_manager(
    "smollm3",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text-classification",
    ],
    library_name="transformers",
)
class SmolLM3OpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, MistralDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = MistralDummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = OVDecoderModelPatcher


class NormalizedOuroConfig(NormalizedTextConfig):
    """Ouro is a Universal Transformer: the same ``num_hidden_layers`` decoder layers are looped
    ``total_ut_steps`` times, and every iteration stores its own key/value entry. The exported model
    therefore exposes ``num_hidden_layers * total_ut_steps`` past-key-value pairs."""

    @property
    def num_layers(self):
        return self.config.num_hidden_layers * getattr(self.config, "total_ut_steps", 1)


@register_in_tasks_manager(
    "ouro",
    *[
        "text-generation",
        "text-generation-with-past",
    ],
    library_name="transformers",
)
class OuroOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, MistralDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = MistralDummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedOuroConfig
    MIN_TRANSFORMERS_VERSION = "4.53.0"
    # Ouro relies on remote modeling code that is incompatible with transformers v5
    MAX_TRANSFORMERS_VERSION = "4.57.6"
    _MODEL_PATCHER = OVDecoderModelPatcher


@register_in_tasks_manager("stablelm", *["text-generation", "text-generation-with-past"], library_name="transformers")
class StableLMOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, MistralDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = MistralDummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = OVDecoderModelPatcher


@register_in_tasks_manager("chatglm", *["text-generation", "text-generation-with-past"], library_name="transformers")
class ChatGLM2OpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig.with_args(vocab_size="padded_vocab_size", num_layers="num_layers")
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, ChatGLM2DummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = ChatGLM2DummyPastKeyValuesGenerator
    _MODEL_PATCHER = ChatGLMModelPatcher
    MIN_TRANSFORMERS_VERSION = "4.51.0"
    MAX_TRANSFORMERS_VERSION = "4.55.4"

    def generate_dummy_inputs(self, framework: str = "pt", **kwargs):
        dummy_inputs_generators = self._create_dummy_input_generator_classes(**kwargs)

        dummy_inputs = {}
        input_names = [key for key in self.inputs.keys() if not key.startswith("past_key_values")]
        if self.use_past_in_inputs and self.use_cache_branch is not False:
            input_names.append("past_key_values")

        for input_name in input_names:
            input_was_inserted = False
            for dummy_input_gen in dummy_inputs_generators:
                if dummy_input_gen.supports_input(input_name):
                    dummy_inputs[input_name] = self.overwrite_shape_and_generate_input(
                        dummy_input_gen,
                        input_name,
                        framework,
                        input_shapes=kwargs,
                    )
                    input_was_inserted = True
                    break
            if not input_was_inserted:
                raise RuntimeError(
                    f'Could not generate dummy input for "{input_name}". Try adding a proper dummy input generator to the model OpenVINO config.'
                )

        # refer to https://github.com/huggingface/optimum/pull/764
        if (
            self.use_past_in_inputs
            and self.PAD_ATTENTION_MASK_TO_PAST
            and self.use_cache_branch is not False
            and "attention_mask" in dummy_inputs
        ):
            # Obtain the past sequence length from the value instead of the key (Bloom). ChatGLM has seq_len in 0 dim instead of -2
            seq_len_dim = 0 if not hasattr(self._normalized_config, "rope_ratio") else -2
            past_present_length = (
                dummy_inputs["input_ids"].shape[1] + dummy_inputs["past_key_values"][0][1].shape[seq_len_dim]
            )

            dummy_inputs["attention_mask"] = DummyInputGenerator.pad_input_on_dim(
                dummy_inputs["attention_mask"],
                desired_length=past_present_length,
                dim=1,
                dtype=dummy_inputs["attention_mask"].dtype,
            )

        return dummy_inputs

    def add_past_key_values(self, inputs_or_outputs: Dict[str, Dict[int, str]], direction: str):
        """
        Fills `input_or_outputs` mapping with past_key_values dynamic axes considering the direction.

        Args:
            inputs_or_outputs (`Dict[str, Dict[int, str]]`): The mapping to fill.
            direction (`str`):
                either "inputs" or "outputs", it specifies whether `input_or_outputs` is the input mapping or the
                output mapping, this is important for axes naming.
        """
        if direction not in ["inputs", "outputs"]:
            raise ValueError(f'direction must either be "inputs" or "outputs", but {direction} was given')

        if direction == "inputs":
            decoder_sequence_name = "past_sequence_length"
            name = "past_key_values"
        else:
            decoder_sequence_name = "past_sequence_length + present_length"
            name = "present"

        is_v4 = hasattr(self._normalized_config, "rope_ratio")
        for i in range(self._normalized_config.num_layers):
            inputs_or_outputs[f"{name}.{i}.key"] = (
                {1: "batch_size", 0: decoder_sequence_name}
                if not is_v4
                else {0: "batch_size", 2: decoder_sequence_name}
            )
            inputs_or_outputs[f"{name}.{i}.value"] = (
                {1: "batch_size", 0: decoder_sequence_name}
                if not is_v4
                else {0: "batch_size", 2: decoder_sequence_name}
            )


@register_in_tasks_manager("mixtral", *["text-generation", "text-generation-with-past"], library_name="transformers")
class MixtralOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (
        MistralDummyPastKeyValuesGenerator,
    ) + TextDecoderOpenVINOConfig.DUMMY_INPUT_GENERATOR_CLASSES
    DUMMY_PKV_GENERATOR_CLASS = MistralDummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig.with_args(num_key_value_heads="num_key_value_heads", allow_new=True)
    _MODEL_PATCHER = MixtralModelPatcher


@register_in_tasks_manager(
    "gemma",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text-classification",
    ],
    library_name="transformers",
)
class GemmaOpenVINOConfig(TextDecoderOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, GemmaDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = GemmaDummyPastKeyValuesGenerator
    _MODEL_PATCHER = OVDecoderModelPatcher
    MAX_TRANSFORMERS_VERSION = "5.0"

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        # position_ids was removed from optimum-openvino's gemma config because
        # it's not necessary (it's correctly generated inside the model)
        # but openvino genai requires it to be present to work properly
        inputs = super().inputs
        if "position_ids" not in inputs:
            inputs["position_ids"] = {0: "batch_size", 1: "sequence_length"}
        return inputs


@register_in_tasks_manager(
    "llama",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text-classification",
        "image-text-to-text",
    ],
    library_name="transformers",
)
class LlamaOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, MistralDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = MistralDummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = OVDecoderModelPatcher

    def __init__(
        self,
        config: PretrainedConfig,
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        use_past: bool = False,
        use_past_in_inputs: bool = False,
        preprocessors: list[Any] | None = None,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            use_past=use_past,
            use_past_in_inputs=use_past_in_inputs,
            preprocessors=preprocessors,
        )
        archs = getattr(config, "architectures", None)
        self.eagle3 = False
        self.eagle3_vlm = False
        if isinstance(archs, list) and len(archs) > 0 and "eagle3" in archs[0].lower():
            self.eagle3 = True
            # VLM Eagle3 targets a VLM model (e.g. Qwen3-VL) and requires
            # inputs_embeds instead of input_ids and 3D MRoPE position_ids.
            target_model_type = getattr(config, "target_model_type", "")
            modal_type = getattr(config, "modal_type", "")
            if modal_type == "VLM" or target_model_type in {"qwen2_vl", "qwen3_vl"}:
                self.eagle3_vlm = True
                # VLM Eagle3 always needs KV cache for speculative decoding,
                # regardless of whether the task includes "-with-past".
                self.use_past = True
                self.use_past_in_inputs = True
                # Eagle3VLMDummyGenerator must precede DummyTextInputGenerator
                # so it wins for inputs_embeds and position_ids generation.
                self.DUMMY_INPUT_GENERATOR_CLASSES = (
                    (Eagle3VLMDummyGenerator,) + self.DUMMY_INPUT_GENERATOR_CLASSES + (Eagle3DummyGenerator,)
                )
                # VLM Eagle3 export uses transformers modeling APIs that changed in 5.0.
                self.MAX_TRANSFORMERS_VERSION = "4.57.6"
            else:
                self.DUMMY_INPUT_GENERATOR_CLASSES += (Eagle3DummyGenerator,)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        common_inputs = super().inputs
        # Eagle3 model has additional conditional input
        if self.eagle3:
            common_inputs["hidden_states"] = {0: "batch_size", 1: "sequence_length", 2: "hidden_size"}
        # VLM Eagle3 uses inputs_embeds (not input_ids) and 3D MRoPE position_ids
        if self.eagle3_vlm:
            common_inputs.pop("input_ids", None)
            common_inputs["inputs_embeds"] = {0: "batch_size", 1: "sequence_length", 2: "hidden_size"}
            common_inputs["position_ids"] = {0: "num_dims", 1: "batch_size", 2: "sequence_length"}
        return common_inputs

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        common_outputs = super().outputs
        # d2t map for Eagle3 is required to map draft tokens to target model token
        if self.eagle3:
            common_outputs["d2t"] = {0: "vocab_size"}
        return common_outputs


@register_in_tasks_manager(
    "gpt_oss",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text-classification",
    ],
    library_name="transformers",
)
class GptOssOpenVINOConfig(LlamaOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, GemmaDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = GemmaDummyPastKeyValuesGenerator
    _MODEL_PATCHER = GptOssModelPatcher


@register_in_tasks_manager(
    "bitnet",
    *[
        "text-generation",
        "text-generation-with-past",
    ],
    library_name="transformers",
)
class BitnetOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, MistralDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = MistralDummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    MAX_TRANSFORMERS_VERSION = "4.57.6"
    _MODEL_PATCHER = OVDecoderModelPatcher


@register_in_tasks_manager(
    "exaone",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text-classification",
    ],
    library_name="transformers",
)
class ExaoneOpenVINOConfig(LlamaOpenVINOConfig):
    MAX_TRANSFORMERS_VERSION = "4.57.6"


@register_in_tasks_manager(
    "exaone4",
    *[
        "text-generation",
        "text-generation-with-past",
    ],
    library_name="transformers",
)
class Exaone4OpenVINOConfig(LlamaOpenVINOConfig):
    MAX_TRANSFORMERS_VERSION = "4.57.6"


@register_in_tasks_manager(
    "arcee",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text-classification",
    ],
    library_name="transformers",
)
class ArceeOpenVINOConfig(LlamaOpenVINOConfig):
    pass


@register_in_tasks_manager(
    "cohere2",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text-classification",
    ],
    library_name="transformers",
)
class Cohere2OpenVINOConfig(LlamaOpenVINOConfig):
    pass


@register_in_tasks_manager("qwen", *["text-generation", "text-generation-with-past"])
class QwenOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    MIN_TRANSFORMERS_VERSION = "4.51.0"
    MAX_TRANSFORMERS_VERSION = "4.55.4"
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig.with_args(
        num_layers="num_hidden_layers", num_attention_heads="num_attention_heads", hidden_size="hidden_size"
    )
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, QwenDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = QwenDummyPastKeyValuesGenerator
    _MODEL_PATCHER = QwenModelPatcher

    def generate_dummy_inputs(self, framework: str = "pt", **kwargs):
        dummy_inputs_generators = self._create_dummy_input_generator_classes(**kwargs)

        dummy_inputs = {}
        input_names = [key for key in self.inputs.keys() if not key.startswith("past_key_values")]
        if self.use_past_in_inputs and self.use_cache_branch is not False:
            input_names.append("past_key_values")

        for input_name in input_names:
            input_was_inserted = False
            for dummy_input_gen in dummy_inputs_generators:
                if dummy_input_gen.supports_input(input_name):
                    dummy_inputs[input_name] = self.overwrite_shape_and_generate_input(
                        dummy_input_gen,
                        input_name,
                        framework,
                        input_shapes=kwargs,
                    )
                    input_was_inserted = True
                    break
            if not input_was_inserted:
                raise RuntimeError(
                    f'Could not generate dummy input for "{input_name}". Try adding a proper dummy input generator to the model OpenVINO config.'
                )

        # refer to https://github.com/huggingface/optimum/pull/764
        if (
            self.use_past_in_inputs
            and self.PAD_ATTENTION_MASK_TO_PAST
            and self.use_cache_branch is not False
            and "attention_mask" in dummy_inputs
        ):
            # Obtain the past sequence length from the value instead of the key (Bloom). Qwen has seq_len in 1 dim instead of -2
            past_present_length = dummy_inputs["input_ids"].shape[1] + dummy_inputs["past_key_values"][0][1].shape[1]

            dummy_inputs["attention_mask"] = DummyInputGenerator.pad_input_on_dim(
                dummy_inputs["attention_mask"],
                desired_length=past_present_length,
                dim=1,
                dtype=dummy_inputs["attention_mask"].dtype,
            )

        return dummy_inputs

    def add_past_key_values(self, inputs_or_outputs: Dict[str, Dict[int, str]], direction: str):
        """
        Fills `input_or_outputs` mapping with past_key_values dynamic axes considering the direction.

        Args:
            inputs_or_outputs (`Dict[str, Dict[int, str]]`): The mapping to fill.
            direction (`str`):
                either "inputs" or "outputs", it specifies whether `input_or_outputs` is the input mapping or the
                output mapping, this is important for axes naming.
        """
        if direction not in ["inputs", "outputs"]:
            raise ValueError(f'direction must either be "inputs" or "outputs", but {direction} was given')

        if direction == "inputs":
            decoder_sequence_name = "past_sequence_length"
            name = "past_key_values"
        else:
            decoder_sequence_name = "past_sequence_length + sequence_length"
            name = "present"

        for i in range(self._normalized_config.num_layers):
            inputs_or_outputs[f"{name}.{i}.key"] = {0: "batch_size", 1: decoder_sequence_name}
            inputs_or_outputs[f"{name}.{i}.value"] = {0: "batch_size", 1: decoder_sequence_name}


@register_in_tasks_manager(
    "starcoder2", *["text-generation", "text-generation-with-past"], library_name="transformers"
)
class Starcoder2OpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, MistralDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = MistralDummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = OVDecoderModelPatcher


@register_in_tasks_manager("internlm2", *["text-generation", "text-generation-with-past"], library_name="transformers")
class InternLM2OpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    MAX_TRANSFORMERS_VERSION = "4.57.6"
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, MistralDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = MistralDummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = InternLM2Patcher


@register_in_tasks_manager("orion", *["text-generation", "text-generation-with-past"], library_name="transformers")
class OrionOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    MAX_TRANSFORMERS_VERSION = "4.57.6"
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, MistralDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = MistralDummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = OVDecoderModelPatcher


@register_in_tasks_manager("olmo", *["text-generation", "text-generation-with-past"], library_name="transformers")
class OlmoOpenVINOConfig(LlamaOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig


@register_in_tasks_manager(
    "mpt", *["text-generation", "text-generation-with-past", "text-classification"], library_name="transformers"
)
class MPTOpenVINOConfig(TextDecoderOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig.with_args(
        num_attention_heads="n_heads", hidden_size="d_model", num_layers="n_layers"
    )
    _MODEL_PATCHER = MPTModelPatcher


@register_in_tasks_manager(
    "phi3",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text-classification",
    ],
    library_name="transformers",
)
class Phi3OpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig.with_args(num_key_value_heads="num_key_value_heads", allow_new=True)
    DUMMY_INPUT_GENERATOR_CLASSES = (
        MistralDummyPastKeyValuesGenerator,
    ) + TextDecoderOpenVINOConfig.DUMMY_INPUT_GENERATOR_CLASSES
    DUMMY_PKV_GENERATOR_CLASS = MistralDummyPastKeyValuesGenerator
    _MODEL_PATCHER = Phi3ModelPatcher


@register_in_tasks_manager(
    "phimoe",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text-classification",
    ],
    library_name="transformers",
)
class PhiMoEOpenVINOConfig(Phi3OpenVINOConfig):
    _MODEL_PATCHER = PhiMoEModelPatcher


@register_in_tasks_manager(
    "phi",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text-classification",
    ],
    library_name="transformers",
)
class PhiOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = OVDecoderModelPatcher


@register_in_tasks_manager(
    "falcon",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "question-answering",
        "text-generation",
        "text-generation-with-past",
        "token-classification",
    ],
    library_name="transformers",
)
class FalconOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    DUMMY_INPUT_GENERATOR_CLASSES = (
        OVFalconDummyPastKeyValuesGenerator,
    ) + TextDecoderOpenVINOConfig.DUMMY_INPUT_GENERATOR_CLASSES
    DUMMY_PKV_GENERATOR_CLASS = OVFalconDummyPastKeyValuesGenerator
    _MODEL_PATCHER = FalconModelPatcher

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        common_inputs = super().inputs

        if self._config.alibi:
            common_inputs.pop("position_ids", None)

        return common_inputs


@register_in_tasks_manager(
    "persimmon",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text-classification",
    ],
    library_name="transformers",
)
class PersimmonOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = OVDecoderModelPatcher


@register_in_tasks_manager("biogpt", *["text-generation", "text-generation-with-past"], library_name="transformers")
class BioGPTOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = OVDecoderModelPatcher


@register_in_tasks_manager(
    "gpt_neo",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text-classification",
    ],
    library_name="transformers",
)
class GPTNeoOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig.with_args(num_attention_heads="num_heads")
    _MODEL_PATCHER = GptNeoModelPatcher


@register_in_tasks_manager(
    "gptj",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text-classification",
    ],
    library_name="transformers",
)
class GPTJOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig.with_args(num_layers="n_layer", num_attention_heads="n_head")
    _MODEL_PATCHER = GptJModelPatcher


@register_in_tasks_manager(
    "bloom",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text-classification",
        "token-classification",
    ],
    library_name="transformers",
)
class BloomOpenVINOConfig(TextDecoderOpenVINOConfig):
    # Bloom does not require position_ids input.
    DUMMY_PKV_GENERATOR_CLASS = BloomDummyPastKeyValuesGenerator
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, BloomDummyPastKeyValuesGenerator)
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig.with_args(num_layers="n_layer", num_attention_heads="n_head")
    _MODEL_PATCHER = BloomModelPatcher


@register_in_tasks_manager(
    "cohere",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text-classification",
    ],
    library_name="transformers",
)
class CohereOpenVINOConfig(LlamaOpenVINOConfig):
    pass


@register_in_tasks_manager("xglm", *["text-generation", "text-generation-with-past"], library_name="transformers")
class XGLMConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig.with_args(
        num_attention_heads="attention_heads", hidden_size="d_model"
    )
    _MODEL_PATCHER = OVDecoderModelPatcher


@register_in_tasks_manager("aquila", *["text-generation", "text-generation-with-past"], library_name="transformers")
class AquilaMOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    MAX_TRANSFORMERS_VERSION = "4.57.6"
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, AquilaDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = AquilaDummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig.with_args(num_key_value_heads="num_key_value_heads", allow_new=True)
    _MODEL_PATCHER = AquilaModelPatcher


@register_in_tasks_manager("xverse", *["text-generation", "text-generation-with-past"], library_name="transformers")
class XverseMOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    MAX_TRANSFORMERS_VERSION = "4.57.6"
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, DummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = DummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = XverseModelPatcher


@register_in_tasks_manager("internlm", *["text-generation", "text-generation-with-past"], library_name="transformers")
class InternLMOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    MAX_TRANSFORMERS_VERSION = "4.57.6"
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, DummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = DummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = InternLMModelPatcher


@register_in_tasks_manager(
    "codegen",
    *["feature-extraction", "feature-extraction-with-past", "text-generation", "text-generation-with-past"],
    library_name="transformers",
)
class CodeGenOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig.with_args(num_layers="n_layer", num_attention_heads="n_head")
    _MODEL_PATCHER = CodeGenModelPatcher


@register_in_tasks_manager(
    "dbrx",
    *["text-generation", "text-generation-with-past"],
    library_name="transformers",
)
class DBRXOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    MAX_TRANSFORMERS_VERSION = "4.57.6"
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig.with_args(
        num_attention_heads="n_heads",
        hidden_size="d_model",
        num_layers="n_layers",
        num_key_value_heads="attn_config.kv_n_heads",
        allow_new=True,
    )
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, MistralDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = MistralDummyPastKeyValuesGenerator
    _MODEL_PATCHER = DBRXModelPatcher


@register_in_tasks_manager(
    "jais",
    *["text-generation", "text-generation-with-past"],
    library_name="transformers",
)
class JaisOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    MAX_TRANSFORMERS_VERSION = "4.57.6"
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, DummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = DummyPastKeyValuesGenerator
    _MODEL_PATCHER = JaisModelPatcher


@register_in_tasks_manager("arctic", *["text-generation", "text-generation-with-past"], library_name="transformers")
class ArcticOpenVINOConfig(MixtralOpenVINOConfig):
    MIN_TRANSFORMERS_VERSION = "4.51.0"
    MAX_TRANSFORMERS_VERSION = "4.53.3"
    _MODEL_PATCHER = ArcticModelPatcher


@register_in_tasks_manager(
    "mistral",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text-classification",
    ],
    library_name="transformers",
)
class MistralOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig.with_args(num_key_value_heads="num_key_value_heads", allow_new=True)
    DUMMY_INPUT_GENERATOR_CLASSES = (
        MistralDummyPastKeyValuesGenerator,
    ) + TextDecoderOpenVINOConfig.DUMMY_INPUT_GENERATOR_CLASSES
    DUMMY_PKV_GENERATOR_CLASS = MistralDummyPastKeyValuesGenerator
    _MODEL_PATCHER = MistralModelPatcher


@register_in_tasks_manager(
    "ministral3",
    "text-generation-with-past",
    library_name="transformers",
)
class Ministral3OpenVINOConfig(MistralOpenVINOConfig):
    # ministral3 is the text-decoder config used inside Mistral3ForConditionalGeneration (Mistral3 VLM family).
    MIN_TRANSFORMERS_VERSION = "5.0.0"


@register_in_tasks_manager(
    "gpt_neox",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text-classification",
    ],
    library_name="transformers",
)
class GPTNeoxOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = OVDecoderModelPatcher


@register_in_tasks_manager(
    "gpt_neox_japanese", *["text-generation", "text-generation-with-past"], library_name="transformers"
)
class GPTNeoxJapaneseOpenVINOConfig(TextDecoderOpenVINOConfig):
    # GPTNeoxJapanese does not require position_ids input.
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = OVDecoderModelPatcher


@register_in_tasks_manager(
    "gemma2",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text-classification",
    ],
    library_name="transformers",
)
class Gemma2OpenVINOConfig(GemmaOpenVINOConfig):
    _MODEL_PATCHER = Gemma2ModelPatcher
    MAX_TRANSFORMERS_VERSION = None


@register_in_tasks_manager(
    "gemma3_text",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text-classification",
    ],
    library_name="transformers",
)
class Gemma3TextOpenVINOConfig(Gemma2OpenVINOConfig):
    pass


@register_in_tasks_manager(
    "gemma4_text",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text-classification",
    ],
    library_name="transformers",
)
class Gemma4TextOpenVINOConfig(Gemma3TextOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, Gemma4DummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = Gemma4DummyPastKeyValuesGenerator
    MIN_TRANSFORMERS_VERSION = "5.5"

    def add_past_key_values(self, inputs_or_outputs: dict[str, dict[int, str]], direction: str):
        if direction not in ["inputs", "outputs"]:
            raise ValueError(f'direction must either be "inputs" or "outputs", but {direction} was given')

        if direction == "inputs":
            decoder_sequence_name = "past_sequence_length"
            name = "past_key_values"
        else:
            decoder_sequence_name = "past_sequence_length + sequence_length"
            name = "present"

        num_kv_shared_layers = self._normalized_config.config.num_kv_shared_layers
        if num_kv_shared_layers > 0:
            layer_types = self._normalized_config.config.layer_types[:-num_kv_shared_layers]
        else:
            layer_types = self._normalized_config.config.layer_types

        for i, layer_type in enumerate(layer_types):
            inputs_or_outputs[f"{name}.{i}.key"] = {0: "batch_size", 2: decoder_sequence_name}
            inputs_or_outputs[f"{name}.{i}.value"] = {0: "batch_size", 2: decoder_sequence_name}


@register_in_tasks_manager(
    "gemma4_unified_text",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text-classification",
    ],
    library_name="transformers",
)
class Gemma4UnifiedTextOpenVINOConfig(Gemma4TextOpenVINOConfig):
    # The gemma4_unified text model shares gemma4's KV-cache layout (mixed sliding/full
    # attention, optional global KV heads / head dim), so add_past_key_values is inherited.
    # It has no per-layer embeddings (PLE), so no extra inputs are required.
    MIN_TRANSFORMERS_VERSION = "5.10"


@register_in_tasks_manager(
    "gemma3n_text",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text-classification",
    ],
    library_name="transformers",
)
class Gemma3nTextOpenVINOConfig(Gemma4TextOpenVINOConfig):
    MIN_TRANSFORMERS_VERSION = "5.0"


@register_in_tasks_manager("deci", *["text-generation", "text-generation-with-past"], library_name="transformers")
class DeciOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    MAX_TRANSFORMERS_VERSION = "4.57.6"
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, DeciDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = DeciDummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = DeciLMModelPatcher


class CLIPNormalizedConfig(NormalizedTextAndVisionConfig):
    TEXT_CONFIG = "text_config"
    VISION_CONFIG = "vision_config"


class SiglipNormalizedConfig(CLIPNormalizedConfig):
    pass


@register_in_tasks_manager("clip", *["zero-shot-image-classification"], library_name="open_clip")
class OpenCLIPOpenVINOConfig(TextAndVisionOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = CLIPNormalizedConfig

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "input_ids": {0: "text_batch_size"},
            "pixel_values": {0: "image_batch_size", 1: "num_channels", 2: "height", 3: "width"},
            "attention_mask": {0: "text_batch_size"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "text_features": {0: "text_batch_size"},
            "image_features": {0: "image_batch_size"},
        }

    def rename_ambiguous_inputs(self, inputs):
        model_inputs = {}
        model_inputs["image"] = inputs["pixel_values"]
        model_inputs["text"] = inputs["input_ids"]
        return model_inputs

    def generate_dummy_inputs(self, framework: str = "pt", **kwargs):
        # override sequence_length shape here in the kwargs
        kwargs["sequence_length"] = self._config.text_config.context_length
        return super().generate_dummy_inputs(framework, **kwargs)

    def generate_dummy_inputs_for_validation(
        self, reference_model_inputs: Dict[str, Any], ov_input_names: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        if "attention_mask" in reference_model_inputs:
            reference_model_inputs.pop("attention_mask")
        if "image" in ov_input_names and "pixel_values" in reference_model_inputs:
            reference_model_inputs["image"] = reference_model_inputs.pop("pixel_values")
        if "text" in ov_input_names and "input_ids" in reference_model_inputs:
            reference_model_inputs["text"] = reference_model_inputs.pop("input_ids")
        return super().generate_dummy_inputs_for_validation(reference_model_inputs)


@register_in_tasks_manager("clip_text_model", *["feature-extraction"], library_name="open_clip")
class OpenCLIPTextOpenVINOConfig(TextEncoderOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedConfig.with_args(
        vocab_size="vocab_size",
        sequence_length="max_position_embeddings",
        num_layers="num_hidden_layers",
        allow_new=True,
    )

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "input_ids": {0: "text_batch_size"},
            "attention_mask": {0: "text_batch_size"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "text_features": {0: "text_batch_size"},
        }

    def rename_ambiguous_inputs(self, inputs):
        model_inputs = {}
        model_inputs["text"] = inputs["input_ids"]
        # model_inputs["attn_mask"] = inputs["attention_mask"]
        return model_inputs

    def generate_dummy_inputs(self, framework: str = "pt", **kwargs):
        # override sequence_length shape here in the kwargs
        kwargs["sequence_length"] = self._config.context_length
        dummy_inputs = super().generate_dummy_inputs(framework=framework, **kwargs)
        return dummy_inputs


@register_in_tasks_manager("clip_vision_model", *["feature-extraction"], library_name="open_clip")
class OpenCLIPVisualOpenVINOConfig(VisionOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedVisionConfig

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "pixel_values": {0: "image_batch_size", 1: "num_channels", 2: "height", 3: "width"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "image_features": {0: "image_batch_size"},
        }

    def rename_ambiguous_inputs(self, inputs):
        model_inputs = {}
        model_inputs["x"] = inputs["pixel_values"]
        return model_inputs


@register_in_tasks_manager(
    "clip", *["feature-extraction", "zero-shot-image-classification"], library_name="transformers"
)
class CLIPOpenVINOConfig(TextAndVisionOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = CLIPNormalizedConfig

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        inputs = {"pixel_values": {0: "batch_size", 1: "num_channels", 2: "height", 3: "width"}}

        if self.task in ["feature-extraction", "zero-shot-image-classification"]:
            inputs.update(
                {
                    "input_ids": {0: "text_batch_size", 1: "sequence_length"},
                    "attention_mask": {0: "text_batch_size", 1: "sequence_length"},
                }
            )

        return inputs

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        if self.task in ["feature-extraction", "zero-shot-image-classification"]:
            return {
                "logits_per_image": {0: "image_batch_size", 1: "text_batch_size"},
                "logits_per_text": {0: "text_batch_size", 1: "image_batch_size"},
                "text_embeds": {0: "text_batch_size"},
                "image_embeds": {0: "image_batch_size"},
            }
        else:
            return super().outputs


@register_in_tasks_manager("clip_text_model", *["feature-extraction"], library_name="transformers")
@register_in_tasks_manager("clip-text", *["feature-extraction"], library_name="diffusers")
class CLIPTextOpenVINOConfig(TextEncoderOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedConfig.with_args(
        vocab_size="vocab_size",
        sequence_length="max_position_embeddings",
        num_layers="num_hidden_layers",
        allow_new=True,
    )

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        common_outputs = {
            "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
            "pooler_output": {0: "batch_size"},
        }

        if self._normalized_config.output_hidden_states:
            for i in range(self._normalized_config.num_layers + 1):
                common_outputs[f"hidden_states.{i}"] = {0: "batch_size", 1: "sequence_length"}

        return common_outputs


@register_in_tasks_manager("clip-text-with-projection", *["feature-extraction"], library_name="diffusers")
class CLIPTextWithProjectionOpenVINOConfig(TextEncoderOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedConfig.with_args(
        vocab_size="vocab_size",
        sequence_length="max_position_embeddings",
        num_layers="num_hidden_layers",
        allow_new=True,
    )

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        common_outputs = {
            "text_embeds": {0: "batch_size", 1: "sequence_length"},
            "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
        }
        if self._normalized_config.output_hidden_states:
            for i in range(self._normalized_config.num_layers + 1):
                common_outputs[f"hidden_states.{i}"] = {0: "batch_size", 1: "sequence_length"}

        return common_outputs


@register_in_tasks_manager("clip_vision_model", *["feature-extraction"], library_name="transformers")
class CLIPVisionModelOpenVINOConfig(VisionOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedVisionConfig

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {"pixel_values": {0: "batch_size", 1: "num_channels", 2: "height", 3: "width"}}

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        common_outputs = super().outputs
        common_outputs["last_hidden_state"] = {0: "batch_size"}
        common_outputs["pooler_output"] = {0: "batch_size"}

        return common_outputs


@register_in_tasks_manager(
    "ibert",
    *[
        "feature-extraction",
        "fill-mask",
        "text-classification",
        "multiple-choice",
        "token-classification",
        "question-answering",
    ],
    library_name="transformers",
)
class IBertOpenVINOConfig(TextEncoderOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = IBertModelPatcher

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        if self.task == "multiple-choice":
            dynamic_axis = {0: "batch_size", 1: "num_choices", 2: "sequence_length"}
        else:
            dynamic_axis = {0: "batch_size", 1: "sequence_length"}
        return {"input_ids": dynamic_axis, "attention_mask": dynamic_axis}


# TODO: this is a very confusing class TBH, why not simply decompose the VLM into components, like diffusion models ?
class LMInputEmbedsConfigHelper(TextDecoderWithPositionIdsOpenVINOConfig):
    def __init__(
        self, export_config, patcher_cls=None, dummy_input_generator=None, inputs_update=None, task="text-generation"
    ):
        self.orig_export_config = export_config
        if dummy_input_generator is not None:
            export_config.DUMMY_INPUT_GENERATOR_CLASSES = (
                dummy_input_generator,
            ) + export_config.DUMMY_INPUT_GENERATOR_CLASSES
        self.DUMMY_INPUT_GENERATOR_CLASSES = export_config.DUMMY_INPUT_GENERATOR_CLASSES
        self.DUMMY_PKV_GENERATOR_CLASS = export_config.DUMMY_PKV_GENERATOR_CLASS
        self._config = export_config._config
        self._normalized_config = export_config._normalized_config
        self.use_past = export_config.use_past
        self.patcher_cls = patcher_cls
        self.input_info_upd = inputs_update
        self.task = task

    def patch_model_for_export(
        self, model: PreTrainedModel, model_kwargs: Optional[Dict[str, Any]] = None
    ) -> ModelPatcher:
        model_kwargs = model_kwargs or {}
        model_kwargs["use_cache"] = True
        if self.patcher_cls is not None:
            return self.patcher_cls(self, model, model_kwargs=model_kwargs)
        # Refer to DecoderModelPatcher.
        return self.orig_export_config.patch_model_for_export(model, model_kwargs=model_kwargs)

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        outputs = self.orig_export_config.outputs
        if self.task == "feature-extraction":
            outputs["last_hidden_state"] = {0: "batch_size", 1: "patch_height", 2: "patch_width"}
        return outputs

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        orig_inputs = self.orig_export_config.inputs
        input_ids_config = orig_inputs.pop("input_ids")
        orig_inputs["inputs_embeds"] = input_ids_config
        if self.input_info_upd is not None:
            orig_inputs.update(self.input_info_upd)
        return orig_inputs

    def generate_dummy_inputs(self, framework: str = "pt", **kwargs):
        dummy_inputs = self.orig_export_config.generate_dummy_inputs(framework, **kwargs)
        input_ids = dummy_inputs.pop("input_ids")
        pask_key_values = dummy_inputs.get("past_key_values")
        inputs_embed_shape = (input_ids.shape[0], input_ids.shape[1], self._normalized_config.hidden_size)
        inputs_embeds = self.orig_export_config.DUMMY_INPUT_GENERATOR_CLASSES[0].random_float_tensor(
            inputs_embed_shape
        )
        dummy_inputs["inputs_embeds"] = inputs_embeds
        if "token_type_ids" in self.inputs:
            token_type_ids_shape = (input_ids.shape[0], input_ids.shape[1] + pask_key_values[0][0].shape[-2])
            dummy_inputs["token_type_ids"] = self.orig_export_config.DUMMY_INPUT_GENERATOR_CLASSES[
                0
            ].random_int_tensor(token_type_ids_shape, min_value=0, max_value=2)
        if "per_layer_inputs" in self.inputs:
            per_layer_inputs_shape = (
                input_ids.shape[0],
                input_ids.shape[1],
                self._normalized_config.config.num_hidden_layers,
                self._normalized_config.config.hidden_size_per_layer_input,
            )
            dummy_inputs["per_layer_inputs"] = self.orig_export_config.DUMMY_INPUT_GENERATOR_CLASSES[
                0
            ].random_float_tensor(per_layer_inputs_shape)
        return dummy_inputs


class InputEmbedOpenVINOConfig(TextDecoderOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = InputEmbeddingPatcher

    @property
    def inputs(self):
        return {"input_ids": {0: "batch_size", 1: "sequence_length"}}

    @property
    def outputs(self):
        return {"inputs_embeds": {0: "batch_size", 1: "sequence_length"}}

    def rename_ambiguous_inputs(self, inputs):
        model_inputs = {}
        model_inputs["input"] = inputs["input_ids"]
        return model_inputs


def get_vlm_internal_text_generation_config(model_type, model_config, int_dtype, float_dtype):
    model_type = model_type

    if model_type not in TasksManager._SUPPORTED_MODEL_TYPE:
        raise ValueError(
            f"Unsupported language model type provided `{model_type}`. Please define custom export config"
        )

    if "text-generation-with-past" not in TasksManager._SUPPORTED_MODEL_TYPE[model_type]["openvino"]:
        raise ValueError(
            f"Export config for text generation for `{model_type}` is not available. Please define custom export config"
        )
    export_config_class = TasksManager._SUPPORTED_MODEL_TYPE[model_type]["openvino"]["text-generation-with-past"]
    export_config = export_config_class(
        model_config,
        use_past=True,
        use_past_in_inputs=True,
        int_dtype=int_dtype,
        float_dtype=float_dtype,
    )
    return export_config


def get_vlm_text_embeddings_config(
    model_type, model_config, int_dtype, float_dtype, min_transformers_version=None, max_transformers_version=None
):
    internal_export_config = get_vlm_internal_text_generation_config(model_type, model_config, int_dtype, float_dtype)
    InputEmbedOpenVINOConfig.NORMALIZED_CONFIG_CLASS = internal_export_config.NORMALIZED_CONFIG_CLASS
    export_config = InputEmbedOpenVINOConfig(
        model_config,
        task="feature-extraction",
        int_dtype=int_dtype,
        float_dtype=float_dtype,
    )
    if min_transformers_version is not None:
        export_config.MIN_TRANSFORMERS_VERSION = min_transformers_version
    if max_transformers_version is not None:
        export_config.MAX_TRANSFORMERS_VERSION = max_transformers_version
    return export_config


def get_vlm_text_generation_config(
    model_type,
    model_config,
    int_dtype,
    float_dtype,
    model_patcher=None,
    dummy_input_generator=None,
    inputs_update=None,
    task=None,
    min_transformers_version=None,
    max_transformers_version=None,
):
    internal_export_config = get_vlm_internal_text_generation_config(model_type, model_config, int_dtype, float_dtype)
    export_config = LMInputEmbedsConfigHelper(
        internal_export_config,
        patcher_cls=model_patcher,
        dummy_input_generator=dummy_input_generator,
        inputs_update=inputs_update,
        task=task,
    )
    export_config._normalized_config = internal_export_config._normalized_config
    if min_transformers_version is not None:
        export_config.MIN_TRANSFORMERS_VERSION = min_transformers_version
    if max_transformers_version is not None:
        export_config.MAX_TRANSFORMERS_VERSION = max_transformers_version
    return export_config


class VLMConfigBehavior(str, enum.Enum):
    VISION_EMBEDDINGS = "vision_embeddings"
    TEXT_EMBEDDINGS = "text_embeddings"
    LANGUAGE = "language"


class BaseVLMOpenVINOConfig(OpenVINOConfig):
    SUPPORTED_BEHAVIORS = [model_type.value for model_type in VLMConfigBehavior]
    NORMALIZED_CONFIG_CLASS = NormalizedVisionConfig
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyVisionInputGenerator,)
    SUPPORTS_PAST = True

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: VLMConfigBehavior = VLMConfigBehavior.VISION_EMBEDDINGS,
        preprocessors: Optional[List[Any]] = None,
        **kwargs,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            preprocessors=preprocessors,
        )
        self._behavior = behavior

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        if not self._behavior == VLMConfigBehavior.VISION_EMBEDDINGS:
            return {}
        return {"pixel_values": {0: "batch_size", 2: "height", 3: "width"}}

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        if not self._behavior == VLMConfigBehavior.VISION_EMBEDDINGS:
            return {}
        return {"last_hidden_state": {0: "batch_size"}}

    def with_behavior(
        self,
        behavior: Union[str, VLMConfigBehavior],
    ):
        """
        Creates a config for different behaviour.

        Args:
            behavior ([`ConfigBehavior`]):
                The behavior to use for the new instance.
        """
        if isinstance(behavior, str) and not isinstance(behavior, VLMConfigBehavior):
            behavior = VLMConfigBehavior(behavior)

        if behavior == VLMConfigBehavior.TEXT_EMBEDDINGS:
            model_type = self._orig_config.text_config.model_type
            return get_vlm_text_embeddings_config(
                model_type, self._orig_config.text_config, self.int_dtype, self.float_dtype
            )

        if behavior == VLMConfigBehavior.LANGUAGE:
            model_type = self._orig_config.text_config.model_type
            return get_vlm_text_generation_config(
                model_type, self._orig_config.text_config, self.int_dtype, self.float_dtype
            )

        if behavior == VLMConfigBehavior.VISION_EMBEDDINGS:
            return self.__class__(
                self._orig_config,
                task=self.task,
                int_dtype=self.int_dtype,
                float_dtype=self.float_dtype,
                behavior=behavior,
                preprocessors=self._preprocessors,
            )

    def get_model_for_behavior(self, model, behavior: Union[str, VLMConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, VLMConfigBehavior):
            behavior = VLMConfigBehavior(behavior)

        if behavior == VLMConfigBehavior.LANGUAGE:
            return _get_model_attribute(model, "language_model") if not hasattr(model, "lm_head") else model

        if behavior == VLMConfigBehavior.VISION_EMBEDDINGS:
            return model

        if behavior == VLMConfigBehavior.TEXT_EMBEDDINGS:
            text_embedding = model.get_input_embeddings()
            text_embedding.config = _get_model_attribute(model, "language_model").config
            return text_embedding

    def patch_model_for_export(self, model: PreTrainedModel, model_kwargs: Optional[Dict[str, Any]] = None):
        model_kwargs = model_kwargs or {}
        if self._behavior != VLMConfigBehavior.VISION_EMBEDDINGS:
            return super().patch_model_for_export(model, model_kwargs)
        return CommonImageEmbeddingsModelPatcher(self, model, model_kwargs)


@register_in_tasks_manager("llava", *["image-text-to-text"], library_name="transformers")
class LlavaOpenVINOConfig(BaseVLMOpenVINOConfig):
    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: VLMConfigBehavior = VLMConfigBehavior.VISION_EMBEDDINGS,
        preprocessors: Optional[List[Any]] = None,
        **kwargs,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            preprocessors=preprocessors,
        )
        self._orig_config = config
        if self._behavior == VLMConfigBehavior.VISION_EMBEDDINGS and hasattr(config, "vision_config"):
            self._config = config.vision_config
            self._normalized_config = self.NORMALIZED_CONFIG_CLASS(self._config)

    def patch_model_for_export(self, model: PreTrainedModel, model_kwargs: Optional[Dict[str, Any]] = None):
        model_kwargs = model_kwargs or {}
        if self._behavior != VLMConfigBehavior.VISION_EMBEDDINGS:
            return super().patch_model_for_export(model, model_kwargs)
        return LlavaImageEmbeddingModelPatcher(self, model, model_kwargs)

    def generate_dummy_inputs(self, framework: str = "pt", **kwargs) -> Dict:
        if self._behavior == VLMConfigBehavior.VISION_EMBEDDINGS and self._config.model_type == "pixtral":
            kwargs["batch_size"] = 1
        return super().generate_dummy_inputs(framework, **kwargs)


@register_in_tasks_manager("llava_next", *["image-text-to-text"], library_name="transformers")
class LlavaNextOpenVINOConfig(LlavaOpenVINOConfig):
    pass


class LLavaMultimodalProjectorOpenVINOConfig(OpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyLLavaMultiModalProjectorInputGenerator,)
    NORMALIZED_CONFIG_CLASS = NormalizedVisionConfig

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {"image_features": {0: "batch_size", 1: "sequence_length"}}

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {"hidden_states": {0: "batch_size", 1: "sequence_length"}}


class LlavaNextVideoConfigBehavior(str, enum.Enum):
    LANGUAGE = "language"
    VISION_EMBEDDINGS = "vision_embeddings"
    VISION_RESAMPLER = "vision_resampler"
    MULTI_MODAL_PROJECTOR = "multi_modal_projector"
    TEXT_EMBEDDINGS = "text_embeddings"


@register_in_tasks_manager("llava_next_video", *["image-text-to-text"], library_name="transformers")
class LlavaNextVideoOpenVINOConfig(LlavaOpenVINOConfig):
    MAX_TRANSFORMERS_VERSION = "4.57.6"
    SUPPORTED_BEHAVIORS = [model_type.value for model_type in LlavaNextVideoConfigBehavior]

    def with_behavior(
        self,
        behavior: Union[str, LlavaNextVideoConfigBehavior],
    ):
        """
        Creates a config for different behaviour.

        Args:
            behavior ([`ConfigBehavior`]):
                The behavior to use for the new instance.
        """
        if isinstance(behavior, str) and not isinstance(behavior, LlavaNextVideoConfigBehavior):
            behavior = LlavaNextVideoConfigBehavior(behavior)

        if behavior == LlavaNextVideoConfigBehavior.MULTI_MODAL_PROJECTOR:
            export_config = LLavaMultimodalProjectorOpenVINOConfig(
                self._orig_config.vision_config,
                task="feature-extraction",
                int_dtype=self.int_dtype,
                float_dtype=self.float_dtype,
            )
            return export_config

        if behavior == LlavaNextVideoConfigBehavior.VISION_RESAMPLER:
            export_config = LLavaMultimodalProjectorOpenVINOConfig(
                self._orig_config.vision_config,
                task="feature-extraction",
                int_dtype=self.int_dtype,
                float_dtype=self.float_dtype,
            )
            return export_config

        return super().with_behavior(behavior)

    def get_model_for_behavior(self, model, behavior: Union[str, LlavaNextVideoConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, LlavaNextVideoConfigBehavior):
            behavior = LlavaNextVideoConfigBehavior(behavior)

        if behavior == LlavaNextVideoConfigBehavior.MULTI_MODAL_PROJECTOR:
            return (
                model.multi_modal_projector
                if hasattr(model, "multi_modal_projector")
                else model.model.multi_modal_projector
            )

        if behavior == LlavaNextVideoConfigBehavior.VISION_RESAMPLER:
            return model.vision_resampler if hasattr(model, "vision_resampler") else model.model.vision_resampler

        return super().get_model_for_behavior(model, behavior)

    def patch_model_for_export(self, model: PreTrainedModel, model_kwargs: Optional[Dict[str, Any]] = None):
        model_kwargs = model_kwargs or {}
        if self._behavior != LlavaNextVideoConfigBehavior.VISION_EMBEDDINGS:
            return super().patch_model_for_export(model, model_kwargs)
        return LlavaNextVideoImageEmbeddingModelPatcher(self, model, model_kwargs)


class Mistral3ConfigBehavior(str, enum.Enum):
    LANGUAGE = "language"
    # VISION_EMBEDDINGS extracts visual features and applies projector.norm().
    # Combined with the cycle block
    # (https://github.com/huggingface/transformers/blob/v5.2.0/src/transformers/models/mistral3/modeling_mistral3.py#L76-L94)
    # and MULTI_MODAL_PROJECTOR, this is equivalent to get_image_features
    # (https://github.com/huggingface/transformers/blob/v5.2.0/src/transformers/models/mistral3/modeling_mistral3.py#L223-L248).
    VISION_EMBEDDINGS = "vision_embeddings"
    TEXT_EMBEDDINGS = "text_embeddings"
    MULTI_MODAL_PROJECTOR = "multi_modal_projector"


class Mistral3MultiModalProjectorOpenVINOConfig(OpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyMistral3MultiModalProjectorInputGenerator,)
    NORMALIZED_CONFIG_CLASS = NormalizedVisionConfig
    _MODEL_PATCHER = Mistral3MultiModalProjectorPatcher

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {"image_features": {0: "num_patches"}}

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {"hidden_states": {0: "num_patches"}}


@register_in_tasks_manager("mistral3", *["image-text-to-text"], library_name="transformers")
class Mistral3OpenVINOConfig(BaseVLMOpenVINOConfig):
    MIN_TRANSFORMERS_VERSION = "4.50.0"
    SUPPORTED_BEHAVIORS = [model_type.value for model_type in Mistral3ConfigBehavior]

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: Mistral3ConfigBehavior = Mistral3ConfigBehavior.VISION_EMBEDDINGS,
        preprocessors: Optional[List[Any]] = None,
        **kwargs,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            behavior=behavior,
            preprocessors=preprocessors,
        )
        self._orig_config = config
        if self._behavior == Mistral3ConfigBehavior.VISION_EMBEDDINGS and hasattr(config, "vision_config"):
            self._config = config.vision_config
            self._normalized_config = self.NORMALIZED_CONFIG_CLASS(self._config)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior != Mistral3ConfigBehavior.VISION_EMBEDDINGS:
            return {}
        return {"pixel_values": {0: "batch_size", 2: "height", 3: "width"}}

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior != Mistral3ConfigBehavior.VISION_EMBEDDINGS:
            return {}
        return {"last_hidden_state": {0: "batch_size"}}

    def with_behavior(
        self,
        behavior: Union[str, Mistral3ConfigBehavior],
    ):
        if isinstance(behavior, str) and not isinstance(behavior, Mistral3ConfigBehavior):
            behavior = Mistral3ConfigBehavior(behavior)

        if behavior == Mistral3ConfigBehavior.MULTI_MODAL_PROJECTOR:
            return Mistral3MultiModalProjectorOpenVINOConfig(
                self._orig_config.vision_config,
                task="feature-extraction",
                int_dtype=self.int_dtype,
                float_dtype=self.float_dtype,
            )

        return super().with_behavior(behavior)

    def get_model_for_behavior(self, model, behavior: Union[str, Mistral3ConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, Mistral3ConfigBehavior):
            behavior = Mistral3ConfigBehavior(behavior)

        if behavior == Mistral3ConfigBehavior.MULTI_MODAL_PROJECTOR:
            return (
                model.multi_modal_projector
                if hasattr(model, "multi_modal_projector")
                else model.model.multi_modal_projector
            )

        return super().get_model_for_behavior(model, behavior)

    def patch_model_for_export(self, model: PreTrainedModel, model_kwargs: Optional[Dict[str, Any]] = None):
        model_kwargs = model_kwargs or {}

        if self._behavior != Mistral3ConfigBehavior.VISION_EMBEDDINGS:
            return super().patch_model_for_export(model, model_kwargs)

        return Mistral3ImageEmbeddingModelPatcher(self, model, model_kwargs)

    def generate_dummy_inputs(self, framework: str = "pt", **kwargs) -> Dict:
        if self._behavior == Mistral3ConfigBehavior.VISION_EMBEDDINGS and self._config.model_type == "pixtral":
            kwargs["batch_size"] = 1
        return super().generate_dummy_inputs(framework, **kwargs)


@register_in_tasks_manager(
    "maira2", *["image-text-to-text", "text-generation", "text-generation-with-past"], library_name="transformers"
)
class MairaOpenVINOConfig(LlavaOpenVINOConfig):
    SUPPORTS_PAST = True

    def patch_model_for_export(self, model: PreTrainedModel, model_kwargs: Optional[Dict[str, Any]] = None):
        model_kwargs = model_kwargs or {}
        if self._behavior != VLMConfigBehavior.VISION_EMBEDDINGS:
            return super().patch_model_for_export(model, model_kwargs)
        return MairaImageEmbeddingModelPatcher(self, model, model_kwargs)

    def get_model_for_behavior(self, model, behavior: Union[str, VLMConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, VLMConfigBehavior):
            behavior = VLMConfigBehavior(behavior)

        if behavior == VLMConfigBehavior.TEXT_EMBEDDINGS:
            text_embedding = model.language_model.get_input_embeddings()
            text_embedding.config = model.language_model.config
            return text_embedding

        if behavior == VLMConfigBehavior.LANGUAGE:
            return model.language_model

        return super().get_model_for_behavior(model, behavior)


@register_in_tasks_manager("internvl_chat", *["image-text-to-text"], library_name="transformers")
class InternVLChatOpenVINOConfig(BaseVLMOpenVINOConfig):
    MIN_TRANSFORMERS_VERSION = "4.53.3"
    MAX_TRANSFORMERS_VERSION = "4.53.3"

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: VLMConfigBehavior = VLMConfigBehavior.VISION_EMBEDDINGS,
        preprocessors: Optional[List[Any]] = None,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            preprocessors=preprocessors,
        )
        self._behavior = behavior
        self._orig_config = config
        if self._behavior == VLMConfigBehavior.VISION_EMBEDDINGS and hasattr(config, "vision_config"):
            self._config = config.vision_config
            self._normalized_config = self.NORMALIZED_CONFIG_CLASS(self._config)

    def with_behavior(
        self,
        behavior: Union[str, VLMConfigBehavior],
    ):
        """
        Creates a config for different behaviour.

        Args:
            behavior ([`ConfigBehavior`]):
                The behavior to use for the new instance.
        """
        if isinstance(behavior, str) and not isinstance(behavior, VLMConfigBehavior):
            behavior = VLMConfigBehavior(behavior)

        if behavior == VLMConfigBehavior.TEXT_EMBEDDINGS:
            model_type = self._orig_config.llm_config.model_type
            return get_vlm_text_embeddings_config(
                model_type,
                self._orig_config.llm_config,
                self.int_dtype,
                self.float_dtype,
                min_transformers_version=self.MIN_TRANSFORMERS_VERSION,
            )

        if behavior == VLMConfigBehavior.LANGUAGE:
            model_type = self._orig_config.llm_config.model_type
            return get_vlm_text_generation_config(
                model_type,
                self._orig_config.llm_config,
                self.int_dtype,
                self.float_dtype,
                InternVL2ChatLangModelPatcher,
                min_transformers_version=self.MIN_TRANSFORMERS_VERSION,
            )

        if behavior == VLMConfigBehavior.VISION_EMBEDDINGS:
            return self.__class__(
                self._orig_config,
                task=self.task,
                int_dtype=self.int_dtype,
                float_dtype=self.float_dtype,
                behavior=behavior,
                preprocessors=self._preprocessors,
            )

    @staticmethod
    def get_model_for_behavior(model, behavior: Union[str, VLMConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, VLMConfigBehavior):
            behavior = VLMConfigBehavior(behavior)

        if behavior == VLMConfigBehavior.LANGUAGE:
            return _get_model_attribute(model, "language_model")

        if behavior == VLMConfigBehavior.VISION_EMBEDDINGS:
            return model

        if behavior == VLMConfigBehavior.TEXT_EMBEDDINGS:
            text_embedding = _get_model_attribute(model, "language_model").get_input_embeddings()
            text_embedding.config = _get_model_attribute(model, "language_model").config
            return text_embedding

    def patch_model_for_export(self, model: PreTrainedModel, model_kwargs: Optional[Dict[str, Any]] = None):
        model_kwargs = model_kwargs or {}
        if self._behavior != VLMConfigBehavior.VISION_EMBEDDINGS:
            return super().patch_model_for_export(model, model_kwargs)
        return InternVLChatImageEmbeddingModelPatcher(self, model, model_kwargs)


@register_in_tasks_manager(
    "muse_glimmer_text",
    *["text-generation", "text-generation-with-past"],
    library_name="transformers",
)
class MuseGlimmerTextOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    """Text-generation export config for the MuseGlimmer language model.

    MuseGlimmer is grouped-query (few KV heads) with an explicit ``head_dim`` that
    is not ``hidden_size // num_attention_heads``, so the Mistral-style GQA
    past-key-value generator (which honours ``num_key_value_heads`` and
    ``head_dim``) is used. Registered under the nested ``muse_glimmer_text``
    sub-config model type.
    """

    DEFAULT_ONNX_OPSET = 14
    MIN_TRANSFORMERS_VERSION = "5.15.0"
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, MistralDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = MistralDummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = MuseGlimmerLanguageModelPatcher


@register_in_tasks_manager(
    "muse_glimmer_assistant",
    *["text-generation", "text-generation-with-past"],
    library_name="transformers",
)
class MuseGlimmerAssistantOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    """Export config for the MuseGlimmer DFlash drafter (``Muse-Glimmer-30B-assistant``).

    Follows the I/O of the Qwen3 DFlash draft export: every per-token input covers the new rows
    [context; block]. ``hidden_states`` (the target's hidden states at ``target_layer_ids``, concatenated
    on the last axis) is read in the context rows and ``inputs_embeds`` (the target's raw token
    embeddings) in the block rows, as ``token_type_ids`` (0 context, 1 block) tells. The model emits
    ``last_hidden_state`` for every row. Neither the embedding table nor the lm_head is part of the
    export - the drafter borrows the target's.

    Unlike the Qwen3 drafters this is a native transformers architecture, so it runs the native modules;
    only the forward is restructured for export (see ``MuseGlimmerAssistantDFlashForCausalLM``).
    """

    MIN_TRANSFORMERS_VERSION = "5.15.0"
    DUMMY_INPUT_GENERATOR_CLASSES = (
        DummyTextInputGenerator,
        Eagle3VLMDummyGenerator,
        Eagle3DummyGenerator,
        MistralDummyPastKeyValuesGenerator,
    )
    DUMMY_PKV_GENERATOR_CLASS = MistralDummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = OVDecoderModelPatcher
    # Tells `convert.py` to stamp the DFlash RT-info block onto the exported graph.
    dflash = True

    def __init__(self, config: PretrainedConfig, *args, **kwargs):
        # The drafter has neither an embedding table nor an lm_head, so its config carries
        # no `vocab_size`. `DummyTextInputGenerator` requires one at construction even
        # though `input_ids` is dropped from the exported inputs, so supply a value that
        # is guaranteed to cover the drafter's own mask token.
        if getattr(config, "vocab_size", None) is None:
            config.vocab_size = int(getattr(config, "mask_token_id", 0)) + 1
        super().__init__(config, *args, **kwargs)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        common_inputs = super().inputs
        common_inputs.pop("input_ids", None)
        for name in ("inputs_embeds", "hidden_states", "position_ids", "token_type_ids"):
            common_inputs[name] = {0: "batch_size", 1: "sequence_length"}
        if self.use_past_in_inputs:
            mask_length = "past_sequence_length + sequence_length"
        else:
            mask_length = "sequence_length"
        common_inputs["attention_mask"] = {0: "batch_size", 1: mask_length}
        return common_inputs

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        common_outputs = super().outputs
        common_outputs.pop("logits", None)
        return {
            "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
            **common_outputs,
        }


@register_in_tasks_manager("muse_glimmer", *["image-text-to-text"], library_name="transformers")
class MuseGlimmerOpenVINOConfig(BaseVLMOpenVINOConfig):
    """Multi-part OpenVINO export config for the native MuseGlimmer VLM.

    Splits the model into three IR files: a raw token-embedding table, a raw projected
    vision stack (vision tower -> adapter -> projection), and a language model that
    normalizes their merged ``inputs_embeds``. MuseGlimmer has a nested config
    (``text_config`` / ``vision_config``); only its raw text embeddings and flattened
    vision inputs require custom behavior.
    """

    DUMMY_INPUT_GENERATOR_CLASSES = (DummyMuseGlimmerVisionInputGenerator,)
    NORMALIZED_CONFIG_CLASS = NormalizedVisionConfig
    MIN_TRANSFORMERS_VERSION = "5.15.0"
    # TODO: transformers 5.16+ changed the MuseGlimmer vision RoPE and attention shapes that the vision-embeddings
    # patcher replicates; port the patcher, then drop this cap
    MAX_TRANSFORMERS_VERSION = "5.15.1"

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: VLMConfigBehavior = VLMConfigBehavior.VISION_EMBEDDINGS,
        preprocessors: Optional[List[Any]] = None,
        **kwargs,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            behavior=behavior,
            preprocessors=preprocessors,
        )
        self._orig_config = config
        if self._behavior == VLMConfigBehavior.VISION_EMBEDDINGS and hasattr(config, "vision_config"):
            self._config = config.vision_config
            self._normalized_config = self.NORMALIZED_CONFIG_CLASS(self._config)

    def with_behavior(
        self,
        behavior: Union[str, VLMConfigBehavior],
    ):
        if isinstance(behavior, str) and not isinstance(behavior, VLMConfigBehavior):
            behavior = VLMConfigBehavior(behavior)

        export_config = super().with_behavior(behavior)
        if behavior == VLMConfigBehavior.TEXT_EMBEDDINGS:
            export_config._MODEL_PATCHER = MuseGlimmerTextEmbeddingsModelPatcher
            export_config.MIN_TRANSFORMERS_VERSION = self.MIN_TRANSFORMERS_VERSION
        return export_config

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior != VLMConfigBehavior.VISION_EMBEDDINGS:
            return {}
        # Native vision stack consumes flattened patches [num_patches, patch_dim]
        # plus image_grid_thw. Every tensor the native forward derives from the
        # grid (bilinear position gathers, window/full attention masks, rotary
        # position ids and the pixel-shuffle permutation) is recomputed inside the
        # exported graph with traceable tensor arithmetic, so the graph stays
        # resolution-agnostic without any extra grid-derived inputs.
        return {
            "pixel_values": {0: "num_patches"},
            "image_grid_thw": {0: "num_images"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior != VLMConfigBehavior.VISION_EMBEDDINGS:
            return {}
        return {"last_hidden_state": {0: "num_out_tokens"}}

    def patch_model_for_export(self, model: PreTrainedModel, model_kwargs: Optional[Dict[str, Any]] = None):
        model_kwargs = model_kwargs or {}
        if self._behavior != VLMConfigBehavior.VISION_EMBEDDINGS:
            return super().patch_model_for_export(model, model_kwargs)
        return MuseGlimmerVisionEmbeddingsModelPatcher(self, model, model_kwargs)


@register_in_tasks_manager(
    "llava-qwen2", *["image-text-to-text", "text-generation", "text-generation-with-past"], library_name="transformers"
)
class LlavaQwen2OpenVINOConfig(BaseVLMOpenVINOConfig):
    SUPPORTS_PAST = True
    MIN_TRANSFORMERS_VERSION = "4.51.0"
    MAX_TRANSFORMERS_VERSION = "4.53.3"

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: VLMConfigBehavior = VLMConfigBehavior.VISION_EMBEDDINGS,
        preprocessors: Optional[List[Any]] = None,
        use_past: bool = False,
    ):
        self._behavior = behavior
        self._orig_config = config
        if self._behavior == VLMConfigBehavior.VISION_EMBEDDINGS:
            config = AutoConfig.from_pretrained(config.mm_vision_tower, trust_remote_code=True)
            if hasattr(config, "vision_config"):
                config = config.vision_config
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            preprocessors=preprocessors,
        )

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        if not self._behavior == VLMConfigBehavior.VISION_EMBEDDINGS:
            return {}
        return {"pixel_values": {0: "batch_size", 2: "height", 3: "width"}}

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        if not self._behavior == VLMConfigBehavior.VISION_EMBEDDINGS:
            return {}
        return {"last_hidden_state": {0: "batch_size"}}

    @staticmethod
    def get_model_for_behavior(model, behavior: Union[str, VLMConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, VLMConfigBehavior):
            behavior = VLMConfigBehavior(behavior)

        if behavior == VLMConfigBehavior.LANGUAGE:
            model.forward = super(type(model), model).forward
            return model

        if behavior == VLMConfigBehavior.VISION_EMBEDDINGS:
            return model

        if behavior == VLMConfigBehavior.TEXT_EMBEDDINGS:
            text_embedding = model.model.embed_tokens
            text_embedding.config = model.model.config
            return text_embedding

    def with_behavior(
        self,
        behavior: Union[str, VLMConfigBehavior],
    ):
        """
        Creates a config for different behaviour.
        Args:
            behavior ([`ConfigBehavior`]):
                The behavior to use for the new instance.
        """
        if isinstance(behavior, str) and not isinstance(behavior, VLMConfigBehavior):
            behavior = VLMConfigBehavior(behavior)

        if behavior == VLMConfigBehavior.TEXT_EMBEDDINGS:
            model_type = self._orig_config.model_type.replace("llava-", "")
            return get_vlm_text_embeddings_config(
                model_type,
                self._orig_config,
                self.int_dtype,
                self.float_dtype,
                min_transformers_version=self.MIN_TRANSFORMERS_VERSION,
                max_transformers_version=self.MAX_TRANSFORMERS_VERSION,
            )

        if behavior == VLMConfigBehavior.LANGUAGE:
            model_type = self._orig_config.model_type.replace("llava-", "")
            return get_vlm_text_generation_config(
                model_type,
                self._orig_config,
                self.int_dtype,
                self.float_dtype,
                min_transformers_version=self.MIN_TRANSFORMERS_VERSION,
                max_transformers_version=self.MAX_TRANSFORMERS_VERSION,
            )

        if behavior == VLMConfigBehavior.VISION_EMBEDDINGS:
            return self.__class__(
                self._orig_config,
                task=self.task,
                int_dtype=self.int_dtype,
                float_dtype=self.float_dtype,
                behavior=behavior,
                preprocessors=self._preprocessors,
            )

    def patch_model_for_export(self, model: PreTrainedModel, model_kwargs: Optional[Dict[str, Any]] = None):
        model_kwargs = model_kwargs or {}
        if self._behavior != VLMConfigBehavior.VISION_EMBEDDINGS:
            return super().patch_model_for_export(model, model_kwargs)
        return LlavaQwen2ImageEmbeddingsModelPatcher(self, model, model_kwargs)

    def rename_ambiguous_inputs(self, inputs):
        if self._behavior == VLMConfigBehavior.VISION_EMBEDDINGS:
            model_inputs = {}
            model_inputs["images"] = inputs["pixel_values"]
            return model_inputs
        return super().rename_ambiguous_inputs(inputs)


@register_in_tasks_manager("unet", *["semantic-segmentation"], library_name="diffusers")
@register_in_tasks_manager("unet-2d-condition", *["semantic-segmentation"], library_name="diffusers")
class UNetOpenVINOConfig(VisionOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedConfig.with_args(
        image_size="sample_size",
        num_channels="in_channels",
        hidden_size="cross_attention_dim",
        vocab_size="norm_num_groups",
        allow_new=True,
    )
    DUMMY_INPUT_GENERATOR_CLASSES = (
        DummyUnetVisionInputGenerator,
        DummyUnetTimestepInputGenerator,
        DummyUnetEncoderInputGenerator,
    )

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        common_inputs = {
            "sample": {0: "batch_size", 2: "height", 3: "width"},
            "timestep": {0: "batch_size"},
            "encoder_hidden_states": {0: "batch_size", 1: "sequence_length"},
        }

        # TODO : add addition_embed_type == text_image, image and image_embeds
        if getattr(self._normalized_config, "addition_embed_type", None) == "text_time":
            common_inputs["text_embeds"] = {0: "batch_size"}
            common_inputs["time_ids"] = {0: "batch_size"}

        if getattr(self._normalized_config, "time_cond_proj_dim", None) is not None:
            common_inputs["timestep_cond"] = {0: "batch_size"}

        if hasattr(self._normalized_config.config, "model_max_length"):
            common_inputs["encoder_hidden_states"] = {0: "batch_size"}

        return common_inputs

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "out_sample": {0: "batch_size", 2: "height", 3: "width"},
        }

    @property
    def torch_to_ov_output_map(self) -> Dict[str, str]:
        return {
            "sample": "out_sample",
        }

    def generate_dummy_inputs(self, framework: str = "pt", **kwargs):
        dummy_inputs = super().generate_dummy_inputs(framework=framework, **kwargs)
        # The seq2seq generators hand back a `(tensor, None, None)` tuple, so only the first element
        # is the encoder hidden states. Generators that already return a plain
        # `[batch, sequence, embed_dim]` tensor must be left alone -- indexing one would silently
        # strip the batch axis and export a rank-2 input.
        if isinstance(dummy_inputs["encoder_hidden_states"], (tuple, list)):
            dummy_inputs["encoder_hidden_states"] = dummy_inputs["encoder_hidden_states"][0]

        if getattr(self._normalized_config, "addition_embed_type", None) == "text_time":
            dummy_inputs["added_cond_kwargs"] = {
                "text_embeds": dummy_inputs.pop("text_embeds"),
                "time_ids": dummy_inputs.pop("time_ids"),
            }

        return dummy_inputs

    def ordered_inputs(self, model) -> Dict[str, Dict[int, str]]:
        inputs = super().ordered_inputs(model=model)
        # to fix mismatch between model forward signature and expected inputs
        # a dictionary of additional embeddings `added_cond_kwargs` is expected depending on config.addition_embed_type
        if getattr(self._normalized_config, "addition_embed_type", None) == "text_time":
            inputs["text_embeds"] = self.inputs["text_embeds"]
            inputs["time_ids"] = self.inputs["time_ids"]

        return inputs


@register_in_tasks_manager("sd3-transformer", *["semantic-segmentation"], library_name="diffusers")
@register_in_tasks_manager("sd3-transformer-2d", *["semantic-segmentation"], library_name="diffusers")
class SD3TransformerOpenVINOConfig(UNetOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (
        (DummyTransformerTimestpsInputGenerator,)
        + UNetOpenVINOConfig.DUMMY_INPUT_GENERATOR_CLASSES
        + (PooledProjectionsDummyInputGenerator,)
    )
    NORMALIZED_CONFIG_CLASS = NormalizedConfig.with_args(
        image_size="sample_size",
        num_channels="in_channels",
        hidden_size="joint_attention_dim",
        vocab_size="attention_head_dim",
        allow_new=True,
    )

    @property
    def inputs(self):
        common_inputs = super().inputs
        common_inputs["pooled_projections"] = {0: "batch_size"}
        return common_inputs

    def rename_ambiguous_inputs(self, inputs):
        #  The input name in the model signature is `x, hence the export input name is updated.
        hidden_states = inputs.pop("sample", None)
        if hidden_states is not None:
            inputs["hidden_states"] = hidden_states
        return inputs


@register_in_tasks_manager("t5-encoder-model", *["feature-extraction"], library_name="diffusers")
@register_in_tasks_manager("t5-encoder", *["feature-extraction"], library_name="diffusers")
class T5EncoderOpenVINOConfig(CLIPTextOpenVINOConfig):
    pass


@register_in_tasks_manager("gemma2-text-encoder", *["feature-extraction"], library_name="diffusers")
class Gemma2TextEncoderOpenVINOConfig(CLIPTextOpenVINOConfig):
    _MODEL_PATCHER = SanaTextEncoderModelPatcher

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
        }


@register_in_tasks_manager("qwen3-text-encoder", *["feature-extraction"], library_name="diffusers")
class Qwen3TextEncoderOpenVINOConfig(CLIPTextOpenVINOConfig):
    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        common_outputs = {"last_hidden_state": {0: "batch_size", 1: "sequence_length"}}

        num_layers = getattr(self._normalized_config, "num_layers", None)
        if num_layers is None:
            num_layers = getattr(self._normalized_config, "num_hidden_layers", 0)

        for i in range(int(num_layers) + 1):
            common_outputs[f"hidden_states.{i}"] = {0: "batch_size", 1: "sequence_length"}

        return common_outputs

    @property
    def values_override(self) -> Optional[Dict[str, Any]]:
        values = super().values_override or {}
        values.update({"output_hidden_states": True, "return_dict": True, "use_cache": False})
        return values


@register_in_tasks_manager("ltx2-text-encoder", *["feature-extraction"], library_name="diffusers")
class LTX2TextEncoderOpenVINOConfig(CLIPTextOpenVINOConfig):
    """
    LTX-2's use of the Gemma-3 text encoder, for both 2.0 and 2.3.

    The single `prompt_embeds` output is the per-layer hidden states packed and norm-fixed in the
    graph by `LTX2TextEncoderPatcher`. LTX-2.0 used to export one output per layer and pack them on
    the host; that contract loses the text tower's final norm on transformers >= 5, leaving the last
    of the 49 stacked slots at |max| 6.6e5 instead of 1.6e2 and corrupting the whole text
    conditioning. IRs already published with the per-layer layout still load, see
    `_OVLTX2Base._get_gemma_prompt_embeds`.
    """

    NORMALIZED_CONFIG_CLASS = NormalizedConfig.with_args(
        allow_new=True,
        vocab_size="text_config.vocab_size",
        sequence_length="text_config.max_position_embeddings",
        num_layers="text_config.num_hidden_layers",
    )
    _MODEL_PATCHER = LTX2TextEncoderPatcher

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        # The patcher returns the hidden states already stacked and flattened into the connectors'
        # `text_encoder_hidden_states` layout, so there is a single output and the layer count does
        # not appear here. The last dimension is `(num_layers + 1) * hidden_size`, left dynamic
        # because the export declares no static shape for it.
        return {"prompt_embeds": {0: "batch_size", 1: "sequence_length"}}

    @property
    def values_override(self) -> Optional[Dict[str, Any]]:
        # The packed output is built out of the per-layer hidden states, which only exist if the
        # model is asked for them, same as `Qwen3TextEncoderOpenVINOConfig`.
        values = super().values_override or {}
        values.update({"output_hidden_states": True, "return_dict": True, "use_cache": False})
        return values


@register_in_tasks_manager("sana-transformer", *["semantic-segmentation"], library_name="diffusers")
class SanaTransformerOpenVINOConfig(UNetOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedConfig.with_args(
        image_size="sample_size",
        num_channels="in_channels",
        hidden_size="caption_channels",
        vocab_size="attention_head_dim",
        allow_new=True,
    )
    DUMMY_INPUT_GENERATOR_CLASSES = (
        DummySanaTransformerVisionInputGenerator,
        DummySanaSeq2SeqDecoderTextWithEncMaskInputGenerator,
        DummySanaTimestepInputGenerator,
    )

    @property
    def inputs(self):
        common_inputs = super().inputs
        common_inputs["encoder_attention_mask"] = {0: "batch_size", 1: "sequence_length"}
        if getattr(self._normalized_config.config, "guidance_embeds", False):
            common_inputs["guidance"] = {0: "batch_size"}
        return common_inputs

    def rename_ambiguous_inputs(self, inputs):
        #  The input name in the model signature is `x, hence the export input name is updated.
        hidden_states = inputs.pop("sample", None)
        if hidden_states is not None:
            inputs["hidden_states"] = hidden_states
        return inputs


@register_in_tasks_manager("vae-encoder", *["semantic-segmentation"], library_name="diffusers")
class VaeEncoderOpenVINOConfig(VisionOpenVINOConfig):
    ATOL_FOR_VALIDATION = 3e-4  # TODO: this only happens in test_export.py
    NORMALIZED_CONFIG_CLASS = NormalizedConfig.with_args(
        num_channels="in_channels", image_size="sample_size", allow_new=True
    )

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "sample": {0: "batch_size", 2: "sample_height", 3: "sample_width"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        down_sampling_factor = 2 ** (len(self._normalized_config.down_block_types) - 1)

        return {
            "latent_parameters": {
                0: "batch_size",
                2: f"sample_height / {down_sampling_factor}",
                3: f"sample_width / {down_sampling_factor}",
            },
        }


@register_in_tasks_manager("vae-decoder", *["semantic-segmentation"], library_name="diffusers")
class VaeDecoderOpenVINOConfig(VisionOpenVINOConfig):
    ATOL_FOR_VALIDATION = 3e-4  # TODO: this only happens in test_export.py
    NORMALIZED_CONFIG_CLASS = NormalizedConfig.with_args(num_channels="latent_channels", allow_new=True)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "latent_sample": {0: "batch_size", 2: "latent_height", 3: "latent_width"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        up_sampling_factor = 2 ** (len(self._normalized_config.up_block_types) - 1)

        return {
            "sample": {
                0: "batch_size",
                2: f"latent_height * {up_sampling_factor}",
                3: f"latent_width * {up_sampling_factor}",
            },
        }


@register_in_tasks_manager("dcae-encoder", *["semantic-segmentation"], library_name="diffusers")
class DcaeEncoderOpenVINOConfig(VisionOpenVINOConfig):
    ATOL_FOR_VALIDATION = 3e-4  # TODO: this only happens in test_export.py
    NORMALIZED_CONFIG_CLASS = NormalizedConfig.with_args(
        num_channels="in_channels", image_size="sample_size", allow_new=True
    )

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "sample": {0: "batch_size", 2: "height", 3: "width"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "latent_sample": {0: "batch_size", 2: "height_latent", 3: "width_latent"},
        }


@register_in_tasks_manager("dcae-decoder", *["semantic-segmentation"], library_name="diffusers")
class DcaeDecoderOpenVINOConfig(VisionOpenVINOConfig):
    ATOL_FOR_VALIDATION = 3e-4  # TODO: this only happens in test_export.py
    NORMALIZED_CONFIG_CLASS = NormalizedConfig.with_args(num_channels="latent_channels", allow_new=True)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "latent_sample": {0: "batch_size", 2: "height_latent", 3: "width_latent"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "sample": {0: "batch_size", 2: "height", 3: "width"},
        }


@register_in_tasks_manager("flux-transformer", *["semantic-segmentation"], library_name="diffusers")
@register_in_tasks_manager("flux-transformer-2d", *["semantic-segmentation"], library_name="diffusers")
class FluxTransformerOpenVINOConfig(SD3TransformerOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (
        DummyTransformerTimestpsInputGenerator,
        DummyFluxTransformerInputGenerator,
        DummyFluxTextInputGenerator,
        PooledProjectionsDummyInputGenerator,
    )
    _MODEL_PATCHER = FluxTransformerModelPatcher

    @property
    def inputs(self):
        self.is_flux2 = self._config.get("_class_name", "") == "Flux2Transformer2DModel"

        common_inputs = super().inputs
        common_inputs.pop("sample", None)

        config = self._normalized_config.config
        pooled_projection_dim = config.get("pooled_projection_dim", None)

        # FLUX.2 (klein): replaced CLIP+T5 with a single Qwen3 encoder
        # Qwen3 produces sequence embeddings but no pooled embedding
        if pooled_projection_dim is None:
            common_inputs.pop("pooled_projections", None)

        common_inputs["hidden_states"] = {0: "batch_size", 1: "packed_height_width"}
        common_inputs["txt_ids"] = (
            {0: "batch_size", 1: "sequence_length"}
            if is_diffusers_version("<", "0.31.0") or self.is_flux2
            else {0: "sequence_length"}
        )
        common_inputs["img_ids"] = (
            {0: "batch_size", 1: "packed_height_width"}
            if is_diffusers_version("<", "0.31.0") or self.is_flux2
            else {0: "packed_height_width"}
        )
        if getattr(self._normalized_config, "guidance_embeds", False):
            common_inputs["guidance"] = {0: "batch_size"}
        return common_inputs


@register_in_tasks_manager("ltx-vae-encoder", *["semantic-segmentation"], library_name="diffusers")
class LTXVaeEncoderOpenVINOConfig(VisionOpenVINOConfig):
    ATOL_FOR_VALIDATION = 3e-4  # TODO: this only happens in test_export.py
    NORMALIZED_CONFIG_CLASS = NormalizedConfig.with_args(
        num_channels="in_channels", image_size="sample_size", allow_new=True
    )
    DUMMY_INPUT_GENERATOR_CLASSES = (LTXVaeEncoderDummyInputGenerator,)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "sample": {0: "batch_size", 2: "num_frames", 3: "height", 4: "width"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "latent_parameters": {0: "batch_size", 2: "num_frames", 3: "height_latent", 4: "width_latent"},
        }


@register_in_tasks_manager("ltx-vae-decoder", *["semantic-segmentation"], library_name="diffusers")
class LTXVaeDecoderOpenVINOConfig(VisionOpenVINOConfig):
    ATOL_FOR_VALIDATION = 3e-4  # TODO: this only happens in test_export.py
    NORMALIZED_CONFIG_CLASS = NormalizedConfig.with_args(num_channels="latent_channels", allow_new=True)
    DUMMY_INPUT_GENERATOR_CLASSES = (LTXVaeDecoderDummyInputGenerator,)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        base_input = {
            "latent_sample": {0: "batch_size", 2: "num_frames", 3: "latent_height", 4: "latent_width"},
        }
        if self._normalized_config.config.timestep_conditioning:
            # Diffusers conditions each decoded sample independently and slices `timestep` with the latent batch.
            base_input["timestep"] = {0: "batch_size"}
        return base_input

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "sample": {0: "batch_size", 2: "num_frames", 3: "height", 4: "width"},
        }


@register_in_tasks_manager("ltx-video-transformer", *["semantic-segmentation"], library_name="diffusers")
class LTXVideoTransformerOpenVINOConfig(SanaTransformerOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (
        LTXTransformerDummyInputGenerator,
        DummySanaSeq2SeqDecoderTextWithEncMaskInputGenerator,
    )

    @property
    def inputs(self):
        return {
            "hidden_states": {0: "batch_size", 1: "video_sequence_length"},
            "encoder_hidden_states": {0: "batch_size", 1: "sequence_length"},
            "encoder_attention_mask": {0: "batch_size", 1: "sequence_length"},
            "width": {},
            "height": {},
            "num_frames": {},
            "timestep": {0: "batch_size", 1: "video_sequence_length"},
            "rope_interpolation_scale": {},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "out_sample": {0: "batch_size", 1: "video_sequence_length"},
        }


@register_in_tasks_manager("qwenimage-transformer", *["semantic-segmentation"], library_name="diffusers")
class QwenImageTransformerOpenVINOConfig(UNetOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedConfig.with_args(
        image_size="sample_size",
        num_channels="in_channels",
        hidden_size="joint_attention_dim",
        vocab_size="attention_head_dim",
        allow_new=True,
    )
    DUMMY_INPUT_GENERATOR_CLASSES = (
        DummyTransformerTimestpsInputGenerator,
        DummyQwenImageTransformerVisionInputGenerator,
        DummyQwenImageTextInputGenerator,
        DummyQwenImageResolutionInputGenerator,
    )
    _MODEL_PATCHER = QwenImageTransformerModelPatcher

    def generate_dummy_inputs(self, framework: str = "pt", **kwargs):
        # bypass UNetOnnxConfig.generate_dummy_inputs which unwraps `encoder_hidden_states[0]`
        # (QwenImage's text dummy generator already returns a plain 3D tensor)
        return OpenVINOConfig.generate_dummy_inputs(self, framework=framework, **kwargs)

    @property
    def inputs(self):
        common_inputs = {
            "hidden_states": {0: "batch_size", 1: "packed_height_width", 2: "in_channels"},
            "encoder_hidden_states": {0: "batch_size", 1: "sequence_length", 2: "joint_attention_dim"},
            "encoder_hidden_states_mask": {0: "batch_size", 1: "sequence_length"},
            "timestep": {0: "batch_size"},
            "height": {},
            "width": {},
        }
        if getattr(self._normalized_config.config, "guidance_embeds", False):
            common_inputs["guidance"] = {0: "batch_size"}
        return common_inputs

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "out_hidden_states": {0: "batch_size", 1: "packed_height_width"},
        }


@register_in_tasks_manager("qwenimage-text-encoder", *["feature-extraction"], library_name="diffusers")
class QwenImageTextEncoderOpenVINOConfig(CLIPTextOpenVINOConfig):
    _MODEL_PATCHER = QwenImageTextEncoderModelPatcher
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator,)
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
        }


@register_in_tasks_manager("qwenimage-vae-encoder", *["semantic-segmentation"], library_name="diffusers")
class QwenImageVaeEncoderOpenVINOConfig(VisionOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedConfig.with_args(num_channels="input_channels", allow_new=True)
    DUMMY_INPUT_GENERATOR_CLASSES = (LTXVaeDummyInputGenerator,)
    _MODEL_PATCHER = QwenImageVaeModelPatcher

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "sample": {0: "batch_size", 2: "num_frames", 3: "height", 4: "width"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "latent_parameters": {0: "batch_size", 2: "num_frames", 3: "height_latent", 4: "width_latent"},
        }


@register_in_tasks_manager("ltx2-vae-encoder", *["semantic-segmentation"], library_name="diffusers")
class LTX2VaeEncoderOpenVINOConfig(VaeEncoderOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (LTX2VaeDummyInputGenerator,)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "sample": {0: "batch_size", 2: "num_frames", 3: "height", 4: "width"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "latent_parameters": {0: "batch_size", 2: "num_frames", 3: "height_latent", 4: "width_latent"},
        }


@register_in_tasks_manager("qwenimage-vae-decoder", *["semantic-segmentation"], library_name="diffusers")
class QwenImageVaeDecoderOpenVINOConfig(VisionOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedConfig.with_args(num_channels="z_dim", allow_new=True)
    DUMMY_INPUT_GENERATOR_CLASSES = (LTXVaeDummyInputGenerator,)
    _MODEL_PATCHER = QwenImageVaeModelPatcher

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "latent_sample": {0: "batch_size", 2: "num_frames", 3: "latent_height", 4: "latent_width"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "sample": {0: "batch_size", 2: "num_frames", 3: "height", 4: "width"},
        }


@register_in_tasks_manager("qwenimage21-transformer", *["semantic-segmentation"], library_name="diffusers")
class QwenImage21TransformerOpenVINOConfig(UNetOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedConfig.with_args(
        image_size="sample_size",
        num_channels="in_channels",
        hidden_size="context_in_dim",
        vocab_size="attention_head_dim",
        allow_new=True,
    )
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyQwenImage21TransformerInputGenerator,)
    _MODEL_PATCHER = QwenImage21TransformerModelPatcher
    # The `past_key_values` inputs and `present` outputs are a decoder KV cache: the stateful export turns them into state.
    STATEFUL_KV_CACHE = True

    def generate_dummy_inputs(self, framework: str = "pt", **kwargs):
        # The per-layer `past_key_values.{i}.key/value` inputs are traced from one nested `past_key_values` argument.
        dummy_input_generator = self._create_dummy_input_generator_classes(**kwargs)[0]
        input_names = [name for name in self.inputs if not name.startswith("past_key_values.")] + ["past_key_values"]
        return {
            name: dummy_input_generator.generate(
                name, framework=framework, int_dtype=self.int_dtype, float_dtype=self.float_dtype
            )
            for name in input_names
        }

    @property
    def inputs(self):
        inputs = {
            "hidden_states": {0: "batch_size", 1: "packed_height_width", 2: "in_channels"},
            "encoder_hidden_states": {0: "batch_size", 1: "text_sequence_length", 2: "context_in_dim"},
            "timestep": {0: "batch_size"},
            "cos": {1: "joint_sequence_length"},
            "sin": {1: "joint_sequence_length"},
            "gather_idx": {0: "joint_sequence_length"},
            "attn_mask": {0: "batch_size", 2: "joint_sequence_length", 3: "key_sequence_length"},
            "modulation_mask": {0: "joint_sequence_length"},
        }
        for i in range(self._config.num_layers):
            inputs[f"past_key_values.{i}.key"] = {0: "batch_size", 2: "past_sequence_length"}
            inputs[f"past_key_values.{i}.value"] = {0: "batch_size", 2: "past_sequence_length"}
        return inputs

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        outputs = {
            "out_hidden_states": {0: "batch_size", 1: "joint_sequence_length"},
        }
        for i in range(self._config.num_layers):
            outputs[f"present.{i}.key"] = {0: "batch_size", 2: "present_sequence_length"}
            outputs[f"present.{i}.value"] = {0: "batch_size", 2: "present_sequence_length"}
        return outputs


@register_in_tasks_manager("qwenimage21-text-encoder", *["feature-extraction"], library_name="diffusers")
class QwenImage21TextEncoderOpenVINOConfig(CLIPTextOpenVINOConfig):
    # QwenImage2.1 uses a Qwen3-VL model run text-only for the prompt embeddings. Only the language model
    # (`text_encoder.model.language_model`, a `Qwen3VLTextModel`) is exported. The patcher drops the final
    # norm (the pipeline reads the pre-norm hidden state), forces SDPA and installs the vmap-free mask so the
    # traced attention fuses and stays numerically consistent under OpenVINO.
    _MODEL_PATCHER = QwenImage21TextEncoderModelPatcher
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator,)
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
        }


@register_in_tasks_manager("qwenimage21-vision-encoder", *["feature-extraction"], library_name="diffusers")
class QwenImage21VisionEncoderOpenVINOConfig(OpenVINOConfig):
    # Qwen3-VL vision tower for QwenImage2.1 image-to-image. The traceable graph consumes host-precomputed
    # grid-derived tensors (bilinear position-embedding gather indices/weights and rotary cos/sin) and the
    # flattened patch pixels. It returns the merged image embeddings plus one DeepStack feature per
    # DeepStack layer. The patcher swaps the eager cu_seqlens attention for a single fusable SDPA.
    NORMALIZED_CONFIG_CLASS = NormalizedConfig
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyQwenImage21VisionInputGenerator,)
    _MODEL_PATCHER = QwenImage21VisionModelPatcher

    def generate_dummy_inputs(self, framework: str = "pt", **kwargs):
        return OpenVINOConfig.generate_dummy_inputs(self, framework=framework, **kwargs)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "pixel_values": {0: "sequence_length"},
            "bilinear_indices": {1: "sequence_length"},
            "bilinear_weights": {1: "sequence_length"},
            "cos": {0: "sequence_length"},
            "sin": {0: "sequence_length"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        n_deep = len(self._normalized_config.config.deepstack_visual_indexes)
        outputs = {"image_embeds": {0: "merged_sequence_length"}}
        for i in range(n_deep):
            outputs[f"deepstack_{i}"] = {0: "merged_sequence_length"}
        return outputs


@register_in_tasks_manager("qwenimage21-text-encoder-i2i", *["feature-extraction"], library_name="diffusers")
class QwenImage21I2ITextEncoderOpenVINOConfig(OpenVINOConfig):
    # Qwen3-VL language model for QwenImage2.1 image-to-image. Unlike the t2i text encoder (input_ids only)
    # this graph takes host-precomputed `inputs_embeds` (vision embeds already scattered), 3D M-RoPE
    # `position_ids`, and the DeepStack visual features as a dense additive tensor. The passed config is the
    # top-level Qwen3-VL config (it carries both `text_config` and `vision_config`).
    NORMALIZED_CONFIG_CLASS = NormalizedConfig
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyQwenImage21I2ITextInputGenerator,)
    _MODEL_PATCHER = QwenImage21I2ITextEncoderModelPatcher

    def generate_dummy_inputs(self, framework: str = "pt", **kwargs):
        return OpenVINOConfig.generate_dummy_inputs(self, framework=framework, **kwargs)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "image_embeds": {0: "num_image_tokens"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "position_ids": {1: "batch_size", 2: "sequence_length"},
            "deepstack_dense": {1: "batch_size", 2: "sequence_length"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
        }


@register_in_tasks_manager("qwenimage21-vae-encoder", *["semantic-segmentation"], library_name="diffusers")
class QwenImage21VaeEncoderOpenVINOConfig(VisionOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedConfig.with_args(num_channels="in_channels", allow_new=True)
    DUMMY_INPUT_GENERATOR_CLASSES = (QwenImage21VaeDummyInputGenerator,)
    _MODEL_PATCHER = QwenImage21VaeModelPatcher

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "sample": {0: "batch_size", 2: "num_frames", 3: "height", 4: "width"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "latent_parameters": {0: "batch_size", 2: "num_frames", 3: "height_latent", 4: "width_latent"},
        }


@register_in_tasks_manager("qwenimage21-vae-decoder", *["semantic-segmentation"], library_name="diffusers")
class QwenImage21VaeDecoderOpenVINOConfig(VisionOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedConfig.with_args(num_channels="z_dim", allow_new=True)
    DUMMY_INPUT_GENERATOR_CLASSES = (QwenImage21VaeDummyInputGenerator,)
    _MODEL_PATCHER = QwenImage21VaeModelPatcher

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "latent_sample": {0: "batch_size", 2: "num_frames", 3: "latent_height", 4: "latent_width"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "sample": {0: "batch_size", 2: "num_frames", 3: "height", 4: "width"},
        }


@register_in_tasks_manager("ltx2-vae-decoder", *["semantic-segmentation"], library_name="diffusers")
class LTX2VaeDecoderOpenVINOConfig(VaeDecoderOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (LTX2VaeDummyInputGenerator,)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "latent_sample": {0: "batch_size", 2: "num_frames", 3: "latent_height", 4: "latent_width"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "sample": {0: "batch_size", 2: "num_frames", 3: "height", 4: "width"},
        }


@register_in_tasks_manager("ltx2-connectors", *["semantic-segmentation"], library_name="diffusers")
class LTX2ConnectorsOpenVINOConfig(VaeEncoderOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (LTX2ConnectorsDummyInputGenerator,)
    _MODEL_PATCHER = LTX2ConnectorsPatcher

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        inputs = {
            "text_encoder_hidden_states": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
        }
        # As in the transformer, RoPE enters as precomputed (cos, sin), one pair per connector: the angles
        # reach ~1.6e4 rad, which an f16 inference precision cannot resolve in the graph. The "split" layout
        # is (batch, heads, tokens, dim), the "interleaved" one (batch, tokens, dim).
        seq_axis = 2 if getattr(self._normalized_config.config, "rope_type", "interleaved") == "split" else 1
        for connector in ("video_connector", "audio_connector"):
            for name in (f"{connector}_rotary_cos", f"{connector}_rotary_sin"):
                inputs[name] = {0: "batch_size", seq_axis: "sequence_length"}
        return inputs

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "video_text_embedding": {0: "batch_size", 1: "connector_sequence_length"},
            "audio_text_embedding": {0: "batch_size", 1: "connector_sequence_length"},
            "connector_attention_mask": {0: "batch_size", 1: "connector_sequence_length"},
        }


@register_in_tasks_manager("ltx2-duration-head", *["semantic-segmentation"], library_name="diffusers")
class LTX2DurationHeadOpenVINOConfig(VaeEncoderOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (LTX2DurationHeadDummyInputGenerator,)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        # Both connector streams, in the order `LTX2DurationHead.forward` declares them. The head
        # accepts either one alone, but the pipeline always has both, and an IR cannot make an input
        # optional.
        return {
            "video_tokens": {0: "batch_size", 1: "video_sequence_length"},
            "audio_tokens": {0: "batch_size", 1: "audio_sequence_length"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        # Seconds, not frames: the `.exp()` off the log-duration regression is inside the graph, and
        # the grid snapping that turns seconds into a frame count is pure Python on the caller's side.
        return {"duration": {0: "batch_size"}}


@register_in_tasks_manager("ltx2-video-transformer", *["semantic-segmentation"], library_name="diffusers")
class LTX2VideoTransformerOpenVINOConfig(SanaTransformerOpenVINOConfig):
    _MODEL_PATCHER = LTX2TransformerPatcher
    NORMALIZED_CONFIG_CLASS = NormalizedConfig.with_args(
        image_size="sample_size",
        num_channels="in_channels",
        hidden_size="caption_channels",
        vocab_size="attention_head_dim",
        allow_new=True,
    )
    # `generate_dummy_inputs` keeps the FIRST generator that claims a given input name, so
    # LTX2TransformerDummyInputGenerator must stay ahead of the generic ones: it is the only one
    # that knows the per-modality text embedding widths (LTX-2.3) vs the shared
    # `caption_channels` width (LTX-2.0). It covers every input except `timestep`.
    DUMMY_INPUT_GENERATOR_CLASSES = (
        LTX2TransformerDummyInputGenerator,
        DummySanaTimestepInputGenerator,
    )

    @property
    def inputs(self):
        # `cross_modality_gate` and `stg_perturbation_mask` carry the guidance modes the pipeline
        # otherwise selects with Python flags (`isolate_modalities`, `spatio_temporal_guidance_blocks`),
        # which a static graph cannot branch on. STG only exists for checkpoints with perturbable
        # blocks, so its mask is exported only then. The gate is exported only for LTX-2.3, to keep
        # LTX-2.0's published IRs unchanged -- 2.0 can isolate modalities too, it just cannot here.
        inputs = {
            "hidden_states": {0: "batch_size", 1: "video_sequence_length"},
            "audio_hidden_states": {0: "batch_size", 1: "audio_sequence_length"},
            "encoder_hidden_states": {0: "batch_size", 1: "sequence_length"},
            "audio_encoder_hidden_states": {0: "batch_size", 1: "sequence_length"},
            "encoder_attention_mask": {0: "batch_size", 1: "sequence_length"},
            "audio_encoder_attention_mask": {0: "batch_size", 1: "sequence_length"},
            "timestep": {0: "batch_size", 1: "video_sequence_length"},
            "audio_timestep": {0: "batch_size"},
        }
        # RoPE enters as precomputed cos/sin rather than coordinates; see `LTX2_ROPE_INPUTS`. The
        # "split" layout is (batch, heads, tokens, dim), the "interleaved" one (batch, tokens, dim).
        config = self._normalized_config.config
        seq_axis = 2 if getattr(config, "rope_type", "interleaved") == "split" else 1
        for module_name, names in LTX2_ROPE_INPUTS.items():
            seq_name = (
                "video_sequence_length" if module_name in ("rope", "cross_attn_rope") else "audio_sequence_length"
            )
            for name in names:
                inputs[name] = {0: "batch_size", seq_axis: seq_name}
        if has_ltx2_extended_guidance_inputs(config):
            inputs["cross_modality_gate"] = {}
        if getattr(config, "perturbed_attn", False):
            inputs["stg_perturbation_mask"] = {}
        return inputs

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "out_sample": {0: "batch_size", 1: "video_sequence_length"},
            "audio_out_sample": {0: "batch_size", 1: "audio_sequence_length"},
        }


@register_in_tasks_manager("ltx2-audio-vae-decoder", *["semantic-segmentation"], library_name="diffusers")
class LTX2AudioVaeDecoderOpenVINOConfig(VaeDecoderOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (LTX2AudioVaeDecoderDummyInputGenerator,)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "latent_sample": {0: "batch_size", 2: "num_frames", 3: "latent_mel_bins"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "sample": {0: "batch_size", 2: "num_frames", 3: "mel_bins"},
        }


@register_in_tasks_manager("ltx2-vocoder", *["semantic-segmentation"], library_name="diffusers")
class LTX2VocoderOpenVINOConfig(VaeDecoderOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (LTX2VocoderDummyInputGenerator,)
    _MODEL_PATCHER = LTX2VocoderPatcher

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "hidden_states": {0: "batch_size", 2: "num_frames", 3: "mel_bins"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "sample": {0: "batch_size", 2: "audio_length"},
        }


class MiniCPMVConfigBehavior(str, enum.Enum):
    RESAMPLER = "resampler"
    LANGUAGE = "language"
    VISION_EMBEDDINGS = "vision_embeddings"
    TEXT_EMBEDDINGS = "text_embeddings"


@register_in_tasks_manager("minicpmv", *["image-text-to-text"], library_name="transformers")
class MiniCPMVOpenVINOConfig(BaseVLMOpenVINOConfig):
    MAX_TRANSFORMERS_VERSION = "4.57.6"
    SUPPORTED_BEHAVIORS = [model_type.value for model_type in MiniCPMVConfigBehavior]
    NORMALIZED_CONFIG_CLASS = NormalizedVisionConfig
    DUMMY_INPUT_GENERATOR_CLASSES = ()

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: MiniCPMVConfigBehavior = MiniCPMVConfigBehavior.VISION_EMBEDDINGS,
        preprocessors: Optional[List[Any]] = None,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            preprocessors=preprocessors,
        )
        self._behavior = behavior
        self._orig_config = config
        if self._behavior == MiniCPMVConfigBehavior.VISION_EMBEDDINGS and hasattr(config, "vision_config"):
            self._config = config.vision_config
            self.DUMMY_INPUT_GENERATOR_CLASSES = (DummyMiniCPMVImageInputGenerator,)
        if self._behavior == MiniCPMVConfigBehavior.RESAMPLER:
            self.DUMMY_INPUT_GENERATOR_CLASSES = (DummyMiniCPMVResampleInputGenerator,)
        self._normalized_config = self.NORMALIZED_CONFIG_CLASS(self._config)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior == MiniCPMVConfigBehavior.VISION_EMBEDDINGS:
            return {
                "pixel_values": {0: "batch_size", 2: "height", 3: "width"},
                "patch_attention_mask": {0: "batch_size", 1: "num_patches", 2: "patch_size"},
                "position_ids": {0: "batch_size", 1: "patch_size"},
            }
        if self._behavior == MiniCPMVConfigBehavior.RESAMPLER:
            return {
                "image_feature": {0: "batch_size", 1: "patch_height", 2: "patch_width"},
                "pos_embed": {0: "patch_size", 1: "batch_size", 2: "num_patches"},
                "key_padding_mask": {0: "batch_size", 1: "patch_size"},
            }
        return {}

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior == MiniCPMVConfigBehavior.VISION_EMBEDDINGS:
            return {"last_hidden_state": {0: "batch_size", 1: "patch_height", 2: "patch_width"}}
        if self._behavior == MiniCPMVConfigBehavior.RESAMPLER:
            return {"last_hidden_state": {0: "batch_size"}}

        return {}

    def with_behavior(
        self,
        behavior: Union[str, MiniCPMVConfigBehavior],
    ):
        """
        Creates a config for different behaviour.
        Args:
            behavior ([`ConfigBehavior`]):
                The behavior to use for the new instance.
        """
        if isinstance(behavior, str) and not isinstance(behavior, MiniCPMVConfigBehavior):
            behavior = MiniCPMVConfigBehavior(behavior)

        if behavior == MiniCPMVConfigBehavior.TEXT_EMBEDDINGS:
            return get_vlm_text_embeddings_config(
                "qwen2",
                self._orig_config,
                self.int_dtype,
                self.float_dtype,
                min_transformers_version=self.MIN_TRANSFORMERS_VERSION,
                max_transformers_version=self.MAX_TRANSFORMERS_VERSION,
            )

        if behavior == MiniCPMVConfigBehavior.LANGUAGE:
            return get_vlm_text_generation_config(
                "qwen2",
                self._orig_config,
                self.int_dtype,
                self.float_dtype,
                min_transformers_version=self.MIN_TRANSFORMERS_VERSION,
                max_transformers_version=self.MAX_TRANSFORMERS_VERSION,
            )

        if behavior == MiniCPMVConfigBehavior.VISION_EMBEDDINGS:
            return self.__class__(
                self._orig_config,
                task=self.task,
                int_dtype=self.int_dtype,
                float_dtype=self.float_dtype,
                behavior=behavior,
                preprocessors=self._preprocessors,
            )

        if behavior == MiniCPMVConfigBehavior.RESAMPLER:
            return self.__class__(
                self._orig_config,
                task=self.task,
                int_dtype=self.int_dtype,
                float_dtype=self.float_dtype,
                behavior=behavior,
                preprocessors=self._preprocessors,
            )

    @staticmethod
    def get_model_for_behavior(model, behavior: Union[str, MiniCPMVConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, MiniCPMVConfigBehavior):
            behavior = MiniCPMVConfigBehavior(behavior)

        if behavior == MiniCPMVConfigBehavior.LANGUAGE:
            return model.llm

        if behavior == MiniCPMVConfigBehavior.VISION_EMBEDDINGS:
            return model.vpm

        if behavior == MiniCPMVConfigBehavior.TEXT_EMBEDDINGS:
            text_embedding = model.get_input_embeddings()
            text_embedding.config = model.llm.config
            return text_embedding
        if behavior == MiniCPMVConfigBehavior.RESAMPLER:
            model.resampler.config = model.vpm.config
            return model.resampler

    def patch_model_for_export(self, model: PreTrainedModel, model_kwargs: Optional[Dict[str, Any]] = None):
        model_kwargs = model_kwargs or {}
        if self._behavior == MiniCPMVConfigBehavior.VISION_EMBEDDINGS:
            return MiniCPMVImageEmbeddingsModelPatcher(self, model, model_kwargs)

        if self._behavior == MiniCPMVConfigBehavior.RESAMPLER:
            return MiniCPMVResamplerModelPatcher(self, model, model_kwargs)

        return super().patch_model_for_export(model, model_kwargs)


@register_in_tasks_manager("minicpmo", *["image-text-to-text"], library_name="transformers")
class MiniCPMOOpenVINOConfig(MiniCPMVOpenVINOConfig):
    MIN_TRANSFORMERS_VERSION = "4.51.0"
    MAX_TRANSFORMERS_VERSION = "4.51.3"


class MiniCPMV4_7ConfigBehavior(str, enum.Enum):
    LANGUAGE = "language"
    VISION_EMBEDDINGS = "vision_embeddings"
    TEXT_EMBEDDINGS = "text_embeddings"


@register_in_tasks_manager("minicpmv4_7", *["image-text-to-text"], library_name="transformers")
class MiniCPMV4_7OpenVINOConfig(BaseVLMOpenVINOConfig):
    """
    MiniCPM-V 4.7: a SigLIP-style vision tower with a ViT window-attention merger and an MLP merger, on top of a
    Qwen3.5 (hybrid Gated DeltaNet + full attention) language model with canvas M-RoPE. The language model is either
    dense (`qwen3_5_text`) or MoE (`qwen3_5_moe_text`).

    Uses the native transformers implementation (no remote code). The vision graph encodes one crop at a time, see
    `MiniCPMV4_7VisionEmbeddingsPatcher`.
    """

    MIN_TRANSFORMERS_VERSION = "5.18.0"
    MAX_TRANSFORMERS_VERSION = "5.23.0"
    SUPPORTED_BEHAVIORS = [model_type.value for model_type in MiniCPMV4_7ConfigBehavior]
    NORMALIZED_CONFIG_CLASS = NormalizedVisionConfig
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyMiniCPMV4_7VisionInputGenerator,)

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: MiniCPMV4_7ConfigBehavior = MiniCPMV4_7ConfigBehavior.VISION_EMBEDDINGS,
        preprocessors: Optional[List[Any]] = None,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            preprocessors=preprocessors,
        )
        self._behavior = behavior
        self._orig_config = config
        if self._behavior == MiniCPMV4_7ConfigBehavior.VISION_EMBEDDINGS and hasattr(config, "vision_config"):
            self._config = config.vision_config
            self._normalized_config = self.NORMALIZED_CONFIG_CLASS(self._config)

    @property
    def use_vit_merger(self) -> bool:
        # the "4x" downsample mode skips the ViT window merger, see MiniCPMV4_6Model.get_image_features
        return self._orig_config.downsample_mode != "4x"

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior == MiniCPMV4_7ConfigBehavior.VISION_EMBEDDINGS:
            inputs = {
                "pixel_values": {3: "patches_width"},
                "position_ids": {0: "num_patches"},
            }
            if self.use_vit_merger:
                inputs["window_index"] = {0: "num_patches"}
            inputs["merge_index"] = {0: "num_merged_patches"}
            return inputs
        return {}

    def _create_dummy_input_generator_classes(self, **kwargs):
        return super()._create_dummy_input_generator_classes(use_vit_merger=self.use_vit_merger, **kwargs)

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior == MiniCPMV4_7ConfigBehavior.VISION_EMBEDDINGS:
            return {"last_hidden_state": {0: "num_tokens"}}
        return {}

    def with_behavior(
        self,
        behavior: Union[str, MiniCPMV4_7ConfigBehavior],
    ):
        """
        Creates a config for different behaviour.
        Args:
            behavior ([`ConfigBehavior`]):
                The behavior to use for the new instance.
        """
        if isinstance(behavior, str) and not isinstance(behavior, MiniCPMV4_7ConfigBehavior):
            behavior = MiniCPMV4_7ConfigBehavior(behavior)

        # qwen3_5_text for the dense checkpoints, qwen3_5_moe_text for the MoE ones (e.g. MiniCPM-V-4.7-35B-A3B)
        text_model_type = self._orig_config.text_config.model_type

        if behavior == MiniCPMV4_7ConfigBehavior.TEXT_EMBEDDINGS:
            return get_vlm_text_embeddings_config(
                text_model_type,
                self._orig_config.text_config,
                self.int_dtype,
                self.float_dtype,
                min_transformers_version=self.MIN_TRANSFORMERS_VERSION,
                max_transformers_version=self.MAX_TRANSFORMERS_VERSION,
            )

        if behavior == MiniCPMV4_7ConfigBehavior.LANGUAGE:
            return get_vlm_text_generation_config(
                text_model_type,
                self._orig_config.text_config,
                self.int_dtype,
                self.float_dtype,
                model_patcher=MiniCPMV4_7LanguageModelPatcher,
                dummy_input_generator=DummyMiniCPMV4_7LMInputGenerator,
                inputs_update={"position_ids": {1: "batch_size", 2: "sequence_length"}},
                min_transformers_version=self.MIN_TRANSFORMERS_VERSION,
                max_transformers_version=self.MAX_TRANSFORMERS_VERSION,
            )

        if behavior == MiniCPMV4_7ConfigBehavior.VISION_EMBEDDINGS:
            return self.__class__(
                self._orig_config,
                task=self.task,
                int_dtype=self.int_dtype,
                float_dtype=self.float_dtype,
                behavior=behavior,
                preprocessors=self._preprocessors,
            )

    @staticmethod
    def get_model_for_behavior(model, behavior: Union[str, MiniCPMV4_7ConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, MiniCPMV4_7ConfigBehavior):
            behavior = MiniCPMV4_7ConfigBehavior(behavior)

        if behavior == MiniCPMV4_7ConfigBehavior.LANGUAGE:
            return model

        if behavior == MiniCPMV4_7ConfigBehavior.VISION_EMBEDDINGS:
            return MiniCPMV4_7VisionEmbeddingsModule(model)

        if behavior == MiniCPMV4_7ConfigBehavior.TEXT_EMBEDDINGS:
            text_embedding = model.model.language_model.embed_tokens
            text_embedding.config = model.config.text_config
            return text_embedding

    def patch_model_for_export(self, model: PreTrainedModel, model_kwargs: Optional[Dict[str, Any]] = None):
        model_kwargs = model_kwargs or {}
        if self._behavior == MiniCPMV4_7ConfigBehavior.VISION_EMBEDDINGS:
            return MiniCPMV4_7VisionEmbeddingsPatcher(self, model, model_kwargs)
        return super().patch_model_for_export(model, model_kwargs)


@register_in_tasks_manager("minicpm_ocr", *["image-text-to-text"], library_name="transformers")
class MiniCPMOcrOpenVINOConfig(MiniCPMV4_7OpenVINOConfig):
    """
    MiniCPM-OCR keeps the MiniCPM-V 4.6 architecture: the vision tower, ViT window merger and MLP merger of MiniCPM-V
    4.7 on top of a dense Qwen3.5 language model with plain 1D RoPE instead of canvas M-RoPE. The graphs are the
    MiniCPM-V 4.7 ones; the checkpoints use the "4x" downsample mode, which leaves the ViT window merger out.
    """

    MIN_TRANSFORMERS_VERSION = "5.21.0"


@register_in_tasks_manager("minicpmv4_6", *["image-text-to-text"], library_name="transformers")
class MiniCPMV4_6OpenVINOConfig(BaseVLMOpenVINOConfig):
    MIN_TRANSFORMERS_VERSION = "5.15.0"
    NORMALIZED_CONFIG_CLASS = NormalizedVisionConfig
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyMiniCPMV4_6VisionInputGenerator,)

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: VLMConfigBehavior = VLMConfigBehavior.VISION_EMBEDDINGS,
        preprocessors: Optional[List[Any]] = None,
        **kwargs,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            behavior=behavior,
            preprocessors=preprocessors,
        )
        self._orig_config = config
        if self._behavior == VLMConfigBehavior.VISION_EMBEDDINGS and hasattr(config, "vision_config"):
            # keep the full model config so the dummy generator can access both
            # the nested ``vision_config`` and the top-level ``merge_kernel_size``
            self._config = config
            self._normalized_config = self.NORMALIZED_CONFIG_CLASS(config)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior == VLMConfigBehavior.VISION_EMBEDDINGS:
            return {
                "pixel_values": {3: "packed_width"},
                "position_ids": {1: "num_patches"},
                "window_index": {0: "num_patches"},
                "merge_index": {0: "num_window_tokens"},
            }
        return {}

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior == VLMConfigBehavior.VISION_EMBEDDINGS:
            return {"last_hidden_state": {0: "num_tokens"}}
        return {}

    def patch_model_for_export(self, model: PreTrainedModel, model_kwargs: Optional[Dict[str, Any]] = None):
        model_kwargs = model_kwargs or {}
        if self._behavior == VLMConfigBehavior.VISION_EMBEDDINGS:
            return MiniCPMV4_6VisionEmbeddingsModelPatcher(self, model, model_kwargs)
        return super().patch_model_for_export(model, model_kwargs)


class Phi3VisionConfigBehavior(str, enum.Enum):
    LANGUAGE = "language"
    VISION_PROJECTION = "vision_projection"
    VISION_EMBEDDINGS = "vision_embeddings"
    TEXT_EMBEDDINGS = "text_embeddings"


@register_in_tasks_manager("phi3_v", *["image-text-to-text"], library_name="transformers")
class Phi3VisionOpenVINOConfig(BaseVLMOpenVINOConfig):
    SUPPORTED_BEHAVIORS = [model_type.value for model_type in Phi3VisionConfigBehavior]
    NORMALIZED_CONFIG_CLASS = NormalizedVisionConfig
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyVisionInputGenerator,)
    MIN_TRANSFORMERS_VERSION = "4.51.0"
    MAX_TRANSFORMERS_VERSION = "4.53.3"

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: Phi3VisionConfigBehavior = Phi3VisionConfigBehavior.VISION_EMBEDDINGS,
        preprocessors: Optional[List[Any]] = None,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            preprocessors=preprocessors,
        )
        self._behavior = behavior
        self._orig_config = config
        if self._behavior == Phi3VisionConfigBehavior.VISION_EMBEDDINGS and hasattr(config, "img_processor"):
            self._config = AutoConfig.from_pretrained(
                config.img_processor["model_name"], trust_remote_code=True
            ).vision_config
            self._normalized_config = self.NORMALIZED_CONFIG_CLASS(self._config)
            self.DUMMY_INPUT_GENERATOR_CLASSES = (DummyVisionInputGenerator,)
        if self._behavior == Phi3VisionConfigBehavior.VISION_PROJECTION and hasattr(config, "img_processor"):
            self._config = config
            self._normalized_config = self.NORMALIZED_CONFIG_CLASS(self._config)
            self.DUMMY_INPUT_GENERATOR_CLASSES = (DummyPhi3VisionProjectionInputGenerator,)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior == Phi3VisionConfigBehavior.VISION_EMBEDDINGS:
            return {"pixel_values": {0: "batch_size", 2: "height", 3: "width"}}
        if self._behavior == Phi3VisionConfigBehavior.VISION_PROJECTION:
            return {"input": {0: "batch_size", 1: "img_feat_size"}}

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior in [Phi3VisionConfigBehavior.VISION_EMBEDDINGS, Phi3VisionConfigBehavior.VISION_PROJECTION]:
            return {"last_hidden_state": {0: "batch_size", 1: "height_width_projection"}}
        return {}

    def with_behavior(
        self,
        behavior: Union[str, Phi3VisionConfigBehavior],
    ):
        """
        Creates a config for different behaviour.
        Args:
            behavior ([`ConfigBehavior`]):
                The behavior to use for the new instance.
        """
        if isinstance(behavior, str) and not isinstance(behavior, Phi3VisionConfigBehavior):
            behavior = Phi3VisionConfigBehavior(behavior)

        if behavior == Phi3VisionConfigBehavior.TEXT_EMBEDDINGS:
            return get_vlm_text_embeddings_config(
                "phi3",
                self._orig_config,
                self.int_dtype,
                self.float_dtype,
                min_transformers_version=self.MIN_TRANSFORMERS_VERSION,
                max_transformers_version=self.MAX_TRANSFORMERS_VERSION,
            )

        if behavior == Phi3VisionConfigBehavior.LANGUAGE:
            return get_vlm_text_generation_config(
                "phi3",
                self._orig_config,
                self.int_dtype,
                self.float_dtype,
                min_transformers_version=self.MIN_TRANSFORMERS_VERSION,
                max_transformers_version=self.MAX_TRANSFORMERS_VERSION,
            )

        if behavior == Phi3VisionConfigBehavior.VISION_EMBEDDINGS:
            return self.__class__(
                self._orig_config,
                task=self.task,
                int_dtype=self.int_dtype,
                float_dtype=self.float_dtype,
                behavior=behavior,
                preprocessors=self._preprocessors,
            )
        if behavior == Phi3VisionConfigBehavior.VISION_PROJECTION:
            return self.__class__(
                self._orig_config,
                task=self.task,
                int_dtype=self.int_dtype,
                float_dtype=self.float_dtype,
                behavior=behavior,
                preprocessors=self._preprocessors,
            )

    @staticmethod
    def get_model_for_behavior(model, behavior: Union[str, Phi3VisionConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, Phi3VisionConfigBehavior):
            behavior = Phi3VisionConfigBehavior(behavior)

        if behavior == Phi3VisionConfigBehavior.LANGUAGE:
            return model

        if behavior == Phi3VisionConfigBehavior.VISION_EMBEDDINGS:
            vision_embeddings = model.model.vision_embed_tokens
            vision_embeddings.config = model.config
            return vision_embeddings

        if behavior == Phi3VisionConfigBehavior.VISION_PROJECTION:
            projection = model.model.vision_embed_tokens.img_projection
            projection.config = model.config
            return projection

        if behavior == Phi3VisionConfigBehavior.TEXT_EMBEDDINGS:
            text_embedding = model.model.embed_tokens
            text_embedding.config = model.config
            return text_embedding

    def patch_model_for_export(self, model: PreTrainedModel, model_kwargs: Optional[Dict[str, Any]] = None):
        model_kwargs = model_kwargs or {}
        if self._behavior == Phi3VisionConfigBehavior.VISION_EMBEDDINGS:
            return Phi3VisionImageEmbeddingsPatcher(self, model, model_kwargs)
        return super().patch_model_for_export(model, model_kwargs)


class Phi4MMConfigBehavior(str, enum.Enum):
    AUDIO_EMBEDDINGS = "audio_embeddings"
    AUDIO_ENCODER = "audio_encoder"
    AUDIO_FORWARD_EMBEDDINGS = "audio_forward_embeddings"
    AUDIO_VISION_PROJECTION = "audio_vision_projection"
    AUDIO_SPEECH_PROJECTION = "audio_speech_projection"
    LANGUAGE = "language"
    TEXT_EMBEDDINGS = "text_embeddings"
    VISION_PROJECTION = "vision_projection"
    VISION_EMBEDDINGS = "vision_embeddings"


@register_in_tasks_manager(
    "phi4mm", *["image-text-to-text", "automatic-speech-recognition"], library_name="transformers"
)
@register_in_tasks_manager(
    "phi4_multimodal", *["image-text-to-text", "automatic-speech-recognition"], library_name="transformers"
)
class Phi4MMOpenVINOConfig(BaseVLMOpenVINOConfig):
    SUPPORTED_BEHAVIORS = [model_type.value for model_type in Phi4MMConfigBehavior]
    NORMALIZED_CONFIG_CLASS = NormalizedVisionConfig
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyVisionInputGenerator,)
    MIN_TRANSFORMERS_VERSION = "4.51.0"
    MAX_TRANSFORMERS_VERSION = "4.53.3"

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: Phi4MMConfigBehavior = Phi4MMConfigBehavior.VISION_EMBEDDINGS,
        preprocessors: Optional[List[Any]] = None,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            preprocessors=preprocessors,
        )
        self._behavior = behavior
        self._orig_config = config

        if self._behavior == Phi4MMConfigBehavior.VISION_EMBEDDINGS:
            if hasattr(self._config, "vision_config"):
                self._config = self._config.vision_config
                self._normalized_config = self.NORMALIZED_CONFIG_CLASS(self._config)
            else:
                self._config.image_size = self._config.embd_layer.get("image_embd_layer", {}).get("crop_size", 448)
            self.DUMMY_INPUT_GENERATOR_CLASSES = (DummyVisionInputGenerator, DummyVisionPositionIdsPhi4InputGenerator)
        if self._behavior == Phi4MMConfigBehavior.VISION_PROJECTION:
            self._normalized_config = self.NORMALIZED_CONFIG_CLASS(self._config)
            self.DUMMY_INPUT_GENERATOR_CLASSES = (DummyPhi3VisionProjectionInputGenerator,)
        if self._behavior in (
            Phi4MMConfigBehavior.AUDIO_EMBEDDINGS,
            Phi4MMConfigBehavior.AUDIO_FORWARD_EMBEDDINGS,
            Phi4MMConfigBehavior.AUDIO_ENCODER,
            Phi4MMConfigBehavior.AUDIO_SPEECH_PROJECTION,
            Phi4MMConfigBehavior.AUDIO_VISION_PROJECTION,
        ):
            self.DUMMY_INPUT_GENERATOR_CLASSES = (DummyAudioPhi4MMInputGenerator,)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior == Phi4MMConfigBehavior.VISION_EMBEDDINGS:
            return {
                "pixel_values": {0: "batch_size", 2: "height", 3: "width"},
                "patch_attention_mask": {0: "batch_size", 1: "patch_height", 2: "patch_width"},
                "patch_position_ids": {0: "batch_size", 1: "patch_size"},
            }
        if self._behavior == Phi4MMConfigBehavior.VISION_PROJECTION:
            return {"input": {0: "batch_size", 1: "img_feat_size"}}

        if self._behavior in [Phi4MMConfigBehavior.AUDIO_EMBEDDINGS, Phi4MMConfigBehavior.AUDIO_FORWARD_EMBEDDINGS]:
            return {"audio_input": {0: "batch_size", 1: "audio_length"}}

        if self._behavior == Phi4MMConfigBehavior.AUDIO_ENCODER:
            return {
                "audio_feature": {0: "batch_size", 1: "audio_length"},
                "audio_mask": {0: "batch_size", 1: "audio_length", 2: "audio_length"},
            }

        if self._behavior in [
            Phi4MMConfigBehavior.AUDIO_SPEECH_PROJECTION,
            Phi4MMConfigBehavior.AUDIO_VISION_PROJECTION,
        ]:
            return {"audio_feature": {0: "batch_size", 1: "audio_length"}}
        return {}

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior in [
            Phi4MMConfigBehavior.VISION_EMBEDDINGS,
            Phi4MMConfigBehavior.VISION_PROJECTION,
            Phi4MMConfigBehavior.AUDIO_EMBEDDINGS,
            Phi4MMConfigBehavior.AUDIO_FORWARD_EMBEDDINGS,
            Phi4MMConfigBehavior.AUDIO_ENCODER,
            Phi4MMConfigBehavior.AUDIO_SPEECH_PROJECTION,
            Phi4MMConfigBehavior.AUDIO_VISION_PROJECTION,
        ]:
            return {"last_hidden_state": {0: "batch_size", 1: "projection_size"}}
        return {}

    def with_behavior(
        self,
        behavior: Union[str, Phi4MMConfigBehavior],
    ):
        """
        Creates a config for different behaviour.
        Args:
            behavior ([`ConfigBehavior`]):
                The behavior to use for the new instance.
        """
        if isinstance(behavior, str) and not isinstance(behavior, Phi4MMConfigBehavior):
            behavior = Phi4MMConfigBehavior(behavior)

        if behavior == Phi4MMConfigBehavior.TEXT_EMBEDDINGS:
            return get_vlm_text_embeddings_config(
                "phi3",
                self._orig_config,
                self.int_dtype,
                self.float_dtype,
                min_transformers_version=self.MIN_TRANSFORMERS_VERSION,
                max_transformers_version=self.MAX_TRANSFORMERS_VERSION,
            )

        if behavior == Phi4MMConfigBehavior.LANGUAGE:
            return get_vlm_text_generation_config(
                "phi3",
                self._orig_config,
                self.int_dtype,
                self.float_dtype,
                model_patcher=Phi4MMLanguageModelPatcher,
                min_transformers_version=self.MIN_TRANSFORMERS_VERSION,
                max_transformers_version=self.MAX_TRANSFORMERS_VERSION,
            )

        return self.__class__(
            self._orig_config,
            task=self.task,
            int_dtype=self.int_dtype,
            float_dtype=self.float_dtype,
            behavior=behavior,
            preprocessors=self._preprocessors,
        )

    @staticmethod
    def get_model_for_behavior(model, behavior: Union[str, Phi4MMConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, Phi4MMConfigBehavior):
            behavior = Phi4MMConfigBehavior(behavior)

        if behavior == Phi4MMConfigBehavior.LANGUAGE:
            return model

        if behavior == Phi4MMConfigBehavior.VISION_EMBEDDINGS:
            vision_embeddings = model.model.embed_tokens_extend.image_embed
            vision_embeddings.config = model.model.embed_tokens_extend.image_embed.img_processor.config
            return model.model.embed_tokens_extend.image_embed

        if behavior == Phi4MMConfigBehavior.VISION_PROJECTION:
            vision_model = model.model.embed_tokens_extend.image_embed
            if hasattr(vision_model, "img_projection"):
                projection = vision_model.img_projection
            else:
                import torch

                projection = torch.nn.Sequential(
                    *[vision_model.img_projection_up, torch.nn.GELU(), vision_model.img_projection_down]
                )
            projection.config = vision_model.img_processor.config
            return projection

        if behavior == Phi4MMConfigBehavior.TEXT_EMBEDDINGS:
            if hasattr(model.model, "_require_grads_hook"):
                model.model.disable_input_require_grads()
            text_embedding = model.model.embed_tokens
            text_embedding.config = model.config
            return text_embedding

        if behavior == Phi4MMConfigBehavior.AUDIO_EMBEDDINGS:
            audio_embeddings = model.model.embed_tokens_extend.audio_embed.encoder.encoder_embedding
            audio_embeddings.config = model.config
            return audio_embeddings

        if behavior == Phi4MMConfigBehavior.AUDIO_ENCODER:
            audio_encoder = model.model.embed_tokens_extend.audio_embed.encoder
            audio_encoder.config = model.config
            return audio_encoder

        if behavior == Phi4MMConfigBehavior.AUDIO_FORWARD_EMBEDDINGS:
            audio_encoder = model.model.embed_tokens_extend.audio_embed.encoder
            audio_encoder.config = model.config
            return audio_encoder

        if behavior == Phi4MMConfigBehavior.AUDIO_SPEECH_PROJECTION:
            if hasattr(model.model.embed_tokens_extend.audio_embed, "audio_projection"):
                audio_projection = model.model.embed_tokens_extend.audio_embed.audio_projection["speech"]
                audio_projection.config = model.config
                return audio_projection
            else:
                import torch

                audio_projection = torch.nn.Sequential(
                    *[
                        model.model.embed_tokens_extend.audio_embed.up_proj_for_speech,
                        torch.nn.GELU(),
                        model.model.embed_tokens_extend.audio_embed.down_proj_for_speech,
                    ]
                )
                audio_projection.config = model.config
                return audio_projection

        if behavior == Phi4MMConfigBehavior.AUDIO_VISION_PROJECTION:
            if hasattr(model.model.embed_tokens_extend.audio_embed, "audio_projection"):
                audio_projection = model.model.embed_tokens_extend.audio_embed.audio_projection["vision"]
                audio_projection.config = model.config
                return audio_projection
            else:
                import torch

                audio_projection = torch.nn.Sequential(
                    *[
                        model.model.embed_tokens_extend.audio_embed.up_proj_for_vision_speech,
                        torch.nn.GELU(),
                        model.model.embed_tokens_extend.audio_embed.down_proj_for_vision_speech,
                    ]
                )
                audio_projection.config = model.config
                return audio_projection

    def patch_model_for_export(self, model: PreTrainedModel, model_kwargs: Optional[Dict[str, Any]] = None):
        model_kwargs = model_kwargs or {}
        if self._behavior == Phi4MMConfigBehavior.VISION_EMBEDDINGS:
            return Phi4MMVisionEmbeddingsPatcher(self, model, model_kwargs)
        if self._behavior == Phi4MMConfigBehavior.AUDIO_FORWARD_EMBEDDINGS:
            return Phi4MMAudioForwardEmbeddingsPatcher(self, model, model_kwargs)
        if self._behavior == Phi4MMConfigBehavior.AUDIO_ENCODER:
            return Phi4MMAudioEncoderPatcher(self, model, model_kwargs)
        return super().patch_model_for_export(model, model_kwargs)

    def rename_ambiguous_inputs(self, inputs):
        if self._behavior == Phi4MMConfigBehavior.AUDIO_EMBEDDINGS:
            input_info = inputs.pop("audio_input")
            inputs["input_" if hasattr(self._normalized_config.config, "audio_processor") else "x"] = input_info
        if self._behavior in [
            Phi4MMConfigBehavior.AUDIO_SPEECH_PROJECTION,
            Phi4MMConfigBehavior.AUDIO_VISION_PROJECTION,
        ]:
            input_info = inputs.pop("audio_feature")
            inputs["input"] = input_info
        return inputs


class QwenVLConfigBehavior(str, enum.Enum):
    LANGUAGE = "language"
    VISION_EMBEDDINGS = "vision_embeddings"
    VISION_EMBEDDINGS_MERGER = "vision_embeddings_merger"
    TEXT_EMBEDDINGS = "text_embeddings"
    VISION_EMBEDDINGS_POS = "vision_embeddings_pos"
    MTP = "mtp"


@register_in_tasks_manager("qwen2_vl", *["image-text-to-text"], library_name="transformers")
class Qwen2VLOpenVINOConfig(BaseVLMOpenVINOConfig):
    # `mtp` is a Qwen3.5-only behavior; exclude it here so it does not leak into qwen2_vl /
    # qwen2_5_vl (which inherit this list) and try to export a non-existent MTP submodel.
    SUPPORTED_BEHAVIORS = [
        model_type.value
        for model_type in QwenVLConfigBehavior
        if model_type.value not in ("vision_embeddings_pos", "mtp")
    ]
    NORMALIZED_CONFIG_CLASS = NormalizedVisionConfig
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyQwen2VLVisionEmbedInputGenerator,)

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: QwenVLConfigBehavior = QwenVLConfigBehavior.VISION_EMBEDDINGS,
        preprocessors: Optional[List[Any]] = None,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            preprocessors=preprocessors,
        )
        self._behavior = behavior
        self._orig_config = config
        if self._behavior == QwenVLConfigBehavior.VISION_EMBEDDINGS and hasattr(config, "vision_config"):
            self._config = config.vision_config
            self._normalized_config = self.NORMALIZED_CONFIG_CLASS(self._config)
            self._normalized_config.use_embed_dim = False
        if self._behavior == QwenVLConfigBehavior.VISION_EMBEDDINGS_MERGER and hasattr(config, "vision_config"):
            self._config = config.vision_config
            self._normalized_config = self.NORMALIZED_CONFIG_CLASS(self._config)
            self._normalized_config.use_embed_dim = True

    @staticmethod
    def get_model_for_behavior(model, behavior: Union[str, QwenVLConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, QwenVLConfigBehavior):
            behavior = QwenVLConfigBehavior(behavior)

        if behavior == QwenVLConfigBehavior.LANGUAGE:
            return model

        if behavior == QwenVLConfigBehavior.VISION_EMBEDDINGS:
            vision_embeddings = _get_model_attribute(model, "visual").patch_embed
            vision_embeddings.config = model.config.vision_config
            return vision_embeddings

        if behavior == QwenVLConfigBehavior.VISION_EMBEDDINGS_MERGER:
            vision_emb_merger = _get_model_attribute(model, "visual")
            vision_emb_merger.config = model.config.vision_config
            return vision_emb_merger

        if behavior == QwenVLConfigBehavior.TEXT_EMBEDDINGS:
            text_embedding = (
                model.model.embed_tokens
                if hasattr(model, "model") and hasattr(model.model, "embed_tokens")
                else _get_model_attribute(model, "language_model").embed_tokens
            )
            text_embedding.config = model.config
            return text_embedding

    def with_behavior(
        self,
        behavior: Union[str, QwenVLConfigBehavior],
    ):
        """
        Creates a config for different behaviour.
        Args:
            behavior ([`ConfigBehavior`]):
                The behavior to use for the new instance.
        """
        if isinstance(behavior, str) and not isinstance(behavior, QwenVLConfigBehavior):
            behavior = QwenVLConfigBehavior(behavior)

        if behavior == QwenVLConfigBehavior.TEXT_EMBEDDINGS:
            return get_vlm_text_embeddings_config(
                "qwen2",
                self._orig_config if is_transformers_version("<", "5") else self._orig_config.text_config,
                self.int_dtype,
                self.float_dtype,
            )

        if behavior == QwenVLConfigBehavior.LANGUAGE:
            return get_vlm_text_generation_config(
                "qwen2",
                self._orig_config if is_transformers_version("<", "5") else self._orig_config.text_config,
                self.int_dtype,
                self.float_dtype,
                model_patcher=Qwen2VLLanguageModelPatcher,
                dummy_input_generator=DummyQwen2VLLMInputGenerator,
                inputs_update={"position_ids": {1: "batch_size", 2: "sequence_length"}},
            )

        if behavior == QwenVLConfigBehavior.VISION_EMBEDDINGS:
            return self.__class__(
                self._orig_config,
                task=self.task,
                int_dtype=self.int_dtype,
                float_dtype=self.float_dtype,
                behavior=behavior,
                preprocessors=self._preprocessors,
            )
        if behavior == QwenVLConfigBehavior.VISION_EMBEDDINGS_MERGER:
            return self.__class__(
                self._orig_config,
                task=self.task,
                int_dtype=self.int_dtype,
                float_dtype=self.float_dtype,
                behavior=behavior,
                preprocessors=self._preprocessors,
            )

    def patch_model_for_export(self, model: PreTrainedModel, model_kwargs: Optional[Dict[str, Any]] = None):
        model_kwargs = model_kwargs or {}
        if self._behavior == QwenVLConfigBehavior.VISION_EMBEDDINGS_MERGER:
            return Qwen2VLVisionEmbMergerPatcher(self, model, model_kwargs)
        if self._behavior == QwenVLConfigBehavior.VISION_EMBEDDINGS:
            return ModelPatcher(self, model, model_kwargs=model_kwargs)
        return super().patch_model_for_export(model, model_kwargs)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior == QwenVLConfigBehavior.VISION_EMBEDDINGS:
            return {"hidden_states": {0: "patch_thw_grid", 1: "patch_temporal_channels"}}
        if self._behavior == QwenVLConfigBehavior.VISION_EMBEDDINGS_MERGER:
            return {
                "hidden_states": {0: "sequence_length"},
                "attention_mask": {1: "sequence_length", 2: "sequence_length"},
                "rotary_pos_emb": {0: "sequence_length"},
            }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior in [QwenVLConfigBehavior.VISION_EMBEDDINGS, QwenVLConfigBehavior.VISION_EMBEDDINGS_MERGER]:
            return {"last_hidden_state": {0: "seq_len"}}
        return {}


@register_in_tasks_manager("qwen2_5_vl", *["image-text-to-text"], library_name="transformers")
class Qwen2_5_VLOpenVINOConfig(Qwen2VLOpenVINOConfig):
    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior == QwenVLConfigBehavior.VISION_EMBEDDINGS_MERGER:
            return {
                "hidden_states": {0: "sequence_length"},
                "attention_mask": {1: "sequence_length", 2: "sequence_length"},
                "window_attention_mask": {1: "sequence_length", 2: "sequence_length"},
                "window_index": {0: "unit_sequence_length"},
                "rotary_pos_emb": {0: "sequence_length"},
            }
        return super().inputs

    def patch_model_for_export(self, model: PreTrainedModel, model_kwargs: Optional[Dict[str, Any]] = None):
        model_kwargs = model_kwargs or {}
        if self._behavior == QwenVLConfigBehavior.VISION_EMBEDDINGS_MERGER:
            return Qwen2_5_VLVisionEmbMergerPatcher(self, model, model_kwargs)
        return super().patch_model_for_export(model, model_kwargs)


@register_in_tasks_manager(
    "qwen3_vl",
    *[
        "image-text-to-text",
        "feature-extraction",
        "feature-extraction-with-past",
    ],
    library_name="transformers",
)
class Qwen3VLOpenVINOConfig(Qwen2VLOpenVINOConfig):
    # `mtp` is a Qwen3.5-only behavior (Qwen3.5 re-adds it conditionally); keep it out of the
    # generic qwen3_vl behavior list so it does not try to export a non-existent MTP submodel.
    SUPPORTED_BEHAVIORS = [model_type.value for model_type in QwenVLConfigBehavior if model_type.value != "mtp"]
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyQwen3VLVisionEmbedInputGenerator,)

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: QwenVLConfigBehavior = QwenVLConfigBehavior.VISION_EMBEDDINGS,
        preprocessors: Optional[List[Any]] = None,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            preprocessors=preprocessors,
            behavior=behavior,
        )
        if self._behavior == QwenVLConfigBehavior.VISION_EMBEDDINGS_POS and hasattr(config, "vision_config"):
            self._config = config.vision_config
            self._normalized_config = self.NORMALIZED_CONFIG_CLASS(self._config)
            self._normalized_config.use_embed_dim = True

    @staticmethod
    def get_model_for_behavior(model, behavior: Union[str, QwenVLConfigBehavior]):
        if behavior == QwenVLConfigBehavior.VISION_EMBEDDINGS_POS:
            vision_emb_pos = _get_model_attribute(model, "visual").pos_embed
            vision_emb_pos.config = model.config.vision_config
            return vision_emb_pos

        return Qwen2VLOpenVINOConfig.get_model_for_behavior(model, behavior)

    def with_behavior(
        self,
        behavior: Union[str, QwenVLConfigBehavior],
    ):
        """
        Creates a config for different behaviour.
        Args:
            behavior ([`ConfigBehavior`]):
                The behavior to use for the new instance.
        """
        if isinstance(behavior, str) and not isinstance(behavior, QwenVLConfigBehavior):
            behavior = QwenVLConfigBehavior(behavior)

        if behavior == QwenVLConfigBehavior.TEXT_EMBEDDINGS:
            return get_vlm_text_embeddings_config(
                "qwen3_vl_text", self._orig_config.text_config, self.int_dtype, self.float_dtype
            )

        if behavior == QwenVLConfigBehavior.LANGUAGE:
            config = get_vlm_text_generation_config(
                "qwen3_vl_text",
                self._orig_config.text_config,
                self.int_dtype,
                self.float_dtype,
                model_patcher=Qwen3VLLanguageModelPatcher,
                dummy_input_generator=DummyQwen2VLLMInputGenerator,
                inputs_update={"position_ids": {1: "batch_size", 2: "sequence_length"}},
                task=self.task,
            )
            config._normalized_config.deepstack_visual_indexes = (
                self._orig_config.vision_config.deepstack_visual_indexes
            )
            return config

        if behavior in (
            QwenVLConfigBehavior.VISION_EMBEDDINGS,
            QwenVLConfigBehavior.VISION_EMBEDDINGS_MERGER,
            QwenVLConfigBehavior.VISION_EMBEDDINGS_POS,
        ):
            return self.__class__(
                self._orig_config,
                task=self.task,
                int_dtype=self.int_dtype,
                float_dtype=self.float_dtype,
                behavior=behavior,
                preprocessors=self._preprocessors,
            )

    def patch_model_for_export(self, model: Union["PreTrainedModel"], model_kwargs: Optional[Dict[str, Any]] = None):
        model_kwargs = model_kwargs or {}
        if self._behavior == QwenVLConfigBehavior.VISION_EMBEDDINGS_MERGER:
            return Qwen3VLVisionEmbMergerPatcher(self, model, model_kwargs)
        if self._behavior == QwenVLConfigBehavior.VISION_EMBEDDINGS:
            return ModelPatcher(self, model, model_kwargs=model_kwargs)
        if self._behavior == QwenVLConfigBehavior.VISION_EMBEDDINGS_POS:
            return InputEmbeddingPatcher(self, model, model_kwargs)
        return super().patch_model_for_export(model, model_kwargs)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior == QwenVLConfigBehavior.VISION_EMBEDDINGS_POS:
            return {
                "input": {1: "sequence_length"},
            }
        return super().inputs

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior == QwenVLConfigBehavior.VISION_EMBEDDINGS:
            return super().outputs
        if self._behavior == QwenVLConfigBehavior.VISION_EMBEDDINGS_MERGER:
            return {"last_hidden_state": {0: "seq_len"}, "deepstack_feature_lists": {1: "seq_len"}}
        if self._behavior == QwenVLConfigBehavior.VISION_EMBEDDINGS_POS:
            return {"last_hidden_state": {0: "seq_len", 1: "seq_len"}}
        if self._behavior == QwenVLConfigBehavior.TEXT_EMBEDDINGS:
            return {"inputs_embeds": {0: "batch_size", 1: "sequence_length"}}
        if self._behavior == QwenVLConfigBehavior.LANGUAGE:
            return get_vlm_internal_text_generation_config(
                "qwen3_vl_text", self._orig_config.text_config, self.int_dtype, self.float_dtype
            ).outputs
        raise Exception("Unknown Qwen3VL behavior type.")


class Qwen3OmniMoeConfigBehavior(str, enum.Enum):
    """
    Sub-graphs the omni model is split into for export. Each value maps to a submodule of
    transformers' ``Qwen3OmniMoeForConditionalGeneration`` (see ``get_model_for_behavior``); paths below
    are relative to that root.
    """

    LANGUAGE = "language"  # thinker.model (+ lm_head), the Thinker text decoder
    TEXT_EMBEDDINGS = "text_embeddings"  # thinker.model.embed_tokens
    VISION_EMBEDDINGS = "vision_embeddings"  # thinker.visual, the vision encoder
    VISION_EMBEDDINGS_POS = "vision_embeddings_pos"  # thinker.visual.pos_embed
    AUDIO_ENCODER = "audio_encoder"  # thinker.audio_tower
    TALKER = "talker"  # talker.model (+ codec_head), the Talker text decoder
    TALKER_TEXT_EMBEDDINGS = "talker_text_embeddings"  # talker.model.embed_tokens
    TALKER_PROJECTIONS = "talker_projections"  # talker.text_projection + talker.hidden_projection
    CODE_PREDICTOR = "code_predictor"  # talker.code_predictor
    CODE2WAV = "code2wav"  # code2wav, the code-to-waveform vocoder


def _append_hidden_states_output(
    base_outputs: Dict[str, Dict[int, str]],
    *,
    include_intermediate: bool = False,
) -> Dict[str, Dict[int, str]]:
    """
    Adds hidden_states and intermediate_hidden_states outputs after logits.

    Qwen3-Omni-MoE patchers return tuples like (logits, hidden_states, intermediate_hidden_states, pkv).
    The Talker component consumes intermediate hidden states from a specific layer of the Thinker.
    Output order in the config dict must match the patcher's return tuple order for correct tensor mapping.
    """
    axes = {0: "batch_size", 1: "sequence_length"}
    result = {}
    for key, value in base_outputs.items():
        result[key] = value
        if key == "logits":
            result["hidden_states"] = axes
            if include_intermediate:
                result["intermediate_hidden_states"] = axes
    return result


class Qwen3OmniMoeLMConfigHelper(LMInputEmbedsConfigHelper):
    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return _append_hidden_states_output(self.orig_export_config.outputs, include_intermediate=True)


class Qwen3OmniMoeTalkerLMConfigHelper(LMInputEmbedsConfigHelper):
    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return _append_hidden_states_output(self.orig_export_config.outputs)


class Qwen3OmniMoeCodePredictorLMConfigHelper(LMInputEmbedsConfigHelper):
    # Single-step CodePredictor: one graph call runs a single inner step and grows the KV cache,
    # which patch_stateful hides inside the model (use_past stays True, inherited from the internal
    # talker-text config). The Python-side loop drives num_code_groups-1 calls. Sampling is in-graph
    # (Gumbel-max) with a per-call seed, so the graph also returns the sampled code's codec embedding
    # (`token_embed`) that the caller feeds into the next step.

    # Scalar sampling controls + per-step index that augment the standard decoder inputs.
    _EXTRA_INPUTS = {
        "step": {},
        "seed": {},
        "temperature": {},
        "top_k": {},
    }

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        # Parent supplies inputs_embeds, attention_mask, position_ids, and past_key_values.* .
        common_inputs = super().inputs
        common_inputs.update(self._EXTRA_INPUTS)
        return common_inputs

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        # Replace the decoder's logits output with the sampled code + its codec embedding,
        # keeping the present.* KV outputs that patch_stateful turns into state.
        common_outputs = self.orig_export_config.outputs
        common_outputs.pop("logits", None)
        return {
            "code": {0: "batch_size", 1: "sequence_length"},
            "token_embed": {0: "batch_size", 1: "sequence_length"},
            **common_outputs,
        }

    def generate_dummy_inputs(self, framework: str = "pt", **kwargs):
        # Reuse the parent (inputs_embeds + attention_mask + position_ids + past_key_values),
        # then add the scalar controls the single-step graph consumes.
        dummy_inputs = super().generate_dummy_inputs(framework, **kwargs)
        dummy_inputs["step"] = torch.tensor(0, dtype=torch.int64)
        dummy_inputs["seed"] = torch.tensor(1, dtype=torch.int64)
        dummy_inputs["temperature"] = torch.tensor(0.9, dtype=torch.float32)
        dummy_inputs["top_k"] = torch.tensor(50, dtype=torch.int64)
        return dummy_inputs


def _make_qwen3_omni_moe_projections_wrapper(text_proj, hidden_proj, config):
    import torch

    class _Qwen3OmniMoeProjectionsWrapper(torch.nn.Module):
        def __init__(self, text_proj, hidden_proj, config):
            super().__init__()
            self.text_projection = text_proj
            self.hidden_projection = hidden_proj
            self.config = config

        def forward(self, hidden_state):
            return self.text_projection(hidden_state), self.hidden_projection(hidden_state)

    return _Qwen3OmniMoeProjectionsWrapper(text_proj, hidden_proj, config)


@register_in_tasks_manager(
    "qwen3_omni_moe",
    *["image-text-to-text", "text-to-audio", "automatic-speech-recognition"],
    library_name="transformers",
)
class Qwen3OmniMoeOpenVINOConfig(BaseVLMOpenVINOConfig):
    MIN_TRANSFORMERS_VERSION = "5.0"
    SUPPORTED_BEHAVIORS = [b.value for b in Qwen3OmniMoeConfigBehavior]
    NORMALIZED_CONFIG_CLASS = NormalizedVisionConfig
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyQwen3VLVisionEmbedInputGenerator,)

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: Qwen3OmniMoeConfigBehavior = Qwen3OmniMoeConfigBehavior.VISION_EMBEDDINGS,
        preprocessors: Optional[List[Any]] = None,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            preprocessors=preprocessors,
        )
        self._behavior = behavior
        self._orig_config = config
        thinker_config = getattr(config, "thinker_config", config)
        vision_config = getattr(thinker_config, "vision_config", None)
        audio_config = getattr(thinker_config, "audio_config", None)

        talker_config = getattr(config, "talker_config", None)
        code2wav_config = getattr(config, "code2wav_config", None)
        talker_behaviors = {
            Qwen3OmniMoeConfigBehavior.TALKER.value,
            Qwen3OmniMoeConfigBehavior.TALKER_TEXT_EMBEDDINGS.value,
            Qwen3OmniMoeConfigBehavior.TALKER_PROJECTIONS.value,
            Qwen3OmniMoeConfigBehavior.CODE_PREDICTOR.value,
            Qwen3OmniMoeConfigBehavior.CODE2WAV.value,
        }
        if talker_config is None or code2wav_config is None:
            self.SUPPORTED_BEHAVIORS = [b for b in self.SUPPORTED_BEHAVIORS if b not in talker_behaviors]

        if (
            self._behavior
            in (Qwen3OmniMoeConfigBehavior.VISION_EMBEDDINGS, Qwen3OmniMoeConfigBehavior.VISION_EMBEDDINGS_POS)
            and vision_config is not None
        ):
            self._config = vision_config
            self._normalized_config = self.NORMALIZED_CONFIG_CLASS(self._config)
            self._normalized_config.use_embed_dim = True

        if self._behavior == Qwen3OmniMoeConfigBehavior.VISION_EMBEDDINGS:
            self.DUMMY_INPUT_GENERATOR_CLASSES = (DummyQwen3OmniMoeVisionInputGenerator,)

        if self._behavior == Qwen3OmniMoeConfigBehavior.AUDIO_ENCODER and audio_config is not None:
            self._config = audio_config
            self._normalized_config = self.NORMALIZED_CONFIG_CLASS(self._config)
            self.DUMMY_INPUT_GENERATOR_CLASSES = (DummyQwen3OmniMoeAudioInputGenerator,)

        if self._behavior == Qwen3OmniMoeConfigBehavior.CODE2WAV:
            self._config = code2wav_config or config
            self._normalized_config = self.NORMALIZED_CONFIG_CLASS(self._config)
            self.DUMMY_INPUT_GENERATOR_CLASSES = (DummyQwen3OmniMoeCode2WavInputGenerator,)

        if self._behavior == Qwen3OmniMoeConfigBehavior.TALKER_PROJECTIONS:
            self._config = talker_config if talker_config is not None else thinker_config
            self._normalized_config = self.NORMALIZED_CONFIG_CLASS(self._config)
            self.DUMMY_INPUT_GENERATOR_CLASSES = (DummyQwen3OmniMoeProjectionInputGenerator,)

    @staticmethod
    def get_model_for_behavior(model, behavior: Union[str, Qwen3OmniMoeConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, Qwen3OmniMoeConfigBehavior):
            behavior = Qwen3OmniMoeConfigBehavior(behavior)

        if behavior == Qwen3OmniMoeConfigBehavior.LANGUAGE:
            return model

        if behavior == Qwen3OmniMoeConfigBehavior.TEXT_EMBEDDINGS:
            text_embedding = model.thinker.model.get_input_embeddings()
            text_embedding.config = model.config
            return text_embedding

        if behavior == Qwen3OmniMoeConfigBehavior.VISION_EMBEDDINGS:
            thinker_config = getattr(model.config, "thinker_config", model.config)
            vision_model = model.thinker.visual
            vision_model.config = getattr(thinker_config, "vision_config", thinker_config)
            return vision_model

        if behavior == Qwen3OmniMoeConfigBehavior.VISION_EMBEDDINGS_POS:
            thinker_config = getattr(model.config, "thinker_config", model.config)
            vision_pos = model.thinker.visual.pos_embed
            vision_pos.config = getattr(thinker_config, "vision_config", thinker_config)
            return vision_pos

        if behavior == Qwen3OmniMoeConfigBehavior.AUDIO_ENCODER:
            thinker_config = getattr(model.config, "thinker_config", model.config)
            audio_encoder = model.thinker.audio_tower
            audio_encoder.config = getattr(thinker_config, "audio_config", thinker_config)
            return audio_encoder

        if behavior == Qwen3OmniMoeConfigBehavior.TALKER:
            return model

        if behavior == Qwen3OmniMoeConfigBehavior.TALKER_TEXT_EMBEDDINGS:
            text_embedding = model.talker.model.get_input_embeddings()
            text_embedding.config = model.config
            return text_embedding

        if behavior == Qwen3OmniMoeConfigBehavior.TALKER_PROJECTIONS:
            return _make_qwen3_omni_moe_projections_wrapper(
                model.talker.text_projection, model.talker.hidden_projection, model.config
            )

        if behavior == Qwen3OmniMoeConfigBehavior.CODE_PREDICTOR:
            return model

        if behavior == Qwen3OmniMoeConfigBehavior.CODE2WAV:
            model.code2wav.config = getattr(model.config, "code2wav_config", model.config)
            return model.code2wav

        raise ValueError(f"Unsupported Qwen3-Omni-MoE behavior: {behavior}")

    def with_behavior(self, behavior: Union[str, Qwen3OmniMoeConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, Qwen3OmniMoeConfigBehavior):
            behavior = Qwen3OmniMoeConfigBehavior(behavior)

        thinker_config = getattr(self._orig_config, "thinker_config", self._orig_config)

        if behavior == Qwen3OmniMoeConfigBehavior.TEXT_EMBEDDINGS:
            text_config = getattr(thinker_config, "text_config", thinker_config)
            return get_vlm_text_embeddings_config("qwen3_omni_moe_text", text_config, self.int_dtype, self.float_dtype)

        if behavior == Qwen3OmniMoeConfigBehavior.LANGUAGE:
            text_config = getattr(thinker_config, "text_config", thinker_config)
            internal_config = get_vlm_internal_text_generation_config(
                "qwen3_omni_moe_text", text_config, self.int_dtype, self.float_dtype
            )
            config = Qwen3OmniMoeLMConfigHelper(
                internal_config,
                patcher_cls=Qwen3OmniMoeLanguageModelPatcher,
                dummy_input_generator=DummyQwen3OmniMoeLMInputGenerator,
                inputs_update={"position_ids": {1: "batch_size", 2: "sequence_length"}},
            )
            config._normalized_config = internal_config._normalized_config
            vision_config = getattr(thinker_config, "vision_config", None)
            if vision_config is not None:
                config._normalized_config.deepstack_visual_indexes = vision_config.deepstack_visual_indexes
            return config

        if behavior == Qwen3OmniMoeConfigBehavior.TALKER_TEXT_EMBEDDINGS:
            talker_config = getattr(self._orig_config, "talker_config", self._orig_config)
            talker_text_config = getattr(talker_config, "text_config", talker_config)
            return get_vlm_text_embeddings_config(
                "qwen3_omni_moe_talker_text", talker_text_config, self.int_dtype, self.float_dtype
            )

        if behavior == Qwen3OmniMoeConfigBehavior.TALKER:
            talker_config = getattr(self._orig_config, "talker_config", self._orig_config)
            talker_text_config = getattr(talker_config, "text_config", talker_config)
            internal_config = get_vlm_internal_text_generation_config(
                "qwen3_omni_moe_talker_text", talker_text_config, self.int_dtype, self.float_dtype
            )
            config = Qwen3OmniMoeTalkerLMConfigHelper(
                internal_config,
                patcher_cls=Qwen3OmniMoeTalkerLanguageModelPatcher,
            )
            config._normalized_config = internal_config._normalized_config
            return config

        if behavior == Qwen3OmniMoeConfigBehavior.CODE_PREDICTOR:
            talker_config = getattr(self._orig_config, "talker_config", self._orig_config)
            cp_config = getattr(talker_config, "code_predictor_config", talker_config)
            internal_config = get_vlm_internal_text_generation_config(
                "qwen3_omni_moe_talker_text", cp_config, self.int_dtype, self.float_dtype
            )
            config = Qwen3OmniMoeCodePredictorLMConfigHelper(
                internal_config,
                patcher_cls=Qwen3OmniMoeCodePredictorPatcher,
            )
            config._normalized_config = internal_config._normalized_config
            return config

        return self.__class__(
            self._orig_config,
            task=self.task,
            int_dtype=self.int_dtype,
            float_dtype=self.float_dtype,
            behavior=behavior,
            preprocessors=self._preprocessors,
        )

    def patch_model_for_export(self, model: Union["PreTrainedModel"], model_kwargs: Optional[Dict[str, Any]] = None):
        model_kwargs = model_kwargs or {}
        if self._behavior == Qwen3OmniMoeConfigBehavior.VISION_EMBEDDINGS:
            return Qwen3OmniMoeVisionMergerPatcher(self, model, model_kwargs)
        if self._behavior == Qwen3OmniMoeConfigBehavior.AUDIO_ENCODER:
            return Qwen3OmniMoeAudioEncoderPatcher(self, model, model_kwargs)
        if self._behavior == Qwen3OmniMoeConfigBehavior.VISION_EMBEDDINGS_POS:
            return InputEmbeddingPatcher(self, model, model_kwargs=model_kwargs)
        if self._behavior == Qwen3OmniMoeConfigBehavior.CODE2WAV:
            return Qwen3OmniMoeCode2WavPatcher(self, model, model_kwargs)
        if self._behavior == Qwen3OmniMoeConfigBehavior.TALKER_PROJECTIONS:
            return ModelPatcher(self, model, model_kwargs=model_kwargs)
        return super().patch_model_for_export(model, model_kwargs)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior == Qwen3OmniMoeConfigBehavior.VISION_EMBEDDINGS:
            return {
                "hidden_states": {0: "total_patches"},
                "pos_embeds": {0: "total_patches"},
                "attention_mask": {1: "total_patches", 2: "total_patches"},
                "rotary_pos_emb": {0: "total_patches"},
            }
        if self._behavior == Qwen3OmniMoeConfigBehavior.VISION_EMBEDDINGS_POS:
            return {"input": {1: "sequence_length"}}
        if self._behavior == Qwen3OmniMoeConfigBehavior.AUDIO_ENCODER:
            return {
                "padded_feature": {0: "batch_size", 2: "time"},
                "padded_mask_after_cnn": {0: "batch_size", 1: "aftercnn_time"},
                "aftercnn_lens": {0: "batch_size"},
                "cu_seqlens": {0: "num_windows"},
            }
        if self._behavior == Qwen3OmniMoeConfigBehavior.CODE2WAV:
            return {"codes": {0: "batch_size", 2: "code_sequence_length"}}
        if self._behavior == Qwen3OmniMoeConfigBehavior.TALKER_PROJECTIONS:
            return {"hidden_state": {0: "batch_size", 1: "sequence_length"}}
        raise Exception("Unknown Qwen3-Omni-MoE behavior type.")

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior == Qwen3OmniMoeConfigBehavior.VISION_EMBEDDINGS:
            return {"last_hidden_state": {0: "seq_len"}, "deepstack_feature_lists": {1: "seq_len"}}
        if self._behavior == Qwen3OmniMoeConfigBehavior.VISION_EMBEDDINGS_POS:
            return {"last_hidden_state": {0: "seq_len", 1: "seq_len"}}
        if self._behavior == Qwen3OmniMoeConfigBehavior.TEXT_EMBEDDINGS:
            return {"inputs_embeds": {0: "batch_size", 1: "sequence_length"}}
        if self._behavior == Qwen3OmniMoeConfigBehavior.AUDIO_ENCODER:
            return {"audio_features": {0: "batch_size", 1: "aftercnn_time"}}
        if self._behavior == Qwen3OmniMoeConfigBehavior.CODE2WAV:
            return {"waveform": {0: "batch_size", 2: "audio_length"}}
        if self._behavior == Qwen3OmniMoeConfigBehavior.TALKER_TEXT_EMBEDDINGS:
            return {"inputs_embeds": {0: "batch_size", 1: "sequence_length"}}
        if self._behavior == Qwen3OmniMoeConfigBehavior.TALKER_PROJECTIONS:
            return {
                "text_projection": {0: "batch_size", 1: "sequence_length"},
                "hidden_projection": {0: "batch_size", 1: "sequence_length"},
            }
        if self._behavior == Qwen3OmniMoeConfigBehavior.LANGUAGE:
            text_config = getattr(
                getattr(self._orig_config, "thinker_config", self._orig_config), "text_config", self._orig_config
            )
            base_outputs = get_vlm_internal_text_generation_config(
                "qwen3_omni_moe_text", text_config, self.int_dtype, self.float_dtype
            ).outputs
            talker_config = getattr(self._orig_config, "talker_config", None)
            has_talker = talker_config is not None and getattr(talker_config, "accept_hidden_layer", None) is not None
            return _append_hidden_states_output(base_outputs, include_intermediate=has_talker)
        raise Exception("Unknown Qwen3-Omni-MoE behavior type.")


@register_in_tasks_manager(
    "glm",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text-classification",
    ],
    library_name="transformers",
)
class GLMOpenVINOConfig(LlamaOpenVINOConfig):
    MAX_TRANSFORMERS_VERSION = "5.0"


@register_in_tasks_manager(
    "glm4",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text-classification",
    ],
    library_name="transformers",
)
class GLM4OpenVINOConfig(LlamaOpenVINOConfig):
    pass


@register_in_tasks_manager(
    "granite",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text-classification",
    ],
    library_name="transformers",
)
class GraniteOpenVINOConfig(LlamaOpenVINOConfig):
    pass


@register_in_tasks_manager(
    "granitemoe", *["text-generation", "text-generation-with-past"], library_name="transformers"
)
class GraniteMoEOpenVINOConfig(LlamaOpenVINOConfig):
    _MODEL_PATCHER = GraniteMoEModelPatcher


@register_in_tasks_manager(
    "whisper",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "audio-classification",
        "automatic-speech-recognition",
        "automatic-speech-recognition-with-past",
    ],
    library_name="transformers",
)
class WhisperOpenVINOConfig(AudioToTextOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedSeq2SeqConfig.with_args(
        encoder_num_layers="encoder_layers",
        decoder_num_layers="decoder_layers",
        feature_size="num_mel_bins",
        allow_new=True,
    )
    _MODEL_PATCHER = OVSeq2SeqModelPatcher

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        if self.task == "audio-classification":
            return {"input_features": {0: "batch_size"}}

        common_inputs = super().inputs
        if self._behavior in {ConfigBehavior.ENCODER, ConfigBehavior.MONOLITH}:
            common_inputs["input_features"] = {0: "batch_size"}  # Remove unnecessary dynamic axis.
        else:
            # the dynamic encoder sequence length is only needed here because the input generator generates
            # encoder_outputs with a seq_len=16 but the model expects at inference time seq_len=1500
            # TODO: this can be fixed by generating the correct inputs in the input generator
            common_inputs["encoder_outputs"] = {0: "batch_size", 1: "encoder_sequence_length"}

        return common_inputs

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        if self.task == "audio-classification":
            return {"logits": {0: "batch_size"}}

        common_outputs = super().outputs
        if self._behavior in {ConfigBehavior.ENCODER, ConfigBehavior.MONOLITH}:
            if self._behavior is ConfigBehavior.MONOLITH:
                output_name = "encoder_last_hidden_state"
            else:
                output_name = "last_hidden_state"
            common_outputs[output_name] = {0: "batch_size"}  # Remove unnecessary dynamic axis.
        return common_outputs


class Qwen3ASRConfigBehavior(str, enum.Enum):
    AUDIO_ENCODER = "audio_encoder"
    TEXT_EMBEDDINGS = "text_embeddings"
    LANGUAGE = "language"


@register_in_tasks_manager(
    "qwen3_asr",
    *[
        "automatic-speech-recognition",
        "automatic-speech-recognition-with-past",
    ],
    library_name="transformers",
)
class Qwen3ASROpenVINOConfig(BaseVLMOpenVINOConfig):
    """OpenVINO export config for Qwen3-ASR model."""

    SUPPORTED_BEHAVIORS = [behavior.value for behavior in Qwen3ASRConfigBehavior]
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyQwen3OmniMoeAudioInputGenerator,)
    NORMALIZED_CONFIG_CLASS = NormalizedConfig
    MIN_TRANSFORMERS_VERSION = "4.57.6"
    MAX_TRANSFORMERS_VERSION = "4.57.6"

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "automatic-speech-recognition",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: Qwen3ASRConfigBehavior = Qwen3ASRConfigBehavior.AUDIO_ENCODER,
        preprocessors: Optional[List[Any]] = None,
        **kwargs,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            preprocessors=preprocessors,
        )
        self._behavior = behavior
        self._orig_config = config
        thinker_config = getattr(config, "thinker_config", config)
        audio_config = getattr(thinker_config, "audio_config", None)
        if behavior == Qwen3ASRConfigBehavior.AUDIO_ENCODER and audio_config is not None:
            self._config = audio_config
            self._normalized_config = self.NORMALIZED_CONFIG_CLASS(audio_config)

    @staticmethod
    def get_model_for_behavior(model, behavior: Union[str, Qwen3ASRConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, Qwen3ASRConfigBehavior):
            behavior = Qwen3ASRConfigBehavior(behavior)

        if behavior == Qwen3ASRConfigBehavior.LANGUAGE:
            return model
        if behavior == Qwen3ASRConfigBehavior.TEXT_EMBEDDINGS:
            text_embeddings = model.thinker.model.get_input_embeddings()
            text_embeddings.config = model.thinker.config.text_config
            return text_embeddings
        if behavior == Qwen3ASRConfigBehavior.AUDIO_ENCODER:
            audio_encoder = model.thinker.audio_tower
            audio_encoder.config = model.thinker.config.audio_config
            return audio_encoder
        raise ValueError(f"Unsupported Qwen3-ASR behavior: {behavior}")

    def with_behavior(self, behavior: Union[str, Qwen3ASRConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, Qwen3ASRConfigBehavior):
            behavior = Qwen3ASRConfigBehavior(behavior)

        thinker_config = getattr(self._orig_config, "thinker_config", self._orig_config)
        if behavior == Qwen3ASRConfigBehavior.TEXT_EMBEDDINGS:
            return get_vlm_text_embeddings_config(
                "qwen3_asr_text", thinker_config.text_config, self.int_dtype, self.float_dtype
            )
        if behavior == Qwen3ASRConfigBehavior.LANGUAGE:
            return get_vlm_text_generation_config(
                "qwen3_asr_text",
                thinker_config.text_config,
                self.int_dtype,
                self.float_dtype,
                model_patcher=Qwen3ASRLanguageModelPatcher,
                inputs_update={"position_ids": {1: "batch_size", 2: "sequence_length"}},
            )
        return self.__class__(
            self._orig_config,
            task=self.task,
            int_dtype=self.int_dtype,
            float_dtype=self.float_dtype,
            behavior=behavior,
            preprocessors=self._preprocessors,
        )

    def patch_model_for_export(self, model: PreTrainedModel, model_kwargs: Optional[Dict[str, Any]] = None):
        if self._behavior == Qwen3ASRConfigBehavior.AUDIO_ENCODER:
            return Qwen3OmniMoeAudioEncoderPatcher(self, model, model_kwargs or {})
        return super().patch_model_for_export(model, model_kwargs)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior == Qwen3ASRConfigBehavior.AUDIO_ENCODER:
            return {
                "padded_feature": {0: "num_chunks", 2: "audio_sequence_length"},
                "padded_mask_after_cnn": {0: "num_chunks", 1: "aftercnn_sequence_length"},
                "aftercnn_lens": {0: "batch_size"},
                "cu_seqlens": {0: "num_windows + 1"},
            }
        raise ValueError(f"Inputs are defined by the config for Qwen3-ASR behavior {self._behavior}")

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior == Qwen3ASRConfigBehavior.AUDIO_ENCODER:
            return {"audio_features": {0: "num_chunks", 1: "aftercnn_sequence_length"}}
        raise ValueError(f"Outputs are defined by the config for Qwen3-ASR behavior {self._behavior}")


@register_in_tasks_manager(
    "fun_asr",
    *[
        "automatic-speech-recognition",
        "automatic-speech-recognition-with-past",
    ],
    library_name="funasr",
)
class FunASROpenVINOConfig(AudioToTextOpenVINOConfig):
    """OpenVINO export config for FunASR models (e.g. Fun-ASR-Nano).

    FunASR is an encoder-decoder ASR model: a SenseVoice audio encoder + adaptor produces audio
    embeddings (in the LLM hidden size) that are spliced into the Qwen3 decoder input embeddings at
    audio placeholder positions. There is no cross-attention, so only self-attention KV cache is used.
    """

    DUMMY_INPUT_GENERATOR_CLASSES = (
        FunASRDummyAudioInputGenerator,
        DummySeq2SeqDecoderTextInputGenerator,
        Qwen3ASRDummySeq2SeqPastKeyValuesGenerator,
    )

    NORMALIZED_CONFIG_CLASS = NormalizedSeq2SeqConfig.with_args(
        decoder_num_layers="num_hidden_layers",
        num_attention_heads="num_attention_heads",
        # Use num_key_value_heads for KV cache shape generation (GQA)
        decoder_num_attention_heads="num_key_value_heads",
        feature_size="num_mel_bins",
        allow_new=True,
    )
    _MODEL_PATCHER = FunASRModelPatcher
    MIN_TRANSFORMERS_VERSION = "4.57.0"
    MAX_TRANSFORMERS_VERSION = "4.57.6"

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        common_inputs = {}
        if self._behavior in {ConfigBehavior.ENCODER, ConfigBehavior.MONOLITH}:
            # FunASR encoder consumes fbank features laid out as (batch, num_frames, feature_size).
            common_inputs["input_features"] = {0: "batch_size", 1: "encoder_sequence_length"}
        else:
            common_inputs["encoder_outputs"] = {0: "batch_size", 1: "encoder_sequence_length"}

        if self._behavior in {ConfigBehavior.DECODER, ConfigBehavior.MONOLITH}:
            common_inputs["decoder_input_ids"] = {0: "batch_size", 1: "decoder_sequence_length"}
            if self.use_past_in_inputs:
                self.add_past_key_values(common_inputs, direction="inputs")
        return common_inputs

    def add_past_key_values(self, inputs_or_outputs: Dict[str, Dict[int, str]], direction: str):
        """Override to exclude encoder KV cache since FunASR has no cross-attention."""
        if direction not in ["inputs", "outputs"]:
            raise ValueError(f'direction must either be "inputs" or "outputs", but {direction} was given')

        if direction == "inputs":
            decoder_sequence_name = "past_decoder_sequence_length"
            name = "past_key_values"
        else:
            decoder_sequence_name = "past_decoder_sequence_length + decoder_sequence_length"
            name = "present"

        for i in range(self._normalized_config.decoder_num_layers):
            inputs_or_outputs[f"{name}.{i}.decoder.key"] = {0: "batch_size", 2: decoder_sequence_name}
            inputs_or_outputs[f"{name}.{i}.decoder.value"] = {0: "batch_size", 2: decoder_sequence_name}


@register_in_tasks_manager(
    "sense_voice",
    *["automatic-speech-recognition"],
    library_name="funasr",
)
class SenseVoiceOpenVINOConfig(AudioOpenVINOConfig):
    """OpenVINO export config for SenseVoiceSmall.

    SenseVoiceSmall is encoder-only: fbank features (batch, num_frames, feature_size), the per-sample valid
    frame counts (`speech_lengths`) and two integer prefix-query selectors (`language`, `textnorm`) are
    consumed by a SANM encoder + CTC head, producing per-frame token logits and the per-sample encoder
    output lengths. `speech_lengths` drives the SANM padding mask, so a padded batch decodes correctly.
    """

    DUMMY_INPUT_GENERATOR_CLASSES = (SenseVoiceDummyInputGenerator,)
    NORMALIZED_CONFIG_CLASS = NormalizedConfig.with_args(feature_size="num_mel_bins", allow_new=True)
    _MODEL_PATCHER = SenseVoiceModelPatcher

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "input_features": {0: "batch_size", 1: "encoder_sequence_length"},
            "speech_lengths": {0: "batch_size"},
            "language": {0: "batch_size"},
            "textnorm": {0: "batch_size"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "logits": {0: "batch_size", 1: "logits_sequence_length"},
            "encoder_out_lens": {0: "batch_size"},
        }


@register_in_tasks_manager(
    "t5",
    *["feature-extraction", "feature-extraction-with-past", "text2text-generation", "text2text-generation-with-past"],
    library_name="transformers",
)
class T5OpenVINOConfig(TextSeq2SeqOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (
        *TextSeq2SeqOpenVINOConfig.DUMMY_INPUT_GENERATOR_CLASSES[:-1],
        T5DummySeq2SeqPastKeyValuesGenerator,
    )
    DUMMY_PKV_GENERATOR_CLASS = T5DummySeq2SeqPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedSeq2SeqConfig.with_args(
        hidden_size="d_model",
        num_attention_heads="num_heads",
        encoder_num_layers="num_layers",
        decoder_num_layers="num_decoder_layers",
        key_value_dim="d_kv",
        allow_new=True,
    )
    _MODEL_PATCHER = OVSeq2SeqModelPatcher


@register_in_tasks_manager(
    "mt5",
    *["feature-extraction", "feature-extraction-with-past", "text2text-generation", "text2text-generation-with-past"],
    library_name="transformers",
)
class MT5OpenVINOConfig(T5OpenVINOConfig):
    MAX_TRANSFORMERS_VERSION = "4.57.6"


@register_in_tasks_manager(
    "longt5",
    *["feature-extraction", "feature-extraction-with-past", "text2text-generation", "text2text-generation-with-past"],
    library_name="transformers",
)
class LongT5OpenVINOConfig(T5OpenVINOConfig):
    pass


@register_in_tasks_manager(
    "bart",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text2text-generation",
        "text2text-generation-with-past",
        "text-classification",
        "question-answering",
    ],
    library_name="transformers",
)
class BartOpenVINOConfig(TextSeq2SeqOpenVINOConfig):
    PAD_ATTENTION_MASK_TO_PAST = True

    NORMALIZED_CONFIG_CLASS = NormalizedSeq2SeqConfig.with_args(
        encoder_num_layers="encoder_layers",
        decoder_num_layers="decoder_layers",
        num_layers="decoder_layers",  # Used for the text-generation task past key values input generation.
        encoder_num_attention_heads="encoder_attention_heads",
        decoder_num_attention_heads="decoder_attention_heads",
        eos_token_id="eos_token_id",
    )
    DUMMY_INPUT_GENERATOR_CLASSES = (
        BartDummyTextInputGenerator,
        {
            "feature-extraction": DummySeq2SeqDecoderTextInputGenerator,
            "text-generation": DummyDecoderTextInputGenerator,
        },
        {
            "feature-extraction": DummySeq2SeqPastKeyValuesGenerator,
            "text-generation": DummyPastKeyValuesGenerator,
        },
    )
    _MODEL_PATCHER = OVSeq2SeqModelPatcher

    def _create_dummy_input_generator_classes(self, **kwargs):
        dummy_text_input_generator = self.DUMMY_INPUT_GENERATOR_CLASSES[0](
            self.task, self._normalized_config, **kwargs
        )
        task = "feature-extraction" if self.task != "text-generation" else "text-generation"
        dummy_decoder_text_input_generator = self.DUMMY_INPUT_GENERATOR_CLASSES[1][task](
            self.task, self._normalized_config, **kwargs
        )
        if self.task != "text-generation":
            kwargs["encoder_sequence_length"] = dummy_text_input_generator.sequence_length

        dummy_seq2seq_past_key_values_generator = self.DUMMY_INPUT_GENERATOR_CLASSES[2][task](
            self.task, self._normalized_config, **kwargs
        )
        dummy_inputs_generators = [
            dummy_text_input_generator,
            dummy_decoder_text_input_generator,
            dummy_seq2seq_past_key_values_generator,
        ]

        return dummy_inputs_generators

    @property
    def inputs_for_default_and_seq2seq_lm(self):
        return super().inputs

    @property
    def inputs_for_causal_lm(self):
        if self.use_past_in_inputs:
            common_inputs = {
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "past_sequence_length + sequence_length"},
            }
            for i in range(self._normalized_config.decoder_num_layers):
                common_inputs[f"past_key_values.{i}.key"] = {
                    0: "batch_size",
                    2: "past_sequence_length",
                }
                common_inputs[f"past_key_values.{i}.value"] = {
                    0: "batch_size",
                    2: "past_sequence_length",
                }
        else:
            common_inputs = {
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
            }

        return common_inputs

    @property
    def inputs_for_other_tasks(self):
        return {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
        }

    @property
    def inputs(self) -> dict:
        inputs_properties = {
            "feature-extraction": self.inputs_for_default_and_seq2seq_lm,
            "text2text-generation": self.inputs_for_default_and_seq2seq_lm,
            "text-generation": self.inputs_for_causal_lm,
            "other": self.inputs_for_other_tasks,
        }
        return inputs_properties.get(self.task, inputs_properties["other"])

    @property
    def outputs(self) -> dict:
        if self.task in ["feature-extraction", "text2text-generation"]:
            common_outputs = super().outputs
        else:
            common_outputs = super(OpenVINOConfigWithPast, self).outputs
            if self.use_past:
                for i in range(
                    self._normalized_config.encoder_num_layers
                    if self.task != "text-generation"
                    else self._normalized_config.decoder_num_layers
                ):
                    common_outputs[f"present.{i}.key"] = {0: "batch_size", 2: "past_sequence_length + sequence_length"}
                    common_outputs[f"present.{i}.value"] = {
                        0: "batch_size",
                        2: "past_sequence_length + sequence_length",
                    }
        return common_outputs

    def flatten_past_key_values(self, flattened_output, name, idx, t):
        if self.task in ["feature-extraction", "text2text-generation"]:
            flattened_output = super().flatten_past_key_values(flattened_output, name, idx, t)
        else:
            flattened_output = super(OpenVINOSeq2SeqConfigWithPast, self).flatten_past_key_values(
                flattened_output, name, idx, t
            )


@register_in_tasks_manager(
    "bigbird_pegasus",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text2text-generation",
        "text2text-generation-with-past",
    ],
    library_name="transformers",
)
class BigBirdPegasusOpenVINOConfig(BartOpenVINOConfig):
    _MODEL_PATCHER = BigBirdPegasusModelPatcher


@register_in_tasks_manager(
    "mbart",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text2text-generation",
        "text2text-generation-with-past",
        "text-classification",
        "question-answering",
    ],
    library_name="transformers",
)
class MBartOpenVINOConfig(BartOpenVINOConfig):
    pass


@register_in_tasks_manager(
    "m2m_100",
    *["feature-extraction", "feature-extraction-with-past", "text2text-generation", "text2text-generation-with-past"],
    library_name="transformers",
)
class M2M100OpenVINOConfig(BartOpenVINOConfig):
    pass


@register_in_tasks_manager(
    "deepseek_v3", *["text-generation", "text-generation-with-past"], library_name="transformers"
)
@register_in_tasks_manager(
    "deepseek_v2", *["text-generation", "text-generation-with-past"], library_name="transformers"
)
@register_in_tasks_manager("deepseek", *["text-generation", "text-generation-with-past"], library_name="transformers")
class DeepseekOpenVINOConfig(MiniCPM3OpenVINOConfig):
    MIN_TRANSFORMERS_VERSION = "4.51.0"
    MAX_TRANSFORMERS_VERSION = "4.53.3"
    _MODEL_PATCHER = DeepseekPatcher


@register_in_tasks_manager("got_ocr2", *["image-to-text", "image-text-to-text"], library_name="transformers")
class GotOCR2OpenVINOConfig(BaseVLMOpenVINOConfig):
    MAX_TRANSFORMERS_VERSION = "4.57.6"

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: VLMConfigBehavior = VLMConfigBehavior.VISION_EMBEDDINGS,
        preprocessors: Optional[List[Any]] = None,
        **kwargs,
    ):
        if task == "image-to-text":
            logger.warning(
                "Support of task 'image-to-text' will be deprecated in optimum-intel v1.29 for GOT-OCR2 models, please use 'image-text-to-text'."
            )

        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            preprocessors=preprocessors,
        )
        self._orig_config = config
        if self._behavior == VLMConfigBehavior.VISION_EMBEDDINGS and hasattr(config, "vision_config"):
            self._config = config.vision_config
            self._normalized_config = self.NORMALIZED_CONFIG_CLASS(self._config)


class DeepseekOCR2ConfigBehavior(str, enum.Enum):
    LANGUAGE = "language"
    VISION_EMBEDDINGS = "vision_embeddings"
    VISION_EMBEDDINGS_TILES = "vision_embeddings_tiles"
    TEXT_EMBEDDINGS = "text_embeddings"


@register_in_tasks_manager("deepseek_ocr2", *["image-text-to-text"], library_name="transformers")
class DeepseekOCR2OpenVINOConfig(BaseVLMOpenVINOConfig):
    MIN_TRANSFORMERS_VERSION = "5.11"
    SUPPORTED_BEHAVIORS = [behavior.value for behavior in DeepseekOCR2ConfigBehavior]
    NORMALIZED_CONFIG_CLASS = NormalizedVisionConfig
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyDeepseekOCR2VisionInputGenerator,)
    _VISION_EMBEDDINGS_BEHAVIORS = {
        DeepseekOCR2ConfigBehavior.VISION_EMBEDDINGS,
        DeepseekOCR2ConfigBehavior.VISION_EMBEDDINGS_TILES,
    }

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: DeepseekOCR2ConfigBehavior = DeepseekOCR2ConfigBehavior.VISION_EMBEDDINGS,
        preprocessors: Optional[List[Any]] = None,
        **kwargs,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            preprocessors=preprocessors,
        )
        if isinstance(behavior, str) and not isinstance(behavior, DeepseekOCR2ConfigBehavior):
            behavior = DeepseekOCR2ConfigBehavior(behavior)
        self._behavior = behavior
        self._orig_config = config
        # The language model (DeepseekV2 MoE with standard MHA/GQA attention) exports through the
        # llama text-generation path using ``config.text_config`` (see with_behavior). The MoE experts
        # are routed through the OpenVINO-friendly implementation by the language-model patcher.
        if self._behavior in self._VISION_EMBEDDINGS_BEHAVIORS and hasattr(config, "vision_config"):
            self._config = config.vision_config
            self._normalized_config = self.NORMALIZED_CONFIG_CLASS(self._config)
            if self._behavior == DeepseekOCR2ConfigBehavior.VISION_EMBEDDINGS_TILES:
                self.DUMMY_INPUT_GENERATOR_CLASSES = (DummyDeepseekOCR2VisionTilesInputGenerator,)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior in self._VISION_EMBEDDINGS_BEHAVIORS:
            return {"pixel_values": {0: "batch_size"}}
        return {}

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior in self._VISION_EMBEDDINGS_BEHAVIORS:
            return {"last_hidden_state": {0: "batch_size"}}
        return {}

    @staticmethod
    def get_model_for_behavior(model, behavior: Union[str, DeepseekOCR2ConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, DeepseekOCR2ConfigBehavior):
            behavior = DeepseekOCR2ConfigBehavior(behavior)

        if behavior == DeepseekOCR2ConfigBehavior.LANGUAGE:
            return model

        if behavior in (
            DeepseekOCR2ConfigBehavior.VISION_EMBEDDINGS,
            DeepseekOCR2ConfigBehavior.VISION_EMBEDDINGS_TILES,
        ):
            return model

        if behavior == DeepseekOCR2ConfigBehavior.TEXT_EMBEDDINGS:
            text_embedding = model.get_input_embeddings()
            text_embedding.config = model.config.text_config
            return text_embedding

    def with_behavior(self, behavior: Union[str, DeepseekOCR2ConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, DeepseekOCR2ConfigBehavior):
            behavior = DeepseekOCR2ConfigBehavior(behavior)

        if behavior == DeepseekOCR2ConfigBehavior.TEXT_EMBEDDINGS:
            return get_vlm_text_embeddings_config(
                "llama", self._orig_config.text_config, self.int_dtype, self.float_dtype
            )

        if behavior == DeepseekOCR2ConfigBehavior.LANGUAGE:
            return get_vlm_text_generation_config(
                "llama",
                self._orig_config.text_config,
                self.int_dtype,
                self.float_dtype,
                model_patcher=DeepseekOCR2LMPatcher,
            )

        if behavior in (
            DeepseekOCR2ConfigBehavior.VISION_EMBEDDINGS,
            DeepseekOCR2ConfigBehavior.VISION_EMBEDDINGS_TILES,
        ):
            return self.__class__(
                self._orig_config,
                task=self.task,
                int_dtype=self.int_dtype,
                float_dtype=self.float_dtype,
                behavior=behavior,
                preprocessors=self._preprocessors,
            )

    def patch_model_for_export(self, model: PreTrainedModel, model_kwargs: Optional[Dict[str, Any]] = None):
        model_kwargs = model_kwargs or {}
        if self._behavior in (
            DeepseekOCR2ConfigBehavior.VISION_EMBEDDINGS,
            DeepseekOCR2ConfigBehavior.VISION_EMBEDDINGS_TILES,
        ):
            return DeepseekOCR2VisionEmbeddingsPatcher(self, model, model_kwargs)
        return super().patch_model_for_export(model, model_kwargs)


@register_in_tasks_manager("gemma3", *["image-text-to-text"], library_name="transformers")
class Gemma3OpenVINOConfig(BaseVLMOpenVINOConfig):
    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: VLMConfigBehavior = VLMConfigBehavior.VISION_EMBEDDINGS,
        preprocessors: Optional[List[Any]] = None,
        **kwargs,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            preprocessors=preprocessors,
        )
        self._orig_config = config
        if self._behavior == VLMConfigBehavior.VISION_EMBEDDINGS and hasattr(config, "vision_config"):
            self._config = config.vision_config
            self._normalized_config = self.NORMALIZED_CONFIG_CLASS(self._config)

    def with_behavior(
        self,
        behavior: Union[str, VLMConfigBehavior],
    ):
        """
        Creates a config for different behaviour.

        Args:
            behavior ([`ConfigBehavior`]):
                The behavior to use for the new instance.
        """
        if isinstance(behavior, str) and not isinstance(behavior, VLMConfigBehavior):
            behavior = VLMConfigBehavior(behavior)

        if behavior == VLMConfigBehavior.LANGUAGE:
            model_type = self._orig_config.text_config.model_type
            return get_vlm_text_generation_config(
                model_type,
                self._orig_config.text_config,
                self.int_dtype,
                self.float_dtype,
                model_patcher=Gemma3LMModelPatcher,
                inputs_update={"token_type_ids": {0: "batch_size", 1: "sequence_length"}},
            )
        return super().with_behavior(behavior)


class Gemma4ConfigBehavior(str, enum.Enum):
    AUDIO_EMBEDDINGS = "audio_embeddings"
    VISION_EMBEDDINGS = "vision_embeddings"
    TEXT_EMBEDDINGS = "text_embeddings"
    LANGUAGE = "language"
    TEXT_EMBEDDINGS_PER_LAYER = "text_embeddings_per_layer"


@register_in_tasks_manager("gemma4", *["image-text-to-text"], library_name="transformers")
class Gemma4OpenVINOConfig(Gemma3OpenVINOConfig):
    MIN_TRANSFORMERS_VERSION = "5.5"
    SUPPORTED_BEHAVIORS = [model_type.value for model_type in Gemma4ConfigBehavior]
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyVisionInputGenerator, DummyTextInputGenerator)

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: Gemma4ConfigBehavior = Gemma4ConfigBehavior.VISION_EMBEDDINGS,
        preprocessors: Optional[List[Any]] = None,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            preprocessors=preprocessors,
            behavior=behavior,
        )
        self._behavior = behavior
        self.SUPPORTED_BEHAVIORS = list(type(self).SUPPORTED_BEHAVIORS)
        audio_config = getattr(config, "audio_config", None)
        if audio_config is None:
            self.SUPPORTED_BEHAVIORS.remove(Gemma4ConfigBehavior.AUDIO_EMBEDDINGS.value)
        if self._behavior == Gemma4ConfigBehavior.VISION_EMBEDDINGS and config.model_type == "gemma4":
            self.DUMMY_INPUT_GENERATOR_CLASSES = (DummyGemma4VisionInputGenerator,)
            # Attach image_seq_length from preprocessor to normalized config so
            # the dummy input generator can compute the correct number of patches.
            # The vision model's pooling uses shape-dependent Python operations baked in
            # during tracing, so the dummy input must match actual inference shapes.
            image_seq_length = None
            if preprocessors is not None:
                for p in preprocessors:
                    if hasattr(p, "image_processor") and hasattr(p.image_processor, "image_seq_length"):
                        image_seq_length = p.image_processor.image_seq_length
                        break
                    if hasattr(p, "image_processor") and hasattr(p.image_processor, "max_soft_tokens"):
                        image_seq_length = p.image_processor.max_soft_tokens
                        break
                if image_seq_length is None:
                    for p in preprocessors:
                        if hasattr(p, "max_soft_tokens"):
                            image_seq_length = p.max_soft_tokens
                            break
                        if hasattr(p, "image_seq_length"):
                            image_seq_length = p.image_seq_length
                            break
            if image_seq_length is not None:
                self._normalized_config.image_seq_length = image_seq_length
        elif (
            self._behavior
            in (
                Gemma4ConfigBehavior.TEXT_EMBEDDINGS,
                Gemma4ConfigBehavior.TEXT_EMBEDDINGS_PER_LAYER,
            )
            and config.model_type == "gemma4"
        ):
            self.DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator,)
            self._config = config.text_config
            self._normalized_config = NormalizedTextConfig(self._config)
        elif self._behavior == Gemma4ConfigBehavior.AUDIO_EMBEDDINGS:
            self.DUMMY_INPUT_GENERATOR_CLASSES = (DummyGemma4AudioInputGenerator,)
            self._config = audio_config
            self._normalized_config = NormalizedConfig(self._config)

    @staticmethod
    def _get_language_model(model):
        if hasattr(model, "language_model"):
            return model.language_model
        if hasattr(model, "model") and hasattr(model.model, "language_model"):
            return model.model.language_model
        raise AttributeError("Gemma3n model does not expose language_model")

    def with_behavior(self, behavior: Union[str, Gemma4ConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, Gemma4ConfigBehavior):
            behavior = Gemma4ConfigBehavior(behavior)

        if behavior == Gemma4ConfigBehavior.LANGUAGE:
            model_type = "gemma4_text"
            inputs_update = {
                "per_layer_inputs": {0: "batch_size", 1: "sequence_length", 2: "num_hidden_layers"},
            }
            if getattr(self._orig_config.get_text_config(), "use_bidirectional_attention", None) == "vision":
                inputs_update["token_type_ids"] = {0: "batch_size", 1: "sequence_length"}
            return get_vlm_text_generation_config(
                model_type,
                self._orig_config.text_config,
                self.int_dtype,
                self.float_dtype,
                model_patcher=Gemma4LMModelPatcher,
                inputs_update=inputs_update,
            )
        if behavior == Gemma4ConfigBehavior.TEXT_EMBEDDINGS_PER_LAYER:
            config = self.__class__(
                self._orig_config,
                task=self.task,
                int_dtype=self.int_dtype,
                float_dtype=self.float_dtype,
                behavior=behavior,
                preprocessors=self._preprocessors,
            )
            return config
        if behavior == Gemma4ConfigBehavior.AUDIO_EMBEDDINGS:
            return self.__class__(
                self._orig_config,
                task=self.task,
                int_dtype=self.int_dtype,
                float_dtype=self.float_dtype,
                behavior=behavior,
                preprocessors=self._preprocessors,
            )
        return super().with_behavior(behavior)

    def get_model_for_behavior(self, model, behavior: Union[str, VLMConfigBehavior]):
        if behavior == Gemma4ConfigBehavior.AUDIO_EMBEDDINGS:

            class AudioEmbeddingsModule(torch.nn.Module):
                def __init__(self, model):
                    super().__init__()
                    self.audio_tower = model.model.audio_tower
                    self.embed_audio = model.model.embed_audio

                def forward(self, input_features: torch.Tensor, input_features_mask: torch.Tensor):
                    audio_outputs = self.audio_tower(input_features, input_features_mask, return_dict=True)
                    audio_features = self.embed_audio(inputs_embeds=audio_outputs.last_hidden_state)
                    audio_mask = getattr(audio_outputs, "attention_mask", None)
                    if audio_mask is None:
                        audio_mask = audio_outputs.audio_mel_mask
                    return audio_features, audio_mask

            audio_embeddings = AudioEmbeddingsModule(model)
            audio_embeddings.config = model.config.audio_config
            return audio_embeddings
        if behavior == Gemma4ConfigBehavior.TEXT_EMBEDDINGS_PER_LAYER:

            class PerLayerInputsModule(torch.nn.Module):
                def __init__(self, language_model, vocab_size_per_layer_input: int, config):
                    super().__init__()
                    self.language_model = language_model
                    self.vocab_size_per_layer_input = vocab_size_per_layer_input
                    self.config = config

                def forward(self, input_ids: torch.Tensor):
                    # 26B-A4B has hidden_size_per_layer_input=0 (PLE disabled)
                    if self.language_model.config.hidden_size_per_layer_input <= 0:
                        return torch.zeros(
                            input_ids.shape[0],
                            input_ids.shape[1],
                            self.language_model.config.num_hidden_layers,
                            0,
                            dtype=torch.float32,
                        )
                    # Replace multimodal token IDs with pad_token_id to match
                    # HF Gemma4Model.forward which uses llm_input_ids where
                    # image/video/audio positions are set to pad_token_id
                    pad_token_id = self.config.text_config.pad_token_id
                    per_layer_inputs_tokens = input_ids.clone()
                    for token_id_attr in ("image_token_id", "video_token_id", "audio_token_id"):
                        token_id = getattr(self.config, token_id_attr, None)
                        if token_id is not None:
                            per_layer_inputs_tokens = torch.where(
                                per_layer_inputs_tokens == token_id,
                                torch.full_like(per_layer_inputs_tokens, pad_token_id),
                                per_layer_inputs_tokens,
                            )
                    per_layer_inputs_mask = torch.logical_and(
                        per_layer_inputs_tokens >= 0,
                        per_layer_inputs_tokens < self.vocab_size_per_layer_input,
                    )
                    per_layer_inputs_tokens = torch.where(
                        per_layer_inputs_mask,
                        per_layer_inputs_tokens,
                        torch.zeros_like(per_layer_inputs_tokens),
                    )
                    per_layer_inputs = self.language_model.get_per_layer_inputs(per_layer_inputs_tokens, None)
                    return per_layer_inputs

            model = PerLayerInputsModule(
                model.model.language_model, model.config.text_config.vocab_size_per_layer_input, model.config
            )
            return model
        if behavior == VLMConfigBehavior.VISION_EMBEDDINGS:
            return model
        if behavior == VLMConfigBehavior.TEXT_EMBEDDINGS:

            class TextEmbeddingsModule(torch.nn.Module):
                def __init__(self, model):
                    super().__init__()
                    self.model = model

                def forward(self, input_ids: torch.Tensor):
                    inputs_embeds = self.model.get_input_embeddings()(input_ids)
                    return inputs_embeds

            text_embedding = TextEmbeddingsModule(model)
            text_embedding.config = model.model.language_model.config
            return text_embedding

        return super().get_model_for_behavior(model, behavior)

    def patch_model_for_export(self, model, model_kwargs=None):
        model_kwargs = model_kwargs or {}
        if self._behavior == Gemma4ConfigBehavior.TEXT_EMBEDDINGS_PER_LAYER:
            return ModelPatcher(self, model, model_kwargs)
        if self._behavior == VLMConfigBehavior.VISION_EMBEDDINGS:
            return Gemma4ImageEmbeddingsModelPatcher(self, model, model_kwargs)
        return super().patch_model_for_export(model, model_kwargs)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior == Gemma4ConfigBehavior.AUDIO_EMBEDDINGS:
            return {
                "input_features": {0: "num_audios", 1: "audio_sequence_length"},
                "input_features_mask": {0: "num_audios", 1: "audio_sequence_length"},
            }
        if self._behavior == Gemma4ConfigBehavior.LANGUAGE:
            return super().inputs
        if self._behavior == Gemma4ConfigBehavior.TEXT_EMBEDDINGS_PER_LAYER:
            return {
                "input_ids": {0: "batch_size", 1: "sequence_length"},
            }
        if self._behavior == Gemma4ConfigBehavior.VISION_EMBEDDINGS:
            return {
                "pixel_values": {0: "batch_size", 1: "num_patches"},
                "image_position_ids": {0: "batch_size", 1: "num_patches"},
            }
        return super().inputs

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior == Gemma4ConfigBehavior.AUDIO_EMBEDDINGS:
            return {
                "last_hidden_state": {0: "num_audios", 1: "audio_output_sequence_length"},
                "attention_mask": {0: "num_audios", 1: "audio_output_sequence_length"},
            }
        if self._behavior == Gemma4ConfigBehavior.TEXT_EMBEDDINGS_PER_LAYER:
            return {"text_embeds_per_layer": {}}
        return super().outputs


@register_in_tasks_manager("gemma3n", *["image-text-to-text"], library_name="transformers")
class Gemma3nOpenVINOConfig(Gemma4OpenVINOConfig):
    MIN_TRANSFORMERS_VERSION = "5.0"
    SUPPORTED_BEHAVIORS = [
        behavior.value for behavior in Gemma4ConfigBehavior if behavior != Gemma4ConfigBehavior.AUDIO_EMBEDDINGS
    ]

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: Gemma4ConfigBehavior = Gemma4ConfigBehavior.VISION_EMBEDDINGS,
        preprocessors: Optional[List[Any]] = None,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            behavior=behavior,
            preprocessors=preprocessors,
        )
        # For VISION_EMBEDDINGS, the vision model contains a reshape that uses
        # vision_soft_tokens_per_image as a fixed constant. The dummy input must
        # produce spatial output matching that value, so we extract image size
        # from the preprocessor to ensure the trace uses the correct dimensions.
        if self._behavior == Gemma4ConfigBehavior.VISION_EMBEDDINGS and config.model_type == "gemma3n":
            image_size = None
            if preprocessors is not None:
                for p in preprocessors:
                    ip = getattr(p, "image_processor", p)
                    size = getattr(ip, "size", None)
                    if size is not None:
                        if isinstance(size, dict):
                            image_size = size.get("height", size.get("shortest_edge"))
                        elif isinstance(size, (int, float)):
                            image_size = int(size)
                        break
            if image_size is not None:
                self._config.image_size = image_size

    def with_behavior(self, behavior: Union[str, Gemma4ConfigBehavior]):
        if behavior == Gemma4ConfigBehavior.LANGUAGE:
            return get_vlm_text_generation_config(
                "gemma3n_text",
                self._orig_config.text_config,
                self.int_dtype,
                self.float_dtype,
                model_patcher=Gemma3nLMModelPatcher,
                inputs_update={"per_layer_inputs": {0: "batch_size", 1: "sequence_length", 2: "num_hidden_layers"}},
            )
        return super().with_behavior(behavior)

    def get_model_for_behavior(self, model, behavior: Union[str, VLMConfigBehavior]):
        if behavior == Gemma4ConfigBehavior.TEXT_EMBEDDINGS_PER_LAYER:
            import torch

            class PerLayerInputsModule(torch.nn.Module):
                def __init__(self, language_model, vocab_size_per_layer_input: int):
                    super().__init__()
                    self.language_model = language_model
                    self.vocab_size_per_layer_input = vocab_size_per_layer_input

                # Original code: https://github.com/huggingface/transformers/blob/v5.0.0/src/transformers/models/gemma3n/modeling_gemma3n.py#L2081-L2089
                # Patching is needed to move the preparation of per_layer_inputs outside the language model's forward,
                # as this part requires input_ids to be passed to forward, while for VLM models we pass only input_embeds.
                def forward(self, input_ids: torch.Tensor):
                    per_layer_inputs_mask = torch.logical_and(
                        input_ids >= 0, input_ids < self.vocab_size_per_layer_input
                    )
                    per_layer_inputs_tokens = torch.where(
                        per_layer_inputs_mask, input_ids, torch.zeros_like(input_ids)
                    )
                    per_layer_inputs = self.language_model.get_per_layer_inputs(per_layer_inputs_tokens)
                    return per_layer_inputs

            model = PerLayerInputsModule(
                self._get_language_model(model), model.config.text_config.vocab_size_per_layer_input
            )
            return model
        if behavior == VLMConfigBehavior.TEXT_EMBEDDINGS:
            import torch

            class TextEmbeddingsModule(torch.nn.Module):
                def __init__(self, model):
                    super().__init__()
                    self.model = model

                def forward(self, input_ids: torch.Tensor):
                    inputs_embeds = self.model.get_input_embeddings()(input_ids)
                    vision_mask = torch.logical_and(
                        input_ids >= self.model.model.embed_vision.vocab_offset,
                        input_ids < self.model.model.embed_audio.vocab_offset,
                    )
                    dummy_vision_token_id = (
                        self.model.model.embed_vision.vocab_offset + self.model.model.embed_vision.vocab_size - 1
                    )
                    vision_input_ids = torch.where(vision_mask, input_ids, dummy_vision_token_id).to(
                        inputs_embeds.device
                    )
                    vision_embeds = self.model.model.embed_vision(input_ids=vision_input_ids)
                    expanded_vision_mask = vision_mask.unsqueeze(-1).expand_as(inputs_embeds)
                    inputs_embeds = torch.where(expanded_vision_mask, vision_embeds, inputs_embeds)

                    return inputs_embeds

            text_embedding = TextEmbeddingsModule(model)
            text_embedding.config = self._get_language_model(model).config
            return text_embedding

        return super().get_model_for_behavior(model, behavior)

    def patch_model_for_export(self, model: Union["PreTrainedModel"], model_kwargs: Optional[Dict[str, Any]] = None):
        model_kwargs = model_kwargs or {}
        if self._behavior == VLMConfigBehavior.VISION_EMBEDDINGS:
            return Gemma3nImageEmbeddingsModelPatcher(self, model, model_kwargs)
        return super().patch_model_for_export(model, model_kwargs)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior == Gemma4ConfigBehavior.VISION_EMBEDDINGS:
            return {"pixel_values": {0: "batch_size", 2: "height", 3: "width"}}
        return super().inputs


class Gemma4UnifiedConfigBehavior(str, enum.Enum):
    AUDIO_EMBEDDINGS = "audio_embeddings"
    LANGUAGE = "language"
    TEXT_EMBEDDINGS = "text_embeddings"
    VISION_EMBEDDINGS = "vision_embeddings"


@register_in_tasks_manager("gemma4_unified", *["image-text-to-text"], library_name="transformers")
class Gemma4UnifiedOpenVINOConfig(Gemma3OpenVINOConfig):
    # gemma4_unified (e.g. google/gemma-4-12B) reuses the gemma3 VLM scaffolding but has an
    # encoder-free vision and audio embedders and no per-layer text embeddings.
    SUPPORTED_BEHAVIORS = [model_type.value for model_type in Gemma4UnifiedConfigBehavior]
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyVisionInputGenerator, DummyTextInputGenerator)
    MIN_TRANSFORMERS_VERSION = "5.10"

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: Gemma4UnifiedConfigBehavior = Gemma4UnifiedConfigBehavior.VISION_EMBEDDINGS,
        preprocessors: Optional[List[Any]] = None,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            preprocessors=preprocessors,
            behavior=behavior,
        )
        self._behavior = behavior
        self.SUPPORTED_BEHAVIORS = list(type(self).SUPPORTED_BEHAVIORS)
        audio_config = getattr(config, "audio_config", None)
        if audio_config is None:
            self.SUPPORTED_BEHAVIORS.remove(Gemma4UnifiedConfigBehavior.AUDIO_EMBEDDINGS.value)
        if self._behavior == VLMConfigBehavior.VISION_EMBEDDINGS:
            self.DUMMY_INPUT_GENERATOR_CLASSES = (DummyGemma4UnifiedVisionInputGenerator,)
            self._config = config.vision_config
            self._normalized_config = self.NORMALIZED_CONFIG_CLASS(self._config)
            # The encoder-free vision embedder pads patches to image_seq_length (max_soft_tokens)
            # merged patches. The dummy input must match the traced inference shapes.
            image_seq_length = None
            if preprocessors is not None:
                for p in preprocessors:
                    image_processor = getattr(p, "image_processor", p)
                    image_seq_length = getattr(image_processor, "image_seq_length", None) or getattr(
                        image_processor, "max_soft_tokens", None
                    )
                    if image_seq_length is not None:
                        break
            if image_seq_length is not None:
                self._normalized_config.image_seq_length = image_seq_length
        elif self._behavior == VLMConfigBehavior.TEXT_EMBEDDINGS:
            self.DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator,)
            self._config = config.text_config
            self._normalized_config = NormalizedTextConfig(self._config)
        elif self._behavior == Gemma4UnifiedConfigBehavior.AUDIO_EMBEDDINGS:
            self.DUMMY_INPUT_GENERATOR_CLASSES = (DummyGemma4UnifiedAudioInputGenerator,)
            self._config = audio_config
            self._normalized_config = NormalizedConfig(self._config)

    def with_behavior(self, behavior: Union[str, Gemma4UnifiedConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, Gemma4UnifiedConfigBehavior):
            behavior = Gemma4UnifiedConfigBehavior(behavior)

        if behavior == VLMConfigBehavior.LANGUAGE:
            inputs_update = {}
            if getattr(self._orig_config.get_text_config(), "use_bidirectional_attention", None) == "vision":
                inputs_update["token_type_ids"] = {0: "batch_size", 1: "sequence_length"}
            return get_vlm_text_generation_config(
                "gemma4_unified_text",
                self._orig_config.text_config,
                self.int_dtype,
                self.float_dtype,
                model_patcher=Gemma4UnifiedLMModelPatcher,
                inputs_update=inputs_update,
            )
        if behavior == Gemma4UnifiedConfigBehavior.AUDIO_EMBEDDINGS:
            return self.__class__(
                self._orig_config,
                task=self.task,
                int_dtype=self.int_dtype,
                float_dtype=self.float_dtype,
                behavior=behavior,
                preprocessors=self._preprocessors,
            )
        return super().with_behavior(behavior)

    def get_model_for_behavior(self, model, behavior: Union[str, Gemma4UnifiedConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, Gemma4UnifiedConfigBehavior):
            behavior = Gemma4UnifiedConfigBehavior(behavior)

        if behavior == VLMConfigBehavior.VISION_EMBEDDINGS:
            return model

        if behavior == VLMConfigBehavior.TEXT_EMBEDDINGS:

            class TextEmbeddingsModule(torch.nn.Module):
                def __init__(self, model):
                    super().__init__()
                    self.model = model

                def forward(self, input_ids: torch.Tensor):
                    return self.model.get_input_embeddings()(input_ids)

            text_embedding = TextEmbeddingsModule(model)
            text_embedding.config = model.model.language_model.config
            return text_embedding

        if behavior == Gemma4UnifiedConfigBehavior.AUDIO_EMBEDDINGS:

            class AudioEmbeddingsModule(torch.nn.Module):
                def __init__(self, model):
                    super().__init__()
                    self.embed_audio = model.model.embed_audio

                def forward(self, input_features: torch.Tensor):
                    return self.embed_audio(inputs_embeds=input_features)

            audio_embeddings = AudioEmbeddingsModule(model)
            audio_embeddings.config = model.config.audio_config
            return audio_embeddings

        return super().get_model_for_behavior(model, behavior)

    def patch_model_for_export(self, model, model_kwargs=None):
        model_kwargs = model_kwargs or {}
        if self._behavior == VLMConfigBehavior.VISION_EMBEDDINGS:
            return Gemma4UnifiedImageEmbeddingsModelPatcher(self, model, model_kwargs)
        return super().patch_model_for_export(model, model_kwargs)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior == Gemma4UnifiedConfigBehavior.AUDIO_EMBEDDINGS:
            return {"input_features": {0: "num_audios", 1: "audio_sequence_length"}}
        if self._behavior == VLMConfigBehavior.VISION_EMBEDDINGS:
            return {
                "pixel_values": {0: "batch_size", 1: "num_patches"},
                "image_position_ids": {0: "batch_size", 1: "num_patches"},
            }
        return super().inputs

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior == Gemma4UnifiedConfigBehavior.AUDIO_EMBEDDINGS:
            return {"last_hidden_state": {0: "num_audios", 1: "audio_sequence_length"}}
        return super().outputs


@register_in_tasks_manager("idefics3", *["image-text-to-text"], library_name="transformers")
class Idefics3OpenVINOConfig(BaseVLMOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyVisionInputGenerator, DummyVisionPositionIdsInputGenerator)
    MAX_TRANSFORMERS_VERSION = "4.57.6"

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: VLMConfigBehavior = VLMConfigBehavior.VISION_EMBEDDINGS,
        preprocessors: Optional[List[Any]] = None,
        **kwargs,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            preprocessors=preprocessors,
        )
        self._orig_config = config
        if self._behavior == VLMConfigBehavior.VISION_EMBEDDINGS and hasattr(config, "vision_config"):
            self._config = config.vision_config
            self._normalized_config = self.NORMALIZED_CONFIG_CLASS(self._config)

    def patch_model_for_export(self, model: PreTrainedModel, model_kwargs: Optional[Dict[str, Any]] = None):
        model_kwargs = model_kwargs or {}
        if self._behavior != VLMConfigBehavior.VISION_EMBEDDINGS:
            return super().patch_model_for_export(model, model_kwargs)
        return Idefics3ImageEmbeddingsModelPatcher(self, model, model_kwargs)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        if not self._behavior == VLMConfigBehavior.VISION_EMBEDDINGS:
            return {}
        return {
            "pixel_values": {0: "batch_size", 2: "height", 3: "width"},
            "patch_attention_mask": {0: "batch_size", 1: "num_height_patches", 2: "num_width_patches"},
            "patch_position_ids": {0: "batch_size", 1: "num_patches"},
        }

    def get_model_for_behavior(self, model, behavior: Union[str, VLMConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, VLMConfigBehavior):
            behavior = VLMConfigBehavior(behavior)

        if behavior == VLMConfigBehavior.LANGUAGE:
            return model

        if behavior == VLMConfigBehavior.VISION_EMBEDDINGS:
            return model.model

        if behavior == VLMConfigBehavior.TEXT_EMBEDDINGS:
            text_embedding = model.model.text_model.get_input_embeddings()
            text_embedding.config = model.model.text_model.config
            return text_embedding


@register_in_tasks_manager("smolvlm", *["image-text-to-text"], library_name="transformers")
class SmolVLMOpenVINOConfig(Idefics3OpenVINOConfig):
    MAX_TRANSFORMERS_VERSION = "4.57.6"


@register_in_tasks_manager(
    "blenderbot",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text2text-generation",
        "text2text-generation-with-past",
    ],
    library_name="transformers",
)
class BlenderbotOpenVINOConfig(BartOpenVINOConfig):
    _MODEL_PATCHER = OVSeq2SeqModelPatcher


@register_in_tasks_manager(
    "blenderbot-small",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text2text-generation",
        "text2text-generation-with-past",
    ],
    library_name="transformers",
)
class BlenderbotSmallOpenVINOConfig(BartOpenVINOConfig):
    _MODEL_PATCHER = OVSeq2SeqModelPatcher


@register_in_tasks_manager(
    "pegasus",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text2text-generation",
        "text2text-generation-with-past",
    ],
    library_name="transformers",
)
class PegasusOpenVINOConfig(BartOpenVINOConfig):
    _MODEL_PATCHER = OVSeq2SeqModelPatcher


@register_in_tasks_manager(
    "marian",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
        "text-generation",
        "text-generation-with-past",
        "text2text-generation",
        "text2text-generation-with-past",
    ],
    library_name="transformers",
)
class MarianOpenVINOConfig(BartOpenVINOConfig):
    _MODEL_PATCHER = OVSeq2SeqModelPatcher
    MAX_TRANSFORMERS_VERSION = "4.57.6"


class SpeechT5ConfigBehavior(str, enum.Enum):
    ENCODER = "encoder"
    DECODER = "decoder"
    POSTNET = "postnet"
    VOCODER = "vocoder"


@register_in_tasks_manager(
    "speecht5",
    *["text-to-audio", "text-to-audio-with-past"],
    library_name="transformers",
)
class SpeechT5OpenVINOConfig(OpenVINOSeq2SeqConfigWithPast):
    DUMMY_INPUT_GENERATOR_CLASSES = (
        DummyTextInputGenerator,
        DummySeq2SeqPastKeyValuesGenerator,
        DummySpeechT5InputGenerator,
    )
    _MODEL_PATCHER = SpeechT5ModelPatcher

    NORMALIZED_CONFIG_CLASS = NormalizedSeq2SeqConfig.with_args(
        hidden_size="hidden_size",
        num_attention_heads="encoder_attention_heads",
        encoder_num_layers="encoder_layers",
        decoder_num_layers="decoder_layers",
        allow_new=True,
    )
    DUMMY_PKV_GENERATOR_CLASS = DummySeq2SeqPastKeyValuesGenerator
    VARIANTS = {  # noqa: RUF012
        "with-past": "The export follows the Transformers implementation using the KV cache.",
        "without-past": "The same as `with-past`, just without KV cache support.",
    }
    DEFAULT_VARIANT = "with-past"

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "text-to-audio",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        use_past: bool = True,
        use_past_in_inputs: bool = True,
        behavior: SpeechT5ConfigBehavior = SpeechT5ConfigBehavior.ENCODER,
        preprocessors: Optional[List[Any]] = None,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            use_past=use_past,
            use_past_in_inputs=use_past_in_inputs,
            behavior=behavior,
            preprocessors=preprocessors,
        )

        self.is_postnet_and_vocoder = False

    def add_past_key_values(self, inputs_or_outputs: Dict[str, Dict[int, str]], direction: str):
        if direction not in ["inputs", "outputs"]:
            raise ValueError(f'direction must either be "inputs" or "outputs", but {direction} was given')

        if direction == "inputs":
            decoder_sequence_name = "past_decoder_sequence_length"
            name = "past_key_values"
        else:
            decoder_sequence_name = "past_decoder_sequence_length + 1"
            name = "present"

        for i in range(self._normalized_config.decoder_num_layers):
            inputs_or_outputs[f"{name}.{i}.decoder.key"] = {0: "batch_size", 2: decoder_sequence_name}
            inputs_or_outputs[f"{name}.{i}.decoder.value"] = {0: "batch_size", 2: decoder_sequence_name}
            inputs_or_outputs[f"{name}.{i}.encoder.key"] = {0: "batch_size", 2: "encoder_sequence_length_out"}
            inputs_or_outputs[f"{name}.{i}.encoder.value"] = {0: "batch_size", 2: "encoder_sequence_length_out"}

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        common_inputs = {}
        if self._behavior is SpeechT5ConfigBehavior.ENCODER:
            common_inputs["input_ids"] = {0: "batch_size", 1: "encoder_sequence_length"}
        elif self._behavior is SpeechT5ConfigBehavior.DECODER:
            common_inputs["inputs_embeds"] = {0: "batch_size", 1: "decoder_sequence_length"}
            common_inputs["speaker_embeddings"] = {0: "batch_size"}
            common_inputs["encoder_hidden_states"] = {0: "batch_size", 1: "encoder_sequence_length"}
            common_inputs["encoder_attention_mask"] = {0: "batch_size", 1: "encoder_sequence_length"}
            if self.variant == "with-past" and self.use_past_in_inputs:
                self.add_past_key_values(common_inputs, direction="inputs")
        elif self._behavior is SpeechT5ConfigBehavior.POSTNET:
            common_inputs["raw_spectrogram"] = {0: "n_spectrums", 1: "batch_size"}
        elif self._behavior is SpeechT5ConfigBehavior.VOCODER:
            common_inputs["spectrogram"] = {0: "batch_size", 1: "n_spectrums"}
        else:
            raise ValueError(
                "self._behavior is neither encoder, decoder, postnet, or vocoder. This should not happen."
            )

        return common_inputs

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        common_outputs = {}
        if self._behavior == SpeechT5ConfigBehavior.ENCODER:
            common_outputs = {
                "last_hidden_state": {1: "encoder_sequence_length"},
                "encoder_attention_mask": {1: "encoder_sequence_length"},
            }
        elif self._behavior is SpeechT5ConfigBehavior.DECODER:
            common_outputs["output_sequence_out"] = {1: "decoder_sequence_length + 1"}
            common_outputs["spectrum"] = {}  # No dynamic shape here.
            common_outputs["prob"] = {}  # No dynamic shape here.
            if self.variant == "with-past" and self.use_past:
                self.add_past_key_values(common_outputs, direction="outputs")
        elif self._behavior is SpeechT5ConfigBehavior.POSTNET:
            common_outputs["postnet_spectrogram"] = {}
        elif self._behavior is SpeechT5ConfigBehavior.VOCODER:
            common_outputs["waveform"] = {}
        return common_outputs

    def with_behavior(
        self,
        behavior: Union[str, SpeechT5ConfigBehavior],
    ):
        """
        Creates a config for different behaviour.
        """
        if isinstance(behavior, str) and not isinstance(behavior, SpeechT5ConfigBehavior):
            behavior = SpeechT5ConfigBehavior(behavior)

        if behavior == SpeechT5ConfigBehavior.ENCODER:
            return self.__class__(
                self._config,
                use_past=False,
                use_past_in_inputs=False,
                behavior=behavior,
            )
        elif behavior == SpeechT5ConfigBehavior.DECODER:
            return self.__class__(
                self._config,
                use_past=True,
                use_past_in_inputs=True,
                behavior=behavior,
            )
        elif behavior == SpeechT5ConfigBehavior.POSTNET:
            return self.__class__(
                self._config,
                use_past=False,
                use_past_in_inputs=False,
                behavior=behavior,
            )
        elif behavior == SpeechT5ConfigBehavior.VOCODER:
            return self.__class__(
                self._config,
                use_past=False,
                use_past_in_inputs=False,
                behavior=behavior,
            )
        else:
            raise ValueError(
                "self._behavior is neither encoder, decoder, postnet, or vocoder. This should not happen."
            )

    def overwrite_shape_and_generate_input(
        self, dummy_input_gen: DummyInputGenerator, input_name: str, framework: str, input_shapes: dict
    ):
        dummy_input_gen.batch_size = 1
        dummy_input = dummy_input_gen.generate(
            input_name, framework=framework, int_dtype=self.int_dtype, float_dtype=self.float_dtype
        )
        return dummy_input


@register_in_tasks_manager(
    "llama4_text", *["text-generation", "text-generation-with-past"], library_name="transformers"
)
class Llama4TextOpenVINOConfig(LlamaOpenVINOConfig):
    MAX_TRANSFORMERS_VERSION = "4.57.6"
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, GemmaDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = GemmaDummyPastKeyValuesGenerator
    _MODEL_PATCHER = Llama4TextModelPatcher


@register_in_tasks_manager(
    "llama4", *["image-text-to-text", "text-generation", "text-generation-with-past"], library_name="transformers"
)
class Llama4OpenVINOConfig(GotOCR2OpenVINOConfig):
    MAX_TRANSFORMERS_VERSION = "4.57.6"

    def patch_model_for_export(self, model: PreTrainedModel, model_kwargs: Optional[Dict[str, Any]] = None):
        model_kwargs = model_kwargs or {}
        if self._behavior != VLMConfigBehavior.VISION_EMBEDDINGS:
            return super().patch_model_for_export(model, model_kwargs)
        return Llama4ImageEmbeddingsModelPatcher(self, model, model_kwargs)


@register_in_tasks_manager(
    "falcon_mamba", *["text-generation", "text-generation-with-past"], library_name="transformers"
)
@register_in_tasks_manager("mamba", *["text-generation", "text-generation-with-past"], library_name="transformers")
class MambaOpenVINOConfig(TextDecoderOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, MambaCacheDummyInputGenerator)
    DUMMY_PKV_GENERATOR_CLASS = MambaCacheDummyInputGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    MAX_TRANSFORMERS_VERSION = "5.3.0"
    _MODEL_PATCHER = MambaPatcher

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        common_inputs = {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "cache_position": {0: "cache_sequence_length"},
        }
        if self.use_past_in_inputs:
            self.add_past_key_values(common_inputs, direction="inputs")
        return common_inputs

    def add_past_key_values(self, inputs_or_outputs: Dict[str, Dict[int, str]], direction: str):
        """
        Fills `input_or_outputs` mapping with past_key_values dynamic axes considering the direction.

        Args:
            inputs_or_outputs (`Dict[str, Dict[int, str]]`):
                The mapping to fill.
            direction (`str`):
                either "inputs" or "outputs", it specifies whether `input_or_outputs` is the input mapping or the
                output mapping, this is important for axes naming.
        """
        if direction not in ["inputs", "outputs"]:
            raise ValueError(f'direction must either be "inputs" or "outputs", but {direction} was given')

        if direction == "inputs":
            ssm_conv_states_name = "cache_params.past"
        else:
            ssm_conv_states_name = "cache_params.present"

        for i in range(self._normalized_config.num_layers):
            # [batch_size, d_state, d_model]
            inputs_or_outputs[f"{ssm_conv_states_name}.ssm.{i}"] = {0: "batch_size"}
            # [batch_size, conv_kernel_size - 1, d_model]
            inputs_or_outputs[f"{ssm_conv_states_name}.conv.{i}"] = {0: "batch_size"}

    def generate_dummy_inputs(self, framework: str = "pt", **kwargs):
        # need to override `generate_dummy_inputs` since mamba model has other states: ssm_states and conv_states
        # which we separate and call them as past_ssm_states and past_conv_states
        dummy_inputs_generators = self._create_dummy_input_generator_classes(**kwargs)

        dummy_inputs = {}
        input_names = [key for key in self.inputs.keys() if not key.startswith("cache_params")]
        if self.use_past_in_inputs:
            input_names.extend(["cache_params"])

        for input_name in input_names:
            input_was_inserted = False
            for dummy_input_gen in dummy_inputs_generators:
                if dummy_input_gen.supports_input(input_name):
                    dummy_inputs[input_name] = self.overwrite_shape_and_generate_input(
                        dummy_input_gen,
                        input_name,
                        framework,
                        input_shapes=kwargs,
                    )
                    input_was_inserted = True
                    break
            if not input_was_inserted:
                raise RuntimeError(
                    f'Could not generate dummy input for "{input_name}". Try adding a proper dummy input generator to the model OpenVINO config.'
                )

        return dummy_inputs


@register_in_tasks_manager(
    "gpt2",
    *[
        "text-generation",
        "text-generation-with-past",
        "feature-extraction",
        "feature-extraction-with-past",
        "text-classification",
        "token-classification",
    ],
    library_name="transformers",
)
class GPT2OpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig.with_args(num_layers="n_layer", num_attention_heads="n_head")
    _MODEL_PATCHER = OVDecoderModelPatcher


@register_in_tasks_manager(
    "vision-encoder-decoder",
    *[
        "image-to-text",
        "image-to-text-with-past",
        "document-question-answering",
        "document-question-answering-with-past",
    ],
)
class VisionEncoderDecoderOpenVINOConfig(EncoderDecoderBaseOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedEncoderDecoderConfig
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyVisionInputGenerator, DummyVisionEncoderDecoderPastKeyValuesGenerator)
    _MODEL_PATCHER = OVSeq2SeqModelPatcher

    @property
    def inputs(self) -> dict:
        common_inputs = {}

        if self._behavior in {ConfigBehavior.ENCODER, ConfigBehavior.MONOLITH}:
            common_inputs["pixel_values"] = {0: "batch_size", 1: "num_channels", 2: "height", 3: "width"}
        else:
            common_inputs["encoder_outputs"] = {0: "batch_size", 1: "encoder_sequence_length"}

        if self._behavior in {ConfigBehavior.DECODER, ConfigBehavior.MONOLITH}:
            common_inputs["decoder_input_ids"] = {0: "batch_size", 1: "decoder_sequence_length"}
            if self.use_past_in_inputs:
                self.add_past_key_values(common_inputs, direction="inputs")

        return common_inputs

    @property
    def outputs(self) -> dict:
        if self._behavior == ConfigBehavior.ENCODER:
            return self._encoder_ov_config.outputs
        else:
            return super().outputs


@register_in_tasks_manager("zamba2", *["text-generation", "text-generation-with-past"], library_name="transformers")
class Zamba2OpenVINOConfig(MambaOpenVINOConfig):
    PAD_ATTENTION_MASK_TO_PAST = False
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, Zamba2DummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = Zamba2DummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    MAX_TRANSFORMERS_VERSION = "4.57.6"
    # MIN_TRANSFORMERS_VERSION = "5.2.0"
    _MODEL_PATCHER = Zamba2ModelPatcher

    def add_past_key_values(self, inputs_or_outputs: Dict[str, Dict[int, str]], direction: str):
        if direction not in ["inputs", "outputs"]:
            raise ValueError(f'direction must either be "inputs" or "outputs", but {direction} was given')

        if direction == "inputs":
            decoder_sequence_name = "past_sequence_length"
            cache_name_prefix = "cache_params.past"
        else:
            decoder_sequence_name = "past_sequence_length + sequence_length"
            cache_name_prefix = "cache_params.present"

        for i in range(self._normalized_config.num_layers):
            # [batch_size, conv_kernel_size - 1, d_model]
            inputs_or_outputs[f"{cache_name_prefix}.conv.{i}"] = {0: "batch_size"}
            # [batch_size, d_state, d_model]
            inputs_or_outputs[f"{cache_name_prefix}.ssm.{i}"] = {0: "batch_size"}

        for i in range(len(self._normalized_config.hybrid_layer_ids)):
            inputs_or_outputs[f"{cache_name_prefix}.key.{i}"] = {0: "batch_size", 2: decoder_sequence_name}
            inputs_or_outputs[f"{cache_name_prefix}.value.{i}"] = {0: "batch_size", 2: decoder_sequence_name}

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        common_inputs = {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
        }
        if self.use_past_in_inputs:
            self.add_past_key_values(common_inputs, direction="inputs")
        return common_inputs


@register_in_tasks_manager(
    "lfm2",
    *[
        "text-generation",
        "text-generation-with-past",
    ],
    library_name="transformers",
)
class LFM2OpenVINOConfig(MambaOpenVINOConfig):
    MAX_TRANSFORMERS_VERSION = "5.4.0"
    _MODEL_PATCHER = Lfm2ModelPatcher
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, Lfm2DummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = Lfm2DummyPastKeyValuesGenerator

    def add_past_key_values(self, inputs_or_outputs: Dict[str, Dict[int, str]], direction: str):
        if direction not in ["inputs", "outputs"]:
            raise ValueError(f'direction must either be "inputs" or "outputs", but {direction} was given')

        if direction == "inputs":
            decoder_sequence_name = "past_sequence_length"
            cache_name_prefix = "cache_params.past"
        else:
            decoder_sequence_name = "past_sequence_length + sequence_length"
            cache_name_prefix = "cache_params.present"

        self.num_conv_layers = self._normalized_config.layer_types.count("conv")
        self.num_atten_layers = self._normalized_config.layer_types.count("full_attention")

        for i in range(self.num_conv_layers):
            inputs_or_outputs[f"{cache_name_prefix}.conv.{i}"] = {0: "batch_size"}

        for i in range(self.num_atten_layers):
            inputs_or_outputs[f"{cache_name_prefix}.key.{i}"] = {0: "batch_size", 2: decoder_sequence_name}
            inputs_or_outputs[f"{cache_name_prefix}.value.{i}"] = {0: "batch_size", 2: decoder_sequence_name}

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        common_inputs = {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
        }
        if self.use_past_in_inputs:
            self.add_past_key_values(common_inputs, direction="inputs")
        return common_inputs


@register_in_tasks_manager(
    "granitemoehybrid", *["text-generation", "text-generation-with-past"], library_name="transformers"
)
class GraniteMoeHybridOpenVINOConfig(MambaOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, Zamba2DummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = Zamba2DummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = GraniteMoeHybridModelPatcher
    MIN_TRANSFORMERS_VERSION = "5.5.0"
    # `MambaOpenVINOConfig` caps transformers at 5.3.0 for the plain `mamba`/`falcon_mamba`
    # models; GraniteMoeHybrid export and inference are validated on newer versions, so drop
    # the inherited cap here.
    MAX_TRANSFORMERS_VERSION = None

    def add_past_key_values(self, inputs_or_outputs: Dict[str, Dict[int, str]], direction: str):
        if direction not in ["inputs", "outputs"]:
            raise ValueError(f'direction must either be "inputs" or "outputs", but {direction} was given')

        if direction == "inputs":
            decoder_sequence_name = "past_sequence_length"
            cache_name_prefix = "cache_params.past"
        else:
            decoder_sequence_name = "past_sequence_length + sequence_length"
            cache_name_prefix = "cache_params.present"

        self.num_mamba_layers = self._normalized_config.layer_types.count(GRANITEMOEHYBRID_MAMBA_LAYER_TYPE)
        self.num_attention_layers = self._normalized_config.layer_types.count(GRANITEMOEHYBRID_ATTENTION_LAYER_TYPE)
        for i in range(self.num_mamba_layers):
            # [batch_size, conv_kernel_size - 1, d_model]
            inputs_or_outputs[f"{cache_name_prefix}.conv.{i}"] = {0: "batch_size"}
            # [batch_size, d_state, d_model]
            inputs_or_outputs[f"{cache_name_prefix}.ssm.{i}"] = {0: "batch_size"}

        for i in range(self.num_attention_layers):
            inputs_or_outputs[f"{cache_name_prefix}.key.{i}"] = {0: "batch_size", 2: decoder_sequence_name}
            inputs_or_outputs[f"{cache_name_prefix}.value.{i}"] = {0: "batch_size", 2: decoder_sequence_name}

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        common_inputs = {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
        }
        if self.use_past_in_inputs:
            common_inputs["attention_mask"] = {0: "batch_size", 1: "past_sequence_length + sequence_length"}
            self.add_past_key_values(common_inputs, direction="inputs")
        else:
            common_inputs["attention_mask"] = {0: "batch_size", 1: "sequence_length"}
        return common_inputs


@register_in_tasks_manager(
    "nemotron_h", *["text-generation", "text-generation-with-past"], library_name="transformers"
)
class NemotronHOpenVINOConfig(GraniteMoeHybridOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, NemotronHDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = NemotronHDummyPastKeyValuesGenerator
    _MODEL_PATCHER = NemotronHModelPatcher
    # first transformers release with native NemotronH MLP layers, used by the dense Nemotron-H models
    MIN_TRANSFORMERS_VERSION = "5.6.0"

    def __init__(self, config: PretrainedConfig, *args, **kwargs):
        # the MoE experts are exported with grouped MatMul, which needs torch.nn.functional.grouped_mm
        if is_torch_version("<", "2.10.0"):
            raise ValueError(
                f"NemotronH export requires torch >= 2.10.0, but torch {torch.__version__} is installed. "
                "Please upgrade torch."
            )
        super().__init__(config, *args, **kwargs)


@register_in_tasks_manager("audio-spectrogram-transformer", *["feature-extraction", "audio-classification"])
class ASTOpenVINOConfig(OpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedConfig.with_args(
        num_mel_bins="num_mel_bins", max_length="max_length", allow_new=True
    )
    DUMMY_INPUT_GENERATOR_CLASSES = (ASTDummyAudioInputGenerator,)

    @property
    def inputs(self) -> dict:
        return {"input_values": {0: "batch_size"}}


@register_in_tasks_manager(
    "afmoe",
    *[
        "text-generation",
        "text-generation-with-past",
    ],
    library_name="transformers",
)
class AfmoeOpenVINOConfig(LlamaOpenVINOConfig):
    _MODEL_PATCHER = AfmoeModelPatcher


@register_in_tasks_manager("olmo2", *COMMON_TEXT_GENERATION_TASKS, library_name="transformers")
class Olmo2OOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, MistralDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = MistralDummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig


@register_in_tasks_manager("opt", *[*COMMON_TEXT_GENERATION_TASKS, "text-classification", "question-answering"])
class OPTOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig


@register_in_tasks_manager(
    "gpt_bigcode", *[*COMMON_TEXT_GENERATION_TASKS, "text-classification", "token-classification"]
)
class GPTBigCodeOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, GPTBigCodeDummyPastKeyValuesGenerator)
    NORMALIZED_CONFIG_CLASS = NormalizedConfigManager.get_normalized_config_class("gpt_bigcode")
    DUMMY_PKV_GENERATOR_CLASS = GPTBigCodeDummyPastKeyValuesGenerator


class _Pix2StructNormalizedConfig(NormalizedSeq2SeqConfig):
    ENCODER_NUM_LAYERS = "vision_config.num_hidden_layers"
    DECODER_NUM_LAYERS = "text_config.num_layers"
    ENCODER_NUM_ATTENTION_HEADS = "vision_config.num_attention_heads"
    DECODER_NUM_ATTENTION_HEADS = "text_config.num_heads"
    HIDDEN_SIZE = "text_config.hidden_size"
    VOCAB_SIZE = "text_config.vocab_size"


@register_in_tasks_manager(
    "pix2struct",
    *[
        "image-to-text",
        "image-to-text-with-past",
    ],
)
class Pix2StructOpenVINOConfig(OpenVINOSeq2SeqConfigWithPast):
    PAD_ATTENTION_MASK_TO_PAST = True
    NORMALIZED_CONFIG_CLASS = _Pix2StructNormalizedConfig
    DUMMY_INPUT_GENERATOR_CLASSES = (
        DummyTextInputGenerator,
        DummySeq2SeqDecoderTextInputGenerator,
        DummySeq2SeqPastKeyValuesGenerator,
        DummyPix2StructInputGenerator,
    )
    _MODEL_PATCHER = OVSeq2SeqModelPatcher

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @property
    def inputs(self):
        common_inputs = {}

        if self._behavior in {ConfigBehavior.ENCODER, ConfigBehavior.MONOLITH}:
            common_inputs["flattened_patches"] = {0: "batch_size"}
        else:
            common_inputs["encoder_outputs"] = {0: "batch_size"}
        common_inputs["attention_mask"] = {0: "batch_size"}

        if self._behavior in {ConfigBehavior.DECODER, ConfigBehavior.MONOLITH}:
            common_inputs["decoder_input_ids"] = {0: "batch_size", 1: "decoder_sequence_length"}
            if self.use_past_in_inputs:
                self.add_past_key_values(common_inputs, direction="inputs")
                decoder_attention_mask_dim = "past_decoder_sequence_length + decoder_sequence_length"
            else:
                decoder_attention_mask_dim = "decoder_sequence_length"
            common_inputs["decoder_attention_mask"] = {0: "batch_size", 1: decoder_attention_mask_dim}

        return common_inputs

    @property
    def outputs(self) -> dict:
        common_outputs = super().outputs
        if self._behavior in {ConfigBehavior.ENCODER, ConfigBehavior.MONOLITH}:
            if self._behavior is ConfigBehavior.MONOLITH:
                output_name = "encoder_last_hidden_state"
            else:
                output_name = "last_hidden_state"
            common_outputs[output_name] = {0: "batch_size"}  # Remove unnecessary dynamic axis.

        return common_outputs

    def _create_dummy_input_generator_classes(self, **kwargs):
        if self._preprocessors is None or len(self._preprocessors) < 2:
            raise ValueError(
                f"Preprocessors for pix2struct need to be available for the OpenVINO export to infer input static shapes. Got: {self._preprocessors}"
            )

        dummy_inputs_generators = []
        dummy_inputs_generators.append(
            self.DUMMY_INPUT_GENERATOR_CLASSES[0](self.task, self._normalized_config, **kwargs)
        )
        encoder_sequence_length = self._preprocessors[1].image_processor.max_patches
        kwargs["preprocessors"] = self._preprocessors
        for cls_ in self.DUMMY_INPUT_GENERATOR_CLASSES[1:]:
            dummy_inputs_generators.append(
                cls_(self.task, self._normalized_config, encoder_sequence_length=encoder_sequence_length, **kwargs)
            )

        return dummy_inputs_generators

    def overwrite_shape_and_generate_input(self, dummy_input_gen, input_name: str, framework: str, input_shapes: dict):
        if self._preprocessors is None or len(self._preprocessors) < 2:
            raise ValueError(
                f"Preprocessors for pix2struct need to be available for the OpenVINO export to infer input static shapes. Got: {self._preprocessors}"
            )

        if input_name in ["encoder_outputs", "attention_mask"]:
            original_seq_length = dummy_input_gen.sequence_length
            dummy_input_gen.sequence_length = self._preprocessors[1].image_processor.max_patches
            dummy_input = dummy_input_gen.generate(
                input_name, framework=framework, int_dtype=self.int_dtype, float_dtype=self.float_dtype
            )
            dummy_input_gen.sequence_length = original_seq_length
        else:
            dummy_input = super().overwrite_shape_and_generate_input(
                dummy_input_gen, input_name, framework, input_shapes
            )

        return dummy_input


@register_in_tasks_manager("bert", *COMMON_TEXT_TASKS)
class BertOpenVINOConfig(TextEncoderOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig

    @property
    def inputs(self) -> dict:
        if self.task == "multiple-choice":
            dynamic_axis = {0: "batch_size", 1: "num_choices", 2: "sequence_length"}
        else:
            dynamic_axis = {0: "batch_size", 1: "sequence_length"}
        return {
            "input_ids": dynamic_axis,
            "attention_mask": dynamic_axis,
            "token_type_ids": dynamic_axis,
        }


@register_in_tasks_manager("albert", *COMMON_TEXT_TASKS)
class AlbertOpenVINOConfig(BertOpenVINOConfig):
    pass


@register_in_tasks_manager("nystromformer", *COMMON_TEXT_TASKS)
class NystromformerOpenVINOConfig(BertOpenVINOConfig):
    MAX_TRANSFORMERS_VERSION = "4.50.3"


@register_in_tasks_manager("convbert", *COMMON_TEXT_TASKS)
class ConvBertOpenVINOConfig(BertOpenVINOConfig):
    pass


@register_in_tasks_manager("electra", *COMMON_TEXT_TASKS)
class ElectraOpenVINOConfig(BertOpenVINOConfig):
    pass


@register_in_tasks_manager("roformer", *COMMON_TEXT_TASKS)
class RoFormerOpenVINOConfig(BertOpenVINOConfig):
    pass


@register_in_tasks_manager("squeezebert", *COMMON_TEXT_TASKS)
class SqueezeBertOpenVINOConfig(BertOpenVINOConfig):
    pass


@register_in_tasks_manager("mobilebert", *COMMON_TEXT_TASKS)
class MobileBertOpenVINOConfig(BertOpenVINOConfig):
    pass


@register_in_tasks_manager("xlm", *COMMON_TEXT_TASKS)
class XLMOpenVINOConfig(BertOpenVINOConfig):
    MAX_TRANSFORMERS_VERSION = "4.57.6"


@register_in_tasks_manager("distilbert", *COMMON_TEXT_TASKS)
class DistilBertOpenVINOConfig(TextEncoderOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig

    @property
    def inputs(self) -> dict:
        if self.task == "multiple-choice":
            dynamic_axis = {0: "batch_size", 1: "num_choices", 2: "sequence_length"}
        else:
            dynamic_axis = {0: "batch_size", 1: "sequence_length"}
        return {"input_ids": dynamic_axis, "attention_mask": dynamic_axis}


@register_in_tasks_manager("xlm-roberta", *COMMON_TEXT_TASKS)
class XLMRobertaOpenVINOConfig(DistilBertOpenVINOConfig):
    pass


@register_in_tasks_manager("roberta", *COMMON_TEXT_TASKS)
class RobertaOpenVINOConfig(DistilBertOpenVINOConfig):
    pass


@register_in_tasks_manager("camembert", *COMMON_TEXT_TASKS)
class CamembertOpenVINOConfig(DistilBertOpenVINOConfig):
    pass


@register_in_tasks_manager(
    "eurobert",
    *["feature-extraction", "fill-mask", "text-classification", "token-classification"],
)
class EuroBertOpenVINOConfig(DistilBertOpenVINOConfig):
    # EuroBERT is natively available in transformers starting with 5.3. The model takes `input_ids` and
    # `attention_mask` only (default `position_ids` are built in the forward pass), same contract as DistilBert.
    MIN_TRANSFORMERS_VERSION = "5.3"


@register_in_tasks_manager("flaubert", *COMMON_TEXT_TASKS)
class FlaubertOpenVINOConfig(BertOpenVINOConfig):
    MAX_TRANSFORMERS_VERSION = "4.57.6"


@register_in_tasks_manager(
    "deberta",
    *["feature-extraction", "fill-mask", "text-classification", "token-classification", "question-answering"],
)
class DebertaOpenVINOConfig(BertOpenVINOConfig):
    @property
    def inputs(self) -> dict:
        common_inputs = super().inputs
        if self._config.type_vocab_size == 0:
            common_inputs.pop("token_type_ids")
        return common_inputs


@register_in_tasks_manager("deberta-v2", *COMMON_TEXT_TASKS)
class DebertaV2OpenVINOConfig(DebertaOpenVINOConfig):
    pass


@register_in_tasks_manager("hubert", *["feature-extraction", "automatic-speech-recognition", "audio-classification"])
class HubertOpenVINOConfig(AudioOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedConfig

    @property
    def outputs(self) -> dict:
        outputs = super().outputs

        # Hubert output formula adapted from:
        # https://github.com/huggingface/transformers/blob/v4.55.2/src/transformers/models/hubert/modeling_hubert.py#L721
        if self.task == "automatic-speech-recognition":
            sequence_length = "sequence_length"
            for kernel_size, stride in zip(self._config.conv_kernel, self._config.conv_stride):
                sequence_length = f"( {sequence_length} - {kernel_size} ) // {stride} + 1"
            outputs["logits"] = {0: "batch_size", 1: sequence_length}

        return outputs


@register_in_tasks_manager(
    "data2vec-audio",
    *[
        "feature-extraction",
        "automatic-speech-recognition",
        "audio-classification",
        "audio-frame-classification",
        "audio-xvector",
    ],
)
class Data2VecAudioOpenVINOConfig(HubertOpenVINOConfig):
    pass


@register_in_tasks_manager("data2vec-text", *COMMON_TEXT_TASKS)
class Data2VecTextOpenVINOConfig(DistilBertOpenVINOConfig):
    MAX_TRANSFORMERS_VERSION = "4.57.6"


@register_in_tasks_manager("vit", *["feature-extraction", "image-classification", "masked-im"])
class ViTOpenVINOConfig(VisionOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedVisionConfig

    @property
    def inputs(self) -> dict:
        return {"pixel_values": {0: "batch_size", 2: "height", 3: "width"}}

    @property
    def outputs(self) -> dict:
        common_outputs = super().outputs

        if self.task == "feature-extraction":
            common_outputs["last_hidden_state"] = {0: "batch_size"}

        return common_outputs


@register_in_tasks_manager("data2vec-vision", *["feature-extraction", "image-classification"])
class Data2VecVisionOpenVINOConfig(ViTOpenVINOConfig):
    pass


@register_in_tasks_manager("perceiver", *["fill-mask", "text-classification", "image-classification"])
class PerceiverOpenVINOConfig(TextAndVisionOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    DUMMY_INPUT_GENERATOR_CLASSES = (
        PerceiverDummyInputGenerator,
        *TextAndVisionOpenVINOConfig.DUMMY_INPUT_GENERATOR_CLASSES,
    )

    def __init__(
        self,
        config,
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        preprocessors=None,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            preprocessors=preprocessors,
        )
        self.is_generating_dummy_inputs = False

    @property
    def inputs_name(self):
        if self.is_generating_dummy_inputs:
            if self.task in ["fill-mask", "text-classification"]:
                return "input_ids"
            else:
                return "pixel_values"
        else:
            return "inputs"

    @property
    def inputs(self) -> dict:
        if self.inputs_name in ["input_ids", "inputs"]:
            dynamic_axis = {0: "batch_size", 1: "sequence_length"}
            return {
                "input_ids": dynamic_axis,
                "attention_mask": dynamic_axis,
            }
        else:
            dynamic_axis = {0: "batch_size", 1: "sequence_length", 2: "width", 3: "height"}
            return {
                "pixel_values": dynamic_axis,
            }

    @property
    def outputs(self) -> dict:
        outputs = super().outputs

        if "logits" in outputs:
            outputs["logits"] = {0: "batch_size"}

        return outputs

    def generate_dummy_inputs(self, framework: str = "pt", **kwargs):
        self.is_generating_dummy_inputs = True
        dummy_inputs = super().generate_dummy_inputs(framework=framework, **kwargs)
        dummy_inputs[self.inputs_name] = dummy_inputs.pop(self.inputs_name)
        return dummy_inputs


@register_in_tasks_manager("esm", *["feature-extraction", "fill-mask", "text-classification", "token-classification"])
class EsmOpenVINOConfig(TextEncoderOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig

    @property
    def inputs(self) -> dict:
        dynamic_axis = {0: "batch_size", 1: "sequence_length"}
        return {
            "input_ids": dynamic_axis,
            "attention_mask": dynamic_axis,
        }


@register_in_tasks_manager("mpnet", *COMMON_TEXT_TASKS)
class MPNetOpenVINOConfig(DistilBertOpenVINOConfig):
    pass


@register_in_tasks_manager("beit", *["feature-extraction", "image-classification"])
class BeitOpenVINOConfig(ViTOpenVINOConfig):
    pass


@register_in_tasks_manager("deit", *["feature-extraction", "image-classification", "masked-im"])
class DeiTOpenVINOConfig(ViTOpenVINOConfig):
    pass


@register_in_tasks_manager("levit", *["feature-extraction", "image-classification"])
class LevitOpenVINOConfig(ViTOpenVINOConfig):
    pass


@register_in_tasks_manager("mobilevit", *["feature-extraction", "image-classification", "image-segmentation"])
class MobileViTOpenVINOConfig(ViTOpenVINOConfig):
    pass


@register_in_tasks_manager("mobilenet_v1", *["feature-extraction", "image-classification"])
class MobileNetV1OpenVINOConfig(ViTOpenVINOConfig):
    @property
    def inputs(self) -> dict:
        return {"pixel_values": {0: "batch_size"}}


@register_in_tasks_manager("mobilenet_v2", *["feature-extraction", "image-classification"])
class MobileNetV2OpenVINOConfig(MobileNetV1OpenVINOConfig):
    pass


@register_in_tasks_manager("poolformer", *["feature-extraction", "image-classification"])
class PoolFormerOpenVINOConfig(ViTOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedVisionConfig


@register_in_tasks_manager(
    "segformer", *["feature-extraction", "image-classification", "image-segmentation", "semantic-segmentation"]
)
class SegformerOpenVINOConfig(ViTOpenVINOConfig):
    @property
    def outputs(self) -> dict:
        outputs = super().outputs

        if self.task == "image-segmentation":
            outputs["logits"] = {0: "batch_size"}

        return outputs


@register_in_tasks_manager("swin", *["feature-extraction", "image-classification", "masked-im"])
class SwinOpenVINOConfig(ViTOpenVINOConfig):
    pass


@register_in_tasks_manager("donut-swin", *["feature-extraction"])
class DonutSwinOpenVINOConfig(ViTOpenVINOConfig):
    pass


@register_in_tasks_manager("convnext", *["feature-extraction", "image-classification"])
class ConvNextOpenVINOConfig(ViTOpenVINOConfig):
    pass


@register_in_tasks_manager("resnet", *["feature-extraction", "image-classification"])
class ResNetOpenVINOConfig(ViTOpenVINOConfig):
    pass


@register_in_tasks_manager(
    "wav2vec2",
    *[
        "feature-extraction",
        "automatic-speech-recognition",
        "audio-classification",
        "audio-frame-classification",
        "audio-xvector",
    ],
)
class Wav2Vec2OpenVINOConfig(HubertOpenVINOConfig):
    pass


@register_in_tasks_manager(
    "wav2vec2-conformer",
    *[
        "feature-extraction",
        "automatic-speech-recognition",
        "audio-classification",
        "audio-frame-classification",
        "audio-xvector",
    ],
)
class Wav2Vec2ConformerOpenVINOConfig(HubertOpenVINOConfig):
    pass


@register_in_tasks_manager("sew", *["feature-extraction", "automatic-speech-recognition", "audio-classification"])
class SEWOpenVINOConfig(HubertOpenVINOConfig):
    pass


@register_in_tasks_manager("sew-d", *["feature-extraction", "automatic-speech-recognition", "audio-classification"])
class SEWDOpenVINOConfig(HubertOpenVINOConfig):
    pass


@register_in_tasks_manager(
    "unispeech", *["feature-extraction", "automatic-speech-recognition", "audio-classification"]
)
class UniSpeechOpenVINOConfig(HubertOpenVINOConfig):
    pass


@register_in_tasks_manager(
    "unispeech-sat",
    *[
        "feature-extraction",
        "automatic-speech-recognition",
        "audio-classification",
        "audio-frame-classification",
        "audio-xvector",
    ],
)
class UniSpeechSATOpenVINOConfig(HubertOpenVINOConfig):
    pass


@register_in_tasks_manager(
    "wavlm",
    *[
        "feature-extraction",
        "automatic-speech-recognition",
        "audio-classification",
        "audio-frame-classification",
        "audio-xvector",
    ],
)
class WavLMOpenVINOConfig(HubertOpenVINOConfig):
    pass


@register_in_tasks_manager("sam", *["feature-extraction"])
class SamOpenVINOConfig(OpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedEncoderDecoderConfig
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyVisionInputGenerator, DummyPointsGenerator, DummyVisionEmbeddingsGenerator)
    VARIANTS = {  # noqa: RUF012
        "monolith": "All the SAM model components are exported as a single model.",
        "split": "The vision encoder is exported as a separate vision_encoder, and the prompt encoder and mask decoder are exported as a prompt_encoder_mask_decoder. This allows to encoder the image only once for multiple point queries.",
    }
    DEFAULT_VARIANT = "split"
    _MODEL_PATCHER = SAMModelPatcher

    def __init__(
        self,
        config,
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        variant: str = "split",
        vision_encoder=None,
        preprocessors=None,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            preprocessors=preprocessors,
        )
        self.variant = variant
        self.vision_encoder = vision_encoder
        self._normalized_config.ENCODER_NORMALIZED_CONFIG_CLASS = NormalizedVisionConfig(self._config.vision_config)

    @property
    def inputs(self) -> dict:
        if self.variant == "monolith":
            inputs = {
                "pixel_values": {0: "batch_size"},
                "input_points": {0: "batch_size", 1: "point_batch_size", 2: "nb_points_per_image"},
                "input_labels": {0: "batch_size", 1: "point_batch_size", 2: "nb_points_per_image"},
            }
        else:
            if self.vision_encoder:
                inputs = {"pixel_values": {0: "batch_size"}}
            else:
                inputs = {
                    "image_positional_embeddings": {0: "batch_size"},
                    "image_embeddings": {0: "batch_size"},
                    "input_points": {0: "batch_size", 1: "point_batch_size", 2: "nb_points_per_image"},
                    "input_labels": {0: "batch_size", 1: "point_batch_size", 2: "nb_points_per_image"},
                }
        return inputs

    @property
    def outputs(self) -> dict:
        if self.variant == "split" and self.vision_encoder:
            return {"image_embeddings": {0: "batch_size"}, "image_positional_embeddings": {0: "batch_size"}}
        else:
            return {
                "iou_scores": {0: "batch_size", 1: "point_batch_size"},
                "pred_masks": {0: "batch_size", 1: "point_batch_size"},
            }


@register_in_tasks_manager("siglip", *["feature-extraction", "zero-shot-image-classification"])
class SiglipOpenVINOConfig(TextAndVisionOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = SiglipNormalizedConfig

    @property
    def inputs(self) -> dict:
        return {
            "input_ids": {0: "text_batch_size", 1: "sequence_length"},
            "pixel_values": {0: "image_batch_size", 1: "num_channels", 2: "height", 3: "width"},
            # NOTE: No attention_mask
        }

    @property
    def outputs(self) -> dict:
        if self.task in ["feature-extraction", "zero-shot-image-classification"]:
            return {
                "logits_per_image": {0: "image_batch_size", 1: "text_batch_size"},
                "logits_per_text": {0: "text_batch_size", 1: "image_batch_size"},
                "text_embeds": {0: "text_batch_size"},
                "image_embeds": {0: "image_batch_size"},
            }
        else:
            return super().outputs


@register_in_tasks_manager(
    "transformer", *["feature-extraction", "sentence-similarity"], library_name="sentence_transformers"
)
class SentenceTransformersTransformerOpenVINOConfig(TextEncoderOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    _MODEL_PATCHER = SentenceTransformersTransformerPatcher

    @property
    def inputs(self) -> dict:
        return {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
        }

    @property
    def outputs(self) -> dict:
        return {
            "token_embeddings": {0: "batch_size", 1: "sequence_length"},
            "sentence_embedding": {0: "batch_size"},
        }


@register_in_tasks_manager("rembert", *COMMON_TEXT_TASKS)
class RemBertOpenVINOConfig(BertOpenVINOConfig):
    pass


@register_in_tasks_manager("siglip-text-with-projection", *["feature-extraction"])
class SiglipTextWithProjectionOpenVINOConfig(TextEncoderOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedConfig.with_args(
        vocab_size="vocab_size",
        sequence_length="max_position_embeddings",
        num_layers="num_hidden_layers",
        allow_new=True,
    )

    @property
    def inputs(self) -> dict:
        return {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
        }

    @property
    def outputs(self) -> dict:
        common_outputs = {
            "text_embeds": {0: "batch_size", 1: "sequence_length"},
            "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
        }
        if self._normalized_config.output_hidden_states:
            for i in range(self._normalized_config.num_layers + 1):
                common_outputs[f"hidden_states.{i}"] = {0: "batch_size", 1: "sequence_length"}

        return common_outputs


@register_in_tasks_manager("siglip-text", *["feature-extraction"])
class SiglipTextOpenVINOConfig(SiglipTextWithProjectionOpenVINOConfig):
    @property
    def outputs(self) -> dict:
        common_outputs = {
            "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
            "pooler_output": {0: "batch_size"},
        }

        if self._normalized_config.output_hidden_states:
            for i in range(self._normalized_config.num_layers + 1):
                common_outputs[f"hidden_states.{i}"] = {0: "batch_size", 1: "sequence_length"}

        return common_outputs


class VideoChatFlashQwenProjectorOpenVINOConfig(OpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyVideoChatFlashQwenProjectorInputGenerator,)
    NORMALIZED_CONFIG_CLASS = NormalizedVisionConfig

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {"input": {0: "batch_size", 1: "num_patches", 2: "hidden_size"}}


class VideoChatFlashQwenConfigBehavior(str, enum.Enum):
    LANGUAGE = "language"
    VISION_EMBEDDINGS = "vision_embeddings"
    VISION_PROJECTION = "vision_projection"
    TEXT_EMBEDDINGS = "text_embeddings"


@register_in_tasks_manager("videochat_flash_qwen", *["image-text-to-text"], library_name="transformers")
class VideoChatFlashQwenOpenVINOConfig(BaseVLMOpenVINOConfig):
    MAX_TRANSFORMERS_VERSION = "4.57.6"
    SUPPORTED_BEHAVIORS = [model_type.value for model_type in VideoChatFlashQwenConfigBehavior]
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyVideoChatFlashQwenInputGenerator,)

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: VideoChatFlashQwenConfigBehavior = VideoChatFlashQwenConfigBehavior.VISION_EMBEDDINGS,
        preprocessors: Optional[List[Any]] = None,
        **kwargs,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            behavior=behavior,
            preprocessors=preprocessors,
        )
        self._orig_config = config
        self._model_config_prepared = False

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        if not self._behavior == VideoChatFlashQwenConfigBehavior.VISION_EMBEDDINGS:
            return {}
        return {
            "hidden_states": {0: "batch_size", 2: "num_frames", 3: "height", 4: "width"},
            # rotary_pos_emb has a fixed leading dimension of 1 in the dummy generator,
            # so we do not associate axis 0 with batch_size and keep only dynamic axes here.
            "rotary_pos_emb": {1: "num_tokens", 2: "hidden_size"},
        }

    def with_behavior(
        self,
        behavior: Union[str, VideoChatFlashQwenConfigBehavior],
    ):
        """
        Creates a config for different behaviour.

        Args:
            behavior ([`ConfigBehavior`]):
                The behavior to use for the new instance.
        """
        if isinstance(behavior, str) and not isinstance(behavior, VideoChatFlashQwenConfigBehavior):
            behavior = VideoChatFlashQwenConfigBehavior(behavior)

        if behavior == VideoChatFlashQwenConfigBehavior.VISION_PROJECTION:
            export_config = VideoChatFlashQwenProjectorOpenVINOConfig(
                self._orig_config,
                task="feature-extraction",
                int_dtype=self.int_dtype,
                float_dtype=self.float_dtype,
            )
            return export_config

        if behavior == VideoChatFlashQwenConfigBehavior.TEXT_EMBEDDINGS:
            return get_vlm_text_embeddings_config("qwen2", self._orig_config, self.int_dtype, self.float_dtype)

        if behavior == VideoChatFlashQwenConfigBehavior.LANGUAGE:
            return get_vlm_text_generation_config("qwen2", self._orig_config, self.int_dtype, self.float_dtype)

        if behavior == VideoChatFlashQwenConfigBehavior.VISION_EMBEDDINGS:
            return self.__class__(
                self._orig_config,
                task=self.task,
                int_dtype=self.int_dtype,
                float_dtype=self.float_dtype,
                behavior=behavior,
                preprocessors=self._preprocessors,
            )

    def get_model_for_behavior(self, model, behavior: Union[str, VideoChatFlashQwenConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, VideoChatFlashQwenConfigBehavior):
            behavior = VideoChatFlashQwenConfigBehavior(behavior)

        if not self._model_config_prepared:
            vision_tower = model.get_vision_tower()
            model.config.mm_num_attention_heads = vision_tower.config.num_attention_heads
            # num_tome_tokens=64 comes from the upstream projector_type "tome16_mlp_hd64", which uses a fixed 64-token output.
            # Source: https://huggingface.co/OpenGVLab/VideoChat-Flash-Qwen2_5-7B_InternVideo2-1B/blob/main/mm_projector_builder.py#L135-L146
            model.config.mm_projector_num_tome_tokens = 64
            model.config.patch_size = vision_tower.config.patch_size
            model.config.image_size = vision_tower.config.image_size
            model.config.image_mean = vision_tower.image_processor.image_mean
            model.config.image_std = vision_tower.image_processor.image_std
            self._model_config_prepared = True

        if behavior == VideoChatFlashQwenConfigBehavior.VISION_PROJECTION:
            vision_projector = model.get_model().mm_projector.mlp
            vision_projector.config = model.config
            return vision_projector

        if behavior == VideoChatFlashQwenConfigBehavior.VISION_EMBEDDINGS:
            vision_tower = model.get_vision_tower().vision_tower
            vision_tower.config = model.config
            return vision_tower

        if behavior == VideoChatFlashQwenConfigBehavior.TEXT_EMBEDDINGS:
            text_embedding = model.get_input_embeddings()
            text_embedding.config = model.config
            return text_embedding

        if behavior == VideoChatFlashQwenConfigBehavior.LANGUAGE:
            model.model.llm_compress_layer_list = []
            return model

    def patch_model_for_export(self, model: PreTrainedModel, model_kwargs: Optional[Dict[str, Any]] = None):
        model_kwargs = model_kwargs or {}

        if self._behavior == VideoChatFlashQwenConfigBehavior.VISION_EMBEDDINGS:
            return VideoChatFlashQwenVisionEmbeddingModelPatcher(self, model, model_kwargs)

        return super().patch_model_for_export(model, model_kwargs)


@register_in_tasks_manager(
    "hunyuan_v1_dense",
    *[
        "text-generation",
        "text-generation-with-past",
    ],
    library_name="transformers",
)
class HunyuanV1DenseOpenVINOConfig(LlamaOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, GemmaDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = GemmaDummyPastKeyValuesGenerator


@register_in_tasks_manager(
    "qwen3_next",
    *["text-generation", "text-generation-with-past"],
    library_name="transformers",
)
class Qwen3NextOpenVINOConfig(Qwen3OpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, Qwen3NextDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = Qwen3NextDummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    MAX_TRANSFORMERS_VERSION = "4.57.6"
    _MODEL_PATCHER = Qwen3NextModelPatcher

    def add_past_key_values(self, inputs_or_outputs: Dict[str, Dict[int, str]], direction: str):
        if direction not in ["inputs", "outputs"]:
            raise ValueError(f'direction must either be "inputs" or "outputs", but {direction} was given')

        if direction == "inputs":
            decoder_sequence_name = "past_sequence_length"
            cache_name_prefix = "cache_params.past"
        else:
            decoder_sequence_name = "past_sequence_length + sequence_length"
            cache_name_prefix = "cache_params.present"

        self.num_full_attn_layers = self._normalized_config.layer_types.count("full_attention")
        self.num_linear_attn_layers = self._normalized_config.layer_types.count("linear_attention")

        for i in range(self.num_linear_attn_layers):
            inputs_or_outputs[f"{cache_name_prefix}.conv.{i}"] = {0: "batch_size"}
            inputs_or_outputs[f"{cache_name_prefix}.ssm.{i}"] = {0: "batch_size"}

        for i in range(self.num_full_attn_layers):
            inputs_or_outputs[f"{cache_name_prefix}.key.{i}"] = {0: "batch_size", 2: decoder_sequence_name}
            inputs_or_outputs[f"{cache_name_prefix}.value.{i}"] = {0: "batch_size", 2: decoder_sequence_name}

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        common_inputs = {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
        }
        if self.use_past_in_inputs:
            self.add_past_key_values(common_inputs, direction="inputs")
        return common_inputs

    def generate_dummy_inputs(self, framework: str = "pt", **kwargs):
        # need to override `generate_dummy_inputs` since mamba model has other states: ssm_states and conv_states
        # which we separate and call them as past_ssm_states and past_conv_states
        dummy_inputs_generators = self._create_dummy_input_generator_classes(**kwargs)

        dummy_inputs = {}
        input_names = [key for key in self.inputs.keys() if not key.startswith("cache_params")]
        if self.use_past_in_inputs:
            input_names.extend(["cache_params"])

        for input_name in input_names:
            input_was_inserted = False
            for dummy_input_gen in dummy_inputs_generators:
                if dummy_input_gen.supports_input(input_name):
                    dummy_inputs[input_name] = self.overwrite_shape_and_generate_input(
                        dummy_input_gen,
                        input_name,
                        framework,
                        input_shapes=kwargs,
                    )
                    input_was_inserted = True
                    break
            if not input_was_inserted:
                raise RuntimeError(
                    f'Could not generate dummy input for "{input_name}". Try adding a proper dummy input generator to the model OpenVINO config.'
                )

        return dummy_inputs


@register_in_tasks_manager(
    "lfm2_moe",
    *[
        "text-generation",
        "text-generation-with-past",
    ],
    library_name="transformers",
)
class LFM2MoeOpenVINOConfig(LFM2OpenVINOConfig):
    MIN_TRANSFORMERS_VERSION = "5.0"
    MAX_TRANSFORMERS_VERSION = "5.4.0"
    _MODEL_PATCHER = Lfm2MoeModelPatcher


@functools.lru_cache(maxsize=1)
def _warn_lfm3_remote_code_support():
    # cached to warn once per process: an export creates these configs for every submodel
    logger.warning(
        "LFM3 models are temporarily supported through remote code. Once they are integrated into transformers, "
        "optimum-intel will support them from transformers itself and support for the remote modeling code will be "
        "removed."
    )


@register_in_tasks_manager(
    "lfm3",
    *[
        "text-generation",
        "text-generation-with-past",
    ],
    library_name="transformers",
)
class LFM3OpenVINOConfig(LFM2OpenVINOConfig):
    # the LFM3 remote code (LiquidAI/LFM3-1.7B) supports this transformers version only
    MIN_TRANSFORMERS_VERSION = "5.20.0"
    MAX_TRANSFORMERS_VERSION = "5.20.0"
    _MODEL_PATCHER = Lfm3ModelPatcher
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, Lfm3DummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = Lfm3DummyPastKeyValuesGenerator

    def __init__(self, *args, **kwargs):
        _warn_lfm3_remote_code_support()
        super().__init__(*args, **kwargs)

    def add_past_key_values(self, inputs_or_outputs: Dict[str, Dict[int, str]], direction: str):
        if direction not in ["inputs", "outputs"]:
            raise ValueError(f'direction must either be "inputs" or "outputs", but {direction} was given')

        if direction == "inputs":
            decoder_sequence_name = "past_sequence_length"
            cache_name_prefix = "cache_params.past"
        else:
            decoder_sequence_name = "past_sequence_length + sequence_length"
            cache_name_prefix = "cache_params.present"

        layer_types = self._normalized_config.layer_types
        num_conv_layers = layer_types.count("conv")
        # both full_attention and sliding_attention layers keep a full KV cache
        attention_layer_types = [layer_type for layer_type in layer_types if layer_type != "conv"]

        for i in range(num_conv_layers):
            inputs_or_outputs[f"{cache_name_prefix}.conv.{i}"] = {0: "batch_size"}

        for i, layer_type in enumerate(attention_layer_types):
            # The KV caches of sliding_attention layers get a distinct sequence dimension name: same-named dimensions
            # share one symbol and the per-layer-type RoPE positions computed from them would be merged into a
            # single Range, which SDPAToPagedAttention cannot rewire for both RoPE tables.
            sequence_name = decoder_sequence_name
            if layer_type == "sliding_attention":
                sequence_name = decoder_sequence_name.replace("past_sequence_length", "past_sliding_sequence_length")
            inputs_or_outputs[f"{cache_name_prefix}.key.{i}"] = {0: "batch_size", 2: sequence_name}
            inputs_or_outputs[f"{cache_name_prefix}.value.{i}"] = {0: "batch_size", 2: sequence_name}

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        common_inputs = {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            # a distinct dimension name: same-named dimensions share one symbol in the converted model, and the mask
            # is longer than input_ids at decoding steps
            "attention_mask": {0: "batch_size", 1: "past_sequence_length + sequence_length"},
        }
        if self.use_past_in_inputs:
            self.add_past_key_values(common_inputs, direction="inputs")
        return common_inputs

    def generate_dummy_inputs(self, framework: str = "pt", **kwargs):
        dummy_inputs = super().generate_dummy_inputs(framework, **kwargs)
        # the attention mask covers both the past and the new tokens, as passed by OVModelWithMambaForCausalLM
        if self.use_past_in_inputs and "attention_mask" in dummy_inputs:
            num_conv_layers = self._normalized_config.layer_types.count("conv")
            past_length = dummy_inputs["cache_params"][num_conv_layers].shape[-2]
            attention_mask = dummy_inputs["attention_mask"]
            past_mask = torch.ones((attention_mask.shape[0], past_length), dtype=attention_mask.dtype)
            dummy_inputs["attention_mask"] = torch.cat([past_mask, attention_mask], dim=-1)
        return dummy_inputs


@register_in_tasks_manager("lfm3_vl", *["image-text-to-text"], library_name="transformers")
class LFM3VlOpenVINOConfig(BaseVLMOpenVINOConfig):
    # the LFM3-VL remote code (LiquidAI/LFM3-VL-2B) supports this transformers version only
    MIN_TRANSFORMERS_VERSION = "5.20.0"
    MAX_TRANSFORMERS_VERSION = "5.20.0"
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyLfm3VlInputGenerator,)

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: VLMConfigBehavior = VLMConfigBehavior.VISION_EMBEDDINGS,
        preprocessors: Optional[List[Any]] = None,
        **kwargs,
    ):
        _warn_lfm3_remote_code_support()
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            behavior=behavior,
            preprocessors=preprocessors,
        )
        self._orig_config = config
        self._is_nested = getattr(config, "text_config", None) is not None

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior != VLMConfigBehavior.VISION_EMBEDDINGS:
            return {}
        return {"pixel_values": {0: "num_images", 1: "grid_height", 2: "grid_width"}}

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior != VLMConfigBehavior.VISION_EMBEDDINGS:
            return {}
        return {"last_hidden_state": {0: "num_images", 1: "num_image_tokens"}}

    def with_behavior(
        self,
        behavior: Union[str, VLMConfigBehavior],
    ):
        if isinstance(behavior, str) and not isinstance(behavior, VLMConfigBehavior):
            behavior = VLMConfigBehavior(behavior)

        # the LFM3-VL partner checkpoint (lfm3-vl-1.9b-rl) keeps the language model config at the top level of the
        # config, the released LFM3-VL (LiquidAI/LFM3-VL-2B) in a nested text_config, with the LFM3-Omni module layout
        text_config = self._orig_config.text_config if self._is_nested else self._orig_config
        if behavior == VLMConfigBehavior.TEXT_EMBEDDINGS:
            return get_vlm_text_embeddings_config("lfm3", text_config, self.int_dtype, self.float_dtype)

        if behavior == VLMConfigBehavior.LANGUAGE:
            return get_vlm_text_generation_config(
                "lfm3",
                text_config,
                self.int_dtype,
                self.float_dtype,
                model_patcher=Lfm3VlNestedLanguageModelPatcher if self._is_nested else Lfm3VlLanguageModelPatcher,
            )

        return super().with_behavior(behavior)

    def get_model_for_behavior(self, model, behavior: Union[str, VLMConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, VLMConfigBehavior):
            behavior = VLMConfigBehavior(behavior)

        if behavior == VLMConfigBehavior.TEXT_EMBEDDINGS:
            text_embedding = model.get_input_embeddings()
            text_embedding.config = model.config
            return text_embedding

        # the language model patcher uses the tied text embeddings of the full model as lm_head
        return model

    def patch_model_for_export(self, model: PreTrainedModel, model_kwargs: Optional[Dict[str, Any]] = None):
        model_kwargs = model_kwargs or {}
        if self._behavior != VLMConfigBehavior.VISION_EMBEDDINGS:
            return super().patch_model_for_export(model, model_kwargs)
        if self._is_nested:
            return Lfm3OmniVisionEmbeddingsPatcher(self, model, model_kwargs)
        return Lfm3VlVisionEmbeddingsPatcher(self, model, model_kwargs)


class Lfm3OmniConfigBehavior(str, enum.Enum):
    """
    Sub-graphs LFM3-Omni is split into for export, paths are relative to `Lfm3OmniForConditionalGeneration`.
    """

    LANGUAGE = "language"  # model.language_model + lm_head, also returns the hidden states for the depth decoder
    TEXT_EMBEDDINGS = "text_embeddings"  # model.language_model.embed_tokens
    VISION_EMBEDDINGS = "vision_embeddings"  # model.vision_tower + model.multi_modal_projector
    AUDIO_ENCODER = "audio_encoder"  # model.audio_encoder + model.audio_projector
    AUDIO_OUT_EMBEDDINGS = "audio_out_embeddings"  # model.codebook_embedding, the embedding of speech frames
    DEPTH_DECODER = "depth_decoder"  # model.depth_decoder, one MaskGIT pass over the codebooks of a speech frame
    AUDIO_DECODER = "audio_decoder"  # the decoder of the Liquid Codec in the audio_tokenizer subfolder


class Lfm3OmniLMConfigHelper(LMInputEmbedsConfigHelper):
    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return _append_hidden_states_output(self.orig_export_config.outputs)


@register_in_tasks_manager("lfm3_omni", *["image-text-to-text"], library_name="transformers")
class LFM3OmniOpenVINOConfig(BaseVLMOpenVINOConfig):
    # the LFM3-Omni remote code (LiquidAI/LFM3-Omni-2B) supports this transformers version only
    MIN_TRANSFORMERS_VERSION = "5.20.0"
    MAX_TRANSFORMERS_VERSION = "5.20.0"
    SUPPORTED_BEHAVIORS = [behavior.value for behavior in Lfm3OmniConfigBehavior]
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyLfm3VlInputGenerator, DummyLfm3AudioInputGenerator)

    _INPUTS = {
        Lfm3OmniConfigBehavior.VISION_EMBEDDINGS: {
            "pixel_values": {0: "num_images", 1: "grid_height", 2: "grid_width"}
        },
        Lfm3OmniConfigBehavior.AUDIO_ENCODER: {"input_features": {0: "batch_size", 2: "num_frames"}},
        Lfm3OmniConfigBehavior.AUDIO_OUT_EMBEDDINGS: {"codes": {0: "num_frames"}},
        Lfm3OmniConfigBehavior.DEPTH_DECODER: {
            "hidden_states": {0: "batch_size"},
            "codes": {0: "batch_size"},
            "masked": {0: "batch_size"},
        },
        Lfm3OmniConfigBehavior.AUDIO_DECODER: {"audio_codes": {0: "batch_size", 2: "num_frames"}},
    }
    _OUTPUTS = {
        Lfm3OmniConfigBehavior.VISION_EMBEDDINGS: {"last_hidden_state": {0: "num_images", 1: "num_image_tokens"}},
        Lfm3OmniConfigBehavior.AUDIO_ENCODER: {"last_hidden_state": {0: "batch_size", 1: "num_audio_tokens"}},
        Lfm3OmniConfigBehavior.AUDIO_OUT_EMBEDDINGS: {"inputs_embeds": {0: "num_frames"}},
        Lfm3OmniConfigBehavior.DEPTH_DECODER: {"logits": {0: "batch_size"}},
        Lfm3OmniConfigBehavior.AUDIO_DECODER: {"audio_values": {0: "batch_size", 1: "num_samples"}},
    }
    _PATCHERS = {
        Lfm3OmniConfigBehavior.VISION_EMBEDDINGS: Lfm3OmniVisionEmbeddingsPatcher,
        Lfm3OmniConfigBehavior.AUDIO_ENCODER: Lfm3OmniAudioEncoderPatcher,
        Lfm3OmniConfigBehavior.AUDIO_OUT_EMBEDDINGS: Lfm3OmniAudioOutEmbeddingsPatcher,
        Lfm3OmniConfigBehavior.DEPTH_DECODER: Lfm3OmniDepthDecoderPatcher,
        Lfm3OmniConfigBehavior.AUDIO_DECODER: Lfm3OmniAudioDecoderPatcher,
    }

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: Lfm3OmniConfigBehavior = Lfm3OmniConfigBehavior.VISION_EMBEDDINGS,
        preprocessors: Optional[List[Any]] = None,
        **kwargs,
    ):
        _warn_lfm3_remote_code_support()
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            preprocessors=preprocessors,
        )
        if isinstance(behavior, str) and not isinstance(behavior, Lfm3OmniConfigBehavior):
            behavior = Lfm3OmniConfigBehavior(behavior)
        self._behavior = behavior
        self._orig_config = config

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return copy.deepcopy(self._INPUTS.get(self._behavior, {}))

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return copy.deepcopy(self._OUTPUTS.get(self._behavior, {}))

    def with_behavior(self, behavior: Union[str, Lfm3OmniConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, Lfm3OmniConfigBehavior):
            behavior = Lfm3OmniConfigBehavior(behavior)

        text_config = self._orig_config.text_config
        if behavior == Lfm3OmniConfigBehavior.TEXT_EMBEDDINGS:
            return get_vlm_text_embeddings_config("lfm3", text_config, self.int_dtype, self.float_dtype)

        if behavior == Lfm3OmniConfigBehavior.LANGUAGE:
            internal_config = get_vlm_internal_text_generation_config(
                "lfm3", text_config, self.int_dtype, self.float_dtype
            )
            config = Lfm3OmniLMConfigHelper(internal_config, patcher_cls=Lfm3OmniLanguageModelPatcher)
            config._normalized_config = internal_config._normalized_config
            return config

        return self.__class__(
            self._orig_config,
            task=self.task,
            int_dtype=self.int_dtype,
            float_dtype=self.float_dtype,
            behavior=behavior,
            preprocessors=self._preprocessors,
        )

    def get_model_for_behavior(self, model, behavior: Union[str, Lfm3OmniConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, Lfm3OmniConfigBehavior):
            behavior = Lfm3OmniConfigBehavior(behavior)

        if behavior == Lfm3OmniConfigBehavior.TEXT_EMBEDDINGS:
            text_embedding = model.get_input_embeddings()
            text_embedding.config = model.config
            return text_embedding

        if behavior == Lfm3OmniConfigBehavior.AUDIO_DECODER:
            # the Liquid Codec is a separate remote code model bundled in the audio_tokenizer subfolder
            from transformers.dynamic_module_utils import get_class_from_dynamic_module

            model_dir = model.config._name_or_path
            codec_cls = get_class_from_dynamic_module("modeling_liquid_codec.LiquidCodecModel", model_dir)
            return codec_cls.from_pretrained(model_dir, subfolder="audio_tokenizer", dtype=model.dtype).eval()

        # the other parts are traced from the full model, the patchers pick their submodules
        return model

    def patch_model_for_export(self, model: PreTrainedModel, model_kwargs: Optional[Dict[str, Any]] = None):
        model_kwargs = model_kwargs or {}
        patcher_cls = self._PATCHERS.get(self._behavior)
        if patcher_cls is None:
            return super().patch_model_for_export(model, model_kwargs)
        return patcher_cls(self, model, model_kwargs)


@register_in_tasks_manager(
    "qwen3_5_text",
    *["text-generation", "text-generation-with-past"],
    library_name="transformers",
)
class Qwen3_5TextOpenVINOConfig(Qwen3VLTextOpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, Qwen3_5DummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = Qwen3_5DummyPastKeyValuesGenerator
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    MIN_TRANSFORMERS_VERSION = "5.15"
    _MODEL_PATCHER = Qwen3_5ModelPatcher

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        common_outputs = OrderedDict({"logits": {0: "batch_size", 1: "sequence_length"}})
        if self.use_past:
            self.add_past_key_values(common_outputs, direction="outputs")
        return common_outputs

    def add_past_key_values(self, inputs_or_outputs: Dict[str, Dict[int, str]], direction: str):
        if direction not in ["inputs", "outputs"]:
            raise ValueError(f'direction must either be "inputs" or "outputs", but {direction} was given')

        if direction == "inputs":
            decoder_sequence_name = "past_sequence_length"
            cache_name_prefix = "cache_params.past"
        else:
            decoder_sequence_name = "past_sequence_length + sequence_length"
            cache_name_prefix = "cache_params.present"

        self.num_full_attn_layers = self._normalized_config.layer_types.count("full_attention")
        self.num_linear_attn_layers = self._normalized_config.layer_types.count("linear_attention")

        for i in range(self.num_linear_attn_layers):
            inputs_or_outputs[f"{cache_name_prefix}.conv.{i}"] = {0: "batch_size"}
            inputs_or_outputs[f"{cache_name_prefix}.ssm.{i}"] = {0: "batch_size"}

        for i in range(self.num_full_attn_layers):
            inputs_or_outputs[f"{cache_name_prefix}.key.{i}"] = {0: "batch_size", 2: decoder_sequence_name}
            inputs_or_outputs[f"{cache_name_prefix}.value.{i}"] = {0: "batch_size", 2: decoder_sequence_name}

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        common_inputs = {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "position_ids": {0: "batch_size", 1: "sequence_length"},
        }
        if self.use_past_in_inputs:
            self.add_past_key_values(common_inputs, direction="inputs")
        return common_inputs

    def generate_dummy_inputs(self, framework: str = "pt", **kwargs):
        dummy_inputs_generators = self._create_dummy_input_generator_classes(**kwargs)

        dummy_inputs = {}
        input_names = [key for key in self.inputs.keys() if not key.startswith("cache_params")]
        if self.use_past_in_inputs:
            input_names.extend(["cache_params"])

        for input_name in input_names:
            input_was_inserted = False
            for dummy_input_gen in dummy_inputs_generators:
                if dummy_input_gen.supports_input(input_name):
                    dummy_inputs[input_name] = self.overwrite_shape_and_generate_input(
                        dummy_input_gen,
                        input_name,
                        framework,
                        input_shapes=kwargs,
                    )
                    input_was_inserted = True
                    break
            if not input_was_inserted:
                raise RuntimeError(
                    f'Could not generate dummy input for "{input_name}". Try adding a proper dummy input generator to the model OpenVINO config.'
                )

        return dummy_inputs


@register_in_tasks_manager(
    "qwen3_5",
    *["image-text-to-text"],
    library_name="transformers",
)
class Qwen3_5OpenVINOConfig(Qwen3VLOpenVINOConfig):
    SUPPORTED_BEHAVIORS = [
        model_type.value for model_type in QwenVLConfigBehavior if model_type != QwenVLConfigBehavior.MTP
    ]
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyQwen3VLVisionEmbedInputGenerator,)
    MIN_TRANSFORMERS_VERSION = "5.15"
    MAX_TRANSFORMERS_VERSION = None

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: QwenVLConfigBehavior = QwenVLConfigBehavior.VISION_EMBEDDINGS,
        preprocessors: Optional[List[Any]] = None,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            preprocessors=preprocessors,
            behavior=behavior,
        )
        if self._behavior == QwenVLConfigBehavior.VISION_EMBEDDINGS_POS and hasattr(config, "vision_config"):
            self._config = config.vision_config
            self._normalized_config = self.NORMALIZED_CONFIG_CLASS(self._config)
            self._normalized_config.use_embed_dim = True

        # Conditionally add MTP behavior if model has MTP layers
        text_config = getattr(config, "text_config", config)
        mtp_num_hidden_layers = getattr(text_config, "mtp_num_hidden_layers", 0)
        if mtp_num_hidden_layers > 0:
            # The MTP head is exported as a single decoder layer (see Qwen3_5MTPModule /
            # Qwen3_5MoeMTPModule); every supported checkpoint has mtp_num_hidden_layers == 1. Fail
            # loudly rather than silently exporting only the first layer.
            if mtp_num_hidden_layers != 1:
                raise NotImplementedError(
                    "MTP export currently supports a single decoder layer, but "
                    f"mtp_num_hidden_layers={mtp_num_hidden_layers}."
                )
            if QwenVLConfigBehavior.MTP.value not in self.SUPPORTED_BEHAVIORS:
                self.SUPPORTED_BEHAVIORS = self.SUPPORTED_BEHAVIORS + [QwenVLConfigBehavior.MTP.value]

    def with_behavior(
        self,
        behavior: Union[str, QwenVLConfigBehavior],
    ):
        """
        Creates a config for different behaviour.
        Args:
            behavior ([`ConfigBehavior`]):
                The behavior to use for the new instance.
        """
        if isinstance(behavior, str) and not isinstance(behavior, QwenVLConfigBehavior):
            behavior = QwenVLConfigBehavior(behavior)

        if behavior == QwenVLConfigBehavior.TEXT_EMBEDDINGS:
            return get_vlm_text_embeddings_config(
                "qwen3_5_text", self._orig_config.text_config, self.int_dtype, self.float_dtype
            )

        if behavior == QwenVLConfigBehavior.LANGUAGE:
            return get_vlm_text_generation_config(
                "qwen3_5_text",
                self._orig_config.text_config,
                self.int_dtype,
                self.float_dtype,
                model_patcher=Qwen3_5ModelPatcher,
                dummy_input_generator=DummyQwen3_5LMInputGenerator,
                inputs_update={"position_ids": {1: "batch_size", 2: "sequence_length"}},
            )

        if behavior in (
            QwenVLConfigBehavior.VISION_EMBEDDINGS,
            QwenVLConfigBehavior.VISION_EMBEDDINGS_MERGER,
            QwenVLConfigBehavior.VISION_EMBEDDINGS_POS,
        ):
            return self.__class__(
                self._orig_config,
                task=self.task,
                int_dtype=self.int_dtype,
                float_dtype=self.float_dtype,
                behavior=behavior,
                preprocessors=self._preprocessors,
            )

        if behavior == QwenVLConfigBehavior.MTP:
            return Qwen3_5MTPOpenVINOConfig(
                self._orig_config,
                int_dtype=self.int_dtype,
                float_dtype=self.float_dtype,
            )

    @staticmethod
    def get_model_for_behavior(model, behavior: Union[str, QwenVLConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, QwenVLConfigBehavior):
            behavior = QwenVLConfigBehavior(behavior)

        if behavior == QwenVLConfigBehavior.MTP:
            return Qwen3_5MTPModule.from_pretrained_model(model)

        if behavior == QwenVLConfigBehavior.VISION_EMBEDDINGS_POS:
            vision_emb_pos = _get_model_attribute(model, "visual").pos_embed
            vision_emb_pos.config = model.config.vision_config
            return vision_emb_pos

        return Qwen2VLOpenVINOConfig.get_model_for_behavior(model, behavior)

    def patch_model_for_export(self, model: Union["PreTrainedModel"], model_kwargs: Optional[Dict[str, Any]] = None):
        model_kwargs = model_kwargs or {}
        if self._behavior == QwenVLConfigBehavior.VISION_EMBEDDINGS_MERGER:
            return Qwen3_5VisionEmbMergerPatcher(self, model, model_kwargs)
        return super().patch_model_for_export(model, model_kwargs)

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior == QwenVLConfigBehavior.VISION_EMBEDDINGS:
            return super().outputs
        if self._behavior == QwenVLConfigBehavior.VISION_EMBEDDINGS_MERGER:
            return {"last_hidden_state": {0: "seq_len"}}
        if self._behavior == QwenVLConfigBehavior.VISION_EMBEDDINGS_POS:
            return {"last_hidden_state": {0: "seq_len", 1: "seq_len"}}
        if self._behavior == QwenVLConfigBehavior.TEXT_EMBEDDINGS:
            return {"inputs_embeds": {0: "batch_size", 1: "sequence_length"}}
        if self._behavior == QwenVLConfigBehavior.LANGUAGE:
            return get_vlm_internal_text_generation_config(
                "qwen3_5_text", self._orig_config.text_config, self.int_dtype, self.float_dtype
            ).outputs
        raise Exception("Unknown Qwen3.5 behavior type.")


@register_in_tasks_manager("qwen3_5", *["text-classification"], library_name="transformers")
class Qwen3_5ForSequenceClassificationOpenVINOConfig(Qwen3_5OpenVINOConfig):
    """
    Qwen3_5ForSequenceClassification (e.g. reward models on the Qwen3.5 VLM): the Qwen3.5 vision and text embeddings
    graphs, and a language model graph that ends in the `score` head instead of `lm_head`, giving the class logits of
    every token (see `Qwen3_5ForSequenceClassificationLanguageModelPatcher`). The runtime reads them at the last non-pad
    token, see `OVModelForVisualSequenceClassification`.
    """

    # the language model is exported with the transformers `DynamicCache`, whose linear attention layers keep their
    # states by index since 5.14 (the layout `qwen3_5_gated_delta_net_forward` reads)
    MIN_TRANSFORMERS_VERSION = "5.14.0"
    MAX_TRANSFORMERS_VERSION = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # the MTP head drafts tokens for generation, a classifier has no use for it
        self.SUPPORTED_BEHAVIORS = [
            behavior for behavior in self.SUPPORTED_BEHAVIORS if behavior != QwenVLConfigBehavior.MTP.value
        ]

    def with_behavior(self, behavior: Union[str, QwenVLConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, QwenVLConfigBehavior):
            behavior = QwenVLConfigBehavior(behavior)

        if behavior == QwenVLConfigBehavior.TEXT_EMBEDDINGS:
            return get_vlm_text_embeddings_config(
                "qwen3_5_text",
                self._orig_config.text_config,
                self.int_dtype,
                self.float_dtype,
                min_transformers_version=self.MIN_TRANSFORMERS_VERSION,
                max_transformers_version=self.MAX_TRANSFORMERS_VERSION,
            )

        if behavior == QwenVLConfigBehavior.LANGUAGE:
            return get_vlm_text_generation_config(
                "qwen3_5_text",
                self._orig_config.text_config,
                self.int_dtype,
                self.float_dtype,
                model_patcher=Qwen3_5ForSequenceClassificationLanguageModelPatcher,
                dummy_input_generator=DummyQwen3_5SequenceClassificationLMInputGenerator,
                inputs_update={"position_ids": {1: "batch_size", 2: "sequence_length"}},
                min_transformers_version=self.MIN_TRANSFORMERS_VERSION,
                max_transformers_version=self.MAX_TRANSFORMERS_VERSION,
            )

        return super().with_behavior(behavior)


class Qwen3_5MTPOpenVINOConfig(OpenVINOConfigWithPast):
    """Export configuration for the Qwen3.5 MTP (Multi-Token Prediction) head."""

    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    DUMMY_INPUT_GENERATOR_CLASSES = (Qwen3_5MTPDummyInputGenerator, MistralDummyPastKeyValuesGenerator)
    _MODEL_PATCHER = Qwen3_5MTPModelPatcher

    def __init__(
        self,
        config: "PretrainedConfig",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
    ):
        text_config = getattr(config, "text_config", config)
        # The MTP head is a single decoder layer. Expose num_hidden_layers=1 to the export
        # config so the KV-cache generator (keyed off `num_layers`) produces a single-layer cache.
        mtp_config = copy.deepcopy(text_config)
        mtp_config.num_hidden_layers = 1
        super().__init__(
            mtp_config,
            task="text-generation-with-past",
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            use_past=True,
            use_past_in_inputs=True,
        )
        self._orig_config = config
        self._text_config = text_config

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        common_inputs = OrderedDict(
            {
                "hidden_states": {0: "batch_size", 1: "sequence_length"},
                "inputs_embeds": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "past_sequence_length + sequence_length"},
                "position_ids": {0: "batch_size", 1: "sequence_length"},
            }
        )
        if self.use_past_in_inputs:
            common_inputs["past_key_values.0.key"] = {0: "batch_size", 2: "past_sequence_length"}
            common_inputs["past_key_values.0.value"] = {0: "batch_size", 2: "past_sequence_length"}
        return common_inputs

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        common_outputs = OrderedDict({"last_hidden_state": {0: "batch_size", 1: "sequence_length"}})
        if self.use_past:
            common_outputs["present_key_values.0.key"] = {0: "batch_size", 2: "past_sequence_length + sequence_length"}
            common_outputs["present_key_values.0.value"] = {
                0: "batch_size",
                2: "past_sequence_length + sequence_length",
            }
        return common_outputs

    def overwrite_shape_and_generate_input(self, dummy_input_gen, input_name, framework, input_shapes):
        # The base "with past" implementation shrinks token-id inputs (input_ids/position_ids) to a
        # single token. The MTP head is driven instead by full-sequence `hidden_states` / `inputs_embeds`,
        # so `position_ids` must keep the same sequence length as those inputs. Generate every input at
        # its natural length (no shrink).
        return dummy_input_gen.generate(
            input_name, framework=framework, int_dtype=self.int_dtype, float_dtype=self.float_dtype
        )


class Qwen3_5MoeMTPOpenVINOConfig(Qwen3_5MTPOpenVINOConfig):
    """Export configuration for the Qwen3.5-MoE MTP head (e.g. Qwen3.6-35B-A3B)."""

    _MODEL_PATCHER = Qwen3_5MoeMTPModelPatcher


@register_in_tasks_manager(
    "qwen3_5_moe_text",
    *["text-generation", "text-generation-with-past"],
    library_name="transformers",
)
class Qwen3_5MoeTextOpenVINOConfig(Qwen3_5TextOpenVINOConfig):
    _MODEL_PATCHER = Qwen3_5MoeModelPatcher


@register_in_tasks_manager(
    "qwen3_5_moe",
    *["image-text-to-text"],
    library_name="transformers",
)
class Qwen3_5MoeOpenVINOConfig(Qwen3_5OpenVINOConfig):
    def with_behavior(
        self,
        behavior: Union[str, QwenVLConfigBehavior],
    ):
        if isinstance(behavior, str) and not isinstance(behavior, QwenVLConfigBehavior):
            behavior = QwenVLConfigBehavior(behavior)

        if behavior == QwenVLConfigBehavior.TEXT_EMBEDDINGS:
            return get_vlm_text_embeddings_config(
                "qwen3_5_moe_text", self._orig_config.text_config, self.int_dtype, self.float_dtype
            )

        if behavior == QwenVLConfigBehavior.LANGUAGE:
            return get_vlm_text_generation_config(
                "qwen3_5_moe_text",
                self._orig_config.text_config,
                self.int_dtype,
                self.float_dtype,
                model_patcher=Qwen3_5MoeModelPatcher,
                dummy_input_generator=DummyQwen3_5LMInputGenerator,
                inputs_update={"position_ids": {1: "batch_size", 2: "sequence_length"}},
            )

        if behavior in (
            QwenVLConfigBehavior.VISION_EMBEDDINGS,
            QwenVLConfigBehavior.VISION_EMBEDDINGS_MERGER,
            QwenVLConfigBehavior.VISION_EMBEDDINGS_POS,
        ):
            return self.__class__(
                self._orig_config,
                task=self.task,
                int_dtype=self.int_dtype,
                float_dtype=self.float_dtype,
                behavior=behavior,
                preprocessors=self._preprocessors,
            )

        if behavior == QwenVLConfigBehavior.MTP:
            return Qwen3_5MoeMTPOpenVINOConfig(
                self._orig_config,
                int_dtype=self.int_dtype,
                float_dtype=self.float_dtype,
            )

    @staticmethod
    def get_model_for_behavior(model, behavior: Union[str, QwenVLConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, QwenVLConfigBehavior):
            behavior = QwenVLConfigBehavior(behavior)

        if behavior == QwenVLConfigBehavior.MTP:
            return Qwen3_5MoeMTPModule.from_pretrained_model(model)

        return Qwen3_5OpenVINOConfig.get_model_for_behavior(model, behavior)

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior == QwenVLConfigBehavior.LANGUAGE:
            return get_vlm_internal_text_generation_config(
                "qwen3_5_moe_text", self._orig_config.text_config, self.int_dtype, self.float_dtype
            ).outputs
        return super().outputs


@register_in_tasks_manager(
    "qwen4_exp_text",
    *["text-generation-with-past"],
    library_name="transformers",
)
class Qwen4ExpTextOpenVINOConfig(Qwen3_5TextOpenVINOConfig):
    """Language model of `qwen4_exp`, `qwen4_moe` and `qwen4`."""

    DUMMY_INPUT_GENERATOR_CLASSES = (DummyQwen4ExpLMInputGenerator, Qwen4ExpDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = Qwen4ExpDummyPastKeyValuesGenerator
    MIN_TRANSFORMERS_VERSION = "5.26.0"
    MAX_TRANSFORMERS_VERSION = None
    _MODEL_PATCHER = Qwen4ExpLanguageModelPatcher

    def add_past_key_values(self, inputs_or_outputs: Dict[str, Dict[int, str]], direction: str):
        if direction not in ["inputs", "outputs"]:
            raise ValueError(f'direction must either be "inputs" or "outputs", but {direction} was given')

        if direction == "inputs":
            decoder_sequence_name = "past_sequence_length"
            decoder_blocks_name = "past_num_blocks"
            cache_name_prefix = "cache_params.past"
        else:
            decoder_sequence_name = "past_sequence_length + sequence_length"
            decoder_blocks_name = "num_blocks"
            cache_name_prefix = "cache_params.present"

        layer_types = self._normalized_config.layer_types
        num_linear_attn_layers = layer_types.count("linear_attention")
        num_attn_layers = len(layer_types) - num_linear_attn_layers
        num_qsa_layers = num_attn_layers if qwen4_exp_uses_qsa(self._normalized_config.config) else 0
        num_ple_layers = len(qwen4_exp_ple_layer_ids(self._normalized_config.config))

        for i in range(num_linear_attn_layers):
            inputs_or_outputs[f"{cache_name_prefix}.conv.{i}"] = {0: "batch_size"}
            inputs_or_outputs[f"{cache_name_prefix}.ssm.{i}"] = {0: "batch_size"}
        for i in range(num_attn_layers):
            inputs_or_outputs[f"{cache_name_prefix}.key.{i}"] = {0: "batch_size", 2: decoder_sequence_name}
            inputs_or_outputs[f"{cache_name_prefix}.value.{i}"] = {0: "batch_size", 2: decoder_sequence_name}
        for i in range(num_qsa_layers):
            # raw index keys of the incomplete block
            inputs_or_outputs[f"{cache_name_prefix}.incomplete_index_key.{i}"] = {0: "batch_size"}
        for i in range(num_qsa_layers):
            # index keys of the complete blocks
            inputs_or_outputs[f"{cache_name_prefix}.block_index_key.{i}"] = {0: "batch_size", 1: decoder_blocks_name}
        for i in range(num_qsa_layers):
            # cos / sin of the incomplete block
            inputs_or_outputs[f"{cache_name_prefix}.incomplete_index_rope.{i}"] = {0: "batch_size"}
        for i in range(num_ple_layers):
            inputs_or_outputs[f"{cache_name_prefix}.ple_conv.{i}"] = {0: "batch_size"}

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        common_inputs = {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "past_sequence_length + sequence_length"},
            "position_ids": {1: "batch_size", 2: "sequence_length"},
        }
        if qwen4_exp_ple_layer_ids(self._normalized_config.config):
            common_inputs["ngram_embeddings"] = {0: "batch_size", 1: "sequence_length"}
        if self.use_past_in_inputs:
            self.add_past_key_values(common_inputs, direction="inputs")
        return common_inputs


class Qwen4ExpMTPOpenVINOConfig(OpenVINOConfigWithPast):
    """Multi-Token Prediction head, see `Qwen4ExpMTPModule`."""

    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    DUMMY_INPUT_GENERATOR_CLASSES = (Qwen4ExpMTPDummyInputGenerator,)
    _MODEL_PATCHER = Qwen4ExpMTPModelPatcher

    def __init__(
        self,
        config: "PretrainedConfig",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
    ):
        text_config = getattr(config, "text_config", config)
        super().__init__(
            text_config,
            task="text-generation-with-past",
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            use_past=True,
            use_past_in_inputs=True,
        )
        self._orig_config = config

    def add_past_key_values(self, inputs_or_outputs: Dict[str, Dict[int, str]], direction: str):
        if direction == "inputs":
            sequence_name, blocks_name, prefix = "past_sequence_length", "past_num_blocks", "cache_params.past"
        else:
            sequence_name, blocks_name, prefix = (
                "past_sequence_length + sequence_length",
                "num_blocks",
                "cache_params.present",
            )
        num_layers = self._config.mtp_num_hidden_layers
        for i in range(num_layers):
            inputs_or_outputs[f"{prefix}.key.{i}"] = {0: "batch_size", 2: sequence_name}
            inputs_or_outputs[f"{prefix}.value.{i}"] = {0: "batch_size", 2: sequence_name}
        if not qwen4_exp_uses_qsa(self._config):
            # no QSA states
            return
        for i in range(num_layers):
            inputs_or_outputs[f"{prefix}.incomplete_index_key.{i}"] = {0: "batch_size"}
        for i in range(num_layers):
            inputs_or_outputs[f"{prefix}.block_index_key.{i}"] = {0: "batch_size", 1: blocks_name}
        for i in range(num_layers):
            inputs_or_outputs[f"{prefix}.incomplete_index_rope.{i}"] = {0: "batch_size"}

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        common_inputs = OrderedDict(
            {
                "hidden_states": {0: "batch_size", 1: "sequence_length"},
                "inputs_embeds": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "past_sequence_length + sequence_length"},
                "position_ids": {1: "batch_size", 2: "sequence_length"},
            }
        )
        self.add_past_key_values(common_inputs, direction="inputs")
        return common_inputs

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        common_outputs = OrderedDict(
            {
                "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
                "next_hidden_states": {0: "batch_size", 1: "sequence_length"},
            }
        )
        self.add_past_key_values(common_outputs, direction="outputs")
        return common_outputs

    def generate_dummy_inputs(self, framework: str = "pt", **kwargs):
        generator = self.DUMMY_INPUT_GENERATOR_CLASSES[0](self.task, self._normalized_config, **kwargs)
        input_names = [name for name in self.inputs if not name.startswith("cache_params")] + ["cache_params"]
        return {
            name: generator.generate(name, framework=framework, int_dtype=self.int_dtype, float_dtype=self.float_dtype)
            for name in input_names
        }


class Qwen4ExpConfigBehavior(str, enum.Enum):
    LANGUAGE = "language"
    VISION_EMBEDDINGS = "vision_embeddings"
    VISION_EMBEDDINGS_MERGER = "vision_embeddings_merger"
    TEXT_EMBEDDINGS = "text_embeddings"
    VISION_EMBEDDINGS_POS = "vision_embeddings_pos"
    NGRAM_EMBEDDINGS = "ngram_embeddings"
    MTP = "mtp"


@register_in_tasks_manager("qwen4_exp", *["image-text-to-text"], library_name="transformers")
class Qwen4ExpOpenVINOConfig(Qwen3_5OpenVINOConfig):
    """Qwen3.8-Flash-Next, with the n-gram embeddings and the MTP head as separate models."""

    SUPPORTED_BEHAVIORS = [
        behavior.value for behavior in Qwen4ExpConfigBehavior if behavior != Qwen4ExpConfigBehavior.MTP
    ]
    MIN_TRANSFORMERS_VERSION = "5.26.0"
    MAX_TRANSFORMERS_VERSION = None

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: Qwen4ExpConfigBehavior = Qwen4ExpConfigBehavior.VISION_EMBEDDINGS,
        preprocessors: Optional[List[Any]] = None,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            behavior=behavior,
            preprocessors=preprocessors,
        )
        # optional models
        text_config = getattr(config, "text_config", config)
        self.SUPPORTED_BEHAVIORS = list(type(self).SUPPORTED_BEHAVIORS)
        if not qwen4_exp_ple_layer_ids(text_config):
            self.SUPPORTED_BEHAVIORS.remove(Qwen4ExpConfigBehavior.NGRAM_EMBEDDINGS.value)
        if getattr(text_config, "mtp_num_hidden_layers", 0) > 0:
            self.SUPPORTED_BEHAVIORS.append(Qwen4ExpConfigBehavior.MTP.value)
        if self._behavior == Qwen4ExpConfigBehavior.NGRAM_EMBEDDINGS:
            self._config = config.text_config
            self._normalized_config = NormalizedTextConfig(self._config)
            self.DUMMY_INPUT_GENERATOR_CLASSES = (DummyQwen4ExpNGramInputGenerator,)

    def with_behavior(self, behavior: Union[str, Qwen4ExpConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, Qwen4ExpConfigBehavior):
            behavior = Qwen4ExpConfigBehavior(behavior)

        if behavior == Qwen4ExpConfigBehavior.TEXT_EMBEDDINGS:
            return get_vlm_text_embeddings_config(
                "qwen4_exp_text", self._orig_config.text_config, self.int_dtype, self.float_dtype
            )

        if behavior == Qwen4ExpConfigBehavior.LANGUAGE:
            return get_vlm_text_generation_config(
                "qwen4_exp_text",
                self._orig_config.text_config,
                self.int_dtype,
                self.float_dtype,
                model_patcher=Qwen4ExpLanguageModelPatcher,
                inputs_update={"position_ids": {1: "batch_size", 2: "sequence_length"}},
            )

        if behavior == Qwen4ExpConfigBehavior.MTP:
            return Qwen4ExpMTPOpenVINOConfig(self._orig_config, int_dtype=self.int_dtype, float_dtype=self.float_dtype)

        return self.__class__(
            self._orig_config,
            task=self.task,
            int_dtype=self.int_dtype,
            float_dtype=self.float_dtype,
            behavior=behavior,
            preprocessors=self._preprocessors,
        )

    @staticmethod
    def get_model_for_behavior(model, behavior: Union[str, Qwen4ExpConfigBehavior]):
        if behavior == Qwen4ExpConfigBehavior.NGRAM_EMBEDDINGS:
            return Qwen4ExpNGramEmbeddings(_get_model_attribute(model, "language_model"))
        if behavior == Qwen4ExpConfigBehavior.MTP:
            return Qwen4ExpMTPModule.from_pretrained_model(model)
        return Qwen3_5OpenVINOConfig.get_model_for_behavior(model, behavior)

    def patch_model_for_export(self, model: Union["PreTrainedModel"], model_kwargs: Optional[Dict[str, Any]] = None):
        model_kwargs = model_kwargs or {}
        if self._behavior == Qwen4ExpConfigBehavior.NGRAM_EMBEDDINGS:
            return ModelPatcher(self, model, model_kwargs)
        return super().patch_model_for_export(model, model_kwargs)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior == Qwen4ExpConfigBehavior.NGRAM_EMBEDDINGS:
            return {
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "ngram_history": {0: "batch_size"},
            }
        return super().inputs

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior == Qwen4ExpConfigBehavior.NGRAM_EMBEDDINGS:
            return {
                "ngram_embeddings": {0: "batch_size", 1: "sequence_length"},
                "new_ngram_history": {0: "batch_size"},
            }
        if self._behavior == Qwen4ExpConfigBehavior.LANGUAGE:
            return get_vlm_internal_text_generation_config(
                "qwen4_exp_text", self._orig_config.text_config, self.int_dtype, self.float_dtype
            ).outputs
        return super().outputs


@register_in_tasks_manager("qwen4", *["image-text-to-text"], library_name="transformers")
class Qwen4OpenVINOConfig(Qwen4ExpOpenVINOConfig):
    """Qwen4: dense MLP, no PLE layers."""


@register_in_tasks_manager("qwen4_moe", *["image-text-to-text"], library_name="transformers")
class Qwen4MoeOpenVINOConfig(Qwen4ExpOpenVINOConfig):
    """Qwen4-MoE: same as `qwen4_exp`."""


@register_in_tasks_manager(
    "kokoro",
    *["text-to-audio"],
    library_name="kokoro",
)
class KokoroOpenVINOConfig(OpenVINOConfig):
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyKokoroInputGenerator,)
    NORMALIZED_CONFIG_CLASS = NormalizedConfig
    _MODEL_PATCHER = KokoroModelPatcher

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "text-to-audio",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        preprocessors: Optional[List[Any]] = None,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            preprocessors=preprocessors,
        )

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "input_ids": {1: ("sequence_length", 2, -1)},
            "ref_s": {1: "style_dim"},
            "speed": {},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "waveform": {0: "batch_size", 1: "audio_length"},
            "phonemes": {0: "batch_size", 1: "phoneme_length"},
        }


@register_in_tasks_manager(
    "trocr",
    *[
        "feature-extraction",
        "feature-extraction-with-past",
    ],
)
class TrOCROpenVINOConfig(TextSeq2SeqOpenVINOConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedSeq2SeqConfig.with_args(
        decoder_num_layers="decoder_layers",
        num_layers="decoder_layers",
        decoder_num_attention_heads="decoder_attention_heads",
        hidden_size="hidden_size",
    )


@register_in_tasks_manager("z-image-transformer", *["semantic-segmentation"], library_name="diffusers")
class ZImageTransformerOpenVINOConfig(UNetOpenVINOConfig):
    """
    Export config for ZImageTransformer2DModel.

    The patched forward (via ZImageTransformerModelPatcher) accepts:
      hidden_states:          [B, C, H, W]    — latent without the frame (F) dim
      timestep:               [B]
      encoder_hidden_states:  [B, seq_len, cap_feat_dim]
      encoder_attention_mask: [B, seq_len]        — 1 on real caption tokens
      txt_ids:                [B, seq_len, 3]     — caption RoPE position ids
      img_ids:                [B, img_seq_len, 3] — image RoPE position ids

    And returns:
      sample: [B, C, H, W]
    """

    NORMALIZED_CONFIG_CLASS = NormalizedConfig.with_args(
        image_size="sample_size",  # not used directly but required by base class
        num_channels="in_channels",
        hidden_size="cap_feat_dim",  # used for encoder_hidden_states dim
        vocab_size="n_heads",  # dummy — needed by base class
        allow_new=True,
    )
    DUMMY_INPUT_GENERATOR_CLASSES = (
        DummyTransformerTimestpsInputGenerator,
        DummyZImageTransformerVisionInputGenerator,
        DummyZImageCapFeatInputGenerator,
        DummyZImagePositionIdsInputGenerator,
    )
    _MODEL_PATCHER = ZImageTransformerModelPatcher

    @property
    def inputs(self):
        return {
            "hidden_states": {0: "batch_size", 2: "height", 3: "width"},
            "timestep": {0: "batch_size"},
            "encoder_hidden_states": {0: "batch_size", 1: "sequence_length"},
            "encoder_attention_mask": {0: "batch_size", 1: "sequence_length"},
            "txt_ids": {0: "batch_size", 1: "sequence_length"},
            "img_ids": {0: "batch_size", 1: "image_sequence_length"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "sample": {0: "batch_size", 2: "height", 3: "width"},
        }


@register_in_tasks_manager("z-image-text-encoder", *["feature-extraction"], library_name="diffusers")
class ZImageTextEncoderOpenVINOConfig(CLIPTextOpenVINOConfig):
    """
    Export config for the Qwen3Model text encoder used in ZImagePipeline.

    The patched forward (via ZImageTextEncoderModelPatcher) returns hidden_states[-2]
    directly as the main output tensor.

    Registered under its own model type rather than the shared "qwen3-text-encoder": both
    are Qwen3 encoders, but this one exports a single last_hidden_state, while
    Qwen3TextEncoderOpenVINOConfig also exports every hidden_states.N. Reusing the shared
    key would overwrite that registration (this class is defined later in the file) and
    strip the per-layer outputs that Flux.2-Klein indexes.
    """

    _MODEL_PATCHER = ZImageTextEncoderModelPatcher

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {
            "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
        }


class Qwen3TTSDecoderStackOpenVINOConfig(OpenVINOConfig):
    """OpenVINO export configuration for a Qwen3-TTS decoder stack.

    Used for both autoregressive stacks - the 28-layer talker and the 5-layer code predictor -
    which share the same layer topology and therefore the same graph signature; only the
    ``num_hidden_layers`` of the config passed in differs.

    Conversion is performed through the standard ``export`` -> ``export_pytorch`` ->
    ``convert_model`` pipeline. :class:`Qwen3TTSDecoderStackPatcher` rewrites the forward to take
    the key/value cache explicitly, and the standard stateful transformation then turns that cache
    into OpenVINO state - adding ``beam_idx`` - so the exported IR carries none of it as inputs or
    outputs.
    """

    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyQwen3TTSDecoderStackInputGenerator,)
    _MODEL_PATCHER = Qwen3TTSDecoderStackPatcher
    # `qwen-tts` pins `transformers==4.57.3`, the only version its modeling code is released against.
    MIN_TRANSFORMERS_VERSION = "4.57.3"
    MAX_TRANSFORMERS_VERSION = "4.57.3"

    # Rows of the ``position_ids`` input: interleaved m-RoPE carries three position streams,
    # plain 1D RoPE a single one (see the code predictor's config).
    POSITION_IDS_ROWS = 3

    # Inputs that follow the cache in the forward signature (the code predictor's ``step``).
    EXTRA_INPUT_NAMES = ()

    @property
    def num_layers(self) -> int:
        return self._normalized_config.num_layers

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        inputs = {
            "inputs_embeds": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 2: "sequence_length", 3: "kv_length"},
            "position_ids": {1: "batch_size", 2: "sequence_length"},
        }
        # One pair per layer, under the naming the stateful transformation looks for.
        for layer in range(self.num_layers):
            inputs[f"past_key_values.{layer}.key"] = {0: "batch_size", 2: "past_length"}
            inputs[f"past_key_values.{layer}.value"] = {0: "batch_size", 2: "past_length"}
        return inputs

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        # The output head is folded into the stack, so the graph emits logits directly.
        outputs = {
            "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size", 1: "sequence_length"},
        }
        for layer in range(self.num_layers):
            outputs[f"present.{layer}.key"] = {0: "batch_size", 2: "kv_length"}
            outputs[f"present.{layer}.value"] = {0: "batch_size", 2: "kv_length"}
        return outputs

    # Width of `inputs_embeds` when it differs from this stack's hidden size; set by the
    # exporter for the code predictor, which is fed embeddings in the talker's width.
    input_hidden_size = None

    def generate_dummy_inputs(self, framework: str = "pt", **kwargs):
        kwargs.setdefault("position_ids_rows", self.POSITION_IDS_ROWS)
        if self.input_hidden_size is not None:
            kwargs.setdefault("input_hidden_size", self.input_hidden_size)
        generator = self.DUMMY_INPUT_GENERATOR_CLASSES[0](self.task, self._normalized_config, **kwargs)

        def dummy(name):
            return generator.generate(
                name, framework=framework, int_dtype=self.int_dtype, float_dtype=self.float_dtype
            )

        # Keyed by forward parameter, not by graph input: the cache is one nested argument that
        # the exporter flattens back into the `past_key_values.<i>.<key|value>` inputs above.
        dummy_inputs = {name: dummy(name) for name in ("inputs_embeds", "attention_mask", "position_ids")}
        dummy_inputs["past_key_values"] = [(dummy("past_key"), dummy("past_value")) for _ in range(self.num_layers)]
        for name in self.EXTRA_INPUT_NAMES:
            dummy_inputs[name] = dummy(name)
        return dummy_inputs


class Qwen3TTSSteppedDecoderStackOpenVINOConfig(Qwen3TTSDecoderStackOpenVINOConfig):
    """Decoder stack whose folded output head is chosen by a runtime depth index.

    Used for the code predictor, whose ``lm_head`` is one linear per residual depth: the
    stacked weights live in the same graph as the decoder layers, gathered with ``step``.

    The cache is made stateful the same way as the talker's, ``beam_idx`` included, even though
    this stack never reorders it - its cache covers the inner steps of a single talker frame and
    is reset at the start of the next one, and the runtime feeds identity indices. The ``Gather``
    through ``beam_idx`` is what the CPU plugin's stateful SDPA fusion matches on: without it the
    five attention blocks are decomposed into plain ``MatMul``/``Softmax`` and the cache stays in
    generic memory nodes, while with it they compile into fused ``ScaledDotProductAttention``
    nodes that own the cache, as the talker's do. GPU fuses either form.
    """

    POSITION_IDS_ROWS = 1
    EXTRA_INPUT_NAMES = ("step",)

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        common_inputs = super().inputs
        common_inputs["position_ids"] = {0: "batch_size", 1: "sequence_length"}
        return {**common_inputs, "step": {}}

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        # Only the talker's hidden states are consumed (they seed each frame's code predictor
        # prompt); this stack's are not, so its graph returns logits alone.
        outputs = super().outputs
        outputs.pop("last_hidden_state")
        return outputs


class Qwen3TTSComponentOpenVINOConfig(OpenVINOConfig):
    """Base export configuration for the Qwen3-TTS components outside the decoder stacks."""

    NORMALIZED_CONFIG_CLASS = NormalizedConfig
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyQwen3TTSComponentInputGenerator,)
    MIN_TRANSFORMERS_VERSION = Qwen3TTSDecoderStackOpenVINOConfig.MIN_TRANSFORMERS_VERSION
    MAX_TRANSFORMERS_VERSION = Qwen3TTSDecoderStackOpenVINOConfig.MAX_TRANSFORMERS_VERSION

    # Name of the config field holding the vocabulary of an embedding table, which differs per
    # table (the talker's text vocabulary vs its codec vocabulary). Subclasses point it there.
    VOCAB_SIZE_ATTR: Optional[str] = None

    def generate_dummy_inputs(self, framework: str = "pt", **kwargs):
        if self.VOCAB_SIZE_ATTR is not None:
            kwargs.setdefault("vocab_size", getattr(self._config, self.VOCAB_SIZE_ATTR))
        generator = self.DUMMY_INPUT_GENERATOR_CLASSES[0](self.task, self._normalized_config, **kwargs)
        return {
            name: generator.generate(name, framework=framework, int_dtype=self.int_dtype, float_dtype=self.float_dtype)
            for name in self.inputs
        }


class Qwen3TTSEmbeddingOpenVINOConfig(Qwen3TTSComponentOpenVINOConfig):
    """Export configuration for one Qwen3-TTS embedding table (token ids -> hidden states)."""

    _MODEL_PATCHER = Qwen3TTSEmbeddingPatcher
    VOCAB_SIZE_ATTR = "vocab_size"

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {"input_ids": {0: "batch_size", 1: "sequence_length"}}

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {"embeddings": {0: "batch_size", 1: "sequence_length"}}


class Qwen3TTSTextEmbeddingOpenVINOConfig(Qwen3TTSEmbeddingOpenVINOConfig):
    """Export configuration for the talker's text table, with ``text_projection`` baked in."""

    VOCAB_SIZE_ATTR = "text_vocab_size"


class Qwen3TTSSteppedEmbeddingOpenVINOConfig(Qwen3TTSEmbeddingOpenVINOConfig):
    """Export configuration for the code predictor's per-depth tables, stacked."""

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {**super().inputs, "step": {}}


class Qwen3TTSSpeakerEncoderOpenVINOConfig(Qwen3TTSComponentOpenVINOConfig):
    """OpenVINO export configuration for the Qwen3-TTS ECAPA-TDNN speaker encoder.

    Runs once per reference audio in voice-clone mode and produces the x-vector that is
    prefilled into the talker.
    """

    _MODEL_PATCHER = Qwen3TTSSpeakerEncoderPatcher

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {"mel_features": {0: "batch_size", 1: "mel_frames"}}

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {"speaker_embedding": {0: "batch_size"}}


class Qwen3TTSCodecEncoderOpenVINOConfig(Qwen3TTSComponentOpenVINOConfig):
    """OpenVINO export configuration for the Qwen3-TTS codec (``speech_tokenizer``) encoder.

    Turns the reference waveform into the residual code streams that seed in-context
    voice cloning.
    """

    _MODEL_PATCHER = Qwen3TTSCodecPatcher

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {"input_values": {0: "batch_size", 2: "audio_length"}}

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {"audio_codes": {0: "batch_size", 2: "code_frames"}}


class Qwen3TTSCodecDecoderOpenVINOConfig(Qwen3TTSComponentOpenVINOConfig):
    """OpenVINO export configuration for the Qwen3-TTS codec (``speech_tokenizer``) decoder.

    The vocoder that turns the generated code frames into the 24 kHz waveform, i.e. the
    Qwen3-TTS counterpart of the Qwen3-Omni ``code2wav`` submodel.
    """

    _MODEL_PATCHER = Qwen3TTSCodecPatcher

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        return {"audio_codes": {0: "batch_size", 2: "code_frames"}}

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        return {"waveform": {0: "batch_size", 2: "audio_length"}}


class BagelConfigBehavior(str, enum.Enum):
    LANGUAGE = "language"
    TEXT_EMBEDDINGS = "text_embeddings"
    VISION_EMBEDDINGS = "vision_embeddings"
    TRANSFORMER = "transformer"
    VAE_ENCODER = "vae_encoder"
    VAE_DECODER = "vae_decoder"


class BagelLanguageOpenVINOConfig(LMInputEmbedsConfigHelper):
    """
    The understanding expert of the BAGEL language model with a stateful KV cache, for text generation. `token_type_ids`
    holds the image blocks of the new tokens: 0 for text, i + 1 inside the i-th image block, which attends
    bidirectionally (`block_sequence_ids` of `BagelTextModel`, shifted by one).
    """

    SAVE_FP16_BEFORE_WEIGHT_COMPRESSION = True

    def generate_dummy_inputs(self, framework: str = "pt", **kwargs):
        dummy_inputs = super().generate_dummy_inputs(framework, **kwargs)
        batch_size, seq_len = dummy_inputs["inputs_embeds"].shape[:2]
        # a text token followed by an image block
        token_type_ids = torch.ones(batch_size, seq_len, dtype=torch.int64)
        token_type_ids[:, 0] = 0
        dummy_inputs["token_type_ids"] = token_type_ids
        return dummy_inputs

    def patch_model_for_export(self, model, model_kwargs: Optional[Dict[str, Any]] = None):
        # the BAGEL `--model-kwargs` are export options (`set_export_options`), not forward arguments
        return BagelLanguageModelPatcher(self, model)


@register_in_tasks_manager("bagel", *["image-text-to-text"], library_name="transformers")
class BagelOpenVINOConfig(OpenVINOConfig):
    """
    BAGEL for OpenVINO GenAI's `VLMPipeline` (text generation) and image pipelines (text-to-image, editing).
    - `language`: the understanding expert, stateful, for text generation (see `BagelLanguageOpenVINOConfig`).
    - `transformer`: the whole mixture-of-transformers language model, stateless with the KV cache as ports, for image
      denoising: the generation expert attends to the prompt's KV cache, and the classifier-free-guidance branches
      fork it. It runs on a single sample, without a batch dimension.
    - `text_embeddings`, `vision_embeddings`, `vae_encoder` and `vae_decoder`. The vision embeddings run on the patches
      of one image, the VAE encoder on a batch of 1, and the VAE decoder has a dynamic batch: the frames generated one
      after another, e.g. by a world model, decode in one call.

    Export options, passed with `--model-kwargs` (see `set_export_options`):
    - `num_frames`: also export `vision_embeddings_{N}img`, `vae_encoder_{N}img` and `vae_decoder_{N}img`, which take
      N same-size frames in one call with one port per frame, as the N-frame models of the original OpenVINO BAGEL
      demo (`convert_bagel_openvino.py --num-frames`).
    - `reference_weights`: the weights of that demo's export, which loads the checkpoint in FP32 and saves FP16: the
      parts outside the decoder layers and the decoder biases are saved in FP16 instead of the BF16 of the checkpoint,
      the VAE keeps its FP32 checkpoint weights, and the understanding stream is not rescaled (see
      `BagelLanguageModelPatcher`). With `--weight-format int4 --sym --group-size 128 --ratio 1.0 --backup-precision
      int8_sym --group-size-fallback adjust`, the export has the weights of that demo's INT4 export.
    - `vae_min_size`, `vae_max_size`: the sizes between which images are resized for the VAE, saved in the image
      processor (`preprocessor_config.json`); 512 and 1024 unless set. An image below `vae_min_size` is enlarged to it,
      so `vae_min_size=448, vae_max_size=448` gives 448 px edited images.
    """

    SUPPORTED_BEHAVIORS = [behavior.value for behavior in BagelConfigBehavior]
    FRAMES_BEHAVIORS = [
        BagelConfigBehavior.VISION_EMBEDDINGS,
        BagelConfigBehavior.VAE_ENCODER,
        BagelConfigBehavior.VAE_DECODER,
    ]
    NORMALIZED_CONFIG_CLASS = NormalizedConfig
    MIN_TRANSFORMERS_VERSION = "5.23.0.dev0"
    # no transformers release has BAGEL yet, only its port at 5.23.0.dev0 (versions compare without the dev suffix)
    MAX_TRANSFORMERS_VERSION = "5.23.0"
    # the parts left uncompressed by `--weight-format int4/int8` (all but the language model) are kept in FP16
    SAVE_FP16_BEFORE_WEIGHT_COMPRESSION = True
    # dummy sizes: a cached prefix followed by one image block (start, latent tokens, end), so both experts, the
    # bidirectional block and the past/present concatenation are traced; all axes are dynamic in the exported model
    DUMMY_PAST_LENGTH = 3
    DUMMY_NUM_LATENT_TOKENS = 4
    DUMMY_NUM_PATCHES = 16
    DUMMY_LATENT_SIZE = 4
    # more than one so that no batch-dependent shape is folded into the VAE decoder
    DUMMY_DECODE_BATCH = 2

    def __init__(
        self,
        config: "PretrainedConfig",
        task: str = "image-text-to-text",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: BagelConfigBehavior = BagelConfigBehavior.TRANSFORMER,
        preprocessors: Optional[List[Any]] = None,
        num_frames: int = 0,
        reference_weights: bool = False,
        **kwargs,
    ):
        super().__init__(
            config=config, task=task, int_dtype=int_dtype, float_dtype=float_dtype, preprocessors=preprocessors
        )
        self._orig_config = config
        self.reference_weights = reference_weights
        # an N-frame model is `<behavior>_<N>img`
        frames = re.fullmatch(r"(.+)_(\d+)img", str(getattr(behavior, "value", behavior)))
        self._behavior = BagelConfigBehavior(frames[1] if frames else behavior)
        self._frames = int(frames[2]) if frames else 0
        self.num_frames = num_frames
        if num_frames:
            self.SUPPORTED_BEHAVIORS = BagelOpenVINOConfig.SUPPORTED_BEHAVIORS + [
                f"{b.value}_{num_frames}img" for b in self.FRAMES_BEHAVIORS
            ]

    def _set_vae_sizes(self, sizes: Dict[str, int]):
        """Sets the VAE sizes on every saved image processor (the processor's and a standalone one)."""
        processors = [
            target
            for preprocessor in self._preprocessors or []
            for target in (preprocessor, getattr(preprocessor, "image_processor", None))
            if hasattr(target, "vae_min_size")
        ]
        if not processors:
            raise ValueError("The vae_min_size and vae_max_size export options need the BAGEL image processor")
        for processor in processors:
            min_size = sizes.get("vae_min_size", processor.vae_min_size)
            max_size = sizes.get("vae_max_size", processor.vae_max_size)
            if min_size <= 0 or max_size < min_size:
                raise ValueError(
                    f"vae_min_size must be positive and at most vae_max_size, got {min_size} and {max_size}"
                )
            processor.vae_min_size, processor.vae_max_size = min_size, max_size

    def set_export_options(self, model, model_kwargs: Optional[Dict[str, Any]]):
        """
        Applies the export options of `--model-kwargs`: `num_frames` (int), `reference_weights` (bool), and
        `vae_min_size` / `vae_max_size` (int), which are saved in the image processor as the sizes between which images
        are resized for the VAE (512 and 1024 by default), so e.g. `vae_min_size=448` gives 448 px edited images.
        """
        options = dict(model_kwargs or {})
        num_frames = int(options.pop("num_frames", 0) or 0)
        reference_weights = bool(options.pop("reference_weights", False))
        vae_sizes = {name: options.pop(name) for name in ("vae_min_size", "vae_max_size") if name in options}
        if options:
            raise ValueError(
                f"Unknown BAGEL export options {sorted(options)}, expected num_frames, reference_weights, "
                "vae_min_size, vae_max_size"
            )
        if num_frames < 0 or num_frames == 1:
            raise ValueError(f"num_frames must be 0 (no N-frame models) or at least 2, got {num_frames}")
        if reference_weights:
            bagel_reference_weights(model)
        if vae_sizes:
            self._set_vae_sizes({name: int(size) for name, size in vae_sizes.items()})
        return self.__class__(
            self._orig_config,
            task=self.task,
            int_dtype=self.int_dtype,
            float_dtype=self.float_dtype,
            behavior=self._behavior,
            preprocessors=self._preprocessors,
            num_frames=num_frames,
            reference_weights=reference_weights,
        )

    def with_behavior(self, behavior: Union[str, BagelConfigBehavior]):
        if str(getattr(behavior, "value", behavior)) == BagelConfigBehavior.LANGUAGE.value:
            text_config = self._orig_config.text_config
            # the understanding expert is a Qwen2 decoder with QK normalization
            internal_config = get_vlm_internal_text_generation_config(
                "qwen2", text_config, self.int_dtype, self.float_dtype
            )
            export_config = BagelLanguageOpenVINOConfig(
                internal_config,
                inputs_update={"token_type_ids": {0: "batch_size", 1: "sequence_length"}},
            )
            export_config._normalized_config = internal_config._normalized_config
            export_config.reference_weights = self.reference_weights
            export_config.MIN_TRANSFORMERS_VERSION = self.MIN_TRANSFORMERS_VERSION
            export_config.MAX_TRANSFORMERS_VERSION = self.MAX_TRANSFORMERS_VERSION
            return export_config
        return self.__class__(
            self._orig_config,
            task=self.task,
            int_dtype=self.int_dtype,
            float_dtype=self.float_dtype,
            behavior=behavior,
            preprocessors=self._preprocessors,
            num_frames=self.num_frames,
            reference_weights=self.reference_weights,
        )

    @staticmethod
    def _check_transformers_port(model):
        """Raises if `model` is not the BAGEL port this export is written for: only that port has the generation expert."""
        text = getattr(getattr(model, "model", None), "language_model", None)
        layers = getattr(text, "layers", None)
        missing = [
            name
            for name, present in (
                ("a `model.language_model` with layers", bool(layers)),
                (
                    "the generation expert `q_proj_moe_gen`",
                    layers is not None and hasattr(layers[0].self_attn, "q_proj_moe_gen"),
                ),
                ("the generation expert `norm_moe_gen`", hasattr(text, "norm_moe_gen")),
                ("`config.max_latent_size`", hasattr(model.config, "max_latent_size")),
                ("`config.start_of_image_token_id`", hasattr(model.config, "start_of_image_token_id")),
            )
            if not present
        ]
        if missing:
            raise ValueError(
                f"The installed transformers ({type(model).__module__}) is not compatible with the BAGEL export: it lacks "
                + ", ".join(missing)
                + ". Image generation needs a BAGEL port with both experts, see the BAGEL section of the documentation."
            )

    def get_model_for_behavior(self, model, behavior: Union[str, BagelConfigBehavior]):
        self._check_transformers_port(model)
        frames = re.fullmatch(r"(.+)_(\d+)img", str(getattr(behavior, "value", behavior)))
        if frames:
            module = {
                BagelConfigBehavior.VISION_EMBEDDINGS: BagelVisionEmbeddingsFramesForExport,
                BagelConfigBehavior.VAE_ENCODER: BagelVAEEncoderFramesForExport,
                BagelConfigBehavior.VAE_DECODER: BagelVAEDecoderFramesForExport,
            }[BagelConfigBehavior(frames[1])]
            return module(model, int(frames[2])).eval()
        if BagelConfigBehavior(behavior) == BagelConfigBehavior.TRANSFORMER:
            return BagelLanguageModelForExport(model, with_logits=self.reference_weights).eval()
        module = {
            BagelConfigBehavior.LANGUAGE: BagelUnderstandingModelForExport,
            BagelConfigBehavior.TEXT_EMBEDDINGS: BagelTextEmbeddingsForExport,
            BagelConfigBehavior.VISION_EMBEDDINGS: BagelVisionEmbeddingsForExport,
            BagelConfigBehavior.VAE_ENCODER: BagelVAEEncoderForExport,
            BagelConfigBehavior.VAE_DECODER: BagelVAEDecoderForExport,
        }[BagelConfigBehavior(behavior)]
        return module(model).eval()

    @property
    def _num_layers(self) -> int:
        return self._orig_config.text_config.num_hidden_layers

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        if self._frames:
            frames = range(self._frames)
            if self._behavior == BagelConfigBehavior.VISION_EMBEDDINGS:
                return {
                    **{f"pixel_values_{i}": {0: "num_patches"} for i in frames},
                    **{f"position_ids_{i}": {0: "num_patches"} for i in frames},
                }
            if self._behavior == BagelConfigBehavior.VAE_ENCODER:
                return {f"image_{i}": {2: "height", 3: "width"} for i in frames}
            return {f"latent_{i}": {2: "latent_height", 3: "latent_width"} for i in frames}
        if self._behavior == BagelConfigBehavior.TRANSFORMER:
            inputs = {
                "inputs_embeds": {0: "sequence_length"},
                "und_index": {0: "und_length"},
                "gen_index": {0: "gen_length"},
                "x_t": {0: "gen_length"},
                "timestep": {},
                "vae_position_ids": {0: "gen_length"},
                "attention_mask": {2: "sequence_length", 3: "total_length"},
                "position_ids": {0: "sequence_length"},
            }
            for i in range(self._num_layers):
                inputs[f"past_key_values.{i}.key"] = {2: "past_length"}
                inputs[f"past_key_values.{i}.value"] = {2: "past_length"}
            return inputs
        if self._behavior == BagelConfigBehavior.TEXT_EMBEDDINGS:
            return {"input_ids": {0: "batch_size", 1: "sequence_length"}}
        if self._behavior == BagelConfigBehavior.VISION_EMBEDDINGS:
            return {"pixel_values": {0: "num_patches"}, "position_ids": {0: "num_patches"}}
        if self._behavior == BagelConfigBehavior.VAE_ENCODER:
            return {"pixel_values": {2: "height", 3: "width"}}
        return {"latents": {0: "batch_size", 2: "latent_height", 3: "latent_width"}}

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        if self._frames:
            frames = range(self._frames)
            if self._behavior == BagelConfigBehavior.VISION_EMBEDDINGS:
                return {f"image_embeds_{i}": {0: "num_patches"} for i in frames}
            if self._behavior == BagelConfigBehavior.VAE_ENCODER:
                return {f"latent_{i}": {2: "latent_height", 3: "latent_width"} for i in frames}
            return {f"image_{i}": {2: "height", 3: "width"} for i in frames}
        if self._behavior == BagelConfigBehavior.TRANSFORMER:
            outputs = {"logits": {0: "und_length"}} if self.reference_weights else {}
            outputs["v_t"] = {0: "gen_length"}
            for i in range(self._num_layers):
                outputs[f"present.{i}.key"] = {2: "total_length"}
                outputs[f"present.{i}.value"] = {2: "total_length"}
            return outputs
        if self._behavior == BagelConfigBehavior.TEXT_EMBEDDINGS:
            return {"inputs_embeds": {0: "batch_size", 1: "sequence_length"}}
        if self._behavior == BagelConfigBehavior.VISION_EMBEDDINGS:
            return {"image_embeds": {0: "num_patches"}}
        if self._behavior == BagelConfigBehavior.VAE_ENCODER:
            return {"latent": {2: "latent_height", 3: "latent_width"}}
        return {"image": {0: "batch_size", 2: "height", 3: "width"}}

    def generate_dummy_inputs(self, framework: str = "pt", **kwargs):
        config = self._orig_config
        text = config.text_config
        if self._frames:
            single = self.with_behavior(self._behavior).generate_dummy_inputs(framework, **kwargs)
            if self._behavior == BagelConfigBehavior.VAE_DECODER:
                single = {"latents": single["latents"][:1]}
            names = {"pixel_values": "image", "latents": "latent"}
            if self._behavior == BagelConfigBehavior.VISION_EMBEDDINGS:
                names = {}
            return {
                f"{names.get(name, name)}_{i}": value.clone()
                for name, value in single.items()
                for i in range(self._frames)
            }
        if self._behavior == BagelConfigBehavior.TRANSFORMER:
            num_latents, past_len = self.DUMMY_NUM_LATENT_TOKENS, self.DUMMY_PAST_LENGTH
            seq_len = num_latents + 2
            head_dim = getattr(text, "head_dim", None) or text.hidden_size // text.num_attention_heads
            patch_dim = config.latent_patch_size**2 * config.vae_config.latent_channels
            past = torch.zeros(1, text.num_key_value_heads, past_len, head_dim)
            return {
                "inputs_embeds": torch.randn(seq_len, text.hidden_size),
                "und_index": torch.tensor([0, seq_len - 1]),
                "gen_index": torch.arange(1, seq_len - 1),
                "x_t": torch.randn(num_latents, patch_dim),
                "timestep": torch.tensor([0.5]),
                "vae_position_ids": torch.arange(num_latents),
                "attention_mask": torch.zeros(1, 1, seq_len, past_len + seq_len),
                "position_ids": torch.full((seq_len,), past_len),
                "past_key_values": [(past.clone(), past.clone()) for _ in range(self._num_layers)],
            }
        if self._behavior == BagelConfigBehavior.TEXT_EMBEDDINGS:
            return {"input_ids": torch.arange(self.DUMMY_NUM_LATENT_TOKENS + 2)[None]}
        if self._behavior == BagelConfigBehavior.VISION_EMBEDDINGS:
            vision = config.vision_config
            return {
                "pixel_values": torch.randn(self.DUMMY_NUM_PATCHES, vision.num_channels * vision.patch_size**2),
                "position_ids": torch.arange(self.DUMMY_NUM_PATCHES),
            }
        latent_size = self.DUMMY_LATENT_SIZE
        if self._behavior == BagelConfigBehavior.VAE_ENCODER:
            image_size = latent_size * 2 ** (len(config.vae_config.channel_multiplier) - 1)
            return {"pixel_values": torch.rand(1, config.vae_config.in_channels, image_size, image_size) * 2 - 1}
        return {
            "latents": torch.randn(
                self.DUMMY_DECODE_BATCH, config.vae_config.latent_channels, latent_size, latent_size
            )
        }

    def patch_model_for_export(self, model, model_kwargs: Optional[Dict[str, Any]] = None):
        # the BAGEL `--model-kwargs` are export options (`set_export_options`), not forward arguments
        if self._behavior == BagelConfigBehavior.TRANSFORMER:
            return BagelLanguageModelPatcher(self, model)
        if self._behavior == BagelConfigBehavior.TEXT_EMBEDDINGS:
            return ModelPatcher(self, model)
        return BagelAttentionPatcher(self, model)
