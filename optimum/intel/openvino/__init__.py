#  Copyright 2022 The HuggingFace Team. All rights reserved.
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

import logging
import warnings

from ..utils.import_utils import (
    _openvino_version,
    is_diffusers_available,
    is_nncf_available,
    is_nncf_version,
    is_openvino_version,
    is_sentence_transformers_available,
)
from .utils import (
    OV_DECODER_NAME,
    OV_DECODER_WITH_PAST_NAME,
    OV_DETOKENIZER_NAME,
    OV_ENCODER_NAME,
    OV_TOKENIZER_NAME,
    OV_XML_FILE_NAME,
)


warnings.simplefilter(action="ignore", category=FutureWarning)


logger = logging.getLogger(__name__)


if is_openvino_version("<", "2025.4.0"):
    logger.warning(
        "Optimum-intel requires OpenVINO version 2025.4.0 or higher. "
        "Please upgrade OpenVINO to version 2025.4 or later. "
        f"The current version of OpenVINO is {_openvino_version}."
    )

from .configuration import (
    OVConfig,
    OVMixedQuantizationConfig,
    OVPipelineQuantizationConfig,
    OVQuantizationConfig,
    OVWeightQuantizationConfig,
)


if is_nncf_available():
    import nncf

    if is_nncf_version("<", "2.19"):
        logger.warning(
            "NNCF version 2.19 or higher is required to use NNCF-based quantization. "
            f"Please upgrade your NNCF installation. The current version of NNCF is {nncf.__version__}."
        )
    from .quantization import OVCalibrationDataset, OVQuantizer


from .modeling import (
    OVModelForAudioClassification,
    OVModelForAudioFrameClassification,
    OVModelForAudioXVector,
    OVModelForCTC,
    OVModelForCustomTasks,
    OVModelForFeatureExtraction,
    OVModelForImageClassification,
    OVModelForMaskedLM,
    OVModelForQuestionAnswering,
    OVModelForSequenceClassification,
    OVModelForTokenClassification,
    OVModelForZeroShotImageClassification,
)
from .modeling_decoder import OVModelForCausalLM
from .modeling_dflash import OVAssistantForCausalLM
from .modeling_gemma4_mtp import (
    Gemma4AssistantOVForCausalLM,
    OVAssistantForCausalLM,
)
# lazy via module __getattr__ — must be reachable as attributes of this package
from .modeling_gemma4_mtp import Gemma4OVForCausalLM, OVGemma4ForCausalLM  # noqa: F401
from .modeling_open_clip import (
    OVModelOpenCLIPForZeroShotImageClassification,
    OVModelOpenCLIPText,
    OVModelOpenCLIPVisual,
)
from .modeling_sam import OVSamModel
from .modeling_seq2seq import (
    OVModelForImageTextToText,
    OVModelForPix2Struct,
    OVModelForSeq2SeqLM,
    OVModelForSpeechSeq2Seq,
    OVModelForVision2Seq,
)
from .modeling_text2speech import OVModelForTextToSpeechSeq2Seq
from .modeling_visual_language import (
    OVModelForMultimodalLM,
    OVModelForVisualCausalLM,
    OVModelForVisualSequenceClassification,
)


if is_diffusers_available():
    from .modeling_diffusion import (
        OVDiffusionPipeline,
        OVFlux2KleinPipeline,
        OVFluxFillPipeline,
        OVFluxImg2ImgPipeline,
        OVFluxInpaintPipeline,
        OVFluxPipeline,
        OVLatentConsistencyModelImg2ImgPipeline,
        OVLatentConsistencyModelPipeline,
        OVLTX2ConditionPipeline,
        OVLTX2ImageToVideoPipeline,
        OVLTX2Pipeline,
        OVLTXImageToVideoPipeline,
        OVLTXPipeline,
        OVPipelineForImage2Image,
        OVPipelineForImage2Video,
        OVPipelineForInpainting,
        OVPipelineForText2Image,
        OVPipelineForText2Video,
        OVQwenImage21Img2ImgPipeline,
        OVQwenImage21Pipeline,
        OVQwenImagePipeline,
        OVSanaPipeline,
        OVSanaSprintPipeline,
        OVStableDiffusion3Img2ImgPipeline,
        OVStableDiffusion3InpaintPipeline,
        OVStableDiffusion3Pipeline,
        OVStableDiffusionImg2ImgPipeline,
        OVStableDiffusionInpaintPipeline,
        OVStableDiffusionPipeline,
        OVStableDiffusionXLImg2ImgPipeline,
        OVStableDiffusionXLInpaintPipeline,
        OVStableDiffusionXLPipeline,
        OVZImageImg2ImgPipeline,
        OVZImageInpaintPipeline,
        OVZImagePipeline,
    )


if is_sentence_transformers_available():
    from .modeling_sentence_transformers import OVSentenceTransformer
