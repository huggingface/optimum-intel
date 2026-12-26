#  Copyright 2026 The HuggingFace Team. All rights reserved.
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

import re
import subprocess
import sys
import textwrap
import unittest

from parameterized import parameterized
from utils_tests import (
    ARCH_TO_MODEL_CLASS,
    MODEL_NAMES,
    OPENVINO_DEVICE,
    REMOTE_CODE_MODELS,
    get_supported_model_for_library,
)

from optimum.intel.utils.import_utils import (
    is_diffusers_version,
    is_funasr_available,
    is_qwen_tts_available,
    is_transformers_version,
)


# Expected transformations per architecture, separated by stage:
#   "convert" — MoC (Model Optimizer Common) transformations applied during model conversion
#   "compile" — device-specific transformations applied during compilation (e.g. CPU)
#
# Architectures are filtered by get_supported_model_for_library and will be excluded if
# export config MIN/MAX_TRANSFORMERS_VERSION don't match the installed transformers version.
ARCH_TO_EXPECTED_TRANSFORMATIONS = {
    "qwen3_moe": {
        "convert": [
            "SDPAFusion",
            "MakeStateful",
            "CommonFusions",
        ],
        "compile": [
            "StatefulSDPAFusion",
            "SDPASubgraphFusion",
            "RoPEFusionGPTNEOX",
            "RoPEFusionPreprocess",
            "RoPEFusion",
            "CausalMaskPreprocessFusion",
            "CommonDecompositions",
            "ConvertSoftMax8ToSoftMax1",
            "ConvertScatterElementsUpdate12ToScatterElementsUpdate3",
            "ConvertBroadcast3",
            "ConvertTiledMoeBlockToGatherMatmuls",
            "ConvertMatMulToFC",
            "ConvertToPowerStatic",
            "ConvertToSwishCPU",
        ],
    },
    "llama4": {
        "convert": [
            "SDPAFusion",
            "StatefulSDPAFusion",
            "SDPASubgraphFusion",
            "MakeStateful",
            "CompressedGatherTransformation",
            "DecompressionHandling",
            "LinOpSequenceFusion",
            "CommonDecompositions",
            "CommonOptimizations",
            "DisableDecompressionConvertConstantFolding",
            "EnableDecompressionConvertConstantFolding",
        ],
        "compile": [
            "RoPEFusionGPTNEOX",
            "RoPEFusion",
            "CausalMaskPreprocessFusion",
            "ConvertMatMulToFC",
            "ConvertToCPUSpecificOpset",
            "ConvertToPowerStatic",
            "ConvertToSwishCPU",
            "Snippets",
            "Tokenization",
            "ConvertBroadcast3",
        ],
    },
    "lfm2": {
        "convert": [
            "SDPAFusion",
            "StatefulSDPAFusion",
            "SDPASubgraphFusion",
            "MakeStateful",
            "RoPEFusionGPTNEOX",
            "RoPEFusionPreprocess",
            "RoPEFusion",
            "CausalMaskPreprocessFusion",
            "DecompressionHandling",
            "TransposeMatMul",
            "TSShapeOfForward",
            "DisableDecompressionConvertConstantFolding",
            "EnableDecompressionConvertConstantFolding",
        ],
        "compile": [
            "ConvertMatMulToFC",
            "ConvertToCPUSpecificOpset",
            "ConvertToSwishCPU",
            "Snippets",
            "Tokenization",
        ],
    },
    "afmoe": {
        "convert": [
            "SDPAFusion",
            "MakeStateful",
            "TransposeMatMul",
        ],
        "compile": [
            "StatefulSDPAFusion",
            "SDPASubgraphFusion",
            "RoPEFusionGPTNEOX",
            "RoPEFusionPreprocess",
            "RoPEFusion",
            "CausalMaskPreprocessFusion",
            "CommonDecompositions",
            "ConvertScatterElementsUpdate12ToScatterElementsUpdate3",
            "ConvertBroadcast3",
            "ConvertTiledMoeBlockToGatherMatmuls",
            "ConvertMatMulToFC",
            "ConvertToPowerStatic",
            "ConvertToSwishCPU",
        ],
    },
    "lfm2_moe": {
        "convert": [
            "SDPAFusion",
            "MakeStateful",
            "TransposeMatMul",
        ],
        "compile": [
            "TSShapeOfForward",
            "StatefulSDPAFusion",
            "SDPASubgraphFusion",
            "CommonDecompositions",
            "LinOpSequenceFusion",
            "RoPEFusionGPTNEOX",
            "RoPEFusionPreprocess",
            "RoPEFusion",
            "CausalMaskPreprocessFusion",
            "ConvertTiledMoeBlockToGatherMatmuls",
            "ConvertMatMulToFC",
            "ConvertToPowerStatic",
            "ConvertToSwishCPU",
            "MoveReadValueInputsToSubgraph",
            "MulAddToFMA",
        ],
    },
    # The MoE transformations depend on the experts patch, see below. The Mamba2 fusions (FuseSSMLoop,
    # SelectiveSSMFusion) are only registered in SDPA -> PagedAttention, so they are checked in test_cb_compatible.py
    "nemotron_h": {
        "model_class": "OVModelForCausalLM",
        "convert": [
            "SDPAFusion",
            "MakeStateful",
        ],
        "compile": [
            "StatefulSDPAFusion",
            "SDPASubgraphFusion",
            "CausalMaskPreprocessFusion",
            "CommonDecompositions",
            "ConvertMatMulToFC",
            "ConvertToPowerStatic",
            "ConvertToSwishCPU",
        ],
    },
    # gated attention, sigmoid + bias router, packed experts in the tiled 3-GEMM form fused to GatherMatmul on CPU
    "minicpm5_moe": {
        "convert": [
            "SDPAFusion",
            "MakeStateful",
            "TransposeMatMul",
        ],
        "compile": [
            "StatefulSDPAFusion",
            "SDPASubgraphFusion",
            "CommonDecompositions",
            "RoPEFusionGPTNEOX",
            "RoPEFusionPreprocess",
            "RoPEFusion",
            "CausalMaskPreprocessFusion",
            "ConvertTiledMoeBlockToGatherMatmuls",
            "ConvertMatMulToFC",
            "ConvertToPowerStatic",
            "ConvertToSwishCPU",
        ],
    },
    # hybrid short conv + full / sliding window attention, sandwich RMSNorm, per-layer-type RoPE
    "lfm3": {
        "convert": [
            "SDPAFusion",
            "MakeStateful",
            "TransposeMatMul",
            "DecompressionHandling",
        ],
        "compile": [
            "RMSFusion",
            "RoPEFusion",
            "RoPEFusionGPTNEOX",
            "RoPEFusionPreprocess",
            "StatefulSDPAFusion",
            "SDPASubgraphFusion",
            "CausalMaskPreprocessFusion",
            "ConvertBroadcast3",
            "ConvertMatMulToFC",
            "ConvertToCPUSpecificOpset",
            "ConvertToSwishCPU",
            "Snippets",
            "Tokenization",
        ],
    },
    # same language model as lfm3, plus the vision encoder (2D RoPE attention, depthwise conv) and projector
    "lfm3_vl": {
        "convert": [
            "SDPAFusion",
            "MakeStateful",
            "TransposeMatMul",
            "CommonFusions",
            "DecompressionHandling",
        ],
        "compile": [
            "RMSFusion",
            "RoPEFusion",
            "RoPEFusionGPTNEOX",
            "RoPEFusionPreprocess",
            "StatefulSDPAFusion",
            "SDPASubgraphFusion",
            "CausalMaskPreprocessFusion",
            "BroadcastMatMulFusion",
            "MultiplyFusions",
            "FullyConnectedBiasFusion",
            "ConvertBroadcast3",
            "ConvertMatMulToFC",
            "ConvertToCPUSpecificOpset",
            "ConvertToPowerStatic",
            "ConvertToSwishCPU",
            "Snippets",
            "Tokenization",
        ],
    },
    # the LFM3-VL language model and vision encoder, plus the speech encoder, depth decoder and codec decoder
    "lfm3_omni": {
        "convert": [
            "SDPAFusion",
            "MakeStateful",
            "TransposeMatMul",
            "CommonFusions",
            "DecompressionHandling",
        ],
        "compile": [
            "RMSFusion",
            "RoPEFusion",
            "RoPEFusionGPTNEOX",
            "RoPEFusionPreprocess",
            "StatefulSDPAFusion",
            "SDPASubgraphFusion",
            "CausalMaskPreprocessFusion",
            "BroadcastMatMulFusion",
            "MultiplyFusions",
            "FullyConnectedBiasFusion",
            "ConvertBroadcast3",
            "ConvertMatMulToFC",
            "ConvertToCPUSpecificOpset",
            "ConvertToPowerStatic",
            "ConvertToSwishCPU",
            "Snippets",
            "Tokenization",
        ],
    },
    "qwen3_5_moe": {
        "convert": [
            "SDPAFusion",
            "MakeStateful",
            "TransposeMatMul",
            "TransposeConvert",
            "CommonFusions",
            "ReshapeAMatMul",
            "EliminateScatterUpdate",
        ],
        "compile": [
            "StatefulSDPAFusion",
            "SDPASubgraphFusion",
            "TSShapeOfForward",
            "RoPEFusionGPTNEOX",
            "RoPEFusionIOSlicing",
            "RoPEFusionPreprocess",
            "RoPEFusion",
            "CausalMaskPreprocessFusion",
            "CommonDecompositions",
            "ConvertSoftMax8ToSoftMax1",
            "ConvertScatterElementsUpdate12ToScatterElementsUpdate3",
            "ConvertBroadcast3",
            "ConvertTiledMoeBlockToGatherMatmuls",
            "ConvertMatMulToFC",
            "ConvertToPowerStatic",
            "ConvertToSwishCPU",
        ],
    },
    "gemma4_moe": {
        "convert": [
            "SDPAFusion",
            "SDPAFusionMatcher",
            "MakeStateful",
            "TransposeMatMul",
            "TransposeConvert",
            "CommonFusions",
            "LinOpSequenceFusion",
            "BroadcastTransition",
        ],
        "compile": [
            "StatefulSDPAFusion",
            "SDPASubgraphFusion",
            "CommonDecompositions",
            "LinOpSequenceFusion",
            "MultiplyFusions",
            "ConvertSoftMax8ToSoftMax1",
            "ConvertScatterElementsUpdate12ToScatterElementsUpdate3",
            "ConvertBroadcast3",
            "RoPEFusionGPTNEOX",
            "RoPEFusion",
            "CausalMaskPreprocessFusion",
            "RMSFusion",
            "ConvertTiledMoeBlockToGatherMatmuls",
            "ConvertMatMulToFC",
            "ConvertToPowerStatic",
        ],
    },
    "gemma4_unified": {
        "convert": [
            "SDPAFusion",
            "SDPAFusionMatcher",
            "MakeStateful",
            "TransposeMatMul",
            "CommonFusions",
            "BroadcastTransition",
        ],
        "compile": [
            "StatefulSDPAFusion",
            "SDPASubgraphFusion",
            "CommonDecompositions",
            "LinOpSequenceFusion",
            "MultiplyFusions",
            "ConvertBroadcast3",
            "RoPEFusionGPTNEOX",
            "RoPEFusion",
            "CausalMaskPreprocessFusion",
            "ConvertMatMulToFC",
            "ConvertToPowerStatic",
        ],
    },
    "qwen3_tts": {
        # Qwen3-TTS is exported component-wise into stateless graphs, so there is no
        # MakeStateful/StatefulSDPAFusion here; what is checked is that the talker and code
        # predictor stacks still get the usual decoder fusions (RoPE, SDPA subgraph, matmul
        # conversion) and that the compressed embedding tables go through the decompression
        # path rather than being folded to full precision.
        "model_class": "OVModelForTextToSpeechSeq2Seq",
        "convert": [
            "CommonOptimizations",
            "CompressedGatherTransformation",
            "DecompressionHandling",
            "EnableDecompressionConvertConstantFolding",
        ],
        "compile": [
            "SDPASubgraphFusion",
            "CommonDecompositions",
            "RoPEFusion",
            "RoPEFusionGPTNEOX",
            "RoPEFusionPreprocess",
            "CausalMaskPreprocessFusion",
            "ConvertMatMulToFC",
            "ConvertToPowerStatic",
            "ConvertToSwishCPU",
            "ConvertSoftMax8ToSoftMax1",
            "ConvertBroadcast3",
            "ConvertToCPUSpecificOpset",
        ],
    },
    "sense_voice": {
        # SenseVoiceModelPatcher exports the SANM attention with F.scaled_dot_product_attention, so the
        # PyTorch frontend emits ScaledDotProductAttention directly; the CPU plugin then fuses it into its
        # SDPA subgraph. The exact op count is checked in test_asr.py::test_sense_voice_sdpa_with_padding_mask.
        "model_class": "OVModelForSpeechSeq2Seq",
        "convert": [
            "ConvertConvertLike",
            "DecomposeListTupleResults",
            "ListConstructReplacer",
            "ReverseShapeAndTypeInfer",
            "SharedOpOptimization",
            "DisableShapeOfConstantFolding",
            "ConstantFolding",
            "ShapeOfConstFolding",
            "SmartReshape",
            "EliminateConvert",
            "EliminateGatherUnsqueeze",
            "NopElimination",
            "GroupedGatherElimination",
            "CommonFusions",
            "ConcatFusion",
            "PackMultiHeadAttention",
            "SymbolicPropagation",
            "SDPAFusion",
            "OptimizeSymbolsUsedAsValues",
            "ReshapeOptimizations",
            "SymbolicOptimizations",
        ],
        "compile": [
            "MarkShapeOfSubgraphs",
            "SymbolicPropagation",
            "OptimizeSymbolsUsedAsValues",
            "SharedOpOptimization",
            "SDPASubgraphFusion",
            "GatedDeltaNetFusion",
            "ConstantFolding",
            "NopElimination",
            "SymbolicOptimizations",
            "MarkDividesInShapeSubgraphs",
            "CommonDecompositions",
            "MultiplyFusions",
            "ConvertSoftMax8ToSoftMax1",
            "StridesOptimization",
            "TransposeSinking",
            "ConvertShapeOf3",
            "ConvertBroadcast3",
            "MoveEltwiseUpThroughDataMov",
            "RoPEFusion",
            "CausalMaskPreprocessFusion",
            "SnippetsMarkSkipped",
            "EnumerateNodes",
            "TokenizeMHASnippets",
            "CommonOptimizations",
            "ConvertMatMulToFC",
            "FullyConnectedBiasFusion",
            "ConvertToPowerStatic",
            "AnalyzeBroadcastableInputs",
            "MatMulToBrgemm",
            "FuseTransposeBrgemm",
            "SoftmaxDecomposition",
            "BrgemmToBrgemmCPU",
            "EliminateBrgemmCopyB",
        ],
    },
    "qwen3_omni_moe": {
        "convert": [
            "SDPAFusion",
            "MakeStateful",
            "TransposeMatMul",
            "CommonFusions",
        ],
        "compile": [
            "StatefulSDPAFusion",
            "SDPASubgraphFusion",
            "CommonDecompositions",
            "RoPEFusionGPTNEOX",
            "RoPEFusionPreprocess",
            "RoPEFusion",
            "CausalMaskPreprocessFusion",
            "ConvertSoftMax8ToSoftMax1",
            "ConvertScatterElementsUpdate12ToScatterElementsUpdate3",
            "ConvertBroadcast3",
            "ConvertTiledMoeBlockToGatherMatmuls",
            "ConvertMatMulToFC",
            "ConvertToPowerStatic",
            "ConvertToSwishCPU",
        ],
    },
    "muse_glimmer": {
        "convert": [
            "SDPAFusion",
            "SDPAFusionMatcher",
            "MakeStateful",
            "TransposeConvert",
            "CommonFusions",
            "LinOpSequenceFusion",
            "ReshapeAMatMul",
        ],
        "compile": [
            "StatefulSDPAFusion",
            "SDPASubgraphFusion",
            "CommonDecompositions",
            "MultiplyFusions",
            "ConvertSoftMax8ToSoftMax1",
            "ConvertBroadcast3",
            "RoPEFusionGPTNEOX",
            "RoPEFusion",
            "CausalMaskPreprocessFusion",
            "RMSFusion",
            "ConvertMatMulToFC",
            "ConvertToPowerStatic",
            "ConvertToSwishCPU",
        ],
    },
    "muse_glimmer_assistant": {
        "model_class": "OVAssistantForCausalLM",
        "convert": [
            "SDPAFusion",
            "MakeStateful",
        ],
        "compile": [
            "StatefulSDPAFusion",
            "CommonDecompositions",
            "ConvertBroadcast3",
            "RoPEFusionGPTNEOX",
            "RoPEFusion",
            "RMSFusion",
            "ConvertMatMulToFC",
            "ConvertToSwishCPU",
        ],
    },
    "minicpmv4_7": {
        "convert": [
            "SDPAFusion",
            "MakeStateful",
            "CommonFusions",
            "TransposeConvert",
        ],
        "compile": [
            "StatefulSDPAFusion",
            "SDPASubgraphFusion",
            "CommonDecompositions",
            "MultiplyFusions",
            "ConvertSoftMax8ToSoftMax1",
            "ConvertBroadcast3",
            "RoPEFusionGPTNEOX",
            "RoPEFusionPreprocess",
            "RoPEFusion",
            "CausalMaskPreprocessFusion",
            "RMSFusion",
            "GatedDeltaNetFusion",
            "ConvertTiledMoeBlockToGatherMatmuls",
            "ConvertMatMulToFC",
            "ConvertToPowerStatic",
            "ConvertToSwishCPU",
        ],
    },
    "minicpmv4_6": {
        "convert": [
            "SDPAFusion",
            "MakeStateful",
            "CommonFusions",
            "TransposeConvert",
        ],
        "compile": [
            "StatefulSDPAFusion",
            "SDPASubgraphFusion",
            "CommonDecompositions",
            "MultiplyFusions",
            "ConvertSoftMax8ToSoftMax1",
            "ConvertBroadcast3",
            "RoPEFusionGPTNEOX",
            "RoPEFusionPreprocess",
            "RoPEFusion",
            "CausalMaskPreprocessFusion",
            "RMSFusion",
            "GatedDeltaNetFusion",
            "ConvertMatMulToFC",
            "ConvertToSwishCPU",
        ],
    },
    "minicpm_ocr": {
        "convert": [
            "SDPAFusion",
            "MakeStateful",
            "CommonFusions",
            "TransposeConvert",
        ],
        "compile": [
            "StatefulSDPAFusion",
            "SDPASubgraphFusion",
            "CommonDecompositions",
            "MultiplyFusions",
            "ConvertSoftMax8ToSoftMax1",
            "ConvertBroadcast3",
            "RoPEFusionGPTNEOX",
            "RoPEFusionPreprocess",
            "RoPEFusion",
            "CausalMaskPreprocessFusion",
            "RMSFusion",
            "GatedDeltaNetFusion",
            "ConvertMatMulToFC",
            "ConvertToSwishCPU",
        ],
    },
    "deepseek_ocr2": {
        "model_class": "OVModelForVisualCausalLM",
        "convert": [
            "SDPAFusion",
            "MakeStateful",
            "TransposeMatMul",
        ],
        "compile": [
            "StatefulSDPAFusion",
            "SDPASubgraphFusion",
            "CommonDecompositions",
            "RoPEFusionGPTNEOX",
            "RoPEFusionPreprocess",
            "RoPEFusion",
            "CausalMaskPreprocessFusion",
            "ConvertSoftMax8ToSoftMax1",
            "ConvertScatterElementsUpdate12ToScatterElementsUpdate3",
            "ConvertBroadcast3",
            "ConvertMatMulToFC",
            "ConvertToPowerStatic",
            "ConvertToSwishCPU",
        ],
    },
    "ministral3": {
        # ministral3 is the text-decoder config used inside Mistral3ForConditionalGeneration, so it
        # is loaded through the VLM class even though the checked transformations are all in its
        # decoder submodel (dense Mistral attention/RoPE/RMSNorm, no MoE routing).
        "model_class": "OVModelForVisualCausalLM",
        "convert": [
            "SDPAFusion",
            "MakeStateful",
            "DecompressionHandling",
        ],
        "compile": [
            "StatefulSDPAFusion",
            "SDPASubgraphFusion",
            "CommonDecompositions",
            "RoPEFusionGPTNEOX",
            "RoPEFusionPreprocess",
            "RoPEFusion",
            "CausalMaskPreprocessFusion",
            "RMSFusion",
            "MultiplyFusions",
            "ConvertSoftMax8ToSoftMax1",
            "ConvertBroadcast3",
            "ConvertMatMulToFC",
            "ConvertToPowerStatic",
            "ConvertToSwishCPU",
        ],
    },
    "olmo3": {
        # dense decoder (Olmo2 attention with q/k RMSNorm) with interleaved sliding window / full attention layers
        "convert": [
            "SDPAFusion",
            "MakeStateful",
            "DecompressionHandling",
        ],
        "compile": [
            "StatefulSDPAFusion",
            "SDPASubgraphFusion",
            "CommonDecompositions",
            "RoPEFusionGPTNEOX",
            "RoPEFusionPreprocess",
            "RoPEFusion",
            "ConvertBroadcast3",
            "ConvertMatMulToFC",
            "ConvertToPowerStatic",
            "ConvertToSwishCPU",
        ],
    },
    "qwen4_exp": {
        # Gated DeltaNet + QSA language model with MoE
        "model_class": "OVModelForVisualCausalLM",
        "convert": [
            "SDPAFusion",
            "MakeStateful",
            "TransposeMatMul",
            "TransposeConvert",
            "CommonFusions",
            "ReshapeAMatMul",
            "LinOpSequenceFusion",
        ],
        "compile": [
            "GatedDeltaNetFusion",
            "FuseGDNLoop",
            # QSA fusions
            "FuseQSAIndexerQuery",
            "FuseQSAIndexer",
            "SparseAttentionKVCacheFusion",
            # hyper-connection fusions
            "GatedResidualReadFusion",
            "GatedResidualWriteSinkReshape",
            "GatedResidualFusion",
            "SDPASubgraphFusion",
            "RMSFusion",
            "RoPEFusionGPTNEOX",
            "RoPEFusionIOSlicing",
            "RoPEFusionPreprocess",
            "RoPEFusion",
            "CausalMaskPreprocessFusion",
            "CommonDecompositions",
            "ConvertSoftMax8ToSoftMax1",
            "ConvertScatterElementsUpdate12ToScatterElementsUpdate3",
            "ConvertBroadcast3",
            "ConvertTiledMoeBlockToGatherMatmuls",
            "ConvertMatMulToFC",
            "ConvertToPowerStatic",
            "ConvertToSwishCPU",
        ],
    },
}

ARCH_TO_EXPECTED_TRANSFORMATIONS["qwen4_moe"] = ARCH_TO_EXPECTED_TRANSFORMATIONS["qwen4_exp"]
# dense MLP: without the transformations of MoE
_QWEN4_MOE_TRANSFORMATIONS = (
    "TransposeMatMul",
    "ConvertScatterElementsUpdate12ToScatterElementsUpdate3",
    "ConvertTiledMoeBlockToGatherMatmuls",
)
ARCH_TO_EXPECTED_TRANSFORMATIONS["qwen4"] = {
    **ARCH_TO_EXPECTED_TRANSFORMATIONS["qwen4_exp"],
    **{
        stage: [
            name
            for name in ARCH_TO_EXPECTED_TRANSFORMATIONS["qwen4_exp"][stage]
            if name not in _QWEN4_MOE_TRANSFORMATIONS
        ]
        for stage in ("convert", "compile")
    },
}

if is_transformers_version(">=", "5.0.0"):
    ARCH_TO_EXPECTED_TRANSFORMATIONS["qwen3_moe"]["convert"].extend(
        [
            "TransposeMatMul",
            "ReshapeAMatMul",
        ]
    )

# From transformers 5.13, the NemotronH experts use the grouped MatMul patch and become GatherMatmul.
# Before that they use ov_batched_mm: its transposed expert weights give TransposeMatMul, and its non-gated experts
# (up -> relu2 -> down) do not match ConvertTiledMoeBlockToGatherMatmuls
if is_transformers_version(">=", "5.13"):
    ARCH_TO_EXPECTED_TRANSFORMATIONS["nemotron_h"]["compile"].append("ConvertGroupedMatMulToGatherMatmul")
else:
    ARCH_TO_EXPECTED_TRANSFORMATIONS["nemotron_h"]["convert"].append("TransposeMatMul")


# filter architectures depending on min/max transformers supported versions
# Architectures exported through an out-of-tree library are not part of the transformers set,
# so they are kept explicitly and gated on that library being installed.
_NON_TRANSFORMERS_ARCHS = {
    "qwen3_tts": is_qwen_tts_available(),
    "sense_voice": is_funasr_available(),
}

ARCH_TO_EXPECTED_TRANSFORMATIONS = {
    arch: v
    for arch, v in ARCH_TO_EXPECTED_TRANSFORMATIONS.items()
    if arch in get_supported_model_for_library("transformers") or _NON_TRANSFORMERS_ARCHS.get(arch, False)
}


# DFlash and DSpark drafts have the model type of their backbone decoder (qwen3), so they are added after the
# transformers filter above. They load through OVModelForCausalLM, as in test_exporters_cli.
_DFLASH_DRAFT_TRANSFORMATIONS = {
    "model_class": "OVModelForCausalLM",
    "convert": [
        "SDPAFusion",
        "MakeStateful",
    ],
    "compile": [
        "StatefulSDPAFusion",
        "SDPASubgraphFusion",
        "CommonDecompositions",
        "ConvertBroadcast3",
        "RoPEFusionGPTNEOX",
        "RoPEFusionPreprocess",
        "RoPEFusion",
        "RMSFusion",
        "ConvertMatMulToFC",
        "ConvertToSwishCPU",
    ],
}
ARCH_TO_EXPECTED_TRANSFORMATIONS["qwen3_dflash"] = _DFLASH_DRAFT_TRANSFORMATIONS
ARCH_TO_EXPECTED_TRANSFORMATIONS["qwen3_dflash2"] = _DFLASH_DRAFT_TRANSFORMATIONS
# The Gemma4 MTP assistant is a stateless graph (the key/value states of the target are its inputs), so it has no
# MakeStateful/StatefulSDPAFusion; its attention is matched as a plain SDPA subgraph. The tiny assistant needs
# the Gemma4 assistant classes of transformers 5.8.
if is_transformers_version(">=", "5.8"):
    ARCH_TO_EXPECTED_TRANSFORMATIONS["gemma4_assistant"] = {
        "model_class": "OVAssistantForCausalLM",
        "convert": [
            "SDPAFusion",
            "TransposeMatMul",
        ],
        "compile": [
            "SDPASubgraphFusion",
            "CommonDecompositions",
            "ConvertSoftMax8ToSoftMax1",
            "ConvertBroadcast3",
            "RoPEFusionGPTNEOX",
            "RoPEFusion",
            "CausalMaskPreprocessFusion",
            "RMSFusion",
            "ConvertMatMulToFC",
            "ConvertToPowerStatic",
        ],
    }
# DSpark drafts describe their RoPE in the rope_parameters of transformers 5, which earlier versions misread.
if is_transformers_version(">=", "5"):
    ARCH_TO_EXPECTED_TRANSFORMATIONS["minicpmv4_7_dspark"] = _DFLASH_DRAFT_TRANSFORMATIONS


# Diffusion architectures are loaded through a pipeline class and live in the diffusers library (not
# transformers), so they are added after the transformers filter above with an explicit `model_class`.
# QwenImage's real-valued rotary embedding is written so the traced subgraph matches the GPT-NeoX
# rotate-half matcher (`RoPEFusionGPTNEOX`), which OpenVINO fuses into the dedicated
# `ov::op::internal::RoPE` op; the parent `RoPEFusion` pass reports it as applied.
if is_diffusers_version(">=", "0.35.0"):
    ARCH_TO_EXPECTED_TRANSFORMATIONS["qwenimage"] = {
        "model_class": "OVDiffusionPipeline",
        "convert": [],
        "compile": [
            "RoPEFusionGPTNEOX",
            "RoPEFusion",
        ],
    }

# Qwen-Image-2.1 rotates interleaved pairs; the exported graph de-interleaves them into the same rotate-half
# layout, so its transformer RoPE fuses through the same GPT-NeoX matcher.
if is_diffusers_version(">=", "0.41.0.dev0"):
    ARCH_TO_EXPECTED_TRANSFORMATIONS["qwenimage21"] = {
        "model_class": "OVDiffusionPipeline",
        "convert": [
            "CommonFusions",
            "ConstantFolding",
            "MOC",
            "MultiplyFusions",
            "ReshapeOptimizations",
            "SDPAFusion",
            "ShapeOfConstFolding",
            "SharedOpOptimization",
            "SmartReshape",
        ],
        "compile": [
            "CommonDecompositions",
            "CommonOptimizations",
            "FullyConnectedBiasFusion",
            "RMSFusion",
            "RoPEFusion",
            "RoPEFusionGPTNEOX",
            "RoPEFusionPreprocess",
            "SDPASubgraphFusion",
        ],
    }


if is_diffusers_version(">=", "0.38.0"):
    ARCH_TO_EXPECTED_TRANSFORMATIONS["ltx2"] = {
        "model_class": "OVLTX2Pipeline",
        "convert": [
            "SDPAFusion",
            "PackMultiHeadAttention",
            "CommonFusions",
            "TransposeConvert",
            "ReverseInputChannelsFusion",
            "BroadcastTransition",
        ],
        "compile": [
            "CausalMaskPreprocessFusion",
            "CommonDecompositions",
            "ConvertBroadcast3",
            "ConvertMatMulToFC",
            "ConvertSoftMax8ToSoftMax1",
            "ConvertToCPUSpecificOpset",
            "ConvertToPowerStatic",
            "ConvertToSwishCPU",
            "DecompressionHandling",
            "LinOpSequenceFusion",
            "MultiplyFusions",
            "RoPEFusion",
            "RoPEFusionGPTNEOX",
            "SDPASubgraphFusion",
            "Snippets",
            "Tokenization",
        ],
    }

if is_diffusers_version(">=", "0.40.0"):
    _ltx2 = ARCH_TO_EXPECTED_TRANSFORMATIONS["ltx2"]
    ARCH_TO_EXPECTED_TRANSFORMATIONS["ltx2.3"] = {
        "model_class": "OVLTX2Pipeline",
        "convert": list(_ltx2["convert"]),
        "compile": list(_ltx2["compile"]),
    }
    if is_transformers_version(">=", "5.10.0"):
        ARCH_TO_EXPECTED_TRANSFORMATIONS["ltx2.5"] = {
            "model_class": "OVLTX2Pipeline",
            # TransposeConvert has nothing to match in the LTX-2.5 export
            "convert": [t for t in _ltx2["convert"] if t != "TransposeConvert"],
            "compile": list(_ltx2["compile"]),
        }


if is_diffusers_version(">=", "0.33.0"):
    ARCH_TO_EXPECTED_TRANSFORMATIONS["ltx-video-0.9.5"] = {
        "model_class": "OVLTXPipeline",
        "convert": [
            "CommonFusions",
            "ConstantFolding",
            "MOC",
            "ReshapeOptimizations",
            "SDPAFusion",
            "ShapeOfConstFolding",
            "SharedOpOptimization",
            "SmartReshape",
        ],
        "compile": [
            "CausalMaskPreprocessFusion",
            "CommonDecompositions",
            "CommonOptimizations",
            "ConvertBroadcast3",
            "ConvertMatMulToFC",
            "ConvertSoftMax8ToSoftMax1",
            "ConvertToCPUSpecificOpset",
            "ConvertToPowerStatic",
            "ConvertToSwishCPU",
            "DecompressionHandling",
            "FullyConnectedBiasFusion",
            "FuseTransposeBrgemm",
            "LinOpSequenceFusion",
            "MultiplyFusions",
            "RMSFusion",
            "RoPEFusion",
            "RoPEFusionLtxVideo",
            "SDPASubgraphFusion",
            "Snippets",
            "Tokenization",
        ],
    }


if is_diffusers_version(">=", "0.37.0"):
    ARCH_TO_EXPECTED_TRANSFORMATIONS["z-image"] = {
        "model_class": "OVZImagePipeline",
        "convert": [
            "CommonFusions",
            "SDPAFusion",
            "TransposeFuse",
        ],
        "compile": [
            "CausalMaskPreprocessFusion",
            "CommonDecompositions",
            "ConvertBroadcast3",
            "ConvertMatMulToFC",
            "ConvertSoftMax8ToSoftMax1",
            "ConvertToCPUSpecificOpset",
            "ConvertToPowerStatic",
            "ConvertToSwishCPU",
            "DecompressionHandling",
            "MultiplyFusions",
            "RMSFusion",
            "RoPEFusion",
            "RoPEFusionGPTNEOX",
            "RoPEFusionPreprocess",
            "SDPASubgraphFusion",
            "Snippets",
            "Tokenization",
        ],
    }


def _get_flat_transforms(arch):
    """Return a flat list of all expected transformations (convert + compile) for an architecture."""
    entry = ARCH_TO_EXPECTED_TRANSFORMATIONS[arch]
    return entry["convert"] + entry["compile"]


def _capture_stderr_during(model_id, OPENVINO_DEVICE, trust_remote_code, model_class="OVModelForCausalLM"):
    #  Runs model loading in a subprocess to reliably capture OpenVINO C++ logs.

    code = textwrap.dedent(
        f"""
        import os
        os.environ["OV_ENABLE_PROFILE_PASS"] = "1"

        from optimum.intel import {model_class}

        {model_class}.from_pretrained(
            "{model_id}",
            export=True,
            compile=True,
            device="{OPENVINO_DEVICE}",
            trust_remote_code={trust_remote_code},
        )
    """
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    return result.stdout


# Remove separators and lowercase for fuzzy comparison.
def normalize(name: str) -> str:
    return re.sub(r"[\s_\-]", "", name).lower()


# Extract transformation name — always last token before NUMBER ms +/-
def extract_transform_name(line: str) -> str | None:
    match = re.search(r"([A-Za-z][A-Za-z0-9_]*)\s+\d+ms\s*[+-]\s*$", line.strip())
    return match.group(1) if match else None


# Algo to identify tranformations present with '+' in the log.
def check_failed_transformations(log: str, words: list[str]) -> dict:
    applied_norm_plus = []
    applied_norm_minus = []
    found_not_applied = []

    for line in log.splitlines():
        stripped = line.strip()

        if not stripped:
            continue
        name = extract_transform_name(stripped)

        if name:
            if stripped.endswith("+"):
                applied_norm_plus.append(normalize(name))
            elif stripped.endswith("-"):
                applied_norm_minus.append(normalize(name))

    remaining = {normalize(w): w for w in words}

    for key in list(remaining.keys()):
        if key in applied_norm_plus:
            del remaining[key]
        elif key in applied_norm_minus:
            found_not_applied.append(remaining[key])
            del remaining[key]

    return {"not_found": list(remaining.values()), "not_applied": found_not_applied}


class OVTransformationTest(unittest.TestCase):
    @parameterized.expand(list(ARCH_TO_EXPECTED_TRANSFORMATIONS.keys()), skip_on_empty=True)
    def test_transformations_applied(self, model_arch):
        expected_transforms = _get_flat_transforms(model_arch)
        model_id = MODEL_NAMES[model_arch]
        trust_remote_code = model_arch in REMOTE_CODE_MODELS
        model_class = ARCH_TO_EXPECTED_TRANSFORMATIONS[model_arch].get("model_class") or ARCH_TO_MODEL_CLASS.get(
            model_arch
        )

        log_output = _capture_stderr_during(
            model_id,
            OPENVINO_DEVICE,
            trust_remote_code,
            model_class,
        )

        result = check_failed_transformations(log_output, expected_transforms)

        errors = []
        not_found = ", ".join(result["not_found"])
        not_applied = ", ".join(result["not_applied"])
        if not_applied:
            err = f"These transformations were not 'applied' for '{model_arch}' architecture: " + not_applied
            errors.append(err)

        if not_found:
            err = f"These transformations were not 'found' in the '{model_arch}'  transformation set: " + not_found
            errors.append(err)

        RED = "\033[91m"
        RESET = "\033[0m"
        if errors:
            # raise AssertionError("\n".join(errors))
            raise AssertionError(f"{RED}" + "\n".join(errors) + f"{RESET}")


if __name__ == "__main__":
    unittest.main()
