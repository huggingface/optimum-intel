"""
The goal of the test in this file is to test that basic functionality of optimum[openvino] works:
- Load the model with automatic conversion from transformers (export)
- Do inference with appropriate pipeline
- Save the model to disk

This test is meant to run quickly with tiny test models. More extensive tests are in
test_modeling.py.
"""

# ruff: noqa

import gc
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from parameterized import parameterized
from transformers import AutoTokenizer, pipeline
from utils_tests import OPENVINO_DEVICE, get_num_quantized_nodes
from optimum.intel import (
    OVModelForCausalLM,
    OVModelForMaskedLM,
    OVModelForQuestionAnswering,
    OVModelForSeq2SeqLM,
    OVModelForSequenceClassification,
)
from optimum.intel.utils.import_utils import is_transformers_version

# Make sure that common architectures are used in combination with common tasks
MODEL_NAMES = {
    "hf-internal-testing/tiny-random-bert": "OVModelForMaskedLM",
    "hf-internal-testing/tiny-random-distilbert": "OVModelForSequenceClassification",
    "hf-internal-testing/tiny-random-mbart": "OVModelForSeq2SeqLM",
    "hf-internal-testing/tiny-random-gpt2": "OVModelForCausalLM",
    "hf-internal-testing/tiny-random-t5": "OVModelForSeq2SeqLM",
    "hf-internal-testing/tiny-random-bart": "OVModelForSeq2SeqLM",
}

# question-answering pipeline is deprecated in transformers v5.3
if is_transformers_version("<", "5.3"):
    MODEL_NAMES["hf-internal-testing/tiny-random-roberta"] = "OVModelForQuestionAnswering"


TASKS = {
    "OVModelForMaskedLM": "fill-mask",
    "OVModelForSequenceClassification": "text-classification",
    "OVModelForQuestionAnswering": "question-answering",
    "OVModelForCausalLM": "text-generation",
    "OVModelForSeq2SeqLM": "text2text-generation",
}


class OVModelBasicIntegrationTest(unittest.TestCase):
    @parameterized.expand(MODEL_NAMES.keys())
    def test_pipeline(self, model_id):
        """
        Test that loading, inference and saving works for all models in MODEL_NAMES
        """
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model_class_str = MODEL_NAMES[model_id]
        if model_class_str == "OVModelForSeq2SeqLM" and is_transformers_version(">=", "5"):
            self.skipTest("text2text-generation pipeline was deprecated in transformers v5")

        model_class = eval(model_class_str)
        model = model_class.from_pretrained(model_id, device=OPENVINO_DEVICE)
        model.save_pretrained(f"{model_id}_ov")
        model = model_class.from_pretrained(f"{model_id}_ov", device=OPENVINO_DEVICE)

        input_text = ["hello world"]
        if model_class_str == "OVModelForQuestionAnswering":
            input_text *= 2
        elif model_class_str == "OVModelForMaskedLM":
            input_text[0] = f"{input_text[0]} {tokenizer.mask_token}"

        task = TASKS[model_class_str]
        pipe = pipeline(task, model=model, tokenizer=tokenizer)

        if task == "question-answering":
            # positional arguments deprecated for question-answering pipeline since v5
            pipe(question=input_text[0], context=input_text[1])
        else:
            pipe(*input_text)
        gc.collect()

    @staticmethod
    def _load_and_save_in_subprocess(model_class_str, directory, load_kwargs=None):
        # A subprocess, since saving over the loaded weights can kill the process (SIGBUS).
        code = (
            "import sys, json, optimum.intel as oi;"
            "model_class, path, kwargs = sys.argv[1:];"
            "getattr(oi, model_class).from_pretrained(path, **json.loads(kwargs)).save_pretrained(path)"
        )
        kwargs = json.dumps({"device": OPENVINO_DEVICE, **(load_kwargs or {})})
        subprocess.run([sys.executable, "-c", code, model_class_str, str(directory), kwargs], check=True)

    def test_save_to_load_directory(self):
        """
        Test that saving a model to the directory it was loaded from keeps its weights
        """
        with TemporaryDirectory() as tmpdir:
            model_id = "hf-internal-testing/tiny-random-t5"
            OVModelForSeq2SeqLM.from_pretrained(model_id, device=OPENVINO_DEVICE).save_pretrained(tmpdir)
            files = sorted(path.name for path in Path(tmpdir).iterdir())
            weights = {path.name: path.read_bytes() for path in Path(tmpdir).glob("*.bin")}

            self._load_and_save_in_subprocess("OVModelForSeq2SeqLM", tmpdir)

            self.assertEqual(sorted(path.name for path in Path(tmpdir).iterdir()), files)
            self.assertEqual({path.name: path.read_bytes() for path in Path(tmpdir).glob("*.bin")}, weights)
            OVModelForSeq2SeqLM.from_pretrained(tmpdir, device=OPENVINO_DEVICE)
        gc.collect()

    def test_compress_in_place(self):
        """
        Test that loading a model with a quantization config and saving it to the same directory compresses its IR
        """
        with TemporaryDirectory() as tmpdir:
            model_id = "hf-internal-testing/tiny-random-gpt2"
            OVModelForCausalLM.from_pretrained(model_id, device=OPENVINO_DEVICE).save_pretrained(tmpdir)
            weights_path = Path(tmpdir) / "openvino_model.bin"
            original_size = weights_path.stat().st_size

            self._load_and_save_in_subprocess("OVModelForCausalLM", tmpdir, {"quantization_config": {"bits": 8}})

            self.assertLess(weights_path.stat().st_size, original_size)
            model = OVModelForCausalLM.from_pretrained(tmpdir, device=OPENVINO_DEVICE)
            self.assertGreater(get_num_quantized_nodes(model)[1]["int8"], 0)
            del model
        gc.collect()

    def test_openvino_methods(self):
        """
        Sanity check for .reshape() .to() and .half()
        """
        model_id = "hf-internal-testing/tiny-random-distilbert"
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = OVModelForSequenceClassification.from_pretrained(model_id, device=OPENVINO_DEVICE)
        model.reshape(1, 16)
        model.half()
        model.to("cpu")
        pipe = pipeline(
            "text-classification",
            model=model,
            tokenizer=tokenizer,
            max_length=16,
            padding="max_length",
            truncation=True,
        )
        pipe("hello world")
        gc.collect()
