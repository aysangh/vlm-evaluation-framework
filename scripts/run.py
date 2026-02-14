import argparse
import torch
from transformers import AutoModelForCausalLM, AutoProcessor
from deepseek_vl2.models import DeepseekVLV2Processor

from engine import DeepSeekVLV2Inference, QwenVLInference
from engine.config import load_config

from datasets import (
    MMEDataset,
    POPEDataset,
    ScienceQADataset,
    TextVQADataset,
)


def build_model(cfg):
    model_type = cfg["model"].get("type", "deepseek")

    if model_type == "deepseek":
        processor = DeepseekVLV2Processor.from_pretrained(cfg["model"]["name"])
        tokenizer = processor.tokenizer

        model = AutoModelForCausalLM.from_pretrained(
            cfg["model"]["name"],
            trust_remote_code=True
        ).to(torch.float32).cuda().eval()

        return DeepSeekVLV2Inference(
            processor=processor,
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=cfg["model"].get("max_new_tokens", 512),
        )

    elif model_type == "qwen":
        processor = AutoProcessor.from_pretrained(cfg["model"]["name"])
        model = AutoModelForCausalLM.from_pretrained(
            cfg["model"]["name"],
            torch_dtype="auto",
            device_map="auto",
            trust_remote_code=True,
        ).eval()

        return QwenVLInference(
            processor=processor,
            model=model,
            max_new_tokens=cfg["model"].get("max_new_tokens", 128),
        )

    else:
        raise ValueError(f"Unknown model type: {model_type}")



def main():
    parser = argparse.ArgumentParser("DeepSeek-VL2-Tiny Evaluation")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    inferencer = build_model(cfg)

    dataset_name = cfg["dataset"]
    paths = cfg["paths"]

    if dataset_name == "mme":
        dataset = MMEDataset(
            root_dir=paths["data_root"],
            image_root=paths["image_root"]
        )
        dataset.run(inferencer, paths["output"])

    elif dataset_name == "pope":
        dataset = POPEDataset(
            annotation_file=paths["annotation_file"],
            image_root=paths["image_root"]
        )
        dataset.run(inferencer, paths["output"])

    elif dataset_name == "scienceqa":
        dataset = ScienceQADataset(
            question_file=paths["question_file"],
            image_root=paths["image_root"]
        )
        dataset.run(inferencer, paths["output"])

    elif dataset_name == "textvqa":
        dataset = TextVQADataset(
            annotation_file=paths["annotation_file"],
            image_root=paths["image_root"]
        )
        dataset.run(inferencer, paths["output"])

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


if __name__ == "__main__":
    main()

