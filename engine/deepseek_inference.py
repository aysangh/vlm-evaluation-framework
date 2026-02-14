import torch
from deepseek_vl2.utils.io import load_pil_images


class DeepSeekVLV2Inference:
    def __init__(self, processor, model, tokenizer, max_new_tokens=512):
        self.processor = processor
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens

    @torch.inference_mode()
    def generate(self, conversation):
        pil_images = load_pil_images(conversation)

        inputs = self.processor(
            conversations=conversation,
            images=pil_images,
            force_batchify=True,
            system_prompt=""
        ).to(self.model.device)

        inputs_embeds = self.model.prepare_inputs_embeds(**inputs)

        outputs = self.model.language.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=inputs.attention_mask,
            pad_token_id=self.tokenizer.eos_token_id,
            bos_token_id=self.tokenizer.bos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            use_cache=False
        )

        return self.tokenizer.decode(
            outputs[0].cpu(),
            skip_special_tokens=True
        )

