import torch
from qwen_vl_utils import process_vision_info


class QwenVLInference:
    def __init__(self, processor, model, max_new_tokens=128):
        self.processor = processor
        self.model = model
        self.max_new_tokens = max_new_tokens

    @torch.inference_mode()
    def generate(self, conversation):
        """
        conversation format
        """

        # Convert to Qwen message format
        user_msg = conversation[0]
        text = user_msg["content"].replace("<image>\n", "")

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": user_msg["images"][0],
                    },
                    {"type": "text", "text": text},
                ],
            }
        ]

        prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        image_inputs, video_inputs = process_vision_info(messages)

        inputs = self.processor(
            text=[prompt],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)

        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
        )

        generated_ids = generated_ids[:, inputs.input_ids.shape[1]:]

        output = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        return output[0].strip()

