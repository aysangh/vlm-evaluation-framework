import json
from tqdm import tqdm


class TextVQADataset:
    def __init__(self, annotation_file, image_root):
        self.image_root = image_root

        with open(annotation_file, "r") as f:
            data = json.load(f)
        self.data = data["data"]

        self.short_prompt = "\nAnswer the question using a single word or phrase."

    def build_conversation(self, image_path, question):
        return [
            {
                "role": "<|User|>",
                "content": "<image>\n" + question + self.short_prompt,
                "images": [image_path],
            },
            {"role": "<|Assistant|>", "content": ""},
        ]

    def run(self, inferencer, output_path):
        results = []

        for sample in tqdm(self.data):
            image_path = f"{self.image_root}/{sample['image_id']}.jpg"
            question = sample["question"]

            conversation = self.build_conversation(image_path, question)
            answer = inferencer.generate(conversation)

            results.append({
                "question_id": sample["question_id"],
                "image_id": sample["image_id"],
                "answer": answer,
            })

        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)

