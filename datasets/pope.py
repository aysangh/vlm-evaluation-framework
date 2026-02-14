import json
from tqdm import tqdm


class POPEDataset:
    def __init__(self, annotation_file, image_root):
        self.annotation_file = annotation_file
        self.image_root = image_root

        with open(annotation_file, "r") as f:
            self.data = [json.loads(line) for line in f]

    def build_conversation(self, image_path, question):
        return [
            {
                "role": "<|User|>",
                "content": "<image>\n" + question,
                "images": [image_path],
            },
            {"role": "<|Assistant|>", "content": ""},
        ]

    def run(self, inferencer, output_path):
        results = []

        for sample in tqdm(self.data):
            image_path = f"{self.image_root}/{sample['image']}"
            question = sample["text"]

            conversation = self.build_conversation(image_path, question)
            answer = inferencer.generate(conversation)

            results.append({
                "id": sample["question_id"],
                "answer": answer,
                "category": sample["category"]
            })

        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)

