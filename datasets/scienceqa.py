import json
from tqdm import tqdm


class ScienceQADataset:
    def __init__(self, question_file, image_root):
        self.image_root = image_root

        with open(question_file, "r") as f:
            self.data = json.load(f)

        self.mc_prompt = "\nAnswer with the option's letter from the given choices directly."
        self.image_token = "<image>\n"

    def build_prompt(self, sample):
        choices = ""
        for idx, ch in enumerate(sample["choices"]):
            choices += f"({chr(65+idx)}) {ch}\n"

        return sample["question"] + "\n" + choices + self.mc_prompt

    def run(self, inferencer, output_path):
        results = []

        for sample in tqdm(self.data):
            prompt = self.build_prompt(sample)

            if sample.get("image"):
                image_path = f"{self.image_root}/{sample['id']}/image.png"
                conversation = [
                    {
                        "role": "<|User|>",
                        "content": self.image_token + prompt,
                        "images": [image_path],
                    },
                    {"role": "<|Assistant|>", "content": ""},
                ]
            else:
                conversation = [
                    {"role": "<|User|>", "content": prompt},
                    {"role": "<|Assistant|>", "content": ""},
                ]

            answer = inferencer.generate(conversation)

            results.append({
                "question_id": sample["id"],
                "answer": answer,
            })

        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)

