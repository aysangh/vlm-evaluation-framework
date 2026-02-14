import os
from tqdm import tqdm


class MMEDataset:
    def __init__(self, root_dir, image_root):
        self.root_dir = root_dir
        self.image_root = image_root

    def build_conversation(self, image_path, question):
        return [
            {
                "role": "<|User|>",
                "content": "<image>\n" + question,
                "images": [image_path]
            },
            {"role": "<|Assistant|>", "content": ""}
        ]

    def run(self, inferencer, output_dir):
        os.makedirs(output_dir, exist_ok=True)

        for file in os.listdir(self.root_dir):
            input_file = os.path.join(self.root_dir, file)
            output_file = os.path.join(output_dir, file)

            with open(input_file) as fin, open(output_file, "w") as fout:
                for line in tqdm(fin):
                    img, question, gt = line.strip().split("\t")
                    img_path = os.path.join(self.image_root, file.replace(".txt", ""), img)

                    conversation = self.build_conversation(img_path, question)
                    answer = inferencer.generate(conversation)

                    fout.write(f"{img}\t{question}\t{gt}\t{answer}\n")

