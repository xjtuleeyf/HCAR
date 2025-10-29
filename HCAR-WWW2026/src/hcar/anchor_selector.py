import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer, util

class AnchorSelector:
    def __init__(self, model_name, device="cuda", temperature=1.5):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
        self.embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self.device = device
        self.temperature = temperature

    def sample_outputs(self, question, k=4):
        inputs = self.tokenizer(question, return_tensors="pt").to(self.device)
        outputs = []
        for _ in range(k):
            out = self.model.generate(**inputs, temperature=self.temperature, max_new_tokens=128)
            outputs.append(self.tokenizer.decode(out[0], skip_special_tokens=True))
        return outputs

    def stability_score(self, question, reference, outputs, judge_fn):
        verdicts = [judge_fn(question, reference, o) for o in outputs]
        s = np.mean([1.0 if v=='Correct' else 0.5 if v=='Partial' else 0.0 for v in verdicts])
        return s

    def token_confidence(self, question, reference):
        tokens = reference.split()
        embeddings_full = self.embed_model.encode(reference, convert_to_tensor=True)
        weights, total = [], len(tokens)
        for i in range(total):
            truncated = " ".join(tokens[:i] + tokens[i+1:])
            sim = util.cos_sim(self.embed_model.encode(truncated, convert_to_tensor=True), embeddings_full)
            weights.append(1 - sim.item())
        weights = np.array(weights) / np.sum(weights)
        inputs = self.tokenizer(question, reference, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs, labels=inputs["input_ids"])
            probs = torch.exp(-outputs.loss).item()
        return float(np.sum(weights) * probs)
