from transformers import AutoModelForCausalLM, AutoTokenizer
import os

class ModelLoader:
    def __init__(self, model_name: str, model_dir: str):
        self.model_name = model_name
        self.model_dir = model_dir
        self.model = None
        self.tokenizer = None

    def load_model(self):
        if os.path.exists(self.model_dir):
            self.model = AutoModelForCausalLM.from_pretrained(self.model_dir)
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(self.model_name)
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

    def get_model(self):
        if self.model is None:
            raise ValueError("Model is not loaded. Call load_model() first.")
        return self.model

    def get_tokenizer(self):
        if self.tokenizer is None:
            raise ValueError("Tokenizer is not loaded. Call load_model() first.")
        return self.tokenizer

    def save_model(self):
        if self.model is not None and self.tokenizer is not None:
            self.model.save_pretrained(self.model_dir)
            self.tokenizer.save_pretrained(self.model_dir)
        else:
            raise ValueError("Model or tokenizer is not loaded. Cannot save.")