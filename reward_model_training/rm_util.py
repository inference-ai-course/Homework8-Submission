import os
import torch
from trl import RewardTrainer, RewardConfig
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from datasets import load_dataset

class RewardModelUtil:
    """Util class to train a reward model on summarization evaluation"""

    def __init__(self, model_path: str = "microsoft/deberta-v3-base"):
        """
        Args:
            model_path: Path of base model to be trained
        """
        self.base_model_path = model_path
        self.reward_model_path = "./reward_model"
        self.tokenizer = None
        self.model = None
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
            print("✅ Using CUDA (GPU)")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
            print("🟡 Using MPS (Apple Silicon GPU)")
        else:
            self.device = torch.device("cpu")
            print("🔴 Using CPU")
        print(f"Base model: {model_path}")
        
    def train_model(self, data_file):
        if os.path.exists(self.reward_model_path):
            return 

        print(f"Training {self.base_model_path} with {data_file}")
        
        base_model = AutoModelForSequenceClassification.from_pretrained(self.base_model_path, num_labels=1)
        # Monkey-Patch the Forward Pass
        original_forward = base_model.forward
        def patched_forward(*args, **kwargs):
            kwargs.pop("use_cache", None) # Remove use_cache if it exists
            return original_forward(*args, **kwargs)

        base_model.forward = patched_forward
        #base_model.config.use_cache = False # Keep this as a backup

        tokenizer = AutoTokenizer.from_pretrained(self.base_model_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        dataset = load_dataset("json", data_files=data_file, split="train")

        def preprocess(example):
            return tokenizer(example["chosen"], example["rejected"], truncation=True, padding="max_length")

        dataset = dataset.map(preprocess, batched=True)

        training_args = RewardConfig(
            output_dir=self.reward_model_path,
            per_device_train_batch_size=8,
            num_train_epochs=3,
            save_strategy="epoch",
            logging_steps=10,
            fp16=False,
            bf16=True, # Use bfloat16 for stability
            disable_dropout=True, # Standard RewardConfig often defaults disable_dropout to True
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False}, # CRITICAL FOR 2026
            remove_unused_columns=False 
        )

        trainer = RewardTrainer(
            model=base_model,
            args=training_args,
            train_dataset=dataset,
        )

        trainer.train()
        trainer.save_model(self.reward_model_path)
        
    
    def load_model(self):
        if os.path.exists(self.reward_model_path):
            print(f"Loading trained reward model...")
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.reward_model_path
            )
            self.tokenizer = AutoTokenizer.from_pretrained(self.reward_model_path)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
        print(f"✅ trained reward model loaded successfully")
    
    
    def score_summaries(self, entry):
        self.model.to(self.device)
        self.model.eval()

        prompt = f'''
Summarize the following research paper excerpt:

{entry['original_content']}
        '''

        inputs = self.tokenizer(
            prompt, 
            entry['generated_summary'], 
            truncation=True, 
            padding="max_length", 
            max_length=512, 
            return_tensors="pt"
        ).to(self.device) # Ensure you move to GPU

        with torch.no_grad():
            outputs = self.model(**inputs)
            
        # Extract the scalar score
        # In a SequenceClassification model with 1 label, the score is in the logits
        if self.device != torch.device("cuda"):
            score1 = outputs.logits.detach().cpu().item()
        else:
            score1 = outputs.logits.item()

        inputs = self.tokenizer(
            prompt, 
            entry['reference_summary'], 
            truncation=True, 
            padding="max_length", 
            max_length=512, 
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        if self.device != torch.device("cuda"):
            score2 = outputs.logits.detach().cpu().item()
        else:
            score2 = outputs.logits.item()
        
        return score1, score2