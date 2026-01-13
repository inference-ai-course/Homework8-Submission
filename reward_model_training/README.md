# 📁 File Structure:

reward_model_training/
├── README.md           # This guide
├── main.ipynb          # 🎯 MAIN NOTEBOOK - Run this!
├── rm_util.py          # utility class for training, loading, and calling the reward model
├── reward_data.jsonl   # training data used for training the reward model
├── requirements.txt    # Python dependencies
└── reward_model        # The saved trained reward model directory.


# Train a reward model:

We'll train the base model microsoft/deberta-v3-base into a reward model with training data from reward_data.jsonl. The trained reward model is saved in 'reward_model' dir.

# Evaluate summaries using the reward model:

We'll load the trained reward model and use it to grade the sample summaries. We'll also evaluate with ROUGE and BERTScore.

# 🎯 Run the main.ipynb to conduct the above tasks:

```bash
jupyter notebook main.ipynb
```

# 🔧 Utility Files

rm_util.py - RewardModelUtil class that has the functionality of training a reward model, loading the reward model, and scoring for summarizations provided. 

If the 'reward_model' direcotry is present, the training function will not be called; if this directory does not exist, the training function will be executed.