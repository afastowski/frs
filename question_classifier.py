from datasets import load_dataset
from sklearn.metrics import accuracy_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
import torch

print("Using device:", torch.device("cuda" if torch.cuda.is_available() else "cpu"))
dataset = load_dataset("trec", trust_remote_code=True)
dataset = dataset.rename_column("coarse_label", "labels")

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def preprocess(example):
    return tokenizer(example["text"], truncation=True, padding="max_length", max_length=64)

encoded_dataset = dataset.map(preprocess, batched=True)

encoded_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=6
)

training_args = TrainingArguments(
    output_dir="./results",
    report_to="none",  # disables wandb, tensorboard, etc.
    evaluation_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=64,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=10,
    save_strategy="epoch",
)

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc}

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=encoded_dataset["train"],
    eval_dataset=encoded_dataset["test"],
    compute_metrics=compute_metrics
)

trainer.train()

results = trainer.evaluate()
print("Evaluation results:", results)

model.save_pretrained("fact_analysis/classifier")
tokenizer.save_pretrained("fact_analysis/classifier")

def classify_question(question: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inputs = tokenizer(question, return_tensors="pt", truncation=True, padding=True, max_length=64)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    model.to(device)

    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits
    predicted_class = torch.argmax(logits, dim=1).item()
    label_names = dataset["train"].features["labels"].names
    return label_names[predicted_class]

print(classify_question("What is the capital of Germany?"))
