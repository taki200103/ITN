from transformers import Seq2SeqTrainingArguments
import os
import model
import preprocess
from my_trainer import InvertTextNormalizationTrainer

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["WANDB_DISABLED"] = "true"

if __name__ == "__main__":
    # Khởi tạo model và tokenizer
    roberta, tokenizer = model.init_model()

    # Sửa generation config để tránh xung đột khi lưu
    if hasattr(roberta, "generation_config"):
        roberta.generation_config.max_length = 50
        roberta.generation_config.num_beams = 1        # Greedy search
        roberta.generation_config.early_stopping = False  # Tắt khi num_beams=1
        roberta.generation_config.do_sample = False
        roberta.generation_config.length_penalty = 1.0  # Đặt về 1.0 khi num_beams=1

    # Load dataset
    dataset = preprocess.init_data()
    data_collator = preprocess.DataCollatorInvertTextNormalization(tokenizer, model=roberta)

    num_epochs = 15
    checkpoint_path = "./checkpoints"
    batch_size = 8

    training_args = Seq2SeqTrainingArguments(
        output_dir=checkpoint_path,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        eval_strategy="steps",
        save_strategy="steps",
        learning_rate=2e-5,
        gradient_accumulation_steps=1,
        predict_with_generate=True,
        do_train=True,
        do_eval=True,
        save_steps=18000,
        eval_steps=2000,
        num_train_epochs=num_epochs,
        warmup_ratio=1 / num_epochs,
        overwrite_output_dir=True,
        eval_accumulation_steps=10,
        dataloader_num_workers=0,
        generation_max_length=50,
        generation_num_beams = 1 ,  # Phải đồng bộ với model.generation_config
        fp16=True,
        ignore_data_skip=True
    )

    trainer = InvertTextNormalizationTrainer(
        model=roberta,
        args=training_args,
        train_dataset=dataset["train"].shard(50, 0),  # Debug: chỉ lấy 1/50 dataset
        eval_dataset=dataset["valid"],
        data_collator=data_collator,
        tokenizer=tokenizer
    )

    trainer.train()
    # trainer.evaluate()
    # trainer.save_model(checkpoint_path)
