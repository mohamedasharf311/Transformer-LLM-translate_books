import sentencepiece as spm
from datasets import load_dataset

HF_DATASET = "kawkabelaloom/LLM"      # غيّره لاسم داتاسيتك
MODEL_PREFIX = "bpe_tokenizer"
VOCAB_SIZE = 32000
TEMP_FILE = "merged_training_text.txt"

# ----------- هنا تحدد رقم الـ chunk بنفسك -----------
START_CHUNK = 1   # غيّره مثلاً 17 لو عايز تكمل من chunk_17
END_CHUNK = 49    # عدد chunks بتاعتك

# ----------- نكتب الداتا للملف بدون مسح القديم -----------
with open(TEMP_FILE, "a", encoding="utf-8") as f:

    for chunk_id in range(START_CHUNK, END_CHUNK + 1):
        split_name = f"chunk_{chunk_id}"
        print(f"Loading split: {split_name}")

        dataset = load_dataset(
            HF_DATASET,
            split=split_name,
            streaming=True
        )

        for i, item in enumerate(dataset):
            en = item["en"].strip()
            ar = item["ar"].strip()

            f.write(en + "\n")
            f.write(ar + "\n")

            # بس علشان الـ Monitor وProgress
            if i % 1_000_000 == 0:
                print(f"{split_name}: {i:,} sentences processed...")

print("✔ Finished processing selected chunks!")

# ----------- تدريب الـ tokenizer بعد دمج كل البيانات -----------
spm.SentencePieceTrainer.Train(
    input=TEMP_FILE,
    model_prefix=MODEL_PREFIX,
    vocab_size=VOCAB_SIZE,
    model_type="bpe",
    character_coverage=1.0,
    max_sentence_length=20000,
    num_threads=8,
    pad_id=0,
    unk_id=1,
    bos_id=2,
    eos_id=3,
)

print("🎉 Tokenizer Training Completed!")
