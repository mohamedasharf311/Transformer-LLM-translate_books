from datasets import load_dataset
import sentencepiece as spm
from huggingface_hub import HfApi, login
import os
import json
from pathlib import Path

# ------------------------------------------
# إعداداتك
# ------------------------------------------
REPO_ID = "kawkabelaloom/LLM"
TOKENIZER_PREFIX = "tokenizer_bpe"
TEMP_FILE = "texts_for_tokenizer.txt"
PROGRESS_FILE = "training_progress.json"

START_CHUNK = 31     # ابدأ من هنا
END_CHUNK = 49      # انتهي هنا (يمكن وضع None لجميع)
VOCAB_SIZE = 32000

# ------------------------------------------
# دالة لتحميل/حفظ التقدم
# ------------------------------------------
def load_progress():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {
        "processed_chunks": [],
        "last_chunk": -1,
        "total_lines": 0,
        "start_time": None
    }

def save_progress(progress):
    with open(PROGRESS_FILE, 'w', encoding='utf-8') as f:
        json.dump(progress, f, indent=2, ensure_ascii=False)

# ------------------------------------------
# دالة لتحديد من أين نبدأ
# ------------------------------------------
def get_start_chunk(user_start_chunk, progress):
    """يحسب من أي chunk نبدأ بناءً على التقدم السابق"""
    last_processed = progress.get("last_chunk", -1)

    if last_processed >= user_start_chunk:
        print(f"📊 التقدم السابق: تم معالجة حتى chunk {last_processed}")
        resume = input(f"هل تريد الاستئناف من chunk {last_processed + 1}؟ (y/n): ").strip().lower()
        if resume == 'y':
            return last_processed + 1
        else:
            # مسح التقدم والبدء من البداية
            print("🔄 البدء من جديد...")
            if os.path.exists(TEMP_FILE):
                os.remove(TEMP_FILE)
            if os.path.exists(PROGRESS_FILE):
                os.remove(PROGRESS_FILE)
            return user_start_chunk

    return user_start_chunk

# ------------------------------------------
# التحقق مما إذا تم تدريب التوكنيزر بالفعل
# ------------------------------------------
def check_tokenizer_exists():
    model_file = f"{TOKENIZER_PREFIX}.model"
    vocab_file = f"{TOKENIZER_PREFIX}.vocab"
    return os.path.exists(model_file) and os.path.exists(vocab_file)

# ------------------------------------------
# الكود الرئيسي
# ------------------------------------------
def main():
    # تحميل التقدم السابق
    progress = load_progress()

    # تحديد نقطة البداية
    actual_start = get_start_chunk(START_CHUNK, progress)

    print(f"🚀 البداية من chunk: {actual_start}")
    print(f"🛑 النهاية عند chunk: {END_CHUNK}")

    # ------------------------------------------
    # جمع البيانات
    # ------------------------------------------
    mode = 'a' if os.path.exists(TEMP_FILE) else 'w'
    total_lines_added = 0

    with open(TEMP_FILE, mode, encoding="utf-8") as f:
        for cid in range(actual_start, END_CHUNK + 1):
            # تخطي إذا تمت معالجته مسبقاً
            if cid in progress.get("processed_chunks", []):
                print(f"⏭️  تخطي chunk {cid} (تم معالجته مسبقاً)")
                continue

            split_name = f"data/chunk_{cid}-00000-of-00001.parquet"
            print(f"⚡ جاري تحميل {split_name}")

            try:
                dataset = load_dataset(
                    REPO_ID,
                    data_files=split_name,
                    split="train",
                    streaming=True
                )

                chunk_lines = 0
                for i, row in enumerate(dataset):
                    en = row["en"].strip()
                    ar = row["ar"].strip()

                    if en:
                        f.write(en + "\n")
                        chunk_lines += 1
                    if ar:
                        f.write(ar + "\n")
                        chunk_lines += 1

                    if i % 200000 == 0 and i > 0:
                        print(f"  معالجة: {i:,} سطر")

                print(f"✅ تمت معالجة chunk {cid}: {chunk_lines:,} سطر")

                # تحديث التقدم
                progress["processed_chunks"].append(cid)
                progress["last_chunk"] = cid
                progress["total_lines"] = progress.get("total_lines", 0) + chunk_lines
                save_progress(progress)

                total_lines_added += chunk_lines

            except Exception as e:
                print(f"❌ خطأ في chunk {cid}: {str(e)}")
                save_progress(progress)
                raise

    print(f"✔️  انتهى جمع البيانات! أضيف: {total_lines_added:,} سطر جديد")

    # ------------------------------------------
    # تدريب التوكنيزر (فقط إذا كان هناك بيانات جديدة)
    # ------------------------------------------
    if total_lines_added > 0 or not check_tokenizer_exists():
        print("🔧 جاري تدريب التوكنيزر...")

        spm.SentencePieceTrainer.Train(
            input=TEMP_FILE,
            model_prefix=TOKENIZER_PREFIX,
            vocab_size=VOCAB_SIZE,
            model_type="bpe",
            num_threads=8,
            character_coverage=1.0,
            pad_id=0,
            unk_id=1,
            bos_id=2,
            eos_id=3,
            input_sentence_size=10000000,  # تحسين الأداء
            shuffle_input_sentence=True
        )

        print("🎉 اكتمل تدريب التوكنيزر!")
    else:
        print("📝 لا توجد بيانات جديدة، تخطي التدريب")

    # ------------------------------------------
    # رفع ملفات الموديل على HuggingFace
    # ------------------------------------------
    print("☁️  جاري رفع الملفات إلى HuggingFace...")

    # تسجيل الدخول (ضع التوكن هنا)
    # login(token="YOUR_HF_TOKEN")

    api = HfApi()

    # رفع ملف النموذج
    model_path = f"{TOKENIZER_PREFIX}.model"
    if os.path.exists(model_path):
        api.upload_file(
            path_or_fileobj=model_path,
            path_in_repo=f"tokenizer/{TOKENIZER_PREFIX}.model",
            repo_id=REPO_ID,
            repo_type="dataset"
        )
        print(f"✅ تم رفع: {model_path}")

    # رفع ملف المفردات
    vocab_path = f"{TOKENIZER_PREFIX}.vocab"
    if os.path.exists(vocab_path):
        api.upload_file(
            path_or_fileobj=vocab_path,
            path_in_repo=f"tokenizer/{TOKENIZER_PREFIX}.vocab",
            repo_id=REPO_ID,
            repo_type="dataset"
        )
        print(f"✅ تم رفع: {vocab_path}")

    print("🔥 تم رفع جميع الملفات بنجاح!")

    # عرض ملخص
    print("\n" + "="*50)
    print("ملخص العملية:")
    print(f"عدد الـ chunks المعالجة: {len(progress['processed_chunks'])}")
    print(f"إجمالي الأسطر: {progress['total_lines']:,}")
    print(f"آخر chunk: {progress['last_chunk']}")
    print("="*50)

if __name__ == "__main__":
    main()
