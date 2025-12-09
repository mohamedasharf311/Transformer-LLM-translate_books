# ================================
#   INSTALL + IMPORTS
# ================================
!pip install datasets huggingface_hub pyarabic -q

import re
from pyarabic.araby import strip_tashkeel, strip_tatweel
from huggingface_hub import login
from datasets import Dataset

# ================================
#   LOGIN TO HUGGINGFACE
# ================================
HF_TOKEN = ""   # ← حط التوكن هنا
HF_REPO  = "LLM"  # ← غير USERNAME

login(HF_TOKEN)

# ================================
#   CLEANING FUNCTIONS
# ================================
def normalize_arabic(text):
    text = strip_tashkeel(text)
    text = strip_tatweel(text)
    text = re.sub("[إأآا]", "ا", text)
    text = re.sub("ى", "ي", text)
    text = re.sub("ؤ", "و", text)
    text = re.sub("ئ", "ي", text)
    return text

noise = r"[^a-zA-Z0-9ءاأإآؤئبتثجحخدذرزسشصضطظعغفقكلمنهويةى \n.,?!]"

def clean_text(txt):
    txt = re.sub(noise, " ", txt)
    txt = re.sub("\s+", " ", txt).strip()
    return txt

def clean_pair(ar, en):
    ar = clean_text(ar)
    en = clean_text(en.lower())
    ar = normalize_arabic(ar)

    if len(ar.split()) < 3 or len(en.split()) < 3:
        return None
    if len(ar.split()) > 250 or len(en.split()) > 250:
        return None

    ratio = len(ar.split()) / len(en.split())
    if ratio > 4 or ratio < 0.25:
        return None

    return ar, en

# ================================
#   UPLOAD FUNCTION
# ================================
def upload_to_hf(ar_list, en_list, chunk_id):
    print(f"Uploading chunk {chunk_id} ...")

    ds = Dataset.from_dict({
        "ar": ar_list,
        "en": en_list
    })

    ds.push_to_hub(
        repo_id=HF_REPO,
        split=f"chunk_{chunk_id}",
        private=False
    )

    print(f"✔ Uploaded chunk {chunk_id}")

# ================================
#   MAIN PROCESS – USER INPUT
# ================================
AR_FILE = "/content/drive/MyDrive/ar-en.txt/CCMatrix.ar-en.ar"
EN_FILE = "/content/drive/MyDrive/ar-en.txt/CCMatrix.ar-en.en"

# ← هنا تحدد من أي سطر تبدأ
START_LINE = 49_000_000         # ← غير الرقم حسب رغبتك
NUM_LINES  = 1_000_000  # ← عدد الأسطر اللي تحب تنظفها في هذا run
CHUNK_ID   = 49     # ← رقم chunk للرفع على HuggingFace

print(f"▶ Starting from line {START_LINE} for {NUM_LINES} lines")

# -- Read lines
current_ar = []
current_en = []

with open(AR_FILE, "r", encoding="utf-8") as ar_f, \
     open(EN_FILE, "r", encoding="utf-8") as en_f:

    # تخطي الأسطر السابقة
    for _ in range(START_LINE):
        ar_f.readline()
        en_f.readline()

    # قراءة الأسطر الجديدة
    for i in range(NUM_LINES):
        ar_line = ar_f.readline()
        en_line = en_f.readline()

        if not ar_line or not en_line:
            break

        cleaned = clean_pair(ar_line.strip(), en_line.strip())
        if cleaned:
            a, e = cleaned
            current_ar.append(a)
            current_en.append(e)

# -- Upload chunk --
if len(current_ar) > 0:
    upload_to_hf(current_ar, current_en, CHUNK_ID)

print(f"✔ Finished chunk {CHUNK_ID}")
print(f"Lines processed: {len(current_ar)}")
print(f"Next run can start from line {START_LINE + NUM_LINES}")
