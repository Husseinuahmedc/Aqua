"""
================================================================================
AquaRescue - Automated Dataset Cleaning, Training & Evaluation Pipeline (v1.5)
================================================================================
الوصف:
    هذا السكربت المتكامل ينفذ جميع خطوات تدريب موديل YOLO11n محلياً على كارت الشاشة
    NVIDIA RTX 3050 (6GB VRAM) وبخطوة واحدة:
    1. التحقق من تفعيل كارت الشاشة (CUDA GPU).
    2. تنظيف الداتاسيت: الإبقاء على صور البشر الواضحين فقط، توحيد صنف الإنسان إلى (0)،
       وحذف صور المياه الفارغة أو النقاط غير الواضحة، وإصلاح مسارات data.yaml.
    3. توليد 10 صور معاينة بمجلد (dataset_preview) للتأكد بصرياً من دقة المربعات.
    4. قياس أداء الموديل الجاهز (Baseline yolo11n.pt) قبل التدريب للمقارنة.
    5. تدريب الموديل (Fine-Tuning) بإعدادات محسّنة لكارت 6GB مع معالجة تلقائية
       لذاكرة الكارت (Fallback تلقائي من batch=8 إلى batch=4 عند الحاجة).
    6. قياس أداء الموديل المدرب (best.pt) وحفظ جدول المقارنة في ملف نصي،
       ونسخ الموديل النهائي تلقائياً إلى مجلد (models/best.pt).

طريقة التشغيل من التيرمينال:
    python train_aquarescue.py
================================================================================
"""

import os
import sys
import shutil
import random
from pathlib import Path

# استيراد المكتبات الأساسية مع رسالة واضحة في حال نقص أي مكتبة
try:
    import cv2
    import yaml
    import torch
    from ultralytics import YOLO
except ImportError as missing_err:
    print(f"❌ خطأ: توجد مكتبة غير منصبة ({missing_err}).")
    print("تأكد من تفعيل البيئة الافتراضية (venv) وتنصيب المتطلبات أولاً.")
    sys.exit(1)


# ==============================================================================
# الإعدادات العامة للمشروع
# ==============================================================================
DATASET_DIR = Path("dataset")
YAML_PATH = DATASET_DIR / "data.yaml"
PREVIEW_DIR = Path("dataset_preview")
MODELS_DIR = Path("models")
RUN_PROJECT = "runs/detect"
RUN_NAME = "aquarescue_rtx3050"
REPORT_PATH = Path("evaluation_comparison.txt")

# أقل مساحة نسبية لمربع الشخص بالصورة (يحذف النقاط البعيدة جداً والمشوشة)
MIN_BOX_AREA = 0.00015

# إعدادات التدريب المخصصة لكارت RTX 3050 6GB ورام 16GB على ويندوز
TRAIN_EPOCHS = 50
TRAIN_PATIENCE = 15
IMAGE_SIZE = 960
DEFAULT_BATCH = 8
FALLBACK_BATCH = 4
NUM_WORKERS = 0  # قيمة 0 ضرورية في ويندوز لمنع خطأ الذاكرة الوهمية WinError 1455


# ==============================================================================
# 1. التحقق من كارت الشاشة (GPU / CUDA)
# ==============================================================================
def check_gpu() -> int | str:
    """
    يتحقق من توفر كارت NVIDIA CUDA ويعيد رقم الجهاز (0) أو ('cpu') كخيار احتياطي.
    """
    print("\n" + "=" * 65)
    print("🔍 المرحلة 1: فحص كارت الشاشة (GPU / CUDA)")
    print("=" * 65)

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"✅ كارت الشاشة مفعل بنجاح: {gpu_name} ({vram_gb:.1f} GB VRAM)")
        return 0
    else:
        print("⚠️ تحذير: كارت الشاشة CUDA غير مفعل! سيتم استخدام المعالج CPU (سيكون أبطأ).")
        return "cpu"


# ==============================================================================
# 2. تنظيف البيانات وحذف صور المياه الفارغة
# ==============================================================================
def clean_dataset() -> str:
    """
    ينظف مجلد dataset من صور المياه الفارغة، ويوحد صنف البشر إلى (0: person)،
    ويصلح مسارات ملف data.yaml، ثم يعيد اسم مجلد الاختبار المتاح ('test' أو 'val').
    """
    print("\n" + "=" * 65)
    print("🧹 المرحلة 2: تنظيف البيانات وحذف صور المياه الفارغة")
    print("=" * 65)

    if not YAML_PATH.exists():
        raise FileNotFoundError(
            f"❌ ملف {YAML_PATH} غير موجود! تأكد من فك ضغط الداتاسيت داخل مجلد dataset."
        )

    with open(YAML_PATH, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    # استخراج أسماء الأصناف سواء كانت بصيغة قائمة أو قاموس
    raw_names = data_cfg.get("names", {})
    if isinstance(raw_names, list):
        names_map = {i: str(name) for i, name in enumerate(raw_names)}
    elif isinstance(raw_names, dict):
        names_map = {int(k): str(v) for k, v in raw_names.items()}
    else:
        raise ValueError("❌ صيغة الأصناف (names) داخل data.yaml غير صالحة.")

    # تحديد أرقام الأصناف التي تمثل البشر
    target_keywords = ["person", "human", "swimmer", "people", "victim", "survivor"]
    person_ids = [
        cls_id for cls_id, cls_name in names_map.items()
        if any(kw in cls_name.lower() for kw in target_keywords)
    ]

    # في حال كانت الداتاسيت تحتوي على صنف واحد فقط غير مسمى بوضوح، نعتبر الصنف 0 هو المطلوب
    if not person_ids and len(names_map) == 1:
        only_id = list(names_map.keys())[0]
        person_ids = [only_id]
        print(f"ℹ️ تم اعتماد الصنف الوحيد الموجود ({only_id}: {names_map[only_id]}) كصنف للبشر.")
    elif not person_ids:
        raise ValueError(
            f"❌ لم يتم العثور على صنف للبشر داخل data.yaml! الأصناف الموجودة: {names_map}"
        )
    else:
        matched_names = [names_map[i] for i in person_ids]
        print(f"✅ الأصناف المعتمدة للبشر: {matched_names}")

    kept_images = 0
    removed_images = 0
    total_boxes = 0

    for split in ["train", "valid", "val", "test"]:
        img_dir = DATASET_DIR / split / "images"
        lbl_dir = DATASET_DIR / split / "labels"

        if not img_dir.exists() or not lbl_dir.exists():
            continue

        for img_path in list(img_dir.glob("*.*")):
            if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png", ".webp", ".bmp"]:
                continue

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            valid_lines = []

            if lbl_path.exists():
                with open(lbl_path, "r", encoding="utf-8") as lf:
                    for line in lf:
                        parts = line.strip().split()
                        if len(parts) != 5:
                            continue
                        try:
                            cls_id = int(float(parts[0]))
                            x, y, w, h = map(float, parts[1:])
                        except ValueError:
                            continue

                        # التحقق من أن الصنف هو إنسان وأن مساحة المربع واضحة وليست نقطة مشوشة
                        if cls_id in person_ids and (w * h) >= MIN_BOX_AREA:
                            valid_lines.append(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}")

            if valid_lines:
                with open(lbl_path, "w", encoding="utf-8") as lf:
                    lf.write("\n".join(valid_lines) + "\n")
                kept_images += 1
                total_boxes += len(valid_lines)
            else:
                # حذف الصورة وملف الليبل التابع لها لعدم وجود أشخاص واضحين
                img_path.unlink(missing_ok=True)
                lbl_path.unlink(missing_ok=True)
                removed_images += 1

    # تحديد مجلدات التحقق والاختبار المتوفرة فعلياً
    val_rel = "valid/images" if (DATASET_DIR / "valid" / "images").exists() else "val/images"
    has_test = (DATASET_DIR / "test" / "images").exists() and any((DATASET_DIR / "test" / "images").iterdir())
    test_rel = "test/images" if has_test else val_rel
    eval_split_name = "test" if has_test else "val"

    # إعادة كتابة ملف data.yaml بمسارات مطلقة نظيفة لتجنب أخطاء المسارات النسبية في ويندوز
    clean_yaml = {
        "path": str(DATASET_DIR.resolve()),
        "train": "train/images",
        "val": val_rel,
        "test": test_rel,
        "names": {0: "person"},
    }

    with open(YAML_PATH, "w", encoding="utf-8") as f:
        yaml.dump(clean_yaml, f, sort_keys=False, allow_unicode=True)

    print(f"✔️ الصور المحتفظ بها (تحتوي على أشخاص واضحين): {kept_images} صورة ({total_boxes} شخص)")
    print(f"🗑️ الصور المحذوفة (مياه فارغة أو غير واضحة): {removed_images} صورة")
    print(f"📄 تم تحديث ملف {YAML_PATH} بنجاح.")

    if kept_images == 0:
        raise RuntimeError("❌ لم يتبق أي صورة صالحة بعد التنظيف! تأكد من محتويات مجلد dataset.")

    return eval_split_name


# ==============================================================================
# 3. توليد صور معاينة بصرية للتأكد من دقة المربعات
# ==============================================================================
def generate_preview(sample_count: int = 10) -> None:
    """
    يرسم مربعات خضراء على عينة عشوائية من صور التدريب ويحفظها في dataset_preview
    للتأكد بصرياً من صحة الليبلات قبل بدء التدريب.
    """
    print("\n" + "=" * 65)
    print("🖼️ المرحلة 3: توليد صور معاينة بصرية للتأكد من الليبلات")
    print("=" * 65)

    train_img_dir = DATASET_DIR / "train" / "images"
    train_lbl_dir = DATASET_DIR / "train" / "labels"

    if not train_img_dir.exists():
        print("⚠️ مجلد صور التدريب غير موجود لتوليد المعاينة.")
        return

    all_images = [
        p for p in train_img_dir.glob("*.*")
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp", ".bmp"]
    ]
    if not all_images:
        return

    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    # تنظيف المعاينات السابقة إن وجدت
    for old_file in PREVIEW_DIR.glob("*.*"):
        old_file.unlink(missing_ok=True)

    selected = random.sample(all_images, min(sample_count, len(all_images)))

    for img_path in selected:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        h, w = img.shape[:2]
        lbl_path = train_lbl_dir / f"{img_path.stem}.txt"

        if lbl_path.exists():
            with open(lbl_path, "r", encoding="utf-8") as lf:
                for line in lf:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    _, xc, yc, bw, bh = map(float, parts)
                    x1 = int((xc - bw / 2.0) * w)
                    y1 = int((yc - bh / 2.0) * h)
                    x2 = int((xc + bw / 2.0) * w)
                    y2 = int((yc + bh / 2.0) * h)
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        img, "person", (x1, max(y1 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
                    )

        cv2.imwrite(str(PREVIEW_DIR / img_path.name), img)

    print(f"✅ تم حفظ {len(selected)} صورة معاينة داخل مجلد: {PREVIEW_DIR.resolve()}")


# ==============================================================================
# 4. دالة مساعدة لتقييم أي موديل واستخراج الأرقام للمقارنة
# ==============================================================================
def evaluate_model(weights_path: str, split_name: str, device: int | str) -> dict:
    """
    يقيم الموديل على مجموعة الاختبار ويعيد قاموساً بأهم المقاييس العلمية للمناقشة.
    """
    model = YOLO(weights_path)
    metrics = model.val(
        data=str(YAML_PATH),
        split=split_name,
        imgsz=IMAGE_SIZE,
        device=device,
        workers=NUM_WORKERS,
        verbose=False
    )
    return {
        "Precision": float(metrics.box.mp),
        "Recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
    }


# ==============================================================================
# 5. تدريب الموديل مع حماية تلقائية لذاكرة كارت الشاشة (6GB VRAM)
# ==============================================================================
def train_yolo(device: int | str) -> Path:
    """
    يدرب موديل YOLO11n مع تقليل حجم الدفعة تلقائياً من 8 إلى 4 في حال امتلأت ذاكرة الـ GPU.
    """
    print("\n" + "=" * 65)
    print("🚀 المرحلة 4: بدء تدريب موديل YOLO11n على بيانات الفيضانات والإنقاذ")
    print("=" * 65)

    batch_size = DEFAULT_BATCH
    while True:
        try:
            print(f"⚙️ بدء التدريب بالإعدادات: imgsz={IMAGE_SIZE}, batch={batch_size}, epochs={TRAIN_EPOCHS}")
            model = YOLO("yolo11n.pt")
            model.train(
                data=str(YAML_PATH),
                epochs=TRAIN_EPOCHS,
                patience=TRAIN_PATIENCE,
                imgsz=IMAGE_SIZE,
                batch=batch_size,
                device=device,
                workers=NUM_WORKERS,
                cache=False,
                amp=True,
                seed=42,
                project=RUN_PROJECT,
                name=RUN_NAME,
                exist_ok=True,
            )
            break
        except RuntimeError as runtime_err:
            err_msg = str(runtime_err).lower()
            if "out of memory" in err_msg and batch_size > FALLBACK_BATCH:
                print(f"\n⚠️ ذاكرة كارت الشاشة امتلأت مع batch={batch_size}!")
                print(f"🔄 جاري تفريغ الذاكرة وإعادة المحاولة تلقائياً باستخدام batch={FALLBACK_BATCH}...")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                batch_size = FALLBACK_BATCH
            else:
                raise

    best_weights = Path(RUN_PROJECT) / RUN_NAME / "weights" / "best.pt"
    if not best_weights.exists():
        raise FileNotFoundError(f"❌ لم يتم العثور على ملف الأوزان المدرب في: {best_weights}")

    return best_weights


# ==============================================================================
# 6. التشغيل الرئيسي المتكامل
# ==============================================================================
def main():
    try:
        # 1. فحص كارت الشاشة
        device = check_gpu()

        # 2. تنظيف البيانات وتحديث data.yaml
        eval_split = clean_dataset()

        # 3. توليد صور معاينة بصرية
        generate_preview(sample_count=10)

        # 4. قياس أداء الموديل قبل التدريب (Baseline)
        print("\n" + "=" * 65)
        print(f"📊 قياس أداء الموديل الجاهز (قبل التدريب) على مجموعة ({eval_split})...")
        print("=" * 65)
        baseline_scores = evaluate_model("yolo11n.pt", eval_split, device)

        # 5. تنفيذ التدريب
        best_weights_path = train_yolo(device)

        # 6. قياس أداء الموديل بعد التدريب (Fine-Tuned)
        print("\n" + "=" * 65)
        print(f"📈 المرحلة 5: قياس أداء الموديل المدرب (بعد التدريب) على مجموعة ({eval_split})...")
        print("=" * 65)
        tuned_scores = evaluate_model(str(best_weights_path), eval_split, device)

        # 7. نسخ الموديل النهائي إلى مجلد models/best.pt لدمجه مع التطبيق
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        final_model_dest = MODELS_DIR / "best.pt"
        shutil.copy2(best_weights_path, final_model_dest)

        # 8. طباعة وحفظ تقرير المقارنة النهائي للسلايدات والمناقشة
        report_lines = [
            "=========================================================================",
            "       تقرير مقارنة أداء موديل AquaRescue (قبل التدريب vs بعد التدريب)",
            "=========================================================================",
            f"مجموعة التقييم المستخدمة : {eval_split}",
            f"مسار الموديل النهائي    : {final_model_dest.resolve()}",
            "-------------------------------------------------------------------------",
            f"{'المقياس (Metric)':<20} | {'قبل التدريب (YOLO11n)':<22} | {'بعد التدريب (Fine-Tuned)':<22}",
            "-------------------------------------------------------------------------",
            f"{'Precision':<20} | {baseline_scores['Precision']*100:>20.2f}% | {tuned_scores['Precision']*100:>20.2f}%",
            f"{'Recall':<20} | {baseline_scores['Recall']*100:>20.2f}% | {tuned_scores['Recall']*100:>20.2f}%",
            f"{'mAP@50':<20} | {baseline_scores['mAP50']*100:>20.2f}% | {tuned_scores['mAP50']*100:>20.2f}%",
            f"{'mAP@50-95':<20} | {baseline_scores['mAP50_95']*100:>20.2f}% | {tuned_scores['mAP50_95']*100:>20.2f}%",
            "=========================================================================",
        ]
        report_text = "\n".join(report_lines)
        print("\n" + report_text)

        with open(REPORT_PATH, "w", encoding="utf-8") as rf:
            rf.write(report_text + "\n")

        print(f"\n🎉 اكتملت جميع المراحل بنجاح تام!")
        print(f"📁 تم حفظ تقرير الأرقام في: {REPORT_PATH.resolve()}")
        print(f"🧠 تم نسخ الموديل الجاهز إلى: {final_model_dest.resolve()}")

    except Exception as exc:
        print(f"\n❌ حدث خطأ أثناء التنفيذ:\n{exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()