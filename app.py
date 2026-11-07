
# ==========================================================
# AnimalVision Dashboard
# เว็บแอปทำนายภาพสัตว์ด้วย Deep Learning
# สร้างหน้าเว็บด้วย Streamlit อัปโหลดภาพและแสดงผลทำนาย
# ==========================================================

# นำเข้าไลบรารีที่จำเป็นสำหรับการทำงานของระบบ

import json
from pathlib import Path
import tensorflow as tf
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
import io

# ==========================================================
# 1. CREATE ANIMALVISION AI DASHBOARD
# สร้างหน้าเว็บ Dashboard สำหรับระบบ AnimalVision AI
# ==========================================================

st.set_page_config(
    page_title="AnimalVision AI",
    page_icon="🐾",
    layout="wide"
)

# st.set_page_config() — ตั้งค่าชื่อเว็บไซต์ ไอคอน และรูปแบบหน้าเว็บ
# page_title — กำหนดชื่อเว็บไซต์ที่แสดงบน Browser
# page_icon — กำหนดไอคอนของเว็บไซต์
# layout="wide" — กำหนดให้หน้าเว็บมีพื้นที่แสดงผลแบบกว้าง


# ==========================================================
# 2. CUSTOM CSS DESIGN
# ตกแต่งหน้าตาและรูปแบบของ Dashboard
# ==========================================================

st.markdown("""
    <style>

        /* กำหนดสีพื้นหลังและสีตัวอักษรหลัก */
        .stApp {
            background-color: #DCE6F2;
            color: #34435A;
        }

        /* กำหนดความกว้างและระยะห่างของเนื้อหา */
        .block-container {
            max-width: 1500px;
            padding-top: 5rem;
            padding-bottom: 2rem;
        }

        /* กำหนดสีหัวข้อหลักและหัวข้อรอง */
        h1, h2, h3 {
            color: #243047 !important;
            font-weight: 700;
        }
        
        /* ลดพื้นที่ว่างใต้หัวข้อหลัก */         
        h1 {
            padding-bottom: 0.25rem !important;
        }

        /* ลดระยะห่างบนและล่างของเส้นแบ่ง (st.divider) */
        hr {
            margin-top: 0.5rem !important;
            margin-bottom: 1rem !important;
        }
        
        /* กำหนดสีข้อความทั่วไป */
        p, label {
            color: #34435A !important;
        }

        /* กำหนดสีข้อความประกอบ */
        [data-testid="stCaptionContainer"] {
            color: #64748B !important;
        }

        /* ตกแต่งพื้นที่อัปโหลดภาพ */
        [data-testid="stFileUploader"] {
            background-color: #FAFBFD;
            border: 1px dashed #AAB7C8;
            border-radius: 14px;
            padding: 1rem;
        }

        /* ตกแต่งกรอบเนื้อหา */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border: 1px solid #E7EBF2;
            border-radius: 18px;
            padding: 1rem;
        }

        /* ตกแต่งกล่อง Confidence */
        [data-testid="stMetric"] {
            background-color: #F3F6FC;
            border: 1px solid #E4EAF3;
            border-radius: 14px;
            padding: 14px 16px;
        }

    </style>
""", unsafe_allow_html=True)


# st.markdown() — แสดงเนื้อหา Markdown และ HTML บนหน้าเว็บ
# <style> — กำหนดรูปแบบการตกแต่งด้วย CSS
# background-color — กำหนดสีพื้นหลัง
# border — กำหนดเส้นขอบ
# border-radius — กำหนดความโค้งของมุม
# padding — กำหนดระยะห่างภายในกรอบ
# max-width — กำหนดความกว้างสูงสุดของเนื้อหา
# unsafe_allow_html=True — อนุญาตให้ Streamlit แสดง HTML และ CSS


# ==========================================================
# 3. HEADER
# ส่วนหัวของ Dashboard
# ==========================================================

st.title("🐾 AnimalVision AI")

st.write(
    "ระบบจำแนกภาพสัตว์ 90 ประเภทด้วย Deep Learning"
)

st.caption("Powered by MobileNetV2")

st.divider()

# st.title() — แสดงหัวข้อหลักของเว็บไซต์
# st.write() — แสดงข้อความอธิบายระบบ
# st.caption() — แสดงข้อความประกอบขนาดเล็ก
# st.divider() — เพิ่มเส้นแบ่งเนื้อหา


# ==========================================================
# 4. CONNECT AI MODEL TO DASHBOARD
# เชื่อมต่อโมเดล AI เข้ากับ Dashboard
# ==========================================================

# โหลดโมเดล MobileNetV2 และรายชื่อสัตว์ 90 คลาส
# จากโฟลเดอร์ models เพื่อเตรียมพร้อมสำหรับการทำนายภาพ

@st.cache_resource
def load_ai_model():

    
    # ==================================================
    # MODEL PATH - รองรับทั้ง Local และ Streamlit Cloud
    # ==================================================

    # หาตำแหน่งของไฟล์ app.py
    app_dir = Path(__file__).resolve().parent

    # ถ้า app.py อยู่ในโฟลเดอร์ app ให้ย้อนขึ้นไปโฟลเดอร์หลัก
    project_root = app_dir.parent if app_dir.name.lower() == "app" else app_dir

    # ชื่อโมเดลที่ผ่าน Fine-tuning แล้ว
    model_filename = "animalvision_mobilenetv2_finetuned_extra.keras"

    # ค้นหาโมเดลจากโฟลเดอร์ models ก่อน
    models_dir = project_root / "models"

    # ถ้าไม่พบ ให้ค้นหาจากโฟลเดอร์หลัก (Streamlit Cloud)
    if not (models_dir / model_filename).is_file():
        models_dir = project_root

    # กำหนดตำแหน่งไฟล์โมเดลและรายชื่อสัตว์
    model_path = models_dir / model_filename
    classes_path = models_dir / "class_names.json"


    # โหลดโมเดล AI ที่ผ่านการฝึกแล้ว
    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    # อ่านรายชื่อสัตว์จากไฟล์ JSON
    with open(classes_path, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    return model, class_names


# แสดงสถานะระหว่างที่ระบบกำลังโหลดโมเดล
with st.spinner("Loading AI Model..."):
    model, class_names = load_ai_model()


# @st.cache_resource — เก็บโมเดลไว้ในหน่วยความจำ
# เพื่อไม่ต้องโหลดโมเดลใหม่ทุกครั้งที่หน้าเว็บทำงานซ้ำ
#
# def load_ai_model() — สร้างฟังก์ชันสำหรับโหลดโมเดลและรายชื่อสัตว์
# Path(__file__) — หาตำแหน่งไฟล์ app.py
# .resolve() — แปลงตำแหน่งไฟล์ให้เป็น Path แบบเต็ม
# .parent.parent — ย้อนกลับไปยังโฟลเดอร์หลัก AnimalVision_AI
# model_path — ตำแหน่งไฟล์โมเดล AI
# classes_path — ตำแหน่งไฟล์รายชื่อสัตว์
# load_model() — โหลดโมเดล AI ที่ฝึกไว้
# compile=False — ไม่ต้อง Compile โมเดลใหม่สำหรับการทำนาย
# json.load() — อ่านข้อมูลรายชื่อสัตว์จากไฟล์ JSON
# st.spinner() — แสดงสถานะระหว่างโหลดโมเดล
# return — ส่งโมเดลและรายชื่อสัตว์กลับไปใช้งาน


# ==========================================================
# 5. UPLOAD IMAGE
# อัปโหลดภาพสัตว์จากคอมพิวเตอร์
# ==========================================================

# แบ่งพื้นที่ Dashboard ออกเป็น 2 คอลัมน์
# คอลัมน์ซ้ายสำหรับอัปโหลดภาพ
# คอลัมน์ขวาสำหรับแสดงผลการทำนาย

left_column, right_column = st.columns(
    [1, 1],
    gap="large"
)

# กำหนดค่าเริ่มต้นของผลการทำนาย
predictions = None


# ----------------------------------------------------------
# 5.1 UPLOAD ANIMAL IMAGE
# ส่วนอัปโหลดและแสดงภาพสัตว์
# ----------------------------------------------------------

with left_column:

    # สร้างกรอบสำหรับส่วนอัปโหลดภาพ
    with st.container(border=True):

        st.subheader("📷 Upload Image")

        # สร้างช่องสำหรับเลือกไฟล์ภาพจากคอมพิวเตอร์
        uploaded_file = st.file_uploader(
            "Choose an animal image",
            type=["jpg", "jpeg", "png"]
        )

        # ตรวจสอบว่าผู้ใช้อัปโหลดภาพแล้วหรือยัง
        if uploaded_file is not None:

            # แสดงภาพที่ผู้ใช้อัปโหลด
            st.image(
                uploaded_file,
                caption="Uploaded Animal Image",
                use_container_width=True
            )

            st.success("Image uploaded successfully!")
            
            # ==================================================
            # CROP & ZOOM IMAGE
            # ให้ผู้ใช้ปรับภาพก่อนส่งเข้าโมเดล AI
            # ==================================================

            # อ่านภาพต้นฉบับและแปลงเป็น RGB
            original_image = ImageOps.exif_transpose(
                Image.open(io.BytesIO(uploaded_file.getvalue()))
            ).convert("RGB")

            # ค่าเริ่มต้นใช้ภาพต้นฉบับ
            image_for_prediction = original_image
            # คำแนะนำสำหรับผู้ใช้งาน Crop & Zoom
            st.caption(
                "💡 If the animal appears small or the prediction is incorrect, "
                "enable Crop & Zoom to focus on the animal. "
                "Adjust the zoom and position until the animal is clearly visible." 
                
            )
            st.caption(
                            "💡หากสัตว์ในภาพมีขนาดเล็ก หรือระบบทำนายไม่ถูกต้อง ให้เปิด Crop & Zoom"
                            "เพื่อซูมและปรับตำแหน่งภาพให้เห็นตัวสัตว์ชัดเจนขึ้น"
                        )

            # เปิดหรือปิดการครอปภาพ
            if st.checkbox("✂️ Enable Crop & Zoom"):

                # กำหนดระดับการซูม
                zoom = st.slider(
                    "Zoom Level", 1.0, 4.0, 2.0, 0.1
                )

                # ปรับตำแหน่งพื้นที่ที่จะครอป
                pos_x = st.slider("Horizontal Position", 0, 100, 50)
                pos_y = st.slider("Vertical Position", 0, 100, 50)

                # อ่านขนาดภาพต้นฉบับ
                width, height = original_image.size

                # คำนวณขนาดพื้นที่ครอป
                crop_width = max(1, round(width / zoom))
                crop_height = max(1, round(height / zoom))

                # คำนวณตำแหน่งครอป
                left = round((width - crop_width) * pos_x / 100)
                top = round((height - crop_height) * pos_y / 100)

                # ครอปภาพตามค่าที่ผู้ใช้เลือก
                image_for_prediction = original_image.crop(
                    (left, top, left + crop_width, top + crop_height)
                )

                # แสดงภาพหลังครอป
                st.image(
                    image_for_prediction,
                    caption="Crop Preview",
                    use_container_width=True
                )


        else:

            st.info("Please upload an animal image.")


# st.columns() — แบ่งพื้นที่หน้าเว็บออกเป็นคอลัมน์
# [1, 1] — กำหนดให้คอลัมน์ทั้งสองมีขนาดเท่ากัน
# gap="large" — กำหนดระยะห่างระหว่างคอลัมน์
# st.container(border=True) — สร้างกรอบสำหรับจัดกลุ่มเนื้อหา
# st.subheader() — แสดงหัวข้อรอง
# st.file_uploader() — สร้างช่องอัปโหลดไฟล์
# type=[...] — จำกัดประเภทไฟล์ที่สามารถเลือกได้
# uploaded_file — เก็บไฟล์ภาพที่ผู้ใช้เลือก
# if uploaded_file is not None — ตรวจสอบว่ามีการเลือกไฟล์แล้วหรือยัง
# st.image() — แสดงภาพบนหน้าเว็บ
# st.success() — แสดงข้อความเมื่ออัปโหลดภาพสำเร็จ
# st.info() — แสดงข้อความแจ้งข้อมูลแก่ผู้ใช้


# ==========================================================
# 6. PREDICTION RESULT
# ประมวลผลภาพและแสดงผลการทำนาย
# ==========================================================

# ส่วนนี้ทำงานเมื่อผู้ใช้อัปโหลดภาพเรียบร้อยแล้ว

with right_column:

    # สร้างกรอบสำหรับแสดงผลการทำนาย
    with st.container(border=True):

        st.subheader("🔍 Prediction Result")

        if uploaded_file is not None:

            try:

                # ใช้ภาพที่ผ่าน Crop & Zoom แล้ว
                # ถ้าไม่ได้เปิด Crop & Zoom จะใช้ภาพต้นฉบับ
                image = image_for_prediction

                # แปลงภาพเป็น Tensor ชนิด float32
                image_tensor = tf.convert_to_tensor(
                    np.asarray(image),
                    dtype=tf.float32
                )

                        
                # ปรับขนาดภาพเป็น 224 x 224 เหมือนตอน Train
                # รักษาสัดส่วนภาพและเติมขอบเมื่อจำเป็น
                image_tensor = tf.image.resize_with_pad(
                    image_tensor,
                    224,
                    224
                )

                # แปลง Tensor เป็น NumPy Array
                image_array = image_tensor.numpy()

                # เพิ่ม Batch Dimension ให้โมเดลรับภาพได้
                input_batch = np.expand_dims(image_array, axis=0)

                # ไม่ต้องหาร 255 หรือ preprocess_input ซ้ำ
                # เพราะโมเดลที่ฝึกไว้มี Rescaling อยู่ภายในแล้ว


                # ส่งภาพเข้าโมเดลเพื่อทำนายประเภทสัตว์
                predictions = model.predict(
                    input_batch,
                    verbose=0
                )[0]

                # เลือกตำแหน่งคลาสที่มีคะแนนสูงที่สุด
                predicted_id = int(
                    np.argmax(predictions)
                )

                # แปลงหมายเลขคลาสให้เป็นชื่อสัตว์
                predicted_name = class_names[predicted_id]

                # คำนวณคะแนนความมั่นใจเป็นเปอร์เซ็นต์
                confidence = float(
                    predictions[predicted_id]
                ) * 100

                # แสดงชื่อสัตว์ที่โมเดลทำนายได้
                st.markdown(
                    f"## 🐾 {predicted_name.title()}"
                )

                # แสดงคะแนนความมั่นใจของผลการทำนาย
                st.metric(
                    label="Confidence",
                    value=f"{confidence:.2f}%"
                )

            except Exception as error:

                # หากเกิดข้อผิดพลาดในการประมวลผลภาพ
                # กำหนด predictions เป็น None เพื่อไม่ให้แสดง Top 5
                predictions = None

                st.error(
                    f"Unable to process image: {error}"
                )

        else:

            # แสดงข้อความเมื่อยังไม่มีภาพสำหรับทำนาย
            st.info(
                "Prediction results will appear here "
                "after uploading an image."
            )


# uploaded_file.getvalue() — อ่านข้อมูลภาพที่ผู้ใช้อัปโหลด
# tf.io.decode_image() — แปลงไฟล์ภาพเป็นข้อมูลภาพ RGB
# channels=3 — กำหนดให้ภาพมี 3 ช่องสี ได้แก่ RGB
# image.set_shape() — กำหนดรูปแบบมิติของข้อมูลภาพ
# tf.image.resize_with_pad() — ปรับภาพเป็น 224 x 224 พิกเซล
# โดยรักษาสัดส่วนภาพและเติมพื้นที่ว่าง
# tf.cast() — แปลงค่าข้อมูลภาพให้เป็น float32
# tf.expand_dims() — เพิ่มมิติ Batch ให้โมเดลรับภาพได้
# axis=0 — เพิ่มมิติที่ตำแหน่งแรกของข้อมูล
# model.predict() — ให้ AI ทำนายภาพสัตว์
# np.argmax() — หาตำแหน่งของคะแนนที่มีค่าสูงที่สุด
# class_names[predicted_id] — แปลงหมายเลขคลาสเป็นชื่อสัตว์
# st.markdown() — แสดงข้อความด้วยรูปแบบ Markdown
# st.metric() — แสดงค่าคะแนน Confidence
# try-except — จัดการข้อผิดพลาดที่อาจเกิดขึ้นระหว่างประมวลผล
# st.error() — แสดงข้อความเมื่อเกิดข้อผิดพลาด


# ==========================================================
# 7. DISPLAY TOP 5 PREDICTIONS
# แสดงผลการทำนายสัตว์ 5 อันดับแรก
# ==========================================================

# ส่วนนี้ต้องอยู่ภายในเงื่อนไข
# if predictions is not None
# เพื่อแสดงผล Top 5 เฉพาะเมื่อมีผลการทำนายแล้ว

with right_column:


    if predictions is not None:

        # เพิ่มเส้นแบ่งระหว่างส่วน Prediction และ Top 5
        #st.divider()

        # สร้างกรอบสำหรับแสดงผล Top 5 Predictions
        with st.container(border=True):

            st.subheader("🏆 Top 5 Predictions")

            # เรียงลำดับตำแหน่งคลาสตามคะแนนจากน้อยไปมาก
            # จากนั้นเลือก 5 คะแนนสูงสุดและกลับลำดับจากมากไปน้อย
            top5_indices = np.argsort(
                predictions
            )[-5:][::-1]

            # วนลูปเพื่อแสดงผลสัตว์ทั้ง 5 อันดับ
            for idx in top5_indices:

                # ดึงชื่อสัตว์จากหมายเลขคลาส
                animal = class_names[idx]

                # ดึงคะแนนของสัตว์แต่ละประเภท
                score = float(
                    predictions[idx]
                )

                # แสดงคะแนนในรูปแบบ Progress Bar
                st.progress(
                    score,
                    text=f"{animal.title()}: {score * 100:.2f}%"
                )


# st.divider() — เพิ่มเส้นแบ่งส่วนบนหน้าเว็บ
# st.container(border=True) — สร้างกรอบแสดงผล Top 5
# st.subheader() — แสดงหัวข้อ Top 5 Predictions
# np.argsort() — เรียงตำแหน่งคลาสตามคะแนน
# [-5:] — เลือกข้อมูล 5 รายการสุดท้าย
# [::-1] — กลับลำดับจากมากไปน้อย
# for idx in top5_indices — วนแสดงผลสัตว์ทั้ง 5 อันดับ
# class_names[idx] — ดึงชื่อสัตว์จากหมายเลขคลาส
# float() — แปลงคะแนนให้เป็นตัวเลขชนิด float ของ Python
# st.progress() — แสดงแถบคะแนนความมั่นใจ
# score * 100 — แปลงคะแนนจากทศนิยมเป็นเปอร์เซ็นต์
