import json, tempfile, subprocess
from pathlib import Path
import cv2, imageio_ffmpeg, numpy as np, pandas as pd, streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

ROOT = Path(__file__).parent
CFG = json.loads((ROOT/"models/config.json").read_text())
st.set_page_config(page_title="Real-Time Object Detection", layout="wide")

@st.cache_resource
def load_model():
    return YOLO(str(ROOT/"models/best.pt"))

def detect(frame, conf):
    r = load_model().predict(frame, imgsz=CFG["imgsz"], conf=conf,
                             iou=CFG["iou"], verbose=False)[0]
    rows = [{"Object": r.names[int(b.cls)], "Confidence": round(float(b.conf), 3),
             "Box": [int(v) for v in b.xyxy[0]]} for b in r.boxes]
    return r.plot(), rows


def show_table(rows, table_id):

    st.metric("Total detected objects", len(rows))

    if rows:
        df = pd.DataFrame(rows)

        st.dataframe(df, hide_index=True)

        st.bar_chart(df["Object"].value_counts())

        st.download_button(
            label="Download results (CSV)",
            data=df.to_csv(index=False),
            file_name=f"{table_id}_results.csv",
            mime="text/csv",
            key=f"download_results_{table_id}"
        )

    else:
        st.info("Koi object nahi mila. Confidence kam karke dekho.")


def process_video(data, conf, limit):
    tmp = Path(tempfile.mkdtemp())
    src, raw, out = tmp/"in.mp4", tmp/"raw.mp4", tmp/"out.mp4"
    src.write_bytes(data)
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    writer, n, peak, bar = None, 0, {}, st.progress(0.0)
    while n < limit:
        ok, frame = cap.read()
        if not ok:
            break
        img, rows = detect(frame, conf)
        if writer is None:
            h, w = img.shape[:2]
            writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(img)
        names = [x["Object"] for x in rows]
        for k in set(names):
            peak[k] = max(peak.get(k, 0), names.count(k))
        n += 1
        bar.progress(n/limit)
    cap.release()
    if writer is None:
        raise ValueError("Video read nahi ho payi. MP4 (H.264) try karo.")
    writer.release()
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(raw), "-vcodec",
                    "libx264", "-pix_fmt", "yuv420p", "-vf",
                    "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(out)],
                   check=True, capture_output=True)
    return out.read_bytes(), peak, n

st.title("Real-Time Object Detection")
st.session_state.setdefault("key", 0)
conf = st.sidebar.slider("Confidence threshold", 0.05, 0.95, float(CFG["conf"]))
if st.sidebar.button("Clear"):
    st.session_state.key += 1
    st.session_state.pop("video", None)
    st.rerun()
k = st.session_state.key
t_over, t_img, t_vid, t_cam, t_res = st.tabs(
    ["Overview", "Image", "Video", "Camera", "Dataset and results"])

with t_over:
    st.write("YOLO11n se images, videos aur camera photos me 80 COCO classes detect hoti hain.")
    st.write("YOLO ek hi pass me boxes aur classes predict karta hai. NMS duplicate boxes hatata hai.")
    st.write("Dataset: COCO val2017, split 3500 train / 750 val / 750 test.")
    st.write(f"Deployed weights: {CFG['source']}")

with t_img:
    f = st.file_uploader("Image", type=["jpg", "jpeg", "png"], key=f"img{k}")
    if f and st.button("Detect objects", key="b1"):
        try:
            rgb = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
            img, rows = detect(cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR), conf)
            st.session_state[f"r{k}"] = (cv2.imencode(".jpg", img)[1].tobytes(), rows)
        except Exception as e:
            st.error(f"Image process nahi hui: {e}")
    if f and f"r{k}" in st.session_state:
        data, rows = st.session_state[f"r{k}"]
        st.image(data)
        st.download_button("Download image", data, "detected.jpg", "image/jpeg")
        show_table(rows, "image")

with t_vid:
    v = st.file_uploader("Video (50 MB tak)", type=["mp4", "mov", "avi"], key=f"vid{k}")
    limit = st.slider("Max frames", 30, 900, 300)
    if v and st.button("Detect objects", key="b2"):
        if v.size > 50 * 1024 * 1024:
            st.error("Video 50 MB se chhoti rakho.")
        else:
            try:
                st.session_state.video = process_video(v.getvalue(), conf, limit)
            except Exception as e:
                st.error(f"Video process nahi hui: {e}")
    if v and "video" in st.session_state:
        data, peak, n = st.session_state.video
        st.video(data)
        st.write(f"{n} frames process hue. Ek frame me max objects:", peak)
        st.download_button("Download video", data, "detected.mp4", "video/mp4")

with t_cam:
    shot = st.camera_input("Photo lo", key=f"cam{k}")
    if shot:
        rgb = np.array(Image.open(shot).convert("RGB"))
        img, rows = detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), conf)
        st.image(img, channels="BGR")
        show_table(rows, "camera")

with t_res:
    for name in ["metrics.csv", "class_counts.csv"]:
        p = ROOT/"reports"/name
        if p.exists():
            st.subheader(name)
            st.dataframe(pd.read_csv(p))
    for p in sorted((ROOT/"reports").glob("*.png")):
        st.image(str(p), caption=p.stem)
