# Real-Time Object Detection (YOLO11n + Streamlit)

# Real-Time Object Detection System Using YOLO

<p align="center">

  **An AI-Powered Computer Vision Application for Detecting and Identifying Multiple Objects in Images and Videos.**

</p>

---

## 📌 Project Overview

The **Real-Time Object Detection System** is an Intermediate-Level Artificial Intelligence and Machine Learning project developed using Python, Deep Learning, Computer Vision, OpenCV, and YOLO (You Only Look Once).

The system identifies and detects multiple objects in images and videos by drawing bounding boxes around detected objects, displaying their class labels, and calculating confidence scores.

The project uses a YOLO-based object detection model to provide fast and accurate object detection.

It also includes an interactive Streamlit dashboard that allows users to upload images and videos and view detection results through a user-friendly interface.

## 🎯 Project Objectives

- Develop an AI-powered object detection system.
- Implement YOLO for object detection.
- Understand Deep Learning and Computer Vision concepts.
- Detect multiple objects in images and videos.
- Display bounding boxes and confidence scores.
- Evaluate model performance using standard evaluation metrics.
- Develop an interactive Streamlit dashboard.
- Deploy the application online using Streamlit Community Cloud.

## ✨ Key Features

- **Multi-Object Detection:** Detect multiple objects in a single image or video.
- **Image Detection:** Upload images and identify objects automatically.
- **Video Detection:** Process uploaded videos and detect objects frame by frame.
- **Real-Time Detection:** Support webcam-based detection in compatible local environments.
- **Bounding Boxes:** Highlight detected objects with bounding boxes.
- **Class Labels:** Display the names of detected objects.
- **Confidence Scores:** Show the model's confidence for each detection.
- **Detection Summary:** Display the total number of detected objects.
- **Interactive Dashboard:** User-friendly interface developed using Streamlit.
- **Download Results:** Download processed images and videos.

## 🧠 Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Google Colab | Model development and training |
| NumPy | Numerical operations |
| Pandas | Dataset analysis |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| OpenCV | Image and video processing |
| PyTorch | Deep Learning framework |
| Ultralytics YOLO | Object detection model |
| CNN | Deep Learning architecture |
| Streamlit | Interactive web application |
| VS Code | Development environment |
| Git & GitHub | Version control and project hosting |
| Streamlit Community Cloud | Web application deployment |

## ⚙️ Object Detection Model

This project uses **YOLO (You Only Look Once)**, a deep learning-based object detection architecture.

YOLO processes an image and predicts:

1. Object locations.
2. Object class labels.
3. Confidence scores.

### How YOLO Works

1. Takes an input image or video frame.
2. Processes the image using a trained neural network.
3. Predicts object bounding boxes.
4. Identifies object classes.
5. Applies Non-Maximum Suppression (NMS) to remove overlapping duplicate predictions.
6. Displays the final detection results.

### Object Categories

Depending on the selected pretrained model and dataset, the system can detect common objects such as:

- Person
- Car
- Bicycle
- Motorcycle
- Bus
- Truck
- Dog
- Cat
- Mobile Phone
- Laptop
- Chair
- Bottle

The available object categories depend on the model's supported class labels.

## 📊 Dataset Information

The project uses a publicly available object detection dataset.

**Recommended Dataset:** COCO (Common Objects in Context)

Dataset source:

https://cocodataset.org/

The dataset provides images with object annotations and class labels.

It is suitable for training, validating, and evaluating object detection models.

**Note:** The actual dataset, model weights, and training configuration should be documented according to the version used in this project.

## 🏗️ Project Architecture

The project follows this general workflow:

```text
Input Image / Video
        |
        v
Image Preprocessing
        |
        v
YOLO Object Detection Model
        |
        v
Object Classification
        |
        v
Bounding Box Prediction
        |
        v
Non-Maximum Suppression
        |
        v
Detection Results
        |
        v
Streamlit Dashboard
        |
        v
Display / Download Results
```

## 📁 Project Structure

```text
Real-Time-Object-Detection/
│
├── app.py
│
├── models/
│   └── best.pt
│
├── src/
│   └── detection.py
│
├── assets/
│   └── project-preview.png
│
├── outputs/
│
├── requirements.txt
│
├── README.md
│
└── .gitignore
```

**Folder Description:**

- `app.py` – Main Streamlit application.
- `models/` – Stores the trained YOLO model weights.
- `src/` – Contains object detection and processing logic.
- `assets/` – Contains project screenshots and visual assets.
- `outputs/` – Stores generated detection results locally.
- `requirements.txt` – Contains project dependencies.
- `.gitignore` – Specifies files that should not be uploaded to GitHub.

*Adjust the structure to match the actual files in your repository.*

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/Real-Time-Object-Detection.git
```

### 2. Navigate to the Project Folder

```bash
cd Real-Time-Object-Detection
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Model Weights

Place the trained YOLO model file inside:

```text
models/best.pt
```

Make sure the model path in the application matches the actual model filename.

### 6. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your local browser.

## 🖥️ Application Features

The Streamlit dashboard provides the following sections:

| Section | Description |
|---|---|
| Home | Project introduction and overview |
| Dataset | Dataset information |
| Model Information | YOLO architecture and model details |
| Performance | Model evaluation results |
| Image Detection | Upload and detect objects in images |
| Video Detection | Upload and process videos |
| Detection Results | View object labels and confidence scores |

## 📈 Model Evaluation

The object detection model is evaluated using standard performance metrics.

- **Precision:** Measures how many predicted detections are correct.
- **Recall:** Measures how many actual objects are successfully detected.
- **F1-Score:** Represents the balance between precision and recall.
- **mAP@0.5:** Measures mean average precision at an IoU threshold of 0.5.
- **mAP@0.5:0.95:** Measures average precision across multiple IoU thresholds.

The actual evaluation scores should be generated using the validation dataset and recorded here after model evaluation.

| Metric | Result |
|---|---|
| Precision | To be measured |
| Recall | To be measured |
| F1-Score | To be calculated |
| mAP@0.5 | To be measured |
| mAP@0.5:0.95 | To be measured |

*No performance values are assumed or fabricated.*

## 🌐 Deployment

The application can be deployed using **Streamlit Community Cloud**.

General deployment steps:

1. Upload the complete project to GitHub.
2. Open Streamlit Community Cloud.
3. Connect your GitHub account.
4. Select the project repository.
5. Select `app.py` as the main application file.
6. Configure dependencies and model-weight access.
7. Deploy the application.
8. Obtain the public application URL.

Deployment platform:

https://share.streamlit.io/

**Deployment Note:** Large model files may require Git LFS or external model hosting. Streamlit Community Cloud has resource limitations, so model size, memory usage, processing time, and dependency compatibility should be considered.

Browser-based webcam access also requires a compatible camera integration.

## 🔮 Future Improvements

- Improve object detection accuracy through fine-tuning.
- Support additional object categories.
- Optimize inference speed.
- Add object tracking.
- Integrate real-time CCTV monitoring in an authorized environment.
- Add object counting and analytics.
- Support multiple camera streams where infrastructure permits.
- Explore deployment using cloud GPU infrastructure.

## 🎓 Learning Outcomes

Through this project, the following concepts are demonstrated:

- Python Programming
- Data Analysis
- Computer Vision
- Deep Learning
- Convolutional Neural Networks (CNN)
- YOLO Object Detection
- Image and Video Processing
- Model Training and Evaluation
- Streamlit Application Development
- Git and GitHub
- Model Deployment

## 👨‍💻 Author

**Your Name**

AI/ML Engineering Student

GitHub: https://github.com/YOUR-USERNAME

## 📄 License

This project is intended for educational and learning purposes.

A suitable open-source license can be added to the repository. Check the licenses and usage terms of the selected dataset, pretrained model, and dependencies separately.

---

<p align="center">

  **Real-Time Object Detection System Using Deep Learning and Computer Vision (YOLO)**

  *Built with Python, Deep Learning, OpenCV and YOLO.*

</p>
