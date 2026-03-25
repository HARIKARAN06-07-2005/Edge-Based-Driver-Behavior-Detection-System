# 🚗 Edge-Based Driver Behavior Detection System

An intelligent, real-time driver monitoring system that analyzes driving behavior using computer vision techniques. This project leverages edge-based processing to detect unsafe driving patterns such as lane violations and abnormal driving behavior, ultimately generating a driving score to evaluate performance.

---

## 📌 Overview

The **Edge-Based Driver Behavior Detection System** is designed to improve road safety by monitoring driver actions through video input. The system processes visual data using computer vision and machine learning techniques to identify risky behaviors and provide actionable insights.

The project is optimized for **edge deployment**, ensuring low latency and real-time performance without heavy cloud dependency.

---

## 🎯 Key Features

- 🚘 **Lane Detection**
  - Detects lane boundaries using edge detection techniques
  - Identifies lane invasions (left/right)

- ⚠️ **Driver Behavior Analysis**
  - Monitors driving patterns and anomalies
  - Detects unsafe movements and deviations

- 📊 **Driving Score System**
  - Generates a performance score based on driving behavior
  - Helps evaluate driving efficiency and safety

- 📹 **Real-Time Video Processing**
  - Works with live or recorded video input
  - Processes frames efficiently using OpenCV

- 🧠 **Edge-Based Processing**
  - Runs locally without requiring cloud infrastructure
  - Suitable for embedded or low-resource systems

---

## 🛠️ Tech Stack

- **Programming Language:** Python  
- **Libraries & Tools:**
  - OpenCV
  - NumPy
  - JSON (for logging results)
- **Concepts Used:**
  - Edge Detection (Canny)
  - Computer Vision
  - Real-time Video Analysis


Edge-Based-Driver-Behavior-Detection-System/
│
├── phase_1_to_4/ # Initial detection modules
├── phase_5_7/ # Advanced behavior analysis
├── phase_6/ # Intermediate processing logic
├── reasoning/ # Decision-making logic
├── outputs/ # JSON output logs
├── videos/ # Input test videos
├── main.py # Main execution script
└── README.md


---

## ⚙️ How It Works

1. **Video Input**
   - The system takes a video stream as input.

2. **Frame Processing**
   - Each frame is processed using edge detection.

3. **Lane Detection**
   - Lane boundaries are identified using image processing techniques.

4. **Behavior Analysis**
   - Detects lane invasions and irregular driving patterns.

5. **Scoring Mechanism**
   - Calculates a driving score based on detected events.

6. **Output Generation**
   - Results are stored in JSON format for further analysis.

---

## 📂 Sample Output

```json
{
  "timestamp": "2026-03-18T13:44:51.714339",
  "frame": 2,
  "left_invasions": 0,
  "right_invasions": 0,
  "dist_left": 1.29,
  "dist_right": 2.20
}
```
📈Use Cases
Driver safety monitoring systems
Smart transportation solutions
Fleet management analytics
Autonomous driving research

---

## 🧩 Project Structure
