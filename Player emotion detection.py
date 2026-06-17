from deepface import DeepFace
import cv2
import os
import time
import torch
import re

from google.colab.patches import cv2_imshow

from transformers import AutoTokenizer, AutoModelForCausalLM

# ==========================================
# Image Folder
# ==========================================
folder_path = "./drive/MyDrive/Face Dectection/face_crops"

# ==========================================
# Load FLAN-T5 (Free Local LLM)
# ==========================================
device = "cuda" if torch.cuda.is_available() else "cpu"

model_name = "Qwen/Qwen2.5-1.5B-Instruct"

print("Loading Qwen/Qwen2.5-1.5B-Instruct...")

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto"
)
model.to(device)
print("Model loaded successfully!")

# ==========================================
# LLM Helper Function
# ==========================================
def generate_response(prompt):

   inputs = tokenizer(prompt, return_tensors="pt").to(device)

   outputs = model.generate(
        **inputs,
        max_new_tokens=120,
        temperature=0.3,
        do_sample=True,
        top_p=0.8,
        pad_token_id=tokenizer.eos_token_id
    )

    # Remove prompt tokens
   generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

   response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

   return response.strip()



# ==========================================
# Emotion Analysis Function
# ==========================================
def analyze_emotions(history):

    emotions = ", ".join(history)
    dominant = max(set(history), key=history.count)

    prompt = f"""
You are an expert in gaming psychology.

Emotion meanings:
happy = enjoying the game
sad = disappointed or struggling
fear = stressed or under pressure
angry = frustrated
neutral = calm and focused
surprise = reacting to unexpected events

Detected emotions:
{emotions}

Dominant emotion:
{dominant}

Task:
Generate exactly two sections.

Observations:
A practical observation of the player.

Recommendation:
A practical suggestion for the game developer.

Requirements:
- One sentence per section.
- Maximum 20 words per section.
- Positive and constructive tone.
- Output only the two sections.
"""

    return generate_response(prompt)
    response = response.strip()

    match = re.search(
         r"(Observation:.*?Recommendation:.*)",
         response,
         re.DOTALL
)

    if match:
        response = match.group(1)

    return response


# ==========================================
# Get Images
# ==========================================
image_files = [
    f for f in os.listdir(folder_path)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

print(f"\nFound {len(image_files)} images.\n")

emotion_history = []

# ==========================================
# Process Images
# ==========================================
for i, file_name in enumerate(image_files):

    print(f"Processing image {i + 1}/{len(image_files)}")

    image_path = os.path.join(folder_path, file_name)

    img = cv2.imread(image_path)

    if img is None:
        print(f"Could not read image: {file_name}")
        continue

    start = time.time()

    result = DeepFace.analyze(
        img_path=img,
        actions=["emotion"],
        enforce_detection=False
    )

    end = time.time()

    print(f"Inference time: {end - start:.2f} seconds")

    # Handle DeepFace output format
    if isinstance(result, list):
        emotion = result[0]["dominant_emotion"]
    else:
        emotion = result["dominant_emotion"]

    emotion_history.append(emotion)

    print(f"{file_name} -> {emotion}")

    # Display emotion on image
    cv2.putText(
        img,
        emotion,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2
    )

    cv2_imshow(img)

    print("-" * 50)

# ==========================================
# Final Emotion Analysis
# ==========================================
if emotion_history:

    print("\nDetected Emotion History:")
    print(emotion_history)

    print("\nGenerating AI Analysis...\n")

    analysis = analyze_emotions(emotion_history[-10:])

    print("===================================")
    print("AI EMOTION ANALYSIS")
    print("===================================")
    print(analysis)

else:
    print("No emotions detected.")