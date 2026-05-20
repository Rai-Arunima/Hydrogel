import requests

url = "http://127.0.0.1:5000/predict"

# 👇 change image name if needed
image_path = "test2.jpeg"

files = {
    "image": open(image_path, "rb")
}

response = requests.post(url, files=files)

print("Response:", response.json())