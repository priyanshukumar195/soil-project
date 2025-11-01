import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

samples = [
    ("alluvail2.jpg", 0.8),
    
    
    ("red.jpg", 0.5),
    ("yellow.jpg", 0.5),("black.jpg",1.0)
]

def get_mean_rgb(image_path):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, _ = img.shape
    crop = img[h//4:h*3//4, w//4:w*3//4]
    mean_rgb = crop.reshape(-1, 3).mean(axis=0)
    return mean_rgb  


data = []
for fname, soc in samples:
    path = f"images/{fname}"
    R, G, B = get_mean_rgb(path)
    brightness = (R + G + B) / 3
    data.append({
        "Sample": fname,
        "R": R,
        "G": G,
        "B": B,
        "Brightness": brightness,
        "SOC": soc
    })

df = pd.DataFrame(data)
print("\nExtracted color data:")
print(df)
corr = df.corr(numeric_only=True)
print("\nCorrelation matrix:\n", corr["SOC"])
X = df[["Brightness"]]
y = df["SOC"]
model = LinearRegression()
model.fit(X, y)
pred = model.predict(X)
r2 = r2_score(y, pred)
print(f"\nR² = {r2:.3f}")
plt.scatter(df["Brightness"], df["SOC"], color='brown', label="Observed")
plt.plot(df["Brightness"], pred, color='blue', label="Fitted line")
plt.xlabel("Average Brightness (R+G+B)/3")
plt.ylabel("SOC (%)")
plt.title("Soil Color vs Organic Carbon Content")
plt.legend()
plt.grid(True)
plt.show()
new_image_path = "images/laterite.jpg"
R, G, B = get_mean_rgb(new_image_path)
brightness = (R + G + B) / 3
predicted_soc = model.predict([[brightness]])[0]
print("\nPredicted SOC for new image:")
print(f"Image: {new_image_path}")
print(f"Brightness: {brightness:.2f}")
print(f"Estimated SOC: {predicted_soc:.2f} %")