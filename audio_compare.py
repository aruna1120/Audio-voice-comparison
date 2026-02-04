import librosa
print("Librosa is working")

import librosa
import numpy as np
import matplotlib.pyplot as plt

# Load audio files
audio1, sr1 = librosa.load("audio1.wav", sr=22050, mono=True)
audio2, sr2 = librosa.load("audio2.wav", sr=22050, mono=True)

# Make both audio signals same length
min_len = min(len(audio1), len(audio2))
audio1 = audio1[:min_len]
audio2 = audio2[:min_len]

# Apply FFT
fft_audio1 = np.abs(np.fft.fft(audio1))
fft_audio2 = np.abs(np.fft.fft(audio2))

# Plot
plt.figure(figsize=(10,4))
plt.plot(fft_audio1, label="Audio 1")
plt.plot(fft_audio2, label="Audio 2")
plt.title("Frequency Domain Comparison")
plt.legend()
plt.show()
mfcc1 = librosa.feature.mfcc(y=audio1, sr=sr1, n_mfcc=13)
mfcc2 = librosa.feature.mfcc(y=audio2, sr=sr2, n_mfcc=13)

mfcc1_mean = mfcc1.mean(axis=1)
mfcc2_mean = mfcc2.mean(axis=1)

from sklearn.metrics.pairwise import cosine_similarity

similarity = cosine_similarity(
    mfcc1_mean.reshape(1, -1),
    mfcc2_mean.reshape(1, -1)
)

print("Similarity Score:", similarity[0][0])
# ----- Step 5: Similarity Score -----
score = similarity[0][0]

# ----- Step 6: Interpretation -----
if score >= 0.9:
    result = "Very High Similarity (Same Speaker)"
elif score >= 0.7:
    result = "High Similarity"
elif score >= 0.5:
    result = "Moderate Similarity"
else:
    result = "Low Similarity (Different Speakers)"

print("Similarity Score:", round(score, 2))
print("Conclusion:", result)

# ----- Step 7: Save Result (WRITE HERE) -----
with open("result.txt", "w") as f:
    f.write("Voice Comparison Result\n")
    f.write("-----------------------\n")
    f.write(f"Similarity Score: {round(score, 2)}\n")
    f.write(f"Conclusion: {result}\n")

print("Result saved to result.txt")

# ----- Show Graph (LAST LINE) -----
plt.show()