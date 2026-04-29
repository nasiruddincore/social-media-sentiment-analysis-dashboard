import pandas as pd
import random

positive_phrases = [
    "I love this product", "Amazing experience", "Very happy with the service",
    "Absolutely fantastic", "Great quality", "Excellent support",
    "I enjoyed this a lot", "This is very good", "Superb service",
    "Lovely and sweet", "Really nice experience", "Highly recommended",
    "Perfect and awesome", "I like it very much", "Very pleasant",
    "Good job", "This is wonderful", "Fantastic work",
    "Brilliant product", "Satisfied with the result"
]

negative_phrases = [
    "I hate this", "Worst service ever", "Very bad experience",
    "This is terrible", "Not good at all", "I do not like this",
    "I don't like this product", "This is not helpful",
    "I am not happy", "I am not satisfied",
    "I have no money", "I have no support",
    "This is useless", "Very disappointing",
    "Poor quality", "Bad experience", "Awful service",
    "Completely waste", "Not worth it", "Very frustrating"
]

neutral_phrases = [
    "It is okay", "Average experience", "Nothing special",
    "It works fine", "Not bad", "Could be better",
    "It is normal", "Fine overall", "Neither good nor bad",
    "Just okay", "Moderate performance", "Acceptable",
    "No strong opinion", "Regular experience", "It is decent"
]

def generate_samples(phrases, label, n=400):
    data = []
    for _ in range(n):
        sentence = random.choice(phrases)
        data.append([sentence, label])
    return data

data = []
data += generate_samples(positive_phrases, "positive", 400)
data += generate_samples(negative_phrases, "negative", 400)
data += generate_samples(neutral_phrases, "neutral", 400)

random.shuffle(data)

df = pd.DataFrame(data, columns=["text", "sentiment"])

df.to_csv("data/sample_data.csv", index=False)

print("✅ Dataset generated: 1200 rows")