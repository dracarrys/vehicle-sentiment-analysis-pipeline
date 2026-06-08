"""
generate_vehicle_reviews.py
Generates a realistic synthetic vehicle review dataset for NLP/sentiment analysis.
Run once to create data/vehicle_reviews.csv
"""

import pandas as pd
import numpy as np
import random
import os

np.random.seed(42)
random.seed(42)

MAKES = ['Toyota', 'Ford', 'BMW', 'Chevrolet', 'Honda', 'Audi', 'Dodge', 'Hyundai', 'Tesla', 'Jeep']
MODELS_MAP = {
    'Toyota':    ['Camry','Corolla','Tacoma','RAV4','Highlander'],
    'Ford':      ['F-150','Mustang','Explorer','Escape','Bronco'],
    'BMW':       ['3 Series','5 Series','X3','X5','M3'],
    'Chevrolet': ['Silverado','Equinox','Malibu','Traverse','Tahoe'],
    'Honda':     ['Civic','Accord','CR-V','Pilot','Odyssey'],
    'Audi':      ['A4','A6','Q5','Q7','e-tron'],
    'Dodge':     ['Charger','Challenger','Durango','Ram 1500','Journey'],
    'Hyundai':   ['Elantra','Sonata','Tucson','Santa Fe','Ioniq'],
    'Tesla':     ['Model 3','Model S','Model X','Model Y','Cybertruck'],
    'Jeep':      ['Wrangler','Cherokee','Grand Cherokee','Gladiator','Compass'],
}
YEARS = list(range(2015, 2024))

POSITIVE_PHRASES = [
    "Absolutely love this car, smooth ride and great fuel economy.",
    "Best vehicle I have ever owned. Reliable and comfortable.",
    "Exceeded all my expectations. The performance is outstanding.",
    "Very happy with this purchase. Handles perfectly on the highway.",
    "Amazing build quality and the interior is luxurious.",
    "Great value for money. Low maintenance costs after two years.",
    "Drives like a dream. The engine is powerful yet efficient.",
    "Superb safety features and the infotainment system is intuitive.",
    "Highly recommend to anyone. Solid and dependable vehicle.",
    "The ride quality is exceptional. Very quiet cabin on the highway.",
    "Incredible acceleration and responsive steering.",
    "Fuel efficiency is better than advertised. Very happy.",
    "Customer service at the dealership was fantastic too.",
    "The adaptive cruise control and lane assist work flawlessly.",
    "Beautiful design inside and out. Gets compliments everywhere.",
]

NEGATIVE_PHRASES = [
    "Disappointed with the reliability. Multiple issues in first year.",
    "Transmission keeps stuttering at low speeds. Very frustrating.",
    "Engine makes a strange noise after warming up. Dealership couldn't fix it.",
    "Poor fuel economy compared to what was advertised.",
    "The infotainment system crashes frequently and is outdated.",
    "Uncomfortable seats on long trips. Back pain after 2 hours.",
    "Rust appeared on the door panels after just 18 months.",
    "Customer service was awful. Took 3 weeks to get a simple repair done.",
    "Brakes feel spongy and the car pulls to the left.",
    "The build quality is cheap. Lots of rattling from the dashboard.",
    "Not worth the price. Competitors offer much more for less money.",
    "Had to replace the battery within 6 months. Unacceptable.",
    "The navigation system is completely unreliable. Uses wrong maps.",
    "Paint chipping after one winter. Very poor quality.",
    "Would not buy again. Too many warranty issues in first two years.",
]

NEUTRAL_PHRASES = [
    "Decent car overall. Nothing exceptional but gets the job done.",
    "Average fuel economy and standard features for this price range.",
    "It is okay. Not the best, not the worst in its class.",
    "Works as expected. Some minor issues but manageable.",
    "The car is fine. Interior could be better for the price.",
    "Reasonable vehicle for commuting. Nothing to write home about.",
    "Had a few small issues but the dealership resolved them quickly.",
    "Meets basic needs. Not particularly exciting to drive.",
    "The exterior looks good but the interior feels a bit dated.",
    "Performance is acceptable. Would consider alternatives next time.",
]

ASPECTS = ['engine', 'fuel economy', 'transmission', 'interior', 'infotainment',
           'reliability', 'comfort', 'safety features', 'price', 'build quality']

rows = []
for i in range(5000):
    make  = random.choice(MAKES)
    model = random.choice(MODELS_MAP[make])
    year  = random.choice(YEARS)

    # Sentiment distribution: 50% positive, 30% negative, 20% neutral
    sentiment_val = random.random()
    if sentiment_val < 0.50:
        sentiment = 'positive'
        base = random.choice(POSITIVE_PHRASES)
        rating = random.randint(4, 5)
    elif sentiment_val < 0.80:
        sentiment = 'negative'
        base = random.choice(NEGATIVE_PHRASES)
        rating = random.randint(1, 2)
    else:
        sentiment = 'neutral'
        base = random.choice(NEUTRAL_PHRASES)
        rating = 3

    # Add aspect mention ~50% of time
    if random.random() > 0.5:
        aspect = random.choice(ASPECTS)
        review = f"The {aspect} is {'excellent' if sentiment=='positive' else 'disappointing' if sentiment=='negative' else 'acceptable'}. {base}"
    else:
        review = base

    # Add make/model context ~30% of time
    if random.random() > 0.7:
        review = f"My {year} {make} {model}: {review}"

    rows.append({
        'review_id':   i + 1,
        'make':        make,
        'model':       model,
        'year':        year,
        'rating':      rating,
        'sentiment':   sentiment,
        'review_text': review
    })

df = pd.DataFrame(rows)
os.makedirs('data', exist_ok=True)
df.to_csv('data/vehicle_reviews.csv', index=False)
print(f"Generated {len(df)} reviews -> data/vehicle_reviews.csv")
print(df['sentiment'].value_counts())
print(df.head(3).to_string())
