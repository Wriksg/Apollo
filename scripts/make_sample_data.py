import json
import random

random.seed(42)

segments = []
for i in range(1, 21):
    segments.append({
        "segment_id": f"SEG-{i:03d}",
        "river": random.choice(["Ganga", "Kosi", "Gandak"]),
        "time_to_breach_hours": random.randint(6, 120),
        "exposed_households": random.randint(50, 2000),
        "critical_facilities": random.randint(0, 6),
        "confidence": round(random.uniform(0.55, 0.95), 2),
        "lat": round(random.uniform(24.5, 26.5), 4),
        "lon": round(random.uniform(85.0, 88.5), 4),
    })

with open("data/segments.json", "w", encoding="utf-8") as f:
    json.dump(segments, f, indent=2)

print("Created data/segments.json with", len(segments), "segments")