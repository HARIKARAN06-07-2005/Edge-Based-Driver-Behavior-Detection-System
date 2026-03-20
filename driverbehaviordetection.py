import json
import pandas as pd

# -------------------------
# LOAD DATA
# -------------------------
with open("lane_detection_results.json") as f:
    lane_data = json.load(f)

with open("violations.json") as f:
    violation_data = json.load(f)

lane_df = pd.DataFrame(lane_data)
viol_df = pd.DataFrame(violation_data)

# -------------------------
# PREPROCESS LANE DATA
# -------------------------
lane_df["dist_left"] = lane_df["dist_left"].fillna(0)
lane_df["dist_right"] = lane_df["dist_right"].fillna(0)

lane_df["lane_center_offset"] = abs(
    lane_df["dist_left"] - lane_df["dist_right"]
)

lane_df["lane_invasions_total"] = (
    lane_df["left_invasions"] + lane_df["right_invasions"]
)

# -------------------------
# PREPROCESS VIOLATION DATA
# -------------------------
if len(viol_df) > 0:
    # Group by vehicle (IMPORTANT FIX)
    grouped = viol_df.groupby("track_id")

    total_violations = len(grouped)

    # Average max duration per vehicle
    avg_duration = grouped["tailgating_duration_s"].max().mean()

    # Closest distance overall
    min_distance = viol_df["distance_m"].min()

    # Optional: risk score
    avg_risk = viol_df["risk"].mean()

else:
    total_violations = 0
    avg_duration = 0
    min_distance = float('inf')
    avg_risk = 0

# -------------------------
# LANE ANALYSIS
# -------------------------
avg_offset = lane_df["lane_center_offset"].mean()
total_invasions = lane_df["lane_invasions_total"].sum()

# -------------------------
# SCORING SYSTEM
# -------------------------
score = 0

# Lane scoring
if avg_offset > 0.8:
    score += 2
elif avg_offset > 0.5:
    score += 1

if total_invasions > 10:
    score += 2
elif total_invasions > 5:
    score += 1

# Tailgating scoring
if total_violations > 5:
    score += 2
elif total_violations > 2:
    score += 1

if avg_duration > 3:
    score += 2
elif avg_duration > 1:
    score += 1

# Risk scoring (NEW 🔥)
if avg_risk > 2:
    score += 2
elif avg_risk > 1:
    score += 1

# -------------------------
# FINAL CLASSIFICATION
# -------------------------
if score >= 7:
    behavior = "DANGEROUS 🔴"
elif score >= 4:
    behavior = "WARNING 🟡"
else:
    behavior = "SAFE 🟢"

# -------------------------
# OUTPUT
# -------------------------
print("\n🚗 DRIVER BEHAVIOR ANALYSIS")
print("----------------------------------")
print(f"Lane Offset Avg       : {avg_offset:.2f}")
print(f"Lane Invasions Total  : {total_invasions}")
print(f"Tailgating Vehicles   : {total_violations}")
print(f"Avg Tailgating Time   : {avg_duration:.2f}s")
print(f"Closest Distance      : {min_distance:.2f}m")
print(f"Avg Risk Score        : {avg_risk:.2f}")
print("----------------------------------")
print(f"FINAL BEHAVIOR        : {behavior}")

# -------------------------
# SAVE RESULT
# -------------------------
final_output = {
    "avg_lane_offset": round(avg_offset, 2),
    "total_lane_invasions": int(total_invasions),
    "tailgating_vehicles": int(total_violations),
    "avg_tailgating_duration": round(avg_duration, 2),
    "min_distance": round(min_distance, 2),
    "avg_risk": round(avg_risk, 2),
    "final_behavior": behavior
}

with open("final_behavior.json", "w") as f:
    json.dump(final_output, f, indent=4)

print("\n✅ Saved final_behavior.json")