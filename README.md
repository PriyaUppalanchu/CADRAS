# CADRAS — Context-Aware Driver Risk Assessment System

## Setup

1. Create/activate a virtual environment, then:
   ```bash
   pip install -r requirements.txt
   ```

2. Place your trained model files in the `models/` folder:
   ```
   models/cadras_driver_behavior_model.keras
   models/eye_state_model_final.keras
   ```
   (`yolov8n.pt` will auto-download on first run — no action needed.)

3. Run the app:
   ```bash
   streamlit run app.py
   ```

## How it flows

1. **Driver Activity** page → predicts one of 5 behaviors, stores result in `st.session_state`.
2. **Drowsiness** page → predicts Open/Closed eye state, stores result in `st.session_state`.
3. **Road Analysis** page → runs YOLOv8, estimates traffic density, stores result in `st.session_state`.
4. **Risk Assessment** page → reads all three results from session state, runs the Context
   Fusion Engine → Dynamic Risk Assessment Engine → Alert Generation → Explainable AI layer,
   and renders the final dashboard.

You must visit modules 1–3 (in any order) before module 4 will have data to fuse — the page
will tell you which ones are still missing.

## Key fix from the original notebook

Your notebook's own printed `class_indices` for the drowsiness dataset were:
```
{'close eyes': 0, 'open eyes': 1}
```
The sigmoid output is therefore **P(open eyes)**. `utils/drowsiness_utils.py` uses the
corrected rule `probability >= 0.5 → Open`, `< 0.5 → Closed`. The driver-activity class
order (`other_activities, safe_driving, talking_phone, texting_phone, turning`) was already
correct in your handoff notes and is unchanged here.

## Next steps

- Swap the static `road_type` / `lane_visibility` placeholders in `utils/road_utils.py`
  for real classifiers if you build them later — everything downstream already reads
  from `road_context`, so no other files need to change.
- If driver-activity predictions still look off after the drowsiness fix, it's worth
  re-checking the training notebook's `class_counts` — the dataset was imbalanced across
  the 5 classes, which can bias MobileNetV2 toward whichever class had the most images.
