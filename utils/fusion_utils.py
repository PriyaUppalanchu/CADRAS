"""
Context Fusion Engine (Module 4) + Dynamic Risk Assessment Engine (Module 5)
+ Intelligent Alert Generation System (Module 6).

Ported directly from the training notebook's logic so the Streamlit app's
final risk output matches what the notebook produced.
"""

from datetime import datetime

# ---------------------------------------------------------------------------
# Module 4: Context Fusion Engine
# ---------------------------------------------------------------------------

def context_fusion(driver_activity, road_context, eye_state):
    context = {
        "Driver Activity": driver_activity,
        "Traffic": road_context["traffic"],
        "Road Type": road_context["road_type"],
        "Lane Visibility": road_context["lane_visibility"],
        "Pedestrian": road_context["pedestrian"],
        "Eye State": eye_state,
    }
    return context


def generate_context(context):
    return (
        f"Driver is performing '{context['Driver Activity']}', "
        f"eyes are '{context['Eye State']}', "
        f"road type is '{context['Road Type']}', "
        f"traffic condition is '{context['Traffic']}', "
        f"lane visibility is '{context['Lane Visibility']}', "
        f"pedestrian presence: '{context['Pedestrian']}'."
    )


def infer_context(context):
    situations = []

    if context["Driver Activity"] != "safe_driving":
        situations.append("Driver Distracted")

    if context["Eye State"] == "Closed":
        situations.append("Driver Drowsy")

    if context["Traffic"] == "Heavy Traffic":
        situations.append("Heavy Traffic")

    if context["Pedestrian"] == "Yes":
        situations.append("Pedestrian Nearby")

    if context["Lane Visibility"] == "Poor":
        situations.append("Poor Lane Visibility")

    if len(situations) == 0:
        situations.append("Normal Driving")

    return situations


def build_context_data(driver_activity, road_context, eye_state):
    """Convenience wrapper matching the notebook's `context_data` structure."""
    context = context_fusion(driver_activity, road_context, eye_state)
    labels = infer_context(context)
    return {"context": context, "labels": labels}


# ---------------------------------------------------------------------------
# Module 5: Dynamic Risk Assessment Engine
# ---------------------------------------------------------------------------

ACTIVITY_WEIGHTS = {
    "safe_driving": 5,
    "talking_phone": 20,
    "texting_phone": 40,
    "other_activities": 20,
    "turning": 15,
    "drinking": 25,
    "eating": 20,
    "reaching_behind": 30,
    "hair_makeup": 35,
    "operating_radio": 15,
}

TRAFFIC_WEIGHTS = {
    "Light Traffic": 5,
    "Moderate Traffic": 15,
    "Heavy Traffic": 25,
}

EYE_WEIGHTS = {
    "Open": 0,
    "Closed": 35,
}


def calculate_risk(context):
    activity_score = ACTIVITY_WEIGHTS.get(context["Driver Activity"], 10)
    traffic_score = TRAFFIC_WEIGHTS.get(context["Traffic"], 10)
    eye_score = EYE_WEIGHTS.get(context["Eye State"], 0)

    total_score = activity_score + traffic_score + eye_score
    return min(total_score, 100)


def classify_risk(score):
    if score <= 25:
        return "Low"
    elif score <= 50:
        return "Medium"
    elif score <= 75:
        return "High"
    else:
        return "Critical"


def assess_risk(context_data):
    """Returns the notebook's `final_risk_output` structure."""
    score = calculate_risk(context_data["context"])
    level = classify_risk(score)
    return {
        "Risk Score": score,
        "Risk Level": level,
        "Reasons": context_data["labels"],
    }


# ---------------------------------------------------------------------------
# Module 6: Intelligent Alert Generation System
# ---------------------------------------------------------------------------

ALERT_RULES = {
    "Low": {
        "Alert": "Drive Safely",
        "Severity": "Low",
        "Action": "Continue driving while maintaining attention.",
    },
    "Medium": {
        "Alert": "Stay Focused",
        "Severity": "Medium",
        "Action": "Reduce distractions and stay attentive.",
    },
    "High": {
        "Alert": "Warning!",
        "Severity": "High",
        "Action": "High driving risk detected. Please focus on the road.",
    },
    "Critical": {
        "Alert": "CRITICAL WARNING!",
        "Severity": "Critical",
        "Action": "Stop the vehicle safely and take a break immediately.",
    },
}

PRIORITY_MAP = {"Low": 1, "Medium": 2, "High": 3, "Critical": 4}


def generate_alert(risk_output):
    risk_level = risk_output["Risk Level"]
    rule = ALERT_RULES[risk_level]

    alert_report = {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Risk Score": risk_output["Risk Score"],
        "Risk Level": risk_level,
        "Severity": rule["Severity"],
        "Alert": rule["Alert"],
        "Recommended Action": rule["Action"],
        "Reasons": risk_output["Reasons"],
        "Priority": PRIORITY_MAP[risk_level],
    }
    return alert_report


# ---------------------------------------------------------------------------
# Module 7: Explainable AI layer
# ---------------------------------------------------------------------------

def generate_explanation(context_data, risk_output):
    context = context_data["context"]
    explanation = []

    if context["Driver Activity"] != "safe_driving":
        explanation.append(
            f"The driver is performing '{context['Driver Activity']}', which increases distraction."
        )

    if context["Eye State"] == "Closed":
        explanation.append(
            "The driver's eyes are closed, indicating possible drowsiness."
        )

    if context["Traffic"] == "Heavy Traffic":
        explanation.append("Heavy traffic increases the probability of collisions.")

    explanation.append(
        f"These combined factors resulted in a {risk_output['Risk Level']} "
        f"Risk Score of {risk_output['Risk Score']}/100."
    )

    return explanation
