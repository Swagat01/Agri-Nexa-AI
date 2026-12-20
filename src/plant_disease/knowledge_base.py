"""
Agri Nexa AI — Botanical Pathology Knowledge Base
===================================================
Provides verified pathogen names, symptom descriptions, and agronomic
preventive/management guidance for all 16 supported plant disease and healthy classes.
"""

from typing import Dict

DISEASE_KNOWLEDGE_BASE: Dict[str, Dict[str, str]] = {
    "Apple___Apple_scab": {
        "crop": "Apple",
        "disease": "Apple Scab",
        "condition": "Diseased",
        "pathogen": "Venturia inaequalis (Fungal)",
        "symptoms": "Olive-green to dark brown velvety lesions on upper leaf surfaces, curling or distorted young leaves, and premature defoliation.",
        "prevention": "Remove and compost fallen infected leaves in autumn, prune dense canopies for airflow, select resistant cultivars, and apply preventative protectant fungicides at green-tip stage when warranted."
    },
    "Apple___Black_rot": {
        "crop": "Apple",
        "disease": "Black Rot (Frogeye Leaf Spot)",
        "condition": "Diseased",
        "pathogen": "Botryosphaeria obtusa (Fungal)",
        "symptoms": "Small purple flecks enlarging into circular 'frogeye' lesions with tan centers and purple margins on foliage; can progress to bark cankers.",
        "prevention": "Prune out dead wood, mummified fruit, and fire-blight cankers; maintain tree vigor and consult extension schedules for targeted orchard fungicide sprays."
    },
    "Apple___healthy": {
        "crop": "Apple",
        "disease": "Healthy Foliage",
        "condition": "Healthy",
        "pathogen": "None Detected",
        "symptoms": "Uniform deep green lamina, intact serrated margins, clear venation, and no necrotic spots or fungal sporulation.",
        "prevention": "Continue balanced NPK fertilization, drip irrigation scheduling, seasonal canopy pruning, and routine scouting."
    },
    "Corn_(maize)___Common_rust_": {
        "crop": "Corn (Maize)",
        "disease": "Common Rust",
        "condition": "Diseased",
        "pathogen": "Puccinia sorghi (Fungal)",
        "symptoms": "Elongated cinnamon-brown powdery pustules scattered across both upper and lower leaf surfaces that turn dark brown to black as spores mature.",
        "prevention": "Plant rust-resistant maize hybrids, monitor cool humid mornings (15–22 °C), and apply approved foliar fungicides only if thresholds are exceeded before silking."
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "crop": "Corn (Maize)",
        "disease": "Northern Corn Leaf Blight",
        "condition": "Diseased",
        "pathogen": "Exserohilum turcicum (Fungal)",
        "symptoms": "Long, elliptical, cigar-shaped grayish-green to tan necrotic lesions (2.5–15 cm) running parallel to leaf veins, coalescing under heavy infection.",
        "prevention": "Rotate maize with non-host legumes, incorporate or manage infected crop residue after harvest, plant resistant hybrids, and scout before tasseling."
    },
    "Corn_(maize)___healthy": {
        "crop": "Corn (Maize)",
        "disease": "Healthy Foliage",
        "condition": "Healthy",
        "pathogen": "None Detected",
        "symptoms": "Rich green linear blades with strong parallel midribs and clean leaf surfaces without rust pustules or blight lesions.",
        "prevention": "Maintain optimal nitrogen side-dressing, weed-free rows, and consistent soil moisture through silking and grain fill."
    },
    "Grape___Black_rot": {
        "crop": "Grape",
        "disease": "Grape Black Rot",
        "condition": "Diseased",
        "pathogen": "Guignardia bidwellii (Fungal)",
        "symptoms": "Reddish-brown circular leaf spots with dark brown borders containing tiny black pinpoint fruiting bodies (pycnidia) arranged in a ring.",
        "prevention": "Remove mummified berries and infected canes during winter pruning, manage trellis canopy airflow, and apply preventative sprays from bud break through fruit set."
    },
    "Grape___healthy": {
        "crop": "Grape",
        "disease": "Healthy Foliage",
        "condition": "Healthy",
        "pathogen": "None Detected",
        "symptoms": "Clean palmate-lobed leaves showing healthy chlorophyll pigmentation, intact margins, and absence of necrotic rings.",
        "prevention": "Practice balanced shoot positioning, drip moisture management, and periodic micronutrient tissue checks."
    },
    "Pepper,_bell___Bacterial_spot": {
        "crop": "Bell Pepper",
        "disease": "Bacterial Leaf Spot",
        "condition": "Diseased",
        "pathogen": "Xanthomonas campestris pv. vesicatoria (Bacterial)",
        "symptoms": "Small water-soaked lesions that turn dark brown to black with greasy margins and chlorotic yellow halos, leading to premature leaf drop.",
        "prevention": "Use certified disease-free seed/transplants, avoid overhead splash irrigation, practice 2–3 year crop rotation away from solanaceous crops, and apply fixed copper bactericides cautiously."
    },
    "Pepper,_bell___healthy": {
        "crop": "Bell Pepper",
        "disease": "Healthy Foliage",
        "condition": "Healthy",
        "pathogen": "None Detected",
        "symptoms": "Glossy green ovate leaves with smooth texture, strong turgor, and zero water-soaked lesions or chlorosis.",
        "prevention": "Sustain consistent root-zone moisture with mulching, balanced calcium/NPK nutrition, and regular pest monitoring."
    },
    "Potato___Early_blight": {
        "crop": "Potato",
        "disease": "Early Blight",
        "condition": "Diseased",
        "pathogen": "Alternaria solani (Fungal)",
        "symptoms": "Dark brown lesions featuring characteristic concentric 'bullseye' target rings, primarily initiating on older lower leaves surrounded by yellow halos.",
        "prevention": "Practice 3-year crop rotation, avoid nitrogen deficiency that predisposes plants to Alternaria, eliminate volunteer potatoes, and time irrigation early in the day."
    },
    "Potato___Late_blight": {
        "crop": "Potato",
        "disease": "Late Blight",
        "condition": "Diseased",
        "pathogen": "Phytophthora infestans (Oomycete)",
        "symptoms": "Rapidly expanding irregular water-soaked pale green to brownish-black blotches with white downy mildew rings visible on leaf undersides in humid conditions.",
        "prevention": "Use certified blight-free seed tubers, hill soil cleanly to shield tubers, destroy cull piles immediately, and seek urgent local extension advice for preventative oomycete management."
    },
    "Potato___healthy": {
        "crop": "Potato",
        "disease": "Healthy Foliage",
        "condition": "Healthy",
        "pathogen": "None Detected",
        "symptoms": "Vigorous compound pinnate green leaves with firm stems and zero water-soaked blight patches or target spots.",
        "prevention": "Maintain even soil moisture during tuber bulking, ridge soil properly, and scout field perimeters after cool rain events."
    },
    "Tomato___Early_blight": {
        "crop": "Tomato",
        "disease": "Early Blight",
        "condition": "Diseased",
        "pathogen": "Alternaria solani (Fungal)",
        "symptoms": "Circular to angular dark brown spots containing concentric rings ('target-board' pattern) on mature lower foliage accompanied by leaf yellowing.",
        "prevention": "Mulch soil to prevent soil-splash spore dispersal, stake plants and prune lower leaves close to the ground, water at root base, and rotate out of Solanaceae."
    },
    "Tomato___Late_blight": {
        "crop": "Tomato",
        "disease": "Late Blight",
        "condition": "Diseased",
        "pathogen": "Phytophthora infestans (Oomycete)",
        "symptoms": "Large, irregular greenish-black water-soaked lesions along leaf tips and margins often bordered by pale halos and white fungal-like growth on undersides.",
        "prevention": "Ensure wide plant spacing for fast foliage drying, avoid overhead watering, remove infected plants promptly to limit wind-blown sporangia, and consult local agronomists."
    },
    "Tomato___healthy": {
        "crop": "Tomato",
        "disease": "Healthy Foliage",
        "condition": "Healthy",
        "pathogen": "None Detected",
        "symptoms": "Vibrant green serrated leaflets displaying uniform chlorophyll distribution and no curling, blight, or bacterial spots.",
        "prevention": "Maintain steady calcium and potassium supply, prune suckers strategically, mulch soil beds, and continue routine weekly scouting."
    },
}


def get_disease_info(class_label: str) -> Dict[str, str]:
    """Retrieve structured metadata for a predicted plant disease class label."""
    if class_label in DISEASE_KNOWLEDGE_BASE:
        return DISEASE_KNOWLEDGE_BASE[class_label]
    parts = class_label.split("___")
    crop = parts[0].replace("_", " ") if parts else "Plant"
    disease = parts[1].replace("_", " ") if len(parts) > 1 else class_label
    return {
        "crop": crop,
        "disease": disease,
        "condition": "Healthy" if "healthy" in disease.lower() else "Diseased",
        "pathogen": "None Detected" if "healthy" in disease.lower() else "Unclassified Pathogen",
        "symptoms": "Inspect leaf surface carefully for localized lesions or discoloration.",
        "prevention": "Consult a qualified local agricultural extension specialist for accurate field verification."
    }
