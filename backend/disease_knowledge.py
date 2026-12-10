"""Agronomic knowledge base for Agriculture, Crop Health, and PlantVillage classes."""

CLASS_NAMES = [
    "Healthy",
    "Early Blight",
    "Late Blight",
    "Leaf Mold",
    "Bacterial Spot",
]

DOMAIN_PILLARS = {
    "agriculture": {
        "title": "Precision Agriculture",
        "subtitle": "AI-Assisted Field & Greenhouse Monitoring",
        "description": (
            "Modern precision agriculture leverages computer vision and deep learning "
            "to detect foliar stress early, reduce indiscriminate fungicide and bactericide "
            "spraying, protect yield, and support sustainable crop management."
        ),
        "metrics": [
            "Early foliar screening at leaf level",
            "Reduced chemical runoff via targeted treatment",
            "Supports Tomato, Potato, and Bell Pepper scouting",
        ],
    },
    "crop_health": {
        "title": "Crop Health Diagnostics",
        "subtitle": "5-Class Foliar Pathology Taxonomy",
        "description": (
            "Leaf morphology, chlorophyll retention, chlorotic halos, water-soaked lesions, "
            "and necrotic spotting provide reliable visual biomarkers for distinguishing "
            "healthy foliage from fungal, oomycete, and bacterial infections."
        ),
        "classes": CLASS_NAMES,
    },
    "plantvillage": {
        "title": "PlantVillage Benchmark",
        "subtitle": "Image-Based Crop Disease Recognition",
        "description": (
            "Inspired by the open-access PlantVillage leaf image dataset, this system "
            "combines a PyTorch Convolutional Neural Network (PlantDiseaseNet) with "
            "interpretable leaf pathology descriptors for transparent diagnosis."
        ),
        "supported_dataset_folders": [
            "Tomato___healthy / Potato___healthy / Pepper,_bell___healthy -> Healthy",
            "Tomato___Early_blight / Potato___Early_blight -> Early Blight",
            "Tomato___Late_blight / Potato___Late_blight -> Late Blight",
            "Tomato___Leaf_Mold -> Leaf Mold",
            "Tomato___Bacterial_spot / Pepper,_bell___Bacterial_spot -> Bacterial Spot",
        ],
    },
}

DISEASE_CATALOG = {
    "Healthy": {
        "id": "healthy",
        "name": "Healthy",
        "scientific_name": "No Pathogen Detected",
        "category": "Optimal Crop Health",
        "severity_level": "None",
        "risk_score": 0,
        "badge_color": "#16a34a",
        "affected_crops": ["Tomato", "Potato", "Bell Pepper"],
        "summary": (
            "Leaf tissue exhibits uniform chlorophyll pigmentation, intact vascular "
            "structure, and absence of necrotic lesions, chlorotic halos, or microbial mold."
        ),
        "visual_symptoms": [
            "Vibrant, even green coloration across the leaf blade",
            "Clear, undamaged leaf margins and midrib/lateral veins",
            "No concentric rings, water-soaked patches, or pinpoint dark specks",
        ],
        "recommended_actions": [
            "Maintain regular balanced irrigation at the root zone",
            "Continue weekly visual scouting of lower and upper canopy leaves",
            "Ensure adequate plant spacing for airflow and preventive hygiene",
        ],
        "prevention": [
            "Use certified disease-free seeds and transplants",
            "Practice 2-3 year crop rotation with non-solanaceous crops",
            "Sanitize pruning tools between rows",
        ],
    },
    "Early Blight": {
        "id": "early_blight",
        "name": "Early Blight",
        "scientific_name": "Alternaria solani",
        "category": "Fungal Disease",
        "severity_level": "Moderate to High",
        "risk_score": 72,
        "badge_color": "#d97706",
        "affected_crops": ["Tomato", "Potato"],
        "summary": (
            "Caused by the fungus Alternaria solani, Early Blight typically starts on "
            "older lower leaves with dark brown circular lesions showing classic "
            "concentric 'bull's-eye' target rings surrounded by a yellow chlorotic halo."
        ),
        "visual_symptoms": [
            "Dark brown to black lesions with concentric target-board rings",
            "Distinct bright yellow chlorotic halo encircling necrotic spots",
            "Progressive yellowing and premature defoliation from lower foliage upward",
        ],
        "recommended_actions": [
            "Prune and destroy heavily infected lower leaves (do not compost)",
            "Apply recommended protectant fungicides (e.g., chlorothalonil, mancozeb, or copper-based formulations per local label)",
            "Switch from overhead watering to drip irrigation to keep foliage dry",
        ],
        "prevention": [
            "Mulch soil surface to block spore splash from soil onto lower leaves",
            "Maintain adequate nitrogen and potassium nutrition to reduce stress",
            "Remove crop debris thoroughly after harvest",
        ],
    },
    "Late Blight": {
        "id": "late_blight",
        "name": "Late Blight",
        "scientific_name": "Phytophthora infestans",
        "category": "Oomycete (Water Mold)",
        "severity_level": "Critical",
        "risk_score": 95,
        "badge_color": "#dc2626",
        "affected_crops": ["Tomato", "Potato"],
        "summary": (
            "An aggressive, fast-spreading oomycete infection capable of destroying "
            "entire fields within days during cool, wet weather. Produces large, "
            "irregular water-soaked olive-grey to dark purplish-brown blotches."
        ),
        "visual_symptoms": [
            "Large, irregular water-soaked dark green, grey, or purplish-brown blotches",
            "Lesions frequently expand rapidly from leaf tips and margins",
            "White cottony sporangia may appear on leaf undersides in high humidity",
        ],
        "recommended_actions": [
            "Act immediately: isolate affected plants and remove severely blighted foliage in sealed bags",
            "Consult local agricultural extension for targeted oomycete-specific fungicides",
            "Eliminate cull piles and volunteer potato/tomato plants nearby",
        ],
        "prevention": [
            "Plant Late Blight-resistant cultivars where available",
            "Avoid prolonged leaf wetness; irrigate early in the morning",
            "Monitor cool (10-24 C), humid weather forecasts for preventive alerts",
        ],
    },
    "Leaf Mold": {
        "id": "leaf_mold",
        "name": "Leaf Mold",
        "scientific_name": "Passalora fulva (syn. Fulvia fulva)",
        "category": "Fungal Disease (High-Humidity)",
        "severity_level": "Moderate",
        "risk_score": 60,
        "badge_color": "#eab308",
        "affected_crops": ["Tomato (especially Greenhouse / High Tunnel)"],
        "summary": (
            "Thrives in humid greenhouses and dense canopies (>85% RH). Upper leaf "
            "surfaces develop diffuse pale-green to bright-yellow patches, while "
            "undersides show olive-green to velvety brownish-purple mold growth."
        ),
        "visual_symptoms": [
            "Diffuse pale-green to bright-yellow chlorotic patches on upper leaf surfaces",
            "Velvety olive-green or grey-brown fungal sporulation on leaf undersides",
            "Minimal crisp target rings compared to Early Blight; leaves eventually curl and wither",
        ],
        "recommended_actions": [
            "Reduce relative humidity below 85% via greenhouse ventilation and heating",
            "Increase canopy airflow by pruning suckers and widening plant spacing",
            "Apply labeled fungicides effective against Passalora fulva if pressure persists",
        ],
        "prevention": [
            "Select resistant tomato varieties carrying Cf resistance genes",
            "Sanitize greenhouse structures, trellises, and stakes between seasons",
            "Water at soil level early in the day so foliage dries before nightfall",
        ],
    },
    "Bacterial Spot": {
        "id": "bacterial_spot",
        "name": "Bacterial Spot",
        "scientific_name": "Xanthomonas spp.",
        "category": "Bacterial Disease",
        "severity_level": "High",
        "risk_score": 80,
        "badge_color": "#7c3aed",
        "affected_crops": ["Tomato", "Bell Pepper"],
        "summary": (
            "Caused by Xanthomonas bacteria spread by splashing rain, wind-driven "
            "aerosols, and contaminated tools. Produces numerous small, scattered "
            "water-soaked dark brown to black specks that may coalesce and tear."
        ),
        "visual_symptoms": [
            "Numerous small (1-3 mm) dark brown to black circular or angular specks",
            "Water-soaked appearance on fresh lesions, sometimes edged with narrow yellow halos",
            "Centers of older spots may dry out and drop, creating a 'shot-hole' texture",
        ],
        "recommended_actions": [
            "Avoid working in wet fields to prevent mechanical spread on hands and tools",
            "Apply copper-based bactericides (often tank-mixed per extension guidance) early",
            "Remove severely spotted leaves and sanitize tools with 70% alcohol or diluted bleach",
        ],
        "prevention": [
            "Use hot-water-treated or pathogen-tested seed",
            "Avoid overhead sprinkler irrigation",
            "Rotate out of tomatoes and peppers for at least 2-3 years",
        ],
    },
}
