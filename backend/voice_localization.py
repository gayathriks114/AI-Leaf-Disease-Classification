"""Kannada, Hindi, and English localized voice advisories for all 5 PlantVillage Crop Health classes."""

from __future__ import annotations

from typing import Dict

SUPPORTED_LANGUAGES = {
    "en": {"label": "English", "native_label": "English", "bcp47": "en-IN"},
    "kn": {"label": "Kannada", "native_label": "ಕನ್ನಡ", "bcp47": "kn-IN"},
    "hi": {"label": "Hindi", "native_label": "हिन्दी", "bcp47": "hi-IN"},
}

LOCALIZED_ADVISORIES: Dict[str, Dict[str, Dict[str, str]]] = {
    "Healthy": {
        "en": {
            "disease_label": "Healthy Crop Leaf",
            "severity_label": "No Disease Detected",
            "summary": (
                "The analyzed leaf is healthy with uniform green chlorophyll and no signs of blight, mold, or bacterial spots. "
                "Continue regular root-zone watering and weekly field scouting."
            ),
            "action": "Maintain balanced nutrients, clean pruning tools, and good airflow between plants.",
            "phonetic": (
                "The analyzed leaf is healthy with uniform green chlorophyll and no signs of disease. "
                "Continue regular root-zone watering and weekly field inspection."
            ),
        },
        "kn": {
            "disease_label": "ಆರೋಗ್ಯಕರ ಎಲೆ (Healthy)",
            "severity_label": "ಯಾವುದೇ ರೋಗ ಕಂಡುಬಂದಿಲ್ಲ",
            "summary": (
                "ಪರೀಕ್ಷಿಸಿದ ಬೆಳೆ ಎಲೆ ಸಂಪೂರ್ಣ ಆರೋಗ್ಯಕರವಾಗಿದೆ. ಎಲೆಯಲ್ಲಿ ಹಸಿರು ಬಣ್ಣ ಸಮನಾಗಿದ್ದು, "
                "ಯಾವುದೇ ಚುಕ್ಕೆ ಅಥವಾ ಕೊಳೆ ರೋಗದ ಲಕ್ಷಣಗಳಿಲ್ಲ. ನಿಯಮಿತ ನೀರಾವರಿ ಮತ್ತು ವಾರಕ್ಕೊಮ್ಮೆ ಬೆಳೆ ಪರಿಶೀಲನೆ ಮುಂದುವರಿಸಿ."
            ),
            "action": "ಸಮತೋಲಿತ ಗೊಬ್ಬರ, ಸ್ವಚ್ಛ ಕೃಷಿ ಉಪಕರಣಗಳು ಮತ್ತು ಗಿಡಗಳ ನಡುವೆ ಉತ್ತಮ ಗಾಳಿಯಾಡುವಿಕೆಯನ್ನು ಕಾಪಾಡಿ.",
            "phonetic": (
                "Pareekshisida bele ele sampoorna arogyakaravagide. Eleyalli hasiru banna samanagiddu, "
                "yavude chukke athava kole rogada lakshanagalilla. Niyamita neeravari mattu varakkomme bele parisheelane munduvarisi. "
                "Gidagala naduve uttama galiyaduva haage nodikolli."
            ),
        },
        "hi": {
            "disease_label": "स्वस्थ पत्ती (Healthy)",
            "severity_label": "कोई रोग नहीं पाया गया",
            "summary": (
                "जांच की गई फसल की पत्ती पूरी तरह स्वस्थ है। पत्ती का हरा रंग समान है और झुलसा, फफूंदी या धब्बे का कोई लक्षण नहीं है। "
                "नियमित सिंचाई और साप्ताहिक खेत निगरानी जारी रखें।"
            ),
            "action": "संतुलित पोषण दें, पौधों के बीच हवा का अच्छा प्रवाह रखें और औजारों को साफ रखें।",
            "phonetic": (
                "Jaanch ki gayi fasal ki patti poori tarah swasth hai. Patti ka hara rang samaan hai aur kisi rog ka lakshan nahi hai. "
                "Niyamit sinchai aur saptahik khet nigrani jaari rakhen."
            ),
        },
    },
    "Early Blight": {
        "en": {
            "disease_label": "Early Blight (Alternaria solani)",
            "severity_label": "Moderate to High Risk",
            "summary": (
                "Early Blight fungal infection detected. Look for dark brown target-like concentric rings surrounded by yellow halos on older lower leaves. "
                "Remove infected lower leaves immediately and switch to drip irrigation."
            ),
            "action": "Apply recommended protectant fungicides such as chlorothalonil, mancozeb, or copper sprays, and mulch soil to prevent spore splash.",
            "phonetic": (
                "Early Blight fungal infection detected. Remove infected lower leaves immediately, avoid overhead watering, "
                "and apply recommended protectant fungicides."
            ),
        },
        "kn": {
            "disease_label": "ಆರಂಭಿಕ ಅಂಗಮಾರಿ ರೋಗ (Early Blight)",
            "severity_label": "ಮಧ್ಯಮದಿಂದ ಹೆಚ್ಚಿನ ಅಪಾಯ",
            "summary": (
                "ನಿಮ್ಮ ಬೆಳೆಯಲ್ಲಿ ಆರಂಭಿಕ ಅಂಗಮಾರಿ ಅಥವಾ ಅರ್ಲಿ ಬ್ಲೈಟ್ ಶಿಲೀಂಧ್ರ ರೋಗ ಕಂಡುಬಂದಿದೆ. "
                "ಕೆಳಗಿನ ಹಳೆಯ ಎಲೆಗಳ ಮೇಲೆ ಹಳದಿ ವಲಯದೊಂದಿಗೆ ಕಂದು ಬಣ್ಣದ ವೃತ್ತಾಕಾರದ ಚುಕ್ಕೆಗಳು ಕಾಣಿಸುತ್ತವೆ. "
                "ಸೋಂಕಿತ ಕೆಳಗಿನ ಎಲೆಗಳನ್ನು ತಕ್ಷಣ ಕಿತ್ತು ನಾಶಪಡಿಸಿ ಮತ್ತು ಮೇಲ್ಭಾಗದಿಂದ ನೀರು ಸಿಂಪಡಿಸುವುದನ್ನು ನಿಲ್ಲಿಸಿ."
            ),
            "action": "ಮಣ್ಣಿನ ಮೇಲೆ ಮಲ್ಚಿಂಗ್ ಮಾಡಿ ಹಾಗೂ ಕೃಷಿ ತಜ್ಞರ ಸಲಹೆಯಂತೆ ಮ್ಯಾಂಕೋಜೆಬ್ ಅಥವಾ ತಾಮ್ರ ಆಧಾರಿತ ಶಿಲೀಂಧ್ರನಾಶಕವನ್ನು ಸಿಂಪಡಿಸಿ.",
            "phonetic": (
                "Nimma beleyalli Arambhika Angamari athava Early Blight shileendhra roga kandubandide. "
                "Kelagina haleya elegala mele haladi valayadondige kandu bannada vruttakarada chukkegalu kanisuttave. "
                "Sonkita elegalannu takshana kittu nashapadisi mattu melbhagadinda neeru simpadisuvudannu nillisi. "
                "Krishi tajnara salaheyante shileendhranashaka simpadisi."
            ),
        },
        "hi": {
            "disease_label": "अगेती झुलसा रोग (Early Blight)",
            "severity_label": "मध्यम से उच्च जोखिम",
            "summary": (
                "आपकी फसल में अगेती झुलसा या अर्ली ब्लाइट फफूंद रोग पाया गया है। "
                "पुरानी निचली पत्तियों पर पीले घेरे के साथ गहरे भूरे रंग के गोल छल्लेदार धब्बे दिखाई देते हैं। "
                "संक्रमित निचली पत्तियों को तुरंत तोड़कर नष्ट करें और ऊपर से पानी देना बंद करें।"
            ),
            "action": "मिट्टी पर मल्चिंग करें और कृषि विशेषज्ञ की सलाह से मैन्कोज़ेब या कॉपर आधारित फफूंदनाशी का छिड़काव करें।",
            "phonetic": (
                "Aapki fasal mein Ageti Jhulsa yaani Early Blight fafund rog paaya gaya hai. "
                "Nichli pattiyon par peele ghere ke saath gahre bhure gol dhabbe dikhai dete hain. "
                "Sankramit pattiyon ko turant tod kar nasht karen aur drip sinchai ka upyog karen. "
                "Krishi visheshagya ki salah se uchit fafundnashi ka chhidkav karen."
            ),
        },
    },
    "Late Blight": {
        "en": {
            "disease_label": "Late Blight (Phytophthora infestans)",
            "severity_label": "Critical Risk — Immediate Action",
            "summary": (
                "Critical Late Blight oomycete infection detected. Large water-soaked dark olive-grey or brown blotches spread rapidly from leaf margins in cool wet weather. "
                "Isolate affected plants and remove blighted leaves in sealed bags immediately."
            ),
            "action": "Apply oomycete-targeted fungicides per local agricultural extension guidance and destroy volunteer host plants.",
            "phonetic": (
                "Critical Late Blight infection detected. Isolate affected plants immediately, remove blighted leaves in sealed bags, "
                "and apply targeted fungicides per local agricultural guidance."
            ),
        },
        "kn": {
            "disease_label": "ತಡವಾದ ಅಂಗಮಾರಿ ರೋಗ (Late Blight)",
            "severity_label": "ಅತ್ಯಂತ ಗಂಭೀರ — ತಕ್ಷಣ ಕ್ರಮ ಕೈಗೊಳ್ಳಿ",
            "summary": (
                "ಎಚ್ಚರಿಕೆ! ನಿಮ್ಮ ಬೆಳೆಯಲ್ಲಿ ಗಂಭೀರವಾದ ತಡವಾದ ಅಂಗಮಾರಿ ಅಥವಾ ಲೇಟ್ ಬ್ಲೈಟ್ ರೋಗ ಕಂಡುಬಂದಿದೆ. "
                "ತಂಪಾದ ಮತ್ತು ತೇವಾಂಶವುಳ್ಳ ಹವಾಮಾನದಲ್ಲಿ ಎಲೆಗಳ ಅಂಚಿನಿಂದ ದೊಡ್ಡ ನೀರು-ನೆನೆದ ಕಪ್ಪು ಕಂದು ಮಚ್ಚೆಗಳು ವೇಗವಾಗಿ ಹರಡುತ್ತವೆ. "
                "ಬಾಧಿತ ಗಿಡಗಳನ್ನು ತಕ್ಷಣ ಪ್ರತ್ಯೇಕಿಸಿ ಮತ್ತು ರೋಗಗ್ರಸ್ತ ಎಲೆಗಳನ್ನು ಮುಚ್ಚಿದ ಚೀಲದಲ್ಲಿ ತೆಗೆದು ನಾಶಪಡಿಸಿ."
            ),
            "action": "ತಡಮಾಡದೆ ಕೃಷಿ ಇಲಾಖೆಯ ಶಿಫಾರಸಿನಂತೆ ವಿಶೇಷ ಶಿಲೀಂಧ್ರನಾಶಕವನ್ನು ಸಿಂಪಡಿಸಿ ಮತ್ತು ಬೆಳಗಿನ ವೇಳೆ ಮಾತ್ರ ಬೇರಿಗೆ ನೀರು ಕೊಡಿ.",
            "phonetic": (
                "Eccharike! Nimma beleyalli gambheeravada Tadavada Angamari athava Late Blight roga kandubandide. "
                "Elegala anchininda dodda neeru neneda kappu kandu macchegalu vegavagi haraduttave. "
                "Badhita gidagalannu takshana pratyekisi mattu rogagrasta elegalannu nashapadisi. "
                "Tadamadade krishi ilakheya shifarasinante vishesha shileendhranashaka simpadisi."
            ),
        },
        "hi": {
            "disease_label": "पछेती झुलसा रोग (Late Blight)",
            "severity_label": "गंभीर जोखिम — तुरंत कार्रवाई करें",
            "summary": (
                "सावधान! आपकी फसल में गंभीर पछेती झुलसा या लेट ब्लाइट रोग पाया गया है। "
                "ठंडे और नमी वाले मौसम में पत्तियों के किनारों से बड़े पानी से भीगे गहरे धब्बे तेजी से फैलते हैं। "
                "प्रभावित पौधों को तुरंत अलग करें और संक्रमित पत्तियों को सीलबंद थैली में निकालकर नष्ट करें।"
            ),
            "action": "बिना देरी किए कृषि विभाग की सलाह से उपयुक्त फफूंदनाशी का छिड़काव करें और सुबह के समय केवल जड़ में सिंचाई करें।",
            "phonetic": (
                "Saavdhan! Aapki fasal mein gambhir Pachheti Jhulsa yaani Late Blight rog paaya gaya hai. "
                "Pattiyon ke kinaron se bade gahre dhabbe tezi se failte hain. "
                "Prabhavit paudhon ko turant alag karen aur sankramit pattiyon ko nasht karen. "
                "Bina deri kiye krishi visheshagya ki salah se upyukt fafundnashi ka chhidkav karen."
            ),
        },
    },
    "Leaf Mold": {
        "en": {
            "disease_label": "Leaf Mold (Passalora fulva)",
            "severity_label": "Moderate Risk — Humidity Driven",
            "summary": (
                "Leaf Mold fungal infection detected, commonly triggered by high greenhouse humidity above 85 percent. "
                "Upper leaf surfaces show pale-to-bright yellow patches while undersides develop olive velvety mold."
            ),
            "action": "Increase greenhouse ventilation, prune dense suckers for airflow, and water only at soil level in the morning.",
            "phonetic": (
                "Leaf Mold detected, usually caused by high humidity above 85 percent. "
                "Improve ventilation, prune dense foliage for airflow, and water at soil level in the morning."
            ),
        },
        "kn": {
            "disease_label": "ಎಲೆ ಬೂಷ್ಟು ರೋಗ (Leaf Mold)",
            "severity_label": "ಮಧ್ಯಮ ಅಪಾಯ — ಹೆಚ್ಚಿನ ತೇವಾಂಶ",
            "summary": (
                "ನಿಮ್ಮ ಬೆಳೆಯಲ್ಲಿ ಎಲೆ ಬೂಷ್ಟು ಅಥವಾ ಲೀಫ್ ಮೋಲ್ಡ್ ರೋಗ ಕಂಡುಬಂದಿದೆ. "
                "ಪಾಲಿಹೌಸ್ ಅಥವಾ ದಟ್ಟವಾದ ಬೆಳೆಯಲ್ಲಿ ಶೇಕಡಾ ಎಂಬತ್ತೈದಕ್ಕಿಂತ ಹೆಚ್ಚು ತೇವಾಂಶವಿದ್ದಾಗ ಇದು ಕಾಣಿಸುತ್ತದೆ. "
                "ಎಲೆಯ ಮೇಲ್ಭಾಗದಲ್ಲಿ ತಿಳಿ ಹಳದಿ ಮಚ್ಚೆಗಳು ಹಾಗೂ ಕೆಳಭಾಗದಲ್ಲಿ ಆಲಿವ್ ಬಣ್ಣದ ಬೂಷ್ಟು ಬೆಳೆಯುತ್ತದೆ."
            ),
            "action": "ಗ್ರೀನ್‌ಹೌಸ್‌ನಲ್ಲಿ ಗಾಳಿಯಾಡುವಿಕೆಯನ್ನು ಹೆಚ್ಚಿಸಿ, ತೇವಾಂಶ ಕಡಿಮೆ ಮಾಡಿ ಮತ್ತು ಬೆಳಗ್ಗೆ ಬೇರಿನ ಬಳಿ ಮಾತ್ರ ನೀರು ಹಾಯಿಸಿ.",
            "phonetic": (
                "Nimma beleyalli Ele Booshtu athava Leaf Mold roga kandubandide. "
                "Hecchina tevamshaviddaga eleya melbhagadalli haladi macchegalu mattu kelabhagadalli booshtu beleyuttade. "
                "Greenhouse nalli galiyaduva haage nodikolli, tevamsha kadime madi mattu belagge berige matra neeru hayisi."
            ),
        },
        "hi": {
            "disease_label": "पत्ती फफूंदी रोग (Leaf Mold)",
            "severity_label": "मध्यम जोखिम — अधिक नमी",
            "summary": (
                "आपकी फसल में पत्ती फफूंदी या लीफ मोल्ड रोग पाया गया है। "
                "पॉलीहाउस या घनी फसल में पचासी प्रतिशत से अधिक नमी होने पर पत्तियों के ऊपर पीले धब्बे और नीचे मखमली फफूंदी उगती है।"
            ),
            "action": "ग्रीनहाउस में हवा का आवागमन बढ़ाएं, नमी कम करें और सुबह के समय केवल जड़ों में सिंचाई करें।",
            "phonetic": (
                "Aapki fasal mein Patti Fafundi yaani Leaf Mold rog paaya gaya hai. "
                "Adhik nami hone par pattiyon ke upar peele dhabbe aur niche fafundi ugti hai. "
                "Greenhouse mein hawa ka aawagaman badhayen, nami kam karen aur subah ke samay jadon mein sinchai karen."
            ),
        },
    },
    "Bacterial Spot": {
        "en": {
            "disease_label": "Bacterial Spot (Xanthomonas spp.)",
            "severity_label": "High Risk — Contagious",
            "summary": (
                "Bacterial Spot infection detected. Numerous small dark brown-to-black water-soaked specks appear across the leaf and spread easily through rain splash or wet tools. "
                "Avoid handling wet plants and sanitize tools carefully."
            ),
            "action": "Apply labeled copper-based bactericides early, stop overhead irrigation, and remove heavily spotted foliage.",
            "phonetic": (
                "Bacterial Spot infection detected. Avoid working with wet plants, sanitize pruning tools, "
                "and apply copper-based bactericides early."
            ),
        },
        "kn": {
            "disease_label": "ಬ್ಯಾಕ್ಟೀರಿಯಾ ಚುಕ್ಕೆ ರೋಗ (Bacterial Spot)",
            "severity_label": "ಹೆಚ್ಚಿನ ಅಪಾಯ — ವೇಗವಾಗಿ ಹರಡುತ್ತದೆ",
            "summary": (
                "ನಿಮ್ಮ ಬೆಳೆಯಲ್ಲಿ ಬ್ಯಾಕ್ಟೀರಿಯಾ ಚುಕ್ಕೆ ರೋಗ ಕಂಡುಬಂದಿದೆ. "
                "ಎಲೆಯ ಮೇಲೆ ಸಣ್ಣ ಸಣ್ಣ ಕಪ್ಪು ಅಥವಾ ಗಾಢ ಕಂದು ಬಣ್ಣದ ನೀರು-ನೆನೆದ ಚುಕ್ಕೆಗಳು ಕಾಣಿಸುತ್ತವೆ. "
                "ಮಳೆ ಹನಿ ಮತ್ತು ತೇವಾಂಶವಿರುವ ಉಪಕರಣಗಳಿಂದ ಇದು ವೇಗವಾಗಿ ಹರಡುವುದರಿಂದ, ಎಲೆಗಳು ಒದ್ದೆಯಾಗಿರುವಾಗ ತೋಟದಲ್ಲಿ ಕೆಲಸ ಮಾಡಬೇಡಿ."
            ),
            "action": "ಆರಂಭಿಕ ಹಂತದಲ್ಲೇ ತಾಮ್ರ ಆಧಾರಿತ ಬ್ಯಾಕ್ಟೀರಿಯಾನಾಶಕವನ್ನು ಸಿಂಪಡಿಸಿ ಮತ್ತು ಕತ್ತರಿ ಹಾಗೂ ಉಪಕರಣಗಳನ್ನು ಸ್ಯಾನಿಟೈಸ್ ಮಾಡಿ.",
            "phonetic": (
                "Nimma beleyalli Bacteria Chukke roga kandubandide. "
                "Eleya mele sanna sanna kappu athava kandu bannada chukkegalu kanisuttave. "
                "Elegalu oddeyagiruvaga totadalli kelasa madabedi mattu upakaranagalannu svacchavagi idi. "
                "Tamra adharita bacterianashaka simpadisi."
            ),
        },
        "hi": {
            "disease_label": "जीवाणु धब्बा रोग (Bacterial Spot)",
            "severity_label": "उच्च जोखिम — तेजी से फैलने वाला",
            "summary": (
                "आपकी फसल में जीवाणु धब्बा या बैक्टीरियल स्पॉट रोग पाया गया है। "
                "पत्ती पर छोटे-छोटे गहरे भूरे और काले पानी जैसे धब्बे दिखाई देते हैं। "
                "बारिश की छींटों और गीले औजारों से यह तेजी से फैलता है, इसलिए गीले पौधों को छूने से बचें।"
            ),
            "action": "शुरुआती अवस्था में ही कॉपर आधारित जीवाणुनाशी का छिड़काव करें और औजारों को अच्छी तरह कीटाणुरहित करें।",
            "phonetic": (
                "Aapki fasal mein Jivanu Dhabba yaani Bacterial Spot rog paaya gaya hai. "
                "Patti par chhote chhote gahre bhure aur kaale dhabbe dikhai dete hain. "
                "Geele paudhon ko chhoone se bachen, auzaron ko saaf karen aur shuruat mein hi copper jivanunashi ka chhidkav karen."
            ),
        },
    },
}


def build_voice_payload(class_name: str, confidence_pct: float | None = None) -> Dict[str, Dict[str, str]]:
    """Return English, Kannada, and Hindi spoken texts for a given disease class."""
    entry = LOCALIZED_ADVISORIES.get(class_name, LOCALIZED_ADVISORIES["Healthy"])
    conf_rounded = round(confidence_pct, 1) if confidence_pct is not None else None

    payload: Dict[str, Dict[str, str]] = {}
    for lang, meta in SUPPORTED_LANGUAGES.items():
        loc = entry[lang]
        if lang == "kn" and conf_rounded is not None:
            full_native = (
                f"ರೋಗ ನಿರ್ಣಯ: {loc['disease_label']}. ವಿಶ್ವಾಸಾರ್ಹತೆ: ಶೇಕಡಾ {conf_rounded}. "
                f"ತೀವ್ರತೆ: {loc['severity_label']}. {loc['summary']} ಸಲಹೆ: {loc['action']}"
            )
            full_phonetic = (
                f"Roga nirnaya: {class_name}. Confidence: {conf_rounded} percent. "
                f"{loc['phonetic']}"
            )
        elif lang == "hi" and conf_rounded is not None:
            full_native = (
                f"रोग पहचान: {loc['disease_label']}. विश्वास स्तर: {conf_rounded} प्रतिशत। "
                f"गंभीरता: {loc['severity_label']}. {loc['summary']} सुझाव: {loc['action']}"
            )
            full_phonetic = (
                f"Rog pahchan: {class_name}. Confidence: {conf_rounded} percent. "
                f"{loc['phonetic']}"
            )
        else:
            conf_part = f" Confidence: {conf_rounded} percent." if conf_rounded is not None else ""
            full_native = f"Diagnosis: {loc['disease_label']}.{conf_part} {loc['summary']} Recommended action: {loc['action']}"
            full_phonetic = f"Diagnosis: {class_name}.{conf_part} {loc['phonetic']}"

        payload[lang] = {
            "language": lang,
            "label": meta["label"],
            "native_label": meta["native_label"],
            "bcp47": meta["bcp47"],
            "disease_label": loc["disease_label"],
            "severity_label": loc["severity_label"],
            "summary": loc["summary"],
            "action": loc["action"],
            "spoken_native": full_native,
            "spoken_phonetic": full_phonetic,
        }
    return payload
