"""Dedicated conversational response formatter separating display and spoken output."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from speech.tts import clean_text_for_speech

_DIGIT_WORDS: dict[str, str] = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}

_AI_JARGON_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\baccording to (?:the )?(?:api|railcore|mcp|database|tool)(?: response| output| data)?[,:\s]*", re.I), ""),
    (re.compile(r"\b(?:the )?(?:database|api|tool|system) (?:returned|shows|indicates)[,:\s]*", re.I), ""),
    (re.compile(r"^(?:certainly|of course|absolutely|definitely)[!.,\s]+", re.I), ""),
    (re.compile(r"\bi apologize for (?:any |the )?inconvenience[.!]?\s*", re.I), ""),
    (re.compile(r"\bplease note that\b[,:\s]*", re.I), ""),
)

_ORDINAL_WORDS = ("first", "second", "third", "fourth", "fifth")

_DISPLAY_LABELS: dict[str, dict[str, str]] = {
    "en": {
        "train": "Train",
        "status": "Status",
        "cancelled": "Cancelled",
        "late": "Running about {m} minutes late",
        "on_time": "Running on time",
        "at_station": "Location: Currently at Coimbatore Junction",
        "departed": "Location: Already departed Coimbatore Junction",
        "curr_loc": "Current location",
        "expected_at": "Expected at Coimbatore",
        "no_stop": "Platform: Does not stop at Coimbatore Junction",
        "platform": "Platform",
        "expected_pf": "Expected platform",
        "reported_pf": "Reported platform",
        "expected_check": "expected — check station display",
        "unverified_check": "Unverified (check station display)",
        "not_announced": "Not yet announced",
    },
    "ta": {
        "train": "ரயில்",
        "status": "நிலை",
        "cancelled": "ரத்து செய்யப்பட்டது",
        "late": "சுமார் {m} நிமிடங்கள் தாமதமாக இயங்குகிறது",
        "on_time": "நேரத்திற்கு இயங்குகிறது",
        "at_station": "தற்போதைய இடம்: கோயம்புத்தூர் சந்திப்பில் உள்ளது",
        "departed": "தற்போதைய இடம்: கோயம்புத்தூர் சந்திப்பிலிருந்து புறப்பட்டுவிட்டது",
        "curr_loc": "தற்போதைய இடம்",
        "expected_at": "கோயம்புத்தூரில் எதிர்பார்க்கப்படும் நேரம்",
        "no_stop": "பிளாட்ஃபாம்: கோயம்புத்தூர் சந்திப்பில் நிற்காது",
        "platform": "பிளாட்ஃபாம்",
        "expected_pf": "எதிர்பார்க்கப்படும் பிளாட்ஃபாம்",
        "reported_pf": "அறிவிக்கப்பட்ட பிளாட்ஃபாம்",
        "expected_check": "எதிர்பார்க்கப்படுகிறது — நிலைய அறிவிப்பு பலகையைப் பார்க்கவும்",
        "unverified_check": "உறுதிப்படுத்தப்படவில்லை (நிலைய அறிவிப்பு பலகையைப் பார்க்கவும்)",
        "not_announced": "இன்னும் அறிவிக்கப்படவில்லை",
    },
    "hi": {
        "train": "ट्रेन",
        "status": "स्थिति",
        "cancelled": "रद्द",
        "late": "लगभग {m} मिनट देरी से चल रही है",
        "on_time": "समय पर चल रही है",
        "at_station": "वर्तमान स्थान: कोयंबटूर जंक्शन पर है",
        "departed": "वर्तमान स्थान: कोयंबटूर जंक्शन से रवाना हो चुकी है",
        "curr_loc": "वर्तमान स्थान",
        "expected_at": "कोयंबटूर पहुंचने का अनुमानित समय",
        "no_stop": "प्लेटफ़ॉर्म: कोयंबटूर जंक्शन पर नहीं रुकती",
        "platform": "प्लेटफ़ॉर्म",
        "expected_pf": "अपेक्षित प्लेटफ़ॉर्म",
        "reported_pf": "सूचित प्लेटफ़ॉर्म",
        "expected_check": "अपेक्षित — स्टेशन डिस्प्ले देखें",
        "unverified_check": "असत्यापित (स्टेशन डिस्प्ले देखें)",
        "not_announced": "अभी घोषित नहीं",
    },
    "te": {
        "train": "రైలు",
        "status": "స్థితి",
        "cancelled": "రద్దు చేయబడింది",
        "late": "సుమారు {m} నిమిషాలు ఆలస్యంగా నడుస్తోంది",
        "on_time": "సమయానికి నడుస్తోంది",
        "at_station": "ప్రస్తుత స్థానం: కోయంబత్తూర్ జంక్షన్‌లో ఉంది",
        "departed": "ప్రస్తుత స్థానం: కోయంబత్తూర్ జంక్షన్ నుండి బయలుదేరింది",
        "curr_loc": "ప్రస్తుత స్థానం",
        "expected_at": "కోయంబత్తూర్ చేరే అంచనా సమయం",
        "no_stop": "ప్లాట్‌ఫారమ్: కోయంబత్తూర్ జంక్షన్‌లో ఆగదు",
        "platform": "ప్లాట్‌ఫారమ్",
        "expected_pf": "అంచనా ప్లాట్‌ఫారమ్",
        "reported_pf": "నివేదించబడిన ప్లాట్‌ఫారమ్",
        "expected_check": "అంచనా — స్టేషన్ డిస్‌ప్లే చూడండి",
        "unverified_check": "నిర్ధారించబడలేదు (స్టేషన్ డిస్‌ప్లే చూడండి)",
        "not_announced": "ఇంకా ప్రకటించలేదు",
    },
    "kn": {
        "train": "ರೈಲು",
        "status": "ಸ್ಥಿತಿ",
        "cancelled": "ರದ್ದುಗೊಂಡಿದೆ",
        "late": "ಸುಮಾರು {m} ನಿಮಿಷ ತಡವಾಗಿ ಚಲಿಸುತ್ತಿದೆ",
        "on_time": "ಸಮಯಕ್ಕೆ ಸರಿಯಾಗಿ ಚಲಿಸುತ್ತಿದೆ",
        "at_station": "ಪ್ರಸ್ತುತ ಸ್ಥಳ: ಕೊಯಮತ್ತೂರು ಜಂಕ್ಷನ್‌ನಲ್ಲಿದೆ",
        "departed": "ಪ್ರಸ್ತುತ ಸ್ಥಳ: ಕೊಯಮತ್ತೂರು ಜಂಕ್ಷನ್‌ನಿಂದ ಹೊರಟಿದೆ",
        "curr_loc": "ಪ್ರಸ್ತುತ ಸ್ಥಳ",
        "expected_at": "ಕೊಯಮತ್ತೂರು ತಲುಪುವ ನಿರೀಕ್ಷಿತ ಸಮಯ",
        "no_stop": "ಪ್ಲಾಟ್‌ಫಾರ್ಮ್: ಕೊಯಮತ್ತೂರು ಜಂಕ್ಷನ್‌ನಲ್ಲಿ ನಿಲ್ಲುವುದಿಲ್ಲ",
        "platform": "ಪ್ಲಾಟ್‌ಫಾರ್ಮ್",
        "expected_pf": "ನಿರೀಕ್ಷಿತ ಪ್ಲಾಟ್‌ಫಾರ್ಮ್",
        "reported_pf": "ವರದಿಯಾದ ಪ್ಲಾಟ್‌ಫಾರ್ಮ್",
        "expected_check": "ನಿರೀಕ್ಷಿತ — ನಿಲ್ದಾಣದ ಡಿಸ್‌ಪ್ಲೇ ನೋಡಿ",
        "unverified_check": "ದೃಢೀಕರಿಸಲಾಗಿಲ್ಲ (ನಿಲ್ದಾಣದ ಡಿಸ್‌ಪ್ಲೇ ನೋಡಿ)",
        "not_announced": "ಇನ್ನೂ ಘೋಷಿಸಲಾಗಿಲ್ಲ",
    },
    "ml": {
        "train": "ട്രെയിൻ",
        "status": "നില",
        "cancelled": "റദ്ദാക്കി",
        "late": "ഏകദേശം {m} മിനിറ്റ് വൈകിയാണ് ഓടുന്നത്",
        "on_time": "സമയബന്ധിതമായി ഓടുന്നു",
        "at_station": "നിലവിലെ സ്ഥാനം: കോയമ്പത്തൂർ ജംഗ്ഷനിൽ എത്തി",
        "departed": "നിലവിലെ സ്ഥാനം: കോയമ്പത്തൂർ ജംഗ്ഷനിൽ നിന്ന് പുറപ്പെട്ടു",
        "curr_loc": "നിലവിലെ സ്ഥാനം",
        "expected_at": "കോയമ്പത്തൂരിൽ എത്തുന്ന പ്രതീക്ഷിത സമയം",
        "no_stop": "പ്ലാറ്റ്‌ഫോം: കോയമ്പത്തൂർ ജംഗ്ഷനിൽ നിർത്തില്ല",
        "platform": "പ്ലാറ്റ്‌ഫോം",
        "expected_pf": "പ്രതീക്ഷിക്കുന്ന പ്ലാറ്റ്‌ഫോം",
        "reported_pf": "റിപ്പോർട്ട് ചെയ്ത പ്ലാറ്റ്‌ഫോം",
        "expected_check": "പ്രതീക്ഷിക്കുന്നത് — സ്റ്റേഷൻ ഡിസ്‌പ്ലേ പരിശോധിക്കുക",
        "unverified_check": "സ്ഥിരീകരിച്ചിട്ടില്ല (സ്റ്റേഷൻ ഡിസ്‌പ്ലേ പരിശോധിക്കുക)",
        "not_announced": "ഇതുവരെ പ്രഖ്യാപിച്ചിട്ടില്ല",
    },
    "bn": {
        "train": "ট্রেন",
        "status": "অবস্থা",
        "cancelled": "বাতিল",
        "late": "প্রায় {m} মিনিট দেরিতে চলছে",
        "on_time": "সময়মতো চলছে",
        "at_station": "বর্তমান অবস্থান: কোয়েম্বাটোর জংশনে রয়েছে",
        "departed": "বর্তমান অবস্থান: কোয়েম্বাটোর জংশন ছেড়েছে",
        "curr_loc": "বর্তমান অবস্থান",
        "expected_at": "কোয়েম্বাটোর পৌঁছানোর সম্ভাব্য সময়",
        "no_stop": "প্ল্যাটফর্ম: কোয়েম্বাটোর জংশনে থামবে না",
        "platform": "প্ল্যাটফর্ম",
        "expected_pf": "সম্ভাব্য প্ল্যাটফর্ম",
        "reported_pf": "প্রাপ্ত প্ল্যাটফর্ম",
        "expected_check": "সম্ভাব্য — স্টেশন ডিসপ্লে দেখুন",
        "unverified_check": "অনিশ্চিত (স্টেশন ডিসপ্লে দেখুন)",
        "not_announced": "এখনও ঘোষণা হয়নি",
    },
    "mr": {
        "train": "गाडी",
        "status": "स्थिती",
        "cancelled": "रद्द",
        "late": "सुमारे {m} मिनिटे उशिराने धावत आहे",
        "on_time": "वेळेवर धावत आहे",
        "at_station": "सध्याचे ठिकाण: कोईम्बतूर जंक्शनवर आहे",
        "departed": "सध्याचे ठिकाण: कोईम्बतूर जंक्शनवरून सुटली आहे",
        "curr_loc": "सध्याचे ठिकाण",
        "expected_at": "कोईम्बतूर येथे पोहोचण्याची अपेक्षित वेळ",
        "no_stop": "प्लॅटफॉर्म: कोईम्बतूर जंक्शनवर थांबत नाही",
        "platform": "प्लॅटफॉर्म",
        "expected_pf": "अपेक्षित प्लॅटफॉर्म",
        "reported_pf": "नोंदवलेला प्लॅटफॉर्म",
        "expected_check": "अपेक्षित — स्टेशन डिस्प्ले पहा",
        "unverified_check": "अनिश्चित (स्टेशन डिस्प्ले पहा)",
        "not_announced": "अद्याप जाहीर नाही",
    },
    "gu": {
        "train": "ટ્રેન",
        "status": "સ્થિતિ",
        "cancelled": "રદ",
        "late": "આશરે {m} મિનિટ મોડી ચાલી રહી છે",
        "on_time": "સમયસર ચાલી રહી છે",
        "at_station": "હાલનું સ્થાન: કોઈમ્બતુર જંક્શન પર છે",
        "departed": "હાલનું સ્થાન: કોઈમ્બતુર જંક્શનથી ઉપડી ગઈ છે",
        "curr_loc": "હાલનું સ્થાન",
        "expected_at": "कोईમ્બતુર પહોંચવાનો અંદાજિત સમય",
        "no_stop": "પ્લેટફોર્મ: કોઈમ્બતુર જંક્શન પર રોકાતી નથી",
        "platform": "પ્લેટફોર્મ",
        "expected_pf": "અપેક્ષિત પ્લેટફોર્મ",
        "reported_pf": "નોંધાયેલ પ્લેટફોર્મ",
        "expected_check": "અપેક્ષિત — સ્ટેશન ડિસ્પ્લે જુઓ",
        "unverified_check": "અપ્રમાણિત (સ્ટેશન ડિસ્પ્લે જુઓ)",
        "not_announced": "હજી જાહેર નથી",
    },
    "pa": {
        "train": "ਟਰੇਨ",
        "status": "ਸਥਿਤੀ",
        "cancelled": "ਰੱਦ",
        "late": "ਲਗਭਗ {m} ਮਿੰਟ ਦੇਰੀ ਨਾਲ ਚੱਲ ਰਹੀ ਹੈ",
        "on_time": "ਸਮੇਂ ਸਿਰ ਚੱਲ ਰਹੀ ਹੈ",
        "at_station": "ਮੌਜੂਦਾ ਸਥਾਨ: ਕੋਇੰਬਟੂਰ ਜੰਕਸ਼ਨ 'ਤੇ ਹੈ",
        "departed": "ਮੌਜੂਦਾ ਸਥਾਨ: ਕੋਇੰਬਟੂਰ ਜੰਕਸ਼ਨ ਤੋਂ ਰਵਾਨਾ ਹੋ ਚੁੱਕੀ ਹੈ",
        "curr_loc": "ਮੌਜੂਦਾ ਸਥਾਨ",
        "expected_at": "ਕੋਇੰਬਟੂਰ ਪਹੁੰਚਣ ਦਾ ਅਨੁਮਾਨਿਤ ਸਮਾਂ",
        "no_stop": "ਪਲੇਟਫਾਰਮ: ਕੋਇੰਬਟੂਰ ਜੰਕਸ਼ਨ 'ਤੇ ਨਹੀਂ ਰੁਕਦੀ",
        "platform": "ਪਲੇਟਫਾਰਮ",
        "expected_pf": "ਅਨੁਮਾਨਿਤ ਪਲੇਟਫਾਰਮ",
        "reported_pf": "ਦੱਸਿਆ ਗਿਆ ਪਲੇਟਫਾਰਮ",
        "expected_check": "ਅਨੁਮਾਨਿਤ — ਸਟੇਸ਼ਨ ਡਿਸਪਲੇ ਦੇਖੋ",
        "unverified_check": "ਅਪ੍ਰਮਾਣਿਤ (ਸਟੇਸ਼ਨ ਡਿਸਪਲੇ ਦੇਖੋ)",
        "not_announced": "ਅਜੇ ਐਲਾਨ ਨਹੀਂ ਹੋਇਆ",
    },
    "od": {
        "train": "ଟ୍ରେନ୍",
        "status": "ସ୍ଥିତି",
        "cancelled": "ବାତିଲ୍",
        "late": "ପ୍ରାୟ {m} ମିନିଟ୍ ବିଳମ୍ବରେ ଚାଲୁଛି",
        "on_time": "ଠିକ୍ ସମୟରେ ଚାଲୁଛି",
        "at_station": "ବର୍ତ୍ତମାନ ସ୍ଥାନ: କୋଏମ୍ବାଟୁର ଜଙ୍କସନରେ ଅଛି",
        "departed": "ବର୍ତ୍ତମାନ ସ୍ଥାନ: କୋଏମ୍ବାଟୁର ଜଙ୍କସନରୁ ଛାଡ଼ି ସାରିଛି",
        "curr_loc": "ବର୍ତ୍ତମାନ ସ୍ଥାନ",
        "expected_at": "କୋଏମ୍ବାଟୁର ପହଞ୍ଚିବାର ସମ୍ଭାବ୍ୟ ସମୟ",
        "no_stop": "ପ୍ଲାଟଫର୍ମ: କୋଏମ୍ବାଟୁର ଜଙ୍କସନରେ ଅଟକିବ ନାହିଁ",
        "platform": "ପ୍ଲାଟଫର୍ମ",
        "expected_pf": "ସମ୍ଭାବ୍ୟ ପ୍ଲାଟଫର୍ମ",
        "reported_pf": "ସୂଚିତ ପ୍ଲାଟଫର୍ମ",
        "expected_check": "ସମ୍ଭାବ୍ୟ — ଷ୍ଟେସନ ଡିସପ୍ଲେ ଦେଖନ୍ତୁ",
        "unverified_check": "ଅନିଶ୍ଚିତ (ଷ୍ଟେସନ ଡିସପ୍ଲେ ଦେଖନ୍ତୁ)",
        "not_announced": "ଏପର୍ଯ୍ୟନ୍ତ ଘୋଷଣା ହୋଇନାହିଁ",
    },
}

_STALE_PLATFORM_WARNINGS: dict[str, str] = {
    "en": "The platform information I have may be outdated. Please check the station display for the latest update.",
    "ta": "தற்போதைய பிளாட்ஃபாம் தகவல் பழையதாக இருக்கலாம். தயவுசெய்து நிலையத்தின் அறிவிப்பு பலகையைப் பார்க்கவும்.",
    "hi": "प्लेटफ़ॉर्म की जानकारी पुरानी हो सकती है। कृपया नवीनतम अपडेट के लिए स्टेशन डिस्प्ले देखें।",
    "te": "ప్లాట్‌ఫారమ్ సమాచారం పాతదిగా ఉండవచ్చు. దయచేసి తాజా సమాచారం కోసం స్టేషన్ డిస్‌ప్లే చూడండి.",
    "kn": "ಪ್ಲಾಟ್‌ಫಾರ್ಮ್ ಮಾಹಿತಿ ಹಳೆಯದಾಗಿರಬಹುದು. ದಯವಿಟ್ಟು ಇತ್ತೀಚಿನ ಮಾಹಿತಿಗಾಗಿ ನಿಲ್ದಾಣದ ಡಿಸ್‌ಪ್ಲೇ ನೋಡಿ.",
    "ml": "പ്ലാറ്റ്‌ഫോം വിവരം പഴയതായിരിക്കാം. ഏറ്റവും പുതിയ വിവരത്തിനായി ദയവായി സ്റ്റേഷൻ ഡിസ്‌പ്ലേ പരിശോധിക്കുക.",
    "bn": "প্ল্যাটফর্মের তথ্য পুরানো হতে পারে। অনুগ্রহ করে সর্বশেষ তথ্যের জন্য স্টেশন ডিসপ্লে দেখুন।",
    "mr": "प्लॅटफॉर्मची माहिती जुनी असू शकते. कृपया ताज्या माहितीसाठी स्टेशन डिस्प्ले पहा.",
    "gu": "પ્લેટફોર્મની માહિતી જૂની હોઈ શકે છે. કૃપા કરીને તાજેતરના અપડેટ માટે સ્ટેશન ડિસ્પ્લે જુઓ.",
    "pa": "ਪਲੇਟਫਾਰਮ ਦੀ ਜਾਣਕਾਰੀ ਪੁਰਾਣੀ ਹੋ ਸਕਦੀ ਹੈ। ਕਿਰਪਾ ਕਰਕੇ ਤਾਜ਼ਾ ਜਾਣਕਾਰੀ ਲਈ ਸਟੇਸ਼ਨ ਡਿਸਪਲੇ ਦੇਖੋ।",
    "od": "ପ୍ଲାଟଫର୍ମ ସୂଚନା ପୁରୁଣା ହୋଇପାରେ। ଦୟାକରି ସଦ୍ୟତମ ସୂଚନା ପାଇଁ ଷ୍ଟେସନ ଡିସପ୍ଲେ ଦେଖନ୍ତୁ।",
}


@dataclass(frozen=True)
class FormattedResponse:
    """Separate display and spoken representations of the same railway facts."""

    display_response: str
    spoken_response: str
    language: str
    opening_phrase: str | None = None


def _short_lang(language_code: str | None) -> str:
    if not language_code:
        return "en"
    return language_code.strip().split("-")[0].lower() or "en"


def detect_indic_language(text: str) -> str | None:
    """Detect Indic script in text so non-English replies are never overwritten with English."""
    for ch in text or "":
        code = ord(ch)
        if 0x0B80 <= code <= 0x0BFF:
            return "ta"
        if 0x0900 <= code <= 0x097F:
            return "hi"
        if 0x0C00 <= code <= 0x0C7F:
            return "te"
        if 0x0C80 <= code <= 0x0CFF:
            return "kn"
        if 0x0D00 <= code <= 0x0D7F:
            return "ml"
        if 0x0980 <= code <= 0x09FF:
            return "bn"
        if 0x0A80 <= code <= 0x0AFF:
            return "gu"
        if 0x0A00 <= code <= 0x0A7F:
            return "pa"
        if 0x0B00 <= code <= 0x0B7F:
            return "od"
    return None


def is_english_language(language_code: str | None, text: str = "") -> bool:
    if detect_indic_language(text) is not None:
        return False
    return _short_lang(language_code) == "en"


def pronounce_train_number(train_number: str) -> str:
    """Convert a 5-digit train number into clear digit-by-digit speech."""
    digits = [d for d in str(train_number).strip() if d.isdigit()]
    if not digits:
        return str(train_number).strip()
    return " ".join(_DIGIT_WORDS[d] for d in digits)


def format_time_for_display(raw_time: str | None) -> str:
    """Format HH:MM or ISO-8601 into clean display time like '06:00 AM'."""
    if not raw_time:
        return "scheduled time"
    text = raw_time.strip()
    m = re.search(r"T(\d{2}):(\d{2})", text)
    if not m:
        m = re.match(r"^(\d{1,2}):(\d{2})", text)
    if not m:
        return text
    hour, minute = int(m.group(1)), int(m.group(2))
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return text
    suffix = "AM" if hour < 12 else "PM"
    h12 = hour % 12 or 12
    return f"{h12:02d}:{minute:02d} {suffix}"


def format_time_for_speech(raw_time: str | None) -> str:
    """Format HH:MM or ISO-8601 into natural spoken time (e.g. 'six in the morning')."""
    if not raw_time:
        return "its scheduled time"
    text = raw_time.strip()
    m = re.search(r"T(\d{2}):(\d{2})", text)
    if not m:
        m = re.match(r"^(\d{1,2}):(\d{2})", text)
    if not m:
        return text
    hour, minute = int(m.group(1)), int(m.group(2))
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return text

    h12 = hour % 12 or 12
    if hour < 12:
        period = "in the morning"
    elif hour < 17:
        period = "in the afternoon"
    elif hour < 21:
        period = "in the evening"
    else:
        period = "at night"

    if minute == 0:
        return f"{h12} {period}"
    return f"{h12}:{minute:02d} {period}"


def _looks_like_raw_json(text: str) -> bool:
    stripped = (text or "").strip()
    if not stripped:
        return False
    if (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        try:
            json.loads(stripped)
            return True
        except ValueError:
            return False
    return False


def _strip_ai_jargon(text: str) -> str:
    cleaned = (text or "").strip()
    for pattern, repl in _AI_JARGON_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if cleaned and cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned


def _clean_display_text(text: str) -> str:
    """Clean markdown, stray Unicode placeholders, and station-code brackets while keeping newlines."""
    cleaned = _strip_ai_jargon(text)
    cleaned = cleaned.replace("\u25cc", "")
    cleaned = re.sub(r"\s*\([A-Z0-9]{2,6}\)", "", cleaned)
    cleaned = re.sub(r"[*_`#>]+", "", cleaned)
    # Break inline numbered items ("... 1. Foo 2. Bar") onto separate lines
    cleaned = re.sub(r"\s+(\d+[.)]\s+)", r"\n\1", cleaned)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _extract_opening_phrase(text: str) -> str | None:
    if not text:
        return None
    first_sentence = re.split(r"[.!?।]\s*", text.strip(), maxsplit=1)[0].strip().lower()
    words = first_sentence.split()[:3]
    return " ".join(words) if words else None


def _pick_transition(candidates: tuple[str, ...], last_opening: str | None) -> str:
    if not last_opening:
        return candidates[0]
    last_low = last_opening.lower()
    for phrase in candidates:
        p_low = phrase.lower()
        if not (last_low.startswith(p_low) or p_low.startswith(last_low)):
            return phrase
    return candidates[0]


def _speakable_train_numbers_in_text(text: str) -> str:
    """Replace 5-digit train numbers in English speech text with digit-by-digit words."""
    return re.sub(
        r"\b(\d{5})\b",
        lambda m: pronounce_train_number(m.group(1)),
        text,
    )


def _format_train_options_english(
    trains: list[dict[str, Any]],
    *,
    last_opening: str | None = None,
    later_only: bool = False,
) -> tuple[str, str]:
    count = len(trains)
    if later_only:
        lead = _pick_transition(("Here is what I found.", "Alright."), last_opening)
        display_lines = ["No trains in the next 5 hours. Later scheduled trains:"]
        spoken_parts = [f"{lead} There are no trains in the next five hours, but"]
        for idx, t in enumerate(trains[:3]):
            num = str(t.get("train_number") or "").strip()
            name = (t.get("train_name") or "Train").strip()
            dep_disp = format_time_for_display(t.get("departure_time"))
            dep_spk = format_time_for_speech(t.get("departure_time"))
            display_lines.append(f"{idx + 1}. Train {num} – {name} (Departs: {dep_disp})")
            spoken_parts.append(
                f"train {pronounce_train_number(num)}, {name}, departs at {dep_spk}."
            )
        spoken_parts.append("Please check back within one hour of departure for live platform details.")
        return "\n".join(display_lines), " ".join(spoken_parts)

    if count == 1:
        t = trains[0]
        num = str(t.get("train_number") or "").strip()
        name = (t.get("train_name") or "Train").strip()
        dep_disp = format_time_for_display(t.get("departure_time"))
        arr_disp = format_time_for_display(t.get("arrival_time")) if t.get("arrival_time") else None
        dep_spk = format_time_for_speech(t.get("departure_time"))
        arr_spk = format_time_for_speech(t.get("arrival_time")) if t.get("arrival_time") else None

        display = f"Train {num} – {name}\nDeparture: {dep_disp}" + (
            f"\nArrival: {arr_disp}" if arr_disp else ""
        )
        spoken = f"The {name}, train number {pronounce_train_number(num)}, departs at {dep_spk}" + (
            f" and arrives at {arr_spk}." if arr_spk else "."
        )
        return display, spoken

    display_lines = [f"I found {count} trains:"]
    spoken_items: list[str] = []
    for idx, t in enumerate(trains[:5]):
        num = str(t.get("train_number") or "").strip()
        name = (t.get("train_name") or "Train").strip()
        dep_disp = format_time_for_display(t.get("departure_time"))
        dep_spk = format_time_for_speech(t.get("departure_time"))
        display_lines.append(f"{idx + 1}. Train {num} – {name} (Departs: {dep_disp})")
        ord_word = _ORDINAL_WORDS[idx] if idx < len(_ORDINAL_WORDS) else f"option {idx + 1}"
        spoken_items.append(f"the {ord_word} is {name} at {dep_spk}")

    display_lines.append("Which train would you like to check?")
    lead = _pick_transition(("I found", "Here are"), last_opening)
    if lead == "I found":
        intro = f"I found {count} trains."
    else:
        intro = f"Here are {count} available trains."

    spoken = f"{intro} " + ", ".join(spoken_items) + ". Which one would you like to know more about?"
    return "\n".join(display_lines), spoken


def _format_live_status_english(live: dict[str, Any], *, lang: str = "en") -> tuple[str, str]:
    lbl = _DISPLAY_LABELS.get(lang, _DISPLAY_LABELS["en"])
    num = str(live.get("train_number") or "").strip()
    name = (live.get("localized_train_name") or live.get("train_name") or f"{lbl['train']} {num}").strip()
    loc_state = live.get("train_location_state")
    delay = live.get("delay_minutes")
    curr_name = (
        live.get("localized_current_station_name")
        or live.get("current_station_name")
        or live.get("current_station_code")
    )
    eta_disp = format_time_for_display(live.get("kiosk_eta") or live.get("kiosk_etd"))
    eta_spk = format_time_for_speech(live.get("kiosk_eta") or live.get("kiosk_etd"))
    platform = live.get("platform_number")
    p_cls = live.get("platform_classification")
    is_fresh = bool(live.get("is_platform_fresh"))
    conflict = bool(live.get("conflict_detected"))

    display_parts = [f"{lbl['train']} {num} – {name}"]
    spoken_parts = [f"{name}, train number {pronounce_train_number(num)},"]

    if live.get("is_cancelled") or loc_state == "CANCELLED":
        display_parts.append(f"{lbl['status']}: {lbl['cancelled']}")
        spoken_parts.append("has been cancelled today. Please check with the enquiry counter for alternatives.")
        return "\n".join(display_parts), " ".join(spoken_parts)

    if delay is not None and int(delay) > 0:
        display_parts.append(f"{lbl['status']}: {lbl['late'].format(m=int(delay))}")
        spoken_parts.append(f"is currently running about {int(delay)} minutes late.")
    else:
        display_parts.append(f"{lbl['status']}: {lbl['on_time']}")
        spoken_parts.append("is running on time.")

    if loc_state == "AT_STATION":
        display_parts.append(lbl["at_station"])
        spoken_parts.append("It is currently at Coimbatore Junction.")
    elif loc_state == "DEPARTED_STATION":
        loc_note = f" ({curr_name})" if curr_name else ""
        display_parts.append(f"{lbl['departed']}{loc_note}")
        spoken_parts.append("It has already departed from Coimbatore Junction.")
    else:
        if curr_name:
            display_parts.append(f"{lbl['curr_loc']}: {curr_name}")
            spoken_parts.append(f"It is currently near {curr_name}.")
        if live.get("kiosk_eta") or live.get("kiosk_etd"):
            display_parts.append(f"{lbl['expected_at']}: {eta_disp}")
            spoken_parts.append(f"It is expected to reach Coimbatore at {eta_spk}.")

    # Strict 30-second platform freshness rule
    if loc_state != "DEPARTED_STATION":
        if not live.get("train_stops_at_kiosk", True) or p_cls == "NOT_STOPPING":
            display_parts.append(lbl["no_stop"])
            spoken_parts.append("This train does not stop at Coimbatore Junction.")
        elif conflict or p_cls == "STALE" or not is_fresh:
            if platform and not conflict:
                display_parts.append(f"{lbl['platform']}: {platform} ({lbl['expected_check']})")
            else:
                display_parts.append(f"{lbl['platform']}: {lbl['unverified_check']}")
            spoken_parts.append(
                "The platform information I have may be outdated. Please check the station display for the latest update."
            )
        elif platform:
            label = lbl["reported_pf"] if p_cls == "REPORTED" else lbl["expected_pf"]
            display_parts.append(f"{label}: {platform}")
            spoken_parts.append(
                f"It is expected on platform {platform}."
                if p_cls != "REPORTED"
                else f"It is reported on platform {platform}."
            )
        else:
            display_parts.append(f"{lbl['platform']}: {lbl['not_announced']}")
            spoken_parts.append("The platform has not been announced yet. Please check the station display.")

    return "\n".join(display_parts), " ".join(spoken_parts)


def _format_station_options(
    stations: list[dict[str, Any]],
    *,
    lang: str,
    raw_intro: str = "",
) -> tuple[str, str]:
    names: list[str] = []
    display_lines: list[str] = []
    for idx, st in enumerate(stations[:5]):
        name = (
            st.get("localized_name")
            or st.get("display_name")
            or st.get("station_name")
            or st.get("station_code")
            or "Station"
        ).strip()
        code = (st.get("station_code") or "").strip()
        names.append(name)
        code_part = f" ({code})" if code else ""
        display_lines.append(f"{idx + 1}. {name}{code_part}")

    joined_names = ", ".join(names)
    native_station_prompts: dict[str, tuple[str, str]] = {
        "ta": (
            "பல ரயில் நிலையங்கள் உள்ளன. நீங்கள் எந்த நிலையத்திற்கு செல்ல வேண்டும்?",
            f"பல ரயில் நிலையங்கள் உள்ளன: {joined_names}. இதில் எந்த நிலையத்திற்கு செல்ல வேண்டும்?",
        ),
        "hi": (
            "कई स्टेशन मिले हैं। आप किस स्टेशन जाना चाहते हैं?",
            f"कई स्टेशन मिले हैं: {joined_names}. आप किस स्टेशन जाना चाहते हैं?",
        ),
        "te": (
            "అనేక స్టేషన్లు కనిపించాయి. మీరు ఏ స్టేషన్‌కు వెళ్లాలనుకుంటున్నారు?",
            f"అనేక స్టేషన్లు కనిపించాయి: {joined_names}. మీరు ఏ స్టేషన్‌కు వెళ్లాలనుకుంటున్నారు?",
        ),
        "kn": (
            "ಹಲವು ನಿಲ್ದಾಣಗಳು ಕಂಡುಬಂದಿವೆ. ನೀವು ಯಾವ ನಿಲ್ದಾಣಕ್ಕೆ ಹೋಗಲು ಬಯಸುತ್ತೀರಿ?",
            f"ಹಲವು ನಿಲ್ದಾಣಗಳು ಕಂಡುಬಂದಿವೆ: {joined_names}. ನೀವು ಯಾವ ನಿಲ್ದಾಣಕ್ಕೆ ಹೋಗಲು ಬಯಸುತ್ತೀರಿ?",
        ),
        "ml": (
            "ഒന്നിലധികം സ്റ്റേഷനുകൾ കണ്ടെത്തി. ഏത് സ്റ്റേഷനിലേക്കാണ് പോകേണ്ടത്?",
            f"ഒന്നിലധികം സ്റ്റേഷനുകൾ കണ്ടെത്തി: {joined_names}. ഏത് സ്റ്റേഷനിലേക്കാണ് പോകേണ്ടത്?",
        ),
        "bn": (
            "একাধিক স্টেশন পাওয়া গেছে। আপনি কোন স্টেশনে যেতে চান?",
            f"একাধিক স্টেশন পাওয়া গেছে: {joined_names}. আপনি কোন স্টেশনে যেতে চান?",
        ),
        "mr": (
            "अनेक स्थानके आढळली आहेत. तुम्हाला कोणत्या स्थानकावर जायचे आहे?",
            f"अनेक स्थानके आढळली आहेत: {joined_names}. तुम्हाला कोणत्या स्थानकावर जायचे आहे?",
        ),
        "gu": (
            "ઘણા સ્ટેશનો મળ્યા છે. તમે કયા સ્ટેશન જવા માંગો છો?",
            f"ઘણા સ્ટેશનો મળ્યા છે: {joined_names}. તમે કયા સ્ટેશન જવા માંગો છો?",
        ),
        "pa": (
            "ਕਈ ਸਟੇਸ਼ਨ ਮਿਲੇ ਹਨ। ਤੁਸੀਂ ਕਿਸ ਸਟੇਸ਼ਨ ਜਾਣਾ ਚਾਹੁੰਦੇ ਹੋ?",
            f"ਕਈ ਸਟੇਸ਼ਨ ਮਿਲੇ ਹਨ: {joined_names}. ਤੁਸੀਂ ਕਿਸ ਸਟੇਸ਼ਨ ਜਾਣਾ ਚਾਹੁੰਦੇ ਹੋ?",
        ),
        "od": (
            "ଏକାଧିକ ଷ୍ଟେସନ ମିଳିଛି। ଆପଣ କେଉଁ ଷ୍ଟେସନକୁ ଯିବାକୁ ଚାହୁଁଛନ୍ତି?",
            f"ଏକାଧିକ ଷ୍ଟେସନ ମିଳିଛି: {joined_names}. ଆପଣ କେଉଁ ଷ୍ଟେସନକୁ ଯିବାକୁ ଚାହୁଁଛନ୍ତି?",
        ),
    }
    if lang in native_station_prompts:
        header, spoken = native_station_prompts[lang]
    elif lang != "en" and raw_intro:
        first_line = re.split(r"[.!?।]\s*", raw_intro.strip(), maxsplit=1)[0].strip()
        header = first_line or "Multiple stations found:"
        spoken = f"{header}: {joined_names}."
    else:
        header = "Multiple stations found. Which one do you mean?"
        spoken = f"I found multiple stations: {joined_names}. Which station would you like?"

    return f"{header}\n" + "\n".join(display_lines), spoken


def _build_structured_display(
    structured_data: dict[str, Any] | None, *, lang: str = "en"
) -> str | None:
    """Build a localized structured display summary from verified railway data."""
    if not structured_data:
        return None
    data_type = structured_data.get("type")
    lbl = _DISPLAY_LABELS.get(lang, _DISPLAY_LABELS["en"])

    if data_type == "station_options" and structured_data.get("stations"):
        display, _ = _format_station_options(structured_data["stations"], lang=lang)
        return display

    if data_type in ("train_options", "later_trains") and structured_data.get("trains"):
        lines = []
        for idx, t in enumerate(structured_data["trains"][:5]):
            num = str(t.get("train_number") or "").strip()
            name = (t.get("localized_train_name") or t.get("train_name") or lbl["train"]).strip()
            dep_disp = format_time_for_display(t.get("departure_time"))
            lines.append(f"{idx + 1}. {lbl['train']} {num} – {name} ({dep_disp})")
        return "\n".join(lines)

    if data_type == "live_status" and structured_data.get("live_status"):
        display, _ = _format_live_status_english(structured_data["live_status"], lang=lang)
        return display

    if data_type == "station_board" and structured_data.get("trains"):
        board_titles = {
            "en": "Station Board",
            "ta": "நிலைய அட்டவணை",
            "hi": "स्टेशन बोर्ड",
            "te": "స్టేషన్ బోర్డ్",
            "kn": "ನಿಲ್ದಾಣದ ಬೋರ್ಡ್",
            "ml": "സ്റ്റേഷൻ ബോർഡ്",
            "bn": "স্টেশন বোর্ড",
            "mr": "स्टेशन बोर्ड",
            "gu": "સ્ટેશન બોર્ડ",
            "pa": "ਸਟੇਸ਼ਨ ਬੋਰਡ",
            "od": "ଷ୍ଟେସନ ବୋର୍ଡ",
        }
        title = board_titles.get(lang, "Station Board")
        lines = [f"{title} ({structured_data.get('station_code') or 'CBE'}):"]
        for idx, t in enumerate(structured_data["trains"][:6]):
            num = str(t.get("train_number") or "").strip()
            name = (t.get("localized_train_name") or t.get("train_name") or lbl["train"]).strip()
            dep = format_time_for_display(t.get("estimated_time") or t.get("scheduled_time"))
            pf = t.get("platform_number") or lbl["not_announced"]
            lines.append(f"{idx + 1}. {lbl['train']} {num} – {name} · {dep} · {lbl['platform']}: {pf}")
        return "\n".join(lines)

    return None


def format_conversational_response(
    *,
    raw_text: str,
    structured_data: dict[str, Any] | None = None,
    language_code: str | None = None,
    last_opening_phrase: str | None = None,
) -> FormattedResponse:
    """Transform Nemotron output + verified railway data into separate display and spoken responses."""
    cleaned_raw = _strip_ai_jargon(raw_text)
    detected_indic = detect_indic_language(cleaned_raw)
    lang = detected_indic or _short_lang(language_code)
    use_english = is_english_language(language_code, cleaned_raw)
    data_type = (structured_data or {}).get("type")
    raw_is_json = _looks_like_raw_json(raw_text)

    # 1. Deterministic station_options formatting across ALL languages (prevents broken transliterations)
    if data_type == "station_options" and (structured_data or {}).get("stations"):
        display, spoken = _format_station_options(
            structured_data["stations"], lang=lang, raw_intro=_clean_display_text(cleaned_raw)
        )
        return FormattedResponse(
            display_response=display,
            spoken_response=clean_text_for_speech(spoken, max_chars=500),
            language=lang,
            opening_phrase=_extract_opening_phrase(spoken),
        )

    # 2. Deterministic English formatting when authoritative railway data is present
    if use_english and structured_data:
        if data_type == "train_options" and structured_data.get("trains"):
            display, spoken = _format_train_options_english(
                structured_data["trains"], last_opening=last_opening_phrase, later_only=False
            )
            return FormattedResponse(
                display_response=display,
                spoken_response=clean_text_for_speech(spoken, max_chars=500),
                language=lang,
                opening_phrase=_extract_opening_phrase(spoken),
            )

        if data_type == "later_trains" and structured_data.get("trains"):
            display, spoken = _format_train_options_english(
                structured_data["trains"], last_opening=last_opening_phrase, later_only=True
            )
            return FormattedResponse(
                display_response=display,
                spoken_response=clean_text_for_speech(spoken, max_chars=500),
                language=lang,
                opening_phrase=_extract_opening_phrase(spoken),
            )

        if data_type == "no_trains":
            msg = (
                "No direct trains are available on this route for that date. "
                "Please check the enquiry counter or ask about another destination."
            )
            return FormattedResponse(
                display_response=msg,
                spoken_response=msg,
                language=lang,
                opening_phrase=_extract_opening_phrase(msg),
            )

        if data_type == "live_status" and structured_data.get("live_status"):
            display, spoken = _format_live_status_english(structured_data["live_status"])
            return FormattedResponse(
                display_response=display,
                spoken_response=clean_text_for_speech(spoken, max_chars=500),
                language=lang,
                opening_phrase=_extract_opening_phrase(spoken),
            )

    # 2. Fallback if Nemotron accidentally emitted raw JSON without structured handler
    if raw_is_json:
        fallback = (
            "I couldn't verify that railway detail just now. "
            "Could you please repeat your destination or train number?"
        )
        return FormattedResponse(
            display_response=fallback,
            spoken_response=fallback,
            language=lang,
            opening_phrase=_extract_opening_phrase(fallback),
        )

    # 3. Conversational cleanup for greetings, follow-ups, and non-English responses (ta, hi, te, etc.)
    cleaned_display = _clean_display_text(cleaned_raw) or "I couldn't verify that just now. Please try again."
    pre_speech = (
        _speakable_train_numbers_in_text(cleaned_display)
        if use_english
        else cleaned_display
    )
    spoken_text = clean_text_for_speech(pre_speech, max_chars=500)

    structured_block = _build_structured_display(structured_data, lang=lang)
    if structured_block and not use_english:
        display_text = f"{cleaned_display}\n\n{structured_block}"
    else:
        display_text = structured_block or cleaned_display

    # Enforce 30s stale platform safety across ALL languages
    if data_type == "live_status":
        live = (structured_data or {}).get("live_status") or {}
        if live.get("platform_classification") == "STALE" or live.get("conflict_detected"):
            warning = _STALE_PLATFORM_WARNINGS.get(lang, _STALE_PLATFORM_WARNINGS["en"])
            if use_english and "display" not in spoken_text.lower():
                spoken_text = clean_text_for_speech(f"{spoken_text} {warning}", max_chars=500)
            elif not use_english and warning not in spoken_text:
                spoken_text = clean_text_for_speech(f"{spoken_text} {warning}", max_chars=500)
                if warning not in display_text:
                    display_text = f"{display_text}\n{warning}"

    return FormattedResponse(
        display_response=display_text,
        spoken_response=spoken_text,
        language=lang,
        opening_phrase=_extract_opening_phrase(spoken_text),
    )
