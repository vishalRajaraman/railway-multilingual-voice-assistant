"""Tests for conversational_response_formatter covering all 17 required scenarios."""

from __future__ import annotations

from orchestration.conversational_response_formatter import (
    format_conversational_response,
    format_time_for_display,
    format_time_for_speech,
    pronounce_train_number,
)


def test_1_simple_greeting():
    res = format_conversational_response(
        raw_text="Certainly! Hello, how can I help you at Coimbatore Junction today?",
        language_code="en-IN",
    )
    assert "certainly" not in res.spoken_response.lower()
    assert "Hello" in res.spoken_response


def test_2_single_train_search_result():
    res = format_conversational_response(
        raw_text="ignored",
        structured_data={
            "type": "train_options",
            "trains": [
                {
                    "train_number": "12636",
                    "train_name": "Vaigai Express",
                    "departure_time": "06:00",
                    "arrival_time": "11:30",
                }
            ],
        },
        language_code="en-IN",
    )
    assert "Train 12636" in res.display_response
    assert "06:00 AM" in res.display_response
    assert "one two six three six" in res.spoken_response
    assert "6 in the morning" in res.spoken_response


def test_3_multiple_train_options():
    res = format_conversational_response(
        raw_text="ignored",
        structured_data={
            "type": "train_options",
            "trains": [
                {"train_number": "12636", "train_name": "Vaigai Express", "departure_time": "06:00"},
                {"train_number": "22668", "train_name": "Nagercoil Express", "departure_time": "09:30"},
                {"train_number": "16765", "train_name": "Tuticorin Express", "departure_time": "14:00"},
            ],
        },
        language_code="en-IN",
    )
    assert "I found 3 trains:" in res.display_response
    assert "Which one would you like to know more about?" in res.spoken_response
    assert "6 in the morning" in res.spoken_response
    assert "9:30 in the morning" in res.spoken_response
    assert "2 in the afternoon" in res.spoken_response


def test_4_and_5_train_number_and_time_pronunciation():
    assert pronounce_train_number("12636") == "one two six three six"
    assert format_time_for_display("06:00") == "06:00 AM"
    assert format_time_for_speech("06:00") == "6 in the morning"
    assert format_time_for_speech("14:30") == "2:30 in the afternoon"
    assert format_time_for_speech("19:45") == "7:45 in the evening"


def test_6_and_7_live_delay_and_fresh_platform():
    res = format_conversational_response(
        raw_text="ignored",
        structured_data={
            "type": "live_status",
            "live_status": {
                "train_number": "12678",
                "train_name": "Ernakulam Intercity",
                "train_location_state": "EN_ROUTE_TO_STATION",
                "delay_minutes": 20,
                "current_station_name": "Podanur Junction",
                "kiosk_eta": "2026-11-29T16:40:00+05:30",
                "platform_number": "2",
                "platform_classification": "EXPECTED",
                "is_platform_fresh": True,
                "train_stops_at_kiosk": True,
                "conflict_detected": False,
            },
        },
        language_code="en-IN",
    )
    assert "Expected platform: 2" in res.display_response
    assert "20 minutes late" in res.spoken_response
    assert "Podanur Junction" in res.spoken_response
    assert "expected on platform 2" in res.spoken_response


def test_8_stale_platform_never_confirmed():
    res = format_conversational_response(
        raw_text="ignored",
        structured_data={
            "type": "live_status",
            "live_status": {
                "train_number": "12678",
                "train_name": "Ernakulam Intercity",
                "train_location_state": "EN_ROUTE_TO_STATION",
                "delay_minutes": 0,
                "platform_number": "2",
                "platform_classification": "STALE",
                "is_platform_fresh": False,
                "train_stops_at_kiosk": True,
                "conflict_detected": False,
            },
        },
        language_code="en-IN",
    )
    assert "2 (expected — check station display)" in res.display_response
    assert "may be outdated" in res.spoken_response
    assert "platform 2" not in res.spoken_response.lower()


def test_9_missing_railway_information():
    res = format_conversational_response(
        raw_text="ignored",
        structured_data={"type": "no_trains", "trains": []},
        language_code="en-IN",
    )
    assert "No direct trains are available" in res.spoken_response


def test_10_contextual_followup():
    res = format_conversational_response(
        raw_text="That's the Vaigai Express. Would you like me to check whether it's running on time?",
        language_code="en-IN",
    )
    assert "Vaigai Express" in res.spoken_response


def test_11_tamil_response_preserves_language():
    res = format_conversational_response(
        raw_text="**KSR பெங்களூரு (SBC)** ரயில் மாலை 7:30 மணிக்கு புறப்படுகிறது.",
        language_code="ta-IN",
    )
    assert res.language == "ta"
    assert "**" not in res.spoken_response
    assert "(SBC)" not in res.spoken_response
    assert "ரயில்" in res.spoken_response


def test_12_hindi_response_preserves_language():
    res = format_conversational_response(
        raw_text="**वैगई एक्सप्रेस (CBE)** शाम 6:30 बजे रवाना होगी।",
        language_code="hi-IN",
    )
    assert res.language == "hi"
    assert "**" not in res.spoken_response
    assert "(CBE)" not in res.spoken_response
    assert "रवाना होगी" in res.spoken_response


def test_13_english_strips_ai_jargon():
    res = format_conversational_response(
        raw_text="According to the API response, the database shows train 12636 is on time.",
        language_code="en-IN",
    )
    assert "api" not in res.spoken_response.lower()
    assert "database" not in res.spoken_response.lower()
    assert "one two six three six" in res.spoken_response


def test_14_long_nemotron_response_trimmed_cleanly():
    long_text = ("Train 12636 departs at 6:00 AM from Coimbatore Junction. " * 20).strip()
    res = format_conversational_response(raw_text=long_text, language_code="en-IN")
    assert len(res.spoken_response) <= 500
    assert res.spoken_response.endswith(".")


def test_15_raw_json_intercepted():
    res = format_conversational_response(
        raw_text='{"train_number": "12636", "platform": "2"}',
        language_code="en-IN",
    )
    assert "{" not in res.spoken_response
    assert "{" not in res.display_response


def test_16_mcp_error_handled_gracefully():
    res = format_conversational_response(
        raw_text="I couldn't verify that just now. Please check the station display.",
        structured_data={"type": "error", "code": "MCP_UNAVAILABLE"},
        language_code="en-IN",
    )
    assert "MCP_UNAVAILABLE" not in res.spoken_response
    assert "station display" in res.spoken_response


def test_17_repeated_conversational_phrases_avoided():
    trains = [
        {"train_number": "12636", "train_name": "Vaigai Express", "departure_time": "06:00"},
        {"train_number": "22668", "train_name": "Nagercoil Express", "departure_time": "09:30"},
    ]
    first = format_conversational_response(
        raw_text="",
        structured_data={"type": "train_options", "trains": trains},
        language_code="en-IN",
        last_opening_phrase=None,
    )
    second = format_conversational_response(
        raw_text="",
        structured_data={"type": "train_options", "trains": trains},
        language_code="en-IN",
        last_opening_phrase=first.opening_phrase,
    )
    assert first.opening_phrase != second.opening_phrase


def test_18_tamil_reply_not_overwritten_even_when_language_code_is_none_or_en():
    res = format_conversational_response(
        raw_text="கோயம்புத்தூரிலிருந்து மதுரைக்கு இரண்டு ரயில்கள் உள்ளன.",
        structured_data={
            "type": "train_options",
            "trains": [
                {"train_number": "22668", "train_name": "Nagercoil Express", "departure_time": "19:30"}
            ],
        },
        language_code=None,
    )
    assert res.language == "ta"
    assert "ரயில்கள் உள்ளன" in res.display_response
    assert "1. ரயில் 22668 – Nagercoil Express (07:30 PM)" in res.display_response
    assert "ரயில்கள் உள்ளன" in res.spoken_response


def test_19_station_options_structured_in_tamil_without_broken_transliteration():
    res = format_conversational_response(
        raw_text="பங்களூரில் பல ஸ்டேஷன்கள் உள்ளன 1. யேச்வந்த்பூர் ஜ◌ுங்ஷன் தெரியவendum?",
        structured_data={
            "type": "station_options",
            "stations": [
                {"station_code": "SBC", "station_name": "KSR BENGALURU"},
                {"station_code": "YPR", "station_name": "YESVANTPUR JN"},
            ],
        },
        language_code="ta-IN",
    )
    assert "\n1. KSR BENGALURU (SBC)" in res.display_response
    assert "\n2. YESVANTPUR JN (YPR)" in res.display_response
    assert "\u25cc" not in res.spoken_response
    assert "endum" not in res.spoken_response
    assert "KSR BENGALURU" in res.spoken_response


def test_20_localized_stale_platform_warnings_all_languages():
    samples = [
        ("ta-IN", "பிளாட்ஃபாம் 2 உள்ளது.", "நிலையத்தின் அறிவிப்பு பலகையைப்"),
        ("hi-IN", "प्लेटफ़ॉर्म 2 दिखाया गया है।", "स्टेशन डिस्प्ले"),
        ("te-IN", "ప్లాట్‌ఫారమ్ 2 చూపిస్తోంది.", "స్టేషన్ డిస్‌ప్లే"),
        ("kn-IN", "ಪ್ಲಾಟ್‌ಫಾರ್ಮ್ 2 ತೋರಿಸುತ್ತಿದೆ.", "ನಿಲ್ದಾಣದ"),
        ("ml-IN", "പ്ലാറ്റ്‌ഫോം 2 കാണിക്കുന്നു.", "സ്റ്റേഷൻ ഡിസ്‌പ്ലേ"),
        ("bn-IN", "প্ল্যাটফর্ম ২ দেখাচ্ছে।", "স্টেশন ডিসপ্লে"),
        ("mr-IN", "प्लॅटफॉर्म २ दाखवत आहे.", "स्टेशन डिस्प्ले"),
        ("gu-IN", "પ્લેટફોર્મ 2 બતાવે છે.", "સ્ટેશન ડિસ્પ્લે"),
        ("pa-IN", "ਪਲੇਟਫਾਰਮ 2 ਦਿਖਾ ਰਿਹਾ ਹੈ।", "ਸਟੇਸ਼ਨ ਡਿਸਪਲੇ"),
        ("od-IN", "ପ୍ଲାଟଫର୍ମ ୨ ଦେଖାଉଛି।", "ଷ୍ଟେସନ ଡିସପ୍ଲେ"),
    ]
    for lang_code, raw_txt, expected_substr in samples:
        res = format_conversational_response(
            raw_text=raw_txt,
            structured_data={
                "type": "live_status",
                "live_status": {
                    "train_number": "22668",
                    "platform_classification": "STALE",
                    "is_platform_fresh": False,
                    "conflict_detected": False,
                },
            },
            language_code=lang_code,
        )
        assert expected_substr in res.spoken_response
        assert expected_substr in res.display_response
