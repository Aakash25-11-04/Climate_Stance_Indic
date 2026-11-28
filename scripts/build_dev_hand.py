#!/usr/bin/env python
"""Hand-written VALIDATION set (data/validation/dev_handcrafted.csv), used to choose between models.

It is separate from the gold set (data/gold/, test-only) and from any training data, and it is checked for
near-duplicates against gold, the challenge suite and the user test files. Categories follow the error
analysis: quoted denial, negated denial, implicit concern, sarcasm, conspiracy, natural-cycle claims,
undecided, information-seeking, event news, weather, different target, off-topic.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# (text, language, label, category)
ROWS = [
    # ---------------- Hindi, native script
    ("धरती का तापमान हर साल बढ़ रहा है, इसे रोकना हमारी ज़िम्मेदारी है।", "hi", "Favour", "explicit"),
    ("जो लोग कहते हैं कि ग्लोबल वार्मिंग अफ़वाह है, उन्हें एक बार हिमालय के गाँवों में जाकर देखना चाहिए।", "hi", "Favour", "quoted_denial"),
    ("यह मानना गलत है कि मौसम का बदलना कोई बड़ी बात नहीं है।", "hi", "Favour", "negated_denial"),
    ("हमारे कुएँ हर गर्मी में पहले से जल्दी सूख जाते हैं, पता नहीं आगे क्या होगा।", "hi", "Favour", "implicit"),
    ("जलवायु संकट को मज़ाक समझने की गलती मत करो।", "hi", "Favour", "negated_denial"),
    ("कुछ लोग अब भी इसे विदेशी साज़िश बताते हैं, जबकि हमारे खेत बर्बाद हो रहे हैं।", "hi", "Favour", "quoted_denial"),
    ("अगले बीस साल में कार्बन कम नहीं हुआ तो मुंबई के कई हिस्से डूब सकते हैं।", "hi", "Favour", "explicit"),
    ("इस बार मानसून ढंग से आया ही नहीं, किसान परेशान हैं, ये बदलाव साफ़ दिख रहा है।", "hi", "Favour", "implicit"),
    ("गर्मी में बिजली की कटौती और पानी की किल्लत, ये सब बदलते मौसम का नतीजा है।", "hi", "Favour", "implicit"),
    ("ग्लेशियर पिघलने की खबरें डराती हैं, सरकार को अभी कदम उठाना चाहिए।", "hi", "Favour", "explicit"),
    ("हाँ हाँ, सब ठीक है, बस हर साल बाढ़ थोड़ी ज़्यादा आ जाती है 🙄", "hi", "Favour", "sarcasm"),
    ("बिजली बचाओ, गाड़ी कम चलाओ, आने वाली पीढ़ी के लिए ये ज़रूरी है 🌏", "hi", "Favour", "explicit"),
    ("ये सब ग्लोबल वार्मिंग का शोर बेवजह है, धरती अपने हिसाब से ठीक है।", "hi", "Against", "explicit"),
    ("वाह, जनवरी में ठिठुरन और फिर भी कहते हैं धरती गरम हो रही है 😂", "hi", "Against", "sarcasm"),
    ("इन जलवायु वालों को बस चंदा चाहिए, असली मुद्दा कुछ और है।", "hi", "Against", "conspiracy"),
    ("मौसम सदियों से बदलता आया है, इसमें इंसानों का कोई हाथ नहीं।", "hi", "Against", "natural_cycle"),
    ("मुझे नहीं लगता कि ग्लोबल वार्मिंग जैसी कोई चीज़ सच में है।", "hi", "Against", "negation"),
    ("बड़े देश खुद धुआँ उड़ाते हैं और हमें जलवायु का पाठ पढ़ाते हैं, सब नाटक है।", "hi", "Against", "conspiracy"),
    ("जलवायु परिवर्तन का हौआ खड़ा करके लोगों को डराया जा रहा है।", "hi", "Against", "explicit"),
    ("हमारे दादा के ज़माने में भी ऐसी गर्मी पड़ती थी, कुछ नया नहीं है।", "hi", "Against", "natural_cycle"),
    ("ये वैज्ञानिक भी पैसे के लिए कुछ भी बोल देते हैं।", "hi", "Against", "conspiracy"),
    ("कल दिल्ली में अधिकतम तापमान 34 डिग्री रहने का अनुमान है।", "hi", "None", "weather"),
    ("जलवायु परिवर्तन पर कोई अच्छी किताब बताइए?", "hi", "None", "question"),
    ("पर्यावरण मंत्री आज पटना में एक बैठक को संबोधित करेंगे।", "hi", "None", "event_news"),
    ("पता नहीं कौन सही है, दोनों तरफ़ के लोग अपनी-अपनी बात कह रहे हैं।", "hi", "None", "undecided"),
    ("भाई ये वीडियो किस कैमरे से बनाया है?", "hi", "None", "offtopic"),
    ("नई मेट्रो लाइन अगले महीने शुरू होगी।", "hi", "None", "offtopic"),
    ("कल स्कूल में पर्यावरण दिवस पर निबंध प्रतियोगिता है।", "hi", "None", "event_news"),
    ("क्या कोई बता सकता है कि कार्बन क्रेडिट क्या होता है?", "hi", "None", "question"),
    ("सौर ऊर्जा सस्ती है लेकिन बैटरी बहुत महंगी है।", "hi", "None", "different_target"),
    ("सरकार की नई पेट्रोल नीति बिल्कुल बेकार है।", "hi", "None", "different_target"),
    # ---------------- Hindi, Romanized
    ("log bolte hai ye sab natak hai, par hamare shehar me 47 degree pahunch gaya, ab to maano", "hi", "Favour", "quoted_denial"),
    ("climate change ko halka lena sabse badi galti hogi", "hi", "Favour", "negated_denial"),
    ("ped kat rahe hai, nadiyan sookh rahi hai, bachchon ke liye kya chhodenge hum?", "hi", "Favour", "implicit"),
    ("ye kehna bilkul galat hai ki global warming sirf kahani hai", "hi", "Favour", "negated_denial"),
    ("mausam bilkul pagal ho gaya hai, ye natural nahi lagta, kuch karna padega", "hi", "Favour", "implicit"),
    ("jo log isko fake bolte hai unke ghar me ek din bina pankhe reh ke dekho", "hi", "Favour", "quoted_denial"),
    ("global warming ek business hai bhai, solar panel bechne ka", "hi", "Against", "conspiracy"),
    ("itni thand pad rahi hai aur news wale garmi garmi chilla rahe hai lol", "hi", "Against", "sarcasm"),
    ("climate ka darr dikha ke tax badhate hai bas", "hi", "Against", "conspiracy"),
    ("sab media ka hype hai, kuch nahi hone wala", "hi", "Against", "explicit"),
    ("pehle ice age aayi thi tab kaun sa factory tha? natural cycle hai", "hi", "Against", "natural_cycle"),
    ("kal barish hogi kya? kisi ko pata hai", "hi", "None", "weather"),
    ("climate change par mera project kal submit karna hai, help karo", "hi", "None", "question"),
    ("abhi tak decide nahi kar paya ki ye sach hai ya nahi", "hi", "None", "undecided"),
    ("aaj office me climate pe presentation thi, theek thi", "hi", "None", "event_news"),
    ("koi batao electric scooter lena chahiye ya nahi", "hi", "None", "offtopic"),
    ("ye nayi parking policy bekar hai", "hi", "None", "different_target"),
    # ---------------- Hindi-English code-mixed
    ("Seriously guys, heatwave har saal worse ho rahi hai, ye koi coincidence nahi hai", "hi", "Favour", "implicit"),
    ("Deniers ki baat sunke hasi aati hai, data clearly dikha raha hai warming ho rahi hai", "hi", "Favour", "quoted_denial"),
    ("Climate crisis ek overrated topic hai, real problems pe focus karo", "hi", "Against", "explicit"),
    ("Yeh sab activists ka propaganda hai, kuch real nahi", "hi", "Against", "conspiracy"),
    ("Climate summit ka live stream kahan dekh sakte hai?", "hi", "None", "question"),
    ("Mera AC kharab ho gaya, koi achha mechanic batao Noida me", "hi", "None", "offtopic"),
    # ---------------- Bengali, native script
    ("পৃথিবীর তাপমাত্রা বাড়ছে, এখনই সবাইকে সচেতন হতে হবে।", "bn", "Favour", "explicit"),
    ("যারা বলে জলবায়ু পরিবর্তন মিথ্যা, তারা একবার সুন্দরবনে গিয়ে দেখুক।", "bn", "Favour", "quoted_denial"),
    ("এটা ভাবা ভুল যে বিশ্ব উষ্ণায়ন নিয়ে চিন্তার কিছু নেই।", "bn", "Favour", "negated_denial"),
    ("আমাদের পুকুরের পানি এখন আগের চেয়ে অনেক তাড়াতাড়ি শুকিয়ে যায়।", "bn", "Favour", "implicit"),
    ("লবণাক্ত পানির জন্য উপকূলের মানুষ ঘর ছেড়ে শহরে চলে আসছে, এটা ভয়ংকর।", "bn", "Favour", "implicit"),
    ("জলবায়ু সংকটকে হালকাভাবে দেখা মানে ভবিষ্যৎ প্রজন্মের সাথে অন্যায় করা।", "bn", "Favour", "negated_denial"),
    ("কিছু মানুষ এখনও একে গুজব বলে, অথচ প্রতি বছর ঘূর্ণিঝড় বাড়ছে।", "bn", "Favour", "quoted_denial"),
    ("কার্বন নিঃসরণ না কমালে ঢাকার অনেক এলাকা পানির নিচে চলে যাবে।", "bn", "Favour", "explicit"),
    ("গরমে ধান নষ্ট হচ্ছে, কৃষকরা দিশেহারা, আবহাওয়া আর আগের মতো নেই।", "bn", "Favour", "implicit"),
    ("হিমবাহ গলার খবর শুনে ভয় লাগে, সরকারকে এখনই ব্যবস্থা নিতে হবে।", "bn", "Favour", "explicit"),
    ("হ্যাঁ হ্যাঁ, সব ঠিক আছে, শুধু প্রতি বছর বন্যাটা একটু বেশি হয় 🙄", "bn", "Favour", "sarcasm"),
    ("বিদ্যুৎ বাঁচান, গাড়ি কম চালান, পরের প্রজন্মের জন্য এটা জরুরি 🌏", "bn", "Favour", "explicit"),
    ("বিশ্ব উষ্ণায়নের কথা সব বানানো, আবহাওয়া আগের মতোই আছে।", "bn", "Against", "explicit"),
    ("বাহ, পৌষ মাসে এত শীত, তবুও নাকি পৃথিবী গরম হচ্ছে 😂", "bn", "Against", "sarcasm"),
    ("এসব জলবায়ু প্রকল্প শুধু টাকা আত্মসাতের ধান্দা।", "bn", "Against", "conspiracy"),
    ("প্রকৃতি নিজের নিয়মে চলে, মানুষের কারণে কিছু বদলায় না।", "bn", "Against", "natural_cycle"),
    ("আমার মনে হয় না বিশ্ব উষ্ণায়ন বলে সত্যিই কিছু আছে।", "bn", "Against", "negation"),
    ("উন্নত দেশগুলো নিজেরা দূষণ করে আর গরিব দেশকে জ্ঞান দেয়, পুরোটাই নাটক।", "bn", "Against", "conspiracy"),
    ("জলবায়ু পরিবর্তনের জুজু দেখিয়ে মানুষকে ভয় দেখানো হচ্ছে।", "bn", "Against", "explicit"),
    ("আমাদের দাদার আমলেও এমন গরম পড়ত, নতুন কিছু না।", "bn", "Against", "natural_cycle"),
    ("এই বিজ্ঞানীরা টাকার জন্য যা খুশি বলে।", "bn", "Against", "conspiracy"),
    ("আগামীকাল চট্টগ্রামে হালকা থেকে মাঝারি বৃষ্টি হতে পারে।", "bn", "None", "weather"),
    ("জলবায়ু নিয়ে পড়ার মতো সহজ কোনো বই আছে?", "bn", "None", "question"),
    ("পরিবেশমন্ত্রী আজ খুলনায় একটি সভায় বক্তব্য দেবেন।", "bn", "None", "event_news"),
    ("কে ঠিক বলছে বুঝতে পারছি না, দুই পক্ষেরই যুক্তি আছে।", "bn", "None", "undecided"),
    ("এই গানের নাম কী কেউ বলবেন?", "bn", "None", "offtopic"),
    ("নতুন ফ্লাইওভার আগামী মাসে খুলে দেওয়া হবে।", "bn", "None", "offtopic"),
    ("কাল স্কুলে পরিবেশ দিবসে রচনা প্রতিযোগিতা আছে।", "bn", "None", "event_news"),
    ("কার্বন ক্রেডিট কী জিনিস কেউ বুঝিয়ে বলবেন?", "bn", "None", "question"),
    ("সোলার প্যানেল সস্তা হলেও ব্যাটারির দাম অনেক বেশি।", "bn", "None", "different_target"),
    ("সরকারের নতুন বিদ্যুৎ নীতি একেবারে বাজে।", "bn", "None", "different_target"),
    # ---------------- Bengali, Romanized
    ("sobai bole eta natok, kintu amader nodi te pani nei, ekhono ki bisshas korben na?", "bn", "Favour", "quoted_denial"),
    ("ei bipod ke tuchho kore dekha thik na, pore pastate hobe", "bn", "Favour", "negated_denial"),
    ("protibochor gorom barche, bachchader jonno ki rekhe jacchi amra?", "bn", "Favour", "implicit"),
    ("eta bola ekdom bhul je climate change shudhu golpo", "bn", "Favour", "negated_denial"),
    ("abohawa ekdom pagol hoye geche, eta natural na, kichu korte hobe", "bn", "Favour", "implicit"),
    ("jara eke fake bole tader ekdin fan chara thakte dao", "bn", "Favour", "quoted_denial"),
    ("global warming ekta byabsa, solar panel bikrir jonno", "bn", "Against", "conspiracy"),
    ("eto thanda porche ar news e bolche prithibi gorom hocche, haha", "bn", "Against", "sarcasm"),
    ("climate er bhoy dekhiye tax barache, ar kichu na", "bn", "Against", "conspiracy"),
    ("sob media r hype, kichui hobe na", "bn", "Against", "explicit"),
    ("age borof jug chilo tokhon kon factory chilo? natural cycle", "bn", "Against", "natural_cycle"),
    ("kal brishti hobe? keu janen?", "bn", "None", "weather"),
    ("climate change niye amar assignment ache, ektu help korun", "bn", "None", "question"),
    ("ekhono thik korte parini eta sotti na mithye", "bn", "None", "undecided"),
    ("aj office e climate niye presentation chilo, motamuti", "bn", "None", "event_news"),
    ("electric scooter kena uchit kina keu bolben?", "bn", "None", "offtopic"),
    ("notun parking niom ta ekdom faltu", "bn", "None", "different_target"),
    # ---------------- Bengali-English code-mixed
    ("Honestly heatwave protibochor worse hocche, eta coincidence na", "bn", "Favour", "implicit"),
    ("Deniers der kotha shune hasi pay, data clearly dekhacche warming hocche", "bn", "Favour", "quoted_denial"),
    ("Climate crisis ekta overrated topic, real problem e focus koro", "bn", "Against", "explicit"),
    ("Eta sob activist der propaganda, real kichu na", "bn", "Against", "conspiracy"),
    ("Climate summit er live stream kothay dekha jabe?", "bn", "None", "question"),
    ("Amar AC kharap hoye geche, Mirpur e bhalo mechanic ke ache?", "bn", "None", "offtopic"),
]


def main() -> None:
    from stance.preprocessing.normalize import detect_script
    df = pd.DataFrame(ROWS, columns=["text", "language", "label", "category"])
    df.insert(0, "id", [f"devhand_{i:03d}" for i in range(len(df))])
    df["script"] = df["text"].map(detect_script)
    df["source_type"] = "handcrafted_validation"
    out = ROOT / "data" / "validation" / "dev_handcrafted.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8")
    print(f"-> {out}: {len(df)} rows", df.label.value_counts().to_dict(), df.language.value_counts().to_dict())


if __name__ == "__main__":
    main()
