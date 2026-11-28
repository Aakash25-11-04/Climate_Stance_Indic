"""Targeted training examples for the weaknesses found in error analysis (Favour recall).

Patterns, each with contrast cases so the model learns the structure, not a keyword:
* Favour  - quoted denial + counter-evidence ("people say X is a lie, but rivers are drying up")
* Favour  - negated denial ("it is wrong to say X is a lie", "who says X is no problem?")
* Favour  - "X is no joke / don't take X lightly"
* Favour  - implicit concern (local effects + worry, without stance words)
* Favour  - sarcasm aimed at deniers ("sure, X is a lie, that's why glaciers are melting 🙄")
* Against - plain denial, negated concern ("I don't believe X is a serious problem"),
            quoted concern + rejection, sarcasm with cold weather, conspiracy / natural cycle
* None    - undecided (mentions "lie" and "true" without choosing), questions, news, weather

Rows are generated in native script; Romanized and code-mixed copies are added with the existing
generators. Everything here is new text: build_targeted.py drops any row that is similar to the gold set,
the challenge suite, the user test files or the hand-written validation set.
"""
from __future__ import annotations

import itertools
import random

HI = {
    "subj": ["ग्लोबल वार्मिंग", "जलवायु परिवर्तन", "क्लाइमेट चेंज", "धरती का गरम होना", "बदलता मौसम"],
    "denial": ["झूठ है", "फ़र्ज़ी है", "एक अफ़वाह है", "सिर्फ़ ढोंग है", "बकवास है", "कोई समस्या नहीं है",
               "मीडिया का बनाया हुआ मुद्दा है", "विदेशी साज़िश है", "पैसा कमाने का धंधा है"],
    "speaker": ["लोग", "कुछ लोग", "कई नेता", "मेरे कुछ दोस्त", "सोशल मीडिया पर लोग", "मेरे पड़ोसी", "टीवी पर कुछ एंकर"],
    "say": ["कहते हैं कि", "बोलते हैं कि", "दावा करते हैं कि", "मानते हैं कि"],
    "evidence": ["लेकिन हर साल गर्मी का रिकॉर्ड टूट रहा है", "पर हमारे गाँव का तालाब पूरी तरह सूख गया",
                 "मगर पहाड़ों पर बर्फ़ हर साल कम हो रही है", "लेकिन इस बार की बाढ़ ने सब कुछ बहा दिया",
                 "पर खेतों में फ़सल समय से पहले झुलस रही है", "जबकि समुद्र का पानी किनारे के गाँवों तक आ गया है",
                 "लेकिन वैज्ञानिकों के आँकड़े कुछ और ही कहते हैं", "पर सच्चाई ये है कि ख़तरा हर दिन बढ़ रहा है"],
    "retort": ["ऐसे लोगों को अपनी आँखें खोलनी चाहिए", "ये सुनकर बहुत दुख होता है", "उन्हें एक बार आँकड़े देखने चाहिए",
               "ऐसी बातों पर हँसी आती है"],
    "negated": ["ये कहना गलत है कि {s} {d}", "ये मानना भूल है कि {s} {d}", "मैं बिल्कुल नहीं मानता कि {s} {d}",
                "कौन कहता है कि {s} {d}? आँकड़े देखो", "{s} {d}, ऐसा सोचना ख़तरनाक है"],
    "nojoke": ["{s} कोई मज़ाक नहीं है", "{s} को हल्के में लेना भारी पड़ेगा", "{s} को नज़रअंदाज़ करना बहुत बड़ी गलती है",
               "{s} पर चुप बैठना अब ठीक नहीं"],
    "tail": ["", ", अभी से कदम उठाओ", ", बच्चों का भविष्य दांव पर है"],
    "place": ["हमारे गाँव में", "हमारे शहर में", "पहाड़ों पर", "राजस्थान में", "बिहार के इलाकों में", "मेरे मोहल्ले में"],
    "effect": ["हर साल पानी की कमी बढ़ती जा रही है", "अब बारिश बेमौसम होती है", "गर्मी पहले से कहीं ज़्यादा झुलसाने वाली हो गई है",
               "बाढ़ हर साल पहले से बड़ी आती है", "सर्दियाँ छोटी होती जा रही हैं", "फ़सलें बार-बार खराब हो रही हैं"],
    "feeling": ["", ", डर लगता है आगे क्या होगा", ", बच्चों के लिए चिंता होती है", ", ये सामान्य बात नहीं है", ", कुछ तो बदल गया है"],
    "warm": ["हर साल नया गर्मी का रिकॉर्ड बन रहा है", "नदियाँ सूख रही हैं", "ग्लेशियर पिघल रहे हैं", "बाढ़ हर साल बढ़ रही है"],
    "sarc_f": ["बिल्कुल, {s} तो {d}, इसीलिए {w} 🙄", "अरे सब ठीक है, बस {w} 🙄", "हाँ भाई, कोई ख़तरा नहीं, बस {w} 😒"],
    "cold": ["इस बार दिसंबर में कड़ाके की ठंड पड़ी", "पहाड़ों पर रिकॉर्ड बर्फ़ गिरी", "पूरा हफ़्ता ठिठुरते हुए बीता"],
    "sarc_a": ["वाह रे ग्लोबल वार्मिंग, {c} 🙄", "{c}, और ये लोग कहते हैं दुनिया तप रही है 😂", "कहाँ गई तुम्हारी गर्मी? {c} 😏"],
    "deny_tail": ["", ", सब पैसों का खेल है", ", कोई डरने की बात नहीं", ", मौसम तो हमेशा बदलता है"],
    "neg_concern": ["मैं नहीं मानता कि {s} कोई गंभीर समस्या है", "ये कहना गलत है कि {s} से कोई ख़तरा है",
                    "कौन कहता है कि {s} सच है? सब झूठ है", "मुझे नहीं लगता कि {s} से डरने की ज़रूरत है"],
    "concern": ["बहुत बड़ा ख़तरा है", "सबसे बड़ा संकट है", "हम सबको डुबो देगा"],
    "reject": ["पर मुझे ये सब बकवास लगता है", "लेकिन ये बस डराने का तरीका है", "पर असल में ऐसा कुछ नहीं है"],
    "conspiracy": ["{s} के नाम पर बस फंड बटोरा जा रहा है", "बड़ी कंपनियाँ {s} का डर बेचकर कमाई कर रही हैं",
                   "{s} का शोर बस विकासशील देशों को रोकने के लिए है", "धरती अपने चक्र में चलती है, {s} में इंसान का कोई हाथ नहीं"],
    "undecided": ["{s} सच है या झूठ, मुझे अब तक समझ नहीं आया", "कुछ लोग कहते हैं {s} झूठ है, कुछ कहते हैं सच है, मैं तय नहीं कर पाया",
                  "{s} पर दोनों तरफ़ की बातें सुनी हैं, अभी कोई राय नहीं बनी"],
    "question": ["{s} पर अच्छी जानकारी कहाँ मिलेगी?", "{s} पर निबंध के लिए कुछ पॉइंट्स बताओ", "{s} को आसान भाषा में कौन समझाएगा?"],
    "news": ["{s} पर आज संसद में चर्चा हुई", "विश्वविद्यालय में {s} पर सेमिनार हुआ", "{s} पर अगले हफ़्ते एक रिपोर्ट जारी होगी"],
    "city": ["दिल्ली में", "जयपुर में", "लखनऊ में", "पटना में"],
    "weather": ["{c} आज अधिकतम तापमान {n} डिग्री रहेगा", "{c} शाम तक हल्की बूँदाबाँदी की संभावना है, तापमान {n} डिग्री"],
}

BN = {
    "subj": ["বিশ্ব উষ্ণায়ন", "জলবায়ু পরিবর্তন", "গ্লোবাল ওয়ার্মিং", "ক্লাইমেট চেঞ্জ", "বদলে যাওয়া আবহাওয়া"],
    "denial": ["মিথ্যা", "ভুয়া", "একটা গুজব", "শুধু নাটক", "বাজে কথা", "কোনো সমস্যা নয়", "মিডিয়ার বানানো ব্যাপার",
               "বিদেশি ষড়যন্ত্র", "টাকা কামানোর ধান্দা"],
    "speaker": ["অনেকে", "কিছু মানুষ", "কয়েকজন নেতা", "আমার কিছু বন্ধু", "ফেসবুকে লোকজন", "পাশের বাড়ির চাচা", "টিভিতে কিছু লোক"],
    "say": ["বলে", "দাবি করে", "মনে করে"],
    "evidence": ["কিন্তু প্রতি বছর গরমের রেকর্ড ভাঙছে", "অথচ আমাদের গ্রামের পুকুর পুরো শুকিয়ে গেছে", "কিন্তু পাহাড়ে বরফ প্রতি বছর কমছে",
                 "অথচ এবারের বন্যা সব ভাসিয়ে নিয়ে গেছে", "কিন্তু মাঠের ফসল আগেই পুড়ে যাচ্ছে",
                 "অথচ সমুদ্রের পানি উপকূলের গ্রামে ঢুকে পড়ছে", "কিন্তু বিজ্ঞানীদের তথ্য অন্য কথা বলে", "অথচ বিপদ প্রতিদিন বাড়ছে"],
    "retort": ["এদের চোখ খোলা দরকার", "শুনে খুব খারাপ লাগে", "এদের একবার তথ্যগুলো দেখা উচিত", "এমন কথায় হাসি পায়"],
    "negated": ["এটা বলা ভুল যে {s} {d}", "এটা মনে করা ভুল যে {s} {d}", "আমি একদম মানি না যে {s} {d}",
                "কে বলে {s} {d}? তথ্য দেখুন", "{s} {d}, এমন ভাবা বিপজ্জনক"],
    "nojoke": ["{s} কোনো ঠাট্টার বিষয় নয়", "{s}কে হালকাভাবে নিলে পস্তাতে হবে", "{s}কে উপেক্ষা করা বড় ভুল",
               "{s} নিয়ে চুপ থাকা আর ঠিক না"],
    "tail": ["", ", এখনই পদক্ষেপ নিন", ", সন্তানদের ভবিষ্যৎ ঝুঁকিতে"],
    "place": ["আমাদের গ্রামে", "আমাদের শহরে", "উপকূলে", "উত্তরবঙ্গে", "সিলেটের দিকে", "আমাদের পাড়ায়"],
    "effect": ["প্রতি বছর পানির সংকট বাড়ছে", "এখন অসময়ে বৃষ্টি হয়", "গরম আগের চেয়ে অনেক বেশি অসহ্য হয়ে গেছে",
               "বন্যা প্রতি বছর আগের চেয়ে বড় হচ্ছে", "শীত দিন দিন ছোট হয়ে আসছে", "ফসল বারবার নষ্ট হচ্ছে"],
    "feeling": ["", ", সামনে কী হবে ভেবে ভয় লাগে", ", বাচ্চাদের জন্য চিন্তা হয়", ", এটা স্বাভাবিক না", ", কিছু একটা বদলে গেছে"],
    "warm": ["প্রতি বছর গরমের নতুন রেকর্ড হচ্ছে", "নদী শুকিয়ে যাচ্ছে", "হিমবাহ গলে যাচ্ছে", "বন্যা প্রতি বছর বাড়ছে"],
    "sarc_f": ["অবশ্যই, {s} তো {d}, তাই তো {w} 🙄", "আরে সব ঠিক আছে, শুধু {w} 🙄", "হ্যাঁ ভাই, কোনো বিপদ নেই, শুধু {w} 😒"],
    "cold": ["এবার ডিসেম্বরে হাড়কাঁপানো শীত পড়ল", "পাহাড়ে রেকর্ড বরফ পড়ল", "পুরো সপ্তাহ কাঁপতে কাঁপতে কাটল"],
    "sarc_a": ["বাহ রে গ্লোবাল ওয়ার্মিং, {c} 🙄", "{c}, আর এরা বলে পৃথিবী পুড়ছে 😂", "কোথায় গেল তোমাদের গরম? {c} 😏"],
    "deny_tail": ["", ", সবই টাকার খেলা", ", ভয়ের কিছু নেই", ", আবহাওয়া তো সবসময় বদলায়"],
    "neg_concern": ["আমি মানি না যে {s} কোনো বড় সমস্যা", "এটা বলা ভুল যে {s} থেকে কোনো বিপদ আছে",
                    "কে বলে {s} সত্যি? সব মিথ্যা", "আমার মনে হয় না {s} নিয়ে ভয় পাওয়ার কিছু আছে"],
    "concern": ["বিরাট বিপদ", "সবচেয়ে বড় সংকট", "আমাদের সবাইকে ডুবিয়ে দেবে"],
    "reject": ["কিন্তু আমার কাছে এসব বাজে কথা মনে হয়", "কিন্তু এটা শুধু ভয় দেখানোর কৌশল", "কিন্তু আসলে এমন কিছুই না"],
    "conspiracy": ["{s} এর নামে শুধু টাকা তোলা হচ্ছে", "বড় কোম্পানিগুলো {s} এর ভয় বেচে আয় করছে",
                   "{s} এর হইচই শুধু গরিব দেশগুলোকে আটকে রাখার জন্য", "পৃথিবী নিজের চক্রে চলে, {s} এ মানুষের কোনো হাত নেই"],
    "undecided": ["{s} সত্যি না মিথ্যা, এখনও বুঝে উঠতে পারিনি", "কেউ বলে {s} মিথ্যা, কেউ বলে সত্যি, আমি এখনও ঠিক করতে পারিনি",
                  "{s} নিয়ে দুই পক্ষের কথাই শুনেছি, এখনও কোনো মত তৈরি হয়নি"],
    "question": ["{s} নিয়ে ভালো তথ্য কোথায় পাব?", "{s} নিয়ে রচনার জন্য কয়েকটা পয়েন্ট দিন", "{s} সহজ ভাষায় কে বুঝিয়ে দেবে?"],
    "news": ["{s} নিয়ে আজ সংসদে আলোচনা হয়েছে", "বিশ্ববিদ্যালয়ে {s} নিয়ে একটা সেমিনার হলো", "{s} নিয়ে আগামী সপ্তাহে একটি প্রতিবেদন প্রকাশ হবে"],
    "city": ["ঢাকায়", "রাজশাহীতে", "খুলনায়", "কলকাতায়"],
    "weather": ["{c} আজ সর্বোচ্চ তাপমাত্রা {n} ডিগ্রি থাকবে", "{c} সন্ধ্যা পর্যন্ত হালকা বৃষ্টির সম্ভাবনা, তাপমাত্রা {n} ডিগ্রি"],
}


def _patterns(b: dict) -> list[tuple[str, str, str]]:
    """All (text, label, pattern) combinations for one language bank."""
    out = []
    for sp, sa, s, d, e in itertools.product(b["speaker"], b["say"], b["subj"], b["denial"], b["evidence"] + b["retort"]):
        out.append((f"{sp} {sa} {s} {d}, {e}।", "Favour", "quoted_denial"))
    for t, s, d in itertools.product(b["negated"], b["subj"], b["denial"]):
        out.append((t.format(s=s, d=d) + "।", "Favour", "negated_denial"))
    for t, s, tail in itertools.product(b["nojoke"], b["subj"], b["tail"]):
        out.append((t.format(s=s) + tail + "।", "Favour", "no_joke"))
    for p, e, f in itertools.product(b["place"], b["effect"], b["feeling"]):
        out.append((f"{p} {e}{f}।", "Favour", "implicit"))
    for t, s, d, w in itertools.product(b["sarc_f"], b["subj"], b["denial"][:5], b["warm"]):
        out.append((t.format(s=s, d=d, w=w), "Favour", "sarcasm_at_deniers"))
    for s, d, tail in itertools.product(b["subj"], b["denial"], b["deny_tail"]):
        out.append((f"{s} {d}{tail}।", "Against", "denial"))
    for t, s in itertools.product(b["neg_concern"], b["subj"]):
        out.append((t.format(s=s) + "।", "Against", "negated_concern"))
    for sp, sa, s, c, r in itertools.product(b["speaker"], b["say"], b["subj"], b["concern"], b["reject"]):
        out.append((f"{sp} {sa} {s} {c}, {r}।", "Against", "quoted_concern_rejected"))
    for t, c in itertools.product(b["sarc_a"], b["cold"]):
        out.append((t.format(c=c), "Against", "sarcasm_cold"))
    for t, s in itertools.product(b["conspiracy"], b["subj"]):
        out.append((t.format(s=s) + "।", "Against", "conspiracy"))
    for t, s in itertools.product(b["undecided"], b["subj"]):
        out.append((t.format(s=s) + "।", "None", "undecided"))
    for t, s in itertools.product(b["question"] + b["news"], b["subj"]):
        out.append((t.format(s=s) if t.endswith("?") else t.format(s=s) + "।", "None", "question_news"))
    for t, c, n in itertools.product(b["weather"], b["city"], range(18, 47, 4)):
        out.append((t.format(c=c, n=n) + "।", "None", "weather"))
    return out


# how many native rows to keep per pattern and language (patterns with fewer combinations keep all)
QUOTA = {"quoted_denial": 260, "negated_denial": 140, "no_joke": 60, "implicit": 120, "sarcasm_at_deniers": 80,
         "denial": 120, "negated_concern": 20, "quoted_concern_rejected": 150, "sarcasm_cold": 9, "conspiracy": 20,
         "undecided": 15, "question_news": 30, "weather": 40}


def generate(seed: int = 42, p_roman: float = 0.5, p_codemix: float = 0.3) -> list[dict]:
    from stance.data.codemix import codemix, romanize_full

    rng = random.Random(seed)
    rows = []
    for lang, bank in (("hi", HI), ("bn", BN)):
        by_pat: dict[str, list] = {}
        for t, lab, pat in _patterns(bank):
            by_pat.setdefault(pat, []).append((t, lab))
        for pat, items in by_pat.items():
            rng.shuffle(items)
            for k, (text, label) in enumerate(items[: QUOTA[pat]]):
                gid = f"targeted_{lang}_{pat}_{k}"
                base = {"language": lang, "label": label, "source": "targeted", "style": pat, "group_id": gid}
                rows.append({**base, "text": text, "source_type": "targeted"})
                if rng.random() < p_roman:
                    rows.append({**base, "text": romanize_full(text, lang, rng), "source_type": "targeted_transliterated"})
                if rng.random() < p_codemix:
                    rows.append({**base, "text": codemix(text, lang, rng), "source_type": "targeted_codemixed"})
    return rows
