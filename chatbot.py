"""
SkinAI – "Ask SkinAI" offline chatbot (Natural Language Processing)

How it works (retrieval-based chatbot):
  1. Text cleaning   – lower-case, split into words, Roman-Urdu words mapped to
                       English, stop-words removed, simple stemming.
  2. TF-IDF          – every known question is turned into a vector; rare, meaningful
                       words get more weight than common ones.
  3. Cosine similarity – the user's question is compared with every known question;
                       the closest one wins (if it is close enough).
  4. Context         – the bot remembers the last scan result, so "how do I treat it?"
                       is understood as "how do I treat <that condition>?".
No internet or API key is needed.
"""
import math
import re
from collections import Counter

CONDITIONS = ["acne", "eczema", "psoriasis"]
MIN_SCORE = 0.33          # below this similarity the bot says it is not sure

# Roman-Urdu / informal words -> English keywords
SYNONYMS = {
    "khujli": "itch", "kharish": "itch", "kharsh": "itch",
    "daane": "pimple", "dane": "pimple", "danay": "pimple", "keel": "pimple", "kil": "pimple",
    "pimples": "pimple", "zits": "pimple",
    "ilaj": "treatment", "ilaaj": "treatment", "elaj": "treatment",
    "dawa": "medicine", "dawai": "medicine", "dawaai": "medicine",
    "wajah": "cause", "waja": "cause", "kyun": "why", "kyu": "why", "q": "why",
    "parhez": "avoid", "bachao": "avoid", "bachna": "avoid",
    "khana": "food", "khurak": "diet", "ghiza": "diet",
    "phailta": "contagious", "phelta": "contagious", "lagta": "contagious",
    "theek": "cure", "thik": "cure", "khatam": "cure",
    "mera": "my", "meri": "my", "mere": "my", "mujhe": "my", "muje": "my",
    "nateeja": "result", "natija": "result",
    "salam": "hello", "assalam": "hello", "aoa": "hello", "hi": "hello", "hey": "hello",
    "shukriya": "thanks", "shukria": "thanks", "thank": "thanks", "thx": "thanks",
    "jild": "skin", "chamri": "skin", "dard": "pain",
    "tasveer": "photo", "pic": "photo", "picture": "photo", "image": "photo",
    "kese": "how", "kaise": "how", "kesay": "how", "kaisay": "how",
    "kab": "when", "kya": "what", "kia": "what",
    "allah": "bye", "hafiz": "bye", "goodbye": "bye",
    "doctor": "doctor", "dermatologist": "doctor", "daktar": "doctor",
    "symptoms": "symptom", "alamat": "symptom", "nishaniyan": "symptom",
}

STOP_WORDS = set("""
a an the is are was were be been am i you he she it we they me him her them this that these
those of to in on at for from with and or but if so do does did can could should would will
please tell about my your our their its what how why when which who whom whose there here
hai hain ho ka ki ke ko se mein me main ye yeh wo woh aur bhi to
""".split())
# keep the question words that change meaning
STOP_WORDS -= {"what", "how", "why", "when", "my"}


def _stem(word):
    for suffix, repl in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: len(word) - len(suffix)] + repl
    return word


def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for w in words:
        w = SYNONYMS.get(w, w)
        if w in STOP_WORDS:
            continue
        out.append(_stem(w))
    return out


# condition names after stemming ("psoriasis" -> "psoriasi"), and words that point to one condition
COND_TOKENS = {_stem(c): c for c in CONDITIONS}
CONDITION_HINTS = {_stem(w): c for w, c in [
    ("pimple", "acne"), ("blackhead", "acne"), ("whitehead", "acne"), ("cyst", "acne"),
    ("silvery", "psoriasis"), ("plaque", "psoriasis"), ("dermatitis", "eczema"), ("atopic", "eczema"),
]}


# ---------------------------------------------------------------------------
# Knowledge base
#   topic = None        -> general question
#   topic = "acne" ...  -> question about one condition
#   answer starting with "@" -> a dynamic answer built from the last scan
# ---------------------------------------------------------------------------
KB = [
    # ---- small talk ----
    {"topic": None, "q": ["hello", "hi there", "assalam o alaikum", "good morning", "hey skinai"],
     "a": "Hello! I'm SkinAI's assistant. Ask me about Acne, Eczema or Psoriasis, about your scan "
          "result, or about how this AI works."},
    {"topic": None, "q": ["thanks", "thank you so much", "shukriya", "great thanks"],
     "a": "You're welcome! Take care of your skin, and see a dermatologist if anything worries you."},
    {"topic": None, "q": ["bye", "goodbye", "allah hafiz", "see you"],
     "a": "Goodbye! Wishing you healthy skin."},
    {"topic": None, "q": ["what can you do", "help", "how can you help me", "what questions can i ask"],
     "a": "I can explain your scan result, describe Acne, Eczema and Psoriasis (causes, symptoms, "
          "care, triggers, when to see a doctor), and explain the AI behind SkinAI — CNN, transfer "
          "learning, Grad-CAM, uncertainty and more. I also understand some Roman Urdu words "
          "like khujli, daane and ilaj."},
    {"topic": None, "q": ["who made you", "who created skinai", "who built this project"],
     "a": "SkinAI was built as a university Artificial Intelligence project: a deep learning model "
          "for skin images plus an AI assistant, made with Python, TensorFlow and Streamlit."},

    # ---- dynamic answers from the last scan ----
    {"topic": None, "q": ["what is my result", "what do i have", "my diagnosis", "what did the scan say",
                          "explain my result", "my report"],
     "a": "@result"},
    {"topic": None, "q": ["what should i do now", "what should i do next", "next steps", "what do i do"],
     "a": "@next"},
    {"topic": None, "q": ["should i see a doctor", "do i need a doctor", "is it serious", "when should i see a doctor"],
     "a": "@doctor"},

    # ---- warning signs ----
    {"topic": None, "q": ["emergency", "fever with rash", "rash spreading very fast", "skin infection pus",
                          "swelling and fever", "danger signs"],
     "a": "Get medical help quickly if a rash spreads very fast, you have fever, the area is hot, "
          "swollen or full of pus, there are blisters around the eyes or mouth, or you have trouble "
          "breathing. These can be signs of infection or a serious reaction."},

    # ---- about the AI ----
    {"topic": None, "q": ["what is skinai", "what does this app do", "about this project"],
     "a": "SkinAI is an educational AI system that looks at a skin photo and estimates whether it "
          "looks most like Acne, Eczema or Psoriasis. It also explains its decision (Grad-CAM), "
          "estimates its own uncertainty, checks photo quality, and gives rule-based guidance. "
          "It is not a medical diagnosis."},
    {"topic": None, "q": ["how does the model work", "how does the ai work", "what is a cnn",
                          "convolutional neural network", "how do you classify images"],
     "a": "The model is a Convolutional Neural Network (CNN). Its early layers detect simple "
          "patterns like edges and colours, deeper layers combine them into textures and shapes "
          "(bumps, scales, redness), and the final layer turns those features into a probability "
          "for each condition using softmax."},
    {"topic": None, "q": ["what is transfer learning", "what is mobilenetv2", "which model did you use",
                          "pretrained model"],
     "a": "SkinAI uses transfer learning: MobileNetV2, a CNN already trained on 1.4 million "
          "ImageNet photos, was reused as a feature extractor. A new classifier head was trained "
          "on skin images first, and then the last 30 layers were fine-tuned with a very small "
          "learning rate."},
    {"topic": None, "q": ["what is the accuracy", "how accurate is the model", "can i trust you",
                          "how good is the model", "precision recall f1"],
     "a": "On about 580 test images the model never saw during training, it reached 67.9% accuracy. "
          "F1-scores: Acne 0.73, Eczema 0.70, Psoriasis 0.63. It is a useful educational tool but "
          "it can be wrong — always confirm with a dermatologist."},
    {"topic": None, "q": ["what is the dataset", "which data did you train on", "how many images",
                          "training data"],
     "a": "The model was trained on 3,874 images from the DermNet dataset on Kaggle: 882 Acne, "
          "1,235 Eczema and 1,757 Psoriasis. The data was split 70% training, 15% validation and "
          "15% testing, and class weights were used because the classes are not equal in size."},
    {"topic": None, "q": ["what is grad cam", "what does the heatmap mean", "explain the heatmap",
                          "explainable ai", "why did the model decide this"],
     "a": "Grad-CAM (Gradient-weighted Class Activation Mapping) shows where the model looked. "
          "It measures how much each region of the last convolutional layer increased the score "
          "of the predicted class. Red/yellow areas mattered most; blue areas barely mattered."},
    {"topic": None, "q": ["what is uncertainty", "what is certainty", "monte carlo dropout",
                          "how sure is the model", "what does certainty mean"],
     "a": "SkinAI uses Monte Carlo Dropout: it keeps Dropout switched on and predicts 30 times. "
          "If the 30 answers agree, certainty is high; if they jump around, the model is unsure. "
          "Certainty is calculated from the entropy of the averaged prediction."},
    {"topic": None, "q": ["what is test time augmentation", "what is tta", "why five views",
                          "stable prediction"],
     "a": "Test-Time Augmentation: the photo is also shown to the model flipped, rotated ±15° and "
          "slightly zoomed. The 5 predictions are averaged, which makes the result more stable "
          "than a single look."},
    {"topic": None, "q": ["how do symptoms change the result", "what is bayesian", "bayes theorem",
                          "symptom questionnaire", "why answer the questions"],
     "a": "Your answers are combined with the image result using Bayes' rule: "
          "P(condition | image, symptoms) ∝ P(condition | image) × P(symptoms | condition). "
          "For example, thick silvery scales raise the probability of Psoriasis. Questions you "
          "skip are ignored."},
    {"topic": None, "q": ["what is affected area", "how is the area calculated", "what is k means",
                          "clustering", "green highlighted area"],
     "a": "The affected area uses K-Means clustering, an unsupervised learning method. Pixels are "
          "grouped into 3 colour clusters (in CIE-Lab colour space), and the cluster that is most "
          "red compared with normal skin is highlighted. It is a rough estimate, not a medical "
          "measurement."},
    {"topic": None, "q": ["not a skin image", "why did it say not skin", "skin detector",
                          "out of distribution"],
     "a": "Before classifying, SkinAI checks how many pixels have skin-like colour (a colour rule "
          "in YCbCr space). If fewer than 20% look like skin, the photo probably isn't a skin image, "
          "so the model would only be guessing."},
    {"topic": None, "q": ["how to take a good photo", "photo tips", "best photo", "blurry photo",
                          "image quality"],
     "a": "For the best result: use daylight or bright even light, hold the camera 10–15 cm from "
          "the skin, keep it steady and in focus, fill most of the frame with the affected area, "
          "and avoid filters or heavy shadows."},
    {"topic": None, "q": ["is this a diagnosis", "can you replace a doctor", "is it medical advice"],
     "a": "No. SkinAI is an educational prototype. It can't examine you, ask follow-up questions "
          "like a doctor, or order tests. Please use it only as a first hint and see a "
          "dermatologist for a real diagnosis."},
    {"topic": None, "q": ["which conditions can you detect", "what diseases", "what classes"],
     "a": "SkinAI was trained on three conditions: Acne, Eczema and Psoriasis. Any other "
          "condition will still be matched to the closest of these three, which is why low "
          "certainty results should be checked by a doctor."},
    {"topic": None, "q": ["is my data saved", "privacy", "where are my photos stored"],
     "a": "Everything runs on this computer. Photos are only saved if you press "
          "\"Save to Patient Record\" or send doctor feedback, and they are stored in the app's "
          "local data folder — nothing is uploaded to the internet."},
]

CONDITION_INFO = {
    "acne": {
        "what": "Acne happens when hair follicles get blocked with oil and dead skin cells. It causes "
                "whiteheads, blackheads, pimples and sometimes deep painful cysts, mostly on the "
                "face, chest and back.",
        "cause": "Main causes: extra oil (sebum), blocked pores, bacteria (C. acnes) and "
                 "inflammation. Hormones (teenage years, periods, PCOS), some medicines, stress "
                 "and heavy oily cosmetics can make it worse.",
        "symptom": "Typical signs: blackheads, whiteheads, red pimples, pus-filled spots and, in "
                   "severe cases, painful lumps (nodules/cysts) that can leave scars.",
        "treatment": "Mild acne: gentle twice-daily cleansing and over-the-counter benzoyl peroxide "
                     "or salicylic acid. Moderate or severe acne: a doctor may prescribe retinoids, "
                     "antibiotics or other treatments. Results usually take 6–8 weeks.",
        "avoid": "Avoid squeezing or picking spots, harsh scrubbing, oily or heavy make-up, and "
                 "sleeping with make-up on. Choose products labelled non-comedogenic.",
        "diet": "Some studies link high-sugar foods and dairy to worse acne for some people. A "
                "balanced diet with plenty of water is a good idea, but diet alone rarely clears acne.",
        "contagious": "No, acne is not contagious. You can't catch it from someone else.",
        "cure": "Acne can be controlled very well with the right routine and treatment, and it often "
                "improves after the teenage years, though some adults still get it.",
        "doctor": "See a doctor if acne is painful or cystic, leaves scars or dark marks, affects your "
                  "confidence, or doesn't improve after 2–3 months of over-the-counter care.",
    },
    "eczema": {
        "what": "Eczema (atopic dermatitis) is a condition where the skin barrier is weak, so skin "
                "becomes dry, itchy, red and inflamed. It often appears on hands, inner elbows, "
                "behind the knees and on the face.",
        "cause": "Eczema comes from a mix of genetics, a weak skin barrier and an over-reactive immune "
                 "system. Triggers include soaps, dry weather, heat and sweat, dust mites, pollen, "
                 "certain fabrics and stress.",
        "symptom": "Typical signs: intense itching, dry or rough patches, redness, small bumps that may "
                   "ooze and crust, and thickened skin from scratching.",
        "treatment": "Moisturise often (thick creams or ointments, right after bathing), use mild "
                     "fragrance-free soap, and take short lukewarm showers. A doctor may prescribe "
                     "steroid creams or other medicines for flare-ups.",
        "avoid": "Avoid hot showers, harsh or perfumed soaps, wool clothing, scratching, and known "
                 "triggers like certain detergents or dust.",
        "diet": "Some people, especially children, have food triggers (milk, eggs, nuts), but this "
                "should be confirmed by a doctor before cutting foods out.",
        "contagious": "No, eczema is not contagious. It can't spread from person to person.",
        "cure": "There's no permanent cure yet, but most people control eczema well with daily "
                "moisturising and avoiding triggers. Many children grow out of it.",
        "doctor": "See a doctor if itching affects sleep, the rash spreads, it oozes yellow crusts or "
                  "pus (possible infection), or home care doesn't help within 1–2 weeks.",
    },
    "psoriasis": {
        "what": "Psoriasis is a long-term immune condition where skin cells grow too fast and pile up "
                "into thick, red patches covered with silvery-white scales, often on elbows, knees, "
                "scalp and lower back.",
        "cause": "The immune system becomes over-active and speeds up skin cell growth. Genetics play a "
                 "role. Triggers include stress, infections (like strep throat), skin injury, cold "
                 "dry weather, smoking, alcohol and some medicines.",
        "symptom": "Typical signs: raised red patches with silvery scales, dry cracked skin that may "
                   "bleed, itching or burning, and thick pitted nails. Some people get joint pain "
                   "(psoriatic arthritis).",
        "treatment": "Treatment depends on severity: moisturisers and medicated creams (steroids, "
                     "vitamin D analogues), light therapy (phototherapy), and for severe cases tablets "
                     "or biologic injections prescribed by a dermatologist.",
        "avoid": "Avoid skin injuries and scratching, smoking, heavy alcohol, harsh soaps and stress "
                 "where possible. Keep skin moisturised, especially in winter.",
        "diet": "A healthy weight and a balanced, anti-inflammatory diet (vegetables, fish, whole "
                "grains) may help some people, together with medical treatment.",
        "contagious": "No, psoriasis is not contagious. Touching the patches can't spread it.",
        "cure": "Psoriasis has no permanent cure, but modern treatments can clear or greatly reduce "
                "the patches for long periods.",
        "doctor": "See a dermatologist for any suspected psoriasis — it usually needs prescription "
                  "treatment. Go sooner if patches spread quickly, crack and bleed, or your joints hurt.",
    },
}

ASPECT_QUESTIONS = {
    "what": ["what is {c}", "explain {c}", "tell me about {c}", "{c} meaning", "define {c}"],
    "cause": ["what causes {c}", "why do i get {c}", "{c} cause", "reason for {c}", "{c} triggers",
              "why {c} itch"],
    "symptom": ["what are the symptoms of {c}", "{c} symptoms", "signs of {c}", "how does {c} look",
                "{c} itch"],
    "treatment": ["how to treat {c}", "{c} treatment", "{c} medicine", "how to get rid of {c}",
                  "{c} cream", "home remedy for {c}", "{c} care routine"],
    "avoid": ["what should i avoid with {c}", "{c} avoid", "{c} precautions", "{c} do and don't"],
    "diet": ["{c} diet", "what food is good for {c}", "does food cause {c}", "{c} food to avoid"],
    "contagious": ["is {c} contagious", "does {c} spread", "can {c} spread to others"],
    "cure": ["can {c} be cured", "{c} cure", "is {c} permanent", "will {c} go away"],
    "doctor": ["when to see a doctor for {c}", "{c} doctor", "is {c} serious", "{c} dermatologist"],
}
for cond, info in CONDITION_INFO.items():
    for aspect, templates in ASPECT_QUESTIONS.items():
        KB.append({"topic": cond, "aspect": aspect,
                   "q": [t.format(c=cond) for t in templates], "a": info[aspect]})


# ---------------------------------------------------------------------------
# TF-IDF + cosine similarity
# ---------------------------------------------------------------------------
class TfidfIndex:
    def __init__(self, kb):
        self.kb = kb
        self.docs = []                    # (kb index, token list) for every known question
        for i, entry in enumerate(kb):
            for q in entry["q"]:
                self.docs.append((i, tokenize(q)))
        df = Counter()
        for _, toks in self.docs:
            df.update(set(toks))
        n = len(self.docs)
        self.idf = {w: math.log((1 + n) / (1 + d)) + 1 for w, d in df.items()}
        self.vectors = [(i, self.vectorize(toks)) for i, toks in self.docs]

    def vectorize(self, tokens):
        # words the bot has never seen still count (with the highest weight), so a question
        # full of unknown words gets a low similarity instead of a false match
        unknown = max(self.idf.values())
        tf = Counter(tokens)
        vec = {w: c * self.idf.get(w, unknown) for w, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {w: v / norm for w, v in vec.items()}

    def search(self, tokens):
        q = self.vectorize(tokens)
        best = {}
        for i, vec in self.vectors:
            score = sum(q[w] * vec.get(w, 0.0) for w in q)
            best[i] = max(best.get(i, 0.0), score)
        return sorted(best.items(), key=lambda kv: kv[1], reverse=True)


INDEX = TfidfIndex(KB)


# ---------------------------------------------------------------------------
# Answering
# ---------------------------------------------------------------------------
def _result_answers(kind, ctx):
    if not ctx:
        return ("I don't have a scan yet. Go to the Analyze page, upload or take a photo and press "
                "\"Analyze Skin Image\" — then ask me again.")
    cond, conf = ctx["condition"], ctx["confidence"]
    info = CONDITION_INFO.get(cond.lower(), {})
    if kind == "@result":
        if ctx.get("uncertain"):
            return (f"The scan was uncertain: the closest match was {cond} at {conf:.0%}, which is below "
                    f"the 60% confidence limit, so no single condition was reported. Model certainty "
                    f"was {ctx['certainty_level'].lower()}. Please show the skin to a dermatologist.")
        extra = f" The estimated affected area was about {ctx['area']:.0f}% of the visible skin." if ctx.get("area") else ""
        return (f"Your last scan looked most like {cond} ({conf:.0%} probability) with "
                f"{ctx['certainty_level'].lower()} model certainty.{extra} {info.get('what', '')} "
                f"Remember, this is an AI estimate, not a diagnosis.")
    if kind == "@next":
        if ctx.get("uncertain"):
            return "Because the result was uncertain, the best next step is a visit to a dermatologist."
        return f"For {cond}: {info.get('treatment', '')} {info.get('doctor', '')}"
    if kind == "@doctor":
        if ctx.get("uncertain") or ctx["certainty_level"] == "Low":
            return ("Yes — the AI wasn't sure about this image, so a dermatologist should look at it "
                    "to get a proper diagnosis.")
        return info.get("doctor", "If you're worried, it's always fine to see a dermatologist.")
    return ""


def answer(question, context=None):
    """
    Returns a dict: {answer, score, matched, topic_from_context}
    context = info about the last scan (or None).
    """
    tokens = tokenize(question)
    if not tokens:
        return {"answer": "Please type a question, for example: \"How do I treat eczema?\"",
                "score": 0.0, "matched": None, "topic_from_context": False}

    mentioned = [COND_TOKENS[t] for t in tokens if t in COND_TOKENS]
    if not mentioned:
        hinted = [CONDITION_HINTS[t] for t in tokens if t in CONDITION_HINTS]
        if hinted:
            mentioned = hinted[:1]
            tokens = tokens + [_stem(hinted[0])]
    used_context = False
    if not mentioned and context and not context.get("uncertain"):
        ctx_cond = context["condition"].lower()
        results = INDEX.search(tokens + [_stem(ctx_cond)])
        if KB[results[0][0]].get("topic") == ctx_cond:
            used_context = True
        else:
            results = INDEX.search(tokens)
    else:
        results = INDEX.search(tokens)

    best_i, score = results[0]
    entry = KB[best_i]
    # RAG-style retrieval step: the top-3 knowledge entries closest to the question
    retrieved = [(KB[i]["q"][0], sc) for i, sc in results[:3]]

    if score < MIN_SCORE:
        return {"answer": "Sorry, I'm not sure about that. Try asking about the symptoms, causes, "
                          "treatment or triggers of Acne, Eczema or Psoriasis, about your scan "
                          "result, or about how the AI works.",
                "score": score, "matched": None, "topic_from_context": False, "retrieved": retrieved}

    # a condition-specific answer but the user never said which condition
    if entry.get("topic") and not mentioned and not used_context:
        aspect = entry.get("aspect", "what")
        return {"answer": f"Which condition do you mean — Acne, Eczema or Psoriasis? For example: "
                          f"\"{ASPECT_QUESTIONS[aspect][0].format(c='eczema')}\".",
                "score": score, "matched": entry["q"][0], "topic_from_context": False, "retrieved": retrieved}

    text = entry["a"]
    if text.startswith("@"):
        text = _result_answers(text, context)
    return {"answer": text, "score": score, "matched": entry["q"][0], "topic_from_context": used_context,
            "retrieved": retrieved}


SUGGESTED_QUESTIONS = [
    "What is my result?",
    "Should I see a doctor?",
    "How do I treat it?",
    "What does the heatmap mean?",
    "Is psoriasis contagious?",
    "Eczema mein kya avoid karun?",
]
