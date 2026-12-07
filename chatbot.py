import json
import random
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def clean_text(text: str) -> str:
    """Lowercase input and strip punctuation for consistent NLP matching."""
    text = text.lower().strip()
    return re.sub(r"[^a-z0-9\s]", "", text)


class CustomerServiceBot:
    def __init__(self, intents_path: str = "intents.json", threshold: float = 0.25):
        self.threshold = threshold

        with open(intents_path, "r", encoding="utf-8") as file:
            self.intents = json.load(file)["intents"]

        self.patterns = []
        self.pattern_tags = []
        self.responses_by_tag = {}

        for intent in self.intents:
            tag = intent["tag"]
            self.responses_by_tag[tag] = intent["responses"]
            for pattern in intent["patterns"]:
                self.patterns.append(clean_text(pattern))
                self.pattern_tags.append(tag)

        # Build TF-IDF matrix using single words and two-word phrases
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        self.pattern_matrix = self.vectorizer.fit_transform(self.patterns)

    def extract_order_id(self, message: str):
        """Rule-based regex extractor for 5-to-8 digit order IDs (e.g., #48291)."""
        match = re.search(r"#?(\b\d{5,8}\b)", message)
        return match.group(1) if match else None

    def get_response(self, user_message: str) -> tuple[str, str, float]:
        order_id = self.extract_order_id(user_message)
        cleaned = clean_text(user_message)

        if not cleaned:
            return ("Please type a question so I can help you.", "empty", 0.0)

        # Rule-based route: handle direct order tracking queries with an ID
        order_keywords = {"order", "track", "status", "package", "where", "delivery"}
        if order_id and (set(cleaned.split()) & order_keywords or "#" in user_message):
            reply = (
                f"I located order #{order_id}. It is currently in transit "
                "and scheduled for delivery within 2 business days."
            )
            return (reply, "order_tracking_rule", 1.0)

        # NLP route: vectorize user input and compute cosine similarity
        user_vec = self.vectorizer.transform([cleaned])
        similarities = cosine_similarity(user_vec, self.pattern_matrix)[0]

        best_idx = int(np.argmax(similarities))
        best_score = float(similarities[best_idx])
        best_tag = self.pattern_tags[best_idx]

        # Reject low-confidence matches cleanly
        if best_score < self.threshold:
            fallback = (
                "I'm not sure I understood that. You can ask about order tracking, "
                "shipping times, returns, payment methods, or type 'agent' to reach support."
            )
            return (fallback, "fallback", best_score)

        reply = random.choice(self.responses_by_tag[best_tag])
        return (reply, best_tag, best_score)


if __name__ == "__main__":
    bot = CustomerServiceBot("intents.json")
    print("Customer Service Chatbot ready! Type 'quit' to exit.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"quit", "exit"}:
            print("Bot: Thanks for reaching out. Have a great day!")
            break

        reply, tag, score = bot.get_response(user_input)
        print(f"Bot: {reply}")
        print(f"     [intent: {tag} | confidence: {score:.2f}]\n")