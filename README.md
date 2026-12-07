# Customer Service Chatbot (NLP + Rule-Based)

A lightweight customer support chatbot built with Python and `scikit-learn` that combines **TF-IDF vectorization**, **cosine similarity**, and **regex entity extraction** to answer common customer queries.

## Features

- **Intent Classification:** Matches paraphrased customer questions using TF-IDF (unigrams + bigrams) and cosine similarity.
- **Rule-Based Order Lookup:** Extracts 5-to-8 digit order IDs (e.g., `#48291`) automatically.
- **Confidence Thresholding:** Handles off-topic queries gracefully with a fallback response.
- **JSON Knowledge Base:** Easy to extend with new FAQs in `intents.json` without changing Python code.

## How to Run

1. Clone the repository:
   ```bash
   git clone [https://github.com/404Arish/customer-service-chatbot.git](https://github.com/404Arish/customer-service-chatbot.git)
   cd customer-service-chatbot
   ```
