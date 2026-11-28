
import re
from collections import Counter


# =====================================
# 1. TEXT PREPROCESSING
# =====================================

STOP_WORDS = {
    "the", "is", "are", "was", "were", "and",
    "or", "a", "an", "to", "of", "in", "on",
    "it", "this", "that", "with", "for", "very",
    "my", "i", "you", "but", "have", "has",
    "had", "be", "been", "not", "they", "their"
}


def tokenize(text):

    words = re.findall(
        r"\b[a-zA-Z]{3,}\b",
        text.lower()
    )

    return [
        word for word in words
        if word not in STOP_WORDS
    ]


# =====================================
# 2. REVIEW SUMMARIZATION
# =====================================

def summarize_reviews(reviews, sentiments, top_n=2):

    positive_reviews = []
    negative_reviews = []

    for review, sentiment in zip(reviews, sentiments):

        if sentiment == "positive":
            positive_reviews.append(review)

        elif sentiment == "negative":
            negative_reviews.append(review)

    all_words = []

    for review in reviews:
        all_words.extend(tokenize(review))

    word_frequency = Counter(all_words)

    def get_top_reviews(review_list):

        scored_reviews = []

        for review in review_list:

            words = tokenize(review)

            if not words:
                continue

            score = sum(
                word_frequency[word]
                for word in words
            ) / len(words)

            scored_reviews.append((score, review))

        scored_reviews.sort(
            reverse=True,
            key=lambda x: x[0]
        )

        return [
            review
            for score, review in scored_reviews[:top_n]
        ]

    return {
        "positive": get_top_reviews(positive_reviews),
        "negative": get_top_reviews(negative_reviews)
    }


# =====================================
# 3. PRODUCT ASPECT ANALYSIS
# =====================================

ASPECTS = {

    "Battery": [
        "battery", "charging", "backup"
    ],

    "Camera": [
        "camera", "photo", "picture"
    ],

    "Display": [
        "display", "screen"
    ],

    "Performance": [
        "performance", "speed", "slow", "lag", "heating"
    ],

    "Price": [
        "price", "cost", "money", "expensive"
    ],

    "Delivery": [
        "delivery", "shipping", "packaging"
    ],

    "Quality": [
        "quality", "durable", "damaged"
    ]
}


def analyze_aspects(reviews, sentiments):

    results = {}

    for aspect, keywords in ASPECTS.items():

        positive = 0
        negative = 0

        for review, sentiment in zip(reviews, sentiments):

            review_lower = review.lower()

            if any(
                keyword in review_lower
                for keyword in keywords
            ):

                if sentiment == "positive":
                    positive += 1

                elif sentiment == "negative":
                    negative += 1

        total = positive + negative

        if total > 0:

            results[aspect] = {
                "mentions": total,
                "positive": positive,
                "negative": negative
            }

    return results


# =====================================
# 4. OVERALL CUSTOMER SUMMARY
# =====================================

def generate_overall_summary(
    reviews,
    sentiments,
    aspects
):

    total = len(reviews)

    if total == 0:
        return "No reviews available for summarization."

    positive_count = sum(
        sentiment == "positive"
        for sentiment in sentiments
    )

    negative_count = sum(
        sentiment == "negative"
        for sentiment in sentiments
    )

    positive_percentage = (
        positive_count / total
    ) * 100

    negative_percentage = (
        negative_count / total
    ) * 100

    liked_aspects = []
    disliked_aspects = []

    for aspect, values in aspects.items():

        if values["positive"] > values["negative"]:
            liked_aspects.append(aspect.lower())

        elif values["negative"] > values["positive"]:
            disliked_aspects.append(aspect.lower())

    if positive_percentage > 60:

        summary = (
            "Overall, customers have a positive "
            "opinion of this product."
        )

    elif negative_percentage > 60:

        summary = (
            "Overall, customers have a negative "
            "opinion of this product."
        )

    else:

        summary = (
            "Overall, customer feedback is mixed."
        )

    if liked_aspects:

        summary += (
            " Customers appreciate "
            + ", ".join(liked_aspects)
            + "."
        )

    if disliked_aspects:

        summary += (
            " However, customers have concerns about "
            + ", ".join(disliked_aspects)
            + "."
        )

    summary += (
        f" The analysis is based on {total} reviews, "
        f"including {positive_count} positive and "
        f"{negative_count} negative reviews."
    )

    return summary
