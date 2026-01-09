import spacy
from transformers import pipeline
import torch
import numpy as np
import json

# --- Tout ton code existant ---
KEYWORD_RULES = {
    "seat_comfort": ["seat", "legroom", "bed", "recliner", "comfort", "space"],
    "cabin_staff_service": ["crew", "purser", "steward", "attendant", "captain", "pilot"],
    "food_&_beverages": ["food", "meal", "drink", "tonic", "water", "fizz", "beverage", "snack"],
    "inflight_entertainment": ["entertainment", "screen", "movie", "tv", "audio", "video"],
    "ground_service": ["airport", "ground", "security", "gate", "check-in", "immigration"],
    "wifi_&_connectivity": ["wifi", "internet", "connectivity", "signal", "router"]
}

# --- Classes et fonctions ---
class AspectExtractorHybrid:
    def __init__(self):
        device = 0 if torch.cuda.is_available() else -1
        self.classifier = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli",
            device=device
        )
        self.nlp = spacy.load("en_core_web_sm")
        self.label_map = {
            "seat_comfort": "Seat comfort and legroom",
            "cabin_staff_service": "Cabin crew and staff service",
            "food_&_beverages": "Food and beverages",
            "inflight_entertainment": "Inflight entertainment system",
            "ground_service": "Airport ground service and security",
            "wifi_&_connectivity": "Wifi and connectivity"
        }
        self.noise_label_natural = "General flight experience or non-relevant topics"
        self.natural_labels = list(self.label_map.values()) + [self.noise_label_natural]
        self.reverse_map = {v: k for k, v in self.label_map.items()}
        self.reverse_map[self.noise_label_natural] = "General_or_Other"

    def process_review(self, review_text, threshold=0.50):
        output_dict = {key: [] for key in self.label_map.keys()}
        doc = self.nlp(review_text)
        sentences = [sent.text.strip() for sent in doc.sents if len(sent.text) > 5]
        classified_sentences = set()
        # Règles mot-clé
        for sentence in sentences:
            sentence_lower = sentence.lower()
            is_keyword_match = False
            for aspect, keywords in KEYWORD_RULES.items():
                if any(keyword in sentence_lower for keyword in keywords):
                    output_dict[aspect].append(sentence)
                    is_keyword_match = True
            if is_keyword_match:
                classified_sentences.add(sentence)
        # Classification IA
        remaining_sentences = [s for s in sentences if s not in classified_sentences]
        if remaining_sentences:
            results = self.classifier(
                remaining_sentences,
                self.natural_labels,
                multi_label=True,
                hypothesis_template="This text is about {}."
            )
            for result in results:
                sentence = result['sequence']
                scores_map = dict(zip(result['labels'], result['scores']))
                max_specific_score = max([score for label, score in scores_map.items() if label != self.noise_label_natural], default=0)
                if scores_map.get(self.noise_label_natural, 0) > threshold and scores_map[self.noise_label_natural] > max_specific_score:
                    continue
                for label, score in scores_map.items():
                    if label != self.noise_label_natural and score >= threshold:
                        technical_key = self.reverse_map[label]
                        output_dict[technical_key].append(sentence)
        for key in output_dict:
            output_dict[key] = sorted(list(set(output_dict[key])))
        return output_dict

class SentimentAnalyzer:
    def __init__(self):
        device = 0 if torch.cuda.is_available() else -1
        self.sentiment_classifier = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
            device=device
        )

    def _get_sentiment_score(self, sentence):
        max_length = 510
        if len(sentence.split()) > max_length:
            sentence = ' '.join(sentence.split()[:max_length])
        sentiment_result = self.sentiment_classifier(sentence)[0]
        label = sentiment_result['label']
        score = sentiment_result['score']
        numeric_score = 2.5 + (2.5 * score) if label == 'POSITIVE' else 2.5 - (2.5 * score)
        return round(max(0, min(5, numeric_score)), 2)

    def process_sentiment_and_summarize(self, detailed_results):
        sentences_to_analyze = list({item['sentence'] for aspect_list in detailed_results.values() for item in aspect_list})
        sentiment_map = {s: self._get_sentiment_score(s) for s in sentences_to_analyze}
        detailed_output_with_scores = {}
        aspect_scores = {aspect: [] for aspect in detailed_results.keys()}
        for aspect, items in detailed_results.items():
            detailed_output_with_scores[aspect] = []
            for item in items:
                sentence = item['sentence']
                score = sentiment_map.get(sentence, 2.5)
                detailed_output_with_scores[aspect].append({"sentence": sentence, "score_0_5": score})
                aspect_scores[aspect].append(score)
        summary_output = {}
        for aspect, scores in aspect_scores.items():
            summary_output[aspect] = {
                "average_score": round(np.mean(scores)) if scores else None,
            }
        return detailed_output_with_scores, summary_output

def analyze_comment(comment, threshold=0.50):
    extractor = AspectExtractorHybrid()
    analyzer = SentimentAnalyzer()
    extracted = extractor.process_review(comment, threshold=threshold)
    detailed_input = {k: [{"sentence": s} for s in v] for k, v in extracted.items()}
    detailed_scores, summary_scores = analyzer.process_sentiment_and_summarize(detailed_input)
    return summary_scores
