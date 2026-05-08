"""
emotion_model.py -- Emotion Prediction from Appraisal Vectors

Two prediction modes:
  1. Rule-based mapping (deterministic thresholds)
  2. SVM classifier trained on synthetic appraisal data

Emotions: joy, happiness, pride, boredom, fear, sadness, shame,
          irritation, rage, anxiety, despair
"""

import sys
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# ─── Emotion definitions ─────────────────────────────────────────────────────

EMOTIONS = [
    "joy", "happiness", "pride", "boredom", "fear",
    "sadness", "shame", "irritation", "rage", "anxiety", "despair"
]

# Threshold levels
LOW = 0.33
HIGH = 0.66


# ─────────────────────────────────────────────────────────────────────────────
# Rule-Based Emotion Predictor
# ─────────────────────────────────────────────────────────────────────────────

class RuleBasedEmotionPredictor:
    """
    Maps appraisal vectors to emotions using deterministic threshold rules.

    Appraisal dimensions: [suddenness, goal_relevance, conduciveness, power]
    Each in [0, 1] where:
        LOW  < 0.33
        MED  = 0.33–0.66
        HIGH > 0.66
    """

    def predict(self, appraisal_vector: np.ndarray) -> str:
        """
        Predict emotion from appraisal vector.

        Parameters
        ----------
        appraisal_vector : np.ndarray of shape (4,)
            [suddenness, goal_relevance, conduciveness, power]

        Returns
        -------
        str : emotion label
        """
        s, g, c, p = appraisal_vector

        # ── High conduciveness (things going well) ──
        if c > HIGH:
            if g > HIGH and p > HIGH:
                return "pride"
            if g > HIGH:
                return "joy"
            if g > LOW:
                return "happiness"

        # ── Low conduciveness (things going badly) ──
        if c < LOW:
            if s > HIGH and g > HIGH and p < LOW:
                return "fear"
            if g > HIGH and p > HIGH:
                if s > HIGH:
                    return "rage"
                return "anger" if "anger" in EMOTIONS else "irritation"
            if g > HIGH and p < LOW:
                if s > LOW:
                    return "anxiety"
                return "despair"
            if g > HIGH and p < HIGH:
                return "sadness"
            if g > LOW and p < LOW:
                return "shame"

        # ── Low goal relevance ──
        if g < LOW:
            return "boredom"

        # ── Medium ranges — irritation as default conflict state ──
        if c < HIGH and g > LOW and p > LOW:
            return "irritation"

        # Fallback
        return "boredom"

    def predict_batch(self, appraisal_vectors: np.ndarray) -> list:
        """Predict emotions for a batch of appraisal vectors."""
        return [self.predict(av) for av in appraisal_vectors]


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic Data Generator
# ─────────────────────────────────────────────────────────────────────────────

def _generate_synthetic_data(n_samples_per_emotion: int = 200,
                             seed: int = 42) -> tuple:
    """
    Generate synthetic appraisal vectors with known emotion labels.

    Each emotion is associated with a Gaussian distribution over the
    4 appraisal dimensions [S, G, C, P].

    Returns
    -------
    X : np.ndarray of shape (N, 4)
    y : list of str (emotion labels)
    """
    rng = np.random.RandomState(seed)

    from scipy.stats import halfnorm

    # Random Value Generators matched exactly to the reference repo
    generators = {
        'very_low': lambda: round(halfnorm.rvs(loc=0, scale=0.05), 5),
        'obstruct': lambda: round(halfnorm.rvs(loc=0, scale=0.05), 5),
        'low': lambda: round(halfnorm.rvs(loc=0, scale=0.1), 5),
        'medium': lambda: round(np.random.normal(loc=0.5, scale=0.05), 5),
        'high': lambda: round(1 - halfnorm.rvs(loc=0, scale=0.1), 5),
        'very_high': lambda: round(1 - halfnorm.rvs(loc=0, scale=0.05), 5),
        'open': lambda: round(np.random.uniform(0, 1), 5)
    }

    # Reference profile definitions [Suddenness, GoalRelevance, Conduciveness, Power]
    emotions = {
        'boredom': ['very_low', 'low', 'open', 'medium'],
        'fear': ['high', 'high', 'obstruct', 'very_low'],
        'happiness': ['low', 'medium', 'high', 'open'],
        'joy': ['high', 'high', 'very_high', 'open'],
        'pride': ['open', 'high', 'high', 'open'],
        'sadness': ['low', 'high', 'obstruct', 'very_low'],
        'shame': ['open', 'high', 'open', 'open'],
        'irritation': ['low', 'medium', 'obstruct', 'medium'],
        'rage': ['high', 'high', 'obstruct', 'high'],
        'anxiety': ['medium', 'high', 'obstruct', 'low'],
        'despair': ['low', 'high', 'obstruct', 'very_low'],
    }

    X_list = []
    y_list = []

    for emotion, prof in emotions.items():
        for _ in range(n_samples_per_emotion):
            sample = [generators[val_type]() for val_type in prof]
            # Clip generated values to [0, 1] range as per original appraisals
            sample = np.clip(sample, 0.0, 1.0)
            X_list.append(sample)
            y_list.append(emotion)

    X = np.vstack(X_list)
    y = y_list
    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# SVM Emotion Classifier
# ─────────────────────────────────────────────────────────────────────────────

class SVMEmotionClassifier:
    """
    SVM-based emotion classifier trained on synthetic appraisal data.

    Uses RBF kernel with StandardScaler preprocessing.
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.model = SVC(kernel="rbf", C=10.0, gamma="scale",
                         probability=True, random_state=42)
        self.is_trained = False
        self.train_accuracy = 0.0
        self.test_accuracy = 0.0

    def train(self, n_samples_per_emotion: int = 200, verbose: bool = True):
        """Train the SVM on synthetic data."""
        X, y = _generate_synthetic_data(n_samples_per_emotion)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        self.model.fit(X_train_scaled, y_train)

        self.train_accuracy = self.model.score(X_train_scaled, y_train)
        self.test_accuracy = self.model.score(X_test_scaled, y_test)
        self.is_trained = True

        if verbose:
            print(f"[EmotionSVM] Training complete:")
            print(f"  Train accuracy: {self.train_accuracy:.4f}")
            print(f"  Test accuracy:  {self.test_accuracy:.4f}")
            y_pred = self.model.predict(X_test_scaled)
            print("\nClassification Report:")
            print(classification_report(y_test, y_pred, zero_division=0))

    def predict(self, appraisal_vector: np.ndarray) -> str:
        """Predict emotion from a single appraisal vector."""
        if not self.is_trained:
            raise RuntimeError("SVM classifier not trained. Call train() first.")
        vec = appraisal_vector.reshape(1, -1)
        vec_scaled = self.scaler.transform(vec)
        return self.model.predict(vec_scaled)[0]

    def predict_proba(self, appraisal_vector: np.ndarray) -> dict:
        """Return probability distribution over emotions."""
        if not self.is_trained:
            raise RuntimeError("SVM classifier not trained. Call train() first.")
        vec = appraisal_vector.reshape(1, -1)
        vec_scaled = self.scaler.transform(vec)
        probs = self.model.predict_proba(vec_scaled)[0]
        return dict(zip(self.model.classes_, probs))

    def predict_batch(self, appraisal_vectors: np.ndarray) -> list:
        """Predict emotions for a batch."""
        if not self.is_trained:
            raise RuntimeError("SVM classifier not trained. Call train() first.")
        scaled = self.scaler.transform(appraisal_vectors)
        return list(self.model.predict(scaled))


# ─────────────────────────────────────────────────────────────────────────────
# Unified Emotion Predictor
# ─────────────────────────────────────────────────────────────────────────────

class EmotionPredictor:
    """
    Unified interface with both rule-based and SVM prediction.

    Parameters
    ----------
    mode : str
        'rule' for rule-based, 'svm' for SVM classifier, 'ensemble' for both.
    """

    def __init__(self, mode: str = "svm"):
        self.mode = mode
        self.rule_predictor = RuleBasedEmotionPredictor()
        self.svm_predictor = SVMEmotionClassifier()

        if mode in ("svm", "ensemble"):
            print("[EmotionPredictor] Training SVM classifier...")
            self.svm_predictor.train(verbose=True)

    def predict(self, appraisal_vector: np.ndarray) -> str:
        """Predict the dominant emotion."""
        if self.mode == "rule":
            return self.rule_predictor.predict(appraisal_vector)
        elif self.mode == "svm":
            return self.svm_predictor.predict(appraisal_vector)
        else:  # ensemble: prefer SVM, fallback to rule
            try:
                return self.svm_predictor.predict(appraisal_vector)
            except RuntimeError:
                return self.rule_predictor.predict(appraisal_vector)

    def predict_with_confidence(self, appraisal_vector: np.ndarray) -> tuple:
        """Return (emotion, confidence_score)."""
        if self.mode in ("svm", "ensemble") and self.svm_predictor.is_trained:
            probs = self.svm_predictor.predict_proba(appraisal_vector)
            emotion = max(probs, key=probs.get)
            return emotion, probs[emotion]
        else:
            emotion = self.rule_predictor.predict(appraisal_vector)
            return emotion, 1.0  # Rule-based is deterministic


if __name__ == "__main__":
    print("=" * 60)
    print("Emotion Model — Smoke Test")
    print("=" * 60)

    predictor = EmotionPredictor(mode="svm")

    test_vectors = {
        "High joy":     np.array([0.2, 0.9, 0.9, 0.5]),
        "Pure fear":    np.array([0.9, 0.9, 0.1, 0.1]),
        "Boredom":      np.array([0.1, 0.1, 0.5, 0.5]),
        "Rage":         np.array([0.9, 0.9, 0.1, 0.9]),
        "Despair":      np.array([0.3, 0.9, 0.05, 0.1]),
        "Pride":        np.array([0.1, 0.9, 0.9, 0.9]),
    }

    print("\nPredictions:")
    for label, vec in test_vectors.items():
        emotion, conf = predictor.predict_with_confidence(vec)
        print(f"  {label:15s} → {emotion:12s} (confidence: {conf:.3f})")
