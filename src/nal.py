"""NAL truth values and Appendix C truth functions."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Truth:
    frequency: float
    confidence: float

    @property
    def expectation(self) -> float:
        return self.confidence * (self.frequency - 0.5) + 0.5


@dataclass(frozen=True)
class Evidence:
    positive: float
    total: float

    def truth(self, k: float = 1.0) -> Truth:
        frequency = self.positive / self.total if self.total else 0.5
        return Truth(frequency, self.total / (self.total + k))


def revision(first: Evidence, second: Evidence) -> Evidence:
    return Evidence(first.positive + second.positive, first.total + second.total)


def analogy(first: Truth, second: Truth) -> Truth:
    return Truth(
        first.frequency * second.frequency,
        second.frequency * first.confidence * second.confidence,
    )


def comparison(first: Truth, second: Truth) -> Evidence:
    joint = first.frequency * second.frequency
    confidence = first.confidence * second.confidence
    return Evidence(joint * confidence, (first.frequency + second.frequency - joint) * confidence)


def induction(first: Truth, second: Truth) -> Evidence:
    confidence = first.confidence * second.confidence
    return Evidence(first.frequency * second.frequency * confidence, second.frequency * confidence)


def deduction(first: Truth, second: Truth) -> Truth:
    frequency = first.frequency * second.frequency
    return Truth(frequency, frequency * first.confidence * second.confidence)


def abduction(first: Truth, second: Truth) -> Evidence:
    confidence = first.confidence * second.confidence
    return Evidence(first.frequency * second.frequency * confidence, first.frequency * confidence)


def exemplification(first: Truth, second: Truth) -> Evidence:
    weight = first.frequency * second.frequency * first.confidence * second.confidence
    return Evidence(weight, weight)
