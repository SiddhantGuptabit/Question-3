"""
tests/test_classifier.py
========================
Requirements tested:
  1. Each prediction is one of the five valid labels.
  2. Each individual inference completes in < 500 ms on CPU.
  3. Batch of 20 tickets all pass both constraints.
"""

from __future__ import annotations

import time

import pytest

from ticket_classifier import LABELS, load_model, predict

# ---------------------------------------------------------------------------
# 20 raw ticket strings that span all five classes (mix deliberately ambiguous)
# ---------------------------------------------------------------------------

TICKETS = [
    # billing
    "I was charged $49 last week but I cancelled my plan the week before.",
    "My invoice has the wrong company name on it.",
    # technical_issue
    "The CSV export button is greyed out and I can't click it.",
    "I keep getting a 'session expired' error every 10 minutes.",
    "The mobile app crashes immediately on launch.",
    # feature_request
    "It would be great if I could set reminders for individual tasks.",
    "Please add the ability to bulk-archive completed projects.",
    "Can you support SAML-based single sign-on in the future?",
    # complaint
    "I've raised this exact same issue three times — nobody helps.",
    "Your service went down during a live client demo. Unacceptable.",
    "I've been waiting two weeks for a response and I'm losing patience.",
    # other
    "Do you have a non-profit discount I could apply for?",
    "I'm writing a thesis on SaaS UX — can I interview someone from your team?",
    "Where can I find your data-processing agreement (DPA)?",
    # deliberately ambiguous / cross-category
    "You charged me for something that is clearly broken — this is outrageous.",  # billing+complaint
    "The payment portal throws an error every time I try to update my card.",    # billing+technical
    "I want an audit log for billing changes in my account.",                    # billing+feature
    "Your constant outages are costing me money and I'm furious.",               # technical+complaint
    "Can you add a way to download receipts directly from the mobile app?",      # billing+feature
]

VALID_LABELS = set(LABELS)
LATENCY_LIMIT_MS = 500


@pytest.fixture(scope="module")
def model():
    """Load the trained model once for the whole test module."""
    return load_model()


class TestValidLabels:
    """Every prediction must be one of the five canonical labels."""

    def test_all_predictions_are_valid_labels(self, model):
        for ticket in TICKETS:
            label = predict(ticket, model)
            assert label in VALID_LABELS, (
                f"Invalid label '{label}' returned for ticket: {ticket!r}\n"
                f"Expected one of: {VALID_LABELS}"
            )

    @pytest.mark.parametrize("ticket", TICKETS)
    def test_individual_ticket_label(self, ticket, model):
        label = predict(ticket, model)
        assert label in VALID_LABELS


class TestLatency:
    """Each individual inference must complete in under 500 ms."""

    @pytest.mark.parametrize("ticket", TICKETS)
    def test_single_ticket_under_500ms(self, ticket, model):
        t0 = time.perf_counter()
        label = predict(ticket, model)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        assert elapsed_ms < LATENCY_LIMIT_MS, (
            f"Inference took {elapsed_ms:.1f}ms (limit {LATENCY_LIMIT_MS}ms) "
            f"for ticket: {ticket!r}"
        )
        assert label in VALID_LABELS  # belt-and-suspenders

    def test_batch_of_20_mean_latency(self, model):
        """Mean per-ticket latency over the whole batch must be < 500 ms."""
        latencies = []
        for ticket in TICKETS:
            t0 = time.perf_counter()
            predict(ticket, model)
            latencies.append((time.perf_counter() - t0) * 1000)

        mean_ms = sum(latencies) / len(latencies)
        max_ms = max(latencies)
        print(f"\nMean latency: {mean_ms:.2f}ms  |  Max latency: {max_ms:.2f}ms")

        assert mean_ms < LATENCY_LIMIT_MS, f"Mean latency {mean_ms:.2f}ms exceeds {LATENCY_LIMIT_MS}ms"
        assert max_ms < LATENCY_LIMIT_MS, f"Max latency {max_ms:.2f}ms exceeds {LATENCY_LIMIT_MS}ms"

    def test_20_tickets_total_time(self, model):
        """Running all 20 predictions sequentially must finish in < 10 s total."""
        t0 = time.perf_counter()
        for ticket in TICKETS:
            predict(ticket, model)
        total_ms = (time.perf_counter() - t0) * 1000
        assert total_ms < 10_000, f"Total time for 20 tickets: {total_ms:.1f}ms"


class TestEdgeCases:
    """Robustness checks."""

    def test_empty_string(self, model):
        label = predict("", model)
        assert label in VALID_LABELS

    def test_very_long_ticket(self, model):
        long_text = "I have a billing issue. " * 200
        t0 = time.perf_counter()
        label = predict(long_text, model)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        assert label in VALID_LABELS
        assert elapsed_ms < LATENCY_LIMIT_MS

    def test_non_ascii(self, model):
        label = predict("Ich wurde doppelt abgerechnet – bitte um Rückerstattung.", model)
        assert label in VALID_LABELS

    def test_emoji_ticket(self, model):
        label = predict("Your app keeps crashing 😤😤 please fix!!", model)
        assert label in VALID_LABELS
