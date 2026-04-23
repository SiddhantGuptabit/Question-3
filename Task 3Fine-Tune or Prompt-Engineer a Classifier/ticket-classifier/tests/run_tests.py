"""
tests/run_tests.py
==================
Standalone test runner — works without pytest installed.
Run from the project root: python tests/run_tests.py
"""

from __future__ import annotations

import sys
import time
import pathlib

# Allow imports from project root
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from ticket_classifier import LABELS, load_model, predict

TICKETS = [
    "I was charged twice for the same subscription in March.",
    "My invoice has the wrong company name on it.",
    "The CSV export button is greyed out and I cannot click it.",
    "I keep getting a session expired error every 10 minutes.",
    "The mobile app crashes immediately on launch.",
    "It would be great if I could set reminders for individual tasks.",
    "Please add the ability to bulk-archive completed projects.",
    "Can you support SAML-based single sign-on in the future?",
    "I have raised this exact same issue three times — nobody helps.",
    "Your service went down during a live client demo. Unacceptable.",
    "I have been waiting two weeks for a response and I am losing patience.",
    "Do you have a non-profit discount I could apply for?",
    "I am writing a thesis on SaaS UX — can I interview someone from your team?",
    "Where can I find your data-processing agreement?",
    "You charged me for something that is clearly broken — this is outrageous.",
    "The payment portal throws an error every time I try to update my card.",
    "I want an audit log for billing changes in my account.",
    "Your constant outages are costing me money and I am furious.",
    "Can you add a way to download receipts directly from the mobile app?",
    "Thank you for the quick resolution of my issue!",
]

VALID = set(LABELS)
LIMIT_MS = 500


def run() -> int:
    model = load_model()
    print(f"Loaded model. Running {len(TICKETS)} tickets...\n")
    print(f"{'#':<4} {'Status':<6} {'ms':>6}  {'Label':<20}  Ticket")
    print("-" * 90)

    failures = []
    latencies = []

    for i, ticket in enumerate(TICKETS, 1):
        t0 = time.perf_counter()
        label = predict(ticket, model)
        elapsed = (time.perf_counter() - t0) * 1000
        latencies.append(elapsed)

        ok_label = label in VALID
        ok_latency = elapsed < LIMIT_MS
        passed = ok_label and ok_latency
        status = "PASS" if passed else "FAIL"
        if not passed:
            failures.append((i, ticket, label, elapsed, ok_label, ok_latency))

        print(f"{i:<4} {status:<6} {elapsed:>6.1f}  {label:<20}  {ticket[:55]}")

    print("-" * 90)
    mean_ms = sum(latencies) / len(latencies)
    max_ms = max(latencies)
    print(f"\nMean latency: {mean_ms:.2f} ms  |  Max latency: {max_ms:.2f} ms")

    if failures:
        print(f"\n{'='*60}")
        print(f"FAILED: {len(failures)} test(s)")
        for i, ticket, label, elapsed, ok_label, ok_latency in failures:
            reasons = []
            if not ok_label:
                reasons.append(f"invalid label '{label}'")
            if not ok_latency:
                reasons.append(f"latency {elapsed:.1f}ms > {LIMIT_MS}ms")
            print(f"  #{i}: {', '.join(reasons)}")
            print(f"       Ticket: {ticket}")
        return 1
    else:
        print(f"\n{'='*60}")
        print(f"ALL {len(TICKETS)} TESTS PASSED ✓")
        print(f"  - All labels valid (one of: {', '.join(sorted(VALID))})")
        print(f"  - All latencies < {LIMIT_MS} ms (max was {max_ms:.1f} ms)")
        return 0


if __name__ == "__main__":
    sys.exit(run())
