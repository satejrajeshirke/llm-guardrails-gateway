"""Print 5-fold cross-validated precision/recall/F1 of the injection detector.

    python -m scripts.evaluate_injection
"""

from gateway.injection import cross_validate

if __name__ == "__main__":
    for key, value in cross_validate().items():
        print(f"{key:<20} {value}")
